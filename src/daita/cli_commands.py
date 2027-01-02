"""Implement headless command-line workflows through the public Agent API."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import getpass
import json
import os
import shlex
import subprocess
import sys
import tempfile
import typing
from collections.abc import Mapping, Sequence
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from . import (
    Agent,
    AgentConfig,
    AgentEvent,
    AgentEventKind,
    AgentObserver,
    ApprovalDecision,
    ApprovalHandler,
    ApprovalRequest,
    ArtifactError,
    EffectReceipt,
    EffectResolutionDecision,
    LocalFileAccess,
    LocalWorkspace,
    MCPAuthentication,
    MCPBindingStatus,
    MCPServerInspection,
    MCPToolSelection,
    RoutineIntent,
    RoutineState,
    SecretApproval,
    SourceTypeRegistry,
    __version__,
    create_llm_provider,
    outside,
)
from ._json import FrozenJsonObject
from .artifacts.models import (
    artifact_delivery_receipt_to_mapping,
    artifact_destination_to_mapping,
    artifact_ref_to_mapping,
)
from .distribution import delivery_inspection_projection, delivery_view_projection
from .errors import StateCompatibilityError
from .grants import ConversationPermission, TableWriteGrant
from .jobs.capabilities import job_payload
from .jobs.models import JobState
from .llm import (
    ModelProfile,
    ModelSensitivity,
)
from .llm.pricing import CostEstimate, CostEstimateStatus
from .llm.profiles import reviewed_model_profile
from .llm.protocols import ManagedModelProvider
from .observation import summarize_diagnostics
from .routines.capabilities import routine_inspection_projection, routine_projection
from .security import SecretReference
from .terminal import run_terminal_application
from .tui.projection import (
    connection_facts,
    run_failure_notice,
    tool_outcome_summary,
)
from .work_board import work_board_projection
from .workspace import working_directory


def _effect_receipt_mapping(receipt: EffectReceipt) -> dict[str, object]:
    """Project operator evidence without exposing a Textual dependency."""

    resolution = receipt.resolution
    return FrozenJsonObject.from_mapping(
        {
            **receipt.material(),
            "approved_in_advance": receipt.capability_grant_digest is not None,
            "receipt_digest": receipt.receipt_digest,
            "resolution": (
                None
                if resolution is None
                else {
                    "decision": resolution.decision.value,
                    "note": resolution.note,
                    "evidence_references": resolution.evidence_references,
                    "approving_principal_id": resolution.approving_principal_id,
                    "control_id": resolution.control_id,
                    "resolved_at": resolution.resolved_at.isoformat(),
                    "receipt_digest": resolution.receipt_digest,
                }
            ),
        }
    ).to_dict()


def _permission_mapping(item: ConversationPermission) -> dict[str, object]:
    grant = item.grant
    allowed: dict[str, object] = (
        {
            "source": item.source,
            "table": grant.table,
            "operations": list(grant.operations),
        }
        if isinstance(grant, TableWriteGrant)
        else {
            "server": grant.server,
            "tool": grant.tool,
            "fixed": grant.fixed.to_dict(),
            "may_change": list(grant.may_change),
        }
    )
    return {
        "permission_id": item.permission_id,
        **allowed,
        "asks_again": item.lapsed,
    }


def _mcp_authentication(
    bearer_env: str | None, bearer_ref: str | None = None
) -> MCPAuthentication:
    if bearer_ref is not None:
        return MCPAuthentication.bearer(SecretReference.parse(bearer_ref))
    return (
        MCPAuthentication.no_auth()
        if bearer_env is None
        else MCPAuthentication.bearer(SecretReference.environment(bearer_env))
    )


def _mcp_inspection_mapping(inspection: MCPServerInspection) -> dict[str, object]:
    return {
        "endpoint": inspection.endpoint,
        "protocol_version": inspection.protocol_version,
        "server_name": inspection.server_name,
        "server_version": inspection.server_version,
        "observed_at": inspection.observed_at.isoformat(),
        "tools": [
            {
                "remote_name": tool.remote_name,
                "supported": tool.supported,
                "unsupported_reason": tool.unsupported_reason,
                "input_schema": (
                    None if tool.input_schema is None else tool.input_schema.to_dict()
                ),
                "input_schema_digest": tool.input_schema_digest,
                "output_schema": (
                    None if tool.output_schema is None else tool.output_schema.to_dict()
                ),
                "output_schema_digest": tool.output_schema_digest,
            }
            for tool in inspection.tools
        ],
    }


def _mcp_status_mapping(status: MCPBindingStatus) -> dict[str, object]:
    binding = status.binding
    return {
        "binding_id": binding.binding_id,
        "endpoint": binding.endpoint,
        "protocol_version": binding.protocol_version,
        "server_name": binding.server_name,
        "server_version": binding.server_version,
        "local_label": binding.local_label,
        "maximum_outbound_sensitivity": (binding.maximum_outbound_sensitivity.value),
        "state": binding.state.value,
        "revision": binding.revision,
        "activated_revision": status.activated_revision,
        "active_in_runtime": status.active_in_runtime,
        "reopen_required": status.reopen_required,
        "stale_reason": binding.stale_reason,
        "admitted_at": binding.admitted_at.isoformat(),
        "last_checked_at": binding.last_checked_at.isoformat(),
        "revoked_at": (
            None if binding.revoked_at is None else binding.revoked_at.isoformat()
        ),
        "tools": [
            {
                "local_name": tool.local_name,
                "remote_name": tool.remote_name,
                "capability_id": tool.capability_id,
                "input_schema_digest": tool.input_schema_digest,
                "output_schema_digest": tool.output_schema_digest,
                "result_sensitivity": tool.result_sensitivity.value,
            }
            for tool in binding.tools
        ],
    }


DEMO_AGENT = "demo"
_DEMO_MARKER = "agent.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="daita")
    parser.add_argument("--version", action="version", version=f"daita {__version__}")
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--workspace",
        type=Path,
        help="default working directory for foreground local file tools",
    )
    parser.add_argument(
        "--workspace-sensitivity",
        choices=("internal", "confidential", "restricted"),
        default="internal",
    )
    parser.add_argument("--agent", help="agent to open in terminal mode")
    parser.add_argument(
        "--no-host",
        action="store_true",
        help="open the agent in this process instead of the Daita host; "
        "fails if the host holds it",
    )
    commands = parser.add_subparsers(dest="command")

    create = commands.add_parser("create", help="create an agent")
    create.add_argument("name")

    outside.add_commands(commands)

    demo = commands.add_parser(
        "demo",
        help="set up a separate demo agent with built-in sample data",
    )
    demo.add_argument(
        "--reset",
        action="store_true",
        help="rebuild the sample data and the demo agent from scratch",
    )
    demo.add_argument("--json", action="store_true", dest="as_json")
    demo.set_defaults(name=DEMO_AGENT)

    attach = commands.add_parser(
        "attach",
        help="attach a read-only source",
        description="Attach a source from its type's connect form. Give each "
        "setting with --set KEY=VALUE (repeat a list setting's key for each "
        "item) and the credential with --credential-env or --credential-ref.",
        epilog=_attach_fields_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    attach.add_argument("name")
    attach.add_argument(
        "kind",
        choices=(
            *(item.adapter_id for item in SourceTypeRegistry().types()),
            *SourceTypeRegistry().unavailable(),
        ),
    )
    attach.add_argument(
        "path", type=Path, nargs="?", help="fills the type's one path setting"
    )
    attach.add_argument(
        "--set",
        action="append",
        dest="settings",
        metavar="KEY=VALUE",
        help="one form setting; repeat a list setting's key for each item",
    )
    credentials = attach.add_mutually_exclusive_group()
    credentials.add_argument(
        "--credential-env",
        metavar="NAME",
        help="environment variable that holds the source's credential",
    )
    credentials.add_argument(
        "--credential-ref",
        metavar="REF",
        help="the source's credential: env:NAME or keychain:ACCOUNT",
    )
    attach.add_argument("--source-name")
    aliases = attach.add_argument_group(
        "older flags", "kept as aliases of --set and the credential flags"
    )
    for flag, (setting, many) in _ATTACH_SETTING_ALIASES.items():
        aliases.add_argument(
            flag,
            action="append" if many else "store",
            dest=f"alias_{setting}",
            metavar="VALUE",
            help=f"same as --set {setting}=VALUE",
        )
    aliases.add_argument("--password-env", help="same as --credential-env")
    aliases.add_argument("--secret-ref", help="same as --credential-ref")

    sources = commands.add_parser("sources", help="list attached sources")
    sources.add_argument("name")

    state = commands.add_parser("state", help="inspect agent-home persistence state")
    state_commands = state.add_subparsers(dest="state_command", required=True)
    state_status = state_commands.add_parser(
        "status",
        help="show revision and pending-recovery facts without changing the home",
    )
    state_status.add_argument("name")

    mcp = commands.add_parser("mcp", help="manage admitted remote MCP tools")
    mcp_commands = mcp.add_subparsers(dest="mcp_command", required=True)
    mcp_inspect = mcp_commands.add_parser(
        "inspect",
        help="inspect one endpoint without admitting tools",
    )
    mcp_inspect.add_argument("name")
    mcp_inspect.add_argument("endpoint")
    inspect_auth = mcp_inspect.add_mutually_exclusive_group()
    inspect_auth.add_argument("--bearer-env")
    inspect_auth.add_argument("--bearer-ref", help="env:NAME or keychain:ACCOUNT")
    inspect_auth.add_argument(
        "--bearer-prompt", action="store_true", help="enter a masked token"
    )
    mcp_attach = mcp_commands.add_parser(
        "attach",
        help="admit and activate exact read-only tools",
    )
    mcp_attach.add_argument("name")
    mcp_attach.add_argument("endpoint")
    attach_auth = mcp_attach.add_mutually_exclusive_group()
    attach_auth.add_argument("--bearer-env")
    attach_auth.add_argument("--bearer-ref", help="env:NAME or keychain:ACCOUNT")
    attach_auth.add_argument(
        "--bearer-prompt",
        action="store_true",
        help="enter and save a masked token in keychain",
    )
    mcp_attach.add_argument("--binding-id")
    mcp_attach.add_argument(
        "--maximum-outbound-sensitivity",
        choices=tuple(item.value for item in ModelSensitivity),
        default=ModelSensitivity.INTERNAL.value,
    )
    mcp_attach.add_argument(
        "--tool",
        action="append",
        nargs="+",
        required=True,
        metavar="REMOTE",
        help="repeat --tool REMOTE; optionally supply ALIAS DESCRIPTION RESULT_SENSITIVITY",
    )
    mcp_status = mcp_commands.add_parser("status", help="show bounded binding status")
    mcp_status.add_argument("name")
    mcp_status.add_argument("binding_id", nargs="?")
    mcp_refresh = mcp_commands.add_parser("refresh", help="refresh one exact binding")
    mcp_refresh.add_argument("name")
    mcp_refresh.add_argument("binding_id")
    mcp_revoke = mcp_commands.add_parser("revoke", help="revoke one exact binding")
    mcp_revoke.add_argument("name")
    mcp_revoke.add_argument("binding_id")
    mcp_revoke.add_argument("--yes", action="store_true")

    readiness = commands.add_parser(
        "relational-write-readiness",
        help="inspect one table's write scope against the live source",
    )
    readiness.add_argument("name")
    readiness.add_argument("source_id")
    readiness.add_argument("table", help="full table name, as in sales.orders")

    detach = commands.add_parser("detach", help="detach a source")
    detach.add_argument("name")
    detach.add_argument("source_id")
    detach.add_argument(
        "--yes",
        action="store_true",
        help="confirm source detachment and owned-credential deletion",
    )

    conversations = commands.add_parser(
        "conversations",
        help="manage persisted conversation history",
    )
    conversation_commands = conversations.add_subparsers(
        dest="conversations_command",
        required=True,
    )
    conversation_clear = conversation_commands.add_parser(
        "clear",
        help="clear all conversation history",
    )
    conversation_clear.add_argument("name")
    conversation_clear.add_argument(
        "--yes",
        action="store_true",
        help="confirm transcript deletion",
    )
    conversation_permissions = conversation_commands.add_parser(
        "permissions",
        help="list what one conversation and its jobs do without asking",
    )
    conversation_permissions.add_argument("name")
    conversation_permissions.add_argument("conversation_id")
    conversation_revoke = conversation_commands.add_parser(
        "revoke",
        help="make one of those ask again",
    )
    conversation_revoke.add_argument("name")
    conversation_revoke.add_argument("conversation_id")
    conversation_revoke.add_argument(
        "permission_id", help="as listed by conversations permissions"
    )

    artifacts = commands.add_parser("artifacts", help="save a known run artifact by ID")
    artifact_commands = artifacts.add_subparsers(
        dest="artifacts_command",
        required=True,
    )
    artifact_save = artifact_commands.add_parser("save")
    artifact_save.add_argument("name")
    artifact_save.add_argument("artifact_id")
    artifact_save.add_argument("--destination", type=Path)
    artifact_save.add_argument("--filename")

    export_location = commands.add_parser(
        "export-location",
        help="get or change the persistent local export location",
    )
    export_location_commands = export_location.add_subparsers(
        dest="export_location_command",
        required=True,
    )
    export_location_get = export_location_commands.add_parser("get")
    export_location_get.add_argument("name")
    export_location_set = export_location_commands.add_parser("set")
    export_location_set.add_argument("name")
    export_location_set.add_argument("directory", type=Path)
    export_location_reset = export_location_commands.add_parser("reset")
    export_location_reset.add_argument("name")

    delete = commands.add_parser("delete", help="permanently delete an agent")
    delete.add_argument("name")
    delete.add_argument(
        "--yes",
        action="store_true",
        help="confirm agent-home and owned-credential deletion",
    )

    run = commands.add_parser("run", help="run one agent request")
    run.add_argument("name")
    run.add_argument("message")
    run.add_argument(
        "--model",
        help="provider:model override for this invocation only",
    )
    run.add_argument("--base-url")
    run.add_argument("--context-window", type=int)
    run.add_argument("--max-output", type=int)
    run.add_argument(
        "--reasoning-effort",
        help="provider-native reasoning level for this run, such as high",
    )
    run.add_argument("--conversation-id")
    run.add_argument("--files-only", action="store_true")
    run.add_argument("--events-jsonl", action="store_true")
    run.add_argument(
        "--diagnostics-path",
        type=Path,
        help="append payload-free per-call diagnostics to this private JSONL file",
    )
    run.add_argument(
        "--max-cost-usd",
        type=Decimal,
        help=(
            "finite positive estimated model-cost ceiling for this run; a route "
            "with no prices runs under the token limit instead"
        ),
    )

    chat = commands.add_parser(
        "chat",
        help="open the same interactive Textual app as `daita`",
    )
    chat.add_argument("name")
    chat.add_argument("--conversation")

    host = commands.add_parser(
        "host",
        help="run the background Daita host that owns agents, runs and routines",
    )
    host_commands = host.add_subparsers(dest="host_command")
    host_serve = host_commands.add_parser("serve", help="run the host in this process")
    host_serve.add_argument("--root", type=Path, default=argparse.SUPPRESS)
    host_serve.add_argument(
        "--foreground", action="store_true", help="also log to standard error"
    )
    host_serve.add_argument(
        "--log-level", choices=("debug", "info", "warning", "error"), default="info"
    )
    # Set by `daita host start` and the login service: losing the singleton race
    # exits quietly, and the host exits when idle unless the service is installed.
    host_serve.add_argument("--auto", action="store_true", help=argparse.SUPPRESS)
    host_commands.add_parser(
        "start", help="start the host, replacing one of an older version"
    )
    host_commands.add_parser("stop", help="stop the host gracefully")
    host_commands.add_parser(
        "restart", help="stop the host gracefully and start it again"
    )
    host_commands.add_parser("list", help="list every running Daita host")
    host_status = host_commands.add_parser("status", help="show whether the host runs")
    host_status.add_argument("--json", action="store_true", dest="as_json")
    host_logs = host_commands.add_parser("logs", help="print the host log")
    host_logs.add_argument("-f", "--follow", action="store_true")
    host_install = host_commands.add_parser(
        "install", help="run the host as a login service (launchd or systemd)"
    )
    host_install.add_argument(
        "--no-start", action="store_true", help="start it at the next login"
    )
    host_commands.add_parser("uninstall", help="remove the login service")

    diagnostics = commands.add_parser(
        "diagnostics",
        help="summarize a private per-call diagnostics file",
    )
    diagnostic_commands = diagnostics.add_subparsers(
        dest="diagnostics_command", required=True
    )
    diagnostic_summary = diagnostic_commands.add_parser(
        "summary",
        help="group model attempts, tokens and largest tool results by run",
    )
    diagnostic_summary.add_argument("path", type=Path)

    jobs = commands.add_parser(
        "jobs", help="list, inspect, answer or cancel background jobs"
    )
    job_commands = jobs.add_subparsers(dest="jobs_command", required=True)
    job_list = job_commands.add_parser("list")
    job_list.add_argument("name")
    job_list.add_argument(
        "--state", action="append", choices=tuple(item.value for item in JobState)
    )
    job_list.add_argument("--limit", type=int, default=50)
    for command in ("inspect", "cancel"):
        job_command = job_commands.add_parser(command)
        job_command.add_argument("name")
        job_command.add_argument("job_id")
    job_answer = job_commands.add_parser(
        "answer", help="answer a waiting job, or raise the limits it stopped at"
    )
    job_answer.add_argument("name")
    job_answer.add_argument("job_id")
    job_answer.add_argument("text")

    memory = commands.add_parser("memory", help="manage agent memory")
    memory_commands = memory.add_subparsers(dest="memory_command", required=True)
    for command in ("read", "edit"):
        action = memory_commands.add_parser(command)
        action.add_argument("name")
        action.add_argument(
            "--target",
            choices=("memory", "user"),
            default="memory",
        )
    memory_inspect = memory_commands.add_parser(
        "inspect",
        help="inspect bounded global and resource-scoped memory state",
    )
    memory_inspect.add_argument("name")
    memory_set = memory_commands.add_parser("set")
    memory_set.add_argument("name")
    memory_set.add_argument("--target", choices=("memory", "user"), required=True)
    memory_set.add_argument("--file", required=True)

    skills = commands.add_parser("skills", help="manage agent skills")
    skill_commands = skills.add_subparsers(dest="skills_command", required=True)
    skill_list = skill_commands.add_parser("list")
    skill_list.add_argument("name")
    for command in ("show", "edit"):
        action = skill_commands.add_parser(command)
        action.add_argument("name")
        action.add_argument("skill_name")
    skill_save = skill_commands.add_parser("save")
    skill_save.add_argument("name")
    skill_save.add_argument("skill_name")
    skill_save.add_argument("--description", required=True)
    skill_save.add_argument("--instructions-file", required=True)
    skill_delete_parser = skill_commands.add_parser("delete")
    skill_delete_parser.add_argument("name")
    skill_delete_parser.add_argument("skill_name")

    effects = commands.add_parser(
        "effects",
        help="inspect action receipts and record human recovery without replay",
    )
    effect_commands = effects.add_subparsers(dest="effects_command", required=True)
    effect_list = effect_commands.add_parser("list")
    effect_list.add_argument("name")
    effect_list.add_argument("--unresolved", action="store_true")
    effect_list.add_argument("--limit", type=int, default=20)
    effect_list.add_argument("--offset", type=int, default=0)
    effect_inspect = effect_commands.add_parser("inspect")
    effect_inspect.add_argument("name")
    effect_inspect.add_argument("receipt_id")
    effect_resolve = effect_commands.add_parser(
        "resolve", help="review one exact human decision; performs no action"
    )
    effect_resolve.add_argument("name")
    effect_resolve.add_argument("receipt_id")
    effect_resolve.add_argument("--expected-digest", required=True)
    effect_resolve.add_argument(
        "--decision",
        required=True,
        choices=tuple(item.value for item in EffectResolutionDecision),
    )
    effect_resolve.add_argument("--note", required=True)
    effect_resolve.add_argument("--evidence", action="append", default=[])

    routines = commands.add_parser(
        "routines",
        help=(
            "routines: a title, a prompt and a schedule or event; each run asks "
            "before each write or action not allowed in advance (execution requires "
            "an open host)"
        ),
    )
    routine_commands = routines.add_subparsers(
        dest="routines_command",
        required=True,
    )
    routine_list = routine_commands.add_parser("list", help="list routines")
    routine_list.add_argument("name")
    routine_list.add_argument(
        "--state",
        action="append",
        choices=tuple(item.value for item in RoutineState),
    )
    routine_inspect = routine_commands.add_parser(
        "inspect", help="show a routine and its recent occurrences"
    )
    routine_inspect.add_argument("name")
    routine_inspect.add_argument("routine_id")
    for command in ("create", "update"):
        action = routine_commands.add_parser(
            command,
            help=(
                "save a new routine after confirmation; results go to a new "
                "conversation's Inbox"
                if command == "create"
                else "change a routine after confirmation; omitted fields keep "
                "their values"
            ),
        )
        action.add_argument("name")
        if command == "update":
            action.add_argument("routine_id")
            action.add_argument(
                "--expected-revision",
                type=int,
                help="refuse the change if the routine moved past this revision",
            )
        action.add_argument("--title")
        action.add_argument("--prompt", help="what each run should do")
        action.add_argument(
            "--schedule",
            help=(
                'JSON schedule, e.g. \'{"kind": "once", "after_seconds": 480}\', '
                '\'{"kind": "interval", "interval_seconds": 3600, '
                '"anchor_after_seconds": 60}\' or \'{"kind": "calendar", '
                '"timezone": "America/Chicago", "hour": 9, "minute": 0}\', or an '
                'event: \'{"kind": "event", "tool": "data_query", "arguments": '
                '{"source": "Shop", "sql": "SELECT id FROM orders ORDER BY id DESC '
                'LIMIT 100"}, "items": "/rows", "id_fields": ["id"]}\''
            ),
        )
        action.add_argument(
            "--source",
            action="append",
            help="source name or id to use; repeat for more (default: all sources)",
        )
        action.add_argument(
            "--spec",
            type=Path,
            help="JSON file with title, prompt, schedule, sources, "
            "allow_writes, allow_actions and run_immediately; flags override it",
        )
        if command == "create":
            action.add_argument(
                "--run-immediately",
                action="store_true",
                help="also run once now (interval and calendar schedules)",
            )
    for command in ("pause", "resume", "run-now", "disable"):
        action = routine_commands.add_parser(command, help=f"{command} a routine")
        action.add_argument("name")
        action.add_argument("routine_id")
        action.add_argument("expected_revision", type=int)

    work = commands.add_parser(
        "work",
        help="show the work board and inspect or dismiss results",
    )
    work_commands = work.add_subparsers(dest="work_command", required=True)
    work_show = work_commands.add_parser("show")
    work_show.add_argument("name")
    work_show.add_argument(
        "--done-hours",
        type=int,
        default=24,
        help="hours finished work stays in Done (1 to 168)",
    )
    for command in ("inspect", "dismiss"):
        action = work_commands.add_parser(command)
        action.add_argument("name")
        action.add_argument("delivery_id")
    return parser


def _uncounted_cost_notice(
    max_cost_usd: Decimal | None, estimate: CostEstimate
) -> str | None:
    if max_cost_usd is None or estimate.status is CostEstimateStatus.COMPLETE:
        return None
    return (
        "This model route reports no dollar cost, so --max-cost-usd did not "
        "apply; the run's token limit bounded it."
    )


def _absolute_path(path: Path | None) -> Path | None:
    return None if path is None else path.expanduser().absolute()


def _write_event_jsonl(event: AgentEvent) -> None:
    print(
        json.dumps(
            {
                "kind": event.kind.value,
                "occurred_at": event.occurred_at.isoformat(),
                "run_id": event.run_id,
                "conversation_id": event.conversation_id,
                "run_origin": event.run_origin,
                "data": event.data.to_dict(),
            },
            sort_keys=True,
        ),
        file=sys.stderr,
    )


class _RunEvents:
    """Collect user-run events from the host stream and write one run's in order.

    The stream carries every run of the agent, and this run's id is known only
    once it returns, so its events are written then, before the result.
    """

    def __init__(self) -> None:
        self._events: dict[str, list[AgentEvent]] = {}
        self._completed: set[str] = set()
        self._changed = asyncio.Event()

    def observe(self, event: AgentEvent) -> None:
        if not event.started_by_person:
            return
        self._events.setdefault(event.run_id, []).append(event)
        if event.kind is AgentEventKind.RUN_COMPLETED:
            self._completed.add(event.run_id)
            self._changed.set()

    async def write(self, run_id: str, timeout: float = 10.0) -> None:
        # run() returns on the run's state, which can overtake its last events;
        # a stream that never delivers them still leaves what did arrive.
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(timeout):
                while run_id not in self._completed:
                    self._changed.clear()
                    await self._changed.wait()
        for event in self._events.pop(run_id, ()):
            _write_event_jsonl(event)


def _model_configuration(
    model_id: str,
    *,
    base_url: str | None = None,
    context_window: int | None = None,
    max_output: int | None = None,
    reasoning_effort: str | None = None,
) -> tuple[ManagedModelProvider, ModelProfile]:
    if (context_window is None) != (max_output is None):
        raise ValueError("--context-window and --max-output must be supplied together")
    reviewed_profile = reviewed_model_profile(model_id)
    provider_max_output = (
        max_output
        if max_output is not None
        else (
            reviewed_profile.max_output_tokens
            if reviewed_profile is not None
            else 1_024
        )
    )
    provider = create_llm_provider(
        model_id,
        base_url=base_url,
        max_output_tokens=provider_max_output,
        reasoning_effort=reasoning_effort,
    )
    profile = _provider_profile(provider)
    if context_window is None:
        return provider, profile
    assert max_output is not None
    if (
        context_window > profile.context_window_tokens
        or max_output > profile.max_output_tokens
    ):
        raise ValueError(
            "explicit token limits cannot exceed the reviewed or provider-owned "
            "model profile"
        )
    return provider, ModelProfile(
        id=profile.id,
        context_window_tokens=context_window,
        max_output_tokens=max_output,
        supports_tools=profile.supports_tools,
        supports_parallel_tools=profile.supports_parallel_tools,
        supports_streaming=profile.supports_streaming,
    )


def _provider_profile(provider: ManagedModelProvider) -> ModelProfile:
    """Resolve only reviewed or explicit provider-owned model facts."""

    profile = reviewed_model_profile(provider.provider_id)
    if profile is None:
        owned_profile = getattr(provider, "model_profile", None)
        if isinstance(owned_profile, ModelProfile):
            profile = owned_profile
    if profile is None or profile.id != provider.provider_id:
        raise ValueError(
            "unreviewed models must be configured in the interactive terminal "
            "to prove tool support and establish explicit hard token limits"
        )
    return profile


async def _close_cli_resources(
    *,
    agent: Agent | None,
    provider: ManagedModelProvider | None,
) -> None:
    """Release caller-owned CLI resources while preserving the first failure."""

    first_error: BaseException | None = None
    if agent is not None:
        try:
            await agent.close()
        except BaseException as error:
            first_error = error
    if provider is not None:
        try:
            await provider.close()
        except BaseException as error:
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error


def _require_chat_terminal() -> None:
    streams = (sys.stdin, sys.stdout, sys.stderr)
    if not all(stream.isatty() for stream in streams):
        raise RuntimeError(
            "chat requires an interactive terminal on stdin, stdout, and stderr"
        )


def _require_terminal_application() -> None:
    streams = (sys.stdin, sys.stdout, sys.stderr)
    if not all(stream.isatty() for stream in streams):
        raise RuntimeError("daita requires interactive stdin, stdout, and stderr")


def _read_input_document(location: str) -> str:
    if location == "-":
        return sys.stdin.read()
    return Path(location).read_text(encoding="utf-8")


DEFAULT_EDITOR = "nano"


def _editor_command() -> list[str]:
    # nano ships with macOS and most Linux, and is easier to leave than vi.
    value = os.environ.get("EDITOR", "").strip() or DEFAULT_EDITOR
    try:
        command = shlex.split(value)
    except ValueError as error:
        raise RuntimeError(
            "$EDITOR is malformed; set it to a valid editor command"
        ) from error
    if not command:
        raise RuntimeError("$EDITOR is empty; set it to an available editor command")
    return command


def _editor_temporary_directory(agent_home: Path) -> Path:
    home = agent_home.resolve(strict=True)
    candidates = (Path(tempfile.gettempdir()), Path("/tmp"))
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved != home and home not in resolved.parents:
            return resolved
    raise RuntimeError("no temporary directory is available outside the agent home")


def _edit_document(seed: str, *, agent_home: Path) -> str:
    command = _editor_command()
    temporary_directory = _editor_temporary_directory(agent_home)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="daita-edit-",
            suffix=".md",
            delete=False,
            dir=temporary_directory,
        ) as temporary:
            temporary.write(seed)
            temporary_path = Path(temporary.name)
        try:
            completed = subprocess.run(
                [*command, str(temporary_path)],
                check=False,
            )
        except FileNotFoundError as error:
            raise RuntimeError(
                f"$EDITOR command is unavailable: {command[0]}"
            ) from error
        if completed.returncode != 0:
            raise RuntimeError(
                f"$EDITOR exited with status {completed.returncode}; no changes were saved"
            )
        return temporary_path.read_text(encoding="utf-8")
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def _render_skill_editor_document(
    name: str,
    description: str,
    instructions: str,
) -> str:
    return f"# {name}\n\n{description}\n\n## Instructions\n\n{instructions}\n"


def _parse_skill_editor_document(name: str, text: str) -> tuple[str, str]:
    prefix = f"# {name}\n\n"
    marker = "\n\n## Instructions\n\n"
    if not text.startswith(prefix) or not text.endswith("\n"):
        raise ValueError(
            "edited skill must keep the exact '# <name>' header and final newline"
        )
    body = text[len(prefix) : -1]
    if body.count(marker) != 1:
        raise ValueError(
            "edited skill must contain exactly one '## Instructions' section"
        )
    description, instructions = body.split(marker, 1)
    return description, instructions


async def _read_memory_target(agent: Agent, target: str) -> str:
    if target == "memory":
        return await agent.read_memory()
    return await agent.read_user_profile()


async def _set_memory_target(agent: Agent, target: str, content: str) -> None:
    if target == "memory":
        await agent.set_memory(content)
    else:
        await agent.set_user_profile(content)


async def _edit_memory_target(agent: Agent, target: str) -> None:
    current = await _read_memory_target(agent, target)
    edited = _edit_document(current, agent_home=agent.home)
    await _set_memory_target(agent, target, edited)


async def _edit_skill(agent: Agent, name: str) -> bool:
    skill = await agent.read_skill(name)
    if skill is None:
        raise ValueError(f"skill not found: {name}")
    document = _render_skill_editor_document(
        name,
        skill.description,
        skill.instructions,
    )
    edited = _edit_document(document, agent_home=agent.home)
    description, instructions = _parse_skill_editor_document(name, edited)
    return await agent.save_skill(name, description, instructions)


async def _prompt_for_exact_approval(
    request: ApprovalRequest,
) -> ApprovalDecision | SecretApproval:
    from .tui.projection import approval_review_document

    document, reviewable = approval_review_document(
        tool_name=request.tool_name,
        capability_id=request.capability_id,
        arguments_text=request.render_arguments_for_review(),
        reason=request.reason,
    )
    if not reviewable or document is None:
        print("Approval unavailable: exact details cannot be safely reviewed.")
        return ApprovalDecision.DENY
    print("Approval required")
    print()
    print(document)
    while True:
        try:
            # Off the event loop, so a host client keeps reading its stream.
            answer = await asyncio.to_thread(
                input, "Approve this exact change once? [y/n]"
            )
        except EOFError:
            print()
            return ApprovalDecision.DENY
        normalized = answer.strip().casefold()
        if normalized == "y":
            if request.secret_label is None:
                return ApprovalDecision.APPROVE
            # Never echoed; it goes to the keychain, not to the model.
            secret = await asyncio.to_thread(
                getpass.getpass, f"{request.secret_label}: "
            )
            if not secret.strip():
                print("Nothing entered; not approved.")
                return ApprovalDecision.DENY
            return SecretApproval(secret)
        if normalized == "n":
            return ApprovalDecision.DENY
        print("Enter y to approve or n to deny.")


def _state_root(root: Path | None) -> Path:
    state_root = (
        (Path.home() / ".daita")
        if root is None
        else Path(os.path.abspath(os.fspath(root))).resolve(strict=False)
    )
    return state_root.resolve(strict=False)


def _resolve_cli_workspace(args: argparse.Namespace) -> LocalWorkspace:
    sensitivity = ModelSensitivity(args.workspace_sensitivity)
    explicit = args.workspace
    if explicit is not None:
        return LocalWorkspace(
            explicit,
            sensitivity=sensitivity,
            access=LocalFileAccess.COMPUTER,
        )

    return LocalWorkspace(
        working_directory(Path.cwd().resolve(strict=True), _state_root(args.root)),
        sensitivity=sensitivity,
        access=LocalFileAccess.COMPUTER,
    )


def _host_workspace(workspace: LocalWorkspace) -> None:
    # The same access as the folder in use: the default access refuses the home folder.
    default = LocalWorkspace(workspace.root, access=workspace.access)
    if workspace.sensitivity is not default.sensitivity:
        raise ValueError(
            f"--workspace-sensitivity {workspace.sensitivity.value} needs --no-host: "
            "the Daita host opens folders at the default sensitivity"
        )


async def _open_agent(
    args: argparse.Namespace,
    workspace: LocalWorkspace,
    library: Mapping[str, typing.Any],
    *,
    observer: AgentObserver | None = None,
    approval_handler: ApprovalHandler | None = None,
) -> Agent:
    """Open the agent through the Daita host, or in this process with --no-host.

    ``library`` holds the in-process composition; it never crosses the socket.
    """

    if args.no_host:
        return await Agent.open(
            args.name, workspace=workspace, root=args.root, **library
        )
    from .host.client import RemoteAgent

    _host_workspace(workspace)
    remote = await RemoteAgent.open(
        args.name,
        workspace=workspace,
        root=args.root,
        observer=observer,
        approval_handler=approval_handler,
    )
    # RemoteAgent mirrors every Agent member the CLI calls.
    return typing.cast(Agent, remote)


async def _list_agents(args: argparse.Namespace) -> tuple[str, ...]:
    if args.no_host:
        return await Agent.list(root=args.root)
    from .host.client import RemoteAgent

    return await RemoteAgent.list(root=args.root)


async def _create_agent(args: argparse.Namespace, workspace: LocalWorkspace) -> Agent:
    if args.no_host:
        return await Agent.create(args.name, workspace=workspace, root=args.root)
    from .host.client import RemoteAgent

    _host_workspace(workspace)
    created = await RemoteAgent.create(args.name, workspace=workspace, root=args.root)
    return typing.cast(Agent, created)


async def _delete_agent(args: argparse.Namespace) -> None:
    if args.no_host:
        await Agent.delete(args.name, root=args.root)
        return
    from .host.client import RemoteAgent

    # The host closes the agent first if it holds it.
    await RemoteAgent.delete(args.name, root=args.root)


def _read_demo_marker(marker: Path) -> str | None:
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    agent_id = value.get("agent_id") if isinstance(value, dict) else None
    return agent_id if isinstance(agent_id, str) else None


def _write_demo_marker(marker: Path, agent_id: str) -> None:
    temporary = marker.with_name(f".{marker.name}.{os.getpid()}.partial")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        json.dump({"agent_id": agent_id}, file)
    os.replace(temporary, marker)


async def _demo(
    args: argparse.Namespace, workspace: LocalWorkspace
) -> dict[str, object]:
    """Set up the demo agent over the built-in sample data.

    The demo agent is the only agent this touches. Its id is recorded beside
    the sample data, so an unrelated agent that happens to be named ``demo`` is
    never reused, reset or deleted.
    """

    from .sample_data import (
        LEARN_EXAMPLE,
        SAMPLE_AS_OF,
        SAMPLE_DATABASE_FILENAME,
        SUGGESTED_QUESTIONS,
        build_sample_database,
    )

    directory = _state_root(args.root) / "demo"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = directory.resolve(strict=True)
    database = directory / SAMPLE_DATABASE_FILENAME
    marker = directory / _DEMO_MARKER
    agent: Agent | None = None
    try:
        if args.name in await _list_agents(args):
            agent = await _open_agent(args, workspace, {})
            if agent.id != _read_demo_marker(marker):
                raise ValueError(
                    f"an agent named {args.name!r} already exists and was not "
                    "created by `daita demo`; it was left unchanged. To replace "
                    f"it, run `daita delete {args.name} --yes`, then `daita demo`"
                )
            if args.reset:
                await agent.close()
                agent = None
                await _delete_agent(args)
        if args.reset:
            marker.unlink(missing_ok=True)
            database.unlink(missing_ok=True)
        if not database.exists():
            await asyncio.to_thread(build_sample_database, database)
        if agent is None:
            agent = await _create_agent(args, workspace)
            _write_demo_marker(marker, agent.id)
        source = next(
            (
                item
                for item in await agent.list_sources()
                if item.active
                and item.adapter_id == "sqlite"
                and item.configuration.get("path") == str(database)
            ),
            None,
        )
        if source is None:
            source = await agent.connect_source("sqlite", {"path": str(database)})
        open_command = ["daita", "chat", args.name]
        if args.root is not None:
            open_command[1:1] = ["--root", str(args.root)]
        return {
            "agent": args.name,
            "agent_id": agent.id,
            "source": source.display_name,
            "database": str(database),
            "data_as_of": SAMPLE_AS_OF.isoformat(),
            "model_configured": agent.model_profile is not None,
            "open_command": shlex.join(open_command),
            "questions": list(SUGGESTED_QUESTIONS),
            "learn_example": LEARN_EXAMPLE,
        }
    finally:
        if agent is not None:
            await agent.close()


def _demo_guide(result: Mapping[str, object]) -> str:
    questions = result["questions"]
    assert isinstance(questions, list)
    lines = [
        f"Demo agent {result['agent']!r} is ready with the read-only source "
        f"{result['source']!r}: a fictional business with data up to "
        f"{result['data_as_of']}.",
        f"Sample data: {result['database']}",
        "Your other agents and sources were not changed.",
        "",
        f"Open it:  {result['open_command']}",
    ]
    if not result["model_configured"]:
        lines.append(
            "It has no model yet: the app's checklist and /model set one up "
            "(a provider key, a supported subscription or Ollama)."
        )
    lines += ["", "Then try:"]
    lines += [f"  {index}. {text}" for index, text in enumerate(questions, start=1)]
    lines += [
        "",
        "Teach it a business term:",
        f"  {result['learn_example']}",
        "",
        "Start over any time with `daita demo --reset`.",
    ]
    return "\n".join(lines)


def _routine_intent(args: argparse.Namespace) -> RoutineIntent:
    """Read one routine from a small spec file and flags; flags win."""

    document: dict[str, object] = {}
    if args.spec is not None:
        try:
            value = json.loads(args.spec.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"routine spec is not valid JSON: {error.msg}") from error
        document.update(_object_mapping(value, "routine spec"))
    if args.schedule is not None:
        try:
            document["schedule"] = json.loads(args.schedule)
        except json.JSONDecodeError as error:
            raise ValueError(f"--schedule is not valid JSON: {error.msg}") from error
    for name in ("title", "prompt"):
        if getattr(args, name) is not None:
            document[name] = getattr(args, name)
    if args.source:
        document["sources"] = args.source
    if getattr(args, "run_immediately", False):
        document["run_immediately"] = True
    return RoutineIntent.from_mapping(document)


def _object_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON object")
    return value


async def _execute(args: argparse.Namespace) -> object:
    if args.command == "state":
        status = await Agent.inspect_home(args.name, root=args.root)
        return {
            "current_revision": status.current_revision,
            "found_revision": status.found_revision,
            "minimum_supported_revision": status.minimum_supported_revision,
            "recovery_required": status.recovery_required,
            "source_kind": status.source_kind,
            "upgrade_required": status.upgrade_required,
        }
    if args.command == "delete":
        if not args.yes:
            raise ValueError("delete requires --yes")
        await _delete_agent(args)
        return {"name": args.name, "deleted": True}
    if args.command == "diagnostics":
        return {"runs": summarize_diagnostics(args.path)}
    workspace = _resolve_cli_workspace(args)
    if args.command == "demo":
        return await _demo(args, workspace)
    if args.command == "create":
        agent = await _create_agent(args, workspace)
        try:
            return {"agent_id": agent.id, "name": agent.name, "home": str(agent.home)}
        finally:
            await agent.close()
    if args.command == "host":
        raise ValueError(
            "choose a host command: start, stop, restart, status, list, logs, "
            "install, uninstall or serve"
        )
    if args.command == "jobs":
        agent = await _open_agent(args, workspace, {"config": AgentConfig()})
        try:
            if args.jobs_command == "list":
                job_states = frozenset(JobState(item) for item in (args.state or ()))
                jobs = await agent.list_jobs(states=job_states, limit=args.limit)
                return [job_payload(job, detailed=False) for job in jobs]
            if args.jobs_command == "inspect":
                job = await agent.inspect_job(args.job_id)
                return None if job is None else job_payload(job, detailed=True)
            if args.jobs_command == "answer":
                job = await agent.answer_job(args.job_id, args.text)
                return job_payload(job, detailed=False)
            cancelled = await agent.cancel_job(args.job_id)
            return None if cancelled is None else job_payload(cancelled, detailed=False)
        finally:
            await agent.close()
    if args.command == "detach":
        if not args.yes:
            raise ValueError("detach requires --yes")
        agent = await _open_agent(args, workspace, {"config": AgentConfig()})
        try:
            detached_source = await agent.detach(args.source_id)
            return {
                "source_id": detached_source.id,
                "name": detached_source.display_name,
                "detached": True,
            }
        finally:
            await agent.close()
    if args.command == "conversations":
        if args.conversations_command == "clear" and not args.yes:
            raise ValueError("conversations clear requires --yes")
        agent = await _open_agent(args, workspace, {"config": AgentConfig()})
        try:
            if args.conversations_command == "permissions":
                return [
                    _permission_mapping(item)
                    for item in await agent.conversation_permissions(
                        args.conversation_id
                    )
                ]
            if args.conversations_command == "revoke":
                if not await agent.revoke_conversation_permission(
                    args.conversation_id, args.permission_id
                ):
                    raise ValueError("the conversation does not hold that permission")
                return {"permission_id": args.permission_id, "revoked": True}
            return {
                "name": args.name,
                "cleared_runs": await agent.clear_conversations(),
            }
        finally:
            await agent.close()
    if args.command == "run":
        if args.model is None and any(
            value is not None
            for value in (
                args.base_url,
                args.context_window,
                args.max_output,
                args.reasoning_effort,
            )
        ):
            raise ValueError(
                "--base-url, --context-window, --max-output, and "
                "--reasoning-effort require --model"
            )
        local = tuple(
            flag
            for flag, value in (
                ("--model", args.model),
                ("--max-cost-usd", args.max_cost_usd),
                ("--diagnostics-path", args.diagnostics_path),
            )
            if value is not None
        )
        if local and not args.no_host:
            raise ValueError(
                f"{', '.join(local)}: only with --no-host; the Daita host runs "
                "the agent with its saved model settings"
            )
        provider: ManagedModelProvider | None = None
        run_agent: Agent | None = None
        events = _RunEvents() if args.events_jsonl and not args.no_host else None
        try:
            if not args.no_host:
                # No approval handler: this client answers no cards, and the
                # run itself refuses approvals as one-shot.
                run_agent = await _open_agent(
                    args,
                    workspace,
                    {},
                    observer=None if events is None else events.observe,
                )
            else:
                library: dict[str, object] = {
                    "observer": _write_event_jsonl if args.events_jsonl else None,
                    "diagnostics_path": _absolute_path(args.diagnostics_path),
                    # Changes only the cost limit; the saved limits keep the rest.
                    "limits": (
                        None
                        if args.max_cost_usd is None
                        else {"max_estimated_cost_usd": args.max_cost_usd}
                    ),
                }
                if args.model is not None:
                    provider, profile = _model_configuration(
                        args.model,
                        base_url=args.base_url,
                        context_window=args.context_window,
                        max_output=args.max_output,
                        reasoning_effort=args.reasoning_effort,
                    )
                    library.update(model=provider, model_profile=profile)
                run_agent = await _open_agent(args, workspace, library)
            try:
                result = (
                    await run_agent.run(
                        args.message,
                        conversation_id=args.conversation_id,
                        files_only=True,
                        unattended=True,
                    )
                    if args.files_only
                    else await run_agent.run(
                        args.message,
                        conversation_id=args.conversation_id,
                        unattended=True,
                    )
                )
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is None or task.cancelling():
                    raise
                # The host ended the run: it shut down, or a question expired.
                raise RuntimeError(
                    "the run was interrupted in the Daita host"
                ) from None
            if events is not None:
                await events.write(result.run_id)
            transcript = await run_agent.transcript(result.run_id)
            analysis = await run_agent.analysis_usage(result.run_id)
            return {
                "run_id": result.run_id,
                "conversation_id": result.conversation_id,
                "status": result.kind.value,
                "reason": result.reason,
                "text": result.final_text,
                "steps": result.steps,
                "analysis_usage": analysis,
                "model_usage": {
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                    "cost_usd": (
                        None
                        if result.usage.cost_estimate.amount_usd is None
                        else str(result.usage.cost_estimate.amount_usd)
                    ),
                },
                "notice": (
                    _uncounted_cost_notice(
                        args.max_cost_usd, result.usage.cost_estimate
                    )
                    if result.kind.value == "completed"
                    else run_failure_notice(result, transcript)
                ),
                "tool_results": tuple(
                    {
                        "call_id": call.id,
                        "tool_name": call.name,
                        "is_error": None if outcome is None else outcome.is_error,
                        "summary": (
                            None if outcome is None else tool_outcome_summary(outcome)
                        ),
                    }
                    for call, outcome in transcript.tool_pairs
                ),
                "artifacts": tuple(
                    artifact_ref_to_mapping(item) for item in result.artifacts
                ),
                "artifact_deliveries": tuple(
                    artifact_delivery_receipt_to_mapping(item)
                    for item in result.artifact_deliveries
                ),
            }
        finally:
            await _close_cli_resources(agent=run_agent, provider=provider)
    if args.command == "chat":
        return await run_terminal_application(
            root=args.root,
            workspace=workspace,
            agent_name=args.name,
            conversation_id=args.conversation,
        )
    agent = await _open_agent(
        args,
        workspace,
        {"approval_handler": _prompt_for_exact_approval},
        approval_handler=_prompt_for_exact_approval,
    )
    owned_mcp_credential: SecretReference | None = None
    try:
        if args.command == "effects":
            if args.effects_command == "list":
                return [
                    _effect_receipt_mapping(item)
                    for item in await agent.list_effects(
                        unresolved_only=args.unresolved,
                        limit=args.limit,
                        offset=args.offset,
                    )
                ]
            effect: EffectReceipt | None
            if args.effects_command == "resolve":
                effect = await agent.resolve_effect(
                    args.receipt_id,
                    expected_digest=args.expected_digest,
                    decision=EffectResolutionDecision(args.decision),
                    note=args.note,
                    evidence_references=tuple(args.evidence),
                )
            else:
                effect = await agent.inspect_effect(args.receipt_id)
                if effect is None:
                    raise ValueError("effect receipt not found")
            return _effect_receipt_mapping(effect)
        if args.command == "artifacts":
            receipt = await agent.save_artifact(
                args.artifact_id,
                args.destination,
                filename=args.filename,
            )
            return artifact_delivery_receipt_to_mapping(receipt)
        if args.command == "export-location":
            if args.export_location_command == "get":
                destination = await agent.export_destination()
            elif args.export_location_command == "set":
                destination = await agent.set_export_destination(args.directory)
            else:
                destination = await agent.reset_export_destination()
            return artifact_destination_to_mapping(destination)
        if args.command == "attach":
            adapter_id, settings, source_credential = _source_from_attach_args(args)
            registration = await agent.connect_source(
                adapter_id,
                settings,
                credential=source_credential,
                name=args.source_name,
            )
            try:
                connection = connection_facts(await agent.check_source(registration.id))
            except Exception:
                # The source is attached; a failed check only leaves it unconfirmed.
                connection = {"reachable": False}
            return {
                "source_id": registration.id,
                "adapter": registration.adapter_id,
                "name": registration.display_name,
                "connection": connection,
            }
        if args.command == "mcp":
            if args.mcp_command in {"inspect", "attach"}:
                mcp_authentication = _mcp_authentication(
                    args.bearer_env, args.bearer_ref
                )
                if args.bearer_prompt:
                    credential = await asyncio.to_thread(
                        getpass.getpass, "MCP bearer token: "
                    )
                    owned_mcp_credential = await agent.store_mcp_bearer(credential)
                    credential = ""
                    mcp_authentication = MCPAuthentication.bearer(owned_mcp_credential)
            if args.mcp_command == "inspect":
                inspection = await agent.inspect_mcp_server(
                    endpoint=args.endpoint,
                    authentication=mcp_authentication,
                )
                return _mcp_inspection_mapping(inspection)
            if args.mcp_command == "attach":
                if any(len(item) not in {1, 4} for item in args.tool):
                    raise ValueError(
                        "--tool requires REMOTE or REMOTE ALIAS DESCRIPTION RESULT_SENSITIVITY"
                    )
                selections = tuple(
                    (
                        MCPToolSelection(item[0])
                        if len(item) == 1
                        else MCPToolSelection(
                            item[0],
                            item[1],
                            item[2],
                            result_sensitivity=ModelSensitivity(item[3]),
                        )
                    )
                    for item in args.tool
                )
                attached_status = await agent.attach_mcp_server(
                    endpoint=args.endpoint,
                    authentication=mcp_authentication,
                    maximum_outbound_sensitivity=ModelSensitivity(
                        args.maximum_outbound_sensitivity
                    ),
                    selections=selections,
                    binding_id=args.binding_id,
                )
                return _mcp_status_mapping(attached_status)
            if args.mcp_command == "status":
                statuses = await agent.list_mcp_servers()
                if args.binding_id is not None:
                    statuses = tuple(
                        status
                        for status in statuses
                        if status.binding.binding_id == args.binding_id
                    )
                    if not statuses:
                        raise ValueError("MCP binding does not exist")
                return [_mcp_status_mapping(status) for status in statuses]
            if args.mcp_command == "refresh":
                return _mcp_status_mapping(
                    await agent.refresh_mcp_server(args.binding_id)
                )
            if not args.yes:
                raise ValueError("mcp revoke requires --yes")
            return _mcp_status_mapping(await agent.revoke_mcp_server(args.binding_id))
        if args.command == "relational-write-readiness":
            readiness_result = await agent.relational_write_readiness(
                args.source_id, args.table
            )
            return {
                "readiness": readiness_result.to_mapping(),
                "guidance": (
                    "Apply any role or grant remediation externally; Daita does "
                    "not accept administrator credentials."
                ),
            }
        if args.command == "memory":
            if args.memory_command == "read":
                return {
                    "target": args.target,
                    "content": await _read_memory_target(agent, args.target),
                }
            if args.memory_command == "inspect":
                return {
                    "global_memory": await agent.read_memory(),
                    "annotations": [
                        {
                            "id": view.annotation.id,
                            "kind": view.annotation.kind.value,
                            "state": view.state.value,
                            "source_ids": view.annotation.subject.source_ids,
                            "resource_ids": view.annotation.subject.resource_ids,
                            "field_count": len(view.annotation.subject.fields),
                            "stale_reasons": view.stale_reasons,
                            "conflicting_ids": view.conflicting_ids,
                            "duplicate_ids": view.duplicate_ids,
                            "duplicate_of_id": view.duplicate_of_id,
                            "superseded_by_id": view.superseded_by_id,
                            "requires_revalidation": view.requires_revalidation,
                        }
                        for view in await agent.list_semantic_annotations()
                    ],
                }
            if args.memory_command == "edit":
                await _edit_memory_target(agent, args.target)
                return {"target": args.target, "updated": True}
            content = _read_input_document(args.file)
            await _set_memory_target(agent, args.target, content)
            return {"target": args.target, "updated": True}
        if args.command == "skills":
            if args.skills_command == "list":
                return [
                    {"name": skill.name, "description": skill.description}
                    for skill in await agent.list_skills()
                ]
            if args.skills_command == "show":
                skill = await agent.read_skill(args.skill_name)
                if skill is None:
                    raise ValueError(f"skill not found: {args.skill_name}")
                return {
                    "name": skill.name,
                    "description": skill.description,
                    "instructions": skill.instructions,
                }
            if args.skills_command == "edit":
                changed = await _edit_skill(agent, args.skill_name)
                return {"name": args.skill_name, "changed": changed}
            if args.skills_command == "save":
                instructions = _read_input_document(args.instructions_file)
                changed = await agent.save_skill(
                    args.skill_name,
                    args.description,
                    instructions,
                )
                return {"name": args.skill_name, "changed": changed}
            deleted = await agent.delete_skill(args.skill_name)
            return {"name": args.skill_name, "deleted": deleted}
        if args.command == "work":
            if args.work_command == "show":
                return work_board_projection(
                    await agent.work_board(done_window=timedelta(hours=args.done_hours))
                )
            if args.work_command == "inspect":
                delivery_inspection = await agent.inspect_delivery(args.delivery_id)
                if delivery_inspection is None:
                    raise ValueError("delivery not found")
                return delivery_inspection_projection(delivery_inspection)
            dismissed = await agent.acknowledge_delivery(args.delivery_id)
            if dismissed is None:
                raise ValueError("delivery not found")
            return delivery_view_projection(dismissed)
        if args.command == "routines":
            if args.routines_command == "list":
                states = frozenset(RoutineState(item) for item in (args.state or ()))
                return [
                    {
                        "routine_id": item.routine_id,
                        "title": item.title,
                        "state": item.state.value,
                        "schedule_kind": item.schedule_kind.value,
                        "next_due_at": (
                            None
                            if item.next_due_at is None
                            else item.next_due_at.isoformat()
                        ),
                        "revision": item.revision,
                        "occurrence_count": item.occurrence_count,
                        "consecutive_failures": item.consecutive_failures,
                        "check_failure_code": item.check_failure_code,
                    }
                    for item in await agent.list_routines(states=states, limit=None)
                ]
            if args.routines_command == "inspect":
                routine_inspection = await agent.inspect_routine(args.routine_id)
                if routine_inspection is None:
                    raise ValueError("routine not found")
                return routine_inspection_projection(routine_inspection)
            if args.routines_command == "create":
                return routine_projection(
                    await agent.create_routine(
                        _routine_intent(args),
                        confirmation_handler=_prompt_for_exact_approval,
                    )
                )
            if args.routines_command == "update":
                return routine_projection(
                    await agent.update_routine(
                        args.routine_id,
                        _routine_intent(args),
                        expected_revision=args.expected_revision,
                        confirmation_handler=_prompt_for_exact_approval,
                    )
                )
            routine_control = {
                "pause": agent.pause_routine,
                "resume": agent.resume_routine,
                "run-now": agent.run_routine_now,
                "disable": agent.disable_routine,
            }[args.routines_command]
            return routine_projection(
                await routine_control(
                    args.routine_id,
                    expected_revision=args.expected_revision,
                )
            )
        listing = []
        registry = SourceTypeRegistry()
        for item in await agent.list_sources():
            unavailable = registry.unavailable_reason(item.adapter_id)
            catalog = await agent.catalog_status(item.id) if item.active else None
            listing.append(
                {
                    "source_id": item.id,
                    "adapter": item.adapter_id,
                    "name": item.display_name,
                    "active": item.active,
                    "status": None if catalog is None else catalog.state.value,
                    "checked_at": (
                        None
                        if catalog is None or catalog.checked_at is None
                        else catalog.checked_at.isoformat()
                    ),
                    "described": None if catalog is None else catalog.described,
                    "total": None if catalog is None else catalog.resources,
                    "unavailable": unavailable,
                }
            )
        return listing
    finally:
        try:
            if owned_mcp_credential is not None and not any(
                status.binding.authentication.secret_reference == owned_mcp_credential
                for status in await agent.list_mcp_servers()
            ):
                await agent.delete_mcp_bearer(owned_mcp_credential)
        finally:
            await agent.close()


# Older attach flags, kept because people script them: flag -> (setting, repeats).
# A flag whose setting the chosen type does not have is ignored, as before.
_ATTACH_SETTING_ALIASES: dict[str, tuple[str, bool]] = {
    "--host": ("host", False),
    "--port": ("port", False),
    "--database": ("database", False),
    "--username": ("username", False),
    "--schema": ("schemas", True),
    "--ssl-mode": ("ssl_mode", False),
    "--url": ("url", False),
    "--auth": ("auth", False),
    "--auth-name": ("auth_name", False),
    "--post-path": ("post_paths", True),
    "--download-host": ("download_hosts", True),
    "--requests-per-minute": ("requests_per_minute", False),
}


def _attach_fields_help() -> str:
    """Each type's settings, read from its connect form."""

    lines = ["settings by source type:"]
    for source_type in SourceTypeRegistry().types():
        form = source_type.connect
        if form is None:
            continue
        lines.append(f"  {source_type.adapter_id} ({source_type.label}):")
        for key, item in form.fields.items():
            if item.kind.value == "secret":
                lines.append(
                    f"    credential  {item.title}, via --credential-env or "
                    "--credential-ref"
                )
                continue
            facts = [item.kind.value]
            if key in form.required:
                facts.append("required")
            if item.kind.value == "enum":
                facts.append(
                    "one of " + ", ".join(map(str, form.settings[key]["enum"]))  # type: ignore[call-overload]
                )
            if item.default not in (None, [], ""):
                shown = item.default
                if isinstance(shown, list):
                    shown = ",".join(map(str, shown))
                elif isinstance(shown, bool):
                    shown = str(shown).lower()
                facts.append(f"default {shown}")
            if item.visible_when:
                facts.append(
                    "only with "
                    + ", ".join(
                        f"{name}={'|'.join(map(str, values))}"
                        for name, values in item.visible_when.items()
                    )
                )
            lines.append(f"    {key}  {item.title} ({'; '.join(facts)})")
    return "\n".join(lines)


def _source_from_attach_args(
    args: argparse.Namespace,
) -> tuple[str, dict[str, object], SecretReference | None]:
    """The source type, its form settings and credential, from attach flags."""

    registry = SourceTypeRegistry()
    if (unavailable := registry.unavailable_reason(args.kind)) is not None:
        raise ValueError(unavailable)
    source_type = registry.get(args.kind)
    form = None if source_type is None else source_type.connect
    if form is None:
        raise ValueError(f"attach {args.kind} has no command-line form")
    typed: dict[str, list[str]] = {}
    for flag, (key, _many) in _ATTACH_SETTING_ALIASES.items():
        value = getattr(args, f"alias_{key}", None)
        if value is not None and key in form.fields:
            typed.setdefault(key, []).extend(
                value if isinstance(value, list) else [value]
            )
    for item in args.settings or ():
        key, separator, value = item.partition("=")
        key = key.strip()
        if not separator or not key:
            raise ValueError(f"--set takes KEY=VALUE, not {item!r}")
        if key not in form.fields:
            raise ValueError(f"attach {args.kind} has no setting {key!r}")
        typed.setdefault(key, []).append(value)
    paths = [key for key, item in form.fields.items() if item.kind.value == "path"]
    if args.path is not None:
        if len(paths) != 1:
            raise ValueError(f"attach {args.kind} takes no path")
        typed.setdefault(paths[0], []).append(os.fspath(args.path))
    entered: dict[str, object] = {}
    for key, values in typed.items():
        item = form.fields[key]
        if item.kind.value == "secret":
            raise ValueError(
                f"{key} is the credential: pass it with --credential-env or "
                "--credential-ref"
            )
        if item.kind.value != "list" and len(values) > 1:
            raise ValueError(f"attach {args.kind} takes one {key}")
        entered[key] = form.parse_text(
            key, values if item.kind.value == "list" else values[0]
        )
    settings = form.settings_from(entered)
    missing = form.missing(settings)
    if missing:
        raise ValueError(
            f"attach {args.kind} requires "
            + ", ".join(_attach_flag(key, paths) for key in missing)
        )
    reference = args.credential_ref or args.secret_ref
    environment = args.credential_env or args.password_env
    if reference is not None and environment is not None:
        raise ValueError("give the credential once")
    if (reference or environment) and form.credential_label is None:
        raise ValueError(f"attach {args.kind} takes no credential")
    credential = (
        SecretReference.parse(reference)
        if reference is not None
        else None if environment is None else SecretReference.environment(environment)
    )
    return args.kind, settings, credential


def _attach_flag(key: str, paths: list[str]) -> str:
    if paths == [key]:
        return "a path"
    flag = next(
        (
            flag
            for flag, (setting, _) in _ATTACH_SETTING_ALIASES.items()
            if setting == key
        ),
        None,
    )
    return flag or f"--set {key}=VALUE"


def _host_command(args: argparse.Namespace) -> int:
    from .host import service
    from .host.paths import host_paths
    from .host.supervise import (
        HostStartError,
        ensure_host,
        host_is_newer,
        host_status,
        log_tail,
        outdated_message,
        running_hosts,
        start_host,
        stop_host,
    )

    paths = host_paths(args.root)
    if args.host_command == "serve":
        return _serve_host(args, paths)
    if args.host_command == "install":
        for note in service.install(paths, start=not args.no_start):
            print(note)
        return 0
    if args.host_command == "uninstall":
        print(
            "Daita host service removed."
            if service.uninstall(paths)
            else "The Daita host service was not installed."
        )
        return 0
    if args.host_command == "start":
        try:
            status = ensure_host(paths)
        except HostStartError as error:
            print(str(error), file=sys.stderr)
            return 1
        if status["replaced"] is not None:
            print(f"Daita host {status['replaced']} replaced by {__version__}.")
        else:
            print(
                f"Daita host {'started' if status['started'] else 'already running'}."
            )
        return 0
    if args.host_command == "restart":
        current = host_status(paths)
        if current is not None and host_is_newer(current.get("version")):
            print(outdated_message(current["version"]), file=sys.stderr)
            return 1
        stopped = current is not None and stop_host(paths)
        start_host(paths)
        print("Daita host restarted." if stopped else "Daita host started.")
        return 0
    if args.host_command == "list":
        hosts = running_hosts()
        if not hosts:
            print("No Daita host is running.")
        for item in hosts:
            print(_describe_host(item))
        return 0
    if args.host_command == "stop":
        print(
            "Daita host stopped." if stop_host(paths) else "Daita host is not running."
        )
        return 0
    if args.host_command == "status":
        status = host_status(paths) or {"running": False}
        service_root = service.installed_root()
        status["service_installed"] = service.serves(paths)
        status["service_root"] = service_root
        if args.as_json:
            print(json.dumps(status, default=str, sort_keys=True))
        elif not status["running"]:
            print("Daita host: stopped")
        else:
            print(
                f"Daita host: running (pid {status.get('pid') or 'unknown'}, "
                f"version {status['version']})"
            )
            if status.get("version_mismatch"):
                print(
                    f"This command is older ({__version__}); use the newer daita."
                    if host_is_newer(status["version"])
                    else f"This command is version {__version__}; "
                    "run: daita host restart"
                )
            else:
                print(f"Agents open: {', '.join(status['agents']) or 'none'}")  # type: ignore[arg-type]
                for item in status["stopped"]:  # type: ignore[attr-defined]
                    _print_stopped(item)
                # A host still running an earlier release does not report these.
                skipped = status.get("skipped_routines", {})
                for name, count in skipped.items():  # type: ignore[attr-defined]
                    print(
                        f"Skipped scheduled times in the last 7 days: {name} "
                        f"({count} {'routine' if count == 1 else 'routines'}); see /work"
                    )
                print(f"Socket: {status['socket']}")
        if not args.as_json:
            print(
                "Service: installed (starts at login)"
                if status["service_installed"]
                else (
                    "Service: not installed (daita host install)"
                    if service_root is None
                    else f"Service: installed for another state root ({service_root})"
                )
            )
        print(f"Log: {paths.log}")
        return 0
    lines = log_tail(paths)
    print("".join(lines), end="")
    if args.follow:
        _follow_log(paths.log)
    return 0


def _print_stopped(item: Mapping[str, typing.Any]) -> None:
    reasons = [f"{name}: {code}" for name, code in item["failures"].items()]
    if item["reopen_error"] is not None:
        reasons.append(f"cannot reopen: {item['reopen_error']}")
    print(f"Background work stopped: {item['agent']} ({', '.join(reasons)})")
    print(
        "  Run: daita host restart"
        if item["restart_host"]
        else "  Daita keeps trying to reopen it."
    )


def _describe_host(item: Mapping[str, object]) -> str:
    from .host.paths import HostPaths
    from .host.supervise import host_status

    root = Path(str(item["root"]))
    head = f"pid {item['pid']}  {root}"
    if not root.is_dir():
        return f"{head}  state root deleted; stop it with: kill {item['pid']}"
    status = host_status(HostPaths(root))
    if status is None:
        return f"{head}  not answering; see {HostPaths(root).log}"
    if status.get("version_mismatch"):
        return f"{head}  version {status['version']} (not this program's)"
    agents = ", ".join(status.get("agents", ())) or "none"  # type: ignore[arg-type]
    return f"{head}  version {status['version']}  agents: {agents}"


def _serve_host(args: argparse.Namespace, paths: object) -> int:
    import logging
    import signal
    from logging.handlers import RotatingFileHandler

    from .host.notify import desktop_sender
    from .host.paths import HostPaths
    from .host.server import HostAlreadyRunning, serve_host

    assert isinstance(paths, HostPaths)
    os.makedirs(paths.log_dir, mode=0o700, exist_ok=True)
    handler = RotatingFileHandler(paths.log, maxBytes=5 * 1024 * 1024, backupCount=5)
    handlers: list[logging.Handler] = [handler]
    if args.foreground:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )

    def reopen_log() -> None:
        # A FileHandler reopens its file on the next record once its stream is None.
        handler.acquire()
        try:
            if handler.stream is not None:
                handler.stream.close()
            handler.stream = None
        finally:
            handler.release()

    async def serve() -> None:
        asyncio.get_running_loop().add_signal_handler(signal.SIGHUP, reopen_log)
        # Started by a client or the service: exit when idle unless installed.
        await serve_host(
            paths, handle_signals=True, idle_exit=args.auto, notify=desktop_sender()
        )

    try:
        asyncio.run(serve())
    except HostAlreadyRunning as error:
        print(str(error), file=sys.stderr)
        return 0 if args.auto else 1
    return 0


def _follow_log(path: Path) -> None:
    import time

    with open(path, encoding="utf-8", errors="replace") as file:
        file.seek(0, os.SEEK_END)
        while True:
            line = file.readline()
            if line:
                print(line, end="", flush=True)
            else:
                time.sleep(0.5)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        result: object
        if args.no_host and args.command in (None, "chat"):
            raise ValueError("the terminal app always uses the Daita host")
        if args.command == "host" and args.host_command is not None:
            return _host_command(args)
        if args.command in outside.COMMANDS:
            return outside.run(args)
        if args.command is None:
            _require_terminal_application()
            result = asyncio.run(
                run_terminal_application(
                    root=args.root,
                    workspace=_resolve_cli_workspace(args),
                    agent_name=args.agent,
                    conversation_id=None,
                )
            )
        else:
            if args.agent is not None:
                raise ValueError("--agent is only valid without a subcommand")
            if args.command == "chat":
                _require_chat_terminal()
            result = asyncio.run(_execute(args))
    except KeyboardInterrupt:
        print("Chat interrupted.", file=sys.stderr)
        return 130
    except ArtifactError as error:
        print(
            json.dumps(
                {
                    "error": {
                        "code": error.code,
                        "message": error.message,
                        "details": error.details.to_dict(),
                    }
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    except StateCompatibilityError as error:
        if args.command is None:
            print("Daita could not open this local agent state.", file=sys.stderr)
            print(file=sys.stderr)
            print(str(error), file=sys.stderr)
            print(file=sys.stderr)
            print(f"State: {error.path}", file=sys.stderr)
            print("Local data changed: no", file=sys.stderr)
        else:
            print(
                json.dumps({"error": error.to_mapping()}, sort_keys=True),
                file=sys.stderr,
            )
        return 1
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1
    if args.command is None or args.command == "chat":
        assert isinstance(result, int)
        return result
    if args.command == "demo" and not args.as_json:
        assert isinstance(result, dict)
        print(_demo_guide(result))
        return 0
    print(json.dumps(result, default=str, sort_keys=True))
    return 0
