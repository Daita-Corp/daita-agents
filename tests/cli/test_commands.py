from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import shlex
import sys
import tempfile
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from daita import (
    Agent,
    ApprovalDecision,
    ApprovalRequest,
    FolderSource,
    HttpAuth,
    HttpSource,
    PostgreSQLSource,
    Skill,
    SkillSummary,
    SourceTypeRegistry,
    SQLiteSource,
    cli_commands as cli,
)
from daita._json import FrozenJsonObject
from daita.distribution import (
    DeliveryInspection,
    DeliverySubjectKind,
    OutcomeConclusionKind,
    OutcomeState,
    delivery_inspection_projection,
    delivery_view,
    delivery_view_projection,
)
from daita.distribution.owner import construct_logical_delivery
from daita.jobs import JobState
from daita.jobs.capabilities import job_payload
from daita.llm.models import (
    FinishReason,
    MessageRole,
    ModelRequest,
    ModelResponse,
    ModelSensitivity,
    ModelUsage,
    TextBlock,
    ToolCall,
)
from daita.llm.providers.mock import MockModelProvider
from daita.security import EmptySecretProvider, SecretReference
from tests.support.cli import (
    invoke as _invoke,
    json_lines as _json_lines,
)
from tests.support.distribution import inbox_distribution_plan
from tests.support.jobs import stored_job
from tests.support.workspace import workspace_for


def _subcommands(
    parser: argparse.ArgumentParser,
) -> dict[str, argparse.ArgumentParser]:
    action = next(
        item for item in parser._actions if isinstance(item, argparse._SubParsersAction)
    )
    return dict(action.choices)


def _surface(
    parser: argparse.ArgumentParser,
) -> tuple[tuple[str, ...], frozenset[str]]:
    positionals: list[str] = []
    options: set[str] = set()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            continue
        if action.option_strings:
            options.update(action.option_strings)
        else:
            positionals.append(action.dest)
    return tuple(positionals), frozenset(options)


def _stop(text: str, *, usage: ModelUsage | None = None) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.STOP,
        text=text,
        usage=usage or ModelUsage(),
    )


def _call(name: str, arguments: dict[str, object]) -> ModelResponse:
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=(ToolCall(id="call-1", name=name, arguments=arguments),),
    )


def _request_text(request: ModelRequest) -> tuple[str, ...]:
    # The last user message is the run start; its last block is start context.
    last_user = max(
        (i for i, m in enumerate(request.messages) if m.role is MessageRole.USER),
        default=-1,
    )
    return tuple(
        block.text
        for index, message in enumerate(request.messages)
        if message.role is not MessageRole.SYSTEM
        for block in (message.content[:-1] if index == last_user else message.content)
        if isinstance(block, TextBlock)
    )


async def _create_agent(root: Path, name: str) -> None:
    agent = await Agent.create(name, root=root, workspace=workspace_for(root))
    await agent.close()


async def _open_and_close_agent(root: Path, name: str) -> None:
    agent = await Agent.open(name, root=root, workspace=workspace_for(root))
    await agent.close()


async def _knowledge(root: Path, name: str) -> tuple[str, Skill | None]:
    agent = await Agent.open(name, root=root, workspace=workspace_for(root))
    try:
        return await agent.read_memory(), await agent.read_skill("monthly-revenue")
    finally:
        await agent.close()


async def _complete_knowledge(
    root: Path,
    name: str,
) -> tuple[str, str, tuple[object, ...]]:
    agent = await Agent.open(name, root=root, workspace=workspace_for(root))
    try:
        return (
            await agent.read_memory(),
            await agent.read_user_profile(),
            await agent.list_skills(),
        )
    finally:
        await agent.close()


async def _seed_knowledge(root: Path, name: str) -> None:
    agent = await Agent.open(name, root=root, workspace=workspace_for(root))
    try:
        await agent.set_memory("Initial memory")
        await agent.set_user_profile("Initial user profile")
        await agent.save_skill(
            "monthly-revenue",
            "Initial description",
            "Initial instructions",
        )
    finally:
        await agent.close()


def _replacement_editor(
    directory: Path,
    replacement: str,
    *,
    name: str,
) -> str:
    replacement_path = directory / f"{name}-replacement.txt"
    replacement_path.write_text(replacement, encoding="utf-8")
    editor_path = directory / f"{name}-editor.py"
    editor_path.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "target = Path(sys.argv[-1])\n"
        "replacement = Path(sys.argv[1]).read_text(encoding='utf-8')\n"
        "target.write_text(replacement, encoding='utf-8')\n",
        encoding="utf-8",
    )
    return shlex.join((sys.executable, str(editor_path), str(replacement_path)))


def test_current_parser_keeps_the_existing_one_shot_surface_green():
    parser = cli.build_parser()
    commands = _subcommands(parser)

    assert _surface(parser) == (
        (),
        frozenset(
            {
                "-h",
                "--help",
                "--version",
                "--root",
                "--agent",
                "--workspace",
                "--workspace-sensitivity",
                "--no-host",
            }
        ),
    )
    assert {"create", "attach", "sources", "run"} <= set(commands)
    assert _surface(commands["create"]) == (
        ("name",),
        frozenset({"-h", "--help"}),
    )
    assert _surface(commands["attach"]) == (
        ("name", "kind", "path"),
        frozenset(
            {
                "-h",
                "--help",
                "--host",
                "--port",
                "--database",
                "--username",
                "--password-env",
                "--schema",
                "--ssl-mode",
                "--source-name",
                "--url",
                "--auth",
                "--auth-name",
                "--secret-ref",
                "--post-path",
                "--download-host",
                "--requests-per-minute",
                "--set",
                "--credential-env",
                "--credential-ref",
            }
        ),
    )
    assert _surface(commands["sources"]) == (
        ("name",),
        frozenset({"-h", "--help"}),
    )


def test_workspace_resolution_uses_computer_access_and_preserves_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_root = tmp_path / "state"
    state_root.mkdir()
    explicit_root = tmp_path / "explicit"
    explicit_root.mkdir()
    safe_cwd = tmp_path / "project"
    safe_cwd.mkdir()

    explicit_args = cli.build_parser().parse_args(
        [
            "--root",
            str(state_root),
            "--workspace",
            str(explicit_root),
            "--workspace-sensitivity",
            "confidential",
            "run",
            "agent",
            "question",
        ]
    )
    explicit = cli._resolve_cli_workspace(explicit_args)
    assert explicit.root == explicit_root.resolve()
    assert explicit.sensitivity.value == "confidential"
    assert explicit.access.value == "computer"

    monkeypatch.chdir(safe_cwd)
    cwd_args = cli.build_parser().parse_args(
        ["--root", str(state_root), "run", "agent", "question"]
    )
    inferred = cli._resolve_cli_workspace(cwd_args)
    assert inferred.root == safe_cwd.resolve()
    assert inferred.sensitivity.value == "internal"
    assert inferred.access.value == "computer"


def test_workspace_resolution_uses_home_without_creating_conventional_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_home = tmp_path / "home"
    user_home.mkdir()
    monkeypatch.chdir(user_home)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: user_home))
    args = cli.build_parser().parse_args(["run", "agent", "question"])

    workspace = cli._resolve_cli_workspace(args)

    assert workspace.root == user_home
    assert workspace.access.value == "computer"
    assert not (user_home / "Daita Workspace").exists()


def test_delete_is_state_only_and_does_not_resolve_a_workspace() -> None:
    args = cli.build_parser().parse_args(["--no-host", "delete", "gone", "--yes"])
    with (
        patch.object(
            cli,
            "_resolve_cli_workspace",
            side_effect=AssertionError("delete must not resolve workspace authority"),
        ),
        patch.object(Agent, "delete", new=AsyncMock()) as deleted,
    ):
        result = asyncio.run(cli._execute(args))

    assert result == {"name": "gone", "deleted": True}
    deleted.assert_awaited_once_with("gone", root=None)


def test_zero_argument_cli_dispatches_to_the_terminal_application():
    with patch.object(
        cli,
        "run_terminal_application",
        new=AsyncMock(return_value=0),
    ) as run_terminal:
        code, stdout, stderr = _invoke([], tty=True)

    assert code == 0
    assert stdout == ""
    assert stderr == ""
    run_terminal.assert_awaited_once()
    call = run_terminal.await_args
    assert call is not None
    assert call.kwargs["root"] is None
    assert call.kwargs["agent_name"] is None
    assert call.kwargs["conversation_id"] is None


def test_zero_argument_cli_rejects_non_tty_before_terminal_dispatch():
    with patch.object(
        cli,
        "run_terminal_application",
        new=AsyncMock(return_value=0),
    ) as run_terminal:
        code, stdout, stderr = _invoke([])

    assert code == 1
    assert stdout == ""
    assert _json_lines(stderr) == (
        {"error": "daita requires interactive stdin, stdout, and stderr"},
    )
    run_terminal.assert_not_awaited()


def test_zero_argument_cli_starts_textual_without_preapp_prompts():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        with patch.object(
            cli,
            "run_terminal_application",
            new=AsyncMock(return_value=0),
        ) as run_terminal:
            code, stdout, stderr = _invoke(
                ["--root", str(root)],
                stdin="atlas\n",
                tty=True,
            )

        assert code == 0
        assert stdout == ""
        assert stderr == ""
        run_terminal.assert_awaited_once()
        await_args = run_terminal.await_args
        assert await_args is not None
        assert await_args.kwargs["root"] == root
        assert await_args.kwargs["agent_name"] is None
        assert asyncio.run(Agent.list(root=root)) == ()


def test_agent_option_is_passed_to_the_textual_app():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "alpha"))
        asyncio.run(_create_agent(root, "atlas"))
        with patch.object(
            cli,
            "run_terminal_application",
            new=AsyncMock(return_value=0),
        ) as run_terminal:
            code, stdout, stderr = _invoke(
                ["--root", str(root), "--agent", "atlas"],
                tty=True,
            )

        assert code == 0
        assert stdout == ""
        assert stderr == ""
        await_args = run_terminal.await_args
        assert await_args is not None
        assert await_args.kwargs["agent_name"] == "atlas"


def test_agent_listing_omits_malformed_incomplete_and_symlinked_homes(
    tmp_path: Path,
):
    asyncio.run(_create_agent(tmp_path, "valid"))
    agents_root = tmp_path / "agents"
    incomplete = agents_root / "incomplete"
    incomplete.mkdir()
    malformed = agents_root / "malformed"
    malformed.mkdir()
    (malformed / "agent.toml").write_text("not = [valid", encoding="utf-8")
    (malformed / "state.db").touch()
    (agents_root / "linked").symlink_to(
        agents_root / "valid",
        target_is_directory=True,
    )

    assert asyncio.run(Agent.list(root=tmp_path)) == ("valid",)


def test_chat_subcommand_is_a_strict_alias_of_the_textual_app():
    with patch.object(
        cli,
        "run_terminal_application",
        new=AsyncMock(return_value=0),
    ) as run_terminal:
        code, stdout, stderr = _invoke(
            [
                "chat",
                "atlas",
                "--conversation",
                "conversation-1",
            ],
            tty=True,
        )

    assert code == 0
    assert stdout == ""
    assert stderr == ""
    run_terminal.assert_awaited_once()
    await_args = run_terminal.await_args
    assert await_args is not None
    assert await_args.kwargs["agent_name"] == "atlas"
    assert await_args.kwargs["conversation_id"] == "conversation-1"


def _attached_source(args: argparse.Namespace) -> object:
    """The source the attach flags connect, built through the type's form."""

    adapter_id, settings, credential = cli._source_from_attach_args(args)
    form = SourceTypeRegistry().require(adapter_id).connect
    assert form is not None
    return form.source(settings, args.source_name, credential, EmptySecretProvider())


def test_attach_parser_builds_postgresql_source_with_secret_reference():
    args = cli.build_parser().parse_args(
        [
            "attach",
            "atlas",
            "postgresql",
            "--host",
            "127.0.0.1",
            "--port",
            "55432",
            "--database",
            "daita_fixture",
            "--username",
            "daita_reader",
            "--password-env",
            "DAITA_FIXTURE_POSTGRES_PASSWORD",
            "--schema",
            "analytics",
            "--ssl-mode",
            "disable",
            "--source-name",
            "Fixture PostgreSQL",
        ]
    )

    source = _attached_source(args)

    assert isinstance(source, PostgreSQLSource)
    assert source.host == "127.0.0.1"
    assert source.port == 55432
    assert source.database == "daita_fixture"
    assert source.username == "daita_reader"
    assert source.credential == SecretReference.environment(
        "DAITA_FIXTURE_POSTGRES_PASSWORD"
    )
    assert source.schemas == ("analytics",)
    assert source.ssl_mode == "disable"
    assert source.name == "Fixture PostgreSQL"


def test_attach_postgresql_reports_missing_connection_fields():
    args = cli.build_parser().parse_args(["attach", "atlas", "postgresql"])

    with pytest.raises(
        ValueError,
        match=r"attach postgresql requires --host, --database, --username",
    ):
        cli._source_from_attach_args(args)


def test_attach_parser_builds_folder_source(tmp_path: Path):
    args = cli.build_parser().parse_args(
        ["attach", "atlas", "folder", str(tmp_path), "--source-name", "Drop"]
    )

    source = _attached_source(args)

    assert isinstance(source, FolderSource)
    assert Path(source.root) == tmp_path
    assert source.name == "Drop"


def test_attach_parser_builds_sqlite_source_with_its_name(tmp_path: Path):
    database = tmp_path / "sales.db"
    args = cli.build_parser().parse_args(
        ["attach", "atlas", "sqlite", str(database), "--source-name", "Sales"]
    )

    source = _attached_source(args)

    assert isinstance(source, SQLiteSource)
    assert Path(source.path) == database
    assert source.name == "Sales"


def test_attach_parser_builds_http_source(tmp_path: Path):
    args = cli.build_parser().parse_args(
        [
            "attach",
            "atlas",
            "http",
            "--url",
            "https://api.usaspending.gov/api/v2/",
            "--auth",
            "header",
            "--auth-name",
            "X-Api-Key",
            "--secret-ref",
            "env:SPENDING_API_KEY",
            "--post-path",
            "/bulk_download/awards/",
            "--download-host",
            "files.usaspending.gov",
            "--source-name",
            "USAspending",
        ]
    )

    source = _attached_source(args)

    assert isinstance(source, HttpSource)
    assert source.base_url == "https://api.usaspending.gov/api/v2"
    assert source.folder is None
    assert source.auth is HttpAuth.HEADER and source.auth_name == "X-Api-Key"
    assert source.credential == SecretReference.environment("SPENDING_API_KEY")
    assert source.post_paths == ("/bulk_download/awards/",)
    assert source.download_hosts == ("files.usaspending.gov",)
    assert source.name == "USAspending"


def test_attach_http_requires_a_url_and_takes_no_folder(tmp_path: Path):
    args = cli.build_parser().parse_args(["attach", "atlas", "http"])
    with pytest.raises(ValueError, match="requires --url"):
        cli._source_from_attach_args(args)

    args = cli.build_parser().parse_args(
        ["attach", "atlas", "http", str(tmp_path), "--url", "https://api.example.com"]
    )
    with pytest.raises(ValueError, match="takes no path"):
        cli._source_from_attach_args(args)


def test_sources_lists_catalog_status_beside_the_existing_keys() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve() / "state"
        folder = root.parent / "drop"
        folder.mkdir()
        (folder / "orders.csv").write_text("region\nnorth\n", encoding="utf-8")
        asyncio.run(_create_agent(root, "atlas"))
        base = ["--no-host", "--root", str(root)]
        assert _invoke([*base, "attach", "atlas", "folder", str(folder)])[0] == 0

        code, stdout, stderr = _invoke([*base, "sources", "atlas"])

    assert (code, stderr) == (0, "")
    (item,) = json.loads(stdout)
    assert {"source_id", "adapter", "name", "active"} <= set(item)
    assert item["status"] in {"current", "updating", "not_checked"}
    assert item["total"] >= item["described"] >= 0
    assert item["checked_at"] is None or isinstance(item["checked_at"], str)


def test_attach_confirms_the_connection_from_the_live_source() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve() / "state"
        folder = root.parent / "drop"
        folder.mkdir()
        (folder / "orders.csv").write_text("region\nnorth\n", encoding="utf-8")
        asyncio.run(_create_agent(root, "atlas"))

        code, stdout, stderr = _invoke(
            ["--no-host", "--root", str(root), "attach", "atlas", "folder", str(folder)]
        )

    assert (code, stderr) == (0, "")
    result = json.loads(stdout)
    assert result["name"] == "drop"
    assert result["connection"] == {"reachable": True, "read_only": True}


def test_attach_set_flags_connect_the_same_source_as_the_older_flags() -> None:
    older = cli.build_parser().parse_args(
        [
            "attach",
            "atlas",
            "postgresql",
            "--host",
            "db.example.test",
            "--database",
            "shop",
            "--username",
            "reader",
            "--schema",
            "sales",
            "--schema",
            "core",
            "--password-env",
            "SHOP_PASSWORD",
        ]
    )
    generic = cli.build_parser().parse_args(
        [
            "attach",
            "atlas",
            "postgresql",
            "--set",
            "host=db.example.test",
            "--set",
            "database=shop",
            "--set",
            "username=reader",
            "--set",
            "schemas=sales",
            "--set",
            "schemas=core",
            "--credential-env",
            "SHOP_PASSWORD",
        ]
    )

    assert cli._source_from_attach_args(generic) == cli._source_from_attach_args(older)
    for settings in (["--set", "nope=1"], ["--set", "port=many"], ["--set", "x"]):
        args = cli.build_parser().parse_args(
            ["attach", "atlas", "postgresql", "--host", "h", *settings]
        )
        with pytest.raises(ValueError):
            cli._source_from_attach_args(args)


def test_attach_help_lists_each_types_settings_from_its_form() -> None:
    attach = _subcommands(cli.build_parser())["attach"]
    shown = attach.format_help()

    for source_type in SourceTypeRegistry().types():
        assert source_type.connect is not None
        assert source_type.adapter_id in shown
        assert all(key in shown for key in source_type.connect.settings)


def test_attach_refuses_a_kind_without_a_command_line_form():
    args = cli.build_parser().parse_args(["attach", "atlas", "postgresql"])
    args.kind = "memory-table"

    with pytest.raises(ValueError, match="attach memory-table has no command-line"):
        cli._source_from_attach_args(args)


def test_current_run_writes_exactly_one_terminal_json_record_to_stdout():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        create_code, create_stdout, create_stderr = _invoke(
            ["--no-host", "--root", str(root), "create", "runner"]
        )
        assert create_code == 0
        assert len(_json_lines(create_stdout)) == 1
        assert create_stderr == ""

        provider = MockModelProvider((_stop("bounded answer"),))
        provider_close = AsyncMock()
        with (
            patch.object(cli, "create_llm_provider", return_value=provider),
            patch.object(provider, "close", new=provider_close),
        ):
            code, stdout, stderr = _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "run",
                    "runner",
                    "bounded question",
                    "--model",
                    "mock:scripted",
                ]
            )

    records = _json_lines(stdout)
    assert code == 0
    assert len(records) == 1
    assert stderr == ""
    assert records[0]["status"] == "completed"
    assert records[0]["text"] == "bounded answer"
    assert {"run_id", "status", "reason", "text", "steps"} <= set(records[0])
    provider.assert_consumed()
    provider_close.assert_awaited_once()


def test_run_closes_cli_owned_provider_when_agent_open_fails():
    provider = MockModelProvider(())
    provider_close = AsyncMock()
    arguments = cli.build_parser().parse_args(
        ["--no-host", "run", "runner", "question", "--model", "mock:scripted"]
    )

    with (
        patch.object(
            cli, "_model_configuration", return_value=(provider, provider.model_profile)
        ),
        patch.object(
            Agent, "open", new=AsyncMock(side_effect=RuntimeError("open failed"))
        ),
        patch.object(provider, "close", new=provider_close),
        pytest.raises(RuntimeError, match="open failed"),
    ):
        asyncio.run(cli._execute(arguments))

    provider_close.assert_awaited_once()


def test_run_without_model_opens_the_persisted_route_without_injection():
    result = SimpleNamespace(
        run_id="run-persisted",
        conversation_id="conversation-persisted",
        kind=SimpleNamespace(value="completed"),
        reason="completed",
        final_text="persisted answer",
        steps=1,
        artifacts=(),
        artifact_deliveries=(),
        usage=ModelUsage(),
    )
    agent = AsyncMock()
    agent.run.return_value = result
    agent.analysis_usage.return_value = None
    arguments = cli.build_parser().parse_args(
        ["--no-host", "run", "runner", "use persisted route"]
    )

    with (
        patch.object(Agent, "open", new=AsyncMock(return_value=agent)) as opened,
        patch.object(
            cli,
            "_model_configuration",
            side_effect=AssertionError("default run must not construct an override"),
        ),
    ):
        record = asyncio.run(cli._execute(arguments))

    assert isinstance(record, dict)
    assert record["text"] == "persisted answer"
    opened.assert_awaited_once_with(
        "runner",
        workspace=cli._resolve_cli_workspace(arguments),
        root=None,
        observer=None,
        diagnostics_path=None,
        limits=None,
    )
    agent.run.assert_awaited_once_with(
        "use persisted route",
        conversation_id=None,
        unattended=True,
    )
    agent.close.assert_awaited_once()


@pytest.mark.parametrize(
    "override",
    (("--base-url", "https://models.invalid"), ("--reasoning-effort", "high")),
)
def test_run_override_options_require_an_explicit_invocation_local_model(override):
    arguments = cli.build_parser().parse_args(["run", "runner", "question", *override])

    with pytest.raises(ValueError, match="require --model"):
        asyncio.run(cli._execute(arguments))


def test_direct_cli_pins_the_reasoning_effort_on_its_provider():
    provider, _profile = cli._model_configuration(
        "anthropic:claude-opus-5-5", reasoning_effort="max"
    )
    from daita.llm.models import CanonicalMessage, MessageRole, ModelRequest, TextBlock

    arguments = provider._request_arguments(  # type: ignore[attr-defined]
        ModelRequest(
            messages=(
                CanonicalMessage(role=MessageRole.USER, content=(TextBlock("Hi."),)),
            )
        )
    )
    assert arguments["output_config"] == {"effort": "max"}


def test_run_without_model_reports_missing_persisted_configuration():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        create_code, _stdout, _stderr = _invoke(
            ["--no-host", "--root", str(root), "create", "unconfigured-runner"]
        )
        assert create_code == 0
        code, stdout, stderr = _invoke(
            [
                "--no-host",
                "--root",
                str(root),
                "run",
                "unconfigured-runner",
                "question",
            ]
        )

    assert code == 1
    assert stdout == ""
    assert "agent execution requires a model" in stderr.lower()


def test_current_diagnostics_use_stderr_and_leave_stdout_empty():
    with tempfile.TemporaryDirectory() as directory:
        with patch.object(
            cli,
            "create_llm_provider",
            side_effect=ImportError("install the mock extra"),
        ):
            code, stdout, stderr = _invoke(
                [
                    "--no-host",
                    "--root",
                    directory,
                    "run",
                    "runner",
                    "question",
                    "--model",
                    "mock:scripted",
                ]
            )

    assert code == 1
    assert stdout == ""
    assert _json_lines(stderr) == ({"error": "install the mock extra"},)


def test_direct_cli_rejects_unreviewed_models_without_provider_owned_facts():
    class UnprofiledProvider:
        provider_id = "custom:unknown"

        def supports_request_policy(self, request: ModelRequest) -> bool:
            return True

        async def generate(self, request: ModelRequest) -> ModelResponse:
            raise AssertionError("an unadmitted provider must not be called")

    with patch.object(
        cli,
        "create_llm_provider",
        return_value=UnprofiledProvider(),
    ):
        with pytest.raises(
            ValueError,
            match="interactive terminal.*prove tool support.*hard token limits",
        ):
            cli._model_configuration(
                "custom:unknown",
                base_url="https://models.invalid/v1",
            )


def test_direct_cli_uses_provider_owned_profile_without_generic_defaults():
    provider = MockModelProvider(())

    with patch.object(cli, "create_llm_provider", return_value=provider):
        configured_provider, profile = cli._model_configuration("mock:scripted")

    assert configured_provider is provider
    assert profile == provider.model_profile
    assert profile.context_window_tokens == 128_000
    assert profile.max_output_tokens == 2_048
    assert not profile.supports_parallel_tools


def test_direct_cli_requires_explicit_limit_overrides_as_a_pair():
    with pytest.raises(
        ValueError,
        match="--context-window and --max-output must be supplied together",
    ):
        cli._model_configuration("openai:gpt-5.6-sol", context_window=4_096)


def test_direct_cli_limits_cannot_exceed_provider_owned_profile():
    provider = MockModelProvider(())

    with patch.object(cli, "create_llm_provider", return_value=provider):
        with pytest.raises(
            ValueError,
            match="cannot exceed.*provider-owned model profile",
        ):
            cli._model_configuration(
                "mock:scripted",
                context_window=128_001,
                max_output=2_048,
            )


def test_future_cli_1_parser_adds_only_explicit_run_continuation_flags():
    run = _subcommands(cli.build_parser())["run"]
    assert _surface(run) == (
        ("name", "message"),
        frozenset(
            {
                "-h",
                "--help",
                "--model",
                "--base-url",
                "--context-window",
                "--max-output",
                "--reasoning-effort",
                "--conversation-id",
                "--max-cost-usd",
                "--events-jsonl",
                "--diagnostics-path",
                "--files-only",
            }
        ),
    )


def test_run_says_when_a_dollar_limit_could_not_apply():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "unpriced"))
        provider = MockModelProvider(
            (_stop("answer", usage=ModelUsage(input_tokens=10)),)
        )
        with patch.object(cli, "create_llm_provider", return_value=provider):
            code, stdout, _ = _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "run",
                    "unpriced",
                    "question",
                    "--model",
                    "mock:scripted",
                    "--max-cost-usd",
                    "1",
                ]
            )

    result = _json_lines(stdout)[0]
    assert code == 0
    assert result["status"] == "completed"
    assert "--max-cost-usd did not apply" in str(result["notice"])


def test_future_cli_1_run_returns_and_cold_continues_an_explicit_conversation():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "continuation"))
        first_provider = MockModelProvider((_stop("first answer"),))
        second_provider = MockModelProvider((_stop("follow-up answer"),))
        with patch.object(
            cli,
            "create_llm_provider",
            side_effect=(first_provider, second_provider),
        ):
            first_code, first_stdout, first_stderr = _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "run",
                    "continuation",
                    "first question",
                    "--model",
                    "mock:scripted",
                ]
            )
            first_result = _json_lines(first_stdout)[0]

            assert first_code == 0
            assert first_stderr == ""
            assert isinstance(first_result.get("conversation_id"), str)
            conversation_id = str(first_result["conversation_id"])

            second_code, second_stdout, second_stderr = _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "run",
                    "continuation",
                    "follow-up question",
                    "--model",
                    "mock:scripted",
                    "--conversation-id",
                    conversation_id,
                ]
            )

    second_result = _json_lines(second_stdout)[0]
    assert second_code == 0
    assert second_stderr == ""
    assert second_result["conversation_id"] == conversation_id
    assert _request_text(second_provider.requests[0]) == (
        "first question",
        "first answer",
        "follow-up question",
    )
    first_provider.assert_consumed()
    second_provider.assert_consumed()


def test_future_cli_1_requested_event_jsonl_uses_stderr_only():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "events"))
        provider = MockModelProvider((_stop("event answer"),))
        with patch.object(cli, "create_llm_provider", return_value=provider):
            code, stdout, stderr = _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "run",
                    "events",
                    "event question",
                    "--model",
                    "mock:scripted",
                    "--events-jsonl",
                ]
            )

    assert code == 0
    result_records = _json_lines(stdout)
    event_records = _json_lines(stderr)
    assert len(result_records) == 1
    assert isinstance(result_records[0].get("conversation_id"), str)
    assert tuple(record["kind"] for record in event_records) == (
        "run.started",
        "model.completed",
        "run.completed",
    )
    assert all("run_id" in record for record in event_records)
    assert all("conversation_id" in record for record in event_records)
    assert all("data" in record for record in event_records)
    provider.assert_consumed()


def test_future_cli_2_parser_adds_the_bounded_chat_surface():
    commands = _subcommands(cli.build_parser())
    assert "chat" in commands
    assert _surface(commands["chat"]) == (
        ("name",),
        frozenset({"-h", "--help", "--conversation"}),
    )


def test_cli_2_chat_rejects_non_tty_streams_before_provider_or_agent_open():
    with (
        patch.object(cli, "create_llm_provider") as provider_factory,
        patch.object(cli.Agent, "open", new_callable=AsyncMock) as agent_open,
    ):
        code, stdout, stderr = _invoke(["chat", "not-opened"])

    assert code == 1
    assert stdout == ""
    assert _json_lines(stderr) == (
        {
            "error": (
                "chat requires an interactive terminal on stdin, stdout, and stderr"
            )
        },
    )
    provider_factory.assert_not_called()
    agent_open.assert_not_awaited()


def _approval_request(arguments: dict[str, object]) -> ApprovalRequest:
    return ApprovalRequest(
        run_id="run-1",
        call_id="call-1",
        tool_name="data_write",
        capability_id="data.write",
        arguments=FrozenJsonObject.from_mapping(arguments),
        reason="update one row",
    )


def test_cli_approval_displays_the_exact_canonical_review_document():
    request = _approval_request({"city": "Montréal", "count": 1})
    rendered = request.render_arguments_for_review()
    assert rendered is not None
    stdout = io.StringIO()

    with (
        redirect_stdout(stdout),
        patch("builtins.input", return_value="y") as prompt,
    ):
        decision = asyncio.run(cli._prompt_for_exact_approval(request))

    assert decision is ApprovalDecision.APPROVE
    assert stdout.getvalue() == (
        "Approval required\n\n"
        "update one row\n"
        "data_write\n"
        '  City: "Montr\\u00e9al"\n'
        "  Count: 1\n"
    )
    assert "Montr\\u00e9al" in stdout.getvalue()
    assert "Montréal" not in stdout.getvalue()
    prompt.assert_called_once_with("Approve this exact change once? [y/n]")


def test_cli_approval_denies_unreviewable_arguments_without_prompting():
    request = _approval_request({"blob": "x" * (70 * 1024)})
    assert request.render_arguments_for_review() is None
    stdout = io.StringIO()

    with (
        redirect_stdout(stdout),
        patch("builtins.input") as prompt,
    ):
        decision = asyncio.run(cli._prompt_for_exact_approval(request))

    assert decision is ApprovalDecision.DENY
    assert "Approval unavailable" in stdout.getvalue()
    prompt.assert_not_called()


@pytest.mark.parametrize("answer", ["n", EOFError()])
def test_cli_approval_explicit_no_and_eof_still_deny(answer: str | EOFError):
    request = _approval_request({"count": 1})
    stdout = io.StringIO()
    input_patch = (
        patch("builtins.input", side_effect=answer)
        if isinstance(answer, EOFError)
        else patch("builtins.input", return_value=answer)
    )

    with redirect_stdout(stdout), input_patch:
        decision = asyncio.run(cli._prompt_for_exact_approval(request))

    assert decision is ApprovalDecision.DENY


def test_cli_3_run_still_installs_no_approval_handler():
    proposed = "A one-shot run must not prompt or write."
    provider = MockModelProvider(
        (
            _call(
                "memory_set",
                {"target": "memory", "action": "add", "content": proposed},
            ),
            _stop("approval remains required"),
        )
    )
    opened_with: list[dict[str, Any]] = []
    original_open = cli.Agent.open

    async def open_spy(*args: Any, **kwargs: Any) -> Agent:
        opened_with.append(kwargs)
        return await original_open(*args, **kwargs)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "non-interactive-run"))
        with (
            patch.object(cli, "create_llm_provider", return_value=provider),
            patch.object(cli.Agent, "open", side_effect=open_spy),
        ):
            code, stdout, stderr = _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "run",
                    "non-interactive-run",
                    "remember this",
                    "--model",
                    "mock:scripted",
                ]
            )

        memory, _ = asyncio.run(_knowledge(root, "non-interactive-run"))

    assert code == 0
    assert stderr == ""
    assert "Approve this exact change once?" not in stdout
    assert len(opened_with) == 1
    assert "approval_handler" not in opened_with[0]
    assert memory == ""
    provider.assert_consumed()


def test_cli_parser_keeps_direct_knowledge_and_confirmed_lifecycle_commands():
    commands = _subcommands(cli.build_parser())
    assert set(commands) == {
        "describe",
        "query",
        "tables",
        "artifacts",
        "create",
        "demo",
        "attach",
        "sources",
        "relational-write-readiness",
        "detach",
        "conversations",
        "export-location",
        "delete",
        "run",
        "state",
        "chat",
        "host",
        "memory",
        "mcp",
        "skills",
        "routines",
        "effects",
        "work",
        "jobs",
        "diagnostics",
    }
    assert _surface(commands["detach"]) == (
        ("name", "source_id"),
        frozenset({"-h", "--help", "--yes"}),
    )
    assert _surface(commands["delete"]) == (
        ("name",),
        frozenset({"-h", "--help", "--yes"}),
    )
    assert _surface(commands["demo"]) == (
        (),
        frozenset({"-h", "--help", "--reset", "--json"}),
    )
    state = _subcommands(commands["state"])
    assert set(state) == {"status"}
    assert _surface(state["status"]) == (
        ("name",),
        frozenset({"-h", "--help"}),
    )
    assert _surface(commands["relational-write-readiness"])[0] == (
        "name",
        "source_id",
        "table",
    )
    conversations = _subcommands(commands["conversations"])
    assert set(conversations) == {"clear", "permissions", "revoke"}
    assert _surface(conversations["clear"]) == (
        ("name",),
        frozenset({"-h", "--help", "--yes"}),
    )

    memory = _subcommands(commands["memory"])
    assert set(memory) == {"edit", "inspect", "read", "set"}
    assert _surface(memory["read"]) == (
        ("name",),
        frozenset({"-h", "--help", "--target"}),
    )
    assert _surface(memory["edit"]) == (
        ("name",),
        frozenset({"-h", "--help", "--target"}),
    )
    assert _surface(memory["set"]) == (
        ("name",),
        frozenset({"-h", "--help", "--target", "--file"}),
    )
    assert _surface(memory["inspect"]) == (
        ("name",),
        frozenset({"-h", "--help"}),
    )

    skills = _subcommands(commands["skills"])
    assert set(skills) == {"list", "show", "edit", "save", "delete"}
    assert _surface(skills["list"]) == (
        ("name",),
        frozenset({"-h", "--help"}),
    )
    for command in ("show", "edit", "delete"):
        assert _surface(skills[command]) == (
            ("name", "skill_name"),
            frozenset({"-h", "--help"}),
        )
    assert _surface(skills["save"]) == (
        ("name", "skill_name"),
        frozenset({"-h", "--help", "--description", "--instructions-file"}),
    )

    assert _surface(commands["host"]) == (
        (),
        frozenset({"-h", "--help"}),
    )
    diagnostics = _subcommands(commands["diagnostics"])
    assert set(diagnostics) == {"summary"}
    assert _surface(diagnostics["summary"]) == (
        ("path",),
        frozenset({"-h", "--help"}),
    )
    routines = _subcommands(commands["routines"])
    assert set(routines) == {
        "list",
        "inspect",
        "create",
        "update",
        "pause",
        "resume",
        "run-now",
        "disable",
    }
    assert _surface(routines["list"]) == (
        ("name",),
        frozenset({"-h", "--help", "--state"}),
    )
    assert _surface(routines["inspect"]) == (
        ("name", "routine_id"),
        frozenset({"-h", "--help"}),
    )
    assert _surface(routines["create"]) == (
        ("name",),
        frozenset(
            {
                "-h",
                "--help",
                "--title",
                "--prompt",
                "--schedule",
                "--source",
                "--spec",
                "--run-immediately",
            }
        ),
    )
    assert _surface(routines["update"]) == (
        ("name", "routine_id"),
        frozenset(
            {
                "-h",
                "--help",
                "--expected-revision",
                "--title",
                "--prompt",
                "--schedule",
                "--source",
                "--spec",
            }
        ),
    )
    work = _subcommands(commands["work"])
    assert set(work) == {"show", "inspect", "dismiss"}
    assert _surface(work["show"]) == (
        ("name",),
        frozenset({"-h", "--help", "--done-hours"}),
    )
    for command in ("inspect", "dismiss"):
        assert _surface(work[command]) == (
            ("name", "delivery_id"),
            frozenset({"-h", "--help"}),
        )
    jobs = _subcommands(commands["jobs"])
    assert set(jobs) == {"answer", "cancel", "inspect", "list"}
    assert _surface(jobs["list"]) == (
        ("name",),
        frozenset({"-h", "--help", "--state", "--limit"}),
    )
    assert _surface(jobs["answer"]) == (
        ("name", "job_id", "text"),
        frozenset({"-h", "--help"}),
    )


def test_cli_routine_list_uses_public_agent_surface(tmp_path: Path) -> None:
    now = datetime(2026, 8, 28, 12, tzinfo=UTC)
    fake = SimpleNamespace(
        list_routines=AsyncMock(
            return_value=(
                SimpleNamespace(
                    routine_id="routine-1",
                    title="Current value",
                    state=SimpleNamespace(value="active"),
                    schedule_kind=SimpleNamespace(value="interval"),
                    next_due_at=now,
                    revision=2,
                    occurrence_count=1,
                    consecutive_failures=0,
                    check_failure_code=None,
                ),
            )
        ),
        close=AsyncMock(),
    )
    args = cli.build_parser().parse_args(
        ["--no-host", "--root", str(tmp_path), "routines", "list", "atlas"]
    )
    with patch.object(Agent, "open", new=AsyncMock(return_value=fake)):
        result = asyncio.run(cli._execute(args))
    assert result == [
        {
            "routine_id": "routine-1",
            "title": "Current value",
            "state": "active",
            "schedule_kind": "interval",
            "next_due_at": now.isoformat(),
            "revision": 2,
            "occurrence_count": 1,
            "consecutive_failures": 0,
            "check_failure_code": None,
        }
    ]
    fake.list_routines.assert_awaited_once()
    fake.close.assert_awaited_once()


def test_cli_job_list_and_answer_use_only_public_agent_surfaces(
    tmp_path: Path,
) -> None:
    waiting = replace(
        stored_job("job-1"),
        state=JobState.WAITING_FOR_YOU,
        question="Which month?",
    )
    running = replace(stored_job("job-1"), state=JobState.RUNNING, revision=2)
    fake = SimpleNamespace(
        list_jobs=AsyncMock(return_value=(waiting,)),
        answer_job=AsyncMock(return_value=running),
        close=AsyncMock(),
    )
    list_args = cli.build_parser().parse_args(
        [
            "--no-host",
            "--root",
            str(tmp_path),
            "jobs",
            "list",
            "atlas",
            "--state",
            "waiting_for_you",
        ]
    )
    answer_args = cli.build_parser().parse_args(
        [
            "--no-host",
            "--root",
            str(tmp_path),
            "jobs",
            "answer",
            "atlas",
            "job-1",
            "September",
        ]
    )
    with patch.object(Agent, "open", new=AsyncMock(return_value=fake)):
        listed = asyncio.run(cli._execute(list_args))
        answered = asyncio.run(cli._execute(answer_args))

    assert listed == [job_payload(waiting, detailed=False)]
    assert answered == job_payload(running, detailed=False)
    fake.list_jobs.assert_awaited_once_with(
        states=frozenset({JobState.WAITING_FOR_YOU}), limit=50
    )
    fake.answer_job.assert_awaited_once_with("job-1", "September")
    assert fake.close.await_count == 2


def test_cli_host_offers_the_host_lifecycle_and_needs_a_command_or_an_agent() -> None:
    host = _subcommands(cli.build_parser())["host"]
    args = cli.build_parser().parse_args(["host"])

    assert set(_subcommands(host)) >= {
        "serve",
        "start",
        "stop",
        "restart",
        "status",
        "list",
        "logs",
        "install",
        "uninstall",
    }
    with pytest.raises(ValueError, match="choose a host command"):
        asyncio.run(cli._execute(args))


def test_future_cli_4_direct_knowledge_commands_survive_reopen():
    memory_text = "Revenue excludes voided invoices."
    instructions = "Group paid invoices by UTC month."
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "knowledge-agent"))
        memory_file = root / "memory-input.txt"
        skill_file = root / "skill-input.txt"
        memory_file.write_text(memory_text, encoding="utf-8")
        skill_file.write_text(instructions, encoding="utf-8")

        memory_code, _, memory_stderr = _invoke(
            [
                "--no-host",
                "--root",
                str(root),
                "memory",
                "set",
                "knowledge-agent",
                "--target",
                "memory",
                "--file",
                str(memory_file),
            ]
        )
        skill_code, _, skill_stderr = _invoke(
            [
                "--no-host",
                "--root",
                str(root),
                "skills",
                "save",
                "knowledge-agent",
                "monthly-revenue",
                "--description",
                "Monthly revenue procedure.",
                "--instructions-file",
                str(skill_file),
            ]
        )
        inspect_code, inspect_stdout, inspect_stderr = _invoke(
            [
                "--no-host",
                "--root",
                str(root),
                "memory",
                "inspect",
                "knowledge-agent",
            ]
        )
        memory, skill = asyncio.run(_knowledge(root, "knowledge-agent"))

    assert memory_code == 0
    assert memory_stderr == ""
    assert skill_code == 0
    assert skill_stderr == ""
    assert inspect_code == 0
    assert inspect_stderr == ""
    assert _json_lines(inspect_stdout) == (
        {"annotations": [], "global_memory": memory_text},
    )
    assert memory == memory_text
    assert skill is not None
    assert skill.name == "monthly-revenue"
    assert skill.description == "Monthly revenue procedure."
    assert skill.instructions == instructions


def test_cli_4_memory_file_stdin_and_reads_preserve_complete_utf8_content():
    memory_text = "Revenue uses café prices.\n\n- Keep € values exact."
    user_text = "Prefer concise answers.\nUnicode: λ"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "memory-io"))
        memory_file = root / "memory.txt"
        memory_file.write_text(memory_text, encoding="utf-8")

        memory_code, _, memory_stderr = _invoke(
            [
                "--no-host",
                "--root",
                str(root),
                "memory",
                "set",
                "memory-io",
                "--target",
                "memory",
                "--file",
                str(memory_file),
            ]
        )
        user_code, _, user_stderr = _invoke(
            [
                "--no-host",
                "--root",
                str(root),
                "memory",
                "set",
                "memory-io",
                "--target",
                "user",
                "--file",
                "-",
            ],
            stdin=user_text,
        )
        read_memory_code, read_memory, read_memory_stderr = _invoke(
            ["--no-host", "--root", str(root), "memory", "read", "memory-io"]
        )
        read_user_code, read_user, read_user_stderr = _invoke(
            [
                "--no-host",
                "--root",
                str(root),
                "memory",
                "read",
                "memory-io",
                "--target",
                "user",
            ]
        )
        persisted = asyncio.run(_complete_knowledge(root, "memory-io"))

    assert (memory_code, user_code, read_memory_code, read_user_code) == (0, 0, 0, 0)
    assert memory_stderr == user_stderr == ""
    assert read_memory_stderr == read_user_stderr == ""
    assert _json_lines(read_memory)[0]["content"] == memory_text
    assert _json_lines(read_user)[0]["content"] == user_text
    assert persisted[:2] == (memory_text, user_text)


def test_cli_4_skill_list_show_save_stdin_and_delete_use_complete_content():
    instructions = "Group paid invoices.\n\n```sql\nSELECT 'λ';\n```"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "skill-io"))
        save_code, save_stdout, save_stderr = _invoke(
            [
                "--no-host",
                "--root",
                str(root),
                "skills",
                "save",
                "skill-io",
                "monthly-revenue",
                "--description",
                "Monthly revenue procedure.",
                "--instructions-file",
                "-",
            ],
            stdin=instructions,
        )
        list_code, list_stdout, list_stderr = _invoke(
            ["--no-host", "--root", str(root), "skills", "list", "skill-io"]
        )
        show_code, show_stdout, show_stderr = _invoke(
            [
                "--no-host",
                "--root",
                str(root),
                "skills",
                "show",
                "skill-io",
                "monthly-revenue",
            ]
        )
        delete_code, delete_stdout, delete_stderr = _invoke(
            [
                "--no-host",
                "--root",
                str(root),
                "skills",
                "delete",
                "skill-io",
                "monthly-revenue",
            ]
        )
        persisted = asyncio.run(_complete_knowledge(root, "skill-io"))

    assert (save_code, list_code, show_code, delete_code) == (0, 0, 0, 0)
    assert save_stderr == list_stderr == show_stderr == delete_stderr == ""
    assert _json_lines(save_stdout)[0]["changed"] is True
    assert _json_lines(list_stdout) == (
        [
            {
                "description": "Monthly revenue procedure.",
                "name": "monthly-revenue",
            }
        ],
    )
    assert _json_lines(show_stdout)[0]["instructions"] == instructions
    assert _json_lines(delete_stdout)[0]["deleted"] is True
    assert persisted[2] == ()


def test_cli_4_editor_success_updates_memory_user_and_exact_skill_document():
    edited_memory = "Edited memory"
    edited_user = "Edited user profile"
    edited_skill = (
        "# monthly-revenue\n\nEdited description\n\n"
        "## Instructions\n\nEdited instructions\n"
    )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "editor-success"))
        asyncio.run(_seed_knowledge(root, "editor-success"))

        editor = _replacement_editor(root, edited_memory, name="memory")
        with patch.dict(os.environ, {"EDITOR": editor}, clear=True):
            memory_result = _invoke(
                ["--no-host", "--root", str(root), "memory", "edit", "editor-success"]
            )
        editor = _replacement_editor(root, edited_user, name="user")
        with patch.dict(os.environ, {"EDITOR": editor}, clear=True):
            user_result = _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "memory",
                    "edit",
                    "editor-success",
                    "--target",
                    "user",
                ]
            )
        editor = _replacement_editor(root, edited_skill, name="skill")
        with patch.dict(os.environ, {"EDITOR": editor}, clear=True):
            skill_result = _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "skills",
                    "edit",
                    "editor-success",
                    "monthly-revenue",
                ]
            )
        memory, user, _ = asyncio.run(_complete_knowledge(root, "editor-success"))
        _, skill = asyncio.run(_knowledge(root, "editor-success"))

    assert tuple(
        result[0] for result in (memory_result, user_result, skill_result)
    ) == (
        0,
        0,
        0,
    )
    assert tuple(
        result[2] for result in (memory_result, user_result, skill_result)
    ) == (
        "",
        "",
        "",
    )
    assert (memory, user) == (edited_memory, edited_user)
    assert skill == Skill(
        "monthly-revenue",
        "Edited description",
        "Edited instructions",
    )


@pytest.mark.parametrize("editor", (None, "   "))
def test_unset_editor_falls_back_to_nano(editor: str | None):
    environment = {} if editor is None else {"EDITOR": editor}
    with patch.dict(os.environ, environment, clear=True):
        assert cli._editor_command() == ["nano"]


@pytest.mark.parametrize(
    ("editor", "expected"),
    [
        ("'unterminated", "$EDITOR is malformed"),
        ("daita-editor-that-does-not-exist", "$EDITOR command is unavailable"),
        (
            shlex.join((sys.executable, "-c", "import sys; sys.exit(7)")),
            "$EDITOR exited with status 7",
        ),
    ],
)
def test_cli_4_editor_configuration_failures_never_write_and_release_lock(
    editor: str | None,
    expected: str,
):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "editor-failure"))
        asyncio.run(_seed_knowledge(root, "editor-failure"))
        environment = {} if editor is None else {"EDITOR": editor}
        with patch.dict(os.environ, environment, clear=True):
            code, stdout, stderr = _invoke(
                ["--no-host", "--root", str(root), "memory", "edit", "editor-failure"]
            )
        knowledge = asyncio.run(_complete_knowledge(root, "editor-failure"))
        asyncio.run(_open_and_close_agent(root, "editor-failure"))

    assert code == 1
    assert stdout == ""
    assert expected in stderr
    assert knowledge[:2] == ("Initial memory", "Initial user profile")


def test_cli_4_editor_interruption_never_writes_and_releases_lock():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "editor-interrupt"))
        asyncio.run(_seed_knowledge(root, "editor-interrupt"))
        with (
            patch.dict(os.environ, {"EDITOR": "unused-editor"}, clear=True),
            patch.object(cli.subprocess, "run", side_effect=KeyboardInterrupt),
        ):
            code, stdout, stderr = _invoke(
                ["--no-host", "--root", str(root), "memory", "edit", "editor-interrupt"]
            )
        knowledge = asyncio.run(_complete_knowledge(root, "editor-interrupt"))
        asyncio.run(_open_and_close_agent(root, "editor-interrupt"))

    assert code == 130
    assert stdout == ""
    assert stderr == "Chat interrupted.\n"
    assert knowledge[:2] == ("Initial memory", "Initial user profile")


def test_cli_4_malformed_skill_edit_never_partially_writes_and_releases_lock():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "malformed-edit"))
        asyncio.run(_seed_knowledge(root, "malformed-edit"))
        editor = _replacement_editor(
            root,
            "# wrong-name\n\nChanged\n\n## Instructions\n\nChanged\n",
            name="malformed",
        )
        with patch.dict(os.environ, {"EDITOR": editor}, clear=True):
            code, stdout, stderr = _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "skills",
                    "edit",
                    "malformed-edit",
                    "monthly-revenue",
                ]
            )
        _, skill = asyncio.run(_knowledge(root, "malformed-edit"))
        asyncio.run(_open_and_close_agent(root, "malformed-edit"))

    assert code == 1
    assert stdout == ""
    assert "edited skill must keep the exact" in stderr
    assert skill == Skill(
        "monthly-revenue",
        "Initial description",
        "Initial instructions",
    )


def test_cli_4_file_and_public_validation_failures_preserve_prior_state():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        asyncio.run(_create_agent(root, "invalid-input"))
        asyncio.run(_seed_knowledge(root, "invalid-input"))
        invalid_utf8 = root / "invalid-utf8.txt"
        invalid_utf8.write_bytes(b"valid-prefix\xff")
        instructions = root / "instructions.txt"
        instructions.write_text("Valid instructions", encoding="utf-8")

        failures = (
            _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "memory",
                    "set",
                    "invalid-input",
                    "--target",
                    "memory",
                    "--file",
                    str(invalid_utf8),
                ]
            ),
            _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "memory",
                    "set",
                    "invalid-input",
                    "--target",
                    "memory",
                    "--file",
                    str(root / "missing.txt"),
                ]
            ),
            _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "memory",
                    "set",
                    "invalid-input",
                    "--target",
                    "memory",
                    "--file",
                    "-",
                ],
                stdin="x" * 2_201,
            ),
            _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "skills",
                    "save",
                    "invalid-input",
                    "INVALID_NAME",
                    "--description",
                    "Invalid skill",
                    "--instructions-file",
                    str(instructions),
                ]
            ),
            _invoke(
                [
                    "--no-host",
                    "--root",
                    str(root),
                    "skills",
                    "save",
                    "invalid-input",
                    "monthly-revenue",
                    "--description",
                    "Changed description",
                    "--instructions-file",
                    "-",
                ],
                stdin="x" * 12_001,
            ),
        )
        knowledge = asyncio.run(_complete_knowledge(root, "invalid-input"))
        asyncio.run(_open_and_close_agent(root, "invalid-input"))

    assert all(code == 1 and stdout == "" for code, stdout, _ in failures)
    assert "codec can't decode" in failures[0][2]
    assert "No such file" in failures[1][2]
    assert "2200 character limit" in failures[2][2]
    assert "must match [a-z][a-z0-9-]{0,63}" in failures[3][2]
    assert "12000 character limit" in failures[4][2]
    assert knowledge[0] == "Initial memory"
    assert knowledge[2] == (SkillSummary("monthly-revenue", "Initial description"),)


def test_cli_4_shell_mutations_delegate_through_public_agent_methods_only():
    class FakeAgent:
        def __init__(self) -> None:
            self.set_memory = AsyncMock()
            self.save_skill = AsyncMock(return_value=True)
            self.close = AsyncMock()

    fake = FakeAgent()
    open_agent = AsyncMock(return_value=fake)
    with patch.object(cli.Agent, "open", open_agent):
        memory_result = _invoke(
            [
                "--no-host",
                "memory",
                "set",
                "public-only",
                "--target",
                "memory",
                "--file",
                "-",
            ],
            stdin="Public memory",
        )
        skill_result = _invoke(
            [
                "--no-host",
                "skills",
                "save",
                "public-only",
                "public-skill",
                "--description",
                "Public description",
                "--instructions-file",
                "-",
            ],
            stdin="Public instructions",
        )

    assert memory_result[0] == skill_result[0] == 0
    fake.set_memory.assert_awaited_once_with("Public memory")
    fake.save_skill.assert_awaited_once_with(
        "public-skill",
        "Public description",
        "Public instructions",
    )
    assert fake.close.await_count == 2


def test_cli_stopped_run_retains_committed_routine_without_dumping_contract():
    from daita.llm.models import CanonicalMessage, ToolResultBlock
    from daita.loop.models import LoopExit, LoopExitKind, RunInput, Transcript

    run = RunInput(
        id="run-stopped",
        agent_id="agent",
        conversation_id="conversation",
        message="create routine",
        created_at=datetime.now(UTC),
    )
    result = LoopExit(
        run_id=run.id,
        conversation_id="conversation",
        kind=LoopExitKind.FAILED,
        reason="token_budget_insufficient",
        created_at=run.created_at,
    )
    receipt = ToolResultBlock(
        call_id="call-create",
        capability_id="routines.create",
        executor_id="routines.create.executor",
        output_sha256="sha256:" + "a" * 64,
        output={
            "kind": "routine.receipt",
            "data": {
                "action": "create",
                "routine": {
                    "routine_id": "routine-committed",
                    "revision": 1,
                    "state": "active",
                },
            },
        },
    )
    transcript = Transcript(
        run,
        (
            run.start_message(),
            CanonicalMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    ToolCall(
                        "call-create",
                        "routine_save",
                        {"authorized_instruction": "PRIVATE INSTRUCTION"},
                    ),
                ),
            ),
            CanonicalMessage(role=MessageRole.TOOL, content=(receipt,)),
        ),
    )
    agent = AsyncMock()
    agent.run.return_value = result
    agent.transcript.return_value = transcript
    agent.analysis_usage.return_value = None
    args = cli.build_parser().parse_args(
        ["--no-host", "run", "runner", "create routine"]
    )
    with patch.object(Agent, "open", new=AsyncMock(return_value=agent)):
        record = asyncio.run(cli._execute(args))
    assert isinstance(record, dict)
    assert record["status"] == "failed" and record["text"] is None
    assert (
        "routine-committed" in record["notice"]
        and "not rolled back" in record["notice"]
    )
    assert record["tool_results"][0]["is_error"] is False
    assert "create committed" in record["tool_results"][0]["summary"]
    assert "PRIVATE INSTRUCTION" not in json.dumps(record)


def _routine_result_delivery() -> DeliveryInspection:
    (target,) = inbox_distribution_plan("conversation-1").targets
    return DeliveryInspection(
        delivery=construct_logical_delivery(
            delivery_id="delivery-1",
            agent_id="agent-1",
            conversation_id="conversation-1",
            subject_kind=DeliverySubjectKind.ROUTINE_OCCURRENCE,
            subject_id="occurrence-1",
            target=target,
            conclusion_kind=OutcomeConclusionKind.TERMINAL_RUN,
            conclusion_state=OutcomeState.SUCCEEDED,
            conclusion_id="run-1",
            conclusion_digest="sha256:" + "1" * 64,
            conclusion_preview="The current value is 7.",
            conclusion_preview_truncated=False,
            resulting_run_id="run-1",
            artifact_references=(),
            effective_sensitivity=ModelSensitivity.INTERNAL,
            provenance_digest="sha256:" + "2" * 64,
            failure_code=None,
            observed_at=datetime(2026, 9, 1, 12, tzinfo=UTC),
        )
    )


def test_work_show_prints_every_board_column_for_a_local_agent(
    tmp_path: Path,
) -> None:
    asyncio.run(_create_agent(tmp_path, "atlas"))
    code, stdout, stderr = _invoke(
        [
            "--no-host",
            "--root",
            str(tmp_path),
            "work",
            "show",
            "atlas",
            "--done-hours",
            "168",
        ]
    )
    assert code == 0, stderr
    board = json.loads(stdout)
    assert set(board) == {"generated_at", "columns", "truncated"}
    columns = ("scheduled", "running", "needs_you", "done")
    assert board["columns"] == {column: [] for column in columns}
    assert board["truncated"] == {column: 0 for column in columns}
    assert stderr == ""


@pytest.mark.parametrize("hours", ["0", "169", "-1"])
def test_work_show_rejects_done_hours_outside_one_week(
    tmp_path: Path, hours: str
) -> None:
    asyncio.run(_create_agent(tmp_path, "atlas"))
    code, stdout, stderr = _invoke(
        [
            "--no-host",
            "--root",
            str(tmp_path),
            "work",
            "show",
            "atlas",
            "--done-hours",
            hours,
        ]
    )
    assert (code, stdout) == (1, "")
    assert "done window must be positive and at most seven days" in stderr


@pytest.mark.parametrize("command", ["inspect", "dismiss"])
def test_work_inspect_and_dismiss_project_one_exact_delivery(
    tmp_path: Path, command: str
) -> None:
    inspection = _routine_result_delivery()
    view = delivery_view(inspection.delivery)
    fake = SimpleNamespace(
        inspect_delivery=AsyncMock(return_value=inspection),
        acknowledge_delivery=AsyncMock(return_value=view),
        close=AsyncMock(),
    )
    args = cli.build_parser().parse_args(
        ["--no-host", "--root", str(tmp_path), "work", command, "atlas", "delivery-1"]
    )
    with patch.object(Agent, "open", new=AsyncMock(return_value=fake)):
        result = asyncio.run(cli._execute(args))
    if command == "inspect":
        assert result == delivery_inspection_projection(inspection)
        fake.inspect_delivery.assert_awaited_once_with("delivery-1")
        fake.acknowledge_delivery.assert_not_awaited()
    else:
        assert result == delivery_view_projection(view)
        fake.acknowledge_delivery.assert_awaited_once_with("delivery-1")
        fake.inspect_delivery.assert_not_awaited()
    fake.close.assert_awaited_once()


@pytest.mark.parametrize("command", ["inspect", "dismiss"])
def test_work_inspect_and_dismiss_report_an_unknown_delivery(
    tmp_path: Path, command: str
) -> None:
    fake = SimpleNamespace(
        inspect_delivery=AsyncMock(return_value=None),
        acknowledge_delivery=AsyncMock(return_value=None),
        close=AsyncMock(),
    )
    args = cli.build_parser().parse_args(
        [
            "--no-host",
            "--root",
            str(tmp_path),
            "work",
            command,
            "atlas",
            "delivery-missing",
        ]
    )
    with patch.object(Agent, "open", new=AsyncMock(return_value=fake)):
        with pytest.raises(ValueError, match="delivery not found"):
            asyncio.run(cli._execute(args))
    fake.close.assert_awaited_once()


async def _attach_folder(root: Path, name: str) -> str:
    folder = root.parent / "drop"
    folder.mkdir()
    (folder / "orders.csv").write_text("region,amount\nnorth,10\n", encoding="utf-8")
    agent = await Agent.open(name, root=root, workspace=workspace_for(root))
    try:
        return (await agent.attach(FolderSource(folder, name="Drop folder"))).id
    finally:
        await agent.close()


def _routine_result(stdout: str) -> dict[str, Any]:
    """The review and its prompt print first; the record ends the last line."""

    last = stdout.strip().splitlines()[-1]
    return json.loads(last[last.index("{") :])


def test_cli_routines_create_and_update_round_trip_one_routine_intent() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve() / "state"
        asyncio.run(_create_agent(root, "routine-agent"))
        source_id = asyncio.run(_attach_folder(root, "routine-agent"))
        base = ["--no-host", "--root", str(root), "routines"]
        created_code, created_stdout, created_stderr = _invoke(
            [
                *base,
                "create",
                "routine-agent",
                "--title",
                "Hourly orders",
                "--prompt",
                "Report the order total.",
                "--schedule",
                '{"kind": "interval", "interval_seconds": 3600, '
                '"anchor_after_seconds": 600}',
                "--source",
                "Drop folder",
            ],
            stdin="y\n",
        )
        spec = root / "routine.json"
        spec.write_text(
            json.dumps(
                {
                    "title": "Once from a file",
                    "prompt": "Report the order total once.",
                    "schedule": {"kind": "once", "after_seconds": 3600},
                }
            ),
            encoding="utf-8",
        )
        spec_code, spec_stdout, _ = _invoke(
            [*base, "create", "routine-agent", "--spec", str(spec)], stdin="y\n"
        )
        created = _routine_result(created_stdout)
        updated_code, updated_stdout, updated_stderr = _invoke(
            [
                *base,
                "update",
                "routine-agent",
                str(created["routine_id"]),
                "--schedule",
                '{"kind": "calendar", "timezone": "America/Chicago", '
                '"hour": 9, "minute": 0}',
            ],
            stdin="y\n",
        )

    assert (created_code, created_stderr) == (0, "")
    # One confirmation shows the title, local-time schedule, prompt and sources.
    assert created_stdout.count("Approval required") == 1
    for shown in (
        "Hourly orders",
        "Every 1 hour from",
        "Report the order total.",
        "Drop folder",
    ):
        assert shown in created_stdout
    assert created["title"] == "Hourly orders"
    assert created["prompt"] == "Report the order total."
    assert created["source_ids"] == [source_id]
    assert created["schedule"]["kind"] == "interval"
    assert created["revision"] == 1

    assert spec_code == 0
    from_file = _routine_result(spec_stdout)
    assert from_file["title"] == "Once from a file"
    assert from_file["schedule"]["kind"] == "once"
    assert from_file["source_ids"] == []

    assert (updated_code, updated_stderr) == (0, "")
    updated = _routine_result(updated_stdout)
    assert updated["routine_id"] == created["routine_id"]
    assert updated["revision"] == 2
    assert updated["schedule"]["kind"] == "calendar"
    # Fields the update omitted keep their stored values.
    for kept in ("title", "prompt", "source_ids", "conversation_id"):
        assert updated[kept] == created[kept]


def test_a_host_command_accepts_the_home_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from daita import LocalFileAccess, LocalWorkspace
    from daita.cli_commands import _host_workspace
    from daita.llm import ModelSensitivity

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    # Was refused with "the user home directory cannot be a workspace".
    _host_workspace(LocalWorkspace(tmp_path, access=LocalFileAccess.COMPUTER))
    with pytest.raises(ValueError, match="needs --no-host"):
        _host_workspace(
            LocalWorkspace(
                tmp_path,
                sensitivity=ModelSensitivity.CONFIDENTIAL,
                access=LocalFileAccess.COMPUTER,
            )
        )
