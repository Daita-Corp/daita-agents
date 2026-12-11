"""Shared helpers extracted from ``test_public_writes.py``."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

from daita import (
    Agent,
    MCPToolSelection,
)
from daita.adapters.mcp import SDKMCPClientFactory
from daita.capabilities import (
    ApprovalDecision,
)
from daita.catalog.models import (
    CatalogSync,
    CatalogSyncStatus,
    ResourceKind,
    Sensitivity,
    TabularColumn,
    TabularIndex,
)
from daita.llm.models import (
    FinishReason,
    ModelProfile,
    ModelRequest,
    ModelResponse,
    ModelSensitivity,
    ModelUsage,
    ToolCall,
    ToolResultBlock,
)
from daita.llm.pricing import CostEstimate
from daita.loop.models import LoopLimits
from daita.sources.models import DiscoveryRequest, SourceRegistration
from daita.sources.types.postgresql import postgresql as pg, postgresql_write as native
from tests.support.mcp import (
    conformance_identities,
    mock_transport,
)
from tests.support.workspace import workspace_for
from tests.support.write_database import Database

NOW = datetime(2026, 9, 6, 12, tzinfo=UTC)
TABLE = "public.companies"
UPSERT_SQL = (
    "INSERT INTO public.companies (domain, name, evidence_url) VALUES ($1, $2, $3) "
    "ON CONFLICT (domain) DO UPDATE "
    "SET name = EXCLUDED.name, evidence_url = EXCLUDED.evidence_url"
)


class ScriptedResearchModel:
    provider_id = "mock:native-acceptance"
    model_profile = ModelProfile(
        id=provider_id,
        context_window_tokens=64000,
        max_output_tokens=2000,
        supports_tools=True,
        supports_parallel_tools=True,
    )

    def __init__(self):
        self.steps: list[ModelResponse | Callable[[ModelRequest], ModelResponse]] = []
        self.requests: list[ModelRequest] = []

    def replace_script(
        self,
        steps: Iterable[ModelResponse | Callable[[ModelRequest], ModelResponse]],
    ) -> None:
        self.steps = list(steps)

    def supports_request_policy(self, request: ModelRequest) -> bool:
        return True

    def has_complete_pricing(self, request: ModelRequest) -> bool:
        return True

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        assert self.steps, "script exhausted"
        step = self.steps.pop(0)
        return step(request) if callable(step) else step


def response(*calls, text=None):
    return ModelResponse(
        finish_reason=FinishReason.TOOL_CALLS if calls else FinishReason.STOP,
        tool_calls=tuple(calls),
        text=text,
        usage=ModelUsage(cost_estimate=CostEstimate.complete(Decimal("0"))),
    )


def companies_structure(db: Database) -> pg.PostgreSQLStructure:
    """The one public.companies table every native-write fixture writes."""

    columns = tuple(
        TabularColumn(
            name=name,
            native_type="bigint" if name == "id" else "text",
            ordinal=i,
            nullable=name == "notes",
            native_type_namespace="pg_catalog",
            native_type_name="int8" if name == "id" else "text",
            primary_key_ordinal=1 if name == "id" else None,
            identity=name == "id",
            updatable=True,
            collation="C" if name != "id" else None,
        )
        for i, name in enumerate(("id", "domain", "name", "evidence_url", "notes"))
    )
    table = pg._TableStructure(
        "public",
        "companies",
        ResourceKind.TABLE,
        columns,
        (
            TabularIndex(
                "companies_domain_key",
                "btree",
                ("domain",),
                True,
                write_conflict_supported=True,
            ),
            TabularIndex(
                "companies_pkey", "btree", ("id",), True, write_conflict_supported=True
            ),
        ),
    )
    return pg.PostgreSQLStructure(
        (table,),
        (),
        db.structure_revision,
        inventory=((table.schema, table.name, table.kind, None),),
    )


def patch_fake_postgresql(monkeypatch, db: Database) -> None:
    """Route the write backend's connections to the in-memory database."""

    async def connect(*args, **kwargs):
        return db.connect()

    monkeypatch.setattr(native, "_connect", connect)


def research_server():
    """A fake MCP server whose one lookup returns a cited company finding."""

    server, _ = conformance_identities()
    server.results["lookup"] = {
        "content": [
            {
                "type": "text",
                "text": "New Co lists Acme as a customer. https://source.test/new; one source, coverage is incomplete.",
            }
        ],
        "structuredContent": {
            "answer": "New Co; https://source.test/new; model must assess the claim"
        },
        "isError": False,
    }
    return server


async def attach_research(agent, server, sensitivity: ModelSensitivity):
    return await agent.attach_mcp_server(
        endpoint=server.endpoint,
        selections=(
            MCPToolSelection(
                remote_name="lookup",
                local_alias="research",
                description="Research companies and return cited evidence.",
                result_sensitivity=sensitivity,
            ),
        ),
        maximum_outbound_sensitivity=sensitivity,
    )


async def create_fixture(
    tmp_path,
    monkeypatch,
    *,
    sensitivity=Sensitivity.RESTRICTED,
    limits: LoopLimits | None = None,
):
    clock = [NOW]
    db = Database()
    alpha = research_server()
    factory = SDKMCPClientFactory(http_transport=mock_transport(alpha))
    provider = ScriptedResearchModel()
    approvals = []

    async def approve(request):
        approvals.append(request)
        return ApprovalDecision.APPROVE

    agent = await Agent.create(
        "native-acceptance",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        model=provider,
        model_profile=provider.model_profile,
        limits=limits,
        clock=lambda: clock[0],
        mcp_client_factory=factory,
        approval_handler=approve,
    )
    registration = SourceRegistration.build(
        agent_id=agent.id,
        adapter_id="postgresql",
        native_identity="postgresql:companies",
        display_name="Company research",
        presentation_sensitivity=ModelSensitivity(sensitivity.value),
        configuration={
            "database": "research",
            "host": "db.fixture.test",
            "port": 5432,
            "schemas": ("public",),
            "ssl_mode": "require",
            "username": "writer",
        },
        attached_at=NOW,
    )
    structure = companies_structure(db)
    inventory, detail = pg._batches(
        DiscoveryRequest(
            agent_id=agent.id,
            source_id=registration.id,
            sync_id="native-admission",
            requested_at=NOW,
        ),
        structure,
    )
    detail = replace(
        detail,
        entries=tuple(
            replace(entry, resource=replace(entry.resource, sensitivity=sensitivity))
            for entry in detail.entries
        ),
    )
    await agent._embedded._store.commit_catalog(
        CatalogSync(
            id="native-admission",
            agent_id=agent.id,
            source_id=registration.id,
            adapter_id="postgresql",
            status=CatalogSyncStatus.SUCCEEDED,
            started_at=NOW,
            completed_at=NOW,
            source_revision=structure.source_revision,
            resource_count=len(detail.entries),
        ),
        (inventory, detail),
        registration=registration,
    )
    resource = detail.entries[0].resource
    constraints = {
        "allowed_operations": ("insert", "update"),
        "allowed_insert_columns": ("domain", "name", "evidence_url"),
        "allowed_update_columns": ("name", "evidence_url"),
        "max_rows": 10,
    }
    patch_fake_postgresql(monkeypatch, db)
    preview = await agent.preview_source_permissions(
        source_id=registration.id,
        read_mode="all",
        read_resource_ids=(),
        relational_write_scopes={TABLE: constraints},
    )
    await agent.apply_source_permissions(
        source_id=registration.id,
        confirmation_fingerprint=preview.confirmation_fingerprint,
    )
    status = await attach_research(agent, alpha, ModelSensitivity.RESTRICTED)
    home = agent.home
    await agent.close()

    agent = await Agent.open(
        "native-acceptance",
        root=tmp_path,
        workspace=workspace_for(tmp_path),
        model=provider,
        model_profile=provider.model_profile,
        limits=limits,
        clock=lambda: clock[0],
        mcp_client_factory=factory,
        approval_handler=approve,
    )
    batch = {
        "source_id": registration.id,
        "sql": UPSERT_SQL,
        "parameters": ("new.test", "New Co", "https://source.test/new"),
    }
    return (
        agent,
        provider,
        db,
        alpha,
        status.binding,
        resource,
        constraints,
        batch,
        clock,
        approvals,
    )


USAGE = ModelUsage(
    input_tokens=100,
    output_tokens=10,
    cost_estimate=CostEstimate.complete(Decimal("0")),
)
Step = ModelResponse | Callable[[ModelRequest], ModelResponse]


def measured_step(step: Step) -> Step:
    """Scheduled runs need measured usage; wrap a scripted step to report it."""

    if isinstance(step, ModelResponse):
        return replace(step, usage=USAGE)
    return lambda request: replace(step(request), usage=USAGE)


def tool_result(request: ModelRequest, call_id: str) -> ToolResultBlock:
    return next(
        block
        for message in request.messages
        for block in message.content
        if isinstance(block, ToolResultBlock) and block.call_id == call_id
    )


def scheduled_write_script(batch: Mapping[str, object]) -> list[Step]:
    """Write the fixture's one-row upsert in one call; report what happened."""

    def report(request: ModelRequest) -> ModelResponse:
        write = tool_result(request, "write")
        if not write.is_error:
            return response(text="Saved today's totals.")
        error = write.output["error"]
        assert isinstance(error, Mapping)
        return response(text=f"The write was refused ({error['code']}).")

    steps: list[Step] = [
        response(ToolCall("load", "toolbox_load", {"tool_names": ["data_write"]})),
        response(ToolCall("write", "data_write", dict(batch))),
        report,
    ]
    return [measured_step(step) for step in steps]
