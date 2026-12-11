"""Source contract checks for tests: the shipped kit, plus the live-folder check.

The general contracts live in :mod:`daita.sources.testing`; this module keeps
its old names importable and adds the check for the session's live folder.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import cast

import pytest

from daita import Agent
from daita.adapters.local_workspace import LocalWorkspaceError
from daita.domains.data.source_files import (
    FileSearchBackend,
    FileSearchRequest,
    PathPatternQueryRequest,
    PathPatternReadBackend,
    TextReadBackend,
    TextReadRequest,
)
from daita.domains.data.sql import validate_duckdb_read
from daita.sources.registry import SourceOperation
from daita.sources.testing import (
    CONTRACT_AGENT_ID,
    CONTRACT_NOW,
    ProbeMutation,
    ReconcilePass,
    StaticSources,
    assert_change_detection_contract,
    assert_source_type_contract,
    assert_tabular_read_contract,
    reconcile_pass,
    scoped_revisions,
)


async def assert_live_source_contract(
    agent: Agent,
    *,
    source_id: str,
    text_path: str,
    text: str,
    dataset_pattern: str,
) -> None:
    """Search, read and query one live uncataloged source through its type.

    ``text_path`` holds ``text`` (longer than one chunk is not required), and
    ``dataset_pattern`` matches a homogeneous structured dataset.
    """

    adapter_id = await agent._embedded._data_view.source_adapter_id(agent.id, source_id)
    assert adapter_id is not None
    source_type = agent._embedded._source_types.require(adapter_id)
    assert {
        SourceOperation.FILE_SEARCH,
        SourceOperation.TEXT_READ,
        SourceOperation.SQL_READ,
    } <= source_type.operations
    backends = agent._embedded._source_backends
    search = cast(FileSearchBackend, backends[SourceOperation.FILE_SEARCH][adapter_id])
    read = cast(TextReadBackend, backends[SourceOperation.TEXT_READ][adapter_id])
    query = cast(
        PathPatternReadBackend, backends[SourceOperation.PATH_QUERY][adapter_id]
    )
    assert source_id not in {item.id for item in await agent.list_sources()}

    found = await search.search_files(
        FileSearchRequest(
            agent_id=agent.id,
            run_id="contract-run",
            source_id=source_id,
            query=PurePosixPath(text_path).name,
            path=None,
            paths=None,
            mode="paths",
            glob=None,
            order_by="path",
            resource_ids=None,
        )
    )
    assert found.data["source_id"] == source_id
    assert any(
        item["path"].endswith(text_path)
        for item in cast(tuple[Mapping[str, str], ...], found.data["matches"])
    )
    assert found.sensitivity is not None and found.provenance

    chunk = await read.read_text(
        TextReadRequest(
            agent_id=agent.id,
            run_id="contract-run",
            source_id=source_id,
            path=text_path,
            cursor=None,
            position=None,
            resource_ids=None,
        )
    )
    assert chunk.data["content"] == text and chunk.data["complete"] is True
    assert isinstance(chunk.data["binding"], str)
    with pytest.raises(LocalWorkspaceError) as misused:
        await read.read_text(
            TextReadRequest(
                agent_id=agent.id,
                run_id="contract-run",
                source_id=source_id,
                path=None,
                cursor=cast(str, chunk.data["binding"]),
                position=None,
                resource_ids=None,
            )
        )
    assert misused.value.code == "cursor_invalid"

    validated = validate_duckdb_read("SELECT COUNT(*) AS n FROM data")
    rows = await query.query_path_pattern(
        PathPatternQueryRequest(
            agent_id=agent.id,
            run_id="contract-run",
            source_id=source_id,
            path_pattern=dataset_pattern,
            canonical_sql=validated.canonical_sql,
            sql_fingerprint=validated.sql_fingerprint,
            resource_ids=None,
        )
    )
    assert rows.data["columns"] == ("n",)
    assert rows.data["source_id"] == source_id


__all__ = [
    "CONTRACT_AGENT_ID",
    "CONTRACT_NOW",
    "ProbeMutation",
    "ReconcilePass",
    "StaticSources",
    "assert_change_detection_contract",
    "assert_live_source_contract",
    "assert_source_type_contract",
    "assert_tabular_read_contract",
    "reconcile_pass",
    "scoped_revisions",
]
