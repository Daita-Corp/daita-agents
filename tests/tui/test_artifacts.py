"""Component-owned tests split from ``test_public_surfaces.py``."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from io import StringIO

import pytest
from rich.color import ColorType
from rich.console import Console, RenderableType
from textual.widgets import Collapsible, Footer, OptionList, Static

from daita import connect
from daita.artifacts import ArtifactError, ArtifactPayload, ArtifactRef
from daita.artifacts.models import (
    ArtifactAuthorship,
    ArtifactProvenance,
    ArtifactResourceBinding,
)
from daita.artifacts.renderers import (
    XLSX_MEDIA_TYPE,
    ExactXlsxProvenance,
    render_exact_xlsx,
)
from daita.tui.app import DaitaApp
from daita.tui.screens.artifacts import (
    MAX_PREVIEW_BYTES,
    ArtifactsScreen,
    render_artifact_list_row,
    render_artifact_preview,
)
from daita.tui.screens.confirm import ConfirmScreen
from tests.artifacts._public_surface_support import (
    CanonicalMessage,
    MessageRole,
    Path,
    RunInput,
    ToolCall,
    ToolResultBlock,
    Transcript,
    _create_artifact_agent,
    _surface_records,
    artifact_delivery_messages,
    delivery_module,
)
from tests.support.host import StartHost, host_workspace
from tests.support.workspace import workspace_for
from tests.tui._support import settle_until


async def _wait_for_actions(manager: ArtifactsScreen) -> None:
    workers = tuple(worker for worker in manager.workers if worker.node is manager)
    if workers:
        await asyncio.wait_for(manager.workers.wait_for_complete(workers), timeout=5)


def _render_text(renderable: RenderableType, *, width: int = 80) -> str:
    buffer = StringIO()
    Console(file=buffer, width=width, color_system=None).print(renderable)
    return buffer.getvalue()


def test_terminal_renders_authoritative_saved_path_and_truthful_delivery_failure() -> (
    None
):
    ref, receipt, result = _surface_records()
    assert any(
        receipt.filename in getattr(item, "filename", "")
        or getattr(item, "saved_path", "") == receipt.saved_path
        for item in result.artifact_deliveries
    )
    run = RunInput(
        id=ref.run_id,
        agent_id="agent-one",
        message="save a file",
        created_at=ref.created_at,
        conversation_id=ref.conversation_id,
    )
    failed = Transcript(
        run=run,
        messages=(
            CanonicalMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    ToolCall(
                        id="save",
                        name="artifact_save_local",
                        arguments={
                            "artifact_id": ref.artifact_id,
                            "mode": "create_new",
                            "destination_id": "default",
                        },
                    ),
                ),
            ),
            CanonicalMessage(
                role=MessageRole.TOOL,
                content=(
                    ToolResultBlock(
                        call_id="save",
                        is_error=True,
                        output={
                            "error": {
                                "code": "artifact_downloads_unavailable",
                                "message": "Downloads is unavailable.",
                            }
                        },
                    ),
                ),
            ),
        ),
    )
    failed_messages = artifact_delivery_messages(failed.tool_pairs)
    assert any(
        "remains available; local delivery failed" in text for text in failed_messages
    )

    uncertain_edit = Transcript(
        run=run,
        messages=(
            CanonicalMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    ToolCall(
                        id="replace",
                        name="artifact_save_local",
                        arguments={
                            "artifact_id": ref.artifact_id,
                            "mode": "replace_bound_file",
                        },
                    ),
                ),
            ),
            CanonicalMessage(
                role=MessageRole.TOOL,
                content=(
                    ToolResultBlock(
                        call_id="replace",
                        output={
                            "kind": "artifact.delivery_receipt",
                            "data": {
                                "artifact_id": ref.artifact_id,
                                "mode": "replace_bound_file",
                                "outcome": "uncertain",
                                "relative_path": "config.yaml",
                            },
                        },
                    ),
                ),
            ),
        ),
    )
    uncertain_messages = artifact_delivery_messages(uncertain_edit.tool_pairs)
    assert any(
        "update outcome for local file config.yaml is uncertain" in text
        for text in uncertain_messages
    )

    not_delivered = Transcript(
        run=run,
        messages=(
            CanonicalMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    ToolCall(
                        id="create",
                        name="file_write",
                        arguments={
                            "name": "analysis.txt",
                            "content": "report",
                        },
                    ),
                ),
            ),
            CanonicalMessage(
                role=MessageRole.TOOL,
                content=(
                    ToolResultBlock(
                        call_id="create",
                        output={
                            "kind": "artifact.document",
                            "data": {"format": "txt", "character_count": 6},
                            "artifact": {"artifact_id": ref.artifact_id},
                            "delivery_status": "not_delivered",
                        },
                    ),
                ),
            ),
        ),
    )
    not_delivered_messages = artifact_delivery_messages(not_delivered.tool_pairs)
    assert any(
        "was created internally but was not saved locally" in text
        for text in not_delivered_messages
    )


@pytest.mark.tui_driven
@pytest.mark.integration
async def test_artifact_command_manages_registered_files_after_history_clear(
    tmp_path, start_host: StartHost
):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    harness = await start_host(agent_options={"downloads_directory": downloads})
    built, ref = await _create_artifact_agent(harness.root, "tui-artifacts", downloads)
    await built.close()
    agent = await connect("tui-artifacts", cwd=harness.work(), root=harness.root)
    await agent.clear_conversations()
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = agent
    try:
        invalid = await app.controller.dispatch_command("/artifacts delete")
        assert invalid.kind == "notice"
        assert "Usage: /artifacts" in invalid.message
        async with app.run_test(size=(80, 24)) as pilot:
            try:
                await app._show_chat()
                await pilot.press(
                    "/", "a", "r", "t", "i", "f", "a", "c", "t", "s", "enter", "enter"
                )
                await settle_until(
                    pilot, lambda: isinstance(app.screen, ArtifactsScreen)
                )
                assert isinstance(app.screen, ArtifactsScreen)
                manager = app.screen
                await _wait_for_actions(manager)
                listing = manager.query_one("#artifacts-list", OptionList)
                await settle_until(pilot, lambda: listing.option_count == 1)
                assert (
                    manager.query_one("#artifacts-list", OptionList).option_count == 1
                )
                details = manager.query_one("#artifacts-details", Collapsible)
                assert details.collapsed
                assert ref.artifact_id not in str(
                    manager.query_one("#artifacts-overview", Static).content
                )
                await pilot.press("i")
                await pilot.pause()
                assert not details.collapsed
                assert ref.artifact_id in str(
                    manager.query_one("#artifacts-metadata", Static).content
                )
                await pilot.press("i")
                await pilot.pause()
                assert details.collapsed
                assert not manager.check_action("next", ())
                assert (
                    manager.query_one(Footer).region.bottom
                    <= manager.query_one("#artifacts-manager").region.bottom
                )
                await pilot.press("v")
                await _wait_for_actions(manager)
                detail = manager.query_one("#artifacts-detail", Static)
                await settle_until(
                    pilot, lambda: "surface payload" in str(detail.content)
                )
                assert "surface payload" in str(
                    manager.query_one("#artifacts-detail", Static).content
                )

                await pilot.press("s")
                await pilot.pause()
                assert isinstance(app.screen, ConfirmScreen)
                await pilot.press("y")
                await _wait_for_actions(manager)
                await settle_until(pilot, (downloads / "result.txt").exists)
                assert (downloads / "result.txt").read_bytes() == b"surface payload\n"
                assert str(downloads / "result.txt") in str(
                    manager.query_one("#artifacts-notice", Static).content
                )

                await pilot.press("d")
                await pilot.pause()
                assert isinstance(app.screen, ConfirmScreen)
                await pilot.press("escape")
                await _wait_for_actions(manager)
                assert await agent.list_artifacts() == (ref,)
                await pilot.press("d")
                await pilot.pause()
                assert isinstance(app.screen, ConfirmScreen)
                await pilot.press("y")
                await _wait_for_actions(manager)
                await settle_until(pilot, lambda: listing.option_count == 0)
                assert (
                    manager.query_one("#artifacts-list", OptionList).option_count == 0
                )
                assert not manager.check_action("delete", ())
                assert "Artifact deleted" in str(
                    manager.query_one("#artifacts-notice", Static).content
                )
                assert await agent.list_artifacts() == ()
                assert not (
                    agent.home / "artifacts" / ref.run_id / ref.artifact_id
                ).exists()
                assert (downloads / "result.txt").exists()
                await pilot.press("escape")
                assert app.screen is not manager
            finally:
                app.exit(0)

    finally:
        await agent.close()
    # Close it in the host so the check reads the agent home afresh.
    await harness.http.post("/v1/agents/tui-artifacts/close")
    reopened = await connect("tui-artifacts", cwd=harness.work(), root=harness.root)
    try:
        assert await reopened.list_artifacts() == ()
    finally:
        await reopened.close()


@pytest.mark.tui_driven
async def test_artifact_manager_browses_all_pages_and_returns_from_deleted_last_page(
    monkeypatch,
):
    ref, _, _ = _surface_records()
    items = tuple(
        replace(ref, artifact_id=f"artifact-{index:032x}") for index in range(51)
    )
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def listing(*, limit, offset):
        return items[offset : offset + limit]

    async def delete(artifact_id):
        nonlocal items
        items = tuple(item for item in items if item.artifact_id != artifact_id)
        return True

    monkeypatch.setattr(app.controller, "list_artifacts", listing)
    monkeypatch.setattr(app.controller, "delete_artifact", delete)
    async with app.run_test(size=(100, 35)) as pilot:
        try:
            manager = ArtifactsScreen()
            await app.push_screen(manager)
            await _wait_for_actions(manager)
            await pilot.pause()
            assert manager.query_one("#artifacts-list", OptionList).option_count == 50
            assert not manager.check_action("previous", ())
            await pilot.press("right")
            await _wait_for_actions(manager)
            await pilot.pause()
            assert manager.query_one("#artifacts-list", OptionList).option_count == 1
            assert not manager.check_action("next", ())
            await pilot.press("d")
            await pilot.pause()
            assert isinstance(app.screen, ConfirmScreen)
            await pilot.press("y")
            await _wait_for_actions(manager)
            await pilot.pause()
            assert manager.query_one("#artifacts-list", OptionList).option_count == 50
            assert not manager.check_action("previous", ())
            assert not manager.check_action("next", ())

        finally:
            app.exit(0)


@pytest.mark.tui_driven
@pytest.mark.parametrize("code", ["artifact_busy", "artifact_storage_failed"])
async def test_artifact_manager_shows_deletion_failures_and_reloads_inventory(
    monkeypatch, code
):
    ref, _, _ = _surface_records()
    items: tuple[ArtifactRef, ...] = (ref,)
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def listing(*, limit, offset):
        return items[offset : offset + limit]

    async def delete(artifact_id):
        nonlocal items
        if code == "artifact_storage_failed":
            items = ()
        raise ArtifactError(
            code,
            "Cannot finish deletion.",
            {"stage": "delete_cleanup"} if code == "artifact_storage_failed" else {},
        )

    monkeypatch.setattr(app.controller, "list_artifacts", listing)
    monkeypatch.setattr(app.controller, "delete_artifact", delete)
    async with app.run_test(size=(100, 35)) as pilot:
        try:
            manager = ArtifactsScreen()
            await app.push_screen(manager)
            await _wait_for_actions(manager)
            await pilot.pause()
            await pilot.press("d")
            await pilot.pause()
            await pilot.press("y")
            await _wait_for_actions(manager)
            await pilot.pause()
            error = str(manager.query_one("#artifacts-error", Static).content)
            assert code in error
            assert "Artifact deleted" not in str(
                manager.query_one("#artifacts-notice", Static).content
            )
            assert manager.query_one("#artifacts-list", OptionList).option_count == len(
                items
            )
            assert not manager.query_one("#artifacts-list", OptionList).disabled

        finally:
            app.exit(0)


def test_artifact_preview_bounds_text_and_preserves_literal_markup():
    ref, _, _ = _surface_records()
    content = ("[bold]literal[/]\x1b[31m\n" + "é" * MAX_PREVIEW_BYTES).encode("utf-8")
    payload = ArtifactPayload(replace(ref, byte_size=len(content)), content)
    preview = _render_text(render_artifact_preview(payload))
    assert "[bold]literal[/]" in preview
    assert "\x1b" not in preview
    assert "Preview truncated" in preview
    assert len(preview) < MAX_PREVIEW_BYTES + 100


def test_generated_artifact_rows_show_readable_names_and_distinct_row_numbers():
    ref, _, _ = _surface_records()
    ref = replace(
        ref,
        filename="data-profile-job-" + "1" * 32 + ".json",
        byte_size=1613,
        media_type="application/json",
    )
    first = _render_text(render_artifact_list_row(ref, 1), width=64)
    second = _render_text(render_artifact_list_row(ref, 2), width=64)
    assert "Data profile" in first
    assert "JSON" in first
    assert "1.6 KB" in first
    assert ref.created_at.astimezone().strftime("%I:%M:%S %p") in first
    assert "1" * 32 not in first
    assert ref.artifact_id not in first
    assert first.lstrip().startswith("1 ")
    assert second.lstrip().startswith("2 ")


@pytest.mark.tui_driven
@pytest.mark.parametrize("size", [(80, 24), (100, 38)])
async def test_artifact_manager_gives_previews_space_and_supports_keyboard_browsing(
    monkeypatch, size
):
    ref, _, _ = _surface_records()
    # Enough columns that the preview has to scroll in the taller window too.
    content = b'{"kind":"data_profile","columns":[%s]}' % b",".join(
        b'{"name":"column_%d","count":14}' % index for index in range(12)
    )
    items = tuple(
        replace(
            ref,
            artifact_id=f"artifact-{index:032x}",
            filename="data-profile-job-" + "1" * 32 + ".json",
            media_type="application/json",
            byte_size=len(content),
        )
        for index in range(2)
    )
    reads = []
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def listing(*, limit, offset):
        return items[offset : offset + limit]

    async def read(artifact_id):
        reads.append(artifact_id)
        return ArtifactPayload(
            next(item for item in items if item.artifact_id == artifact_id), content
        )

    monkeypatch.setattr(app.controller, "list_artifacts", listing)
    monkeypatch.setattr(app.controller, "read_artifact", read)
    async with app.run_test(size=size) as pilot:
        try:
            manager = ArtifactsScreen()
            await app.push_screen(manager)
            await _wait_for_actions(manager)
            await pilot.pause()
            await pilot.press("enter")
            await _wait_for_actions(manager)
            await pilot.pause()
            preview = manager.query_one("#artifacts-detail", Static)
            assert preview.render_line(1).text.startswith('  "kind":')
            scrolling = manager.query_one("#artifacts-detail-scroll")
            assert scrolling.region.height >= 3
            if size[1] > 30:
                assert scrolling.region.height >= 8
            await pilot.press("pagedown")
            await pilot.pause()
            assert scrolling.scroll_y > 0
            assert manager.check_action("delete", ())
            assert manager.check_action("preview", ())
            assert not manager.check_action("next", ())
            await pilot.press("down", "enter")
            await _wait_for_actions(manager)
            await pilot.pause()
            assert reads == [items[0].artifact_id, items[1].artifact_id]
            assert manager.query_one("#artifacts-details", Collapsible).collapsed
            assert scrolling.scroll_y == 0
            assert (
                manager.query_one(Footer).region.bottom
                <= manager.query_one("#artifacts-manager").region.bottom
            )
        finally:
            app.exit(0)


@pytest.mark.tui_driven
async def test_a_file_opened_from_the_artifacts_tab_shows_its_preview(monkeypatch):
    ref, _, _ = _surface_records()
    content = b'{"kind":"data_profile"}'
    items = tuple(
        replace(
            ref,
            artifact_id=f"artifact-{index:032x}",
            media_type="application/json",
            byte_size=len(content),
        )
        for index in range(2)
    )
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def listing(*, limit, offset, newest_first=False):
        return items[offset : offset + limit]

    async def read(artifact_id):
        return ArtifactPayload(
            next(item for item in items if item.artifact_id == artifact_id), content
        )

    monkeypatch.setattr(app.controller, "list_artifacts", listing)
    monkeypatch.setattr(app.controller, "read_artifact", read)
    async with app.run_test(size=(100, 35)) as pilot:
        try:
            manager = ArtifactsScreen(artifact_id=items[1].artifact_id)
            await app.push_screen(manager)
            await _wait_for_actions(manager)
            await pilot.pause()
            preview = manager.query_one("#artifacts-detail", Static)
            assert preview.render_line(1).text.startswith('  "kind":')
            # The screen is that file: no list to choose from, and Enter has no use.
            assert not manager.query_one("#artifacts-list", OptionList).display
            assert not manager.check_action("preview", ())
            assert manager.query_one("#artifacts-detail-scroll").region.height > 17
        finally:
            app.exit(0)


@pytest.mark.tui_driven
async def test_slash_searches_the_list_by_name_and_esc_clears_it(monkeypatch):
    ref, _, _ = _surface_records()
    items = tuple(
        replace(ref, artifact_id=f"artifact-{index:032x}", filename=filename)
        for index, filename in enumerate(("revenue.csv", "late-payers.md"))
    )
    deleted = []
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def listing(*, limit, offset, search=""):
        return tuple(item for item in items if search in item.filename)

    async def delete(artifact_id):
        deleted.append(artifact_id)
        return True

    monkeypatch.setattr(app.controller, "list_artifacts", listing)
    monkeypatch.setattr(app.controller, "delete_artifact", delete)
    async with app.run_test(size=(100, 35)) as pilot:
        try:
            manager = ArtifactsScreen()
            await app.push_screen(manager)
            await _wait_for_actions(manager)
            await pilot.pause()
            listing_widget = manager.query_one("#artifacts-list", OptionList)
            assert listing_widget.option_count == 2
            # The "d" is part of the search, not the Delete key.
            await pilot.press("slash", "m", "d")
            await settle_until(pilot, lambda: listing_widget.option_count == 1)
            assert listing_widget.get_option_at_index(0).id == items[1].artifact_id
            assert app.screen is manager and not deleted
            await pilot.press("escape")
            await settle_until(pilot, lambda: listing_widget.option_count == 2)
            assert app.screen is manager
            await pilot.press("escape")
            await pilot.pause()
            assert app.screen is not manager
        finally:
            app.exit(0)


@pytest.mark.parametrize(
    "media_type,content,expected",
    [
        (
            "application/json",
            b'{"kind":"data_profile","rows":[{"count":14}]}',
            '\n  "kind": "data_profile",',
        ),
        ("application/json", b"{broken:[bold]literal[/]}", "{broken:[bold]literal[/]}"),
        (
            "text/csv",
            b'name,count\n"Alice, Inc",14\n[bold]literal[/],0\n',
            "Alice, Inc",
        ),
        (
            "text/markdown",
            b"# Quarterly report\n\n**Revenue** is growing.\n\n```python\ncount = 14\n```",
            "Quarterly report",
        ),
    ],
)
def test_artifact_preview_formats_supported_content_without_treating_values_as_markup(
    media_type, content, expected
):
    ref, _, _ = _surface_records()
    preview = render_artifact_preview(
        ArtifactPayload(
            replace(ref, media_type=media_type, byte_size=len(content)), content
        )
    )
    rendered = _render_text(preview)
    assert expected in rendered
    if media_type == "text/csv":
        assert "name,count" not in rendered
        assert "[bold]literal[/]" in rendered
    if media_type == "text/markdown":
        assert "# Quarterly report" not in rendered
        assert "**Revenue**" not in rendered
        assert "count = 14" in rendered
        console = Console(force_terminal=True, color_system="truecolor")
        for segment in console.render(preview):
            if segment.style:
                for color in (segment.style.color, segment.style.bgcolor):
                    if color:
                        assert color.type in (ColorType.DEFAULT, ColorType.STANDARD)


def test_artifact_preview_reads_verified_xlsx_rows_and_marks_truncation():
    ref, _, _ = _surface_records()
    content = render_exact_xlsx(
        ("value",),
        ((f"row-{index}",) for index in range(21)),
        provenance=ExactXlsxProvenance(
            source_id="source-test",
            resource_ids=("resource-test",),
            sql_fingerprint="sha256:" + "2" * 64,
            parameters_sha256="sha256:" + "3" * 64,
            sensitivity=ref.sensitivity,
            created_at=ref.created_at,
        ),
    )
    ref = replace(
        ref,
        media_type=XLSX_MEDIA_TYPE,
        filename="table.xlsx",
        byte_size=len(content),
        provenance=ArtifactProvenance(
            authorship=ArtifactAuthorship.EXACT_SOURCE_DATA,
            resource_bindings=(
                ArtifactResourceBinding(
                    "source-test", "schema:1", "resource-test", "sha256:" + "1" * 64
                ),
            ),
            sql_fingerprint="sha256:" + "2" * 64,
            parameters_sha256="sha256:" + "3" * 64,
            columns=("value",),
            row_count=21,
        ),
    )
    preview = _render_text(render_artifact_preview(ArtifactPayload(ref, content)))
    assert "value" in preview
    assert "row-0" in preview
    assert "row-19" in preview
    assert "row-20" not in preview
    assert "Preview truncated" in preview


def test_open_reveal_and_folder_picker_are_user_actions_not_model_or_shell_tools() -> (
    None
):
    from daita.domains.data.export_capabilities import artifact_capability_declarations

    tool_names = {item.name for item in artifact_capability_declarations().tool_views}
    assert tool_names.isdisjoint(
        {"artifact_open", "artifact_reveal", "artifact_pick_folder"}
    )
    assert delivery_module.__file__ is not None
    delivery_source = Path(delivery_module.__file__).read_text(encoding="utf-8")
    assert "subprocess" not in delivery_source
    assert "shell=True" not in delivery_source
