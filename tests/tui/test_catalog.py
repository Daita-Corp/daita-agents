"""Component-owned tests split from ``test_screens.py``."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from daita.host.client import connect
from daita.sources.models import SourceHealth
from daita.tui.controller import SOURCE_REFRESH_ERRORS
from tests.support.host import StartHost, host_workspace, remote_agent
from tests.tui._support import (
    Button,
    CatalogScreen,
    ChatScreen,
    Composer,
    ConfirmScreen,
    DaitaApp,
    FormAgent,
    Input,
    OptionList,
    Path,
    PermissionsScreen,
    SecretReference,
    Select,
    SelectionScreen,
    SimpleNamespace,
    SourceEditScreen,
    SQLiteSource,
    Static,
    Tree,
    _create_sqlite_source,
    asyncio,
    settle_until,
    sqlite3,
    workspace_for,
)

pytestmark = pytest.mark.tui_driven


async def test_source_permissions_picker_remains_interactive_after_command_submit(
    tmp_path: Path, start_host: StartHost
):
    database = tmp_path / "permissions.sqlite"
    _create_sqlite_source(database, "records")
    harness = await start_host()
    opened = await remote_agent(harness, "permissions-picker")
    source = await opened.attach(SQLiteSource(database, name="Records"))
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(90, 28)) as pilot:
            try:
                await app._show_chat()
                composer = app.screen.query_one(Composer)
                composer.load_text("/source permissions")
                composer.action_submit()
                await settle_until(
                    pilot,
                    lambda: (
                        isinstance(app.screen, PermissionsScreen)
                        and bool(app.screen.query("#perm-source"))
                    ),
                )

                permissions = app.screen
                assert isinstance(permissions, PermissionsScreen)
                assert await pilot.click("#perm-source") is True
                await settle_until(
                    pilot, lambda: isinstance(app.screen, SelectionScreen)
                )

                picker = app.screen
                assert isinstance(picker, SelectionScreen)
                panel = picker.query_one("#picker")
                assert panel.styles.border_left[0] == "solid"
                assert panel.styles.background.ansi == -1
                picker_filter = picker.query_one("#picker-filter", Input)
                assert picker_filter.styles.border_left[0] == ""
                assert picker_filter.has_focus
                assert picker_filter.styles.border_bottom[0] == "heavy"
                assert picker.query_one("#picker-title").styles.color.ansi == -1
                listing = picker.query_one("#picker-options", OptionList)
                assert listing.styles.border_left[0] == ""
                assert listing.styles.background.ansi == -1
                assert (
                    listing.get_component_styles(
                        "option-list--option-highlighted"
                    ).text_style.reverse
                    is True
                )
                assert await pilot.click(listing, offset=(2, 0)) is True
                await settle_until(
                    pilot,
                    lambda: (
                        app.screen is permissions
                        and "Records"
                        in str(permissions.query_one("#perm-body", Static).content)
                    ),
                )

                assert app.screen is permissions
                assert isinstance(permissions, PermissionsScreen)
                assert permissions._source_id == source.id
                assert "Records" in str(
                    permissions.query_one("#perm-body", Static).content
                )
                app.exit(0)
            finally:
                app.exit(0)
    finally:
        await opened.close()


def _permissions_app(stored_max_rows: int = 25):
    """A permission screen over one stored scope on one table; records previews."""

    tickets = SimpleNamespace(
        resource_id="resource-tickets",
        display_name="support.tickets",
        resource_kind="table",
        eligible_assignment_columns=("priority", "ticket_status"),
        eligible_insert_columns=(),
    )
    state = SimpleNamespace(
        read_scope=SimpleNamespace(mode=SimpleNamespace(value="all"), resource_ids=()),
        relational_write_scopes=(
            SimpleNamespace(
                table="support.tickets",
                allowed_operations=("update",),
                allowed_insert_columns=(),
                allowed_update_columns=("priority", "ticket_status"),
                max_rows=stored_max_rows,
                constraints=lambda: {
                    "table": "support.tickets",
                    "allowed_operations": ("update",),
                    "allowed_insert_columns": (),
                    "allowed_update_columns": ("priority", "ticket_status"),
                    "max_rows": stored_max_rows,
                },
            ),
        ),
    )
    inspection = SimpleNamespace(
        source_id="source-postgresql",
        source_display_name="Support PostgreSQL",
        adapter_id="postgresql",
        state=state,
        resources=(tickets,),
        supports_relational_writes=True,
    )
    previews: list[dict[str, Any]] = []

    async def inspect(source_id: str):
        return inspection

    async def preview(**kwargs: object):
        previews.append(kwargs)
        return SimpleNamespace(
            source_id=inspection.source_id,
            before=state,
            after=state,
            confirmation_fingerprint="sha256:" + "1" * 64,
        )

    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    app.controller.inspect_source_permissions = inspect  # type: ignore[method-assign]
    app.controller.preview_source_permissions = preview  # type: ignore[method-assign]
    return app, inspection, previews


def _pick(app: DaitaApp, *identities: str) -> None:
    picker = app.screen
    assert isinstance(picker, SelectionScreen)
    listing = picker.query_one("#picker-options", OptionList)
    for identity in identities:
        listing.highlighted = next(
            index
            for index in range(listing.option_count)
            if str(listing.get_option_at_index(index).id) == identity
        )
        if picker._multi:
            picker.action_toggle_selected()
    picker.action_confirm()


async def test_choosing_no_operations_revokes_the_table():
    app, inspection, previews = _permissions_app()
    async with app.run_test(size=(100, 32)) as pilot:
        await app.push_screen(PermissionsScreen(source_id=inspection.source_id))
        permissions = app.screen
        assert await pilot.click("#perm-write") is True
        await pilot.pause()
        _pick(app, "resource-tickets")
        await pilot.pause()
        _pick(app, "update")  # stored operations start ticked; untick the last one
        await pilot.pause()

        assert app.screen is permissions
        assert previews[-1]["relational_write_scopes"] == {}
        app.exit(0)


async def test_editing_a_scope_never_lowers_its_row_limit_below_the_default():
    for stored, expected in ((25, 1_000), (5_000, 5_000)):
        app, inspection, previews = _permissions_app(stored_max_rows=stored)
        async with app.run_test(size=(100, 32)) as pilot:
            await app.push_screen(PermissionsScreen(source_id=inspection.source_id))
            assert await pilot.click("#perm-write") is True
            await pilot.pause()
            _pick(app, "resource-tickets")
            await pilot.pause()
            _pick(app, "delete")  # adds delete to the stored update
            await pilot.pause()

            updates = previews[-1]["relational_write_scopes"]
            assert updates["support.tickets"] == {
                "allowed_operations": ("update", "delete"),
                "max_rows": expected,
            }
            app.exit(0)


async def test_source_permissions_configures_exact_relational_write_scope():
    read_scope = SimpleNamespace(mode=SimpleNamespace(value="all"), resource_ids=())
    initial_state = SimpleNamespace(
        read_scope=read_scope,
        relational_write_scopes=(),
    )
    tickets = SimpleNamespace(
        resource_id="resource-tickets",
        display_name="support.tickets",
        resource_kind="table",
        eligible_assignment_columns=("priority", "ticket_status"),
        eligible_insert_columns=("ticket_id", "priority", "ticket_status"),
    )
    inspection = SimpleNamespace(
        source_id="source-postgresql",
        source_display_name="Support PostgreSQL",
        adapter_id="postgresql",
        state=initial_state,
        resources=(tickets,),
        supports_relational_writes=True,
    )
    preview_calls: list[dict[str, object]] = []
    apply_calls: list[dict[str, object]] = []

    async def inspect_source_permissions(source_id: str):
        assert source_id == inspection.source_id
        return inspection

    async def preview_source_permissions(**kwargs: object):
        preview_calls.append(kwargs)
        updates = kwargs["relational_write_scopes"]
        assert isinstance(updates, dict)
        scopes = tuple(
            SimpleNamespace(
                table=table,
                **columns,
                constraints=lambda table=table, columns=columns: {
                    "table": table,
                    **columns,
                },
            )
            for table, columns in updates.items()
        )
        after = SimpleNamespace(
            read_scope=SimpleNamespace(
                mode=SimpleNamespace(value=kwargs["read_mode"]),
                resource_ids=kwargs["read_resource_ids"],
            ),
            relational_write_scopes=scopes,
        )
        return SimpleNamespace(
            source_id=inspection.source_id,
            before=initial_state,
            after=after,
            confirmation_fingerprint="sha256:" + "1" * 64,
        )

    async def apply_source_permissions(**kwargs: object):
        apply_calls.append(kwargs)
        return inspection

    def choose_single(app: DaitaApp, identity: str) -> None:
        picker = app.screen
        assert isinstance(picker, SelectionScreen)
        listing = picker.query_one("#picker-options", OptionList)
        listing.highlighted = next(
            index
            for index in range(listing.option_count)
            if str(listing.get_option_at_index(index).id) == identity
        )
        picker.action_confirm()

    def choose_multi(app: DaitaApp, identity: str) -> None:
        picker = app.screen
        assert isinstance(picker, SelectionScreen)
        listing = picker.query_one("#picker-options", OptionList)
        listing.highlighted = next(
            index
            for index in range(listing.option_count)
            if str(listing.get_option_at_index(index).id) == identity
        )
        picker.action_toggle_selected()
        picker.action_confirm()

    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    app.controller.inspect_source_permissions = inspect_source_permissions  # type: ignore[method-assign]
    app.controller.preview_source_permissions = preview_source_permissions  # type: ignore[method-assign]
    app.controller.apply_source_permissions = apply_source_permissions  # type: ignore[method-assign]
    async with app.run_test(size=(100, 32)) as pilot:
        await app.push_screen(PermissionsScreen(source_id=inspection.source_id))
        permissions = app.screen
        assert isinstance(permissions, PermissionsScreen)

        assert await pilot.click("#perm-write") is True
        await pilot.pause()
        choose_single(app, tickets.resource_id)
        await pilot.pause()
        choose_multi(app, "update")
        await pilot.pause()

        assert app.screen is permissions
        assert preview_calls == [
            {
                "source_id": inspection.source_id,
                "read_mode": "all",
                "read_resource_ids": (),
                "relational_write_scopes": {
                    tickets.display_name: {
                        "allowed_operations": ("update",),
                        "max_rows": 1_000,
                    },
                },
            }
        ]
        body = str(permissions.query_one("#perm-body", Static).content)
        assert "Before → after" in body
        assert '"table": "support.tickets"' in body
        assert '"max_rows": 1000' in body

        assert await pilot.click("#perm-apply") is True
        await pilot.pause()
        assert apply_calls == [
            {
                "source_id": inspection.source_id,
                "confirmation_fingerprint": "sha256:" + "1" * 64,
            }
        ]
        app.exit(0)


async def test_source_edit_screen_reviews_and_switches_atomically(
    tmp_path: Path, start_host: StartHost
):
    current_path = tmp_path / "current.sqlite"
    edited_path = tmp_path / "edited.sqlite"
    _create_sqlite_source(current_path, "records")
    _create_sqlite_source(edited_path, "records")
    harness = await start_host()
    opened = await remote_agent(harness, "source-editor")
    await opened.attach(SQLiteSource(current_path, name="Warehouse"))
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(100, 34)) as pilot:
            await app._show_chat()
            await pilot.pause()
            command_task = asyncio.create_task(
                app._open_command_screen("source_edit", {})
            )
            await settle_until(
                pilot,
                lambda: isinstance(app.screen, SourceEditScreen)
                and bool(app.screen.query("#field-path")),
            )
            assert isinstance(app.screen, SourceEditScreen)
            app.screen.query_one("#field-path", Input).value = str(edited_path)
            apply_button = app.screen.query_one("#edit-source-apply", Button)
            apply_button.scroll_visible(animate=False)
            await pilot.pause()
            assert await pilot.click(apply_button, offset=(2, 1)) is True
            for _ in range(200):
                await pilot.pause(0.05)
                if isinstance(app.screen, ConfirmScreen):
                    break
            assert isinstance(app.screen, ConfirmScreen)
            await pilot.press("y")
            await command_task
            (active,) = tuple(
                item for item in await opened.list_sources() if item.active
            )
            assert active.configuration["path"] == str(edited_path)
            app.exit(0)
    finally:
        await opened.close()


async def test_postgresql_source_edit_probes_and_selects_schemas():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    saved = SecretReference.keychain("test-postgresql-edit")
    source = SimpleNamespace(
        id="source-postgresql",
        active=True,
        adapter_id="postgresql",
        display_name="Warehouse",
        configuration={
            "host": "127.0.0.1",
            "port": 5432,
            "database": "fixture",
            "username": "reader",
            "schemas": ["public"],
            "ssl_mode": "disable",
            "credential_ref": saved.to_uri(),
        },
    )
    agent = FormAgent(
        setting="schemas",
        choices=(("public", False), ("core", True), ("sales", True)),
        sources=(source,),
    )
    app.controller.agent = agent  # type: ignore[assignment]

    async with app.run_test(size=(100, 34)) as pilot:
        modal_task = asyncio.create_task(app._await_modal(SourceEditScreen()))
        await pilot.pause()
        edit = app.screen
        assert isinstance(edit, SourceEditScreen)
        await settle_until(pilot, lambda: bool(edit.query("#field-host")))
        # The form is prefilled from the saved connection.
        assert edit.query_one("#field-host", Input).value == "127.0.0.1"
        assert edit.query_one("#field-ssl_mode", Select).value == "disable"
        apply_button = edit.query_one("#edit-source-apply", Button)
        apply_button.scroll_visible(animate=False)
        await pilot.pause()
        assert await pilot.click(apply_button, offset=(2, 1)) is True
        await settle_until(
            pilot,
            lambda: isinstance(app.screen, SelectionScreen) or modal_task.done(),
        )
        picker = app.screen
        assert isinstance(picker, SelectionScreen)
        assert picker._selected == {"core", "sales"}
        picker.action_confirm()

        await settle_until(pilot, modal_task.done)
        assert await modal_task is True
        (edited,) = agent.edited
        settings = edited["settings"]
        assert isinstance(settings, dict)
        assert settings["schemas"] == ("core", "sales")
        # A blank password keeps the saved one.
        assert edited["credential"] == saved
        assert agent.secrets == {}
        app.exit(0)


async def test_source_edit_rejects_a_zero_resource_preview_without_confirmation(
    monkeypatch,
):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def list_sources() -> tuple[object, ...]:
        return ()

    monkeypatch.setattr(app.controller, "list_sources", list_sources)

    async with app.run_test(size=(100, 34)) as pilot:
        await app.push_screen(SourceEditScreen())
        await pilot.pause()
        edit = app.screen
        assert isinstance(edit, SourceEditScreen)
        accepted = await edit._confirm_preview(SimpleNamespace(resource_count=0))
        assert accepted is False
        assert app.screen is edit
        assert "no catalogable tables" in str(
            edit.query_one("#source-edit-error").render()
        )
        app.exit(0)


async def test_a_folder_source_edits_through_its_form():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    source = SimpleNamespace(
        id="source-folder",
        active=True,
        adapter_id="folder",
        display_name="Reports",
        configuration={"root": "/data/reports", "subpaths": []},
    )
    agent = FormAgent(sources=(source,))
    app.controller.agent = agent  # type: ignore[assignment]

    async with app.run_test(size=(100, 34)) as pilot:
        modal_task = asyncio.create_task(
            app._await_modal(SourceEditScreen(source_id=source.id))
        )
        await pilot.pause()
        edit = app.screen
        assert isinstance(edit, SourceEditScreen)
        await settle_until(pilot, lambda: bool(edit.query("#field-root")))
        assert edit.query_one("#field-root", Input).value == "/data/reports"
        edit.query_one("#field-subpaths", Input).value = "2026, archive"
        edit.query_one("#edit-source-apply", Button).press()
        await settle_until(pilot, modal_task.done)

        assert await modal_task is True
        (edited,) = agent.edited
        assert edited["settings"] == {
            "root": "/data/reports",
            "subpaths": ("2026", "archive"),
        }
        app.exit(0)


# HTTP keeps its own data folder, so the edit API refuses it.
@pytest.mark.parametrize("adapter_id", ["http", "unregistered-type"])
async def test_editing_a_source_type_without_an_edit_form_keeps_the_app_open(
    monkeypatch, adapter_id: str
):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    source = SimpleNamespace(
        id="source-1",
        active=True,
        adapter_id=adapter_id,
        display_name="Files",
        configuration={},
    )

    async def list_sources() -> tuple[object, ...]:
        return (source,)

    monkeypatch.setattr(app.controller, "list_sources", list_sources)

    async with app.run_test(size=(100, 34)) as pilot:
        await app.push_screen(SourceEditScreen(source_id="source-1"))
        edit = app.screen
        assert isinstance(edit, SourceEditScreen)
        await settle_until(
            pilot,
            lambda: "cannot be edited"
            in str(edit.query_one("#source-edit-error").render()),
        )
        assert app.is_running
        assert "cannot be edited" in str(edit.query_one("#source-edit-error").render())
        app.exit(0)


async def test_a_damaged_catalog_row_does_not_stop_the_app_or_sources(
    tmp_path: Path, start_host: StartHost
):
    database = tmp_path / "damaged.sqlite"
    _create_sqlite_source(database, "records")
    harness = await start_host()
    first = await remote_agent(harness, "damaged-catalog")
    source = await first.attach(SQLiteSource(database, name="Records"))
    await first.close()
    (state,) = harness.root.glob("**/state.db")
    with sqlite3.connect(state) as connection:
        connection.execute("UPDATE catalog_resources SET data = '{not json'")
    opened = await connect("damaged-catalog", cwd=harness.work(), root=harness.root)
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(100, 34)) as pilot:
            await app._show_chat()
            composer = app.screen.query_one(Composer)
            composer.load_text("/sources")
            composer.action_submit()
            await settle_until(pilot, lambda: isinstance(app.screen, CatalogScreen))
            assert isinstance(app.screen, CatalogScreen)
            assert source.id in app.screen._sources_by_id

            app.exit(0)
    finally:
        await opened.close()


async def test_catalog_command_opens_grouped_named_resource_tree(
    tmp_path: Path, start_host: StartHost
):
    first_path = tmp_path / "first.sqlite"
    second_path = tmp_path / "second.sqlite"
    _create_sqlite_source(first_path, "orders")
    _create_sqlite_source(second_path, "tickets")
    harness = await start_host()
    opened = await remote_agent(harness, "catalog-browser")
    first = await opened.attach(SQLiteSource(first_path, name="Sales"))
    await opened.attach(SQLiteSource(second_path, name="Support"))
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(100, 34)) as pilot:
            try:
                await app._show_chat()
                await pilot.pause()
                composer = app.screen.query_one(Composer)
                composer.load_text("/sources")
                composer.action_submit()
                await settle_until(
                    pilot,
                    lambda: (
                        isinstance(app.screen, CatalogScreen)
                        and any(
                            tree.has_focus for tree in app.screen.query("#catalog-tree")
                        )
                    ),
                )

                assert isinstance(app.screen, CatalogScreen)
                assert str(app.screen.query_one("#catalog-title").render()) == "Sources"
                summary = app.screen.query_one("#catalog-summary", Static)
                assert "2 sources  ·  2 resources  ·  0 relationships" in str(
                    summary.content
                )
                tree = app.screen.query_one("#catalog-tree", Tree)
                browser = app.screen.query_one("#catalog-browser")
                assert browser.styles.border_left[0] == "solid"
                assert browser.styles.background.ansi == -1
                assert tree.styles.border_left[0] == ""
                assert tree.styles.border_top[0] == "solid"
                assert tree.styles.background.ansi == -1
                assert (
                    tree.get_component_styles("tree--cursor").text_style.reverse is True
                )
                assert app.screen.query_one("#catalog-title").styles.color.ansi == -1
                for button_id in (
                    "source-refresh",
                    "source-edit",
                    "source-permissions",
                    "source-detach",
                ):
                    assert (
                        app.screen.query_one(f"#{button_id}", Button).disabled is False
                    )
                assert tree.has_focus is True
                assert tree.cursor_line == 0
                source_labels = tuple(str(node.label) for node in tree.root.children)
                assert source_labels[0] == "Sales  SQLite · 1 resource"
                assert source_labels[1] == "Support  SQLite · 1 resource"
                resource_labels = tuple(
                    str(node.label)
                    for source_node in tree.root.children
                    for node in source_node.children
                )
                assert resource_labels == ("main.orders  table", "main.tickets  table")
                assert "resource" not in resource_labels

                await pilot.press("down")
                assert tree.cursor_line == 1
                await pilot.press("up")
                assert tree.cursor_line == 0
                first_source = tree.root.children[0]
                assert first_source.is_expanded is True
                await pilot.press("enter")
                assert first_source.is_expanded is False
                await pilot.press("enter")
                assert first_source.is_expanded is True
                assert await pilot.click(tree, offset=(2, 1)) is True
                await pilot.pause()
                assert first_source.is_expanded is False
                assert await pilot.click(tree, offset=(6, 1)) is True
                await pilot.pause()
                assert first_source.is_expanded is True

                manager = app.screen
                assert await pilot.click("#source-refresh") is True
                # The refreshed screen replaces this one and may not have composed
                # its children yet when it first becomes current.
                for _ in range(200):
                    await pilot.pause(0.05)
                    current = app.screen
                    if (
                        isinstance(current, CatalogScreen)
                        and current is not manager
                        and current.query("#catalog-notice")
                    ):
                        break
                assert isinstance(app.screen, CatalogScreen)
                refresh_notice = app.screen.query_one("#catalog-notice", Static)
                assert str(refresh_notice.content) == (
                    "Catalog refresh succeeded · Sales · 1 resource"
                )

                await pilot.press("escape")
                await pilot.pause()
                assert isinstance(app.screen, ChatScreen)

                composer = app.screen.query_one(Composer)
                composer.load_text("/catalog")
                composer.action_submit()
                # The footer mounts its keys after the screen switch and lays them
                # out later; until then a click lands on another widget.
                for _ in range(200):
                    await pilot.pause(0.05)
                    current = app.screen
                    keys = current.query("FooterKey")
                    if (
                        isinstance(current, CatalogScreen)
                        and keys
                        and keys.first().region.area
                    ):
                        break
                assert isinstance(app.screen, CatalogScreen)
                # The footer can rebuild its keys between lookup and click, so
                # pilot.click's widget-identity result is unreliable; assert
                # the outcome instead.
                await pilot.click("FooterKey")
                await settle_until(pilot, lambda: isinstance(app.screen, ChatScreen))
                assert isinstance(app.screen, ChatScreen)

                composer = app.screen.query_one(Composer)
                composer.load_text(f"/source refresh {first.id}")
                composer.action_submit()
                await settle_until(pilot, lambda: isinstance(app.screen, CatalogScreen))
                assert isinstance(app.screen, CatalogScreen)
                refresh_notice = app.screen.query_one("#catalog-notice", Static)
                assert str(refresh_notice.content) == (
                    "Catalog refresh succeeded · Sales · 1 resource"
                )
                assert refresh_notice.has_class("-warning") is False
                app.exit(0)
            finally:
                app.exit(0)
    finally:
        await opened.close()


async def test_catalog_tree_graph_explores_relationship_neighborhoods(
    tmp_path: Path, start_host: StartHost
):
    database = tmp_path / "relationships.sqlite"
    with sqlite3.connect(database) as connection:
        connection.executescript("""
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL
            );
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL REFERENCES customers(id)
            );
            """)

    harness = await start_host()
    opened = await remote_agent(harness, "catalog-tree-graph")
    await opened.attach(SQLiteSource(database, name="Sales"))
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(100, 34)) as pilot:
            await app._show_chat()
            composer = app.screen.query_one(Composer)
            composer.load_text("/sources")
            composer.action_submit()
            await settle_until(pilot, lambda: isinstance(app.screen, CatalogScreen))

            screen = app.screen
            assert isinstance(screen, CatalogScreen)
            assert await pilot.click("#catalog-mode-graph") is True
            for _ in range(30):
                await pilot.pause(0.05)
                graph = screen.query_one("#catalog-graph-tree", Tree)
                if str(graph.root.label).startswith("main.customers"):
                    break

            graph = screen.query_one("#catalog-graph-tree", Tree)
            assert str(screen.query_one("#catalog-title").render()) == (
                "Catalog tree graph"
            )
            assert screen.query_one("#catalog-tree", Tree).display is False
            assert screen.query_one("#source-actions").display is False
            assert str(graph.root.label) == "main.customers  table"
            assert len(graph.root.children) == 1
            relationship = graph.root.children[0]
            assert str(relationship.label) == "← references  connector"
            assert str(relationship.children[0].label) == "main.orders  table"
            assert "Relationships: 1" in str(
                screen.query_one("#catalog-graph-detail", Static).content
            )

            await pilot.press("down")
            relationship_detail = str(
                screen.query_one("#catalog-graph-detail", Static).content
            )
            assert "Kind: references" in relationship_detail
            assert "Direction from center: incoming" in relationship_detail
            assert "Provenance: connector" in relationship_detail
            assert "customer_id → id" in relationship_detail
            assert "does not grant access or execution authority" in relationship_detail

            await pilot.press("down")
            assert screen.query_one("#catalog-graph-open", Button).disabled is False
            assert await pilot.click("#catalog-graph-open") is True
            for _ in range(30):
                await pilot.pause(0.05)
                if str(graph.root.label).startswith("main.orders"):
                    break
            assert str(graph.root.label) == "main.orders  table"
            assert screen.query_one("#catalog-graph-back", Button).disabled is False

            assert await pilot.click("#catalog-graph-back") is True
            for _ in range(30):
                await pilot.pause(0.05)
                if str(graph.root.label).startswith("main.customers"):
                    break
            assert str(graph.root.label) == "main.customers  table"

            await pilot.resize_terminal(78, 34)
            await pilot.pause()
            assert screen.query_one("#catalog-graph-view").has_class("-compact")

            await pilot.press("s")
            assert screen.query_one("#catalog-tree", Tree).display is True
            assert screen.query_one("#source-actions").display is True
            assert screen.query_one("#catalog-tree", Tree).has_focus is True
            app.exit(0)
    finally:
        await opened.close()


async def test_sources_manager_routes_actions_for_the_selected_source(
    tmp_path: Path, start_host: StartHost
):
    database = tmp_path / "managed.sqlite"
    _create_sqlite_source(database, "records")
    harness = await start_host()
    opened = await remote_agent(harness, "sources-manager")
    source = await opened.attach(SQLiteSource(database, name="Managed source"))
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(100, 34)) as pilot:
            await app._show_chat()
            composer = app.screen.query_one(Composer)
            composer.load_text("/sources")
            composer.action_submit()
            await settle_until(pilot, lambda: isinstance(app.screen, CatalogScreen))

            assert isinstance(app.screen, CatalogScreen)
            assert await pilot.click("#source-edit") is True
            for _ in range(200):
                await pilot.pause(0.05)
                if isinstance(app.screen, SourceEditScreen):
                    break
            edit = app.screen
            assert isinstance(edit, SourceEditScreen)
            assert edit._source is not None
            assert edit._source.id == source.id

            await pilot.press("escape")
            await settle_until(pilot, lambda: isinstance(app.screen, CatalogScreen))
            assert isinstance(app.screen, CatalogScreen)
            assert await pilot.click("#source-permissions") is True
            await settle_until(pilot, lambda: isinstance(app.screen, PermissionsScreen))
            permissions = app.screen
            assert isinstance(permissions, PermissionsScreen)
            assert permissions._source_id == source.id
            assert "Managed source" in str(
                permissions.query_one("#perm-body", Static).content
            )

            await pilot.press("escape")
            await settle_until(pilot, lambda: isinstance(app.screen, CatalogScreen))
            assert isinstance(app.screen, CatalogScreen)
            assert await pilot.click("#source-detach") is True
            await settle_until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
            assert isinstance(app.screen, ConfirmScreen)
            await pilot.press("n")
            await settle_until(pilot, lambda: isinstance(app.screen, CatalogScreen))
            assert isinstance(app.screen, CatalogScreen)

            await pilot.press("escape")
            await settle_until(pilot, lambda: isinstance(app.screen, ChatScreen))
            assert isinstance(app.screen, ChatScreen)
            app.exit(0)
    finally:
        await opened.close()


async def test_catalog_notice_and_tree_are_ready_before_mount_completes():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    entered, release = asyncio.Event(), asyncio.Event()

    class DelayedCatalog(CatalogScreen):
        async def on_mount(self) -> None:  # type: ignore[override]
            entered.set()
            await release.wait()

    screen = DelayedCatalog(
        summary=SimpleNamespace(
            active_source_count=1, resource_count=0, relationship_count=0
        ),
        sources=(
            SimpleNamespace(
                id="source-empty", display_name="Empty source", adapter_id="sqlite"
            ),
        ),
        resources=(),
        notice="No current resources",
        notice_warning=True,
    )
    async with app.run_test(size=(100, 34)):
        mounted = asyncio.ensure_future(app.push_screen(screen))
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            assert (
                str(screen.query_one("#catalog-notice", Static).content)
                == "No current resources"
            )
            tree = screen.query_one("#catalog-tree", Tree)
            assert len(tree.root.children) == 1
            assert "0 resources" in str(tree.root.children[0].label)
            assert (
                str(tree.root.children[0].children[0].label) == "No current resources"
            )
        finally:
            release.set()
            await mounted
            app.exit(0)


async def test_empty_catalog_refresh_opens_catalog_without_an_onboarding_loop(
    tmp_path: Path, start_host: StartHost
):
    database = tmp_path / "empty.sqlite"
    sqlite3.connect(database).close()
    harness = await start_host()
    opened = await remote_agent(harness, "empty-catalog-browser")
    source = await opened.attach(SQLiteSource(database, name="Empty source"))
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(100, 34)) as pilot:
            await app._show_chat()
            await pilot.pause()
            composer = app.screen.query_one(Composer)
            composer.load_text(f"/source refresh {source.id}")
            composer.action_submit()
            for _ in range(200):
                await pilot.pause(0.05)
                if isinstance(app.screen, CatalogScreen):
                    break

            assert isinstance(app.screen, CatalogScreen)
            refresh_notice = app.screen.query_one("#catalog-notice", Static)
            assert str(refresh_notice.content) == (
                "Catalog refresh completed, but found no resources · Empty source · "
                "open /sources and choose Edit to review its schemas or path"
            )
            assert refresh_notice.has_class("-warning") is True
            tree = app.screen.query_one("#catalog-tree", Tree)
            source_node = tree.root.children[0]
            assert "0 resources" in str(source_node.label)
            assert str(source_node.children[0].label) == "No current resources"
            await pilot.press("escape")
            await settle_until(pilot, lambda: isinstance(app.screen, ChatScreen))
            assert isinstance(app.screen, ChatScreen)
            assert "Catalog refresh completed, but found no resources" in str(
                app.screen.query_one("#notice-bar", Static).content
            )
            app.exit(0)
    finally:
        await opened.close()


def _health(source_id: str, **fields: object) -> SourceHealth:
    return SourceHealth(
        agent_id="agent",
        source_id=source_id,
        adapter_id="postgresql",
        checked_at=datetime(2026, 11, 4, tzinfo=UTC),
        **{"healthy": True, **fields},  # type: ignore[arg-type]
    )


def _agent_checking(check_source: Any) -> Any:
    async def close() -> None: ...

    return SimpleNamespace(check_source=check_source, close=close)


def _sources_screen(*names: str) -> CatalogScreen:
    return CatalogScreen(
        summary=SimpleNamespace(
            active_source_count=len(names), resource_count=0, relationship_count=0
        ),
        sources=tuple(
            SimpleNamespace(id=f"source-{name}", display_name=name, adapter_id="sqlite")
            for name in names
        ),
        resources=(),
    )


async def test_sources_opens_at_once_and_shows_each_connection_check_once():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    release = asyncio.Event()
    asked: list[str] = []

    async def check_source(source_id: str) -> SourceHealth:
        asked.append(source_id)
        await release.wait()
        return _health(
            source_id,
            details={
                "role": "analyst",
                "read_only": False,
                "warnings": ("This role can create objects in a configured schema.",),
            },
        )

    app.controller.agent = _agent_checking(check_source)
    async with app.run_test(size=(100, 34)) as pilot:
        screen = _sources_screen("Alpha", "Beta")
        await app.push_screen(screen)
        await settle_until(pilot, lambda: bool(screen.query("#source-connection")))
        block = screen.query_one("#source-connection", Static)

        # The screen is up and usable while the server has not answered.
        assert str(block.content) == "Checking connection…"
        tree = screen.query_one("#catalog-tree", Tree)
        await pilot.press("down", "down")
        assert tree.cursor_line == 2

        release.set()
        await settle_until(pilot, lambda: str(block.content) != "Checking connection…")
        await pilot.press("up")
        await pilot.pause()

        assert str(block.content) == (
            "Connected as analyst · can change data\n"
            "This role can create objects in a configured schema."
        )
        # Moving between sources again does not ask the server again.
        assert sorted(asked) == ["source-Alpha", "source-Beta"]
        app.exit(0)


async def test_server_text_in_a_connection_check_is_sanitized():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def check_source(source_id: str) -> SourceHealth:
        return _health(
            source_id,
            details={"role": "ev\x1b[31mil\x07", "read_only": True, "warnings": ()},
        )

    app.controller.agent = _agent_checking(check_source)
    async with app.run_test(size=(100, 34)) as pilot:
        screen = _sources_screen("Alpha")
        await app.push_screen(screen)
        block = screen.query_one("#source-connection", Static)
        await settle_until(pilot, lambda: str(block.content).startswith("Connected"))

        shown = str(block.content)
        assert "\x1b" not in shown and "\x07" not in shown
        assert shown == "Connected as ev?[31mil? · read-only"
        app.exit(0)


async def test_an_unreachable_or_failing_check_says_so_and_keeps_the_screen_usable():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def check_source(source_id: str) -> SourceHealth:
        if source_id == "source-Broken":
            raise RuntimeError("password=DO-NOT-EXPOSE")
        return _health(source_id, healthy=False, error_code="postgresql_connect_failed")

    app.controller.agent = _agent_checking(check_source)
    async with app.run_test(size=(100, 34)) as pilot:
        screen = _sources_screen("Alpha", "Broken")
        await app.push_screen(screen)
        block = screen.query_one("#source-connection", Static)
        await settle_until(pilot, lambda: str(block.content).startswith("Not reach"))

        assert str(block.content) == (
            "Not reachable\n" + SOURCE_REFRESH_ERRORS["postgresql_connect_failed"]
        )
        await pilot.press("down", "down")
        await settle_until(pilot, lambda: str(block.content) != "Checking connection…")

        assert isinstance(app.screen, CatalogScreen)
        assert str(block.content).startswith("Not reachable")
        assert "DO-NOT-EXPOSE" not in str(block.content)
        app.exit(0)


async def test_closing_sources_during_a_connection_check_does_not_crash_the_app():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    entered, release = asyncio.Event(), asyncio.Event()

    async def check_source(source_id: str) -> SourceHealth:
        entered.set()
        await release.wait()
        return _health(source_id)

    app.controller.agent = _agent_checking(check_source)
    async with app.run_test(size=(100, 34)) as pilot:
        screen = _sources_screen("Alpha")
        await app.push_screen(screen)
        await asyncio.wait_for(entered.wait(), timeout=10)

        # While the screen is closing it can still be mounted with its tree gone.
        await screen.query_one("#catalog-tree").remove()
        release.set()
        await pilot.pause(0.1)

        assert app.is_running
        assert app._exception is None
        app.exit(0)


async def test_sources_in_a_small_window_shows_the_tree_and_every_action():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def check_source(source_id: str) -> SourceHealth:
        return _health(source_id)

    app.controller.agent = _agent_checking(check_source)
    async with app.run_test(size=(80, 24)) as pilot:
        screen = _sources_screen("Alpha", "Beta")
        await app.push_screen(screen)
        await settle_until(pilot, lambda: bool(screen.query("#source-actions Button")))
        await pilot.pause()

        panel = screen.query_one("#catalog-browser")
        assert screen.query_one("#catalog-tree", Tree).size.height >= 2
        for button in screen.query("#source-actions Button"):
            assert panel.region.contains_region(button.region)
        app.exit(0)
