"""Component-owned tests split from ``test_screens.py``."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from textual.widgets import Label

from daita import (
    AgentConfig,
    HttpAuth,
    HttpSource,
    MCPToolSelection,
    SourceTypeRegistry,
)
from daita.adapters.mcp import SDKMCPClientFactory
from daita.host.client import RemoteAgent
from daita.llm.discovery import DiscoveredModel
from daita.llm.models import FinishReason, ModelProfile, ModelResponse, ToolCall
from daita.llm.providers.mock import MockModelProvider
from daita.llm.routing import ModelRoute, ModelRouteCandidate, ModelTask
from daita.security import EmptySecretProvider
from daita.sources.models import SourceHealth
from daita.sources.registry import SourceTestResult
from daita.tui.screens.chat import welcome_text
from daita.tui.screens.onboarding import _accepted_levels
from tests.support.host import StartHost, host_workspace, remote_agent, short_root
from tests.support.mcp import MemoryKeychain, conformance_identities, mock_transport
from tests.tui._support import (
    MIN_READY_ROWS,
    MIN_USABLE_COLUMNS,
    Agent,
    AgentCreateScreen,
    Button,
    ChatScreen,
    Composer,
    ConfirmScreen,
    DaitaApp,
    Footer,
    FormAgent,
    Input,
    ModelConnectionsScreen,
    ModelSetupScreen,
    OptionList,
    Path,
    PermissionsScreen,
    SecretReference,
    Select,
    SelectionScreen,
    SimpleNamespace,
    SourceSetupScreen,
    SQLiteSource,
    Static,
    TranscriptBlock,
    TranscriptView,
    WelcomeView,
    _create_sqlite_source,
    asyncio,
    pytest,
    redact_presentation_value,
    settle_until,
    workspace_for,
)


def test_postgresql_url_and_redaction():
    form = SourceTypeRegistry().require("postgresql").connect
    assert form is not None and form.shortcut is not None
    settings, password = form.shortcut(
        "postgresql://reader:p@db.example/app?sslmode=require"
    )
    assert (
        settings["host"],
        settings["port"],
        settings["database"],
        settings["username"],
        password,
        settings["ssl_mode"],
    ) == ("db.example", 5432, "app", "reader", "p", "require")
    assert redact_presentation_value({"password": "x", "ok": 1}) == {
        "password": "[redacted]",
        "ok": 1,
    }


def test_welcome_checklist_disappears_once_setup_is_complete():
    assert "Data" in str(welcome_text(model="any-model"))
    assert "Model" in str(welcome_text(sources=1))
    assert "Data" in str(welcome_text(model="any-model", sources=1, catalog_empty=True))
    complete = str(welcome_text(model="any-model", sources=1))
    assert "Model" not in complete and "Data" not in complete


@pytest.mark.tui_driven
async def test_closing_sources_updates_the_welcome_checklist(
    tmp_path: Path, start_host: StartHost, monkeypatch: pytest.MonkeyPatch
):
    database = tmp_path / "records.sqlite"
    _create_sqlite_source(database, "records")
    harness = await start_host()
    opened = await remote_agent(harness, "welcome-after-sources")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened

    async def close_sources(_screen: Any) -> None:
        return None

    try:
        async with app.run_test(size=(100, 30)) as pilot:
            await app._show_chat()
            await pilot.pause()
            welcome = app.screen.query_one("#welcome", Static)
            assert "connect with /sources" in str(welcome.content)

            source = await opened.attach(SQLiteSource(database, name="Records"))
            monkeypatch.setattr(app, "_await_modal", close_sources)
            await app._manage_sources(source.id)
            await pilot.pause()

            assert "1 source connected" in str(welcome.content)
            app.exit(0)
    finally:
        await opened.close()


@pytest.mark.tui_driven
async def test_app_mounts_create_screen_and_exits_on_cancel(start_host: StartHost):
    harness = await start_host()
    app = DaitaApp(root=harness.root, workspace=host_workspace(harness))
    async with app.run_test() as pilot:
        await pilot.pause(0.3)
        assert isinstance(app.screen, AgentCreateScreen)
        await pilot.press("escape")
        await pilot.pause()
    assert app.return_value == 0


@pytest.mark.tui_driven
async def test_agent_picker_create_button_routes_to_existing_creation_flow(
    start_host: StartHost,
):
    harness = await start_host()
    first = await remote_agent(harness, "existing-one")
    await first.close()
    second = await remote_agent(harness, "existing-two")
    await second.close()

    app = DaitaApp(root=harness.root, workspace=host_workspace(harness))
    async with app.run_test(size=(90, 28)) as pilot:
        for _ in range(20):
            await pilot.pause(0.05)
            if isinstance(app.screen, SelectionScreen):
                break
        picker = app.screen
        assert isinstance(picker, SelectionScreen)
        await pilot.pause()
        create = picker.query_one("#picker-secondary", Button)
        assert str(create.label) == "Create new agent"
        assert await pilot.click(create) is True

        for _ in range(20):
            await pilot.pause(0.05)
            if isinstance(app.screen, AgentCreateScreen):
                break
        assert isinstance(app.screen, AgentCreateScreen)

        await pilot.press("escape")
        for _ in range(20):
            await pilot.pause(0.05)
            if isinstance(app.screen, SelectionScreen):
                break
        assert isinstance(app.screen, SelectionScreen)
        assert await pilot.click("#picker-secondary") is True

        for _ in range(20):
            await pilot.pause(0.05)
            if isinstance(app.screen, AgentCreateScreen):
                break
        creation = app.screen
        assert isinstance(creation, AgentCreateScreen)
        creation.query_one("#agent-name", Input).value = "created-from-picker"
        assert await pilot.click("#create-agent") is True

        for _ in range(40):
            await pilot.pause(0.05)
            if isinstance(app.screen, ChatScreen):
                break
        assert isinstance(app.screen, ChatScreen)
        assert app.controller.require_agent().name == "created-from-picker"
        app.exit(0)

    assert await Agent.list(root=harness.root) == (
        "created-from-picker",
        "existing-one",
        "existing-two",
    )


@pytest.mark.tui_driven
async def test_agent_picker_enters_delete_mode_then_confirms_typed_name(
    start_host: StartHost,
):
    harness = await start_host()
    first = await remote_agent(harness, "existing-one")
    await first.close()
    second = await remote_agent(harness, "existing-two")
    await second.close()

    app = DaitaApp(root=harness.root, workspace=host_workspace(harness))
    async with app.run_test(size=(90, 28)) as pilot:
        for _ in range(20):
            await pilot.pause(0.05)
            if isinstance(app.screen, SelectionScreen):
                break
        picker = app.screen
        assert isinstance(picker, SelectionScreen)
        await pilot.pause()
        buttons = tuple(picker.query_one("#picker-actions").query(Button))
        assert [str(button.label) for button in buttons] == [
            "Create new agent",
            "Delete agent",
        ]
        assert len({button.region.y for button in buttons}) == 1

        assert await pilot.click("#picker-tertiary") is True
        for _ in range(20):
            await pilot.pause(0.05)
            if isinstance(app.screen, SelectionScreen) and app.screen is not picker:
                break
        delete_picker = app.screen
        assert isinstance(delete_picker, SelectionScreen)
        assert "Select an agent to delete" in str(
            delete_picker.query_one("#picker-title").render()
        )
        listing = delete_picker.query_one("#picker-options", OptionList)
        assert await pilot.click(listing, offset=(2, 1)) is True

        for _ in range(20):
            await pilot.pause(0.05)
            if isinstance(app.screen, ConfirmScreen):
                break
        confirmation = app.screen
        assert isinstance(confirmation, ConfirmScreen)
        assert "existing-two" in str(
            confirmation.query_one("#confirm-message").render()
        )
        assert "local files are not modified" in str(
            confirmation.query_one("#confirm-message").render()
        )
        confirmation_input = confirmation.query_one("#confirm-input", Input)
        confirmation_input.value = "not-an-agent"
        confirmation_input.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert app.screen is confirmation
        assert "did not match" in str(
            confirmation.query_one("#confirm-message").render()
        )
        assert await Agent.list(root=harness.root) == ("existing-one", "existing-two")

        confirmation_input.value = "existing-two"
        await pilot.press("enter")

        for _ in range(40):
            await pilot.pause(0.05)
            if isinstance(app.screen, SelectionScreen):
                break
        assert isinstance(app.screen, SelectionScreen)
        assert await Agent.list(root=harness.root) == ("existing-one",)

        assert await pilot.click("#picker-tertiary") is True
        for _ in range(20):
            await pilot.pause(0.05)
            if (
                isinstance(app.screen, SelectionScreen)
                and app.screen is not picker
                and "to delete" in str(app.screen.query_one("#picker-title").render())
            ):
                break
        final_delete_picker = app.screen
        assert isinstance(final_delete_picker, SelectionScreen)
        listing = final_delete_picker.query_one("#picker-options", OptionList)
        assert await pilot.click(listing, offset=(2, 0)) is True

        for _ in range(20):
            await pilot.pause(0.05)
            if isinstance(app.screen, ConfirmScreen):
                break
        delete_confirmation = app.screen
        assert isinstance(delete_confirmation, ConfirmScreen)
        confirmation_input = delete_confirmation.query_one("#confirm-input", Input)
        confirmation_input.value = "existing-one"
        confirmation_input.focus()
        await pilot.press("enter")

        for _ in range(40):
            await pilot.pause(0.05)
            if isinstance(app.screen, AgentCreateScreen):
                break
        assert isinstance(app.screen, AgentCreateScreen)
        assert await Agent.list(root=harness.root) == ()
        await pilot.press("escape")
        await pilot.pause()

    assert app.return_value == 0


@pytest.mark.tui_driven
@pytest.mark.parametrize("failure", ("malformed_config", "mcp_schema"))
async def test_agent_picker_recovers_incompatible_model_settings_for_replacement(
    start_host: StartHost,
    failure,
):
    # The agents' state is prepared in process, then the host opens it.
    root = short_root()
    keychain = MemoryKeychain()
    # A readable saved login is still offered.
    expected = ModelConnectionsScreen if failure == "mcp_schema" else ModelSetupScreen
    identity, _ = conformance_identities()
    legacy = await Agent.create(
        "legacy-model",
        root=root,
        workspace=workspace_for(root),
        keychain=keychain,
        model_validator=MockModelProvider(
            (
                ModelResponse(
                    finish_reason=FinishReason.TOOL_CALLS,
                    tool_calls=(
                        ToolCall("validation", "daita_validate_tool_support", {}),
                    ),
                ),
            ),
            provider_id="gemini:fixture",
        ),
    )
    if failure == "mcp_schema":
        await legacy.configure_model(
            provider="gemini",
            model="fixture",
            api_key="fixture-key",
            context_window_tokens=8192,
            max_output_tokens=1024,
        )
    await legacy.close()
    other = await Agent.create("other-agent", root=root, workspace=workspace_for(root))
    await other.close()
    config_path = root / "agents" / "legacy-model" / "config.json"
    if failure == "malformed_config":
        config_path.write_text("{}", encoding="utf-8")
    else:
        identity.tool("lookup")["inputSchema"] = {
            "type": "object",
            "properties": {"query": {"type": ["string", "null"]}},
        }
        # Reproduce an existing home admitted before model compatibility checks.
        legacy = await Agent.open(
            "legacy-model",
            root=root,
            workspace=workspace_for(root),
            config=AgentConfig(),
            keychain=keychain,
            mcp_client_factory=SDKMCPClientFactory(
                http_transport=mock_transport(identity)
            ),
        )
        try:
            await legacy.attach_mcp_server(
                endpoint=identity.endpoint,
                selections=(MCPToolSelection("lookup"),),
            )
        finally:
            await legacy.close()
    before = config_path.read_bytes()

    harness = await start_host(
        root=root,
        agent_options={
            "keychain": keychain,
            "mcp_client_factory": SDKMCPClientFactory(
                http_transport=mock_transport(identity)
            ),
        },
    )
    app = DaitaApp(root=harness.root, workspace=host_workspace(harness))
    async with app.run_test(size=(90, 28)) as pilot:
        # Screen selection precedes its mount handler populating the options.
        # Wait for the actual picker contents, not only the active screen type.
        for _ in range(20):
            await pilot.pause(0.05)
            if (
                isinstance(app.screen, SelectionScreen)
                and app.screen.is_mounted
                and app.screen.query_one("#picker-options", OptionList).option_count
                == 2
            ):
                break
        picker = app.screen
        assert isinstance(picker, SelectionScreen)
        listing = picker.query_one("#picker-options", OptionList)
        assert {
            str(listing.get_option_at_index(index).id)
            for index in range(listing.option_count)
        } == {"legacy-model", "other-agent"}
        listing.highlighted = next(
            index
            for index in range(listing.option_count)
            if str(listing.get_option_at_index(index).id) == "legacy-model"
        )
        picker.action_confirm()

        for _ in range(40):
            await pilot.pause(0.05)
            if isinstance(app.screen, expected):
                break
        setup = app.screen
        assert app._startup_error is None
        assert isinstance(setup, expected)
        assert "no longer compatible" in str(
            setup.query_one("#model-help", Static).content
        )
        assert app.controller.require_agent().name == "legacy-model"
        assert app.controller.require_agent().model_profile is None
        assert config_path.read_bytes() == before

        await pilot.press("escape")
        await settle_until(pilot, lambda: isinstance(app.screen, ChatScreen))
        assert isinstance(app.screen, ChatScreen)
        assert (
            await app.controller.dispatch_command("/mcp")
        ).screen == "mcp_management"
        if failure == "mcp_schema":
            statuses = await app.controller.list_mcp_servers()
            assert len(statuses) == 1
            assert statuses[0].active_in_runtime
        app.exit(0)

    assert config_path.read_bytes() == before


@pytest.mark.tui_driven
async def test_chat_preserves_input_while_agent_reopens(
    start_host: StartHost, monkeypatch
):
    harness = await start_host()
    opened = await remote_agent(harness, "reopening")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    entered, release = asyncio.Event(), asyncio.Event()
    original_open = RemoteAgent.open

    async def gated_open(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original_open(*args, **kwargs)

    monkeypatch.setattr(RemoteAgent, "open", gated_open)
    try:
        async with app.run_test(size=(90, 28)) as pilot:
            await app._show_chat()
            reopening = asyncio.create_task(
                app.controller.reopen_agent(observer=None, approval_handler=None)
            )
            try:
                await asyncio.wait_for(entered.wait(), 5)
                composer = app.screen.query_one(Composer)
                composer.load_text("/mcp")
                await app.submit_composer(composer.text)
                assert composer.text == "/mcp"
                assert app._exception is None
            finally:
                release.set()
                await asyncio.wait_for(reopening, 5)
            assert app.controller.require_agent().name == "reopening"
            app.exit(0)
    finally:
        release.set()
        await app.controller.close()


@pytest.mark.tui_driven
async def test_app_resize_and_too_small_screen(start_host: StartHost):
    harness = await start_host()
    app = DaitaApp(root=harness.root, workspace=host_workspace(harness))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.resize_terminal(MIN_USABLE_COLUMNS - 1, MIN_READY_ROWS - 1)
        await pilot.pause()
        assert app.size.width == MIN_USABLE_COLUMNS - 1
        app.exit(0)


@pytest.mark.tui_driven
async def test_agent_home_is_available_without_model_source_or_catalog(
    start_host: StartHost,
):
    harness = await start_host()
    opened = await remote_agent(harness, "home-without-setup")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(100, 30)) as pilot:
            await app._ensure_ready()
            await pilot.pause()
            assert isinstance(app.screen, ChatScreen)
            # An empty chat carries setup in its checklist rather than a notice.
            welcome = str(app.screen.query_one("#welcome", Static).content)
            assert "○ Model choose one with /model" in welcome
            assert "○ Data  connect with /sources" in welcome
            assert not app.screen.query_one("#notice-bar", Static).display
            assert app.screen.query_one(Composer).disabled is False
            app.exit(0)
    finally:
        await opened.close()


@pytest.mark.tui_driven
@pytest.mark.integration
@pytest.mark.parametrize("no_color", [False, True])
async def test_terminal_defaults_preserve_markdown_and_focus_without_rgb_paint(
    monkeypatch, no_color: bool
):
    from io import StringIO

    from rich.color import ColorType
    from rich.console import Console
    from textual.widgets import Markdown, Tabs

    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(100, 32)) as pilot:
        try:
            await app.push_screen(ChatScreen())
            chat = app.screen
            assert isinstance(chat, ChatScreen)
            await chat.set_blocks(
                (
                    TranscriptBlock(
                        "assistant",
                        "native-markdown",
                        "# Report\n\n**Revenue** and `count`\n\n"
                        "- First item\n- Second item\n\n"
                        "| Region | Total |\n| --- | --- |\n| West | 14 |\n\n"
                        "```python\ncount = 14\nprint(count)\n```",
                    ),
                )
            )
            await pilot.pause()
            assert app.native_ansi_color
            assert app.no_color is no_color
            assert chat.styles.color.ansi == -1
            assert chat.styles.background.ansi == -1
            markdown = chat.query_one(Markdown)
            assert markdown.query("MarkdownH1")
            assert markdown.query("MarkdownBulletList")
            assert markdown.query("MarkdownTable")
            assert markdown.query("MarkdownFence")
            composer = chat.query_one(Composer)
            assert composer.get_component_styles("text-area--cursor").text_style.reverse
            composer.load_text("draft")
            await pilot.press("f6")
            assert chat.query_one(Tabs).has_focus
            selected = chat.query_one("Tab.-active")
            assert selected.styles.text_style.bold
            assert selected.styles.text_style.underline
            assert selected.styles.text_style.reverse
            assert composer.text == "draft"
            # Render the actual screen to ANSI, independent of screenshot palettes.
            output = StringIO()
            console = Console(
                file=output,
                force_terminal=True,
                color_system="truecolor",
                no_color=False,
            )
            frame = chat._compositor.render_update(full=True, simplify=True)
            assert frame is not None
            segments = list(console.render(frame))
            for segment in segments:
                if segment.style:
                    for color in (segment.style.color, segment.style.bgcolor):
                        if color:
                            assert color.type in (ColorType.DEFAULT, ColorType.STANDARD)
                            if no_color:
                                assert color.type == ColorType.DEFAULT
            console.print(frame)
            ansi = output.getvalue()
            assert "38;2;" not in ansi
            assert "48;2;" not in ansi
            assert "Revenue" in ansi
            assert "West" in ansi
            assert "print" in ansi
            assert any(segment.style and segment.style.reverse for segment in segments)
        finally:
            app.exit(0)


@pytest.mark.tui_driven
async def test_wide_boot_swirls_dots_into_the_braille_logo():
    boot = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with boot.run_test(size=(140, 28)) as pilot:
        welcome = boot.query_one("#boot", WelcomeView)
        await pilot.pause()
        assert "⣿⣿⣿⣿⣿⣿⡿⠛⠛⠛⠛⠛⠛⢿⣿⣿⣿⣿⣿⣿" not in str(welcome.content)
        await asyncio.wait_for(welcome.intro_finished(), timeout=5)
        await pilot.pause()
        assert "⣿⣿⣿⣿⣿⣿⡿⠛⠛⠛⠛⠛⠛⢿⣿⣿⣿⣿⣿⣿" in str(welcome.content)
        assert "Starting your workspace" in str(welcome.content)
        boot.exit(0)


@pytest.mark.tui_driven
async def test_boot_and_empty_chat_show_the_responsive_daita_welcome(
    start_host: StartHost,
):
    boot = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with boot.run_test(size=(80, 24)):
        welcome = boot.query_one("#boot", WelcomeView)
        from daita import __version__

        assert f"DAITA  {__version__}" in str(welcome.content)
        assert "█████       ███" in str(welcome.content)
        assert "████████████▄" in str(welcome.content)
        assert "Your persistent data agent" in str(welcome.content)
        assert "Starting your workspace" in str(welcome.content)
        boot.exit(0)

    harness = await start_host()
    opened = await remote_agent(harness, "welcome-agent")
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(140, 28)) as pilot:
            await app._show_chat()
            await pilot.pause()
            chat_welcome = app.screen.query_one("#welcome", Static)
            welcome_region = app.screen.query_one("#welcome-region")
            transcript = app.screen.query_one(TranscriptView)
            composer = app.screen.query_one(Composer)
            footer = app.screen.query_one(Footer)
            assert chat_welcome.display is True
            assert welcome_region.display is True
            assert transcript.display is False
            assert footer.region.y == composer.region.y + composer.region.height + 1
            assert "What would you like to know?" in str(chat_welcome.content)
            assert "Ask about your data or local files." in str(chat_welcome.content)
            assert "Type / for commands" in str(chat_welcome.content)

            chat = app.chat()
            assert chat is not None
            chat.append_block(TranscriptBlock("user", "first", "hello"))
            await pilot.pause()
            assert chat_welcome.display is False
            assert welcome_region.display is False
            assert transcript.display is True
            app.exit(0)
    finally:
        await opened.close()


def _connection(
    provider_id: str, key: str | None = None, base_url: str | None = None
) -> ModelRouteCandidate:
    return ModelRouteCandidate(
        provider_id=provider_id,
        profile=ModelProfile(
            id=provider_id, context_window_tokens=8_192, max_output_tokens=1_024
        ),
        base_url=base_url,
        secret_reference=None if key is None else SecretReference.keychain(key),
    )


class _ConnectedAgent:
    """An agent with saved connections; ``rejects`` names a provider whose key fails."""

    def __init__(self, *connections: ModelRouteCandidate, rejects: str = "") -> None:
        self.name = "connected"
        self.connections = connections
        self.model_route = ModelRoute(connections[:1])
        self.task_routes: dict[ModelTask, ModelRoute] = {}
        self.rejects = rejects
        self.configured: list[dict[str, Any]] = []

    async def list_model_connections(self) -> tuple[ModelRouteCandidate, ...]:
        return self.connections

    async def disconnect_model(self, *, provider: str) -> None:
        self.connections = tuple(
            item
            for item in self.connections
            if not item.provider_id.startswith(f"{provider}:")
        )

    async def configure_model(self, **values: Any) -> None:
        if values["provider"] == self.rejects and values.get("api_key") is None:
            raise ValueError("key rejected")
        self.configured.append(
            {key: value for key, value in values.items() if value is not None}
        )
        task = values.get("task")
        if task is not None:
            chosen = f"{values['provider']}:{values['model']}"
            self.task_routes[task] = ModelRoute((_connection(chosen),))

    async def clear_task_model(self, *, task: ModelTask) -> None:
        del self.task_routes[task]

    def model_requires_explicit_limits(self, **_: str) -> bool:
        return True

    async def close(self) -> None:
        return None


@pytest.mark.tui_driven
async def test_model_list_switches_in_one_step_and_disconnects():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    agent = _ConnectedAgent(
        _connection("anthropic:claude-test", "a"),
        _connection("openai:gpt-test", "b"),
        _connection("ollama:local"),
    )
    app.controller.agent = agent  # type: ignore[assignment]
    async with app.run_test(size=(90, 30)) as pilot:
        choosing = asyncio.create_task(app._choose_model())
        await settle_until(
            pilot, lambda: isinstance(app.screen, ModelConnectionsScreen)
        )
        screen = app.screen
        await pilot.pause()
        listing = screen.query_one("#model-connections", OptionList)
        rows = [str(listing.get_option_at_index(i).prompt) for i in range(4)]
        assert "in use" in rows[0]
        assert not any("in use" in row for row in rows[1:])

        # The model in use stays; another one goes after a yes.
        await pilot.press("d")
        await pilot.pause()
        assert app.screen is screen
        assert len(agent.connections) == 3
        await pilot.press("down", "d")
        await settle_until(pilot, lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("y")
        await settle_until(pilot, lambda: len(agent.connections) == 2)
        assert app.screen is screen

        await pilot.press("down", "enter")
        assert await asyncio.wait_for(choosing, 5) is True
        app.exit(0)
    assert agent.configured == [{"provider": "ollama"}]


@pytest.mark.tui_driven
async def test_model_list_gives_jobs_another_providers_model_and_takes_it_back():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    agent = _ConnectedAgent(
        _connection("anthropic:claude-test", "a"), _connection("acme:tiny", "b")
    )
    app.controller.agent = agent  # type: ignore[assignment]

    async def pick(pilot: Any, identity: str) -> None:
        listing = app.screen.query_one("#model-connections", OptionList)
        listing.highlighted = listing.get_option_index(identity)
        await pilot.press("enter")

    async with app.run_test(size=(90, 40)) as pilot:
        choosing = asyncio.create_task(app._choose_model())
        await settle_until(
            pilot, lambda: isinstance(app.screen, ModelConnectionsScreen)
        )
        main = app.screen
        await pilot.pause()

        def job_row() -> str:
            listing = main.query_one("#model-connections", OptionList)
            return str(listing.get_option("+job").prompt)

        before = job_row()
        await pick(pilot, "+job")
        await settle_until(pilot, lambda: app.screen is not main)
        await pilot.pause()
        # What acts on a saved login is not offered while choosing for one task.
        await pilot.press("d")
        await pilot.pause()
        assert len(agent.connections) == 2
        await pick(pilot, "acme")
        await settle_until(pilot, lambda: isinstance(app.screen, ModelSetupScreen))
        await pilot.pause()
        app.screen.query_one("#model-id", Input).value = "tiny"
        app.screen.query_one("#model-context", Input).value = "64000"
        app.screen.query_one("#model-output", Input).value = "2000"
        app.screen.query_one("#model-base-url", Input).value = "https://acme.test/v1"
        app.screen.query_one("#save-model", Button).press()
        await settle_until(pilot, lambda: app.screen is main)
        await settle_until(pilot, lambda: "tiny" in job_row())
        assert agent.configured[-1]["task"] is ModelTask.JOB
        assert "tiny" in app.controller._settings_text()

        await pick(pilot, "+job")
        await settle_until(pilot, lambda: app.screen is not main)
        await pilot.pause()
        await pick(pilot, "+same")
        await settle_until(pilot, lambda: app.screen is main)
        await settle_until(pilot, lambda: job_row() == before)
        # The main model never changed, so nothing has to reopen.
        await pilot.press("escape")
        assert await asyncio.wait_for(choosing, 5) is False
        app.exit(0)


@pytest.mark.tui_driven
async def test_model_list_shows_and_changes_the_reasoning_level():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    agent = _ConnectedAgent(
        replace(_connection("anthropic:claude-test", "a"), reasoning_effort="high"),
        _connection("ollama:local"),
    )
    app.controller.agent = agent  # type: ignore[assignment]
    assert "high" in app.controller.model_label()
    async with app.run_test(size=(90, 30)) as pilot:
        choosing = asyncio.create_task(app._choose_model())
        await settle_until(
            pilot, lambda: isinstance(app.screen, ModelConnectionsScreen)
        )
        screen = app.screen
        await pilot.pause()
        listing = screen.query_one("#model-connections", OptionList)
        assert "high" in str(listing.get_option_at_index(0).prompt)

        # A model without levels says so and changes nothing.
        await pilot.press("down", "r")
        await settle_until(
            pilot, lambda: bool(str(screen.query_one("#onboard-error", Label).render()))
        )
        assert app.screen is screen

        await pilot.press("up", "r")
        await settle_until(pilot, lambda: isinstance(app.screen, SelectionScreen))
        await pilot.press(*"medium", "enter")
        assert await asyncio.wait_for(choosing, 5) is True
        app.exit(0)
    assert agent.configured == [{"provider": "anthropic", "reasoning_effort": "medium"}]


@pytest.mark.parametrize("catalog_answers", (True, False))
async def test_a_catalog_narrows_the_offered_levels_when_it_answers(catalog_answers):
    class Catalog:
        async def discover_models(self, **_: Any) -> tuple[DiscoveredModel, ...]:
            if not catalog_answers:
                raise ValueError("the catalog is unreachable")
            return (
                DiscoveredModel(
                    model_id="vendor/model",
                    name="Model",
                    vendor="Vendor",
                    reasoning_efforts=("low", "high"),
                ),
            )

    levels = await _accepted_levels(
        Catalog(), _connection("openrouter:vendor/model", "a")
    )
    assert {"low", "high"} <= set(levels)
    assert ("medium" in levels) is not catalog_answers


@pytest.mark.tui_driven
async def test_a_rejected_saved_key_asks_for_a_new_one_with_the_settings_kept():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    agent = _ConnectedAgent(
        _connection("anthropic:claude-test", "a"),
        _connection("corp:house-model", "b", "https://models.corp.test/v1"),
        rejects="corp",
    )
    app.controller.agent = agent  # type: ignore[assignment]
    async with app.run_test(size=(90, 40)) as pilot:
        choosing = asyncio.create_task(app._choose_model())
        await settle_until(
            pilot, lambda: isinstance(app.screen, ModelConnectionsScreen)
        )
        await pilot.pause()
        await pilot.press("down", "enter")
        await settle_until(pilot, lambda: isinstance(app.screen, ModelSetupScreen))
        form = app.screen
        await settle_until(
            pilot,
            lambda: "key rejected"
            in str(form.query_one("#onboard-error", Label).render()),
        )
        assert agent.configured == []
        form.query_one("#model-secret", Input).value = "new-key"
        await pilot.pause()
        assert await pilot.click("#save-model")
        assert await asyncio.wait_for(choosing, 5) is True
        app.exit(0)
    assert agent.configured == [
        {
            "provider": "corp",
            "model": "house-model",
            "api_key": "new-key",
            "base_url": "https://models.corp.test/v1",
            "context_window_tokens": 8_192,
            "max_output_tokens": 1_024,
        }
    ]


@pytest.mark.tui_driven
async def test_another_model_of_the_provider_in_use_needs_no_key():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    agent = _ConnectedAgent(_connection("corp:house-model", "b", "https://corp.test"))
    app.controller.agent = agent  # type: ignore[assignment]
    async with app.run_test(size=(90, 40)) as pilot:
        choosing = asyncio.create_task(app._choose_model())
        await settle_until(
            pilot, lambda: isinstance(app.screen, ModelConnectionsScreen)
        )
        await pilot.pause()
        await pilot.press("enter")
        await settle_until(pilot, lambda: isinstance(app.screen, ModelSetupScreen))
        await pilot.pause()
        app.screen.query_one("#model-id", Input).value = "larger-model"
        await pilot.pause()
        assert await pilot.click("#save-model")
        assert await asyncio.wait_for(choosing, 5) is True
        app.exit(0)
    (saved,) = agent.configured
    assert (saved["provider"], saved["model"]) == ("corp", "larger-model")
    assert "api_key" not in saved


@pytest.mark.tui_driven
@pytest.mark.parametrize(
    "login_mode", ("first_login", "reuse", "reconnect", "reuse_failure")
)
async def test_model_setup_uses_codex_device_login_without_api_key(login_mode):
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    configured: dict[str, object] = {}
    verification: list[tuple[str, str]] = []
    authentication_started = asyncio.Event()
    authorization_release = asyncio.Event()
    saved = (
        ()
        if login_mode == "first_login"
        else (_connection("codex:gpt-5.6-sol", "saved-subscription"),)
    )

    app.controller.model_requires_explicit_limits = (  # type: ignore[method-assign]
        lambda **_kwargs: False
    )

    async def authenticate(**kwargs: object) -> str:
        on_verification = kwargs["on_verification"]
        on_progress = kwargs["on_progress"]
        assert callable(on_verification)
        assert callable(on_progress)
        prompt = SimpleNamespace(
            verification_url="https://auth.openai.com/codex/device",
            user_code="ABCD-EFGH",
        )
        on_verification(prompt)
        verification.append((prompt.verification_url, prompt.user_code))
        on_progress("Waiting for ChatGPT authorization")
        authentication_started.set()
        await authorization_release.wait()
        return "opaque-subscription-credential"

    async def configure(**kwargs: object) -> None:
        if (
            login_mode == "reuse_failure"
            and kwargs.get("subscription_credential") is None
        ):
            raise ValueError("The saved subscription login was rejected.")
        configured.update(kwargs)

    app.controller.authenticate_model_subscription = authenticate  # type: ignore[method-assign]
    app.controller.configure_model = configure  # type: ignore[method-assign]

    async with app.run_test(size=(90, 30)) as pilot:
        try:
            modal_task = asyncio.create_task(
                app._await_modal(ModelSetupScreen(connections=saved))
            )
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, ModelSetupScreen)
            panel = screen.query_one("#onboard")
            assert panel.styles.border_left[0] == "solid"
            assert panel.styles.background.ansi == -1
            assert screen.query_one("#onboard-title").styles.color.ansi == -1
            assert screen.query_one("#model-help").styles.color.ansi == -1
            model_id = screen.query_one("#model-id", Input)
            assert model_id.display is False
            assert screen.query_one("#model-provider-id", Input).display is False
            assert screen.query_one("#model-secret", Input).display is False
            assert screen.query_one("#model-base-url", Input).display is False
            assert screen.query_one("#model-context", Input).display is False
            assert screen.query_one("#model-output", Input).display is False
            assert screen.query_one("#save-model", Button).display is False
            assert model_id.styles.border_left[0] == ""
            assert model_id.styles.border_bottom[0] == "solid"
            assert model_id.styles.background.ansi == -1
            choose_provider = screen.query_one("#choose-provider", Button)
            assert choose_provider.styles.border_left[0] == "solid"
            assert choose_provider.styles.background.ansi == -1
            assert screen.query_one(Footer).styles.background.ansi == -1
            screen._apply_provider_selection("codex", "gpt-5.6-sol")
            if login_mode != "first_login":
                screen.query_one("#model-id", Input).value = "gpt-5.6-terra"
            await pilot.pause()
            assert screen.query_one("#model-secret", Input).display is False
            assert screen.query_one("#save-model", Button).display is True
            screen.query_one("#model-secret", Input).value = "must-not-be-used"
            screen.query_one("#model-base-url", Input).value = (
                "https://must-not-be-used"
            )
            screen.query_one("#model-context", Input).value = "1"
            screen.query_one("#model-output", Input).value = "1"
            assert screen.query_one("#model-reconnect", Button).display == (
                login_mode != "first_login"
            )
            assert await pilot.click(
                "#model-reconnect" if login_mode == "reconnect" else "#save-model"
            )
            if login_mode == "reuse_failure":
                workers = tuple(
                    worker for worker in app.workers if worker.node is screen
                )
                if workers:
                    await asyncio.wait_for(
                        app.workers.wait_for_complete(workers), timeout=5
                    )
                await pilot.pause()
                assert app.screen is screen
                assert not configured
                assert not verification
                assert not screen.query_one("#model-reconnect", Button).disabled
                assert await pilot.click("#model-reconnect")
            if login_mode != "reuse":
                await asyncio.wait_for(authentication_started.wait(), timeout=5)
                await asyncio.wait_for(pilot.pause(), timeout=5)
                auth_help = str(screen.query_one("#model-help", Static).content)
                assert "Waiting for ChatGPT authorization" in auth_help
                assert "https://auth.openai.com/codex/device" in auth_help
                assert "ABCD-EFGH" in auth_help
                authorization_release.set()
            assert await asyncio.wait_for(modal_task, timeout=5) is True
            app.exit(0)

        finally:
            app.exit(0)
    assert configured["provider"] == "codex"
    assert configured["model"] == (
        "gpt-5.6-sol" if login_mode == "first_login" else "gpt-5.6-terra"
    )
    assert configured["api_key"] is None
    assert configured["subscription_credential"] == (
        None if login_mode == "reuse" else "opaque-subscription-credential"
    )
    assert configured["base_url"] is None
    assert configured["context_window_tokens"] is None
    assert configured["max_output_tokens"] is None
    assert verification == (
        []
        if login_mode == "reuse"
        else [("https://auth.openai.com/codex/device", "ABCD-EFGH")]
    )


@pytest.mark.tui_driven
async def test_model_setup_provider_and_model_pickers_do_not_block_each_other():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async with app.run_test(size=(90, 30)) as pilot:
        await app.push_screen(ModelSetupScreen())
        await pilot.pause()
        setup = app.screen
        assert isinstance(setup, ModelSetupScreen)

        assert await pilot.click("#choose-provider") is True
        await asyncio.wait_for(pilot.pause(), timeout=5)
        provider_picker = app.screen
        assert isinstance(provider_picker, SelectionScreen)
        provider_options = provider_picker.query_one("#picker-options", OptionList)
        assert await pilot.click(provider_options, offset=(2, 0)) is True

        await asyncio.wait_for(pilot.pause(), timeout=5)
        model_picker = app.screen
        assert isinstance(model_picker, SelectionScreen)
        model_options = model_picker.query_one("#picker-options", OptionList)
        assert await pilot.click(model_options, offset=(2, 0)) is True

        await asyncio.wait_for(pilot.pause(), timeout=5)
        effort_picker = app.screen
        assert isinstance(effort_picker, SelectionScreen)
        await pilot.press(*"xhigh")
        await asyncio.wait_for(pilot.pause(), timeout=5)
        effort_options = effort_picker.query_one("#picker-options", OptionList)
        assert effort_options.option_count == 1
        assert await pilot.click(effort_options, offset=(2, 0)) is True

        await asyncio.wait_for(pilot.pause(), timeout=5)
        assert app.screen is setup
        assert isinstance(setup, ModelSetupScreen)
        assert setup._provider == "openai"
        assert setup._model == "gpt-6.2-astra"
        assert setup._reasoning_effort == "xhigh"
        assert setup.query_one("#model-id", Input).value == "gpt-6.2-astra"
        assert "OpenAI API" in str(setup.query_one("#choose-provider", Button).label)
        assert setup.query_one("#model-provider-id", Input).display is False
        assert setup.query_one("#model-secret", Input).display is True
        assert setup.query_one("#model-base-url", Input).display is False
        assert setup.query_one("#model-context", Input).display is False
        assert setup.query_one("#model-output", Input).display is False
        assert setup.query_one("#save-model", Button).display is True
        app.exit(0)


@pytest.mark.tui_driven
async def test_model_setup_reveals_only_custom_provider_fields_when_selected():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async with app.run_test(size=(90, 30)) as pilot:
        await app.push_screen(ModelSetupScreen())
        await pilot.pause()
        setup = app.screen
        assert isinstance(setup, ModelSetupScreen)

        setup._apply_provider_selection("custom", None)
        await pilot.pause()
        assert setup.query_one("#model-provider-id", Input).display is True
        assert setup.query_one("#model-id", Input).display is True
        assert setup.query_one("#model-secret", Input).display is True
        assert setup.query_one("#model-base-url", Input).display is True
        assert setup.query_one("#model-context", Input).display is False
        assert setup.query_one("#model-output", Input).display is False

        setup.query_one("#model-id", Input).value = "private-model"
        await pilot.pause()
        assert setup.query_one("#model-context", Input).display is True
        assert setup.query_one("#model-output", Input).display is True
        app.exit(0)


@pytest.mark.tui_driven
async def test_source_setup_uses_terminal_defaults_and_visible_selection():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async with app.run_test(size=(100, 32)) as pilot:
        try:
            await app.push_screen(SourceSetupScreen())
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, SourceSetupScreen)

            panel = screen.query_one("#onboard")
            assert panel.styles.border_left[0] == "solid"
            assert panel.styles.background.ansi == -1
            assert screen.query_one("#onboard-title").styles.color.ansi == -1

            source_name = screen.query_one("#source-name", Input)
            assert source_name.styles.border_left[0] == ""
            assert source_name.styles.border_bottom[0] == "solid"
            assert source_name.styles.background.ansi == -1

            source_type = screen.query_one("#source-type", Select)
            select_current = source_type.query_one("SelectCurrent")
            assert select_current.styles.border_left[0] == ""
            assert source_type.has_focus
            assert select_current.styles.border_bottom[0] == "heavy"
            assert select_current.styles.background.ansi == -1
            await pilot.click("#source-type")
            await pilot.pause()
            assert source_type.expanded is True
            select_overlay = source_type.query_one("SelectOverlay")
            assert select_overlay.styles.border_left[0] == "solid"
            assert select_overlay.styles.background.ansi == -1
            assert (
                select_overlay.get_component_styles(
                    "option-list--option-highlighted"
                ).text_style.reverse
                is True
            )

            attach = screen.query_one("#attach-source", Button)
            assert attach.styles.border_left[0] == "solid"
            assert attach.styles.background.ansi == -1
            footer = screen.query_one(Footer)
            assert footer.styles.background.ansi == -1
            assert attach.region.bottom <= footer.region.y
            app.exit(0)

        finally:
            app.exit(0)


@pytest.mark.tui_driven
async def test_control_screens_use_terminal_defaults_and_retain_dialog_geometry():
    create_app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with create_app.run_test(size=(100, 32)) as pilot:
        try:
            await create_app.push_screen(AgentCreateScreen())
            await pilot.pause()
            panel = create_app.screen.query_one("#onboard")
            assert panel.styles.border_left[0] == "solid"
            assert panel.styles.background.ansi == -1
            assert panel.region.height < create_app.size.height
            name = create_app.screen.query_one("#agent-name", Input)
            assert name.styles.border_left[0] == ""
            assert name.has_focus
            assert name.styles.border_bottom[0] == "heavy"
            create = create_app.screen.query_one("#create-agent", Button)
            assert create.styles.background.ansi == -1
            create_app.exit(0)

        finally:
            create_app.exit(0)
    permissions_app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with permissions_app.run_test(size=(100, 32)) as pilot:
        try:
            await permissions_app.push_screen(PermissionsScreen())
            await pilot.pause()
            panel = permissions_app.screen.query_one("#permissions")
            assert panel.styles.border_left[0] == "solid"
            assert panel.styles.background.ansi == -1
            assert (
                permissions_app.screen.query_one("#perm-help").styles.color.ansi == -1
            )
            apply = permissions_app.screen.query_one("#perm-apply", Button)
            assert apply.styles.background.ansi == -1
            permissions_app.exit(0)

        finally:
            permissions_app.exit(0)
    confirm_app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with confirm_app.run_test(size=(100, 32)) as pilot:
        try:
            await confirm_app.push_screen(ConfirmScreen("Apply this change?"))
            await pilot.pause()
            panel = confirm_app.screen.query_one("#confirm")
            actions = confirm_app.screen.query_one("#confirm-actions")
            assert panel.styles.border_left[0] == "solid"
            assert panel.styles.background.ansi == -1
            assert panel.region.width <= 88
            assert panel.region.height <= 10
            assert actions.region.height == 3
            confirm_app.exit(0)

        finally:
            confirm_app.exit(0)


@pytest.mark.tui_driven
async def test_source_setup_accepts_a_successfully_attached_empty_catalog():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    agent = FormAgent()
    app.controller.agent = agent  # type: ignore[assignment]

    async with app.run_test(size=(100, 32)) as pilot:
        modal_task = asyncio.create_task(app._await_modal(SourceSetupScreen()))
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, SourceSetupScreen)
        screen.query_one("#source-type", Select).value = "sqlite"
        await settle_until(pilot, lambda: bool(screen.query("#field-path")))
        screen.query_one("#source-name", Input).value = "Fixture"
        screen.query_one("#field-path", Input).value = "/fixture.sqlite"

        assert await pilot.click("#attach-source", offset=(2, 1)) is True
        await settle_until(pilot, modal_task.done)
        assert [item["name"] for item in agent.connected] == ["Fixture"]
        assert await modal_task is True
        app.exit(0)


@pytest.mark.tui_driven
async def test_source_setup_starts_with_unfilled_labeled_fields():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    async with app.run_test(size=(100, 40)) as pilot:
        await app.push_screen(SourceSetupScreen())
        await pilot.pause()
        setup = app.screen
        assert isinstance(setup, SourceSetupScreen)
        assert setup.query_one("#source-type", Select).value is Select.NULL
        assert setup.query_one("#source-name", Input).value == ""

        setup.query_one("#source-type", Select).value = "postgresql"
        await settle_until(pilot, lambda: bool(setup.query("#form-enter-fields")))
        setup.query_one("#form-enter-fields", Button).press()
        await settle_until(pilot, lambda: setup.query_one("#field-host").display)
        inputs = tuple(setup.query("#source-fields Input").results(Input))
        assert inputs
        assert all(item.value == "" and item.placeholder for item in inputs)
        assert setup.query_one("#field-ssl_mode", Select).value is Select.NULL
        app.exit(0)


@pytest.mark.tui_driven
async def test_postgresql_url_honors_an_explicit_ssl_selection():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    agent = FormAgent(setting="schemas", choices=(("analytics", True),))
    app.controller.agent = agent  # type: ignore[assignment]

    async with app.run_test(size=(100, 40)) as pilot:
        modal_task = asyncio.create_task(app._await_modal(SourceSetupScreen()))
        await pilot.pause()
        setup = app.screen
        assert isinstance(setup, SourceSetupScreen)
        setup.query_one("#source-type", Select).value = "postgresql"
        # The form shows PostgreSQL's fields once the type change settles.
        await settle_until(pilot, lambda: bool(setup.query("#form-shortcut")))
        setup.query_one("#form-shortcut", Input).value = (
            "postgresql://postgres:fixture_admin_password@127.0.0.1:55432/"
            "daita_fixture?sslmode=require&channel_binding=require"
        )
        setup.query_one("#field-schemas", Input).value = "analytics"
        setup.query_one("#field-ssl_mode", Select).value = "disable"

        assert await pilot.click("#attach-source", offset=(2, 1)) is True
        await settle_until(
            pilot,
            lambda: isinstance(app.screen, SelectionScreen) or modal_task.done(),
        )
        picker = app.screen
        assert isinstance(picker, SelectionScreen)
        picker.action_confirm()
        await settle_until(pilot, modal_task.done)

        assert await modal_task is True
        (connected,) = agent.connected
        settings = connected["settings"]
        assert isinstance(settings, dict)
        assert settings["host"] == "127.0.0.1"
        assert settings["port"] == 55432
        assert settings["database"] == "daita_fixture"
        assert settings["username"] == "postgres"
        assert settings["ssl_mode"] == "disable"
        assert list(agent.secrets.values()) == ["fixture_admin_password"]
        # The notice after attaching says channel binding was not used.
        assert "channel_binding" in setup.connection_notice[0]
        app.exit(0)


@pytest.mark.tui_driven
async def test_postgresql_setup_probes_and_preselects_schemas_with_tables():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    agent = FormAgent(
        setting="schemas",
        choices=(("public", False), ("core", True), ("sales", True)),
    )
    app.controller.agent = agent  # type: ignore[assignment]

    async with app.run_test(size=(100, 40)) as pilot:
        modal_task = asyncio.create_task(app._await_modal(SourceSetupScreen()))
        await pilot.pause()
        setup = app.screen
        assert isinstance(setup, SourceSetupScreen)
        setup.query_one("#source-type", Select).value = "postgresql"
        await settle_until(pilot, lambda: bool(setup.query("#form-enter-fields")))
        # Separate connection fields stay hidden until asked for.
        assert setup.query_one("#field-host", Input).display is False
        assert await pilot.click("#form-enter-fields") is True
        await settle_until(pilot, lambda: setup.query_one("#field-host").display)
        assert setup.query_one("#form-shortcut", Input).display is False
        setup.query_one("#field-host", Input).value = "127.0.0.1"
        setup.query_one("#field-database", Input).value = "fixture"
        setup.query_one("#field-username", Input).value = "reader"
        setup.query_one("#field-password", Input).value = "secret"
        setup.query_one("#field-ssl_mode", Select).value = "disable"

        assert await pilot.click("#attach-source", offset=(2, 1)) is True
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
        (connected,) = agent.connected
        settings = connected["settings"]
        assert isinstance(settings, dict)
        assert settings["schemas"] == ("core", "sales")
        # The connected source keeps its password.
        assert list(agent.secrets.values()) == ["secret"]
        app.exit(0)


async def _failing_check(_source_id: str) -> SourceHealth:
    raise RuntimeError("password=DO-NOT-EXPOSE")


async def _broad_check(source_id: str) -> SourceHealth:
    return SourceHealth(
        agent_id="agent",
        source_id=source_id,
        adapter_id="postgresql",
        healthy=True,
        checked_at=datetime(2026, 11, 4, tzinfo=UTC),
        details={
            "role": "ow\x1b[31mner",
            "read_only": False,
            "warnings": (
                "This role is a superuser, so it can read and change anything.",
            ),
        },
    )


@pytest.mark.tui_driven
@pytest.mark.parametrize(
    ("check", "shown"),
    (
        (None, "Source attached. Connected · read-only."),
        (
            _broad_check,
            "Source attached. Connected as ow?[31mner · can change data. "
            "This role is a superuser, so it can read and change anything.",
        ),
        (
            _failing_check,
            "Source attached, but the connection could not be confirmed.",
        ),
    ),
    ids=("read-only", "broad-role", "check-fails"),
)
async def test_attaching_a_source_confirms_the_connection_or_says_it_could_not(
    tmp_path: Path, start_host: StartHost, check: Any, shown: str
):
    database = tmp_path / "attach.sqlite"
    _create_sqlite_source(database, "records")
    harness = await start_host()
    opened = await remote_agent(harness, "attach-confirmation")
    if check is not None:
        opened.check_source = check  # type: ignore[method-assign]
    app = DaitaApp(
        root=harness.root, start_bootstrap=False, workspace=host_workspace(harness)
    )
    app.controller.agent = opened
    try:
        async with app.run_test(size=(100, 32)) as pilot:
            await app._show_chat()
            composer = app.screen.query_one(Composer)
            composer.load_text("/source add")
            composer.action_submit()
            await settle_until(pilot, lambda: isinstance(app.screen, SourceSetupScreen))
            setup = app.screen
            assert isinstance(setup, SourceSetupScreen)
            setup.query_one("#source-type", Select).value = "sqlite"
            await settle_until(pilot, lambda: bool(setup.query("#field-path")))
            setup.query_one("#source-name", Input).value = "Records"
            setup.query_one("#field-path", Input).value = str(database)
            assert await pilot.click("#attach-source", offset=(2, 1)) is True
            await settle_until(
                pilot,
                lambda: isinstance(app.screen, ChatScreen)
                and bool(app.screen.query_one("#notice-bar").display),
            )

            notice = str(app.screen.query_one("#notice-bar", Static).content)
            assert notice.startswith(shown)
            assert "DO-NOT-EXPOSE" not in notice
            assert "\x1b" not in notice
            # Whatever the check said, the source is attached.
            assert [item.display_name for item in await opened.list_sources()] == [
                "Records"
            ]
            app.exit(0)
    finally:
        await opened.close()


@pytest.mark.tui_driven
async def test_bedrock_setup_lists_account_models_and_prefills_reviewed_limits():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    requests: list[tuple[str, str | None, str | None]] = []

    async def discover_models(
        *, provider: str, base_url: str | None = None, profile: str | None = None
    ):
        requests.append((provider, base_url, profile))
        return (
            DiscoveredModel(
                model_id="us.anthropic.claude-opus-5-5",
                name="US Anthropic Claude Opus 5.5",
                vendor="Anthropic",
                limits_from="anthropic:claude-opus-5-5",
                context_window_tokens=1_000_000,
                max_output_tokens=128_000,
            ),
        )

    async def model_access_warning(
        *,
        provider: str,
        base_url: str | None = None,
        model: str,
        profile: str | None = None,
    ):
        return "AWS reports no agreement for this model yet."

    thinking = {"shown": False}
    async with app.run_test(size=(90, 30)) as pilot:
        # Stubbed: the test must not write the real host settings file.
        app.controller.show_model_thinking = lambda: thinking["shown"]  # type: ignore[method-assign]
        app.controller.set_show_model_thinking = lambda shown: thinking.update(shown=shown)  # type: ignore[method-assign]
        app.controller.discover_models = discover_models  # type: ignore[method-assign]
        app.controller.model_access_warning = model_access_warning  # type: ignore[method-assign]
        await app.push_screen(ModelSetupScreen())
        await pilot.pause()
        setup = app.screen
        assert isinstance(setup, ModelSetupScreen)

        setup._apply_provider_selection("bedrock", None)
        await pilot.pause()
        assert setup.query_one("#model-secret", Input).display is False
        assert setup.query_one("#discover-models", Button).display is True
        switch = setup.query_one("#model-thinking", Button)
        assert switch.display is True and "hidden" in str(switch.label)
        assert await pilot.click("#model-thinking") is True
        await pilot.pause()
        assert thinking["shown"] is True and "shown" in str(switch.label)
        setup.query_one("#model-base-url", Input).value = "us-east-1"
        assert setup.query_one("#model-profile", Input).display is True
        setup.query_one("#model-profile", Input).value = "prod-sso"
        assert await pilot.click("#discover-models") is True

        await asyncio.wait_for(pilot.pause(), timeout=5)
        model_picker = app.screen
        assert isinstance(model_picker, SelectionScreen)
        options = model_picker.query_one("#picker-options", OptionList)
        assert await pilot.click(options, offset=(2, 0)) is True
        await asyncio.wait_for(pilot.pause(), timeout=5)
        if isinstance(app.screen, SelectionScreen):  # the reasoning-level picker
            await pilot.press("escape")
            await asyncio.wait_for(pilot.pause(), timeout=5)

        assert app.screen is setup
        assert requests == [
            ("bedrock", "https://bedrock-runtime.us-east-1.amazonaws.com", "prod-sso")
        ]
        assert setup.query_one("#model-id", Input).value == (
            "us.anthropic.claude-opus-5-5"
        )
        assert setup.query_one("#model-context", Input).value == "1000000"
        assert setup.query_one("#model-output", Input).value == "128000"
        assert "no agreement" in str(setup.query_one("#onboard-error", Label).render())
        app.exit(0)


@pytest.mark.tui_driven
async def test_openrouter_setup_lists_models_before_asking_for_a_key():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))

    async def discover_models(
        *, provider: str, base_url: str | None = None, profile: str | None = None
    ):
        assert (provider, base_url) == ("openrouter", None)
        return (
            DiscoveredModel(
                model_id="z-ai/glm-5.4",
                name="GLM 5.4",
                vendor="Z.ai",
                limits_from="OpenRouter",
                context_window_tokens=1_048_576,
                max_output_tokens=128_000,
                reasoning_efforts=("low", "high"),
            ),
        )

    async def model_access_warning(**_: object) -> None:
        return None

    async with app.run_test(size=(90, 40)) as pilot:
        app.controller.discover_models = discover_models  # type: ignore[method-assign]
        app.controller.model_access_warning = model_access_warning  # type: ignore[method-assign]
        await app.push_screen(ModelSetupScreen())
        await pilot.pause()
        setup = app.screen
        assert isinstance(setup, ModelSetupScreen)

        async def pick(title: str, needle: str) -> None:
            await settle_until(
                pilot,
                lambda: isinstance(app.screen, SelectionScreen)
                and title in str(app.screen.query_one("#picker-title", Label).render()),
            )
            options = app.screen.query_one("#picker-options", OptionList)
            app.screen.query_one("#picker-filter", Input).value = needle
            await settle_until(pilot, lambda: options.option_count == 1)
            assert await pilot.click(options, offset=(2, 0)) is True

        assert await pilot.click("#choose-provider") is True
        await pick("provider", "openrouter")
        await pick("Select a model", "glm")
        # Only the levels this model reports, not every level the provider has.
        await pick("reasoning", "high")
        await settle_until(pilot, lambda: app.screen is setup)

        assert setup.query_one("#model-secret", Input).display is True
        assert setup.query_one("#model-id", Input).value == "z-ai/glm-5.4"
        assert setup.query_one("#model-context", Input).value == "1048576"
        assert setup.query_one("#model-output", Input).value == "128000"
        assert setup._reasoning_effort == "high"
        assert "OpenRouter" in str(setup.query_one("#model-help", Static).render())
        app.exit(0)


@pytest.mark.tui_driven
async def test_ollama_setup_fills_in_the_window_the_loaded_model_runs_with():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    loaded = False

    async def discover_models(**_: object):
        limits = ("Ollama", 4_096, 1_024) if loaded else (None, None, None)
        return (
            DiscoveredModel(
                model_id="qwen3:8b",
                name="qwen3:8b",
                vendor="qwen3",
                limits_from=limits[0],
                context_window_tokens=limits[1],
                max_output_tokens=limits[2],
            ),
        )

    async def model_access_warning(**_: object) -> str:
        nonlocal loaded
        loaded = True
        return "Ollama runs this model with only 4,096 tokens of context."

    async with app.run_test(size=(90, 40)) as pilot:
        app.controller.discover_models = discover_models  # type: ignore[method-assign]
        app.controller.model_access_warning = model_access_warning  # type: ignore[method-assign]
        await app.push_screen(ModelSetupScreen())
        await pilot.pause()
        setup = app.screen
        assert isinstance(setup, ModelSetupScreen)
        setup._apply_provider_selection("ollama", None)
        await pilot.pause()
        assert await pilot.click("#discover-models") is True
        await settle_until(
            pilot,
            lambda: isinstance(app.screen, SelectionScreen)
            and bool(app.screen.query("#picker-options"))
            and app.screen.query_one("#picker-options", OptionList).option_count == 1,
        )
        options = app.screen.query_one("#picker-options", OptionList)
        assert await pilot.click(options, offset=(2, 0)) is True
        await settle_until(
            pilot,
            lambda: "4,096" in str(setup.query_one("#onboard-error", Label).render()),
        )

        assert setup.query_one("#model-secret", Input).display is False
        assert setup.query_one("#model-context", Input).value == "4096"
        assert setup.query_one("#model-output", Input).value == "1024"
        assert setup.query_one("#save-model", Button).disabled is False
        app.exit(0)


@pytest.mark.tui_driven
async def test_a_typed_local_model_is_saved_only_after_its_warning_was_shown():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    saved: list[object] = []

    async def model_access_warning(**_: object) -> str:
        return "This model runs on Ollama's servers."

    async def configure_model(**values: object) -> None:
        saved.append(values["model"])

    async with app.run_test(size=(90, 40)) as pilot:
        app.controller.model_access_warning = model_access_warning  # type: ignore[method-assign]
        app.controller.configure_model = configure_model  # type: ignore[method-assign]
        app.controller.model_requires_explicit_limits = lambda **_: True  # type: ignore[method-assign]
        await app.push_screen(ModelSetupScreen())
        await pilot.pause()
        setup = app.screen
        assert isinstance(setup, ModelSetupScreen)
        setup._apply_provider_selection("ollama", None)
        setup.query_one("#model-id", Input).value = "gemma4:cloud"
        setup.query_one("#model-context", Input).value = "262144"
        setup.query_one("#model-output", Input).value = "4096"
        await pilot.pause()

        assert await pilot.click("#save-model") is True
        await settle_until(
            pilot,
            lambda: "Ollama's servers"
            in str(setup.query_one("#onboard-error", Label).render())
            and not setup.query_one("#save-model", Button).disabled,
        )
        assert "Ollama's servers" in str(
            setup.query_one("#onboard-error", Label).render()
        )
        assert saved == []

        assert await pilot.click("#save-model") is True
        await settle_until(pilot, lambda: app.screen is not setup)
        assert saved == ["gemma4:cloud"]
        app.exit(0)


@pytest.mark.tui_driven
async def test_http_source_setup_shows_its_fields_and_attaches():
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    agent = FormAgent()
    app.controller.agent = agent  # type: ignore[assignment]

    async with app.run_test(size=(100, 40)) as pilot:
        modal_task = asyncio.create_task(app._await_modal(SourceSetupScreen()))
        await pilot.pause()
        setup = app.screen
        assert isinstance(setup, SourceSetupScreen)
        assert not setup.query("#field-url")
        setup.query_one("#source-type", Select).value = "http"
        await settle_until(pilot, lambda: bool(setup.query("#field-url")))
        assert setup.query_one("#field-url").display
        assert setup.query_one("#field-auth").display
        # No key by default: no key or header-name fields yet.
        assert not setup.query_one("#field-api_key").display
        assert not setup.query_one("#field-auth_name").display
        # The agent keeps the responses itself; there is no folder to choose.
        assert not setup.query("#field-schemas, #field-path, #field-root")
        setup.query_one("#field-auth", Select).value = "header"
        await settle_until(pilot, lambda: setup.query_one("#field-api_key").display)
        assert setup.query_one("#field-auth_name").display

        setup.query_one("#source-name", Input).value = "Spend API"
        setup.query_one("#field-url", Input).value = "https://api.example.com/v2"
        setup.query_one("#field-auth_name", Input).value = "X-Api-Key"
        setup.query_one("#field-api_key", Input).value = "fixture-api-key"
        setup.query_one("#field-post_paths", Input).value = "/search/, /export/"
        setup.query_one("#field-download_hosts", Input).value = "files.example.com"

        assert await pilot.click("#attach-source", offset=(2, 1)) is True
        await settle_until(pilot, modal_task.done)
        assert await modal_task is True
        (connected,) = agent.connected
        assert connected["name"] == "Spend API"
        settings = connected["settings"]
        assert isinstance(settings, dict)
        assert {
            key: settings[key]
            for key in ("url", "auth", "auth_name", "post_paths", "download_hosts")
        } == {
            "url": "https://api.example.com/v2",
            "auth": HttpAuth.HEADER.value,
            "auth_name": "X-Api-Key",
            "post_paths": ("/search/", "/export/"),
            "download_hosts": ("files.example.com",),
        }
        assert agent.secrets == {connected["credential"]: "fixture-api-key"}
        app.exit(0)


async def test_http_attach_keeps_the_key_only_while_the_source_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DaitaApp(start_bootstrap=False, workspace=workspace_for(None))
    stored = SecretReference.keychain("agent:http:" + "a" * 24)
    calls: list[str] = []

    class _Agent:
        async def store_source_credential(self, adapter_id: str, secret: str):
            assert (adapter_id, secret) == ("http", "fixture-api-key")
            calls.append("store")
            return stored

        async def delete_source_credential(self, adapter_id: str, reference):
            assert (adapter_id, reference) == ("http", stored)
            calls.append("delete")

        @staticmethod
        def _build(adapter_id: str, settings, credential) -> object:
            form = SourceTypeRegistry().require(adapter_id).connect
            assert form is not None
            return form.source(settings, None, credential, EmptySecretProvider())

        async def test_source(self, adapter_id: str, settings, *, credential=None):
            self._build(adapter_id, settings, credential)
            return SourceTestResult()

        async def connect_source(
            self, adapter_id: str, settings, *, credential=None, name=None
        ) -> object:
            calls.append("attach")
            source = self._build(adapter_id, settings, credential)
            assert isinstance(source, HttpSource) and source.credential == stored
            raise RuntimeError("attach failed")

    async def no_choice(*_args: object) -> None:
        raise AssertionError("an HTTP test offers no choices")

    monkeypatch.setattr(app.controller, "require_agent", lambda: _Agent())
    bearer = {"url": "https://api.example.com", "auth": HttpAuth.BEARER.value}
    with pytest.raises(RuntimeError, match="attach failed"):
        await app.controller.connect(
            "http", bearer, secret="fixture-api-key", name=None, choose=no_choice
        )
    assert calls == ["store", "attach", "delete"]

    calls.clear()
    # An invalid declaration fails before anything reaches the keychain.
    with pytest.raises(ValueError):
        await app.controller.connect(
            "http",
            {**bearer, "url": "ftp://api.example.com"},
            secret="fixture-api-key",
            name=None,
            choose=no_choice,
        )
    assert calls == []
