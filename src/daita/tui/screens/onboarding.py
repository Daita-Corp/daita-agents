"""Collect agent identity, model configuration, and initial source setup."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import (
    Button,
    Checkbox,
    Footer,
    Input,
    Label,
    OptionList,
    Select,
    Static,
)
from textual.widgets.option_list import Option

from ...llm.profiles import reviewed_model_profile
from ...llm.provider_definitions import (
    AuthenticationMode,
    EndpointMode,
    provider_definition,
    reasoning_efforts,
)
from ...llm.routing import ModelRouteCandidate, ModelTask
from ..models import BUILTIN_PROVIDER_IDS, MODEL_SUGGESTIONS, PROVIDERS, PickerOption
from ..projection import connection_notice
from ..sanitization import safe_display, sanitize_terminal_text
from .confirm import ConfirmScreen
from .selection import SelectionScreen
from .source_form import (
    choice_picker,
    clear_secret,
    field_widgets,
    read_fields,
    show_fields,
)


class AgentCreateScreen(Screen[str | None]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="onboard", classes="control-panel compact-panel"):
            yield Label("Create an agent", id="onboard-title", markup=False)
            yield Input(placeholder="Agent name", id="agent-name")
            yield Label("", id="onboard-error", markup=False)
            yield Button("Create", id="create-agent", variant="primary")
            yield Footer()

    def on_mount(self) -> None:
        self.query_one("#agent-name", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "create-agent":
            return
        name = self.query_one("#agent-name", Input).value.strip()
        if not name:
            self.query_one("#onboard-error", Label).update("Enter an agent name.")
            return
        try:
            await self.app.create_named_agent(name)  # type: ignore[attr-defined]
        except Exception as error:
            self.query_one("#onboard-error", Label).update(
                sanitize_terminal_text(
                    str(error),
                    maximum=512,
                    preserve_lines=False,
                    fallback="Could not create agent.",
                )
            )
            return
        self.dismiss(name)

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "agent-name":
            await self.on_button_pressed(
                Button.Pressed(self.query_one("#create-agent", Button))
            )


# Not provider names, so they never collide with a saved connection.
_CONNECT_ANOTHER = "+connect"
_NO_OWN_MODEL = "+same"
_TASKS = {f"+{task.value}": task for task in ModelTask}


class ModelConnectionsScreen(Screen[bool]):
    """The saved model connections: switch to one, disconnect it or add another.

    With ``task`` it chooses the model of that work instead.
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("r", "reasoning", "Reasoning level"),
        Binding("d", "disconnect", "Disconnect"),
    ]

    def __init__(
        self,
        connections: tuple[ModelRouteCandidate, ...],
        *,
        initial_help: str | None = None,
        task: ModelTask | None = None,
    ) -> None:
        super().__init__()
        self._connections = connections
        self._model_task = task
        self._help = initial_help or (
            "Press Enter to use a model."
            if task is None
            else "Choose a provider, then one of its models."
        )
        self._busy = False

    def compose(self) -> ComposeResult:
        with Vertical(id="onboard", classes="control-panel"):
            yield Label(
                _model_title(self._model_task), id="onboard-title", markup=False
            )
            yield Static(self._help, id="model-help", markup=False)
            yield OptionList(id="model-connections")
            yield Label("", id="onboard-error", markup=False)
            yield Footer()

    def on_mount(self) -> None:
        self._show_connections()
        self.query_one("#model-connections", OptionList).focus()

    def action_cancel(self) -> None:
        if not self._busy:
            self.dismiss(False)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # Both act on a saved connection, not on what one task uses.
        return self._model_task is None or action not in {"reasoning", "disconnect"}

    def action_reasoning(self) -> None:
        self._start(self._change_reasoning())

    def action_disconnect(self) -> None:
        self._start(self._disconnect())

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self._start(self._choose(event.option.id))

    def _start(self, action: Any) -> None:
        if self._busy:
            action.close()
            return
        self.run_worker(action, group="model-connections", exclusive=True)

    def _show_connections(self) -> None:
        listing = self.query_one("#model-connections", OptionList)
        listing.clear_options()
        controller = self.app.controller  # type: ignore[attr-defined]
        if self._model_task is not None:
            self._show_task_choices(listing, controller.task_model(self._model_task))
            return
        in_use = controller.provider_in_use()
        for connection in self._connections:
            state = "in use" if _describe(connection)[0] == in_use else "ready"
            listing.add_option(_option(connection, state))
        listing.add_option(Option("Connect another provider", id=_CONNECT_ANOTHER))
        if in_use is not None:
            listing.add_option(None)
            for identity, task in _TASKS.items():
                own = controller.task_model(task)
                listing.add_option(
                    Option(
                        Text(f"{task.label.capitalize()}  ·  {_task_model(task, own)}"),
                        id=identity,
                    )
                )
        listing.highlighted = 0

    def _show_task_choices(
        self, listing: OptionList, own: ModelRouteCandidate | None
    ) -> None:
        assert self._model_task is not None
        listing.add_option(
            Option(_task_model(self._model_task, None).capitalize(), id=_NO_OWN_MODEL)
        )
        listing.highlighted = 0
        for connection in self._connections:
            provider, _model, label = _describe(connection)
            if own is not None and _describe(own)[0] == provider:
                listing.add_option(_option(own, "in use", provider_first=True))
                listing.highlighted = listing.option_count - 1
            else:
                listing.add_option(Option(Text(label), id=provider))
        listing.add_option(Option("Connect another provider", id=_CONNECT_ANOTHER))

    def _highlighted(self) -> ModelRouteCandidate | None:
        listing = self.query_one("#model-connections", OptionList)
        if listing.highlighted is None:
            return None
        identity = listing.get_option_at_index(listing.highlighted).id
        return _saved_for(self._connections, identity)

    async def _choose_task_model(self, task: ModelTask) -> None:
        if not await self.app._await_modal(  # type: ignore[attr-defined]
            ModelConnectionsScreen(self._connections, task=task)
        ):
            return
        self._connections = await self.app.controller.model_connections()  # type: ignore[attr-defined]
        self._show_connections()
        listing = self.query_one("#model-connections", OptionList)
        listing.highlighted = listing.get_option_index(f"+{task.value}")

    async def _use_no_own_model(self, task: ModelTask) -> None:
        try:
            await self.app.controller.clear_task_model(task=task)  # type: ignore[attr-defined]
        except Exception as failure:
            self.query_one("#onboard-error", Label).update(
                sanitize_terminal_text(
                    str(failure),
                    maximum=512,
                    preserve_lines=False,
                    fallback="The change could not be saved.",
                )
            )
            return
        self.dismiss(True)

    async def _choose(self, identity: str | None) -> None:
        connection = _saved_for(self._connections, identity)
        if self._model_task is not None:
            if identity == _NO_OWN_MODEL:
                await self._use_no_own_model(self._model_task)
            else:
                await self._open_form(connection)
            return
        if identity in _TASKS:
            await self._choose_task_model(_TASKS[identity])
            return
        in_use = self.app.controller.provider_in_use()  # type: ignore[attr-defined]
        if connection is None or identity == in_use:
            # The one in use is already chosen: offer its other models.
            await self._open_form(connection)
            return
        await self._use(connection)

    async def _change_reasoning(self) -> None:
        connection = self._highlighted()
        if connection is None:
            return
        controller = self.app.controller  # type: ignore[attr-defined]
        error = self.query_one("#onboard-error", Label)
        error.update("")
        provider, model, _label = _describe(connection)
        self._set_busy(True, f"Reading the reasoning levels of {model}…")
        levels = await _accepted_levels(controller, connection)
        self._set_busy(False, self._help)
        if not levels:
            error.update("This model has no reasoning levels to choose from in Daita.")
            return
        current = connection.reasoning_effort or "default"
        chosen = await self.app._await_modal(  # type: ignore[attr-defined]
            SelectionScreen(
                title=f"Reasoning level for {model}",
                options=_reasoning_options(levels, current),
            )
        )
        if chosen is None or (
            chosen[0] == current and provider == controller.provider_in_use()
        ):
            return
        await self._use(connection, reasoning_effort=chosen[0])

    async def _use(
        self, connection: ModelRouteCandidate, *, reasoning_effort: str | None = None
    ) -> None:
        provider, model, _label = _describe(connection)
        self._set_busy(True, f"Checking {model}…")
        try:
            await self.app.controller.configure_model(  # type: ignore[attr-defined]
                provider=provider, reasoning_effort=reasoning_effort
            )
        except Exception as error:
            self._set_busy(False, self._help)
            # The form is filled in, so a rejected key only needs a new one.
            await self._open_form(connection, error=str(error) or "The check failed.")
            return
        self.dismiss(True)

    async def _open_form(
        self, connection: ModelRouteCandidate | None, *, error: str | None = None
    ) -> None:
        if await self.app._await_modal(  # type: ignore[attr-defined]
            ModelSetupScreen(
                initial_help=(
                    None
                    if error is None
                    else "The switch failed, so your current model is unchanged. "
                    "Fix the problem below and retry."
                ),
                connections=self._connections,
                start=connection,
                error=error,
                task=self._model_task,
            )
        ):
            self.dismiss(True)

    async def _disconnect(self) -> None:
        connection = self._highlighted()
        if connection is None:
            return
        identity, _model, label = _describe(connection)
        controller = self.app.controller  # type: ignore[attr-defined]
        error = self.query_one("#onboard-error", Label)
        error.update("")
        if identity == controller.provider_in_use():
            error.update("This model is in use. Switch to another one first.")
            return
        if not await self.app._await_modal(  # type: ignore[attr-defined]
            ConfirmScreen(
                f"Disconnect {label}?\nThis deletes its saved login from your "
                "keychain. You can connect it again later."
            )
        ):
            return
        self._set_busy(True, f"Disconnecting {label}…")
        try:
            await controller.disconnect_model(provider=identity)
            self._connections = await controller.model_connections()
            self._show_connections()
        except Exception as failure:
            error.update(
                sanitize_terminal_text(
                    str(failure),
                    maximum=512,
                    preserve_lines=False,
                    fallback="The connection could not be removed.",
                )
            )
        finally:
            self._set_busy(False, self._help)

    def _set_busy(self, busy: bool, help_text: str) -> None:
        self._busy = busy
        self.query_one("#model-help", Static).update(help_text)


def _saved_for(
    connections: tuple[ModelRouteCandidate, ...], provider: str | None
) -> ModelRouteCandidate | None:
    return next(
        (
            item
            for item in connections
            if item.provider_id.partition(":")[0] == provider
        ),
        None,
    )


def _model_title(task: ModelTask | None) -> str:
    return "Choose a model" if task is None else f"Model for {task.label}"


def _task_model(task: ModelTask, own: ModelRouteCandidate | None) -> str:
    if own is not None:
        _provider, model, label = _describe(own)
        return "  ·  ".join(p for p in (model, own.reasoning_effort, label) if p)
    if task is ModelTask.SUBRUN:
        return "same as the job or routine"
    return "same as the main model"


def _option(
    connection: ModelRouteCandidate, state: str, *, provider_first: bool = False
) -> Option:
    provider, model, label = _describe(connection)
    level = connection.reasoning_effort
    parts = (label, model, level) if provider_first else (model, level, label)
    return Option(
        Text("  ·  ".join(part for part in (*parts, state) if part)), id=provider
    )


def _describe(connection: ModelRouteCandidate) -> tuple[str, str, str]:
    """Provider ID, then the model and provider names to show."""

    provider, _separator, model = connection.provider_id.partition(":")
    name = next(
        (
            item.label
            for item in MODEL_SUGGESTIONS.get(provider, ())
            if item.model_id == model
        ),
        model,
    )
    return (
        provider,
        safe_display(name, fallback="model", maximum=96),
        dict(PROVIDERS).get(provider, provider),
    )


async def _accepted_levels(
    controller: Any, connection: ModelRouteCandidate
) -> tuple[str, ...]:
    """The levels one saved model accepts, narrowed by its provider's catalog."""

    provider, _separator, model = connection.provider_id.partition(":")
    levels = reasoning_efforts(provider, model)
    definition = provider_definition(provider)
    if levels and definition is not None and definition.model_discovery is not None:
        try:
            rows = await controller.discover_models(
                provider=provider, base_url=connection.base_url
            )
        except Exception:
            return levels  # Offer them all; the provider decides.
        for row in rows:
            if row.model_id == model and row.reasoning_efforts is not None:
                return tuple(row.reasoning_efforts)
    return levels


def _reasoning_options(
    levels: tuple[str, ...], current: str | None = None
) -> tuple[PickerOption, ...]:
    options = (("default", "Provider default"), *((level, level) for level in levels))
    return tuple(
        PickerOption(
            identity,
            label,
            " · ".join(
                part
                for part in (
                    "The provider chooses" if identity == "default" else "",
                    "current" if identity == current else "",
                )
                if part
            ),
        )
        for identity, label in options
    )


class ModelSetupScreen(Screen[bool]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(
        self,
        *,
        initial_help: str | None = None,
        connections: tuple[ModelRouteCandidate, ...] = (),
        start: ModelRouteCandidate | None = None,
        error: str | None = None,
        task: ModelTask | None = None,
    ) -> None:
        """Open empty, on ``start``'s provider, or, with ``error``, filled in."""

        super().__init__()
        self._connections = connections
        self._start = start
        self._start_error = error
        self._model_task = task
        self._initial_help = initial_help or "Choose a provider, then a model."
        self._provider: str | None = None
        self._model: str | None = None
        self._reasoning_effort: str | None = None
        self._subscription_prompt: tuple[str, str] | None = None
        self._busy = False
        # The local model whose warning, if any, has been shown.
        self._checked_local: tuple[str, str | None] | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="onboard", classes="control-panel"):
            yield Label(
                (
                    "Configure a model"
                    if self._model_task is None
                    else _model_title(self._model_task)
                ),
                id="onboard-title",
                markup=False,
            )
            yield Static(
                sanitize_terminal_text(
                    self._initial_help,
                    maximum=512,
                    preserve_lines=True,
                    fallback="Choose a provider, then a model.",
                ),
                id="model-help",
                markup=False,
            )
            yield Button("Choose provider", id="choose-provider", variant="primary")
            yield Input(
                placeholder="Custom provider identifier", id="model-provider-id"
            )
            yield Input(placeholder="Model ID (optional override)", id="model-id")
            yield Input(placeholder="API key", id="model-secret", password=True)
            yield Input(placeholder="Base URL", id="model-base-url")
            yield Input(
                placeholder="AWS profile (optional; blank uses the default)",
                id="model-profile",
            )
            yield Button("Choose from available models", id="discover-models")
            yield Button("Model thinking: hidden", id="model-thinking")
            yield Input(placeholder="Context window tokens", id="model-context")
            yield Input(placeholder="Max output tokens", id="model-output")
            yield Static("", id="model-login-status", markup=False)
            yield Button("Reconnect / change account", id="model-reconnect")
            yield Label("", id="onboard-error", markup=False)
            yield Button("Validate and save", id="save-model", variant="success")
            yield Footer()

    def on_mount(self) -> None:
        self._refresh_provider_fields()
        if self._start is None:
            return
        self._fill_connection(self._start)
        if self._start_error is not None:
            self.query_one("#onboard-error", Label).update(
                sanitize_terminal_text(
                    self._start_error,
                    maximum=512,
                    preserve_lines=False,
                    fallback="The check failed.",
                )
            )
            secret = self.query_one("#model-secret", Input)
            if secret.display:
                secret.focus()
        elif self._provider is not None and self._provider != "custom":
            self.run_worker(
                self._choose_model(self._provider),
                name="model-selection",
                group="model-setup-interaction",
                exclusive=True,
            )

    def _fill_connection(self, connection: ModelRouteCandidate) -> None:
        provider, _separator, model = connection.provider_id.partition(":")
        if provider in BUILTIN_PROVIDER_IDS:
            self._apply_provider_selection(provider, model)
        else:
            self._apply_provider_selection("custom", model)
            self.query_one("#model-provider-id", Input).value = provider
        self._reasoning_effort = connection.reasoning_effort
        for selector, value in (
            ("#model-base-url", connection.base_url),
            ("#model-context", connection.profile.context_window_tokens),
            ("#model-output", connection.profile.max_output_tokens),
        ):
            self.query_one(selector, Input).value = "" if value is None else str(value)
        self._refresh_provider_fields()

    def _saved_connection(self) -> ModelRouteCandidate | None:
        """The saved connection of the provider the form names now."""

        provider = self._provider
        if provider == "custom":
            provider = self.query_one("#model-provider-id", Input).value.strip().lower()
        return _saved_for(self._connections, provider)

    def action_cancel(self) -> None:
        if not self._busy:
            self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if self._busy:
            return
        if event.button.id == "choose-provider":
            self.run_worker(
                self._choose_provider(),
                name="model-provider-selection",
                group="model-setup-interaction",
                exclusive=True,
            )
            return
        if event.button.id == "model-thinking":
            controller = self.app.controller  # type: ignore[attr-defined]
            controller.set_show_model_thinking(not controller.show_model_thinking())
            self._refresh_provider_fields()
            return
        if event.button.id == "discover-models":
            self.run_worker(
                self._choose_discovered_model(),
                name="model-discovery",
                group="model-setup-interaction",
                exclusive=True,
            )
            return
        if event.button.id in {"save-model", "model-reconnect"}:
            self.run_worker(
                self._save_model(reconnect=event.button.id == "model-reconnect"),
                name="model-configuration",
                group="model-setup-interaction",
                exclusive=True,
            )

    def on_input_changed(self, event: Input.Changed) -> None:
        if (
            event.input.id in {"model-id", "model-provider-id"}
            and self._provider is not None
        ):
            self._refresh_provider_fields()

    async def _save_model(self, *, reconnect: bool = False) -> None:
        if self._provider is None:
            self.query_one("#onboard-error", Label).update("Choose a provider first.")
            return
        selected_provider = self._provider
        provider = selected_provider
        model = self.query_one("#model-id", Input).value.strip() or self._model
        if selected_provider == "custom":
            provider = self.query_one("#model-provider-id", Input).value.strip().lower()
            if not provider or provider in BUILTIN_PROVIDER_IDS:
                self.query_one("#onboard-error", Label).update(
                    "Enter a non-built-in custom provider identifier."
                )
                return
        if model is None or not model:
            self.query_one("#onboard-error", Label).update(
                "Enter or choose a model ID."
            )
            return
        secret_input = self.query_one("#model-secret", Input)
        api_key = (secret_input.value or None) if secret_input.display else None
        subscription_credential: str | None = None
        self._set_busy(True)
        self.query_one("#onboard-error", Label).update("")
        self.query_one("#model-help", Static).update(
            "Validating the credential, model, and required request features…"
        )
        try:
            context_input = self.query_one("#model-context", Input)
            output_input = self.query_one("#model-output", Input)
            context = (
                _optional_int(context_input.value) if context_input.display else None
            )
            output = _optional_int(output_input.value) if output_input.display else None
            if self.app.controller.model_requires_explicit_limits(  # type: ignore[attr-defined]
                provider=provider,
                model=model,
            ) and (
                context is None or output is None
            ):
                (context_input if context is None else output_input).focus()
                raise ValueError(
                    "Daita doesn't know this model's limits. Enter its context "
                    "window and maximum output tokens from the provider's model page."
                )
            base_url_input = self.query_one("#model-base-url", Input)
            base_url = (
                _endpoint(provider, base_url_input.value)
                if base_url_input.display
                else None
            )
            if selected_provider == "custom" and base_url is None:
                raise ValueError("A custom provider requires a base URL.")
            definition = provider_definition(provider)
            if (
                definition is not None
                and definition.authentication is AuthenticationMode.CODEX_SUBSCRIPTION
            ):
                api_key = None
                self._subscription_prompt = None
                if reconnect or self._saved_connection() is None:
                    subscription_credential = await self.app.controller.authenticate_model_subscription(  # type: ignore[attr-defined]
                        provider=provider,
                        on_verification=self._show_subscription_verification,
                        on_progress=self._show_subscription_progress,
                    )
            elif definition is not None and definition.authentication in {
                AuthenticationMode.OFFICIAL_CLIENT,
                AuthenticationMode.LOCAL,
                AuthenticationMode.PLATFORM_IDENTITY,
            }:
                api_key = None
            else:
                if api_key is None and self._saved_connection() is None:
                    raise ValueError("An API key is required for this provider.")
            if (
                definition is not None
                and definition.authentication is AuthenticationMode.LOCAL
                and self._checked_local != (model, base_url)
            ):
                # A typed model has not been through the list, which checks it.
                warning = await self._access_warning(provider, base_url, model)
                self._checked_local = (model, base_url)
                if warning is not None:
                    raise ValueError(
                        f"{warning} To use it anyway, select Validate and save again."
                    )
            await self.app.controller.configure_model(  # type: ignore[attr-defined]
                provider=provider,
                model=model,
                api_key=api_key,
                subscription_credential=subscription_credential,
                base_url=base_url,
                context_window_tokens=context,
                max_output_tokens=output,
                reasoning_effort=self._reasoning_effort,
                profile=self._profile_name(),
                task=self._model_task,
            )
        except Exception as error:
            self.query_one("#model-help", Static).update(
                "Configuration was not saved. Correct the error below and retry."
            )
            self.query_one("#onboard-error", Label).update(
                sanitize_terminal_text(
                    str(error),
                    maximum=512,
                    preserve_lines=False,
                    fallback="Model configuration failed.",
                )
            )
            return
        finally:
            api_key = None
            subscription_credential = None
            secret_input.clear()
            if self.is_mounted:
                self._set_busy(False)
        self.dismiss(True)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.query_one("#choose-provider", Button).disabled = busy
        self.query_one("#discover-models", Button).disabled = busy
        self.query_one("#model-thinking", Button).disabled = busy
        self.query_one("#model-reconnect", Button).disabled = busy
        for field in self.query(Input):
            field.disabled = busy
        save = self.query_one("#save-model", Button)
        save.disabled = busy or self._provider is None
        save.label = "Validating…" if busy else "Validate and save"

    def _refresh_provider_fields(self) -> None:
        provider = self._provider
        custom = provider == "custom"
        definition = None
        if provider is not None and not custom:
            definition = provider_definition(provider)
        model = self.query_one("#model-id", Input).value.strip() or self._model
        requires_limits = bool(
            provider is not None
            and model
            and (custom or reviewed_model_profile(f"{provider}:{model}") is None)
        )
        requires_api_key = custom or (
            definition is not None
            and definition.authentication is AuthenticationMode.API_KEY
        )
        accepts_base_url = custom or (
            definition is not None
            and definition.endpoint
            in {EndpointMode.OPTIONAL_OVERRIDE, EndpointMode.REQUIRED}
        )

        saved = self._saved_connection()
        self.query_one("#model-provider-id", Input).display = custom
        self.query_one("#model-id", Input).display = provider is not None
        secret_input = self.query_one("#model-secret", Input)
        secret_input.display = requires_api_key
        secret_input.placeholder = (
            "API key" if saved is None else "API key (blank keeps the saved one)"
        )
        base_url_input = self.query_one("#model-base-url", Input)
        base_url_input.display = accepts_base_url
        base_url_input.placeholder = (
            "AWS region (for example us-east-1) or endpoint URL"
            if definition is not None and definition.endpoint_template is not None
            else "Base URL"
        )
        self.query_one("#discover-models", Button).display = (
            definition is not None and definition.model_discovery is not None
        )
        profile = self.query_one("#model-profile", Input)
        profile.placeholder = (
            "AWS profile (optional; blank uses the default)"
            if saved is None or saved.secret_reference is None
            else "AWS profile (blank uses the default, not the saved one)"
        )
        profile.display = (
            definition is not None and definition.profile_credential is not None
        )
        thinking = self.query_one("#model-thinking", Button)
        thinking.display = definition is not None and definition.separates_thinking
        if thinking.display:
            # A display preference for every agent on this computer.
            shown = self.app.controller.show_model_thinking()  # type: ignore[attr-defined]
            thinking.label = f"Model thinking: {'shown' if shown else 'hidden'}"
        self.query_one("#model-context", Input).display = requires_limits
        self.query_one("#model-output", Input).display = requires_limits
        saved_subscription = bool(
            definition is not None
            and definition.authentication is AuthenticationMode.CODEX_SUBSCRIPTION
            and saved is not None
        )
        login_status = self.query_one("#model-login-status", Static)
        login_status.display = saved_subscription
        login_status.update(
            "Your saved subscription login will be used for this model."
        )
        self.query_one("#model-reconnect", Button).display = saved_subscription

        choose = self.query_one("#choose-provider", Button)
        choose.label = (
            "Choose provider"
            if provider is None
            else f"Provider · {dict(PROVIDERS).get(provider, provider)}"
        )
        save = self.query_one("#save-model", Button)
        save.display = provider is not None
        save.disabled = self._busy or provider is None

    def _apply_provider_selection(self, provider: str, model: str | None) -> None:
        current_model = self.query_one("#model-id", Input).value.strip() or self._model
        if provider != self._provider:
            for selector in (
                "#model-provider-id",
                "#model-secret",
                "#model-base-url",
                "#model-profile",
                "#model-context",
                "#model-output",
            ):
                self.query_one(selector, Input).clear()
            saved = _saved_for(self._connections, provider)
            if saved is not None and saved.base_url is not None:
                # The saved login works only at the address it was entered for.
                self.query_one("#model-base-url", Input).value = saved.base_url
        elif model != current_model:
            self.query_one("#model-context", Input).clear()
            self.query_one("#model-output", Input).clear()
        self._provider = provider
        self._model = model
        self._reasoning_effort = None
        self.query_one("#model-id", Input).value = model or ""
        self.query_one("#onboard-error", Label).update("")
        self._refresh_provider_fields()

    def _show_subscription_verification(self, prompt: object) -> None:
        verification_url = getattr(prompt, "verification_url", "")
        user_code = getattr(prompt, "user_code", "")
        self._subscription_prompt = (verification_url, user_code)
        self.query_one("#model-help", Static).update(
            sanitize_terminal_text(
                f"Open {verification_url}\nEnter code: {user_code}",
                maximum=512,
                preserve_lines=True,
                fallback="Complete ChatGPT authorization in your browser.",
            )
        )

    def _show_subscription_progress(self, message: str) -> None:
        lines = [message]
        if self._subscription_prompt is not None:
            verification_url, user_code = self._subscription_prompt
            lines.extend((f"Open {verification_url}", f"Enter code: {user_code}"))
        self.query_one("#model-help", Static).update(
            sanitize_terminal_text(
                "\n".join(lines),
                maximum=512,
                preserve_lines=True,
                fallback="Connecting subscription.",
            )
        )

    async def _choose_provider(self) -> None:
        options = tuple(PickerOption(provider, label) for provider, label in PROVIDERS)
        selected = await self.app._await_modal(  # type: ignore[attr-defined]
            SelectionScreen(title="Select a model provider", options=options)
        )
        if selected is None:
            return
        provider = selected[0]
        if isinstance(provider, str):
            await self._choose_model(provider)

    async def _choose_model(self, provider: str) -> None:
        suggestions = MODEL_SUGGESTIONS.get(provider, ())
        model_options = tuple(
            PickerOption(
                item.model_id,
                item.label,
                (
                    item.description
                    if item.recommendation is None
                    else f"{item.recommendation} · {item.description}"
                ),
            )
            for item in suggestions
        )
        if provider == "custom":
            self._apply_provider_selection(provider, None)
            self.query_one("#model-help", Static).update(
                "Enter the custom provider identifier, model ID, base URL, and API key."
            )
            self.query_one("#model-provider-id", Input).focus()
            return
        definition = provider_definition(provider)
        if definition is not None and definition.model_discovery is not None:
            self._apply_provider_selection(provider, None)
            if (
                definition.endpoint is not EndpointMode.REQUIRED
                or self.query_one("#model-base-url", Input).value
            ):
                await self._choose_discovered_model()
                return
            self.query_one("#model-help", Static).update(
                "Enter an AWS region, then choose a model from your account."
            )
            self.query_one("#model-base-url", Input).focus()
            return
        if model_options:
            chosen = await self.app._await_modal(  # type: ignore[attr-defined]
                SelectionScreen(title="Select a model", options=model_options)
            )
            if chosen is None:
                return
            model = chosen[0]
            if not isinstance(model, str):
                return
            self._apply_provider_selection(provider, model)
        else:
            self._apply_provider_selection(provider, None)
        await self._choose_reasoning(provider)

    async def _choose_discovered_model(self) -> None:
        provider = self._provider
        if provider is None:
            return
        base_url = _endpoint(provider, self.query_one("#model-base-url", Input).value)
        error = self.query_one("#onboard-error", Label)
        definition = provider_definition(provider)
        if (
            base_url is None
            and definition is not None
            and definition.endpoint is EndpointMode.REQUIRED
        ):
            error.update("Enter an AWS region first.")
            return
        help_text = self.query_one("#model-help", Static)
        error.update("")
        help_text.update("Listing the available models…")
        self._set_busy(True)
        try:
            rows = await self.app.controller.discover_models(  # type: ignore[attr-defined]
                provider=provider, base_url=base_url, profile=self._profile_name()
            )
        except Exception as failure:
            help_text.update("Type a model ID instead, or fix the error and retry.")
            error.update(
                sanitize_terminal_text(
                    str(failure),
                    maximum=512,
                    preserve_lines=False,
                    fallback="Models could not be listed.",
                )
            )
            return
        finally:
            if self.is_mounted:
                self._set_busy(False)
        if not rows:
            help_text.update("No usable models were listed. Type a model ID instead.")
            return
        by_id = {row.model_id: row for row in rows}
        # A local server reports a model's real limits only once it is loaded.
        local = (
            definition is not None
            and definition.authentication is AuthenticationMode.LOCAL
        )
        chosen = await self.app._await_modal(  # type: ignore[attr-defined]
            SelectionScreen(
                title=f"Select a model ({len(rows)} available)",
                options=tuple(
                    PickerOption(
                        row.model_id,
                        row.name,
                        " · ".join(
                            part
                            for part in (
                                row.vendor,
                                row.model_id,
                                "older model" if row.older else "",
                                "" if local else _limits_label(row.limits_from),
                            )
                            if part
                        ),
                    )
                    for row in rows
                ),
            )
        )
        if chosen is None or chosen[0] not in by_id:
            return
        row = by_id[chosen[0]]
        self._apply_provider_selection(provider, row.model_id)
        self.query_one("#model-base-url", Input).value = base_url or ""
        warning: str | None = None
        if local:
            help_text.update("Loading the model to check its context window…")
            self._set_busy(True)
            try:
                warning = await self._access_warning(provider, base_url, row.model_id)
                self._checked_local = (row.model_id, base_url)
                loaded = await self.app.controller.discover_models(  # type: ignore[attr-defined]
                    provider=provider, base_url=base_url
                )
                row = {item.model_id: item for item in loaded}.get(row.model_id, row)
            except Exception:
                pass  # The limit fields stay for the person to fill in.
            finally:
                if self.is_mounted:
                    self._set_busy(False)
        for selector, value in (
            ("#model-context", row.context_window_tokens),
            ("#model-output", row.max_output_tokens),
        ):
            if value is not None:
                self.query_one(selector, Input).value = str(value)
        await self._choose_reasoning(provider, row.reasoning_efforts)
        if row.limits_from is None:
            note = "enter its context window and output limit from its model page"
            self.query_one("#model-context", Input).focus()
        elif ":" not in row.limits_from:  # A published source, not a reviewed model.
            note = f"limits filled in from {row.limits_from}; check them before saving"
        else:
            note = "limits filled in from Daita's reviewed model"
        help_text.update(
            sanitize_terminal_text(
                f"{row.model_id} · {note}",
                maximum=240,
                preserve_lines=False,
                fallback="model",
            )
        )
        if not local:
            warning = await self._access_warning(provider, base_url, row.model_id)
        if warning is not None and self.is_mounted:
            error.update(
                sanitize_terminal_text(
                    warning, maximum=512, preserve_lines=False, fallback=""
                )
            )

    async def _access_warning(
        self, provider: str, base_url: str | None, model: str
    ) -> str | None:
        try:
            return await self.app.controller.model_access_warning(  # type: ignore[attr-defined]
                provider=provider,
                base_url=base_url,
                model=model,
                profile=self._profile_name(),
            )
        except Exception:
            return None  # Advisory only.

    def _profile_name(self) -> str | None:
        field = self.query_one("#model-profile", Input)
        return (field.value.strip() or None) if field.display else None

    async def _choose_reasoning(
        self, provider: str, levels: tuple[str, ...] | None = None
    ) -> None:
        if levels is None:
            levels = reasoning_efforts(provider, self._model)
        if levels:
            effort = await self.app._await_modal(  # type: ignore[attr-defined]
                SelectionScreen(
                    title="Select a reasoning level",
                    options=_reasoning_options(levels),
                )
            )
            if effort is not None and effort[0] in levels:
                self._reasoning_effort = effort[0]
        reasoning = (
            "" if self._reasoning_effort is None else f" · {self._reasoning_effort}"
        )
        self.query_one("#model-help", Static).update(
            sanitize_terminal_text(
                f"{self._provider}:{self._model or 'enter a model ID'}{reasoning}",
                maximum=240,
                preserve_lines=False,
                fallback="model",
            )
        )


def _limits_label(source: str | None) -> str:
    if source is None:
        return "enter limits"
    if ":" not in source:
        return f"limits from {source}"
    return "reviewed limits"


def _endpoint(provider: str, value: str) -> str | None:
    """Build a required endpoint from a typed region, or keep a typed URL."""

    text = value.strip()
    if not text:
        return None
    definition = provider_definition(provider)
    if (
        definition is not None
        and definition.endpoint_template is not None
        and "://" not in text
    ):
        return definition.endpoint_template.format(region=text.lower())
    return text


class SourceSetupScreen(Screen[bool]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self) -> None:
        super().__init__()
        self._busy = False
        self._form: Any = None
        self._kind: str | None = None
        # A form with a shortcut starts at its paste box until asked for fields.
        self._separate_fields = False
        # What the live source reported after attaching, for the app to show.
        self.connection_notice: tuple[str, bool] = ("", False)
        self._shortcut_note: str | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="onboard", classes="control-panel source-panel"):
            yield Label("Attach a source", id="onboard-title", markup=False)
            yield Select(
                (
                    (source_type.label, source_type.adapter_id)
                    for source_type in self.app.controller.source_types()  # type: ignore[attr-defined]
                ),
                prompt="Source type",
                id="source-type",
            )
            yield Input(placeholder="Display name", id="source-name")
            yield Vertical(id="source-fields")
            yield Label("", id="onboard-error", markup=False)
            yield Button("Attach", id="attach-source", variant="primary")
            yield Footer()

    async def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "source-type":
            kind = None if event.value is Select.NULL else str(event.value)
            await self._show_form(kind)
        else:
            self._refresh_fields()

    def on_checkbox_changed(self, _event: Checkbox.Changed) -> None:
        self._refresh_fields()

    async def _show_form(self, kind: str | None) -> None:
        container = self.query_one("#source-fields", Vertical)
        await container.remove_children()
        self._kind = kind
        self._form = (
            None
            if kind is None
            else self.app.controller.source_form(kind)  # type: ignore[attr-defined]
        )
        self._separate_fields = False
        if self._form is None:
            return
        widgets: list[Widget] = []
        if self._form.shortcut is not None:
            widgets.append(
                Input(placeholder="Paste a connection URL", id="form-shortcut")
            )
            widgets.append(
                Button(
                    "Enter connection fields instead of a URL ›",
                    id="form-enter-fields",
                    classes="section-action",
                )
            )
        widgets.extend(field_widgets(self._form))
        await container.mount_all(widgets)
        self._refresh_fields()

    def _refresh_fields(self) -> None:
        form = self._form
        if form is None:
            return
        container = self.query_one("#source-fields", Vertical)
        pasting = form.shortcut is not None and not self._separate_fields
        if form.shortcut is not None:
            container.query_one("#form-shortcut").display = pasting
            container.query_one("#form-enter-fields").display = pasting
        # Beside the paste box: only what a pasted URL leaves open.
        hidden = (
            frozenset(
                name
                for name, item in form.fields.items()
                if name in form.required or item.kind.value == "secret"
            )
            if pasting
            else frozenset()
        )
        show_fields(container, form, hidden=hidden)

    def action_cancel(self) -> None:
        if not self._busy:
            self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "form-enter-fields":
            self.query_one("#form-shortcut", Input).value = ""
            self._separate_fields = True
            self._refresh_fields()
            shown = [
                item for item in self.query("#source-fields Input") if item.display
            ]
            if shown:
                shown[0].focus()
            return
        if event.button.id == "attach-source" and not self._busy:
            self._busy = True
            event.button.disabled = True
            self._show_source_message("")
            self.run_worker(
                self._attach_source(),
                name="source-attachment",
                group="source-setup-interaction",
            )

    async def _attach_source(self) -> None:
        name = self.query_one("#source-name", Input).value.strip() or None
        attached = False
        try:
            registration = await self._connect(name)
            if registration is None:
                return
            attached = True
            self._show_source_message("Checking the connection…")
            notice, warning = connection_notice(
                await self.app.controller.check_source(registration.id)  # type: ignore[attr-defined]
            )
            if self._shortcut_note:
                notice, warning = f"{notice} {self._shortcut_note}", True
            self.connection_notice = (notice, warning)
        except Exception as error:
            self._show_source_message(
                sanitize_terminal_text(
                    str(error),
                    maximum=512,
                    preserve_lines=False,
                    fallback="Source setup failed.",
                ),
                error=True,
            )
        finally:
            self._busy = False
            if self.is_mounted:
                button = self.query_one("#attach-source", Button)
                button.disabled = False
                button.remove_class("-active")
        if attached:
            self.dismiss(True)

    async def _connect(self, name: str | None) -> Any:
        form, kind = self._form, self._kind
        if form is None or kind is None:
            raise ValueError("Choose a source type")
        container = self.query_one("#source-fields", Vertical)
        entered, secret = read_fields(container, form)
        clear_secret(container, form)
        base: dict[str, object] | None = None
        self._shortcut_note = None
        if form.shortcut is not None and not self._separate_fields:
            pasted = self.query_one("#form-shortcut", Input).value.strip()
            secret = None
            if pasted:
                base, secret = form.shortcut(pasted)
                if form.shortcut_note is not None:
                    self._shortcut_note = form.shortcut_note(pasted)
        settings = form.settings_from(entered, base=base)
        missing = form.missing(settings)
        if missing:
            raise ValueError(
                "Enter " + ", ".join(form.fields[key].title.lower() for key in missing)
            )
        self._show_source_message("Connecting…")
        return await self.app.controller.connect(  # type: ignore[attr-defined]
            kind, settings, secret=secret, name=name, choose=self._choose
        )

    async def _choose(
        self, title: str, result: Any, initial: tuple[str, ...]
    ) -> tuple[str, ...] | None:
        label = self.app.controller.source_type(self._kind).label  # type: ignore[attr-defined]
        selected = await self.app._await_modal(  # type: ignore[attr-defined]
            choice_picker(label, title, result.choices, initial)
        )
        if selected is not None:
            self._show_source_message("Cataloging…")
        return None if selected is None else tuple(str(item) for item in selected)

    def _show_source_message(self, message: str, *, error: bool = False) -> None:
        label = self.query_one("#onboard-error", Label)
        label.set_class(error, "-error")
        label.update(message)


def _optional_int(value: str) -> int | None:
    text = value.strip()
    if not text:
        return None
    return int(text)
