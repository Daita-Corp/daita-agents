"""Collect agent identity, model configuration, and initial source setup."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import Button, Footer, Input, Label, Select, Static

from ... import HttpAuth
from ...llm.discovery import MODELS_DEV_SOURCE
from ...llm.profiles import reviewed_model_profile
from ...llm.provider_definitions import (
    AuthenticationMode,
    EndpointMode,
    provider_definition,
    reasoning_efforts,
)
from ..commands import parse_postgresql_connection_url
from ..models import (
    BUILTIN_PROVIDER_IDS,
    MODEL_SUGGESTIONS,
    POSTGRESQL_CONNECTION_URL_ERROR,
    PROVIDERS,
    SSL_MODES,
    PickerOption,
)
from ..projection import connection_notice
from ..sanitization import sanitize_terminal_text
from .selection import SelectionScreen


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


class ModelSetupScreen(Screen[bool]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, *, initial_help: str | None = None) -> None:
        super().__init__()
        self._initial_help = initial_help or "Choose a provider, then a model."
        self._provider: str | None = None
        self._model: str | None = None
        self._reasoning_effort: str | None = None
        self._subscription_prompt: tuple[str, str] | None = None
        self._busy = False

    def compose(self) -> ComposeResult:
        with Vertical(id="onboard", classes="control-panel"):
            yield Label("Configure a model", id="onboard-title", markup=False)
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
            yield Button("Choose from account", id="discover-models")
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
        if event.input.id == "model-id" and self._provider is not None:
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
                if reconnect or not self.app.controller.has_saved_model_login(provider=provider):  # type: ignore[attr-defined]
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
                if api_key is None:
                    raise ValueError("An API key is required for this provider.")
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

        self.query_one("#model-provider-id", Input).display = custom
        self.query_one("#model-id", Input).display = provider is not None
        self.query_one("#model-secret", Input).display = requires_api_key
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
        self.query_one("#model-profile", Input).display = (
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
            and self.app.controller.has_saved_model_login(provider=provider)  # type: ignore[attr-defined]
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
        if not isinstance(provider, str):
            return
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
        if base_url is None:
            error.update("Enter an AWS region first.")
            return
        help_text = self.query_one("#model-help", Static)
        error.update("")
        help_text.update("Listing the models this account can use…")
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
                                _limits_label(row.limits_from),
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
        self.query_one("#model-base-url", Input).value = base_url
        for selector, value in (
            ("#model-context", row.context_window_tokens),
            ("#model-output", row.max_output_tokens),
        ):
            if value is not None:
                self.query_one(selector, Input).value = str(value)
        await self._choose_reasoning(provider)
        if row.limits_from is None:
            note = "enter its context window and output limit from its Bedrock page"
            self.query_one("#model-context", Input).focus()
        elif row.limits_from == MODELS_DEV_SOURCE:
            note = "limits filled in from models.dev; check them before saving"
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
        try:
            warning = await self.app.controller.model_access_warning(  # type: ignore[attr-defined]
                provider=provider,
                base_url=base_url,
                model=row.model_id,
                profile=self._profile_name(),
            )
        except Exception:
            warning = None  # Advisory only.
        if warning is not None and self.is_mounted:
            error.update(
                sanitize_terminal_text(
                    warning, maximum=512, preserve_lines=False, fallback=""
                )
            )

    def _profile_name(self) -> str | None:
        field = self.query_one("#model-profile", Input)
        return (field.value.strip() or None) if field.display else None

    async def _choose_reasoning(self, provider: str) -> None:
        levels = reasoning_efforts(provider, self._model)
        if levels:
            effort = await self.app._await_modal(  # type: ignore[attr-defined]
                SelectionScreen(
                    title="Select a reasoning level",
                    options=(
                        PickerOption(
                            "default", "Provider default", "The provider chooses"
                        ),
                        *(PickerOption(level, level) for level in levels),
                    ),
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
    if source == MODELS_DEV_SOURCE:
        return "limits from models.dev"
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
        # What the live source reported after attaching, for the app to show.
        self.connection_notice: tuple[str, bool] = ("", False)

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
            yield Input(placeholder="API base URL (https://…)", id="http-url")
            yield Input(placeholder="Path or PostgreSQL URL", id="source-path")
            yield Select(
                (
                    ("No key", HttpAuth.NONE.value),
                    ("Bearer token", HttpAuth.BEARER.value),
                    ("Key in a header", HttpAuth.HEADER.value),
                    ("Key in a query parameter", HttpAuth.QUERY.value),
                ),
                value=HttpAuth.NONE.value,
                allow_blank=False,
                id="http-auth",
            )
            yield Input(
                placeholder="Header or query parameter name, e.g. X-Api-Key",
                id="http-auth-name",
            )
            yield Input(placeholder="API key", id="http-key", password=True)
            yield Input(
                placeholder="Paths that may take a POST, comma-separated (optional)",
                id="http-post-paths",
            )
            yield Input(
                placeholder="Other hosts it links files on, comma-separated (optional)",
                id="http-download-hosts",
            )
            yield Input(placeholder="Schemas (comma-separated)", id="pg-schemas")
            yield Button(
                "Enter connection fields instead of a URL ›",
                id="pg-fields",
                classes="section-action",
            )
            yield Input(placeholder="Host", id="pg-host")
            yield Input(placeholder="Port", id="pg-port")
            yield Input(placeholder="Database", id="pg-database")
            yield Input(placeholder="Username", id="pg-username")
            yield Input(placeholder="Password", id="pg-password", password=True)
            yield Select(
                ((mode, mode) for mode in sorted(SSL_MODES)),
                prompt="SSL mode",
                id="pg-ssl",
            )
            yield Label("", id="onboard-error", markup=False)
            yield Button("Attach", id="attach-source", variant="primary")
            yield Footer()

    # Shown by type; PostgreSQL's separate fields only after asking for them.
    _PATH_PLACEHOLDERS = {
        "sqlite": "Path to a .sqlite or .db file",
        "folder": "Folder path",
        "postgresql": "postgresql://user:password@host:5432/database",
        "http": "Folder to save responses in",
    }
    _HTTP_FIELD_IDS = (
        "http-url",
        "http-auth",
        "http-post-paths",
        "http-download-hosts",
    )
    _FIELD_IDS = ("pg-host", "pg-port", "pg-database", "pg-username", "pg-password")

    def on_mount(self) -> None:
        self._show_fields_for(None, separate_fields=False)

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "source-type":
            value = None if event.value is Select.NULL else str(event.value)
            self._show_fields_for(value, separate_fields=False)
        elif event.select.id == "http-auth":
            self._show_http_auth_fields()

    def _show_http_auth_fields(self) -> None:
        http = self.query_one("#source-type", Select).value == "http"
        auth = self.query_one("#http-auth", Select).value
        self.query_one("#http-key").display = http and auth != HttpAuth.NONE.value
        self.query_one("#http-auth-name").display = http and auth in {
            HttpAuth.HEADER.value,
            HttpAuth.QUERY.value,
        }

    def _show_fields_for(self, kind: str | None, *, separate_fields: bool) -> None:
        postgresql = kind == "postgresql"
        path = self.query_one("#source-path", Input)
        path.placeholder = self._PATH_PLACEHOLDERS.get(
            kind or "", "Path or PostgreSQL URL"
        )
        path.display = not separate_fields
        self.query_one("#pg-schemas").display = postgresql
        self.query_one("#pg-ssl").display = postgresql
        self.query_one("#pg-fields").display = postgresql and not separate_fields
        for field_id in self._FIELD_IDS:
            self.query_one(f"#{field_id}").display = separate_fields
        for field_id in self._HTTP_FIELD_IDS:
            self.query_one(f"#{field_id}").display = kind == "http"
        self._show_http_auth_fields()

    def action_cancel(self) -> None:
        if not self._busy:
            self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "pg-fields":
            self.query_one("#source-path", Input).value = ""
            self._show_fields_for("postgresql", separate_fields=True)
            self.query_one("#pg-host", Input).focus()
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
        kind = self.query_one("#source-type", Select).value
        name = self.query_one("#source-name", Input).value.strip() or None
        path_value = self.query_one("#source-path", Input).value.strip()
        registration = None
        attached = False
        try:
            if kind == "sqlite":
                if not path_value:
                    raise ValueError("SQLite requires a path")
                registration = await self.app.controller.attach_sqlite(  # type: ignore[attr-defined]
                    Path(path_value).expanduser(),
                    name=name,
                )
            elif kind == "postgresql":
                registration = await self._attach_postgresql(name, path_value)
            elif kind == "folder":
                if not path_value:
                    raise ValueError("A folder requires a path")
                registration = await self.app.controller.attach_folder(  # type: ignore[attr-defined]
                    Path(path_value).expanduser(),
                    name=name,
                )
            elif kind == "http":
                registration = await self._attach_http(name, path_value)
            else:
                raise ValueError("Choose a source type")
            if registration is None:
                return
            attached = True
            self._show_source_message("Checking the connection…")
            self.connection_notice = connection_notice(
                await self.app.controller.check_source(registration.id)  # type: ignore[attr-defined]
            )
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

    def _show_source_message(self, message: str, *, error: bool = False) -> None:
        label = self.query_one("#onboard-error", Label)
        label.set_class(error, "-error")
        label.update(message)

    async def _attach_http(self, name: str | None, path_value: str) -> Any:
        url = self.query_one("#http-url", Input).value.strip()
        if not url:
            raise ValueError("An HTTP API requires its base URL")
        if not path_value:
            raise ValueError("Choose a folder to save the API's responses in")
        auth = HttpAuth(str(self.query_one("#http-auth", Select).value))
        auth_name = self.query_one("#http-auth-name", Input).value.strip() or None
        key = self.query_one("#http-key", Input)
        api_key = key.value
        key.value = ""
        self._show_source_message("Attaching the API…")
        return await self.app.controller.attach_http(  # type: ignore[attr-defined]
            url=url,
            folder=Path(path_value).expanduser(),
            name=name,
            auth=auth,
            auth_name=(
                auth_name if auth in {HttpAuth.HEADER, HttpAuth.QUERY} else None
            ),
            api_key=api_key or None,
            post_paths=_comma_list(self.query_one("#http-post-paths", Input).value),
            download_hosts=_comma_list(
                self.query_one("#http-download-hosts", Input).value
            ),
        )

    async def _attach_postgresql(self, name: str | None, path_value: str) -> Any:
        controller = self.app.controller  # type: ignore[attr-defined]
        if path_value:
            try:
                host, port, database, username, password, ssl_mode = (
                    parse_postgresql_connection_url(path_value)
                )
            except ValueError as error:
                raise ValueError(POSTGRESQL_CONNECTION_URL_ERROR) from error
            selected_ssl_mode = self.query_one("#pg-ssl", Select).value
            if selected_ssl_mode is not Select.NULL:
                ssl_mode = str(selected_ssl_mode)
        else:
            host = self.query_one("#pg-host", Input).value.strip()
            database = self.query_one("#pg-database", Input).value.strip()
            username = self.query_one("#pg-username", Input).value.strip()
            password = self.query_one("#pg-password", Input).value
            ssl_mode = str(self.query_one("#pg-ssl", Select).value or "require")
            try:
                port = int(self.query_one("#pg-port", Input).value or "5432")
            except ValueError as error:
                raise ValueError("Port must be an integer") from error
        if not all((host, database, username, password)):
            raise ValueError(
                "PostgreSQL requires host, database, username, and password"
            )
        credential = await controller.store_postgresql_password(password)
        entered_schemas = tuple(
            item.strip()
            for item in self.query_one("#pg-schemas", Input).value.split(",")
            if item.strip()
        ) or ("public",)
        registration = None
        try:
            self._show_source_message("Testing connection and inspecting schemas…")
            probe = await controller.probe_postgresql(
                host=host,
                database=database,
                username=username,
                credential=credential,
                port=port,
                ssl_mode=ssl_mode,
            )
            if not probe.schemas:
                raise ValueError(
                    "Connection succeeded, but no non-system schemas are visible."
                )
            available = {item.name for item in probe.schemas}
            table_schemas = tuple(
                item.name for item in probe.schemas if item.has_base_tables
            )
            entered_visible = tuple(
                schema for schema in entered_schemas if schema in available
            )
            initial = (
                table_schemas
                if entered_schemas == ("public",) and table_schemas
                else entered_visible or table_schemas
            )
            selected = await self.app._await_modal(  # type: ignore[attr-defined]
                SelectionScreen(
                    title="Select PostgreSQL schemas",
                    options=tuple(
                        PickerOption(
                            item.name,
                            item.name,
                            "contains tables" if item.has_base_tables else "empty",
                        )
                        for item in probe.schemas
                    ),
                    multi=True,
                    initial_selected=initial,
                )
            )
            if selected is None:
                return None
            schemas = tuple(str(item) for item in selected)
            self.query_one("#pg-schemas", Input).value = ", ".join(schemas)
            self._show_source_message("Cataloging selected schemas…")
            registration = await controller.attach_postgresql(
                host=host,
                database=database,
                username=username,
                credential=credential,
                schemas=schemas,
                port=port,
                ssl_mode=ssl_mode,
                name=name,
            )
            return registration
        finally:
            if registration is None:
                await controller.delete_postgresql_password(credential)


def _comma_list(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _optional_int(value: str) -> int | None:
    text = value.strip()
    if not text:
        return None
    return int(text)
