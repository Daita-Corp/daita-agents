"""Parse slash commands, completions, source overrides, and editor documents."""

from __future__ import annotations

from typing import Any, cast

from daita import SourceTypeRegistry

from .models import (
    UserInputError,
    source_type_label,
)
from .sanitization import safe_display

SKILL_DESCRIPTION_PLACEHOLDER = "Describe when the agent should use this skill."
SKILL_INSTRUCTIONS_PLACEHOLDER = "Write the reusable procedure here."

# Advertised commands in menu order, grouped by what the user is doing.
# Each group's commands stay together so the popup can label the group once.
COMMAND_GROUPS = (
    (
        "Answer",
        (
            ("/save", "/save", "Save the latest answer as a document"),
            (
                "/schedule ",
                "/schedule [when]",
                "Run the latest question again on a schedule",
            ),
        ),
    ),
    (
        "Data",
        (
            (
                "/sources",
                "/sources",
                "Connect databases and folders; browse what is in them",
            ),
            ("/files ", "/files <question>", "Ask using only local files"),
            ("/workspace", "/workspace", "Show which local folder Daita can read"),
            ("/mcp", "/mcp", "Connect external tools (MCP servers)"),
        ),
    ),
    (
        "Work",
        (
            ("/work", "/work", "See scheduled, running, waiting and finished work"),
            ("/routines", "/routines", "View, pause and run your routines"),
            (
                "/routines create ",
                "/routines create <instruction>",
                "Describe a new routine in plain words",
            ),
            (
                "/routines update ",
                "/routines update <routine-id> <instruction>",
                "Change one routine's instruction",
            ),
            ("/jobs", "/jobs", "Multi-step background jobs"),
            ("/artifacts", "/artifacts", "Files Daita created: preview, save, delete"),
        ),
    ),
    (
        "Learn",
        (
            (
                "/learn ",
                "/learn [material]",
                "Teach a fact, preference or procedure; alone, remember what "
                "worked in the latest answer",
            ),
            (
                "/memory",
                "/memory",
                "What Daita remembers, including duplicate, stale, conflicting, and "
                "superseded definitions",
            ),
            ("/user", "/user", "Your profile and preferences"),
            ("/skills", "/skills", "List reusable procedures"),
            ("/skills create", "/skills create", "Write a new skill"),
            ("/skills use ", "/skills use <name> [request]", "Run a skill by name"),
        ),
    ),
    (
        "Session",
        (
            ("/new", "/new", "Start a new conversation"),
            ("/resume ", "/resume <id>", "Return to an earlier conversation"),
            ("/conversation", "/conversation", "Show this conversation's ID"),
            (
                "/conversation clear",
                "/conversation clear",
                "Delete all conversation history",
            ),
            ("/help", "/help", "Keys and commands"),
            ("/exit", "/exit", "Quit Daita"),
        ),
    ),
    (
        "Agent",
        (
            ("/model", "/model", "Choose the AI model"),
            ("/settings", "/settings", "Agent and model settings"),
            ("/status", "/status", "Agent, sources and host status"),
            ("/agent delete", "/agent delete", "Permanently delete this agent"),
        ),
    ),
)
SLASH_COMMAND_COMPLETIONS = tuple(
    command for _group, commands in COMMAND_GROUPS for command in commands
)
_COMMAND_GROUP_BY_DISPLAY = {
    display: group
    for group, commands in COMMAND_GROUPS
    for _insertion, display, _description in commands
}
# Answer actions offered under each completed answer, in display order.
NEXT_STEPS = (
    ("/save", "Save as document"),
    ("/schedule", "Run on a schedule"),
    ("/learn", "Teach this"),
)


def completion_group(display: str) -> str:
    """Name the menu group of one completion row."""

    if display.startswith("@"):
        return "Source"
    return _COMMAND_GROUP_BY_DISPLAY.get(display, "Skill")


UNADVERTISED_SOURCE_COMMANDS = frozenset(
    {
        "/catalog",
        "/source",
        "/source add",
        "/source edit",
        "/source refresh <source-id>",
        "/source detach <source>",
        "/source permissions",
    }
)
BUILTIN_SLASH_COMMAND_ROOTS = frozenset(
    display.split(maxsplit=1)[0]
    for _insertion, display, _description in SLASH_COMMAND_COMPLETIONS
) | frozenset(command.split(maxsplit=1)[0] for command in UNADVERTISED_SOURCE_COMMANDS)
BUILTIN_SLASH_COMMANDS = BUILTIN_SLASH_COMMAND_ROOTS


class LearningInvocation(str):
    """Process-local marker for the explicit /learn control-plane action."""


def slash_completion_maps(
    skill_completions: tuple[tuple[str, str], ...] = (),
) -> tuple[dict[str, str], dict[str, str]]:
    display = {
        insertion: shown for insertion, shown, _description in SLASH_COMMAND_COMPLETIONS
    }
    descriptions = {
        insertion: description
        for insertion, _shown, description in SLASH_COMMAND_COMPLETIONS
    }
    for name, description in skill_completions:
        command = f"/{name}"
        if command in BUILTIN_SLASH_COMMAND_ROOTS:
            continue
        insertion = f"{command} "
        display[insertion] = command
        descriptions[insertion] = description
    return display, descriptions


def matching_completions(
    prefix: str,
    *,
    skill_completions: tuple[tuple[str, str], ...] = (),
    source_completions: tuple[tuple[str, str, str], ...] = (),
) -> tuple[tuple[str, str, str], ...]:
    display, descriptions = slash_completion_maps(skill_completions)
    matches: list[tuple[str, str, str]] = []
    for insertion, shown in display.items():
        if insertion.startswith(prefix) or shown.startswith(prefix):
            matches.append((insertion, shown, descriptions[insertion]))
    for insertion, shown, description in source_completions:
        if insertion.startswith(prefix) or shown.startswith(prefix):
            matches.append((insertion, shown, description))
    return tuple(matches)


def learning_invocation_message(message: str) -> str | None:
    parts = message.split(maxsplit=1)
    if not parts or parts[0] != "/learn":
        return None
    if len(parts) == 1 or not parts[1].strip():
        raise ValueError("usage: /learn <material>")
    # The explicit-learning run supplies the routing instructions.
    return LearningInvocation("/learn " + parts[1].strip())


def quoted_source_override(selector: str) -> str:
    escaped = selector.replace("\\", "\\\\").replace('"', '\\"')
    return f'@"{escaped}"'


def source_override_completions(
    sources: tuple[Any, ...],
    source_types: tuple[Any, ...],
) -> tuple[tuple[str, str, str], ...]:
    active_sources = tuple(source for source in sources if source.active)
    folded_name_counts: dict[str, int] = {}
    for source in active_sources:
        folded = source.display_name.casefold()
        folded_name_counts[folded] = folded_name_counts.get(folded, 0) + 1

    completions: list[tuple[str, str, str]] = []
    for source in active_sources:
        display_name = safe_display(
            source.display_name,
            fallback="source",
            maximum=512,
        )
        use_display_name = (
            display_name == source.display_name
            and len(source.display_name.encode("utf-8")) <= 1_024
            and folded_name_counts[source.display_name.casefold()] == 1
        )
        selector = source.display_name if use_display_name else source.id
        adapter_id = getattr(source, "adapter_id", "source")
        source_type = source_type_label(source_types, adapter_id)
        description = f"Ask one question using {source_type}"
        if not use_display_name:
            description += f" · {source.id[-8:]}"
        completions.append(
            (
                quoted_source_override(selector) + " ",
                f"@{display_name}",
                description,
            )
        )
    return tuple(completions)


def parse_source_override(message: str) -> tuple[str, str] | None:
    if not message.startswith("@"):
        return None
    if len(message) == 1 or message[1].isspace():
        raise UserInputError("Choose a source after @, then enter a question.")

    if not message.startswith('@"'):
        selector_end = 1
        while selector_end < len(message) and not message[selector_end].isspace():
            selector_end += 1
        selector = message[1:selector_end]
        question = message[selector_end:].strip()
        return selector, question

    selector_characters: list[str] = []
    position = 2
    while position < len(message):
        character = message[position]
        if character == '"':
            position += 1
            if position < len(message) and not message[position].isspace():
                raise UserInputError("Put a space after the quoted @ source name.")
            return "".join(selector_characters), message[position:].strip()
        if character == "\\" and position + 1 < len(message):
            escaped = message[position + 1]
            if escaped in {'"', "\\"}:
                selector_characters.append(escaped)
                position += 2
                continue
        selector_characters.append(character)
        position += 1
    raise UserInputError("Close the quoted @ source name before entering a question.")


def parse_postgresql_connection_url(
    value: str,
) -> tuple[str, int, str, str, str | None, str]:
    """The PostgreSQL form's URL shortcut, in the order the setup screen reads."""

    form = SourceTypeRegistry().require("postgresql").connect
    if form is None or form.shortcut is None:
        raise ValueError("PostgreSQL connection URLs are not supported")
    settings, password = form.shortcut(value)
    return (
        cast(str, settings["host"]),
        cast(int, settings["port"]),
        cast(str, settings["database"]),
        cast(str, settings["username"]),
        password,
        cast(str, settings["ssl_mode"]),
    )


def render_skill_editor_document(name: str, description: str, instructions: str) -> str:
    return f"# {name}\n\n{description}\n\n## Instructions\n\n{instructions}\n"


def parse_skill_editor_document(name: str, text: str) -> tuple[str, str]:
    prefix = f"# {name}\n\n"
    marker = "\n\n## Instructions\n\n"
    if not text.startswith(prefix) or not text.endswith("\n"):
        raise ValueError(
            "edited skill must keep the exact '# <name>' header and final newline"
        )
    rest = text[len(prefix) :]
    split_at = rest.find(marker)
    if split_at < 0:
        raise ValueError("edited skill must keep the '## Instructions' section")
    description = rest[:split_at].strip()
    instructions = rest[split_at + len(marker) :].strip()
    if not description or not instructions:
        raise ValueError("skill description and instructions must be non-empty")
    return description, instructions
