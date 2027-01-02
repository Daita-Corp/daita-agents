"""Read data for another program: ``daita tables``, ``describe`` and ``query``.

The program is usually an AI agent in another harness, which runs these many
times, so this module loads only the standard library until something goes wrong.
The host does the work; this sends one request and prints the answer.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from . import __version__
from .tui.sanitization import sanitize_terminal_text

COMMANDS = frozenset({"tables", "describe", "query"})
_VALUE_OPTIONS = frozenset(
    {"--root", "--workspace", "--workspace-sensitivity", "--agent"}
)
# What a refusal calls the tools behind these commands.
_TOOL_COMMANDS = {
    "catalog_search": "daita tables",
    "catalog_describe": "daita describe",
    "data_query": "daita query",
}


class _CommandError(Exception):
    """What went wrong, in words for the program that ran the command."""


def handles(argv: Sequence[str] | None) -> bool:
    """Whether the command line asks for one of these commands."""

    words = iter(sys.argv[1:] if argv is None else argv)
    for word in words:
        if word in _VALUE_OPTIONS:
            next(words, None)
        elif not word.startswith("-"):
            return word in COMMANDS
    return False


def add_commands(commands: Any) -> None:
    """Add these commands to a parser's subcommands."""

    tables = commands.add_parser(
        "tables",
        help="find tables in the attached data sources",
        description="Find tables by words in their names or columns. Without words, "
        "list every table.",
    )
    tables.add_argument("words", nargs="*", metavar="WORD")
    describe = commands.add_parser(
        "describe",
        help="show the columns, keys and links of tables",
        description="Show the columns, keys, links and look-alikes of tables.",
    )
    describe.add_argument("source", metavar="SOURCE")
    describe.add_argument("names", nargs="+", metavar="TABLE")
    query = commands.add_parser(
        "query",
        help="run read-only SQL from standard input",
        description="Run read-only SQL from standard input. Several statements "
        "separated by semicolons each get their own result of at most 100 rows. "
        "SOURCE scratchpad holds the tables this folder saved with --save, for "
        "joining them in DuckDB SQL; SELECT * FROM scratch_tables lists them.",
    )
    query.add_argument("source", metavar="SOURCE")
    keep = query.add_mutually_exclusive_group()
    keep.add_argument(
        "--save",
        metavar="TABLE",
        help="keep every row of one statement as a scratchpad table, replacing one "
        "of the same name",
    )
    keep.add_argument(
        "--csv",
        metavar="FILE",
        help="save every row of one statement to FILE, replacing it if it exists",
    )
    for command in (tables, describe, query):
        command.add_argument("--json", action="store_true", dest="as_json")
        # Left out when absent, so it cannot hide an --agent before the command.
        command.add_argument(
            "--agent",
            default=argparse.SUPPRESS,
            help="the Daita agent to use; needed only when there are several",
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="daita")
    parser.add_argument("--root")
    parser.add_argument("--agent")
    add_commands(parser.add_subparsers(dest="command", required=True))
    return run(parser.parse_args(argv))


def run(args: argparse.Namespace) -> int:
    """Run one parsed command; 0 is done, 1 refused or failed, 2 wrong usage."""

    try:
        body = _request_body(args)
        if body is None:
            return 2
        answer = _ask(args.root, args.command, body)
        csv = answer.pop("csv", None)
        if csv is not None:
            with open(args.csv, "w", encoding="utf-8", newline="") as file:
                file.write(csv)
    except KeyboardInterrupt:
        return 130
    except (_CommandError, OSError) as error:
        print(f"daita: {_line(str(error))}", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(answer))
    else:
        for result in answer["results"]:
            output = result["output"]
            if result["is_error"]:
                _print_refusal(output)
            elif csv is not None:
                print(f"Saved the result to {_line(args.csv)}.")
            else:
                _PRINTERS[args.command](output["data"])
    return 1 if any(item["is_error"] for item in answer["results"]) else 0


def _request_body(args: argparse.Namespace) -> dict[str, object] | None:
    body: dict[str, object] = {"cwd": os.getcwd()}
    if args.agent is not None:
        body["agent"] = args.agent
    if args.command == "tables":
        return {**body, "query": " ".join(args.words).strip() or "*"}
    if args.command == "describe":
        return {**body, "source": args.source, "names": args.names}
    sql = "" if sys.stdin.isatty() else sys.stdin.read()
    if not sql.strip():
        print("daita: send the SQL on standard input", file=sys.stderr)
        return None
    body = {**body, "source": args.source, "sql": sql}
    if args.csv is not None:
        body["csv"] = True
    if args.save is not None:
        body["save_as"] = args.save
    return body


class _HostConnection(http.client.HTTPConnection):
    def __init__(self, path: str) -> None:
        super().__init__("daita-host")
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(self._path)


def _ask(root: object, command: str, body: Mapping[str, object]) -> dict[str, Any]:
    """Send the command to the host, starting or updating the host if needed."""

    home = os.path.abspath(
        os.path.expanduser("~/.daita") if root is None else os.fspath(root)  # type: ignore[call-overload]
    )
    if not os.path.isdir(home):
        raise _CommandError(
            "Daita is not set up yet. The user can set it up by running daita."
        )
    path = os.path.join(home, "run", "tool.sock")
    answer = _send(path, command, body)
    if answer is None:
        from .host.paths import host_paths
        from .host.supervise import HostStartError, ensure_host

        try:
            ensure_host(host_paths(home))
        except (HostStartError, TimeoutError, ValueError) as error:
            raise _CommandError(str(error)) from None
        answer = _send(path, command, body)
    if answer is None:
        raise _CommandError(f"the Daita host does not answer on {path}")
    return answer


def _send(path: str, command: str, body: Mapping[str, object]) -> dict[str, Any] | None:
    """One request; None when no host of this version answers."""

    connection = _HostConnection(path)
    try:
        try:
            connection.connect()
        except (FileNotFoundError, ConnectionRefusedError):
            return None
        except PermissionError:
            raise _CommandError(
                f"this program may not use {path}. A sandbox must allow that socket."
            ) from None
        connection.request(
            "POST",
            f"/v1/{command}",
            json.dumps(body).encode("utf-8"),
            {"X-Daita-Version": __version__},
        )
        response = connection.getresponse()
        answer: dict[str, Any] = json.loads(response.read())
    except (http.client.HTTPException, ConnectionError, ValueError):
        raise _CommandError("the Daita host stopped before it answered") from None
    finally:
        connection.close()
    if response.status < 400:
        return answer
    error = answer["error"]
    if error["code"] == "version_mismatch":
        return None
    raise _CommandError(str(error["message"]))


def _line(value: object) -> str:
    """One value on one line; the data it comes from is not trusted."""

    if value is None:
        return "NULL"
    if isinstance(value, Mapping) and set(value) == {"type", "value"}:
        value = value["value"]  # an exact decimal
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    escaped = text.replace("\r\n", "\\n").replace("\n", "\\n").replace("\t", "\\t")
    return sanitize_terminal_text(
        escaped, maximum=None, preserve_lines=False, fallback=""
    )


def _row_count(value: object) -> str:
    return f"~{value:,} rows" if isinstance(value, int) else ""


def _print_refusal(output: Mapping[str, Any]) -> None:
    error = output.get("error") or {}
    details = error.get("details") or {}
    print("refused:", _command_names(error.get("message")))
    for issue in details.get("issues") or ():
        facts = issue.get("details")
        print(
            " -",
            _command_names(issue.get("message")),
            *([_line(json.dumps(facts, ensure_ascii=False))] if facts else []),
        )
    hint = (details.get("recovery") or {}).get("constraint")
    if hint:
        print(_command_names(hint))


def _command_names(text: object) -> str:
    line = _line(text)
    for tool, command in _TOOL_COMMANDS.items():
        line = line.replace(tool, command)
    return line


def _print_tables(data: Mapping[str, Any]) -> None:
    for hit in data["hits"]:
        facts = (
            hit.get("source"),
            hit["name"],
            _row_count(hit.get("row_estimate")),
            hit.get("columns"),
            hit.get("comment"),
        )
        print(" | ".join(_line(fact) for fact in facts if fact))
        if hit.get("look_alikes"):
            print("  look-alikes:", ", ".join(map(_line, hit["look_alikes"])))
            _print_standing(hit)
    if not data["hits"]:
        print("No table matches. Without words, daita tables lists every table.")
    if data.get("truncated"):
        print("(more tables match; use more specific words)")
    for source in data.get("live_unavailable_sources") or ():
        print(f"({_line(source)} could not be reached; its tables may be out of date)")


def _print_standing(data: Mapping[str, Any]) -> None:
    """Which of several similar tables this one looks like, and why."""

    evidence = "; ".join(map(_line, data.get("evidence") or ()))
    print(f"  this one: {_line(data.get('status'))}" + (evidence and f" ({evidence})"))


def _print_description(data: Mapping[str, Any]) -> None:
    if "columns" not in data:
        _print_listing(data)
        return
    count = _row_count(data.get("row_estimate"))
    print(
        _line(data["name"]),
        f"({_line(data.get('kind'))}{count and ', ' + count})",
        *([f"-- {_line(data['comment'])}"] if data.get("comment") else []),
    )
    for column in data["columns"]:
        print(
            f"  {_line(column['name'])} {_line(column['type'])}"
            + ("" if column.get("nullable") else " not null")
            + (f" -- {_line(column['comment'])}" if column.get("comment") else "")
        )
    for sheet in data.get("sheets") or ():
        columns = ", ".join(
            f"{_line(column['name'])} {_line(column['type'])}"
            for column in sheet["columns"]
        )
        print(
            f"  sheet {_line(sheet['path_pattern'])} ({sheet['rows']} rows): {columns}"
        )
    if data.get("columns_truncated"):
        print("  (more columns not shown)")
    if data.get("primary_key"):
        print("  primary key:", ", ".join(map(_line, data["primary_key"])))
    for unique in data.get("unique_keys") or ():
        print("  unique:", ", ".join(map(_line, unique)))
    if data.get("partitions"):
        print(f"  partitions: {data['partitions']}")
    for link in data.get("relationships") or ():
        left = ", ".join(_line(pair[0]) for pair in link["columns"])
        right = ", ".join(_line(pair[1]) for pair in link["columns"])
        start = _table_name(link["from"], link.get("from_source"), data)
        end = _table_name(link["to"], link.get("to_source"), data)
        print(f"  link: {start}({left}) -> {end}({right})")
    for link in data.get("link_candidates") or ():
        end = _table_name(link["to"], link.get("to_source"), data)
        print(
            f"  possible link, not confirmed: {_line(link['column'])} -> "
            f"{end}({_line(link['to_column'])})"
        )
    if data.get("look_alikes"):
        others = (
            f"{_line(item['name'])} ({_line(item['status'])})"
            for item in data["look_alikes"]
        )
        print("  look-alikes:", ", ".join(others))
        _print_standing(data)
    _print_meanings(data)
    for notice in (data.get("changed"), data.get("note")):
        if notice:
            print("  note:", _command_names(notice))


def _table_name(name: object, source: object, data: Mapping[str, Any]) -> str:
    """A table's name, with its source when that is not the described one."""

    other = source is not None and source != data.get("source")
    return f"{_line(source)} {_line(name)}" if other else _line(name)


def _print_listing(data: Mapping[str, Any]) -> None:
    """A name that stands for several tables, such as a schema."""

    print(f"{_line(data['name'])} ({_line(data.get('kind'))})")
    for table in data.get("tables") or ():
        print(" ", _line(table["name"]), _row_count(table.get("row_estimate")))
    total = data.get("total_tables") or 0
    if total > len(data.get("tables") or ()):
        print(f"  ({total} in all; the rest are not shown)")


def _print_meanings(data: Mapping[str, Any]) -> None:
    """What the user told Daita this table means."""

    for item in data.get("meanings") or ():
        # Name the tables only when the note is about more than this one.
        several = len(item["tables"]) > 1
        about = ", ".join(
            (
                f"{_line(field['table'])}.{_line(field['name'])}"
                if several
                else _line(field["name"])
            )
            for field in item["fields"]
        ) or (", ".join(map(_line, item["tables"])) if several else "")
        kind = _line(item["kind"]).replace("_", " ")
        print(
            f"  the user's note, {kind}{about and f' ({about})'}: "
            f"{_line(item['statement'])}"
        )
    if data.get("meanings_not_shown"):
        print(
            f"  {data['meanings_not_shown']} saved notes on this table are not shown: "
            "out of date, in conflict or not to be shared. The user can review them "
            "in Daita."
        )
    if data.get("meanings_unavailable"):
        print("  the user's saved notes on this table could not be read")


def _print_rows(data: Mapping[str, Any]) -> None:
    saved = data.get("saved")
    if saved:
        columns = ", ".join(
            f"{_line(column['name'])} {_line(column['type'])}"
            for column in saved["columns"]
        )
        print(
            f"Saved {saved['rows']} rows as {_line(saved['table'])} in this folder's "
            f"scratchpad: {columns}"
        )
    columns = data["columns"]
    print("\t".join(map(_line, columns)))
    for row in data["rows"]:
        print("\t".join(_line(row[column]) for column in columns))
    count = f"{data['returned_rows']} rows"
    if saved:
        count = f"preview: {count}"
    elif data.get("truncated"):
        count += "; TRUNCATED, more rows exist: aggregate, or use --csv FILE"
    print(f"({count})")
    for table in () if saved else data.get("scratch") or ():
        print(
            f"({_line(table['table'])} holds data read from {_line(table['sources'])} "
            f"at {_line(table['read_at'])})"
        )
    for warning in data.get("warnings") or ():
        print("warning:", _command_names(warning))


_PRINTERS: Mapping[str, Callable[[Mapping[str, Any]], None]] = {
    "tables": _print_tables,
    "describe": _print_description,
    "query": _print_rows,
}


__all__ = ["COMMANDS", "add_commands", "handles", "main", "run"]
