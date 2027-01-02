"""Start the ``daita`` command: outside agents' commands first, then the rest.

The installer checks that ``daita`` runs ``daita.cli:main``, also on an older
release it rolls back to, so this module and its ``main`` keep their names.
"""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    from . import outside

    # These answer in a fraction of a second because nothing else is loaded.
    if outside.handles(argv):
        return outside.main(argv)
    from .cli_commands import main as commands_main

    return commands_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
