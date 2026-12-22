"""Create revision 5 from the immutable released revision-4 home."""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
from pathlib import Path

from daita.storage.home_migrations.revision_0005 import REVISION_5

FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures/agent-home-revisions"


def main() -> int:
    destination = FIXTURES / "revision-5"
    if destination.exists():
        raise RuntimeError("The revision-5 fixture already exists")
    with tempfile.TemporaryDirectory(prefix="daita-revision-5-golden-") as temporary:
        home = Path(temporary)
        for item in (FIXTURES / "revision-4").iterdir():
            if item.name == "state.sql":
                with sqlite3.connect(home / "state.db") as connection:
                    connection.executescript(item.read_text())
            elif item.is_dir():
                shutil.copytree(item, home / item.name)
            else:
                shutil.copyfile(item, home / item.name)
        REVISION_5.apply(home, None)
        with sqlite3.connect(home / "state.db") as connection:
            connection.execute(
                "INSERT INTO agent_home_migrations VALUES (?, ?, ?)",
                (5, REVISION_5.migration_id, REVISION_5.checksum),
            )
            connection.commit()
            dump = "\n".join(connection.iterdump()) + "\n"
        destination.mkdir()
        for item in home.iterdir():
            if item.name.startswith("state.db"):
                continue
            if item.is_dir():
                shutil.copytree(item, destination / item.name)
            else:
                shutil.copyfile(item, destination / item.name)
        (destination / "state.sql").write_text(dump)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
