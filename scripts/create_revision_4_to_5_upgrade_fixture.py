"""Create the revision 4 to 5 state-directory upgrade fixture for storage adapters.

``before`` is the published revision-4 result of the revision 3 to 4 fixture, with
one model call limit a person changed. ``after`` is what
``upgrade_state_directory`` makes of it.

Run from the repository root; the fixture is immutable once revision 5 is released:

    python -m scripts.create_revision_4_to_5_upgrade_fixture
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

from daita.hosting.home_upgrade import upgrade_state_directory

FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures/state-upgrades"
SOURCE = FIXTURES / "revision-3-to-4/after"
DESTINATION = FIXTURES / "revision-4-to-5"


def _dump(path: Path) -> str:
    with sqlite3.connect(path) as connection:
        return "\n".join(connection.iterdump()) + "\n"


def main() -> int:
    if DESTINATION.exists():
        raise RuntimeError("The revision 4 to 5 upgrade fixture already exists")
    with tempfile.TemporaryDirectory(prefix="daita-state-upgrade-") as temporary:
        directory = Path(temporary).resolve()
        database, config_path = directory / "state.db", directory / "config.json"
        with sqlite3.connect(database) as connection:
            connection.executescript((SOURCE / "state.sql").read_text(encoding="utf-8"))
        config = json.loads((SOURCE / "config.json").read_text(encoding="utf-8"))
        config["model_call_policy"]["max_attempt_seconds"] = 150.0
        config_path.write_text(
            json.dumps(config, separators=(",", ":"), sort_keys=True), encoding="utf-8"
        )
        before = (_dump(database), config_path.read_text(encoding="utf-8"))
        result = upgrade_state_directory(directory)
        if (result.source_revision, result.target_revision) != (4, 5):
            raise RuntimeError("The fixture did not upgrade from revision 4 to 5")
        after = (_dump(database), config_path.read_text(encoding="utf-8"))
    for name, (state, saved) in (("before", before), ("after", after)):
        (DESTINATION / name).mkdir(parents=True)
        (DESTINATION / name / "state.sql").write_text(state, encoding="utf-8")
        (DESTINATION / name / "config.json").write_text(saved, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
