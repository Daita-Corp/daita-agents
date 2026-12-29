"""Match one file name against a bounded glob."""

from __future__ import annotations

import re
from fnmatch import fnmatchcase
from functools import lru_cache
from itertools import product
from math import prod

_ALTERNATIVES = re.compile(r"\{([^{}]*,[^{}]*)\}")
_MAX_PATTERNS = 64


@lru_cache(maxsize=64)
def filename_patterns(glob: str) -> tuple[str, ...]:
    """The plain globs in ``*.{csv,json}``, whose braces ``fnmatch`` takes literally.

    The glob itself stays first, so a name that really holds braces still matches.
    """

    choices = [
        [item.strip() for item in part.split(",")] if index % 2 else [part]
        for index, part in enumerate(_ALTERNATIVES.split(glob))
    ]
    if prod(map(len, choices)) > _MAX_PATTERNS:
        raise ValueError(f"a glob's braces may give at most {_MAX_PATTERNS} patterns")
    return tuple(dict.fromkeys((glob, *map("".join, product(*choices)))))


def filename_matches(name: str, glob: str) -> bool:
    return any(fnmatchcase(name, pattern) for pattern in filename_patterns(glob))
