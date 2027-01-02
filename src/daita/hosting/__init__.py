"""Export in-process hosting for persistent Daita agents."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .embedded import EmbeddedAgent

__all__ = ["EmbeddedAgent"]


def __getattr__(name: str) -> object:
    # Jobs and routines need this package's small modules, and embedded needs them.
    if name in __all__:
        from . import embedded

        return getattr(embedded, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
