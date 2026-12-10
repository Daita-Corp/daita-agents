"""Errors shared by every writable source type and the code that reports them."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

from .._json import FrozenJsonObject
from ..capabilities import EffectObservation
from ..errors import DaitaError


class RelationalWriteError(DaitaError):
    """Stable write failure; driver and server text cross only by category."""

    def __init__(
        self,
        code: str,
        message: str,
        details: Mapping[str, object] | None = None,
        *,
        effect_observation: EffectObservation | None = None,
    ) -> None:
        self.effect_observation = effect_observation
        self.details = FrozenJsonObject.from_mapping(details or {})
        super().__init__(message, error_code=code)


class RelationalWriteCancelled(asyncio.CancelledError):
    def __init__(self, observation: EffectObservation) -> None:
        self.effect_observation = observation
        super().__init__("native write cancelled after bounded transaction cleanup")


__all__ = ["RelationalWriteCancelled", "RelationalWriteError"]
