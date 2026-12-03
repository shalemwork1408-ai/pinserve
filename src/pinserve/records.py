"""Request, response and provenance records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_ALIAS = "production"


@dataclass(frozen=True)
class Request:
    entity: str
    alias: str = DEFAULT_ALIAS
    as_of: int | None = None  # default: now
    known_at: int | None = None  # default: now


@dataclass(frozen=True)
class FeatureUse:
    name: str
    value: int
    event_ts: int | None  # None when the value came from a declared fallback
    source: str  # "store" | "fallback"

    def to_json(self) -> list[Any]:
        return [self.name, self.value, self.event_ts, self.source]

    @classmethod
    def from_json(cls, raw: list[Any]) -> FeatureUse:
        return cls(raw[0], raw[1], raw[2], raw[3])


@dataclass(frozen=True)
class Provenance:
    """What a response was actually computed from. Truthful by construction (guarantee G1)."""

    bundle_id: str
    bundle_name: str
    bundle_version: str
    as_of: int
    known_at: int
    features: tuple[FeatureUse, ...]

    def raw(self) -> dict[str, int]:
        return {f.name: f.value for f in self.features}


@dataclass(frozen=True)
class Response:
    score: int
    label: int | None
    provenance: Provenance
    cache_hit: bool = False
