"""Offline replay of the serving log (guarantee G5).

Every successful log entry is recomputed from scratch: bundle loaded from the database with its
hash re-verified, features re-read with the *logged* as_of/known_at, prediction recomputed by the
same ``Bundle.compute`` that serving used. Any difference is reported with both sides.

This is exact comparison, not a statistical drift test: for deterministic integer models there is
no tolerance to tune. Distribution-level skew detection (what TFDV does) is out of scope for v0.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .db import Database
from .errors import PinserveError
from .registry import BundleRegistry
from .retrieval import gather_features
from .servinglog import ServingLog
from .store import FeatureStore


@dataclass(frozen=True)
class Mismatch:
    log_id: int
    kind: str  # "features" | "score" | "label" | "bundle" | "retrieval"
    logged: Any
    replayed: Any


@dataclass
class SkewReport:
    checked: int = 0
    rejected_skipped: int = 0
    mismatches: list[Mismatch] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.mismatches

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked": self.checked,
            "rejected_skipped": self.rejected_skipped,
            "mismatches": [
                {"log_id": m.log_id, "kind": m.kind, "logged": m.logged, "replayed": m.replayed}
                for m in self.mismatches
            ],
        }


def replay(db: Database, *, since_id: int = 0) -> SkewReport:
    registry = BundleRegistry(db)  # fresh cache: bundles are re-read and re-verified from disk
    store = FeatureStore(db)
    report = SkewReport()
    for entry in ServingLog(db).entries(since_id=since_id):
        if entry.status != "ok":
            report.rejected_skipped += 1
            continue
        report.checked += 1
        assert entry.bundle_id is not None and entry.as_of is not None
        assert entry.known_at is not None
        try:
            bundle = registry.get(entry.bundle_id)
        except PinserveError as exc:
            report.mismatches.append(Mismatch(entry.id, "bundle", entry.bundle_id, exc.code))
            continue
        try:
            replayed = gather_features(store, bundle, entry.entity, entry.as_of, entry.known_at)
        except PinserveError as exc:
            report.mismatches.append(Mismatch(entry.id, "retrieval", "ok", exc.code))
            continue
        if replayed != entry.features:
            report.mismatches.append(
                Mismatch(
                    entry.id,
                    "features",
                    [f.to_json() for f in entry.features],
                    [f.to_json() for f in replayed],
                )
            )
            continue
        scored = bundle.compute({f.name: f.value for f in replayed})
        if scored.score != entry.score:
            report.mismatches.append(Mismatch(entry.id, "score", entry.score, scored.score))
        elif scored.label != entry.label:
            report.mismatches.append(Mismatch(entry.id, "label", entry.label, scored.label))
    return report
