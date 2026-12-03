"""Feature retrieval for one (bundle, entity, as_of, known_at).

Used by live serving *and* by offline replay, so both see the same rules for missing and stale
values (ADR-0004). This function is the only place those rules live.
"""

from __future__ import annotations

from .bundle import Bundle
from .errors import MissingFeature, StaleFeature
from .records import FeatureUse
from .store import FeatureStore


def gather_features(
    store: FeatureStore, bundle: Bundle, entity: str, as_of: int, known_at: int
) -> tuple[FeatureUse, ...]:
    uses: list[FeatureUse] = []
    for spec in bundle.features:
        observed = store.get_asof(entity, spec.name, as_of, known_at)
        if observed is None:
            if spec.fallback is None:
                raise MissingFeature(entity, spec.name)
            uses.append(FeatureUse(spec.name, spec.fallback, None, "fallback"))
            continue
        age = as_of - observed.event_ts
        if spec.max_age_ms is not None and age > spec.max_age_ms:
            if spec.fallback is None:
                raise StaleFeature(entity, spec.name, age, spec.max_age_ms)
            uses.append(FeatureUse(spec.name, spec.fallback, None, "fallback"))
            continue
        uses.append(FeatureUse(spec.name, observed.value, observed.event_ts, "store"))
    return tuple(uses)
