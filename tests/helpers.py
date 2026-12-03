"""Shared fixtures-as-functions. Hand-computed expectations live next to the data they come from."""

from __future__ import annotations

import copy
from typing import Any

from pinserve import Bundle, Database, FakeClock, FeatureRow, InferenceService

# --- Bundle v1 ----------------------------------------------------------------------------
# u1 raw:  age=30 income=52000 tenure=24
# age_b    = clip(30-18, 0, 60) * 1 // 10    = 12 // 10 = 1
# income_k = 52000 * 1 // 1000               = 52
# tenure_c = clip(24, 0, 120)                = 24
# score    = 5 + 3*1 + 2*52 - 1*24           = 88 ; label = 88 >= 50 -> 1
V1: dict[str, Any] = {
    "name": "risk",
    "version": "1",
    "features": [
        {"name": "age"},
        {"name": "income"},
        {"name": "tenure", "max_age_ms": 5000},
    ],
    "transform": {
        "outputs": [
            {
                "name": "age_b",
                "input": "age",
                "ops": [
                    {"op": "offset", "by": -18},
                    {"op": "clip", "lo": 0, "hi": 60},
                    {"op": "scale", "num": 1, "den": 10},
                ],
            },
            {
                "name": "income_k",
                "input": "income",
                "ops": [{"op": "scale", "num": 1, "den": 1000}],
            },
            {"name": "tenure_c", "input": "tenure", "ops": [{"op": "clip", "lo": 0, "hi": 120}]},
        ]
    },
    "model": {
        "type": "linear",
        "weights": {"age_b": 3, "income_k": 2, "tenure_c": -1},
        "bias": 5,
        "threshold": 50,
    },
}
V1_U1_SCORE = 88

# --- Bundle v2: the income scaler changed (1/1000 -> 1/500) -------------------------------
# income_k = 52000 // 500 = 104 ; score = 5 + 3 + 208 - 24 = 192
V2 = copy.deepcopy(V1)
V2["version"] = "2"
V2["transform"]["outputs"][1]["ops"] = [{"op": "scale", "num": 1, "den": 500}]
V2_U1_SCORE = 192

NOW = 2000  # the FakeClock starts here; seeded rows were all ingested by t=1000


def seed_rows(entity: str = "u1", age: int = 30, income: int = 52000, tenure: int = 24):
    return [
        FeatureRow(entity, "age", age, event_ts=500, ingest_ts=500),
        FeatureRow(entity, "income", income, event_ts=600, ingest_ts=600),
        FeatureRow(entity, "tenure", tenure, event_ts=900, ingest_ts=900),
    ]


def make_service(*, cache=None, hooks=None, db=None, activate=True):
    clock = FakeClock(NOW)
    db = db or Database(":memory:")
    service = InferenceService(db, clock=clock, cache=cache, hooks=hooks)
    service.store.append(seed_rows())
    ids = {
        "v1": service.registry.register(Bundle.from_manifest(V1)),
        "v2": service.registry.register(Bundle.from_manifest(V2)),
    }
    if activate:
        service.registry.activate("production", ids["v1"])
    return service, clock, ids
