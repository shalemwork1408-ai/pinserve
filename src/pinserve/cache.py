"""Prediction cache.

The key is (bundle id, the raw feature values the bundle was about to score). A prediction is a pure
function of exactly those two things, so a hit can never return another bundle's answer or an answer
for different inputs (ADR-0001). Keying on the entity or on the alias would be wrong: the entity's
features may have changed, and the alias may have moved.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping

from .models import Score

CacheKey = tuple[str, tuple[tuple[str, int], ...]]


def make_key(bundle_id: str, raw: Mapping[str, int]) -> CacheKey:
    return (bundle_id, tuple(sorted(raw.items())))


class PredictionCache:
    def __init__(self, max_entries: int = 1024) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._max = max_entries
        self._data: OrderedDict[CacheKey, Score] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: CacheKey) -> Score | None:
        with self._lock:
            found = self._data.get(key)
            if found is None:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return found

    def put(self, key: CacheKey, value: Score) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)
