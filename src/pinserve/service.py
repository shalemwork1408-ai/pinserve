"""The serving path.

``predict`` resolves the alias to a bundle exactly once, then uses that one ``Bundle`` object for
feature retrieval, caching, scoring and the provenance it returns (guarantee G1). A hot swap that
lands mid-request affects the *next* request, never this one.

``Hooks`` are named schedule points used by tests to inject a swap or a fault at an exact moment,
instead of hoping a thread interleaving happens. They are no-ops in production.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from .bundle import Bundle
from .cache import PredictionCache, make_key
from .clock import Clock, SystemClock
from .db import Database
from .errors import PinserveError
from .records import Provenance, Request, Response
from .registry import BundleRegistry
from .retrieval import gather_features
from .servinglog import ServingLog
from .store import FeatureStore

POINTS = ("after_resolve", "after_features", "before_cache_put", "before_log")


class Hooks:
    def __init__(self) -> None:
        self._callbacks: dict[str, list[Callable[..., None]]] = {p: [] for p in POINTS}

    def on(self, point: str, callback: Callable[..., None]) -> None:
        if point not in self._callbacks:
            raise ValueError(f"unknown hook point {point!r}; choose from {POINTS}")
        self._callbacks[point].append(callback)

    def fire(self, point: str, **context: Any) -> None:
        for callback in self._callbacks[point]:
            callback(**context)


class InferenceService:
    def __init__(
        self,
        db: Database,
        *,
        clock: Clock | None = None,
        cache: PredictionCache | None = None,
        hooks: Hooks | None = None,
    ) -> None:
        self.db = db
        self.store = FeatureStore(db)
        self.registry = BundleRegistry(db)
        self.log = ServingLog(db)
        self.clock: Clock = clock or SystemClock()
        self.cache = cache
        self.hooks = hooks or Hooks()

    # -- single request -------------------------------------------------------------------

    def predict(self, request: Request) -> Response:
        return self._serve(request, bundle=None)

    # -- batch ----------------------------------------------------------------------------

    def predict_many(self, requests: Sequence[Request]) -> list[Response | PinserveError]:
        """Score a batch. Each distinct alias is resolved once, at the start of the batch.

        Each item is scored independently of its neighbours (guarantee G4): the result for a
        request is identical to ``predict`` on that request alone, whatever else is in the batch
        and in whatever order. A failing item yields its error in place; it never fails the batch.
        """
        pinned: dict[str, Bundle | PinserveError] = {}
        for alias in dict.fromkeys(r.alias for r in requests):
            try:
                pinned[alias] = self.registry.resolve(alias)
            except PinserveError as exc:
                pinned[alias] = exc
        results: list[Response | PinserveError] = []
        for request in requests:
            target = pinned[request.alias]
            try:
                if isinstance(target, PinserveError):
                    self._log_error(request, target, None, None, None)
                    raise target
                results.append(self._serve(request, bundle=target))
            except PinserveError as exc:
                results.append(exc)
        return results

    # -- internals ------------------------------------------------------------------------

    def _serve(self, request: Request, *, bundle: Bundle | None) -> Response:
        now = self.clock.now_ms()
        as_of = now if request.as_of is None else request.as_of
        known_at = now if request.known_at is None else request.known_at
        try:
            if bundle is None:
                bundle = self.registry.resolve(request.alias)
            self.hooks.fire("after_resolve", service=self, request=request, bundle=bundle)

            features = gather_features(self.store, bundle, request.entity, as_of, known_at)
            self.hooks.fire("after_features", service=self, request=request, bundle=bundle)

            raw = {f.name: f.value for f in features}
            key = make_key(bundle.bundle_id, raw)
            scored = self.cache.get(key) if self.cache is not None else None
            hit = scored is not None
            if scored is None:
                scored = bundle.compute(raw)
                self.hooks.fire(
                    "before_cache_put", service=self, request=request, bundle=bundle, key=key
                )
                if self.cache is not None:
                    self.cache.put(key, scored)

            response = Response(
                score=scored.score,
                label=scored.label,
                provenance=Provenance(
                    bundle_id=bundle.bundle_id,
                    bundle_name=bundle.name,
                    bundle_version=bundle.version,
                    as_of=as_of,
                    known_at=known_at,
                    features=features,
                ),
                cache_hit=hit,
            )
            self.hooks.fire("before_log", service=self, request=request, response=response)
        except PinserveError as exc:
            self._log_error(request, exc, bundle, as_of, known_at)
            raise
        self.log.record_ok(
            logged_at=now, entity=request.entity, alias=request.alias, response=response
        )
        return response

    def _log_error(
        self,
        request: Request,
        error: PinserveError,
        bundle: Bundle | None,
        as_of: int | None,
        known_at: int | None,
    ) -> None:
        self.log.record_error(
            logged_at=self.clock.now_ms(),
            entity=request.entity,
            alias=request.alias,
            error=error,
            bundle_id=None if bundle is None else bundle.bundle_id,
            as_of=as_of,
            known_at=known_at,
        )
