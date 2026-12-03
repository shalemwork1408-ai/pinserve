"""Typed errors. Every failure a caller can see has a stable ``code`` and a ``detail`` dict.

The serving path fails closed (ADR-0004): a request that cannot be answered consistently is
rejected with one of these errors and recorded in the serving log, never silently patched up.
"""

from __future__ import annotations

from typing import Any


class PinserveError(Exception):
    """Base class. ``code`` is stable and safe to match on; ``detail`` is JSON-serialisable."""

    code = "error"

    def __init__(self, message: str, **detail: Any) -> None:
        super().__init__(message)
        self.detail: dict[str, Any] = detail

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), "detail": self.detail}


class MissingFeature(PinserveError):
    code = "missing_feature"

    def __init__(self, entity: str, feature: str) -> None:
        super().__init__(
            f"no value for feature {feature!r} of entity {entity!r}", entity=entity, feature=feature
        )


class StaleFeature(PinserveError):
    code = "stale_feature"

    def __init__(self, entity: str, feature: str, age_ms: int, max_age_ms: int) -> None:
        super().__init__(
            f"feature {feature!r} of entity {entity!r} is {age_ms} ms old (max {max_age_ms} ms)",
            entity=entity,
            feature=feature,
            age_ms=age_ms,
            max_age_ms=max_age_ms,
        )


class UnknownAlias(PinserveError):
    code = "unknown_alias"

    def __init__(self, alias: str) -> None:
        super().__init__(f"alias {alias!r} does not point to any bundle", alias=alias)


class UnknownBundle(PinserveError):
    code = "unknown_bundle"

    def __init__(self, bundle_id: str) -> None:
        super().__init__(f"bundle {bundle_id!r} is not registered", bundle_id=bundle_id)


class InvalidBundle(PinserveError):
    code = "invalid_bundle"


class BundleIntegrityError(PinserveError):
    """A stored manifest no longer hashes to the id it is stored under."""

    code = "bundle_integrity"

    def __init__(self, bundle_id: str, actual: str) -> None:
        super().__init__(
            f"stored manifest for {bundle_id!r} hashes to {actual!r}",
            bundle_id=bundle_id,
            actual=actual,
        )
