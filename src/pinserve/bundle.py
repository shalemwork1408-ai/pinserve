"""Bundles: the unit of consistency (ADR-0001).

A bundle fixes the raw feature contract, the transform and the model together. Its id is the
SHA-256 of the canonical manifest, so two bundles with the same id are byte-for-byte the same
function. A request is served by exactly one bundle.

``Bundle.compute`` is the *only* place raw feature values become a prediction. Serving, batch
scoring and offline replay all call it, so they cannot drift apart (Google's Rules of ML, #32).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from .canonical import canonical_json, digest
from .errors import InvalidBundle
from .models import Model, Score, compile_model
from .transforms import Transform


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    max_age_ms: int | None = None  # None: any age is acceptable
    fallback: int | None = None  # None: fail closed when missing or stale (ADR-0004)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "max_age_ms": self.max_age_ms, "fallback": self.fallback}


def _opt_int(value: Any, what: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise InvalidBundle(f"{what} must be an integer or null")
    return value


class Bundle:
    """Immutable once built. Construct with :meth:`from_manifest`."""

    def __init__(self, manifest: Mapping[str, Any]) -> None:
        # Deep copy: the caller's dict and ours must never share nested objects, or mutating the
        # input afterwards would change a live bundle while its id stayed the same.
        manifest = copy.deepcopy(dict(manifest))
        try:
            canonical_json(manifest)  # rejects floats and non-JSON values
        except (TypeError, ValueError) as exc:
            raise InvalidBundle(str(exc)) from exc
        name, version = manifest.get("name"), manifest.get("version")
        if not isinstance(name, str) or not isinstance(version, str) or not name or not version:
            raise InvalidBundle("manifest needs non-empty string 'name' and 'version'")

        raw_features = manifest.get("features")
        if not isinstance(raw_features, list) or not raw_features:
            raise InvalidBundle("manifest needs a non-empty 'features' list")
        specs: list[FeatureSpec] = []
        for item in raw_features:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise InvalidBundle("each feature needs a string 'name'")
            max_age = _opt_int(item.get("max_age_ms"), "max_age_ms")
            if max_age is not None and max_age < 0:
                raise InvalidBundle("max_age_ms must be >= 0")
            specs.append(
                FeatureSpec(item["name"], max_age, _opt_int(item.get("fallback"), "fallback"))
            )
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise InvalidBundle("duplicate feature names")

        transform = Transform(manifest.get("transform") or {})
        model = compile_model(manifest.get("model") or {})
        if transform.input_names() != set(names):
            raise InvalidBundle(
                f"transform inputs {sorted(transform.input_names())} must equal "
                f"declared features {sorted(names)}"
            )
        missing = model.feature_names() - transform.output_names()
        if missing:
            raise InvalidBundle(
                f"model uses features the transform never produces: {sorted(missing)}"
            )

        self.name: str = name
        self.version: str = version
        self.features: tuple[FeatureSpec, ...] = tuple(specs)
        self._manifest = manifest
        self._transform = transform
        self._model: Model = model

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> Bundle:
        return cls(manifest)

    def manifest(self) -> dict[str, Any]:
        return copy.deepcopy(self._manifest)

    @cached_property
    def bundle_id(self) -> str:
        return digest(self._manifest)

    def compute(self, raw: Mapping[str, int]) -> Score:
        """Raw feature values -> prediction. The single code path for every consumer."""
        return self._model.predict(self._transform.apply(raw))

    def __repr__(self) -> str:
        return f"Bundle({self.name}@{self.version} {self.bundle_id[:12]})"
