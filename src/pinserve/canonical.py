"""Canonical JSON and content hashing.

Bundle ids are content hashes, so serialisation must be byte-for-byte deterministic. Floats are
rejected outright: all model arithmetic is integer (ADR-0002), and a float sneaking into a
manifest would make "exact equality" meaningless.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def reject_floats(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        raise TypeError(f"float at {path}: pinserve manifests use integers only")
    if isinstance(obj, dict):
        for key, value in obj.items():
            reject_floats(value, f"{path}.{key}")
    elif isinstance(obj, list | tuple):
        for i, value in enumerate(obj):
            reject_floats(value, f"{path}[{i}]")


def canonical_json(obj: Any) -> str:
    reject_floats(obj)
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("ascii")).hexdigest()
