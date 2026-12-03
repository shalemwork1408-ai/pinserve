"""Integer feature transforms.

A transform spec lists output features; each reads one raw feature and applies ops in order:

    {"outputs": [{"name": "age_bucket", "input": "age", "ops": [
        {"op": "offset", "by": -18}, {"op": "clip", "lo": 0, "hi": 60},
        {"op": "scale", "num": 1, "den": 10}]}]}

Ops (all integer, all total functions of their input):
  offset(by)           x + by
  scale(num, den)      (x * num) // den   -- floor division, defined for negatives too
  clip(lo, hi)         min(max(x, lo), hi)
  bucket(edges)        number of edges <= x  (edges must be strictly increasing)
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Mapping
from typing import Any

from .errors import InvalidBundle

_Op = Callable[[int], int]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _compile_op(op: Mapping[str, Any]) -> _Op:
    kind = op.get("op")
    if kind == "offset":
        by = op.get("by")
        if not _is_int(by):
            raise InvalidBundle("offset needs integer 'by'")
        return lambda x: x + by
    if kind == "scale":
        num, den = op.get("num"), op.get("den")
        if not _is_int(num) or not _is_int(den) or den <= 0:
            raise InvalidBundle("scale needs integer 'num' and positive integer 'den'")
        return lambda x: (x * num) // den
    if kind == "clip":
        lo, hi = op.get("lo"), op.get("hi")
        if not _is_int(lo) or not _is_int(hi) or lo > hi:
            raise InvalidBundle("clip needs integers with lo <= hi")
        return lambda x: min(max(x, lo), hi)
    if kind == "bucket":
        edges = op.get("edges")
        if (
            not isinstance(edges, list)
            or not all(_is_int(e) for e in edges)
            or any(a >= b for a, b in zip(edges, edges[1:], strict=False))
        ):
            raise InvalidBundle("bucket needs strictly increasing integer 'edges'")
        return lambda x: bisect_right(edges, x)
    raise InvalidBundle(f"unknown op {kind!r}")


class Transform:
    def __init__(self, spec: Mapping[str, Any]) -> None:
        outputs = spec.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            raise InvalidBundle("transform needs a non-empty 'outputs' list")
        self._steps: list[tuple[str, str, list[_Op]]] = []
        seen: set[str] = set()
        for out in outputs:
            name, source = out.get("name"), out.get("input")
            if not isinstance(name, str) or not isinstance(source, str):
                raise InvalidBundle("transform output needs string 'name' and 'input'")
            if name in seen:
                raise InvalidBundle(f"duplicate transform output {name!r}")
            seen.add(name)
            self._steps.append((name, source, [_compile_op(o) for o in out.get("ops", [])]))

    def input_names(self) -> frozenset[str]:
        return frozenset(source for _, source, _ in self._steps)

    def output_names(self) -> frozenset[str]:
        return frozenset(name for name, _, _ in self._steps)

    def apply(self, raw: Mapping[str, int]) -> dict[str, int]:
        result: dict[str, int] = {}
        for name, source, ops in self._steps:
            value = raw[source]
            for op in ops:
                value = op(value)
            result[name] = value
        return result
