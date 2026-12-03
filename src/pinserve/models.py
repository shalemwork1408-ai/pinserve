"""Deterministic integer models.

Graded behaviour never depends on floating point (ADR-0002): a model is a pure function from an
integer feature vector to an integer score, so "same inputs, same output" is asserted with ``==``.

Specs (plain JSON-compatible dicts):

    {"type": "linear", "weights": {"x": 3, "y": -2}, "bias": 10, "threshold": 0}
    {"type": "tree_ensemble", "threshold": 5, "trees": [
        {"feature": "x", "threshold": 4, "left": {"leaf": 1}, "right": {"leaf": 7}}]}

``threshold`` is optional; when present the label is ``1 if score >= threshold else 0``.
A tree sends a row left when ``value <= threshold``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .errors import InvalidBundle


@dataclass(frozen=True)
class Score:
    score: int
    label: int | None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class Model:
    """Base class: ``predict`` must be a pure function of ``features``."""

    threshold: int | None

    def feature_names(self) -> frozenset[str]:
        raise NotImplementedError

    def raw_score(self, features: Mapping[str, int]) -> int:
        raise NotImplementedError

    def predict(self, features: Mapping[str, int]) -> Score:
        score = self.raw_score(features)
        label = None if self.threshold is None else int(score >= self.threshold)
        return Score(score, label)


class LinearModel(Model):
    def __init__(self, spec: Mapping[str, Any]) -> None:
        weights = spec.get("weights")
        if not isinstance(weights, dict) or not weights:
            raise InvalidBundle("linear model needs a non-empty 'weights' object")
        if not all(_is_int(w) for w in weights.values()):
            raise InvalidBundle("linear model weights must be integers")
        bias = spec.get("bias", 0)
        if not _is_int(bias):
            raise InvalidBundle("linear model bias must be an integer")
        self._weights = dict(weights)
        self._bias = bias
        self.threshold = _threshold(spec)

    def feature_names(self) -> frozenset[str]:
        return frozenset(self._weights)

    def raw_score(self, features: Mapping[str, int]) -> int:
        return self._bias + sum(w * features[name] for name, w in self._weights.items())


class TreeEnsemble(Model):
    def __init__(self, spec: Mapping[str, Any]) -> None:
        trees = spec.get("trees")
        if not isinstance(trees, list) or not trees:
            raise InvalidBundle("tree_ensemble needs a non-empty 'trees' list")
        self._names: set[str] = set()
        for tree in trees:
            self._validate(tree)
        self._trees = trees
        self.threshold = _threshold(spec)

    def _validate(self, node: Any) -> None:
        if not isinstance(node, dict):
            raise InvalidBundle("tree node must be an object")
        if "leaf" in node:
            if not _is_int(node["leaf"]):
                raise InvalidBundle("leaf values must be integers")
            return
        if not isinstance(node.get("feature"), str) or not _is_int(node.get("threshold")):
            raise InvalidBundle("split node needs a string 'feature' and integer 'threshold'")
        if "left" not in node or "right" not in node:
            raise InvalidBundle("split node needs 'left' and 'right'")
        self._names.add(node["feature"])
        self._validate(node["left"])
        self._validate(node["right"])

    def feature_names(self) -> frozenset[str]:
        return frozenset(self._names)

    def raw_score(self, features: Mapping[str, int]) -> int:
        total = 0
        for node in self._trees:
            while "leaf" not in node:
                node = (
                    node["left"]
                    if features[node["feature"]] <= node["threshold"]
                    else node["right"]
                )
            total += node["leaf"]
        return total


def _threshold(spec: Mapping[str, Any]) -> int | None:
    threshold = spec.get("threshold")
    if threshold is not None and not _is_int(threshold):
        raise InvalidBundle("model threshold must be an integer")
    return threshold


def compile_model(spec: Mapping[str, Any]) -> Model:
    kind = spec.get("type")
    if kind == "linear":
        return LinearModel(spec)
    if kind == "tree_ensemble":
        return TreeEnsemble(spec)
    raise InvalidBundle(f"unknown model type {kind!r}")
