import copy
import json

import pytest

from helpers import V1, V1_U1_SCORE, V2
from pinserve import (
    Bundle,
    BundleIntegrityError,
    Database,
    InvalidBundle,
    UnknownAlias,
    UnknownBundle,
)
from pinserve.registry import BundleRegistry


def test_bundle_id_is_stable_under_key_order():
    shuffled = json.loads(json.dumps(V1), object_pairs_hook=lambda p: dict(reversed(p)))
    assert Bundle.from_manifest(shuffled).bundle_id == Bundle.from_manifest(V1).bundle_id


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.__setitem__("version", "1b"),
        lambda m: m["model"].__setitem__("bias", 6),
        lambda m: m["transform"]["outputs"][0]["ops"][0].__setitem__("by", -17),
        lambda m: m["features"][0].__setitem__("max_age_ms", 10),
    ],
)
def test_any_change_to_any_component_changes_the_id(mutate):
    changed = copy.deepcopy(V1)
    mutate(changed)
    assert Bundle.from_manifest(changed).bundle_id != Bundle.from_manifest(V1).bundle_id


def test_a_bundle_is_isolated_from_the_dicts_it_was_built_from_and_hands_out():
    """Regression: manifest() used to share nested dicts, so callers could edit a live bundle."""
    source = copy.deepcopy(V1)
    bundle = Bundle.from_manifest(source)
    original_id, original_score = (
        bundle.bundle_id,
        bundle.compute({"age": 30, "income": 52000, "tenure": 24}),
    )

    source["model"]["bias"] = 999  # mutate the input after construction
    handed_out = bundle.manifest()
    handed_out["model"]["bias"] = 999  # mutate what manifest() returned

    assert bundle.manifest()["model"]["bias"] == 5
    assert bundle.compute({"age": 30, "income": 52000, "tenure": 24}) == original_score
    assert bundle.bundle_id == original_id


def test_compute_is_the_hand_computed_score():
    assert (
        Bundle.from_manifest(V1).compute({"age": 30, "income": 52000, "tenure": 24}).score
        == V1_U1_SCORE
    )


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda m: m["features"].append({"name": "extra"}), "transform inputs"),
        (lambda m: m["features"].pop(), "transform inputs"),
        (lambda m: m["model"]["weights"].__setitem__("ghost", 1), "never produces"),
        (lambda m: m["features"].append({"name": "age"}), "duplicate"),
        (lambda m: m["model"].__setitem__("bias", 1.5), "float"),
        (lambda m: m.__setitem__("version", ""), "version"),
        (lambda m: m["features"][0].__setitem__("max_age_ms", -1), ">= 0"),
    ],
)
def test_invalid_manifests_are_rejected(mutate, fragment):
    broken = copy.deepcopy(V1)
    mutate(broken)
    with pytest.raises(InvalidBundle, match=fragment):
        Bundle.from_manifest(broken)


def test_register_is_idempotent_and_activate_is_atomic_switch():
    registry = BundleRegistry(Database(":memory:"))
    v1, v2 = Bundle.from_manifest(V1), Bundle.from_manifest(V2)
    assert registry.register(v1) == registry.register(v1)
    registry.register(v2)
    registry.activate("production", v1.bundle_id)
    assert registry.resolve("production").bundle_id == v1.bundle_id
    registry.activate("production", v2.bundle_id)
    assert registry.resolve("production").bundle_id == v2.bundle_id


def test_unknown_alias_and_unknown_bundle_are_typed_errors():
    registry = BundleRegistry(Database(":memory:"))
    with pytest.raises(UnknownAlias):
        registry.resolve("production")
    with pytest.raises(UnknownBundle):
        registry.activate("production", "deadbeef")


def test_tampered_manifest_is_detected_by_a_fresh_registry():
    db = Database(":memory:")
    bundle = Bundle.from_manifest(V1)
    BundleRegistry(db).register(bundle)
    tampered = copy.deepcopy(V1)
    tampered["model"]["bias"] = 99
    db.conn.execute(
        "UPDATE bundles SET manifest = ? WHERE bundle_id = ?",
        (json.dumps(tampered, sort_keys=True, separators=(",", ":")), bundle.bundle_id),
    )
    with pytest.raises(BundleIntegrityError):
        BundleRegistry(db).get(bundle.bundle_id)
