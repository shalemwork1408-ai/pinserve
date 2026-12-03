import copy

import pytest

from helpers import NOW, V1, V1_U1_SCORE, make_service
from pinserve import (
    Bundle,
    FeatureRow,
    MissingFeature,
    Request,
    StaleFeature,
    UnknownAlias,
)


def test_response_carries_truthful_provenance():
    service, _, ids = make_service()
    response = service.predict(Request("u1"))
    assert (response.score, response.label) == (V1_U1_SCORE, 1)
    prov = response.provenance
    assert prov.bundle_id == ids["v1"] and prov.bundle_name == "risk" and prov.bundle_version == "1"
    assert (prov.as_of, prov.known_at) == (NOW, NOW)
    assert [(f.name, f.value, f.event_ts, f.source) for f in prov.features] == [
        ("age", 30, 500, "store"),
        ("income", 52000, 600, "store"),
        ("tenure", 24, 900, "store"),
    ]


def test_missing_feature_fails_closed_and_is_audited():
    service, _, ids = make_service()
    with pytest.raises(MissingFeature) as caught:
        service.predict(Request("new-customer"))
    assert caught.value.code == "missing_feature"
    assert caught.value.detail == {"entity": "new-customer", "feature": "age"}
    [entry] = list(service.log.entries())
    assert (entry.status, entry.error_code, entry.entity) == (
        "error",
        "missing_feature",
        "new-customer",
    )
    assert entry.bundle_id == ids["v1"]


def test_stale_feature_fails_closed():
    service, clock, _ = make_service()
    clock.set(900 + 5001)  # tenure was observed at t=900 and may be at most 5000 ms old
    with pytest.raises(StaleFeature) as caught:
        service.predict(Request("u1"))
    assert caught.value.detail["age_ms"] == 5001
    clock.set(900 + 5000)  # exactly at the limit is still fine
    assert service.predict(Request("u1")).score == V1_U1_SCORE


def test_declared_fallback_is_used_and_recorded_not_hidden():
    manifest = copy.deepcopy(V1)
    manifest["features"][2] = {"name": "tenure", "max_age_ms": 5000, "fallback": 0}
    service, _, _ = make_service()
    service.registry.activate(
        "with-fallback", service.registry.register(Bundle.from_manifest(manifest))
    )
    service.store.append(
        [FeatureRow("u2", "age", 30, 500, 500), FeatureRow("u2", "income", 52000, 600, 600)]
    )
    response = service.predict(Request("u2", alias="with-fallback"))
    tenure = response.provenance.features[2]
    assert (tenure.value, tenure.event_ts, tenure.source) == (0, None, "fallback")
    assert response.score == 5 + 3 * 1 + 2 * 52 - 1 * 0  # tenure replaced by the fallback 0


def test_as_of_in_the_past_does_not_see_later_values():
    service, clock, _ = make_service()
    service.store.append([FeatureRow("u1", "income", 90000, event_ts=1500, ingest_ts=1500)])
    assert service.predict(Request("u1")).provenance.raw()["income"] == 90000
    assert service.predict(Request("u1", as_of=1000)).provenance.raw()["income"] == 52000


def test_unknown_alias_is_a_typed_audited_error():
    service, _, _ = make_service()
    with pytest.raises(UnknownAlias):
        service.predict(Request("u1", alias="canary"))
    [entry] = list(service.log.entries())
    assert entry.error_code == "unknown_alias" and entry.bundle_id is None


def test_every_request_is_logged_successes_and_rejections():
    service, _, _ = make_service()
    service.predict(Request("u1"))
    with pytest.raises(MissingFeature):
        service.predict(Request("nobody"))
    service.predict(Request("u1"))
    assert [e.status for e in service.log.entries()] == ["ok", "error", "ok"]
