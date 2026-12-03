import json

from hypothesis import given, settings
from hypothesis import strategies as st

from helpers import V1_U1_SCORE, make_service
from pinserve import FeatureRow, PinserveError, PredictionCache, Request, replay


def _seed_many(service):
    for i in range(5):
        service.store.append(
            [
                FeatureRow(f"e{i}", "age", 20 + 7 * i, 500, 500),
                FeatureRow(f"e{i}", "income", 10_000 * (i + 1) + i, 600, 600),
                FeatureRow(f"e{i}", "tenure", 3 * i, 900, 900),
            ]
        )


def _essence(result):
    if isinstance(result, PinserveError):
        return ("error", result.code, tuple(sorted(result.detail.items())))
    return ("ok", result.score, result.label, result.provenance)


entities = st.lists(st.sampled_from(["e0", "e1", "e2", "e3", "e4", "u1", "missing"]), max_size=10)


@settings(deadline=None, max_examples=60)
@given(names=entities, seed=st.randoms(use_true_random=False))
def test_batch_results_equal_single_results_in_any_order(names, seed):
    """G4: a request's result does not depend on what else is in the batch, or where."""
    service, _, _ = make_service()
    _seed_many(service)
    requests = [Request(n) for n in names]

    singles = []
    for r in requests:
        try:
            singles.append(_essence(service.predict(r)))
        except PinserveError as exc:
            singles.append(_essence(exc))

    batched = [_essence(x) for x in service.predict_many(requests)]
    assert batched == singles

    order = list(range(len(requests)))
    seed.shuffle(order)
    shuffled = [_essence(x) for x in service.predict_many([requests[i] for i in order])]
    assert shuffled == [singles[i] for i in order]


@settings(deadline=None, max_examples=40)
@given(names=entities)
def test_cache_never_changes_an_answer(names):
    cached, _, _ = make_service(cache=PredictionCache(max_entries=2))  # tiny: forces evictions
    plain, _, _ = make_service()
    for service in (cached, plain):
        _seed_many(service)
    for name in names + names:  # twice, so the second pass hits the cache
        c = _outcome(cached, name)
        p = _outcome(plain, name)
        assert c == p


def _outcome(service, name):
    try:
        r = service.predict(Request(name))
        return (r.score, r.label, r.provenance)
    except PinserveError as exc:
        return (exc.code, tuple(sorted(exc.detail.items())))


def test_replay_matches_live_serving():
    service, _, _ = make_service()
    _seed_many(service)
    for name in ("u1", "e0", "e3", "nobody"):
        try:
            service.predict(Request(name))
        except PinserveError:
            pass
    report = replay(service.db)
    assert report.ok and report.checked == 3 and report.rejected_skipped == 1


def test_late_arriving_data_does_not_break_replay():
    """The log pins known_at, so a correction ingested afterwards is correctly *not* seen."""
    service, clock, _ = make_service()
    first = service.predict(Request("u1"))
    clock.advance(10)
    service.store.append([FeatureRow("u1", "income", 1, event_ts=700, ingest_ts=clock.now_ms())])
    assert service.predict(Request("u1")).score != first.score  # live traffic sees the correction
    assert replay(service.db).ok  # replay reproduces both answers exactly


def test_replay_reports_a_tampered_score():
    service, _, _ = make_service()
    service.predict(Request("u1"))
    service.db.conn.execute("UPDATE serving_log SET score = score + 1")
    [mismatch] = replay(service.db).mismatches
    assert (mismatch.kind, mismatch.logged, mismatch.replayed) == (
        "score",
        V1_U1_SCORE + 1,
        V1_U1_SCORE,
    )


def test_replay_reports_backfilled_history():
    """A row inserted with an ingest_ts in the past rewrites what serving 'would have seen'."""
    service, _, _ = make_service()
    service.predict(Request("u1"))
    service.store.append([FeatureRow("u1", "income", 7, event_ts=700, ingest_ts=700)])
    [mismatch] = replay(service.db).mismatches
    assert mismatch.kind == "features"


def test_replay_reports_a_corrupted_bundle():
    service, _, ids = make_service()
    service.predict(Request("u1"))
    manifest = service.registry.get(ids["v1"]).manifest()
    manifest["model"]["bias"] = 99
    service.db.conn.execute(
        "UPDATE bundles SET manifest = ? WHERE bundle_id = ?", (json.dumps(manifest), ids["v1"])
    )
    [mismatch] = replay(service.db).mismatches
    assert (mismatch.kind, mismatch.replayed) == ("bundle", "bundle_integrity")
