"""Guarantees G1 and G3: a request is computed by exactly one bundle, even across a hot swap.

Hooks inject the swap at an exact point in the request instead of racing real threads, so each
test pins down one interleaving. The last test is a real-thread stress test whose oracle does not
depend on the schedule.
"""

import threading

import pytest

from helpers import V1_U1_SCORE, V2_U1_SCORE, make_service
from pinserve import Hooks, PredictionCache, Request


@pytest.mark.parametrize(
    "point", ["after_resolve", "after_features", "before_cache_put", "before_log"]
)
def test_swap_at_any_point_leaves_the_in_flight_request_on_the_old_bundle(point):
    hooks = Hooks()
    service, _, ids = make_service(hooks=hooks, cache=PredictionCache())
    swapped = []

    def swap(**_):
        if not swapped:
            service.registry.activate("production", ids["v2"])
            swapped.append(True)

    hooks.on(point, swap)

    in_flight = service.predict(Request("u1"))
    assert swapped, f"hook {point} never fired"
    assert in_flight.provenance.bundle_id == ids["v1"]
    assert in_flight.score == V1_U1_SCORE  # the v1 answer, not a v1/v2 mixture

    after = service.predict(Request("u1"))
    assert after.provenance.bundle_id == ids["v2"]
    assert after.score == V2_U1_SCORE


def test_cache_never_serves_one_bundles_answer_for_another():
    service, _, ids = make_service(cache=PredictionCache())
    assert service.predict(Request("u1")).score == V1_U1_SCORE  # fills the cache under v1
    assert service.predict(Request("u1")).cache_hit is True
    service.registry.activate("production", ids["v2"])
    swapped = service.predict(Request("u1"))
    assert (swapped.score, swapped.cache_hit) == (V2_U1_SCORE, False)


def test_threaded_swapping_never_produces_a_mixed_response():
    service, _, ids = make_service(cache=PredictionCache())
    stop = threading.Event()
    failures: list[str] = []

    def flipper():
        flip = 0
        while not stop.is_set():
            service.registry.activate("production", ids["v2" if flip % 2 else "v1"])
            flip += 1

    def reader():
        for _ in range(300):
            response = service.predict(Request("u1"))
            bundle = service.registry.get(response.provenance.bundle_id)
            expected = bundle.compute(response.provenance.raw())
            if (response.score, response.label) != (expected.score, expected.label):
                failures.append(f"{response.provenance.bundle_id[:8]} gave {response.score}")

    flip_thread = threading.Thread(target=flipper)
    readers = [threading.Thread(target=reader) for _ in range(4)]
    flip_thread.start()
    for t in readers:
        t.start()
    for t in readers:
        t.join()
    stop.set()
    flip_thread.join()
    assert failures == []
