"""Runnable demonstration: a hot swap mid-request, a fail-closed rejection, and an exact replay.

    uv run python examples/demo.py

Time is a FakeClock, so the output is identical on every run.
"""

from pinserve import (
    Bundle,
    Database,
    FakeClock,
    FeatureRow,
    Hooks,
    InferenceService,
    MissingFeature,
    PredictionCache,
    Request,
    replay,
)


def manifest(version: str, income_den: int) -> dict:
    return {
        "name": "risk",
        "version": version,
        "features": [{"name": "age"}, {"name": "income"}],
        "transform": {
            "outputs": [
                {"name": "age_b", "input": "age", "ops": [{"op": "scale", "num": 1, "den": 10}]},
                {
                    "name": "income_k",
                    "input": "income",
                    "ops": [{"op": "scale", "num": 1, "den": income_den}],
                },
            ]
        },
        "model": {
            "type": "linear",
            "weights": {"age_b": 3, "income_k": 2},
            "bias": 5,
            "threshold": 50,
        },
    }


def main() -> None:
    hooks = Hooks()
    service = InferenceService(
        Database(":memory:"), clock=FakeClock(2000), cache=PredictionCache(), hooks=hooks
    )
    service.store.append(
        [FeatureRow("ana", "age", 30, 500, 500), FeatureRow("ana", "income", 52000, 600, 600)]
    )
    v1 = service.registry.register(Bundle.from_manifest(manifest("1", 1000)))
    v2 = service.registry.register(Bundle.from_manifest(manifest("2", 500)))
    service.registry.activate("production", v1)

    print("== 1. hot swap lands in the middle of a request")
    fired = []

    def swap_once(**_):
        if not fired:  # one-shot: the swap happens mid-request, exactly once
            fired.append(True)
            service.registry.activate("production", v2)

    hooks.on("after_features", swap_once)
    in_flight = service.predict(Request("ana"))
    print(
        f"   in-flight request : bundle {in_flight.provenance.bundle_version}, score {in_flight.score}"
    )
    next_request = service.predict(Request("ana"))
    print(
        f"   next request      : bundle {next_request.provenance.bundle_version}, score {next_request.score}"
    )
    assert in_flight.provenance.bundle_id == v1 and next_request.provenance.bundle_id == v2

    print("== 2. a feature is missing: fail closed, leave an audit record")
    try:
        service.predict(Request("new-customer"))
    except MissingFeature as exc:
        print(f"   rejected          : {exc.code} {exc.detail}")
    last = list(service.log.entries())[-1]
    print(f"   audit log         : status={last.status} error_code={last.error_code}")

    print("== 3. replay the serving log offline")
    report = replay(service.db)
    print(
        f"   replay            : ok={report.ok} checked={report.checked}"
        f" rejected_skipped={report.rejected_skipped}"
    )

    print("== 4. corrupt a logged score, replay again")
    service.db.conn.execute("UPDATE serving_log SET score = score + 1 WHERE id = 1")
    for m in replay(service.db).mismatches:
        print(
            f"   mismatch          : log #{m.log_id} {m.kind}: logged {m.logged}, replayed {m.replayed}"
        )


if __name__ == "__main__":
    main()
