# Guarantees and non-guarantees (v0.1)

| # | Guarantee | Where enforced | How tested |
|---|-----------|----------------|------------|
| G1 | Every response is computed by exactly one bundle and its provenance names that bundle. | `service._serve` | `test_swap_consistency.py` (hook-injected swaps at 4 points; threaded stress) |
| G2 | No feature value with `event_ts > as_of` is used; a replay also ignores rows ingested after `known_at`. | `store.get_asof` | `test_store.py` (cases + Hypothesis differential test against a Python reference) |
| G3 | A swap is atomic; the cache never returns another bundle's answer. | `registry.activate`, `cache.make_key` | `test_swap_consistency.py`, `test_batch_cache_replay.py` |
| G4 | A request's result does not depend on batch composition or order. | `service.predict_many` | Hypothesis: batch == singles, in any order |
| G5 | Replaying a logged request offline reproduces features and prediction exactly. | `skew.replay` + shared `Bundle.compute` / `gather_features` | `test_batch_cache_replay.py` |
| G6 | Rejections are typed and audited; fallbacks are explicit and visible. | `errors`, `retrieval`, `servinglog` | `test_service.py` |

## What this does NOT guarantee
- **Real-model numerics.** Models are integer-only by design (ADR-0002).
- **Statistical drift or distribution skew.** Replay is exact comparison against the log; detecting
  population-level shift (what TFDV does) is out of scope for v0.1.
- **Correctness of the features themselves.** pinserve guarantees *which* values were used and that
  they are reproducible, not that upstream data is right.
- **Multi-process swap visibility timing.** Alias reads hit SQLite each time, so a switch is seen by
  the next request in any process, but there is no cross-process in-flight draining protocol.
- **Backward compatibility of manifests** across future versions (pre-1.0).
- **Tamper-proofing.** Bundle integrity is checked on load from the database, but the serving log
  and feature rows are plain SQLite tables; anyone with write access can alter them. Replay will
  *report* such changes (it is tested to), not prevent them.
