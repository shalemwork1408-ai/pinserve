# pinserve

> Working name; the final name and licence have not been chosen yet.

A small Python library and CLI for **request-level consistency in ML inference**. A prediction is
computed by one pinned *bundle* (model + transform + feature contract), from point-in-time-correct
features, and can be reproduced exactly offline.

Status: v0.1 development. The core library works and is tested. The benchmark task suite is not
built yet.

## Why
Serving systems usually let model, transform and features each follow "latest". A deploy that lands
mid-request can then mix versions, and a missing feature can be silently defaulted. Neither raises
an error. See [docs/GUARANTEES.md](docs/GUARANTEES.md) for exactly what is and is not promised, and
[docs/decisions/](docs/decisions/) for why.

## Requirements
Python 3.11+ and [uv](https://docs.astral.sh/uv/). No runtime dependencies. Dev dependencies are
pinned in `pyproject.toml` and locked in `uv.lock`.

## Install and test
```sh
uv sync
uv run pytest
uv run ruff check .
```

## Run the example
```sh
uv run python examples/demo.py
```
It shows a hot swap landing mid-request (the in-flight request stays on the old bundle), a
fail-closed rejection with its audit record, an exact replay, and a replay catching a tampered log.

## Use
```python
from pinserve import *

svc = InferenceService(Database("serving.db"))
svc.store.append([FeatureRow("ana", "age", 30, event_ts=500, ingest_ts=500), ...])
bundle_id = svc.registry.register(Bundle.from_manifest(manifest))
svc.registry.activate("production", bundle_id)

response = svc.predict(Request("ana"))
response.score, response.provenance.bundle_id, response.provenance.features
replay(svc.db).ok   # recompute the whole serving log offline and compare exactly
```

CLI: `pinserve ingest|register|activate|predict|replay --db serving.db ...` (`pinserve --help`).

## Layout
| Module | Role |
|---|---|
| `bundle.py` | immutable, content-addressed manifest; `Bundle.compute` is the single scoring path |
| `store.py` | append-only bitemporal feature store (`as_of` + `known_at`) |
| `registry.py` | bundle registry, atomic alias switch |
| `service.py` | the serving path; `Hooks` inject schedule points for tests |
| `retrieval.py` | the only place missing/stale rules live |
| `skew.py` | exact offline replay of the serving log |

## Known limitations
See [docs/GUARANTEES.md](docs/GUARANTEES.md#what-this-does-not-guarantee). Notably: integer models
only, no statistical drift detection, no HTTP server yet.

## Contributing / licence
Not yet decided; both will be added before the repository is published.
