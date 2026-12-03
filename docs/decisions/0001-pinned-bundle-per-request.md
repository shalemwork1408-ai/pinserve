# ADR-0001: One pinned bundle per request

Status: accepted (decided with the project owner, before implementation)

## Problem
A prediction depends on three things that change independently: the model, the feature transform,
and the feature values. If each is read at "latest" separately, a deploy that lands mid-request can
combine model v2 with a v1 scaler. The result is a plausible number that was never produced by any
released system, and nothing errors.

## Decision
A **bundle** is an immutable, content-addressed manifest of model + transform + feature contract.
A request resolves its alias to a bundle **once** and uses that object for retrieval, caching,
scoring and provenance. Swapping an alias is one atomic SQL statement; in-flight requests finish
on the bundle they started with. The response's provenance names that bundle.

## Alternative considered
"Latest-wins per component": simpler rollout, but mixed-version responses are possible and the
guarantee cannot be stated, let alone tested exactly.

## Failure this prevents
Swap lands between feature retrieval and scoring; the response is scored by v2 but reports v1
features. Caught by `tests/test_swap_consistency.py`, which injects the swap at each of four named
points in the request and asserts the answer equals the old bundle's, exactly.

## How correctness is established
Hook-injected swaps at every schedule point, plus a real-thread stress test whose oracle (recompute
from the bundle the response names) does not depend on the schedule.

## Related behaviour
The prediction cache key is `(bundle_id, raw feature values)`. Keying on entity or alias would
serve stale answers after a swap or a feature change.
