# ADR-0004: Fail closed with typed errors

Status: accepted (decided with the project owner, before implementation)

## Problem
A missing or stale feature can be replaced by a default so the request "succeeds". A new customer
whose `account_age` is missing silently becomes `0` and is scored as high risk, with no signal that
the input was invented.

## Decision
A request that cannot be answered from real, fresh data is rejected with `MissingFeature` or
`StaleFeature`. Every request, accepted or rejected, is written to the serving log. A bundle may
declare a per-feature `fallback`; when used, the value is marked `source: "fallback"` in provenance
and in the log, so it is never invisible.

## Alternative considered
Silent defaults: higher availability, but hides data problems and makes offline replay disagree with
what was served.

## How correctness is established
`tests/test_service.py` asserts the error type, its detail, the audit row, the exact stale boundary
(`age == max` passes, `max + 1` fails), and that fallbacks appear in provenance.

## Retrieval rules (single implementation)
`retrieval.gather_features` is the only code that applies missing/stale rules; serving and replay
both call it.
