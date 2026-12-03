# ADR-0002: Deterministic integer models in graded behaviour

Status: accepted (decided with the project owner, before implementation)

## Problem
With floating-point models, batching, vectorisation or library versions can move a result in the
last digits. A test then needs a tolerance, and a tolerance is a judgement call: too tight rejects a
valid fix, too loose accepts a wrong one.

## Decision
Models and transforms are pure integer functions: fixed-point linear models and small tree
ensembles; offset / scale (floor division) / clip / bucket transforms. Floats are rejected at
manifest load. All correctness checks use `==`.

## Alternative considered
Real scikit-learn models with tolerances: more realistic, but fragile tests and grader loopholes.
A scikit-learn adapter may exist later, outside graded tasks.

## Failure this prevents
A batching change that alters scores by one unit, which exact comparison catches and a tolerance
could hide.

## Known limitation
This does not exercise real-model numerical behaviour. The project's claim is about *consistency
of the serving path*, not about the numerical stability of any particular ML library.
