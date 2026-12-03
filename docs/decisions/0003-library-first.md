# ADR-0003: In-process library and CLI first

Status: accepted (decided with the project owner, before implementation)

## Decision
Pure Python, SQLite-backed (stdlib `sqlite3`), no runtime dependencies, injectable clock. A thin
HTTP wrapper may follow in a later release.

## Why
Network, ports and async scheduling add nondeterminism to every test. Time is injected
(`FakeClock`) and races are injected through named hooks, so tests pin down one interleaving each.

## Alternative considered
HTTP service first (FastAPI): closer to a deployment, but puts framework and timing concerns in the
core and creates more ways for tests to flake.

## Storage
SQLite provides atomic commits and crash safety, so pinserve does not implement its own storage.
File databases use WAL with `synchronous=FULL`, so a committed transaction survives power loss (the
SQLite docs say `NORMAL` in WAL mode can lose the most recent commits on power loss).
