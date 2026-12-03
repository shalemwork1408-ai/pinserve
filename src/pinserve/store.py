"""Append-only, bitemporal feature store.

Every row has two times: ``event_ts`` (when the value became true in the world) and ``ingest_ts``
(when we learned it). A lookup takes two bounds:

  * ``as_of``    - ignore anything that happened after this moment (no future leakage);
  * ``known_at`` - ignore anything we had not ingested yet (so a replay sees what serving saw,
                   even if corrections or late data arrived afterwards).

Among the visible rows the winner is the one with the greatest (event_ts, ingest_ts, seq): a
correction ingested later beats the original at the same event time, and ``seq`` makes ties total.
Rows are never updated or deleted; that is what makes exact replay possible.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .db import Database


@dataclass(frozen=True)
class FeatureRow:
    entity: str
    feature: str
    value: int
    event_ts: int
    ingest_ts: int


@dataclass(frozen=True)
class Observed:
    value: int
    event_ts: int


def _check_int(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}")


class FeatureStore:
    def __init__(self, db: Database) -> None:
        self._db = db

    def append(self, rows: Iterable[FeatureRow]) -> int:
        batch = list(rows)
        for row in batch:
            for field in ("value", "event_ts", "ingest_ts"):
                _check_int(field, getattr(row, field))
        with self._db.lock:
            conn = self._db.conn
            conn.execute("BEGIN")
            try:
                conn.executemany(
                    "INSERT INTO feature_rows (entity, feature, value, event_ts, ingest_ts)"
                    " VALUES (?, ?, ?, ?, ?)",
                    [(r.entity, r.feature, r.value, r.event_ts, r.ingest_ts) for r in batch],
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        return len(batch)

    def get_asof(self, entity: str, feature: str, as_of: int, known_at: int) -> Observed | None:
        with self._db.lock:
            row = self._db.conn.execute(
                "SELECT value, event_ts FROM feature_rows"
                " WHERE entity = ? AND feature = ? AND event_ts <= ? AND ingest_ts <= ?"
                " ORDER BY event_ts DESC, ingest_ts DESC, seq DESC LIMIT 1",
                (entity, feature, as_of, known_at),
            ).fetchone()
        return None if row is None else Observed(row["value"], row["event_ts"])
