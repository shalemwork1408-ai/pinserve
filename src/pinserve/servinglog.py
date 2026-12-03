"""Append-only serving log: one row per request, successes *and* rejections.

The log holds everything needed to replay a request offline (bundle id, as_of, known_at, the exact
feature values used) so skew is checked against what really happened, not against a guess
(Google's Rules of ML, #29). Rejections are logged too: that is the audit trail for fail-closed.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass

from .canonical import canonical_json
from .db import Database
from .errors import PinserveError
from .records import FeatureUse, Response


@dataclass(frozen=True)
class LogEntry:
    id: int
    logged_at: int
    entity: str
    alias: str
    status: str
    bundle_id: str | None
    as_of: int | None
    known_at: int | None
    features: tuple[FeatureUse, ...]
    score: int | None
    label: int | None
    error_code: str | None


class ServingLog:
    def __init__(self, db: Database) -> None:
        self._db = db

    def record_ok(self, *, logged_at: int, entity: str, alias: str, response: Response) -> None:
        prov = response.provenance
        with self._db.lock:
            self._db.conn.execute(
                "INSERT INTO serving_log (logged_at, entity, alias, status, bundle_id, as_of,"
                " known_at, features, score, label) VALUES (?, ?, ?, 'ok', ?, ?, ?, ?, ?, ?)",
                (
                    logged_at,
                    entity,
                    alias,
                    prov.bundle_id,
                    prov.as_of,
                    prov.known_at,
                    canonical_json([f.to_json() for f in prov.features]),
                    response.score,
                    response.label,
                ),
            )

    def record_error(
        self,
        *,
        logged_at: int,
        entity: str,
        alias: str,
        error: PinserveError,
        bundle_id: str | None,
        as_of: int | None,
        known_at: int | None,
    ) -> None:
        with self._db.lock:
            self._db.conn.execute(
                "INSERT INTO serving_log (logged_at, entity, alias, status, bundle_id, as_of,"
                " known_at, error_code, error_detail) VALUES (?, ?, ?, 'error', ?, ?, ?, ?, ?)",
                (
                    logged_at,
                    entity,
                    alias,
                    bundle_id,
                    as_of,
                    known_at,
                    error.code,
                    json.dumps(error.detail, sort_keys=True),
                ),
            )

    def entries(self, *, since_id: int = 0, status: str | None = None) -> Iterator[LogEntry]:
        query = "SELECT * FROM serving_log WHERE id > ?"
        params: list[object] = [since_id]
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        with self._db.lock:
            rows = self._db.conn.execute(query + " ORDER BY id", params).fetchall()
        for r in rows:
            feats = tuple(FeatureUse.from_json(f) for f in json.loads(r["features"] or "[]"))
            yield LogEntry(
                r["id"],
                r["logged_at"],
                r["entity"],
                r["alias"],
                r["status"],
                r["bundle_id"],
                r["as_of"],
                r["known_at"],
                feats,
                r["score"],
                r["label"],
                r["error_code"],
            )
