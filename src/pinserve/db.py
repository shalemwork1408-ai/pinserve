"""One SQLite connection, one lock, one schema.

SQLite gives us atomic, crash-safe commits, so pinserve does not implement its own storage.
Every public store method takes ``db.lock`` and commits before returning; callers never hold a
transaction open across a call into another component.
"""

from __future__ import annotations

import sqlite3
import threading

SCHEMA = """
CREATE TABLE IF NOT EXISTS feature_rows (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    entity     TEXT    NOT NULL,
    feature    TEXT    NOT NULL,
    value      INTEGER NOT NULL,
    event_ts   INTEGER NOT NULL,
    ingest_ts  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS feature_rows_lookup
    ON feature_rows (entity, feature, event_ts, ingest_ts, seq);

CREATE TABLE IF NOT EXISTS bundles (
    bundle_id TEXT PRIMARY KEY,
    manifest  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS aliases (
    alias     TEXT PRIMARY KEY,
    bundle_id TEXT NOT NULL REFERENCES bundles (bundle_id)
);

CREATE TABLE IF NOT EXISTS serving_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at     INTEGER NOT NULL,
    entity        TEXT    NOT NULL,
    alias         TEXT    NOT NULL,
    status        TEXT    NOT NULL CHECK (status IN ('ok', 'error')),
    bundle_id     TEXT,
    as_of         INTEGER,
    known_at      INTEGER,
    features      TEXT,
    score         INTEGER,
    label         INTEGER,
    error_code    TEXT,
    error_detail  TEXT
);
"""


class Database:
    def __init__(self, path: str = ":memory:") -> None:
        self.path = path
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        if path != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")
            # FULL: a committed transaction survives power loss, not just a process crash.
            self.conn.execute("PRAGMA synchronous = FULL")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        with self.lock:
            self.conn.close()
