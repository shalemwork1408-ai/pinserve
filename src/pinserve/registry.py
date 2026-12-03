"""Bundle registry with atomic alias switching.

Bundles are immutable and content-addressed. An alias (``production``) is the only mutable thing:
a single row pointing at a bundle id. ``activate`` is one SQL statement, so a reader sees the old
bundle or the new one, never a mixture. Callers must call ``resolve`` once per request and keep the
returned ``Bundle`` object (ADR-0001); resolving again mid-request is exactly the bug this design
exists to prevent.
"""

from __future__ import annotations

import json

from .bundle import Bundle
from .canonical import canonical_json, digest
from .db import Database
from .errors import BundleIntegrityError, UnknownAlias, UnknownBundle


class BundleRegistry:
    def __init__(self, db: Database) -> None:
        self._db = db
        self._cache: dict[str, Bundle] = {}

    def register(self, bundle: Bundle) -> str:
        bundle_id = bundle.bundle_id
        with self._db.lock:
            self._db.conn.execute(
                "INSERT OR IGNORE INTO bundles (bundle_id, manifest) VALUES (?, ?)",
                (bundle_id, canonical_json(bundle.manifest())),
            )
        self._cache[bundle_id] = bundle
        return bundle_id

    def get(self, bundle_id: str) -> Bundle:
        cached = self._cache.get(bundle_id)
        if cached is not None:
            return cached
        with self._db.lock:
            row = self._db.conn.execute(
                "SELECT manifest FROM bundles WHERE bundle_id = ?", (bundle_id,)
            ).fetchone()
        if row is None:
            raise UnknownBundle(bundle_id)
        manifest = json.loads(row["manifest"])
        actual = digest(manifest)
        if actual != bundle_id:
            raise BundleIntegrityError(bundle_id, actual)
        bundle = Bundle.from_manifest(manifest)
        self._cache[bundle_id] = bundle
        return bundle

    def activate(self, alias: str, bundle_id: str) -> None:
        self.get(bundle_id)  # must exist and verify before it can serve traffic
        with self._db.lock:
            self._db.conn.execute(
                "INSERT INTO aliases (alias, bundle_id) VALUES (?, ?)"
                " ON CONFLICT (alias) DO UPDATE SET bundle_id = excluded.bundle_id",
                (alias, bundle_id),
            )

    def resolve(self, alias: str) -> Bundle:
        with self._db.lock:
            row = self._db.conn.execute(
                "SELECT bundle_id FROM aliases WHERE alias = ?", (alias,)
            ).fetchone()
        if row is None:
            raise UnknownAlias(alias)
        return self.get(row["bundle_id"])
