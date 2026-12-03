"""Command line: ingest rows, register and activate bundles, predict, replay.

Exit codes: 0 success; 1 replay found mismatches; 2 a typed pinserve error (JSON on stdout);
3 bad usage or input.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from . import __version__
from .bundle import Bundle
from .db import Database
from .errors import PinserveError
from .records import DEFAULT_ALIAS, Request
from .service import InferenceService
from .skew import replay
from .store import FeatureRow


def _emit(obj: Any) -> None:
    print(json.dumps(obj, sort_keys=True, indent=2))


def _response_dict(response: Any) -> dict[str, Any]:
    p = response.provenance
    return {
        "score": response.score,
        "label": response.label,
        "cache_hit": response.cache_hit,
        "provenance": {
            "bundle_id": p.bundle_id,
            "bundle": f"{p.bundle_name}@{p.bundle_version}",
            "as_of": p.as_of,
            "known_at": p.known_at,
            "features": [f.to_json() for f in p.features],
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pinserve", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"pinserve {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_db(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--db", required=True, help="path to the SQLite database file")
        return p

    p = with_db(sub.add_parser("ingest", help="append feature rows from a JSON-lines file"))
    p.add_argument(
        "rows",
        help='lines like {"entity":"u1","feature":"age","value":30,'
        '"event_ts":1000,"ingest_ts":1000}',
    )
    p = with_db(sub.add_parser("register", help="register a bundle manifest (JSON file)"))
    p.add_argument("manifest")
    p = with_db(sub.add_parser("activate", help="point an alias at a registered bundle"))
    p.add_argument("alias")
    p.add_argument("bundle_id")
    p = with_db(sub.add_parser("predict", help="score one entity"))
    p.add_argument("--entity", required=True)
    p.add_argument("--alias", default=DEFAULT_ALIAS)
    p.add_argument("--as-of", type=int, default=None)
    p.add_argument("--known-at", type=int, default=None)
    with_db(sub.add_parser("replay", help="recompute the serving log offline and compare"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    db = Database(args.db)
    try:
        service = InferenceService(db)
        if args.command == "ingest":
            with open(args.rows, encoding="utf-8") as fh:
                rows = [FeatureRow(**json.loads(line)) for line in fh if line.strip()]
            _emit({"ingested": service.store.append(rows)})
        elif args.command == "register":
            with open(args.manifest, encoding="utf-8") as fh:
                bundle = Bundle.from_manifest(json.load(fh))
            _emit({"bundle_id": service.registry.register(bundle)})
        elif args.command == "activate":
            service.registry.activate(args.alias, args.bundle_id)
            _emit({"alias": args.alias, "bundle_id": args.bundle_id})
        elif args.command == "predict":
            request = Request(args.entity, args.alias, args.as_of, args.known_at)
            _emit(_response_dict(service.predict(request)))
        else:
            report = replay(db)
            _emit(report.to_dict())
            return 0 if report.ok else 1
    except PinserveError as exc:
        _emit({"error": exc.to_dict()})
        return 2
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"pinserve: {exc}", file=sys.stderr)
        return 3
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
