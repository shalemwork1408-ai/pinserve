import json

from helpers import V1, V1_U1_SCORE
from pinserve.cli import main


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr().out
    return code, (json.loads(out) if out.strip() else None)


def test_end_to_end_cli(tmp_path, capsys):
    db = str(tmp_path / "p.db")
    manifest = tmp_path / "bundle.json"
    manifest.write_text(json.dumps(V1))
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "\n".join(
            json.dumps(
                {"entity": "u1", "feature": f, "value": v, "event_ts": 500, "ingest_ts": 500}
            )
            for f, v in (("age", 30), ("income", 52000), ("tenure", 24))
        )
    )

    assert run(capsys, "ingest", "--db", db, str(rows)) == (0, {"ingested": 3})
    code, registered = run(capsys, "register", "--db", db, str(manifest))
    assert code == 0
    bundle_id = registered["bundle_id"]
    assert run(capsys, "activate", "--db", db, "production", bundle_id)[0] == 0

    code, out = run(capsys, "predict", "--db", db, "--entity", "u1", "--as-of", "1000")
    assert code == 0 and out["score"] == V1_U1_SCORE
    assert out["provenance"]["bundle_id"] == bundle_id

    code, out = run(capsys, "predict", "--db", db, "--entity", "ghost", "--as-of", "1000")
    assert code == 2 and out["error"]["code"] == "missing_feature"

    code, out = run(capsys, "replay", "--db", db)
    assert code == 0 and out == {"ok": True, "checked": 1, "mismatches": [], "rejected_skipped": 1}


def test_bad_input_exits_3(tmp_path, capsys):
    code = main(["register", "--db", str(tmp_path / "p.db"), str(tmp_path / "missing.json")])
    assert code == 3
    assert "pinserve:" in capsys.readouterr().err
