"""Independent offline regression test of actual archived responses."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_real_combined_evidence(tmp_path: Path) -> None:
    out = tmp_path / "combined"
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "tools.replay_combined",
        "--out",
        str(out),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    first = {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in (
            "actual-app-validation.json",
            "summary.json",
            "main-combined.json",
            "main-combined.csv",
            "stale.csv",
            "stale.json",
            "remaining-uuids.json",
            "groq-v2-imported.jsonl",
        )
    }
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    assert first == {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in first
    }
    baseline = json.loads(
        (ROOT / "evidence" / "historical-report-sha256.json").read_bytes()
    )
    for name, digest in first.items():
        assert digest == baseline["combined/" + name]
    for name in first:
        if name.endswith(".json"):
            raw = (out / name).read_bytes()
            assert (
                raw
                == json.dumps(
                    json.loads(raw), ensure_ascii=False, indent=2
                ).encode()
            )
    report = json.loads((out / "main-combined.json").read_bytes())
    rows = report["requests"]
    assert len(rows) == len({r["request_uuid"] for r in rows}) == 300
    assert report["summary"]["structured_valid"] == 260
    assert report["summary"]["groq_v2_actual"] == 20
    assert report["summary"]["historical_preview_actual"] == 240
    assert report["summary"]["unattempted"] == 5
    assert report["summary"]["manual_review"] == 40
    remaining = json.loads((out / "remaining-uuids.json").read_bytes())
    assert len(remaining) == len(set(remaining)) == 5
    assert [
        r["request_uuid"]
        for r in rows
        if r["evidence"]["status"] == "unattempted"
    ] == remaining
    for r in rows:
        if r["structured_valid"]:
            assert r["llm_wording_validated"] is False
            assert r["explanation_source"] == "python"
        elif r["evidence"]["status"] == "unattempted":
            assert r["warnings"] == ["llm_unattempted"]
            assert r["provider"] is None
            assert r["action"] == "review"
    assert rows[2]["explanation"] == "Срок наступил, долг клиента остаётся."
    assert rows[20]["action"] == "verify_payment"
    assert "Банк не подтверждает" in rows[20]["explanation"]

    invalid = [r for r in rows if r["evidence"]["status"] == "invalid_answer"]
    assert len(invalid) == 1 and invalid[0] == rows[293]
    assert invalid[0]["action"] == "review"
    assert invalid[0]["provider"] == "gemini"
    assert invalid[0]["warnings"] == ["missing_or_invalid_answer"]
    assert not invalid[0]["structured_valid"]
