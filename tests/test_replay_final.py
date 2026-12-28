"""Воспроизводимость повторного прогона и итогового отчёта."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_final_recheck(tmp_path: Path) -> None:
    out = tmp_path / "final"
    cmd = [sys.executable, "-B", "-m", "tools.replay_final", "--out", str(out)]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    for name in (
        "main-combined.json",
        "main-combined.csv",
        "summary.json",
        "stale.json",
        "stale.csv",
        "recheck-validation.json",
        "remaining-uuids.json",
    ):
        assert (out / name).read_bytes() == (
            ROOT / "reports" / "final" / name
        ).read_bytes()
    assert len(list(out.iterdir())) == 7
    historical = tmp_path / "historical"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tools.replay_combined",
            "--out",
            str(historical),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    old = json.loads((historical / "main-combined.json").read_bytes())
    new = json.loads((out / "main-combined.json").read_bytes())
    assert old["summary"]["structured_valid"] == 260
    assert new["summary"]["structured_valid"] == 282
    assert new["summary"]["manual_review"] == 18
    assert new["summary"]["actions"] == {
        "contact_client": 108,
        "request_documents": 84,
        "no_urgency": 54,
        "verify_payment": 36,
        "review": 18,
    }
    changed = [
        (a, b)
        for a, b in zip(old["requests"], new["requests"], strict=True)
        if a != b
    ]
    assert len(changed) == 22
    assert all(
        not a["structured_valid"] and b["structured_valid"] for a, b in changed
    )
    assert all(
        b["evidence"]["previous_evidence"] == a["evidence"] for a, b in changed
    )
    assert all(
        r["warnings"] == ["unknown_nominal"]
        for r in new["requests"]
        if not r["structured_valid"]
    )


def test_recheck_corrupted_evidence(tmp_path: Path) -> None:
    journal = tmp_path / "groq.jsonl"
    journal.write_bytes(b"corrupted")
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from pathlib import Path; import sys; "
            "from tools.replay_final import load_evidence; "
            "load_evidence(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
    )
    assert result.returncode != 0
    assert b"ValueError" in result.stderr
