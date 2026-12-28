import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.cli import parse_cli
from app.csv_report import render_csv

ROOT = Path(__file__).resolve().parents[1]


def rows(raw: bytes) -> list[dict[str, str]]:
    return list(
        csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter=";")
    )


def test_csv_money_and_untrusted_text() -> None:
    result = {
        "currency": "RUB",
        "requests": [
            {
                "request_uuid": "uuid-1",
                "request_number": "=1+1",
                "client_debt_minor": 5383067,
                "uncovered_minor": 0,
                "source_ids": ["erp-1"],
                "warnings": [],
            },
            {
                "request_uuid": "uuid-2",
                "client_debt_minor": None,
                "uncovered_minor": None,
                "action": "review",
                "warnings": ["unknown_nominal"],
            },
        ],
    }
    raw = render_csv(result)
    assert raw == render_csv(result)
    first, second = rows(raw)
    assert first["request_number"] == "'=1+1"
    assert first["client_debt_minor"] == "5383067"
    assert first["client_debt"] == "53830,67"
    assert first["uncovered"] == "0,00"
    assert first["source_ids_count"] == "1"
    assert second["client_debt"] == second["uncovered"] == ""
    assert second["action"] == "review"
    assert json.loads(second["warnings"]) == ["unknown_nominal"]


def test_csv_created_in_demo_and_replay(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    journal = tmp_path / "journal.jsonl"
    cmd = [
        sys.executable,
        "-m",
        "app",
        str(ROOT / "Заявки.json"),
        "--journal",
        str(journal),
        "-o",
        str(output),
    ]
    subprocess.run(cmd + ["--demo"], cwd=ROOT, check=True, capture_output=True)
    raw = output.with_suffix(".csv").read_bytes()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert raw == render_csv(report)
    assert len(rows(raw)) == 300
    assert (
        rows(raw)[0]["request_number"]
        == report["requests"][0]["request_number"]
    )
    subprocess.run(
        cmd + ["--replay"], cwd=ROOT, check=True, capture_output=True
    )
    assert raw == output.with_suffix(".csv").read_bytes()


def test_csv_output_collision_and_foreign_file(tmp_path: Path) -> None:
    original = tmp_path / "report.csv"
    original.write_bytes(b"untouched")
    cmd = [
        str(ROOT / "Заявки.json"),
        "--journal",
        str(tmp_path / "journal.jsonl"),
        "-o",
        str(tmp_path / "report.json"),
        "--demo",
    ]
    with pytest.raises(SystemExit):
        parse_cli(cmd)
    assert original.read_bytes() == b"untouched"
    with pytest.raises(SystemExit):
        parse_cli(cmd + ["--metrics", str(original)])
    assert original.read_bytes() == b"untouched"
