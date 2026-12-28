import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest


def test_cli_help() -> None:
    """Проверяет вывод справки при запуске пакета из корня проекта."""
    result = subprocess.run(
        [sys.executable, "-m", "app", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert b"--help" in result.stdout


@pytest.mark.parametrize("filename", ["Заявки.json", "Устаревшие данные.json"])
def test_cli_repeat_and_replay(tmp_path: Path, filename: str) -> None:
    output = tmp_path / "out.json"
    log = tmp_path / "log.jsonl"

    def run(mode: str) -> tuple[bytes, bytes]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "app",
                filename,
                mode,
                "--journal",
                str(log),
                "-o",
                str(output),
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )
        return output.read_bytes(), log.read_bytes()

    first = run("--demo")
    assert first == run("--demo") == run("--replay")
    result = json.loads(first[0])
    rows = result["requests"]
    assert len(rows) == len({r["request_uuid"] for r in rows}) == 300
    assert len(result["unlinked_comment_ids"]) == 15
    assert result["mode"] == "demo"
    if filename == "Заявки.json":
        assert len(first[1].splitlines()) == 283
        assert Counter(r["action"] for r in rows) == {
            "review": 18,
            "no_urgency": 54,
            "contact_client": 108,
            "request_documents": 84,
            "verify_payment": 36,
        }
    else:
        assert len(first[1].splitlines()) == 1
        assert all(
            r["action"] == "review" and "stale_bank" in r["warnings"]
            for r in rows
        )
