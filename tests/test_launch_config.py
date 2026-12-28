from pathlib import Path

import httpx
import pytest

from app.cli import parse_cli, prepare_run

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Заявки.json"


def options(tmp_path: Path) -> list[str]:
    return [
        str(SRC),
        "--journal",
        str(tmp_path / "journal.jsonl"),
        "-o",
        str(tmp_path / "report.json"),
    ]


def test_parse_and_prepare_demo(tmp_path: Path) -> None:
    config = parse_cli(options(tmp_path) + ["--demo"])
    assert len(config.data.requests) == 300
    assert config.args.demo and config.selected is None
    assert not config.args.journal.exists()
    with prepare_run(config) as resources:
        assert resources.client is None and resources.backup is None
        assert resources.journal.header == {
            "mode": "demo",
            "model": "synthetic-v1",
        }


@pytest.mark.parametrize("modes", [[], ["--demo", "--replay"]])
def test_mutually_exclusive_modes(tmp_path: Path, modes: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        parse_cli(options(tmp_path) + modes)
    assert exc.value.code == 2
    assert not (tmp_path / "journal.jsonl").exists()


def test_prepare_profile_clients_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("OPENAI_API_KEY", "test-gemini")
    monkeypatch.setattr(
        httpx.Client, "send", lambda *a, **k: pytest.fail("HTTP")
    )
    config = parse_cli(
        options(tmp_path)
        + [
            "--live",
            "--provider",
            "groq",
            "--confirm-free",
            "--backup-gemini",
            str(tmp_path / "backup.jsonl"),
        ]
    )
    with prepare_run(config) as resources:
        primary, backup = resources.client, resources.backup_client
        assert primary is not None and backup is not None
        assert not primary.is_closed and not backup.is_closed
        assert primary.base_url.host == "api.groq.com"
        assert backup.base_url.host == "generativelanguage.googleapis.com"
    assert primary.is_closed and backup.is_closed
