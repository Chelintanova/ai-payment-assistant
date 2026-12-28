import json
import sys
from pathlib import Path

import httpx
import pytest

from app.__main__ import main
from app.health import main as health
from app.input_data import load_input
from app.model import demo
from app.providers import GEMINI, GROQ
from app.report import Journal, report
from app.rules import analyze

SRC = Path(__file__).resolve().parents[1] / "Заявки.json"


@pytest.mark.parametrize("kind", ["conflict", "bad_failure"])
def test_journal_conflict(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "log"
    data = load_input(SRC)
    log = Journal(path, {"mode": "demo", "model": "test"})
    first = report(data, log)["requests"]
    lines = path.read_bytes().splitlines()
    entry = json.loads(lines[1])
    if kind == "conflict":
        lines.insert(1, json.dumps(dict(entry, response=None)).encode())
    else:
        lines[1] = json.dumps(dict(entry, provider_failure=["503"])).encode()
    path.write_bytes(b"\n".join(lines))
    snapshot = path.read_bytes()
    replay = report(data, Journal(path, None))["requests"]
    assert replay[0]["warnings"] == ["missing_or_invalid_answer"]
    assert first[1:] == replay[1:]
    assert path.read_bytes() == snapshot


@pytest.mark.parametrize("kind", ["unicode", "length"])
def test_bad_completion(tmp_path: Path, kind: str) -> None:
    data = load_input(SRC)
    f = analyze(data)[0][0]
    path = tmp_path / "log"

    choice_text = demo(f) if kind == "length" else "\ud800"

    def send(request: httpx.Request) -> httpx.Response:
        choice = {
            "finish_reason": "length" if kind == "length" else "stop",
            "message": {"content": choice_text},
        }
        return httpx.Response(200, content=json.dumps({"choices": [choice]}))

    with httpx.Client(
        transport=httpx.MockTransport(send), base_url=GROQ.url
    ) as client:
        result = report(data, Journal(path, GROQ.header()), client)
    assert len(result["requests"]) == 300
    assert result["requests"][0]["action"] == "review"
    saved = json.loads(path.read_bytes().splitlines()[1])
    assert saved["response"] == choice_text
    assert result == report(data, Journal(path, None))


def test_duplicate_ids(tmp_path: Path) -> None:
    data = load_input(SRC)
    a, b = analyze(data)[0][:2]
    a.comments[0].comment_id = b.comments[0].comment_id
    facts, _ = analyze(data)
    assert all("ambiguous_source_id" in f.warnings for f in facts[:2])
    assert facts[0].client_debt_minor == a.client_debt_minor
    assert not facts[2].warnings
    data.requests.append(data.requests[0])
    path = tmp_path / "data"
    path.write_text(data.model_dump_json(), encoding="utf8")
    loaded = load_input(path)
    facts, _ = analyze(loaded)
    assert len(facts) == 301
    assert all(
        "duplicate_request_uuid" in f.warnings
        and f.client_debt_minor is None
        and f.uncovered_minor is None
        for f in (facts[0], facts[-1])
    )
    assert not facts[2].warnings


@pytest.mark.parametrize("kind", ["keys", "legacy", "hardlink"])
def test_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setattr(
        httpx.Client, "send", lambda *a, **kw: pytest.fail("HTTP")
    )
    monkeypatch.setenv(GEMINI.env, "offline")
    monkeypatch.setenv(GROQ.env, "offline" if kind == "keys" else "distinct")
    path = tmp_path / "data"
    path.write_bytes(SRC.read_bytes())
    out = tmp_path / "out"
    log = tmp_path / "log"
    args = ["--provider", "groq"]
    if kind == "hardlink":
        out.hardlink_to(path)
    elif kind == "legacy":
        args = ["--base-url", GEMINI.url, "--model", "test"]
    if kind != "hardlink":
        monkeypatch.setattr(
            sys, "argv", ["health", str(path), "--mode", "live", *args]
        )
        with pytest.raises(SystemExit) as code:
            health()
        assert code.value.code == 1
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "app",
            str(path),
            "--live",
            *args,
            "-o",
            str(out),
            "--journal",
            str(log),
        ]
        + (["--confirm-free"] if kind != "legacy" else []),
    )
    with pytest.raises(SystemExit) as code:
        main()
    assert code.value.code == 2
    assert path.read_bytes() == SRC.read_bytes() and not log.exists()
