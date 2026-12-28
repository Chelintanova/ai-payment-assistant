import json
import sys
from hashlib import sha256
from pathlib import Path

import httpx
import pytest

from app.__main__ import main
from app.health import main as health
from app.input_data import load_input
from app.model import SYSTEM, demo, prompt
from app.providers import GEMINI, GROQ, V2, explain, payload_for
from app.report import Journal
from app.rules import analyze

SRC = Path(__file__).resolve().parents[1] / "Заявки.json"
FACTS = analyze(load_input(SRC))[0]


def test_profiles(tmp_path: Path) -> None:
    assert sha256(V2.encode()).hexdigest() == (
        "5f051f0e1d542c6768bfbbe34ed965d40761a5cb8c4085937ca78709d1944b3c"
    )
    f = FACTS[0]
    assert payload_for(f, GEMINI.header()) == prompt(f, GEMINI.model)
    v2 = payload_for(f, GROQ.header())
    assert v2["messages"][0]["content"] == SYSTEM.replace(
        "Приоритет:", V2 + "Приоритет:"
    )
    assert v2["max_completion_tokens"] == 2048
    path = tmp_path / "journal"
    Journal(path, GROQ.header())
    with pytest.raises(ValueError):
        Journal(path, GEMINI.header())
    with pytest.raises(ValueError):
        Journal(path, dict(mode="live", model=GROQ.model))


@pytest.mark.parametrize(
    "status,second",
    [(503, 503), (503, 200), (429, 0), (401, 0), (200, 0), (400, 0)],
)
def test_profile_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
    second: int,
) -> None:
    calls: list[str] = []

    def send(
        self: httpx.Client, request: httpx.Request, **kw: object
    ) -> httpx.Response:
        profile = GROQ if not calls else GEMINI
        calls.append(profile.name)
        assert len(calls) <= 2
        assert str(request.url) == profile.url + "chat/completions"
        assert (
            request.headers["Authorization"]
            == "Bearer offline-" + profile.name
        )
        assert json.loads(request.content) == json.loads(
            json.dumps(payload_for(FACTS[0], profile.header()))
        )
        code = status if profile == GROQ else second
        text = demo(FACTS[0]) if profile == GEMINI else "broken"
        return httpx.Response(
            code, json={"choices": [{"message": {"content": text}}]}
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    for p in (GROQ, GEMINI):
        monkeypatch.setenv(p.env, "offline-" + p.name)
    out = tmp_path / "out"
    metrics = tmp_path / "metrics"
    args = [
        "app",
        str(SRC),
        "--journal",
        str(tmp_path / "primary"),
        "-o",
        str(out),
        "--backup-gemini",
        str(tmp_path / "backup"),
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        args
        + [
            "--live",
            "--provider",
            "groq",
            "--confirm-free",
            "--metrics",
            str(metrics),
            "--log-json",
        ],
    )
    main()
    raw = out.read_bytes()
    rows = json.loads(raw)["requests"]
    assert len(rows) == 300
    assert len(calls) == 1 + bool(second)
    assert sum(r["structured_valid"] for r in rows) == int(second == 200)
    assert rows[0]["fallback"] == bool(second)
    if second:
        assert rows[0]["provider"] == "gemini"
        assert rows[0]["primary_status"] == "HTTP 503"
    logs = capsys.readouterr().err
    assert ("fallback_gemini" in logs) == bool(second)
    assert "offline-" not in logs + metrics.read_text(encoding="utf8")
    assert json.loads(metrics.read_bytes())["events"]["http_attempt"] == len(
        calls
    )
    telemetry = json.loads(metrics.read_bytes())
    assert telemetry["application_latency"]["count"] == 300
    assert sum(telemetry["application_outcomes"].values()) == 300
    assert (
        sum(
            v["count"]
            for v in telemetry[
                "application_latency_by_final_provider"
            ].values()
        )
        == 300
    )
    for p in (GROQ, GEMINI):
        monkeypatch.delenv(p.env)
    monkeypatch.setattr(sys, "argv", args + ["--replay"])
    main()
    assert raw == out.read_bytes()
    assert len(calls) == 1 + bool(second)


@pytest.mark.parametrize(
    "position,text",
    [
        (210, "Срок просрочен."),
        (1, "Мы должны клиенту."),
        (8, "Нужна проверка."),
    ],
)
def test_wording(tmp_path: Path, position: int, text: str) -> None:
    from app.report import report

    f = FACTS[position]
    data = load_input(SRC)
    answer = json.loads(demo(f))
    answer["explanation"] = text
    path = tmp_path / "raw"
    Journal(path, GROQ.header())
    entry = dict(
        id=str(f.request.request_uuid),
        request=payload_for(f, GROQ.header()),
        response=json.dumps(answer, ensure_ascii=False),
    )
    with path.open("a", encoding="utf8") as stream:
        print(json.dumps(entry, ensure_ascii=False), file=stream)
    row = report(data, Journal(path, None))["requests"][position]
    assert row["structured_valid"] and not row["llm_wording_validated"]
    assert text in path.read_text(encoding="utf8")
    assert text not in row["explanation"]
    if position == 8:
        assert "заявление о полной оплате" in row["explanation"]


def test_factor() -> None:
    f = next(
        f
        for f in FACTS
        if not f.warnings
        and f.client_debt_minor
        and f.client_debt_minor > 0
        and f.uncovered_minor == 0
    )
    assert "покрыты, долг клиента остаётся" in explain(f, None)


def test_health(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-google")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["health", str(SRC), "--mode", "live", "--provider", "groq"],
    )
    with pytest.raises(SystemExit):
        health()
    assert not json.loads(capsys.readouterr().out)["ready"]
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    health()
    state = json.loads(capsys.readouterr().out)
    assert state["ready"] and state["billing"] == "not_checked"


def test_isolated_rejection_and_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.report import report

    sent: list[int] = []
    waits: list[float] = []

    def send(request: httpx.Request) -> httpx.Response:
        i = len(sent)
        sent.append(i)
        content = demo(FACTS[i]) if i else "{}"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    monkeypatch.setattr("app.report.sleep", waits.append)
    path = tmp_path / "raw"
    log = Journal(path, GROQ.header())
    log.remaining = 2
    d = load_input(SRC)
    with httpx.Client(
        transport=httpx.MockTransport(send), base_url=GROQ.url
    ) as client:
        rows = report(d, log, client)
        assert len(sent) == 2 and len(waits) == 1 and waits[0] > 60
        assert rows["requests"][0]["action"] == "review"
        assert rows["requests"][1]["structured_valid"]
        assert rows["requests"][2]["warnings"] == ["limit_skipped"]
        assert report(d, Journal(path, None)) == rows
        resumed = report(d, Journal(path, GROQ.header()), client)
        assert len(sent) == 3 and resumed["requests"][2]["structured_valid"]
        assert report(d, Journal(path, None)) == resumed


def test_no_implicit_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-google")

    def send(
        self: httpx.Client, request: httpx.Request, **kw: object
    ) -> httpx.Response:
        assert request.url.host == "api.groq.com"
        return httpx.Response(503)

    monkeypatch.setattr(httpx.Client, "send", send)
    out = tmp_path / "output"
    args = [
        "app",
        str(SRC),
        "--live",
        "--provider",
        "groq",
        "--journal",
        str(tmp_path / "g"),
        "-o",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        main()
    monkeypatch.setattr(sys, "argv", args + ["--confirm-free"])
    main()
    rows = json.loads(out.read_bytes())["requests"]
    assert len(rows) == 300 and all(
        r["action"] == "review" and not r["fallback"] for r in rows
    )


def test_selected_uuid_preserves_full_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = FACTS[6]
    assert not f.warnings
    selected = str(f.request.request_uuid)
    path = tmp_path / "selection.json"
    path.write_text(json.dumps([selected]), encoding="utf8")
    out = tmp_path / "output"
    calls: list[str] = []

    def send(
        self: httpx.Client, request: httpx.Request, **kw: object
    ) -> httpx.Response:
        assert json.loads(request.content) == json.loads(
            json.dumps(payload_for(f, GROQ.header()))
        )
        calls.append(selected)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": demo(f)}}]}
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    args = [
        "app",
        str(SRC),
        "--journal",
        str(tmp_path / "journal"),
        "--only-uuid-file",
        str(path),
        "-o",
        str(out),
    ]
    monkeypatch.setattr(
        sys, "argv", args + ["--live", "--provider", "groq", "--confirm-free"]
    )
    main()
    raw = out.read_bytes()
    rows = json.loads(raw)["requests"]
    assert calls == [selected]
    assert len(rows) == 300
    assert rows[6]["structured_valid"]
    assert rows[0]["warnings"] == ["outside_selection"]
    assert rows[0]["provider"] is None
    assert rows[0]["client_debt_minor"] == FACTS[0].client_debt_minor
    assert rows[0]["uncovered_minor"] == FACTS[0].uncovered_minor
    assert rows[0]["action"] == "review"
    monkeypatch.setattr(sys, "argv", args + ["--replay"])
    main()
    assert out.read_bytes() == raw
    assert calls == [selected]
    path.write_text(json.dumps([selected, selected]), encoding="utf8")
    monkeypatch.setattr(
        sys, "argv", args + ["--live", "--provider", "groq", "--confirm-free"]
    )
    with pytest.raises(SystemExit):
        main()
    assert calls == [selected]
