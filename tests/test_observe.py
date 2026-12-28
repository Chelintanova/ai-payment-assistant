import json
import sys
from pathlib import Path

import httpx
import pytest

from app.__main__ import main
from app.health import main as health
from app.observe import stats

SRC = Path(__file__).resolve().parents[1] / "Заявки.json"


def test_preflight(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        httpx.Client, "send", lambda *a, **kw: pytest.fail("network")
    )
    args = [
        "health",
        str(SRC),
        "--mode",
        "live",
        "--base-url",
        "https://test.invalid",
        "--model",
        "fake",
    ]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        health()
    assert not json.loads(capsys.readouterr().out)["config_ok"]
    monkeypatch.setenv("OPENAI_API_KEY", "secret-test")
    health()
    state = json.loads(capsys.readouterr().out)
    assert state["ready"] and state["provider"] == "not_checked"
    assert "secret-test" not in str(state)
    monkeypatch.setattr(sys, "argv", ["health", "missing.json"])
    with pytest.raises(SystemExit):
        health()
    assert not json.loads(capsys.readouterr().out)["input_ok"]


def test_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(
        self: httpx.Client, request: httpx.Request, **kw: object
    ) -> httpx.Response:
        return httpx.Response(503, text="private-body")

    monkeypatch.setattr(httpx.Client, "send", fail)
    monkeypatch.setenv("OPENAI_API_KEY", "secret-test")
    out = tmp_path / "output"
    metrics = tmp_path / "metrics"
    args = [
        "app",
        str(SRC),
        "--journal",
        str(tmp_path / "log"),
        "-o",
        str(out),
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        args
        + [
            "--live",
            "--base-url",
            "https://test.invalid",
            "--model",
            "fake",
            "--log-json",
            "--metrics",
            str(metrics),
        ],
    )
    main()
    raw = capsys.readouterr().err
    lines = list(map(json.loads, raw.splitlines()))
    data = json.loads(metrics.read_bytes())
    for secret in [
        "private-body",
        "secret-test",
        "5383067",
        "Номер электронной",
        "messages",
        "comments",
    ]:
        assert secret not in raw + str(data)
    assert len(lines) == data["overall"]["count"] == 300
    assert data["application_latency"]["count"] == 300
    assert sum(data["application_outcomes"].values()) == 300
    assert {r["run_id"] for r in lines} == {data["run_id"]}
    assert data["events"] == dict(
        http_attempt=2, http_503=2, manual_review=300, breaker_open=1
    )
    assert data["sources"] == dict(input=18, live=1, breaker=281)
    original = out.read_bytes()
    rows = json.loads(original)["requests"]
    assert [r["request_uuid"] for r in rows] == [
        r["request_uuid"] for r in lines
    ]
    assert all(r["request_uuid"] not in str(data) for r in rows)
    monkeypatch.setattr(sys, "argv", args + ["--replay"])
    main()
    assert original == out.read_bytes()
    assert not capsys.readouterr().err


def test_stats() -> None:
    s = stats(list(map(float, range(1, 21))))
    assert (s["mean_ms"], s["p50_ms"], s["p95_ms"]) == (10.5, 10, 19)
    assert stats([1.0])["p95_ms"] is None
