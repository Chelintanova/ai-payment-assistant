import json
import sys
from pathlib import Path

import httpx
import pytest

from app.__main__ import main
from app.input_data import load_input
from app.model import ProviderGuard, complete, demo
from app.report import Journal
from app.rules import Action, analyze

INPUT = Path(__file__).resolve().parents[1] / "Заявки.json"


@pytest.mark.parametrize(
    "error,limit", [(503, 2), (429, 1), (401, 1), (403, 1), (0, 2)]
)
def test_full_outage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: int, limit: int
) -> None:
    calls = 0

    def fail(
        self: httpx.Client, request: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert calls <= limit
        if not error:
            raise httpx.ReadTimeout("test")
        return httpx.Response(error, request=request)

    monkeypatch.setattr(httpx.Client, "send", fail)
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    path = tmp_path / "log"
    out = tmp_path / "out"
    args = ["app", str(INPUT), "--journal", str(path), "-o", str(out)]
    monkeypatch.setattr(
        sys,
        "argv",
        args
        + [
            "--live",
            "--model",
            "test",
            "--base-url",
            "https://example.invalid",
        ],
    )
    main()
    assert calls == limit
    original = out.read_bytes()
    rows = json.loads(original)["requests"]
    facts, _ = analyze(load_input(INPUT))
    assert len(rows) == 300
    assert sum("provider_failed" in r["warnings"] for r in rows) == 1
    assert sum("provider_skipped" in r["warnings"] for r in rows) == 281
    for r, f in zip(rows, facts, strict=True):
        assert r["action"] == Action.REVIEW
        assert r["client_debt_minor"] == f.client_debt_minor
        assert r["uncovered_minor"] == f.uncovered_minor
        assert r["source_ids"] == list(f.record_ids)
    raw = path.read_bytes()
    header, failed, *skips = map(json.loads, raw.splitlines())
    assert failed["response"] is None and failed["provider_failure"]
    assert len(skips) == 281
    assert all(set(x) == {"event", "uuid", "key_sha256"} for x in skips)
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(sys, "argv", args + ["--replay"])
    main()
    assert original == out.read_bytes() and raw == path.read_bytes()
    assert calls == limit


def test_cache_and_resume(tmp_path: Path) -> None:
    facts, _ = analyze(load_input(INPUT))
    a, b, c, d = [f for f in facts if not f.warnings][:4]
    path = tmp_path / "log"
    config = {"mode": "live", "model": "test"}
    calls = []
    replies = iter([demo(c), None, demo(b), "{", demo(d)])

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raw = next(replies)
        if raw is None:
            return httpx.Response(429)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": raw}}]}
        )

    with httpx.Client(
        base_url="https://example.invalid",
        transport=httpx.MockTransport(handle),
    ) as client:
        log = Journal(path, config)
        cached = log.answer(c, client)
        with pytest.raises(ValueError):
            log.answer(a, client)
        with pytest.raises(ValueError):
            log.answer(b, client)
        assert log.answer(c, client) == cached
        assert len(calls) == 2
        log = Journal(path, config)
        with pytest.raises(ValueError):
            log.answer(a, client)
        recovered = log.answer(b, client)
        assert Journal(path, None).answer(b, None) == recovered
        assert len(calls) == 3
        with pytest.raises(ValueError):
            log.answer(d, client)
        assert not log.guard.stopped
        assert complete(client, {}) == demo(d)
        assert len(calls) == 5


def test_transient_recovery() -> None:
    guard = ProviderGuard()
    statuses = iter([503, 200, 200])

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            next(statuses), json={"choices": [{"message": {"content": "ok"}}]}
        )

    with httpx.Client(
        base_url="https://example.invalid",
        transport=httpx.MockTransport(handle),
    ) as client:
        assert complete(client, {}, guard) == "ok"
        assert complete(client, {}, guard) == "ok"
        assert guard.stopped is None
