"""Проверки планирования бюджета без настоящих вызовов LLM."""

import json
from pathlib import Path

import httpx
import pytest

from app.budget import SAFE_REQUEST_TOKENS, build_plan
from app.cli import parse_cli
from app.input_data import load_input
from app.providers import GROQ
from app.report import Journal, report
from app.rules import Action, analyze

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Заявки.json"


def test_budget_priorities_and_safe_limits() -> None:
    data = load_input(SRC)
    plan = build_plan(data, 100, 200_000, count=lambda _: 100)
    info = plan.summary()
    assert info["total"] == 300 and info["data_blocked"] == 18
    assert info["llm_candidates"] == 282
    assert 19 < info["planned_new_requests"] <= 100
    assert info["reserved_tokens"] <= 200_000
    assert info["planned_new_requests"] + info["deferred"] == 282
    facts, _ = analyze(data)
    lookup = {str(f.request.request_uuid): f for f in facts}
    assert all(
        lookup[uid].action()
        not in (Action.NO_URGENCY, Action.REQUEST_DOCUMENTS)
        for uid in plan.fresh_uuids
    )
    assert plan.test_uuid == plan.fresh_uuids[0]
    tiny = build_plan(data, 2, 5000, rules_first=True, count=lambda _: 100)
    assert tiny.summary()["rules_only"] == 138
    assert tiny.summary()["planned_new_requests"] == 2
    assert tiny.summary()["reserved_tokens"] <= 5000
    huge = build_plan(data, 100, 200_000, count=lambda _: SAFE_REQUEST_TOKENS)
    assert not huge.fresh_uuids and len(huge.oversize_uuids) == 282


def test_cached_answers_do_not_consume_budget() -> None:
    data = load_input(SRC)
    uid = str(data.requests[0].request_uuid)
    plan = build_plan(
        data,
        0,
        0,
        cached=lambda f: str(f.request.request_uuid) == uid,
        count=lambda _: 100,
    )
    assert plan.cached_uuids == (uid,)
    assert plan.test_uuid is None
    assert plan.summary()["reserved_tokens"] == 0
    assert uid in plan.selected


def test_bad_control_answer_stops_rest(tmp_path: Path) -> None:
    data = load_input(SRC)
    plan = build_plan(data, 3, 10_000, count=lambda _: 100)
    journal = Journal(tmp_path / "live.jsonl", GROQ.header())
    journal.remaining = len(plan.fresh_uuids)
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        user = json.loads(payload["messages"][1]["content"])
        calls.append(user["request_uuid"])
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "{}"}}]}
        )

    with httpx.Client(
        base_url=GROQ.url, transport=httpx.MockTransport(handle)
    ) as client:
        result = report(
            data,
            journal,
            client,
            selected=plan.selected,
            priority_order=plan.ordered_uuids,
            test_uuid=plan.test_uuid,
        )
    assert calls == [plan.test_uuid]
    assert journal.guard.stopped == "budget_test_failed"
    assert result["requests"][0]["request_uuid"] == str(
        data.requests[0].request_uuid
    )
    selected = [
        r for r in result["requests"] if r["request_uuid"] in plan.selected
    ]
    assert all(r["action"] == "review" for r in selected)
    assert sum("budget_test_failed" in r["warnings"] for r in selected) == 2
    assert (
        sum("budget_deferred" in r["warnings"] for r in result["requests"])
        == 279
    )


def test_budget_cli_is_explicit_and_beyond_19(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.budget.tokenizer", lambda: (lambda _: 100, "test")
    )
    args = [
        str(SRC),
        "--live",
        "--provider",
        "groq",
        "--confirm-free",
        "--journal",
        str(tmp_path / "journal.jsonl"),
        "-o",
        str(tmp_path / "report.json"),
    ]
    config = parse_cli(
        args + ["--budget-requests", "100", "--budget-tokens", "200000"]
    )
    assert config.budget is not None
    assert config.args.max_calls > 19
    assert not config.args.journal.exists()
    with pytest.raises(SystemExit):
        parse_cli(args + ["--max-calls", "20"])
    with pytest.raises(SystemExit):
        parse_cli(
            args + ["--budget-requests", "101", "--budget-tokens", "200000"]
        )
