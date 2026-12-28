import json
from pathlib import Path

import httpx
import pytest

from app.input_data import load_input
from app.model import Answer, complete, demo, prompt
from app.report import Journal, report
from app.rules import Action, analyze

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "failure",
    ["foreign", "action", "claim", "extra", "empty", "broken", "missing"],
)
def test_bad_answer_is_local(tmp_path: Path, failure: str) -> None:
    data = load_input(ROOT / "Заявки.json")
    path = tmp_path / "log.jsonl"
    original = report(data, Journal(path, {"mode": "demo", "model": "test"}))
    lines = path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[1])
    answer = json.loads(entry["response"])
    foreign = json.loads(lines[2])
    other = json.loads(foreign["response"])["source_ids"][0]
    if failure == "foreign":
        answer["source_ids"].append(other)
    elif failure == "action":
        answer["action"] = "review"
    elif failure == "claim":
        answer["payment_claim_id"] = other
    elif failure == "extra":
        answer["client_debt_minor"] = 0
    elif failure == "empty":
        answer["explanation"] = " "
    entry["response"] = json.dumps(answer) if failure != "broken" else "{"
    lines[1] = json.dumps(entry) if failure != "missing" else ""
    path.write_text("\n".join(lines), encoding="utf-8")
    replay = report(data, Journal(path, None))
    for before, after in zip(
        original["requests"], replay["requests"], strict=True
    ):
        if before["request_uuid"] == entry["id"]:
            assert after["action"] == Action.REVIEW
            assert after["warnings"] == ["missing_or_invalid_answer"]
            for key in ("client_debt_minor", "uncovered_minor"):
                assert after[key] == before[key]
        else:
            assert after == before


def test_http_and_replay(tmp_path: Path) -> None:
    data = load_input(ROOT / "Заявки.json")
    facts, unlinked = analyze(data)
    f, g = [x for x in facts if not x.warnings][:2]
    data.requests = [f.request, g.request]
    data.comments = [*f.comments, *g.comments]
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        calls.append(payload)
        if len(calls) == 1:
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": demo(g)}}]}
        )

    path = tmp_path / "live.jsonl"
    header = {"mode": "live", "model": "test"}
    with httpx.Client(
        base_url="https://example.invalid/v1",
        transport=httpx.MockTransport(handler),
    ) as client:
        result = report(data, Journal(path, header), client)
        assert report(data, Journal(path, header), client) == result
    assert calls == [prompt(f, "test"), prompt(g, "test")]
    journal_text = path.read_text(encoding="utf-8")
    assert not any(c.comment_id in journal_text for c in unlinked)
    first, second = result["requests"]
    assert first["action"] == Action.REVIEW
    assert first["client_debt_minor"] == f.client_debt_minor
    assert second["action"] != Action.REVIEW
    assert report(data, Journal(path, None)) == result
    data.requests[1].nominal_minor = 9_000_000_000
    assert (
        report(data, Journal(path, None))["requests"][1]["action"]
        == Action.REVIEW
    )


def test_retries() -> None:
    attempts = 0

    def timeout(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("timeout")

    with httpx.Client(
        base_url="https://example.invalid",
        transport=httpx.MockTransport(timeout),
    ) as client:
        assert complete(client, {}) is None
    assert attempts == 2


def test_payment_claim_requires_own_comment() -> None:
    facts, _ = analyze(load_input(ROOT / "Заявки.json"))
    f = next(
        x for x in facts if x.action() == Action.CONTACT_CLIENT and x.comments
    )
    answer = Answer(
        action=Action.VERIFY_PAYMENT,
        explanation="Сверить оплату",
        source_ids=[f.request.record_id],
        payment_claim_id=f.comments[0].comment_id,
    )
    with pytest.raises(ValueError):
        answer.validate_for(f)
    answer.source_ids.append(f.comments[0].comment_id)
    answer.validate_for(f)


@pytest.mark.parametrize("damage", [b'{"id":', b"\xff\n"])
def test_interrupted_journal(tmp_path: Path, damage: bytes) -> None:
    data = load_input(ROOT / "Заявки.json")
    data.requests = [r for r in data.requests if r.nominal_minor][:2]
    path = tmp_path / "interrupted.jsonl"
    header = {"mode": "demo", "model": "test"}
    expected = report(data, Journal(path, header))
    start, first, _ = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(start + first + damage)
    replay = report(data, Journal(path, None))
    assert replay["requests"][0] == expected["requests"][0]
    assert replay["requests"][1]["action"] == Action.REVIEW
    assert report(data, Journal(path, header)) == expected
    assert report(data, Journal(path, None)) == expected


def test_no_invented_amount_in_explanation() -> None:
    facts, _ = analyze(load_input(ROOT / "Заявки.json"))
    f = next(x for x in facts if x.action() == Action.CONTACT_CLIENT)
    raw = json.loads(demo(f))
    raw["explanation"] = "Долг равен 0 копеек."
    with pytest.raises(ValueError):
        Answer.model_validate_json(json.dumps(raw)).validate_for(f)


def test_deeply_nested_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"[" * 2000 + b"]" * 2000)

    with httpx.Client(
        base_url="https://example.invalid",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert complete(client, {}) is None


def test_prompt_evidence_scope() -> None:
    facts, _ = analyze(load_input(ROOT / "Заявки.json"))
    f = facts[30]
    system, user = prompt(f, "test")["messages"]
    context = json.loads(user["content"])
    allowed = context["allowed_source_ids"]
    assert set(allowed) == set(f.record_ids) | {
        c.comment_id for c in f.comments
    }
    assert context["record_ids"][0] == f.request.record_id
    assert context["request_uuid"] not in allowed
    assert all(c.text not in system["content"] for c in f.comments)
    assert "allowed_source_ids" in system["content"]
    answer = Answer.model_validate_json(demo(f))
    answer.source_ids.append(context["request_uuid"])
    with pytest.raises(ValueError, match="invalid sources"):
        answer.validate_for(f)


def test_prompt_factoring_keeps_client_debt() -> None:
    facts, _ = analyze(load_input(ROOT / "Заявки.json"))
    f = facts[1]
    context = json.loads(prompt(f, "test")["messages"][1]["content"])
    assert context["client_debt_minor"] == 46_393_897
    assert context["uncovered_minor"] == 0


def test_paid_claim_still_has_evidence() -> None:
    facts, _ = analyze(load_input(ROOT / "Заявки.json"))
    f = facts[5]
    claim = f.comments[-1].comment_id
    answer = Answer(
        action=Action.NO_URGENCY,
        explanation="Долг погашен.",
        source_ids=[f.request.record_id, claim],
        payment_claim_id=claim,
    )
    answer.validate_for(f)
    answer.source_ids.remove(claim)
    with pytest.raises(ValueError, match="invalid claim"):
        answer.validate_for(f)
