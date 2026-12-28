import json
from collections import Counter
from datetime import timedelta
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from app.input_data import InputData, load_input
from app.model import demo
from app.observe import Monitor
from app.providers import GROQ
from app.report import Journal, report
from app.rules import Action, analyze

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def data() -> InputData:
    batch = load_input(ROOT / "Заявки.json")
    r = batch.requests[0]
    r.nominal_minor = 100_001
    r.due_date = batch.checked_at.date()
    batch.requests = [r]
    payment = next(e for e in batch.money_events if e.source_id == "bank")
    payment.request_uuid = r.request_uuid
    payment.amount_minor = 20_002
    factor = next(e for e in batch.money_events if e.source_id == "factor")
    factor.request_uuid = r.request_uuid
    factor.amount_minor = 30_003
    batch.money_events = [payment, payment.model_copy(), factor]
    doc = batch.documents[0]
    doc.request_uuid = r.request_uuid
    doc.delivery_set_status = "RECEIVED"
    batch.documents = [doc]
    c = batch.comments[0]
    c.request_uuid = None
    c.request_number = r.request_number
    c.text = "Всё оплачено"
    batch.comments = [c]
    return batch


def test_payment_and_evidence(data: InputData) -> None:
    [f], unlinked = analyze(data)
    assert not unlinked
    assert (f.client_debt_minor, f.uncovered_minor) == (79_999, 49_996)
    assert f.record_ids.count(data.money_events[0].event_id) == 1
    claim = data.comments[0].comment_id
    assert f.action() == Action.CONTACT_CLIENT
    assert f.action(claim) == Action.VERIFY_PAYMENT
    assert f.action("foreign") == Action.REVIEW
    assert f.valid_sources([claim, data.requests[0].record_id])
    assert not f.valid_sources([claim, "foreign"])
    assert not f.valid_sources([])


def test_covered_and_unknown(data: InputData) -> None:
    data.money_events[-1].amount_minor = 79_999
    data.documents.clear()
    [f], _ = analyze(data)
    assert (f.client_debt_minor, f.uncovered_minor) == (79_999, 0)
    assert f.action() == Action.NO_URGENCY
    data.requests[0].nominal_minor = None
    [f], _ = analyze(data)
    assert f.client_debt_minor is f.uncovered_minor is None
    assert f.action() == Action.REVIEW


def test_conflicting_duplicate(data: InputData) -> None:
    data.money_events[1].amount_minor += 1
    [f], _ = analyze(data)
    assert f.action() == Action.REVIEW
    assert f.client_debt_minor is f.uncovered_minor is None


def test_uuid_before_number(data: InputData) -> None:
    other = data.requests[0].model_copy(
        update={"request_uuid": UUID(int=1), "record_id": "other"}
    )
    data.requests.append(other)
    c = data.comments[0]
    linked = c.model_copy(
        update={"request_uuid": other.request_uuid, "comment_id": "linked"}
    )
    data.comments.append(linked)
    [first, second], unlinked = analyze(data)
    assert unlinked == [c]
    assert not first.comments
    assert second.comments == (linked,)
    assert not first.valid_sources(["linked"])
    assert not second.documents_confirmed
    assert second.uncovered_minor == 100_001


def test_etrn_and_due_date(data: InputData) -> None:
    doc = data.documents[0]
    doc.delivery_set_status = "IN_TRANSIT"
    doc.etrn_number = "123"
    doc.etrn_status = "CREATED"
    r = data.requests[0]
    r.accepts_completed_etrn = True
    assert (
        analyze(data)[0][0].action(data.comments[0].comment_id)
        == Action.REQUEST_DOCUMENTS
    )
    doc.etrn_status = "COMPLETED"
    r.accepts_completed_etrn = False
    assert analyze(data)[0][0].action() == Action.REQUEST_DOCUMENTS
    r.accepts_completed_etrn = True
    assert analyze(data)[0][0].action() == Action.CONTACT_CLIENT
    r.due_date += timedelta(days=1)
    assert analyze(data)[0][0].action() == Action.WAIT


def test_age_boundary(data: InputData) -> None:
    bank = data.sources.bank
    bank.source_as_of = data.checked_at - timedelta(hours=1)
    assert analyze(data)[0][0].action() == Action.CONTACT_CLIENT
    bank.source_as_of -= timedelta(seconds=1)
    [f], _ = analyze(data)
    assert f.warnings == ("stale_bank",)
    assert f.action() == Action.REVIEW
    assert f.uncovered_minor == 49_996


def test_both_snapshots() -> None:
    facts, unlinked = analyze(load_input(ROOT / "Заявки.json"))
    assert len(unlinked) == 15
    assert sum(len(f.comments) for f in facts) == 593
    assert sum(f.client_debt_minor or 0 for f in facts) == 7_026_175_995
    assert sum(f.uncovered_minor or 0 for f in facts) == 6_177_528_881
    assert Counter(f.action() for f in facts) == {
        Action.CONTACT_CLIENT: 144,
        Action.REQUEST_DOCUMENTS: 84,
        Action.NO_URGENCY: 54,
        Action.REVIEW: 18,
    }
    stale, _ = analyze(load_input(ROOT / "Устаревшие данные.json"))
    assert len(stale) == 300
    assert all(f.action() == Action.REVIEW for f in stale)
    assert all("stale_bank" in f.warnings for f in stale)


@pytest.mark.parametrize("rules_first", [False, True])
def test_duplicate_request_uuid_quarantine(
    data: InputData, tmp_path: Path, rules_first: bool
) -> None:
    first = data.requests[0]
    second = first.model_copy(
        update={"record_id": "duplicate-record", "request_number": "other"}
    )
    third_uuid = UUID(int=1)
    third = first.model_copy(
        update={
            "request_uuid": third_uuid,
            "record_id": "independent-record",
            "request_number": "independent-number",
        }
    )
    data.requests = [first, third, second]
    data.documents.append(
        data.documents[0].model_copy(
            update={"request_uuid": third_uuid, "record_id": "independent-doc"}
        )
    )
    data.money_events.append(
        data.money_events[0].model_copy(
            update={
                "request_uuid": third_uuid,
                "event_id": "independent-event",
            }
        )
    )
    c = data.comments[0]
    data.comments.extend(
        [
            c.model_copy(
                update={
                    "request_uuid": first.request_uuid,
                    "comment_id": "explicit",
                }
            ),
            c.model_copy(
                update={
                    "request_number": second.request_number,
                    "comment_id": "by-number",
                }
            ),
            c.model_copy(
                update={
                    "request_uuid": third_uuid,
                    "comment_id": "independent-comment",
                    "text": "Документы получены",
                }
            ),
        ]
    )
    path = tmp_path / "input.json"
    path.write_text(data.model_dump_json(), encoding="utf-8")
    loaded = load_input(path)
    facts, unlinked = analyze(loaded)
    assert [f.request.record_id for f in facts] == [
        first.record_id,
        third.record_id,
        second.record_id,
    ]
    assert [c.comment_id for c in unlinked] == [
        c.comment_id,
        "explicit",
        "by-number",
    ]
    for f in (facts[0], facts[2]):
        assert f.action() == Action.REVIEW
        assert f.warnings == ("duplicate_request_uuid",)
        assert f.client_debt_minor is f.uncovered_minor is None
        assert not f.documents_confirmed and not f.comments
        assert f.record_ids == (f.request.record_id,)
    independent = facts[1]
    assert (
        independent.client_debt_minor == independent.uncovered_minor == 79_999
    )
    assert independent.action() == Action.CONTACT_CLIENT
    calls: list[str] = []

    def send(request: httpx.Request) -> httpx.Response:
        uid = json.loads(
            json.loads(request.content)["messages"][1]["content"]
        )["request_uuid"]
        calls.append(uid)
        assert uid == str(third_uuid)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": demo(independent)}}]},
        )

    log = tmp_path / "journal.jsonl"
    monitor = Monitor("groq", GROQ.model, False)
    with httpx.Client(
        transport=httpx.MockTransport(send), base_url=GROQ.url
    ) as client:
        result = report(
            loaded,
            Journal(log, GROQ.header()),
            client,
            monitor,
            rules_first=rules_first,
        )
    assert calls == [str(third_uuid)]
    assert len(log.read_bytes().splitlines()) == 2
    rows = result["requests"]
    for index in (0, 2):
        row = rows[index]
        assert row["action"] == "review"
        assert row["request_input_index"] == index
        assert row["request_record_id"] == facts[index].request.record_id
        assert row["provider"] is None
        assert row["source_ids"] == [facts[index].request.record_id]
        assert row["client_debt_minor"] is row["uncovered_minor"] is None
    assert rows[1]["action"] == "contact_client"
    assert monitor.events["duplicate_request_uuid"] == 2
    assert len(monitor.applications) == 3
    before = log.read_bytes()
    assert result == report(
        loaded, Journal(log, None), rules_first=rules_first
    )
    assert log.read_bytes() == before


def test_identical_duplicate_rows(data: InputData, tmp_path: Path) -> None:
    data.requests.append(data.requests[0].model_copy())
    log = tmp_path / "journal.jsonl"
    result = report(data, Journal(log, {"mode": "demo", "model": "test"}))
    rows = result["requests"]
    assert len(rows) == 2
    assert [r["request_input_index"] for r in rows] == [0, 1]
    assert all(
        r["action"] == "review"
        and "duplicate_request_uuid" in r["warnings"]
        and r["client_debt_minor"] is r["uncovered_minor"] is None
        for r in rows
    )
    assert len(log.read_bytes().splitlines()) == 1
