import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.input_data import load_input

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("filename", "bank_date"),
    [
        ("Заявки.json", date(2026, 12, 16)),
        ("Устаревшие данные.json", date(2026, 12, 15)),
    ],
)
def test_load_repository_data(filename: str, bank_date: date) -> None:
    path = ROOT / filename
    data = load_input(path)

    assert data.model_dump(mode="json") == json.loads(path.read_bytes())
    assert data.checked_at.utcoffset() == timedelta(hours=3)
    assert data.sources.bank.source_as_of.date() == bank_date
    assert data.sources.bank.captured_at.date() == date(2026, 12, 16)
    assert len(data.requests) == len(data.documents) == 300
    assert isinstance(data.requests[0].request_uuid, UUID)
    assert isinstance(data.requests[0].due_date, date)
    assert sum(r.nominal_minor is None for r in data.requests) == 18
    assert len(data.money_events) == 484
    assert len({e.event_id for e in data.money_events}) == 439
    assert len(data.comments) == 608
    numbers = Counter(r.request_number for r in data.requests)
    unlinked = [c for c in data.comments if c.request_uuid is None]
    assert len(unlinked) == 35
    assert sum(numbers[c.request_number] > 1 for c in unlinked) == 15


@pytest.fixture
def payload() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((ROOT / "Заявки.json").read_bytes())
    for key in ("requests", "money_events", "documents", "comments"):
        data[key] = data[key][:2]
    return data


def test_unknown_and_zero_amounts_and_missing_uuid(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    payload["requests"][0]["nominal_minor"] = None
    payload["requests"][1]["nominal_minor"] = 0
    del payload["comments"][0]["request_uuid"]
    path = tmp_path / "input.json"
    path.write_bytes(json.dumps(payload).encode())

    data = load_input(path)
    assert data.requests[0].nominal_minor is None
    assert data.requests[1].nominal_minor == 0
    assert data.comments[0].request_uuid is None


@pytest.mark.parametrize(
    ("location", "value"),
    [
        (("requests", 0, "nominal_minor"), True),
        (("requests", 0, "nominal_minor"), 1.0),
        (("requests", 0, "nominal_minor"), 1.5),
        (("requests", 0, "nominal_minor"), "1"),
        (("money_events", 0, "amount_minor"), False),
        (("money_events", 0, "amount_minor"), 1.0),
        (("money_events", 0, "amount_minor"), 1.5),
        (("money_events", 0, "amount_minor"), "1"),
        (("money_events", 0, "amount_minor"), None),
        (("checked_at",), "2026-12-16T10:00:00"),
        (("checked_at",), "1797404400"),
        (("checked_at",), 1797404400),
        (("sources", "bank", "source_as_of"), "2026-12-16T09:55:00"),
        (("sources", "erp", "captured_at"), "2026-12-16T09:59:00"),
        (("requests", 0, "accepts_completed_etrn"), 1),
        (("requests", 0, "due_date"), "2026-02-30"),
        (("money_events", 0, "event_date"), "invalid"),
        (("comments", 0, "request_uuid"), "invalid"),
        (("comments", 0, "text"), 123),
    ],
)
def test_invalid_field(
    tmp_path: Path,
    payload: dict[str, Any],
    location: tuple[str | int, ...],
    value: object,
) -> None:
    target: Any = payload
    for key in location[:-1]:
        target = target[key]
    target[location[-1]] = value
    path = tmp_path / "invalid.json"
    path.write_bytes(json.dumps(payload).encode())

    with pytest.raises(ValidationError) as error:
        load_input(path)
    assert error.value.errors()[0]["loc"] == location


def test_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_bytes(b'{"requests":')
    with pytest.raises(ValidationError, match="json_invalid"):
        load_input(path)
