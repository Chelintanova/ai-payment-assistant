"""Входная схема данных и загрузка JSON-снимка.

1. Описывает строгие Pydantic-модели для заявок, денежных операций,
   документов, комментариев сотрудников и метаданных снимков источников.
2. Преобразует временные метки в datetime с часовым поясом, проверяет типы,
   допустимые значения полей и отсутствие лишних полей.
3. load_input() читает JSON, сохраняя все записи. Повторяющиеся UUID заявок
   изолируются в rules.py; номера и повторы денежных операций не удаляются.

Бизнес-валидация актуальности, привязка записей и дедупликация операций
выполняются в rules.py. Суммы хранятся в целых копейках, не в float.
"""

from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, BeforeValidator, ConfigDict


def _parse_timestamp(value: object) -> object:
    # Pydantic по умолчанию назначает UTC строкам с Unix timestamp.
    return datetime.fromisoformat(value) if isinstance(value, str) else value


Timestamp = Annotated[AwareDatetime, BeforeValidator(_parse_timestamp)]


class InputRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class SourceSnapshot(InputRecord):
    status: str
    source_as_of: Timestamp
    captured_at: Timestamp


class SourceSnapshots(InputRecord):
    erp: SourceSnapshot
    bank: SourceSnapshot
    factor: SourceSnapshot
    documents: SourceSnapshot


class PaymentRequest(InputRecord):
    record_id: str
    request_uuid: UUID
    request_number: str
    client: str
    nominal_minor: int | None
    due_date: date
    accepts_completed_etrn: bool


class MoneyEvent(InputRecord):
    event_id: str
    request_uuid: UUID
    source_id: str
    event_type: Literal["CLIENT_PAYMENT", "FACTOR_FUNDING"]
    amount_minor: int
    event_date: date


class DeliveryDocument(InputRecord):
    record_id: str
    request_uuid: UUID
    source_id: str
    delivery_set_status: Literal["RECEIVED", "IN_TRANSIT", "MISSING"]
    etrn_number: str | None
    etrn_status: Literal["NONE", "CREATED", "COMPLETED"]


class EmployeeComment(InputRecord):
    comment_id: str
    request_number: str
    text: str
    request_uuid: UUID | None = None


class InputData(InputRecord):
    checked_at: Timestamp
    currency: str
    sources: SourceSnapshots
    requests: list[PaymentRequest]
    money_events: list[MoneyEvent]
    documents: list[DeliveryDocument]
    comments: list[EmployeeComment]


def load_input(path: str | Path) -> InputData:
    """Читает JSON, сохраняя порядок и повторы записей."""
    return InputData.model_validate_json(Path(path).read_bytes())
