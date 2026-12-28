"""Детерминированные финансовые расчёты и бизнес-правила.

1. Изолирует заявки с повторяющимся UUID без распределения общих записей.
   Связывает записи по UUID заявки; комментарий без UUID связывает по
   номеру только при единственном совпадении. Несвязанные возвращает отдельно.
2. Устраняет точные дубли денежных операций по event_id, отмечает конфликты
   идентификаторов и проверяет актуальность снимков ERP, банка и других
   источников. Устаревший источник не допускает автоматического решения.
3. Вычисляет долг клиента как номинал минус подтверждённые клиентские
   платежи, а непокрытые средства — долг минус финансирование фактором.
4. Определяет подтверждение документов, наступление срока оплаты и
   допустимое действие по приоритетам: отсутствие срочности, документы,
   сверка оплаты, контакт с клиентом, ожидание либо ручная проверка.

Facts — неизменяемые проверенные факты одной заявки. LLM не рассчитывает
суммы и не может менять бизнес-правила. Факторинг не является оплатой
клиентом.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from uuid import UUID

from app.input_data import (
    DeliveryDocument,
    EmployeeComment,
    InputData,
    MoneyEvent,
    PaymentRequest,
)


class Action(StrEnum):
    REVIEW = "review"
    NO_URGENCY = "no_urgency"
    REQUEST_DOCUMENTS = "request_documents"
    VERIFY_PAYMENT = "verify_payment"
    CONTACT_CLIENT = "contact_client"
    WAIT = "wait"


@dataclass(frozen=True)
class Facts:
    request: PaymentRequest
    client_debt_minor: int | None
    uncovered_minor: int | None
    documents_confirmed: bool
    due: bool
    record_ids: tuple[str, ...]
    comments: tuple[EmployeeComment, ...]
    warnings: tuple[str, ...]

    def action(self, payment_claim_id: str | None = None) -> Action:
        """Модель отмечает заявление о полной оплате, код сверяет с долгом."""
        if self.warnings or self.uncovered_minor is None:
            return Action.REVIEW
        if self.uncovered_minor <= 0:
            return Action.NO_URGENCY
        if not self.documents_confirmed:
            return Action.REQUEST_DOCUMENTS
        if payment_claim_id is not None:
            if not any(
                c.comment_id == payment_claim_id for c in self.comments
            ):
                return Action.REVIEW
            return Action.VERIFY_PAYMENT
        return Action.CONTACT_CLIENT if self.due else Action.WAIT

    def valid_sources(self, ids: list[str]) -> bool:
        allowed = set(self.record_ids)
        allowed.update(c.comment_id for c in self.comments)
        return bool(ids) and allowed.issuperset(ids)


def analyze(data: InputData) -> tuple[list[Facts], list[EmployeeComment]]:
    """Возвращает факты по порядку заявок и несвязанные комментарии."""
    numbers: dict[str, list[UUID]] = defaultdict(list)
    uuid_counts = Counter(r.request_uuid for r in data.requests)
    known = set(uuid_counts)
    duplicate_uuids = {uid for uid, count in uuid_counts.items() if count > 1}
    for request in data.requests:
        numbers[request.request_number].append(request.request_uuid)

    comments: dict[UUID, list[EmployeeComment]] = defaultdict(list)
    unlinked = []
    for comment in data.comments:
        uid = comment.request_uuid
        matches = numbers.get(comment.request_number, [])
        if uid is None and len(matches) == 1:
            uid = matches[0]
        if uid is None or uid not in known or uid in duplicate_uuids:
            unlinked.append(comment)
        else:
            comments[uid].append(comment)

    documents: dict[UUID, list[DeliveryDocument]] = defaultdict(list)
    for doc in data.documents:
        if doc.source_id == "documents":
            documents[doc.request_uuid].append(doc)

    events: dict[UUID, list[MoneyEvent]] = defaultdict(list)
    unique: dict[str, MoneyEvent] = {}
    conflicts: set[UUID] = set()
    for event in data.money_events:
        original = unique.setdefault(event.event_id, event)
        if original != event:
            conflicts.update((event.request_uuid, original.request_uuid))
    for event in unique.values():
        source = "bank" if event.event_type == "CLIENT_PAYMENT" else "factor"
        if event.source_id != source:
            conflicts.add(event.request_uuid)
        events[event.request_uuid].append(event)

    issues = []
    for name in ("erp", "bank", "factor", "documents"):
        snapshot = getattr(data.sources, name)
        age = data.checked_at - snapshot.source_as_of
        if age > timedelta(hours=1):
            issues.append(f"stale_{name}")
        if snapshot.status != "OK" or age < timedelta(0):
            issues.append(f"invalid_{name}")

    # Для денежных операций действует отдельное правило дедупликации.
    identifiers = Counter(
        [
            *(r.record_id for r in data.requests),
            *unique.keys(),
            *(doc.record_id for doc in data.documents),
            *(c.comment_id for c in data.comments),
        ]
    )
    results = []
    for request in data.requests:
        uid = request.request_uuid
        warnings = issues.copy()
        duplicate = uid in duplicate_uuids
        if duplicate:
            warnings.append("duplicate_request_uuid")
        debt = uncovered = None
        # Нельзя приписывать общие операции и документы ни одной из строк.
        refs = (
            (request.record_id,)
            if duplicate
            else (
                request.record_id,
                *(e.event_id for e in events[uid]),
                *(d.record_id for d in documents[uid]),
            )
        )
        if any(
            not k.strip() or identifiers[k] != 1
            for k in (*refs, *(c.comment_id for c in comments[uid]))
        ):
            warnings.append("ambiguous_source_id")
        if request.nominal_minor is None:
            warnings.append("unknown_nominal")
        if uid in conflicts:
            warnings.append("invalid_money_event")
        elif not duplicate and request.nominal_minor is not None:
            # Целые копейки сохраняют точность при любой сумме.
            paid = sum(
                e.amount_minor
                for e in events[uid]
                if e.event_type == "CLIENT_PAYMENT"
            )
            funded = sum(
                e.amount_minor
                for e in events[uid]
                if e.event_type == "FACTOR_FUNDING"
            )
            debt = request.nominal_minor - paid
            uncovered = debt - funded

        confirmed = not duplicate and any(
            d.delivery_set_status == "RECEIVED"
            or (
                request.accepts_completed_etrn and d.etrn_status == "COMPLETED"
            )
            for d in documents[uid]
        )
        results.append(
            Facts(
                request=request,
                client_debt_minor=debt,
                uncovered_minor=uncovered,
                documents_confirmed=confirmed,
                due=request.due_date <= data.checked_at.date(),
                record_ids=refs,
                comments=tuple(comments[uid]),
                warnings=tuple(warnings),
            )
        )
    return results, unlinked
