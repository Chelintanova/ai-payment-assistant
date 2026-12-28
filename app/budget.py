"""Планирование бесплатного бюджета Groq без обращения к модели.

Считаем токены проверенного промпта каждой заявки локальным токенизатором
o200k_harmony. Добавляем запас на служебный шаблон и резерв всего
max_completion_tokens (а не только средний выход). Учитываем сразу
доступные запросы, токены в сутки и безопасный объём одного запроса.
Заявки, требующие разбора комментариев, получают приоритет; кэшированные
ответы не занимают новый бюджет. Первая новая заявка — контрольная.
План не видит биллинг и не гарантирует остаток квоты: его вводит пользователь.
"""

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.input_data import InputData
from app.providers import GROQ, payload_for
from app.rules import Action, Facts, analyze

REQUESTS_MAX = 100
TOKENS_MAX = 200_000
SAFE_REQUEST_TOKENS = 7_500
WRAPPER_RESERVE = 128


def tokenizer() -> tuple[Callable[[str], int], str]:
    """Выбирает локальный токенизатор или безопасную оценку по байтам."""
    try:
        module = importlib.import_module("tiktoken")
        encoding = module.get_encoding("o200k_harmony")
    except (ImportError, OSError, ValueError):
        return lambda text: len(text.encode("utf-8")), "utf8_upper_bound"

    def count(text: str) -> int:
        return len(encoding.encode_ordinary(text))

    return count, "o200k_harmony"


def _simple(fact: Facts) -> bool:
    return fact.action() in (Action.NO_URGENCY, Action.REQUEST_DOCUMENTS)


@dataclass(frozen=True)
class BudgetPlan:
    """Выбранные и отложенные UUID, расчёт лимитов и контрольный запрос."""

    total: int
    blocked: int
    resolved_by_rules: int
    candidates: int
    available_requests: int
    available_tokens: int
    method: str
    ordered_uuids: tuple[str, ...]
    fresh_uuids: tuple[str, ...]
    cached_uuids: tuple[str, ...]
    deferred_uuids: tuple[str, ...]
    oversize_uuids: tuple[str, ...]
    input_tokens_all_fresh: int
    input_tokens_planned: int
    completion_tokens_reserved: int

    @property
    def test_uuid(self) -> str | None:
        return self.fresh_uuids[0] if self.fresh_uuids else None

    @property
    def selected(self) -> frozenset[str]:
        return frozenset(self.ordered_uuids)

    def summary(self) -> dict[str, Any]:
        """Краткая сводка для терминала и отчёта."""
        reserved = self.input_tokens_planned + self.completion_tokens_reserved
        return {
            "total": self.total,
            "data_blocked": self.blocked,
            "rules_only": self.resolved_by_rules,
            "llm_candidates": self.candidates,
            "cached": len(self.cached_uuids),
            "available_requests": self.available_requests,
            "available_tokens": self.available_tokens,
            "tokenizer": self.method,
            "input_tokens_all_new": self.input_tokens_all_fresh,
            "planned_new_requests": len(self.fresh_uuids),
            "test_requests": int(self.test_uuid is not None),
            "test_uuid": self.test_uuid,
            "input_tokens_planned": self.input_tokens_planned,
            "completion_tokens_reserved": self.completion_tokens_reserved,
            "reserved_tokens": reserved,
            "estimated_tokens_left": self.available_tokens - reserved,
            "requests_left": self.available_requests - len(self.fresh_uuids),
            "planned_total_with_cache": len(self.ordered_uuids),
            "deferred": len(self.deferred_uuids),
            "oversize": len(self.oversize_uuids),
            "min_seconds_between_starts": 62,
            "note": (
                "Квоты вводятся вручную. Отложенные заявки — ручная "
                "проверка или отдельный прогон другой бесплатной модели."
            ),
        }


def build_plan(
    data: InputData,
    requests_left: int,
    tokens_left: int,
    *,
    rules_first: bool = False,
    cached: Callable[[Facts], bool] | None = None,
    count: Callable[[str], int] | None = None,
) -> BudgetPlan:
    """Выбирает приоритетный набор, не превышающий оба заданных лимита."""
    if not 0 <= requests_left <= REQUESTS_MAX:
        raise ValueError("Invalid request budget")
    if not 0 <= tokens_left <= TOKENS_MAX:
        raise ValueError("Invalid token budget")
    if count is None:
        count, method = tokenizer()
    else:
        method = "custom"
    facts, _ = analyze(data)
    eligible = [f for f in facts if not f.warnings]
    candidates = [f for f in eligible if not (rules_first and _simple(f))]
    candidates.sort(key=lambda f: (_simple(f), not bool(f.comments)))
    fresh: list[str] = []
    reused: list[str] = []
    deferred: list[str] = []
    oversize: list[str] = []
    order: list[str] = []
    all_input = planned_input = planned_completion = 0
    exhausted = False
    for fact in candidates:
        uid = str(fact.request.request_uuid)
        if cached is not None and cached(fact):
            reused.append(uid)
            order.append(uid)
            continue
        payload = payload_for(fact, GROQ.header())
        prompt = WRAPPER_RESERVE + sum(
            count(message["content"]) for message in payload["messages"]
        )
        completion = int(payload["max_completion_tokens"])
        all_input += prompt
        needed = prompt + completion
        if needed > SAFE_REQUEST_TOKENS:
            oversize.append(uid)
            deferred.append(uid)
            continue
        reserved = planned_input + planned_completion
        if (
            exhausted
            or len(fresh) >= requests_left
            or reserved + needed > tokens_left
        ):
            exhausted = True
            deferred.append(uid)
            continue
        fresh.append(uid)
        order.append(uid)
        planned_input += prompt
        planned_completion += completion
    # Контрольный запрос выполняется первым; повторно за кэш не платим.
    if fresh:
        order.remove(fresh[0])
        order.insert(0, fresh[0])
    return BudgetPlan(
        len(facts),
        len(facts) - len(eligible),
        len(eligible) - len(candidates),
        len(candidates),
        requests_left,
        tokens_left,
        method,
        tuple(order),
        tuple(fresh),
        tuple(reused),
        tuple(deferred),
        tuple(oversize),
        all_input,
        planned_input,
        planned_completion,
    )
