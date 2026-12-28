"""Наблюдаемость: структурированные логи и агрегированные метрики CLI.

Monitor создаёт идентификатор запуска, фиксирует этапы обработки заявки,
источник результата, провайдера, итог, сетевое и полное время, события
ошибок, переключения на резерв и ручной проверки. record_application()
учитывает каждую строку отчёта ровно один раз, включая полный путь заявки.

При --log-json события выводятся в stderr JSON-строками с UUID заявки,
а при --metrics сводка сохраняется в заданный JSON-файл. Метрики показывают
количество, сумму, среднее, p50 и p95 при достаточном числе измерений.
UUID присутствуют в логах, но не используются как метки агрегатов.

Модуль не сохраняет входные данные, текст комментариев, запросы, ответы
модели или ключи. Отдельный журнал модели ведёт report.py. По умолчанию
логирование отключено. Команды запуска — README.md;
описание полей — OBSERVE.md.
"""

import json
import os
import re
import sys
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import mean
from typing import Any
from uuid import uuid4


def label(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9._:/-]{1,100}", value) or any(
        os.getenv(name) and os.environ[name] in value
        for name in ("OPENAI_API_KEY", "GROQ_API_KEY")
    ):
        return "redacted"
    return value


def stats(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    n = len(samples)
    return dict(
        count=n,
        total_ms=sum(samples),
        mean_ms=mean(samples) if n else None,
        p50_ms=ordered[ceil(n * 0.5) - 1] if n >= 2 else None,
        p95_ms=ordered[ceil(n * 0.95) - 1] if n >= 20 else None,
    )


class Monitor:
    def __init__(self, provider: str, model: str, logs: bool) -> None:
        self.context = dict(
            run_id=str(uuid4()), provider=label(provider), model=label(model)
        )
        self.network: dict[str, list[float]] = defaultdict(list)
        self.primary = self.context.copy()
        self.providers: dict[str, list[float]] = defaultdict(list)
        self.logs = logs
        self.times: dict[str, list[float]] = defaultdict(list)
        self.sources: Counter[str] = Counter()
        self.events: Counter[str] = Counter()
        self.applications: list[float] = []
        self.application_outcomes: Counter[str] = Counter()
        self.application_providers: dict[str, list[float]] = defaultdict(list)

    def record(
        self,
        uid: str,
        source: str,
        outcome: str,
        ms: float,
        events: list[str],
        http_ms: float | None = None,
        *,
        request_input_index: int | None = None,
    ) -> None:
        context = (
            dict(self.context, provider="rules", model="none")
            if source == "rules"
            else self.context
        )
        if http_ms is not None:
            self.network[self.context["provider"]].append(http_ms)
        self.providers[context["provider"]].append(ms)
        self.times[outcome].append(ms)
        self.sources[source] += 1
        self.events.update(events)
        if self.logs:
            line = dict(
                context,
                request_uuid=uid,
                source=source,
                outcome=outcome,
                elapsed_ms=ms,
                http_ms=http_ms,
                events=events,
            )
            if request_input_index is not None:
                line["request_input_index"] = request_input_index
            print(json.dumps(line), file=sys.stderr, flush=True)

    def record_application(
        self, provider: str, outcome: str, elapsed_ms: float
    ) -> None:
        """Одно сквозное измерение на строку отчёта."""
        self.applications.append(elapsed_ms)
        self.application_outcomes[outcome] += 1
        self.application_providers[label(provider)].append(elapsed_ms)

    def write(self, path: Path) -> None:
        summary = dict(
            self.primary,
            network_by_provider={k: stats(v) for k, v in self.network.items()},
            by_provider={k: stats(v) for k, v in self.providers.items()},
            application_latency=stats(self.applications),
            application_outcomes=self.application_outcomes,
            application_latency_by_final_provider={
                k: stats(v) for k, v in self.application_providers.items()
            },
            sources=self.sources,
            events=self.events,
            outcomes={k: stats(v) for k, v in self.times.items()},
            overall=stats(
                [v for values in self.times.values() for v in values]
            ),
        )
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
