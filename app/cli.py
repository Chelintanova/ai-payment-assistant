"""Настройка запуска AI Payment Assistant.

1. Разбирает аргументы командной строки и проверяет допустимые сочетания:
   выбран один режим, корректны профиль, резерв и лимит вызовов.
2. Проверяет, что входные и выходные файлы не совпадают, а выбранные UUID
   существуют во входных данных и не повторяются.
3. Читает входной JSON, выбирает профиль модели, проверяет наличие ключей
   для live и создаёт журналы, HTTP-клиенты, мониторинг при необходимости.
4. Возвращает проверенную конфигурацию и ресурсы для обработки заявок.
   HTTP-клиенты закрываются при выходе из контекстного менеджера.

Здесь нет финансовых расчётов, вызовов LLM или формирования отчёта:
этими задачами занимаются rules.py, model.py и report.py.
"""

import argparse
import json
import os
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import httpx

from app.budget import BudgetPlan, build_plan
from app.csv_report import csv_path, is_report_csv
from app.input_data import InputData, load_input
from app.observe import Monitor
from app.providers import GROQ, PROFILES, legacy_allowed, profile_keys_ready
from app.report import Journal


@dataclass(frozen=True)
class LaunchConfig:
    """Проверенные параметры и входные данные одного запуска."""

    parser: argparse.ArgumentParser
    args: argparse.Namespace
    data: InputData
    selected: frozenset[str] | None
    budget: BudgetPlan | None = None


@dataclass(frozen=True)
class RunResources:
    """Журналы, клиенты и мониторинг для одного построения отчёта."""

    journal: Journal
    client: httpx.Client | None = None
    monitor: Monitor | None = None
    backup: Journal | None = None
    backup_client: httpx.Client | None = None


def parse_cli(argv: Sequence[str] | None = None) -> LaunchConfig:
    """Разбирает CLI, проверяет параметры и загружает входные данные."""
    parser = argparse.ArgumentParser(
        prog="python -m app", description="Разбор задержек оплаты."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--demo", action="store_true", help="Искусственные ответы"
    )
    mode.add_argument("--live", action="store_true", help="Вызов API")
    mode.add_argument("--replay", action="store_true", help="Чтение журнала")
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--log-json", action="store_true")
    parser.add_argument("--provider", choices=PROFILES)
    parser.add_argument("--confirm-free", action="store_true")
    parser.add_argument("--backup-gemini", type=Path, metavar="JOURNAL")
    parser.add_argument("--max-calls", type=int, default=1)
    parser.add_argument("--budget-requests", type=int)
    parser.add_argument("--budget-tokens", type=int)
    parser.add_argument("--only-uuid-file", type=Path)
    parser.add_argument(
        "--rules-first",
        action="store_true",
        help="Решать однозначные случаи и проверять явные расхождения",
    )
    args = parser.parse_args(argv)
    if args.provider and (args.model or args.base_url or not args.live):
        parser.error("Профиль задаёт модель и URL только для --live")
    if args.backup_gemini and not (args.replay or args.provider == "groq"):
        parser.error("Резерв доступен только для Groq")
    budget_mode = (
        args.budget_requests is not None or args.budget_tokens is not None
    )
    if budget_mode and (
        not args.live
        or args.provider != "groq"
        or args.budget_requests is None
        or args.budget_tokens is None
        or args.backup_gemini
        or args.only_uuid_file
        or args.max_calls != 1
    ):
        parser.error(
            "Для бюджета нужны Groq live и оба лимита, без резерва и выборки"
        )
    if not 1 <= args.max_calls <= 19:
        parser.error("Допустимо от 1 до 19 вызовов на профиль")
    if not args.provider and (args.confirm_free or args.max_calls != 1):
        parser.error("Укажите --provider")
    if args.only_uuid_file and not (args.replay or args.provider):
        parser.error("Выбор UUID доступен для профиля или --replay")
    args.csv_output = csv_path(args.output)
    paths: tuple[Path, ...] = (
        args.input,
        args.output,
        args.csv_output,
        args.journal,
    )
    if args.backup_gemini:
        paths = (*paths, args.backup_gemini)
    if args.only_uuid_file:
        paths = (*paths, args.only_uuid_file)
    if args.metrics:
        if args.metrics.exists():
            parser.error("Укажите новый файл метрик")
        paths = (*paths, args.metrics)
    existing = [p.stat() for p in paths if p.exists()]
    if len({p.resolve() for p in paths}) != len(paths) or len(
        {(s.st_dev, s.st_ino) for s in existing}
    ) != len(existing):
        parser.error("Вход, журнал и результат должны быть разными файлами")
    if args.csv_output.exists():
        try:
            if not is_report_csv(args.csv_output):
                parser.error("Существующий CSV не является отчётом приложения")
        except OSError:
            parser.error("Невозможно прочитать существующий CSV")
    try:
        data = load_input(args.input)
    except (ValueError, OSError, RecursionError):
        parser.error("Ошибка чтения или формата входного файла")
    selected: frozenset[str] | None = None
    if args.only_uuid_file:
        try:
            values = json.loads(args.only_uuid_file.read_text(encoding="utf8"))
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(v, str) for v in values)
                or len(set(values)) != len(values)
                or not set(values).issubset(
                    str(r.request_uuid) for r in data.requests
                )
            ):
                raise ValueError("Invalid selection")
            selected = frozenset(values)
        except (OSError, ValueError, RecursionError):
            parser.error("Нужен JSON-список уникальных UUID входного файла")

    budget = None
    if budget_mode:
        try:
            cached = None
            if args.journal.exists():
                previous = Journal(args.journal, None)
                if previous.header != GROQ.header():
                    raise ValueError("Журнал не соответствует Groq")
                cached = previous.cached
            budget = build_plan(
                data,
                args.budget_requests,
                args.budget_tokens,
                rules_first=args.rules_first,
                cached=cached,
            )
        except (ValueError, OSError, RecursionError) as error:
            parser.error(str(error))
        selected = budget.selected
        args.max_calls = len(budget.fresh_uuids)
    return LaunchConfig(parser, args, data, selected, budget)


@contextmanager
def prepare_run(config: LaunchConfig) -> Iterator[RunResources]:
    """Настраивает запуск и закрывает HTTP-клиенты после обработки."""
    parser, args = config.parser, config.args
    monitor = None
    if args.provider or (args.replay and args.backup_gemini):
        profile = PROFILES[args.provider] if args.live else GROQ
        if args.live and (
            not args.confirm_free
            or not profile_keys_ready(bool(args.backup_gemini), profile)
        ):
            parser.error("Подтвердите бесплатные проекты и проверьте ключи")
        with ExitStack() as stack:

            def configure(
                path: Path, name: str
            ) -> tuple[Journal, httpx.Client | None]:
                p = PROFILES[name]
                try:
                    log = Journal(path, p.header() if args.live else None)
                except ValueError:
                    parser.error("Нужен отдельный журнал профиля")
                if log.header != p.header():
                    parser.error("Журнал не соответствует профилю")
                log.remaining = args.max_calls
                return log, stack.enter_context(
                    p.client()
                ) if args.live else None

            journal, primary = configure(args.journal, profile.name)
            backup = None
            secondary = None
            if args.backup_gemini:
                backup, secondary = configure(args.backup_gemini, "gemini")
            if args.metrics or args.log_json:
                monitor = Monitor(profile.name, profile.model, args.log_json)
            yield RunResources(journal, primary, monitor, backup, secondary)
    elif args.live:
        if not args.model or not args.base_url:
            parser.error("Для API укажите --model и --base-url")
        try:
            url = httpx.URL(args.base_url)
        except (httpx.InvalidURL, ValueError):
            parser.error("Некорректный адрес сервиса")
        if not legacy_allowed(url, args.model):
            parser.error(
                "Проверьте URL и модель. Для Groq и Gemini нужен профиль"
            )
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            parser.error("Задайте OPENAI_API_KEY")
        header = {
            "mode": "live",
            "model": args.model,
            "endpoint": sha256(args.base_url.encode()).hexdigest(),
        }
        with httpx.Client(
            base_url=url,
            timeout=20,
            headers={"Authorization": f"Bearer {key}"},
        ) as client:
            if args.metrics or args.log_json:
                monitor = Monitor(url.host, args.model, args.log_json)
            yield RunResources(Journal(args.journal, header), client, monitor)
    else:
        demo_header = (
            {"mode": "demo", "model": "synthetic-v1"} if args.demo else None
        )
        journal = Journal(args.journal, demo_header)
        if args.metrics or args.log_json:
            monitor = Monitor(
                "demo" if args.demo else "replay",
                journal.header["model"],
                args.log_json,
            )
        yield RunResources(journal, monitor=monitor)
