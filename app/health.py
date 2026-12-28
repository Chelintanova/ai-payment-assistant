"""Проверка готовности CLI без сетевых обращений и изменений данных.

Команда python -m app.health читает входной JSON, выполняет анализ
проверяемых фактов и оценивает конфигурацию выбранного режима запуска.
Для live проверяет наличие и формат ключей и допустимость API-профиля;
для replay проверяет читаемость заголовка журнала и наличие сохранённых
совпадающих записей. Секреты не выводятся.

Результат — JSON со статусами input_ok, config_ok и ready; код выхода 0
при готовности, 1 при ошибке. Проверка не выполняет запросы к LLM, не
подтверждает наличие квоты, фактическую доступность сети или право записи.
Это предварительная проверка, а не гарантия успешной обработки всех заявок.
"""

import argparse
import json
import os
from pathlib import Path

import httpx

from app.input_data import load_input
from app.providers import (
    PROFILES,
    legacy_allowed,
    payload_for,
    profile_keys_ready,
)
from app.report import Journal, cache_key
from app.rules import analyze


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "--mode", choices=["demo", "live", "replay"], default="demo"
    )
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model")
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--provider", choices=PROFILES)
    parser.add_argument("--backup-gemini", action="store_true")
    args = parser.parse_args()
    state = dict(
        mode=args.mode, input_ok=False, config_ok=False, provider="not_checked"
    )
    try:
        facts, _ = analyze(load_input(args.input))
        state.update(input_ok=True, records=len(facts))
        duplicate_rows = sum(
            "duplicate_request_uuid" in f.warnings for f in facts
        )
        if duplicate_rows:
            state["duplicate_request_uuid_rows"] = duplicate_rows
    except (ValueError, OSError, RecursionError):
        facts = []
    try:
        if args.mode == "live" and args.provider:
            profile = PROFILES[args.provider]
            state["config_ok"] = bool(
                not args.base_url
                and not args.model
                and profile_keys_ready(args.backup_gemini, profile)
            )
            state["billing"] = "not_checked"
            state["model"] = profile.model
        elif args.provider or args.backup_gemini:
            state["config_ok"] = False
        elif args.mode == "live":
            url = httpx.URL(args.base_url)
            state["config_ok"] = bool(
                args.model
                and os.getenv("OPENAI_API_KEY")
                and legacy_allowed(url, args.model)
            )
        elif args.mode == "replay":
            if args.journal:
                log = Journal(args.journal, None)
                state["config_ok"] = log.header["mode"] != "missing"
                state["matching_entries"] = sum(
                    cache_key(
                        str(f.request.request_uuid),
                        payload_for(f, log.header),
                    )
                    in log.entries
                    for f in facts
                    if not f.warnings
                )
        else:
            state["config_ok"] = True
    except (ValueError, OSError, httpx.InvalidURL):
        state["config_ok"] = False
    state["ready"] = bool(state["input_ok"] and state["config_ok"])
    print(json.dumps(state))
    if not state["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
