"""Обработка заявок, журнал ответов и построение JSON-отчёта.

Journal хранит конфигурацию модели, исходные запросы и ответы, а также
сведения о сбоях и пропусках. Ключ кэша учитывает UUID заявки и содержимое
запроса, поэтому повторное выполнение не дублирует уже сохранённые ответы.

report() координирует обработку всех заявок:
1. Получает проверенные Facts из rules.py и выделяет несвязанные комментарии.
2. При пригодных данных использует сохранённый или новый ответ модели,
   проверяет его и при предусмотренных сбоях Groq может перейти на Gemini.
3. В --rules-first однозначное действие определяется правилами Python,
   локальная проверка выявляет явные расхождения в комментариях отдельно.
4. Недостоверные данные и недопустимые или отсутствующие ответы направляет
   на ручную проверку, не подменяя финансовые факты.
5. Формирует строки отчёта с UUID, суммами, действием, объяснением, ссылками
   и предупреждениями; при необходимости передаёт события в Monitor.

Replay читает журнал без новых обращений к API. Итоговый отчёт не является
автоматической рассылкой и не изменяет учётные данные.
"""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import httpx

from app.evidence import ClaimDisagreement, audit_comments
from app.input_data import InputData
from app.model import Answer, ProviderGuard, complete, demo
from app.observe import Monitor
from app.providers import PROFILES, explain, payload_for
from app.rules import Action, Facts, analyze


def cache_key(uid: str, payload: object) -> str:
    return json.dumps([uid, payload], sort_keys=True, ensure_ascii=False)


class ProviderFailed(ValueError):
    pass


class ProviderSkipped(ValueError):
    pass


class Journal:
    def __init__(self, path: Path, header: dict[str, str] | None) -> None:
        self.replay = header is None
        self.guard = ProviderGuard()
        self.source = "none"
        self.remaining = 1
        self.reserve: Journal | None = None
        self.next_start = 0.0
        self.http_ms: float | None = None
        self.failure = ""
        self.skip_causes: dict[str, str] = {}
        self.skipped: set[str] = set()
        self.path = path
        self.needs_newline = False
        self.entries: dict[str, dict[str, Any]] = {}
        self.header = header or {"mode": "missing", "model": ""}
        if not path.exists():
            if header:
                with path.open("x", encoding="utf-8") as out:
                    print(json.dumps(header), file=out)
            return
        with path.open("rb") as src:
            try:
                first = src.readline()
                self.needs_newline = not first.endswith(b"\n")
                saved = json.loads(first.decode("utf-8"))
                if (
                    not isinstance(saved, dict)
                    or not isinstance(saved.get("model"), str)
                    or saved.get("mode") not in ("live", "demo")
                ):
                    raise ValueError("Некорректный заголовок журнала")
            except (ValueError, RecursionError):
                if self.replay:
                    return
                raise
            if header and header != saved:
                raise ValueError("Для другой модели нужен новый журнал")
            if "provider" in saved:
                profile = (
                    PROFILES.get(saved["provider"])
                    if isinstance(saved["provider"], str)
                    else None
                )
                if not profile or saved != profile.header():
                    raise ValueError("Unexpected provider configuration")
            self.header = saved
            for line in src:
                self.needs_newline = not line.endswith(b"\n")
                try:
                    entry = json.loads(line.decode("utf-8"))
                    if (
                        isinstance(entry, dict)
                        and entry.get("event") == "provider_skipped"
                    ):
                        digest = entry.get("key_sha256")
                        if isinstance(digest, str):
                            self.skipped.add(digest)
                            self.skip_causes[digest] = str(
                                entry.get("cause", "")
                            )
                        continue
                    if isinstance(entry, dict) and isinstance(
                        entry.get("id"), str
                    ):
                        key = cache_key(entry["id"], entry.get("request"))
                        previous = self.entries.setdefault(key, entry)
                        if previous != entry:
                            # Не повторяем запрос при конфликте в журнале.
                            self.entries[key] = {
                                "id": entry["id"],
                                "request": entry["request"],
                                "response": None,
                            }
                except (ValueError, RecursionError):
                    continue

    def _append(self, entry: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as out:
            if self.needs_newline:
                print(file=out)
                self.needs_newline = False
            line = json.dumps(entry, ensure_ascii=False)
            print(line.encode("utf8", "backslashreplace").decode(), file=out)

    def cached(self, f: Facts) -> bool:
        body = payload_for(f, self.header)
        return cache_key(str(f.request.request_uuid), body) in self.entries

    def answer(self, f: Facts, client: httpx.Client | None) -> Answer:
        self.source = "missing"
        self.guard.events.clear()
        self.guard.incomplete = False
        self.http_ms = None
        named = "provider" in self.header
        self.guard.single_attempt = named
        self.failure = ""
        payload = payload_for(f, self.header)
        uid = str(f.request.request_uuid)
        key = cache_key(uid, payload)
        digest = sha256(key.encode()).hexdigest()
        entry = self.entries.get(key, {})
        if entry.get("request") == payload:
            self.source = "cache"
            raw = entry.get("response")
        elif self.replay or (
            named
            and digest in self.skipped
            and self.reserve is not None
            and self.reserve.cached(f)
        ):
            if digest in self.skipped:
                self.failure = self.skip_causes.get(digest, "")
                self.source = "breaker"
                raise ProviderSkipped
            raise ValueError("missing response")
        elif self.guard.stopped or (named and not self.remaining):
            self.failure = self.guard.stopped or "limit"
            self.source = "breaker"
            if digest not in self.skipped or (
                named and self.skip_causes.get(digest) != self.failure
            ):
                self.skip_causes[digest] = self.failure
                self._append(
                    {
                        "event": "provider_skipped",
                        "uuid": uid,
                        "key_sha256": digest,
                        **({"cause": self.failure} if named else {}),
                    }
                )
                self.skipped.add(digest)
            raise ProviderSkipped
        else:
            if self.header["mode"] == "demo":
                self.source = "demo"
                raw = demo(f)
            elif client is None:
                raise ValueError("no client")
            else:
                self.source = "live"
                if named:
                    delay = self.next_start - perf_counter()
                    if delay > 0:
                        sleep(delay)
                    self.remaining -= 1
                    self.next_start = perf_counter() + 62
                started = perf_counter()
                raw = complete(client, payload, self.guard)
                self.http_ms = (perf_counter() - started) * 1000
            entry = {"id": uid, "request": payload, "response": raw}
            if self.guard.incomplete:
                entry["incomplete"] = True
            if self.guard.stopped:
                entry["provider_failure"] = self.guard.stopped
            self._append(entry)
            self.entries[key] = entry
        if entry.get("provider_failure"):
            failure = entry["provider_failure"]
            if not isinstance(failure, str) or raw is not None:
                raise ValueError("Invalid failure record")
            self.failure = failure
            raise ProviderFailed
        if entry.get("incomplete") or not isinstance(raw, str):
            raise ValueError("no response")
        answer = Answer.model_validate_json(raw)
        answer.validate_for(f)
        return answer


def report(
    data: InputData,
    journal: Journal,
    client: httpx.Client | None = None,
    monitor: Monitor | None = None,
    backup: Journal | None = None,
    backup_client: httpx.Client | None = None,
    selected: frozenset[str] | None = None,
    *,
    rules_first: bool = False,
    priority_order: tuple[str, ...] | None = None,
    test_uuid: str | None = None,
) -> dict[str, Any]:
    facts, unlinked = analyze(data)
    if backup:
        journal.reserve = backup
    rows = []
    indexed = list(enumerate(facts))
    if priority_order is not None:
        ranks = {uid: i for i, uid in enumerate(priority_order)}
        indexed.sort(
            key=lambda pair: (
                ranks.get(str(pair[1].request.request_uuid), len(ranks)),
                pair[0],
            )
        )
    for input_index, f in indexed:
        start = perf_counter()
        row_start = start
        active = journal
        if monitor and "provider" in journal.header:
            monitor.context.update(
                provider=journal.header["provider"],
                model=journal.header["model"],
            )
        claim = None
        named = "provider" in journal.header
        warnings = list(f.warnings)
        ids = list(f.record_ids)
        action = Action.REVIEW
        reason = "Проверьте актуальность и достоверность источников."
        if "duplicate_request_uuid" in warnings:
            reason = (
                "UUID заявки повторяется. Уточните принадлежность записей; "
                "долг и покрытие не рассчитаны."
            )
        elif "unknown_nominal" in warnings:
            reason = "Неизвестна сумма заявки. Уточните её в учётной системе."
        # Эти приоритеты не меняются при заявлении об оплате.
        deterministic = rules_first and f.action() in (
            Action.NO_URGENCY,
            Action.REQUEST_DOCUMENTS,
        )
        comment_alerts = audit_comments(f) if deterministic else []
        if deterministic:
            action = f.action()
            reason = explain(f, None)
            if comment_alerts:
                warnings.append("comment_conflict")
        elif (
            not warnings
            and selected is not None
            and str(f.request.request_uuid) not in selected
        ):
            warnings.append("outside_selection")
            reason = "Заявка не входит в выбранный набор для вызова модели."
            if priority_order is not None:
                warnings.append("budget_deferred")
                reason = "Вне бюджета. Проверка вручную или другой моделью."
        elif not warnings:
            try:
                try:
                    answer = journal.answer(f, client)
                except (ProviderFailed, ProviderSkipped):
                    if not backup or journal.failure not in {
                        "HTTP 500",
                        "HTTP 502",
                        "HTTP 503",
                        "HTTP 504",
                        "HTTP 408",
                        "ConnectError",
                        "ConnectTimeout",
                        "ReadTimeout",
                        "WriteTimeout",
                        "ReadError",
                        "RemoteProtocolError",
                    }:
                        raise
                    if monitor:
                        monitor.record(
                            str(f.request.request_uuid),
                            journal.source,
                            "fallback",
                            (perf_counter() - start) * 1000,
                            [*journal.guard.events, "fallback_gemini"],
                            journal.http_ms,
                        )
                    active = backup
                    start = perf_counter()
                    answer = backup.answer(f, backup_client)
            except ProviderFailed:
                warnings.append("provider_failed")
                reason = "Сбой при обращении к модели. Проверьте вручную."
            except ProviderSkipped:
                warnings.append("provider_skipped")
                reason = "После сбоя запрос не отправляли. Проверьте вручную."
                if active.failure == "limit":
                    warnings[-1] = "limit_skipped"
                    reason = "Достигнут лимит запуска. Проверьте вручную."
                elif active.failure == "budget_test_failed":
                    warnings[-1] = "budget_test_failed"
                    reason = "Тестовый запрос не прошёл проверку."
            except ClaimDisagreement:
                warnings.append("claim_disagreement")
                ids.extend(c.comment_id for c in f.comments)
                reason = "Сверьте комментарии об оплате с банковскими данными."
            except (ValueError, RecursionError):
                warnings.append("missing_or_invalid_answer")
                reason = (
                    "Нет допустимого ответа модели. Проверьте заявку вручную."
                )
            else:
                action = answer.action
                claim = answer.payment_claim_id
                reason = explain(f, claim) if named else answer.explanation
                ids = list(dict.fromkeys([*ids, *answer.source_ids]))
                if answer.payment_claim_id and f.client_debt_minor:
                    warnings.append("payment_conflict")
        if (
            test_uuid is not None
            and str(f.request.request_uuid) == test_uuid
            and action == Action.REVIEW
            and not journal.guard.stopped
        ):
            journal.guard.stopped = "budget_test_failed"
        routed = not (
            deterministic or f.warnings or "outside_selection" in warnings
        )
        if monitor and deterministic:
            elapsed = (perf_counter() - row_start) * 1000
            monitor.record(
                str(f.request.request_uuid),
                "rules",
                "rules",
                elapsed,
                ["comment_conflict"] if comment_alerts else [],
            )
            monitor.record_application("rules", "rules", elapsed)
        elif monitor:
            if named:
                monitor.context.update(
                    provider=active.header["provider"],
                    model=active.header["model"],
                )
            outcome = (
                "data_blocked"
                if f.warnings
                else ("structured_valid" if named else "accepted")
            )
            if not f.warnings and action == Action.REVIEW:
                outcome = warnings[0]
            events = (
                []
                if f.warnings or "outside_selection" in warnings
                else list(active.guard.events)
            )
            if action == Action.REVIEW:
                events.append("manual_review")
            if "duplicate_request_uuid" in warnings:
                events.append("duplicate_request_uuid")
            monitor.record(
                str(f.request.request_uuid),
                "input"
                if f.warnings or "outside_selection" in warnings
                else active.source,
                outcome,
                (perf_counter() - start) * 1000,
                events,
                None
                if f.warnings or "outside_selection" in warnings
                else active.http_ms,
                request_input_index=(
                    input_index
                    if "duplicate_request_uuid" in warnings
                    else None
                ),
            )
            monitor.record_application(
                "input"
                if f.warnings or "outside_selection" in warnings
                else monitor.context["provider"],
                outcome,
                (perf_counter() - row_start) * 1000,
            )
        rows.append(
            {
                "request_uuid": str(f.request.request_uuid),
                "request_number": f.request.request_number,
                **(
                    {
                        "request_record_id": f.request.record_id,
                        "request_input_index": input_index,
                    }
                    if "duplicate_request_uuid" in warnings
                    else {}
                ),
                "client_debt_minor": f.client_debt_minor,
                "uncovered_minor": f.uncovered_minor,
                "documents_confirmed": f.documents_confirmed,
                "due": f.due,
                "action": action,
                "explanation": reason,
                "source_ids": ids,
                "warnings": warnings,
                **(
                    dict(
                        provider=active.header["provider"] if routed else None,
                        model=active.header["model"] if routed else None,
                        prompt_version=active.header["prompt_version"]
                        if routed
                        else None,
                        fallback=active is not journal,
                        primary_status=journal.failure
                        if active is not journal
                        else None,
                        payment_claim_id=claim,
                        structured_valid=routed and action != Action.REVIEW,
                        explanation_source="python",
                        llm_wording_validated=False,
                    )
                    if named or deterministic
                    else {}
                ),
                **(
                    dict(
                        decision_source=(
                            "rules"
                            if deterministic
                            else "manual_review"
                            if action == Action.REVIEW
                            else "demo"
                            if journal.header["mode"] == "demo"
                            else "llm"
                        ),
                        comments_uninterpreted=bool(f.comments)
                        and (deterministic or action == Action.REVIEW),
                    )
                    if rules_first
                    else {}
                ),
                **(
                    {
                        "llm_called": False,
                        "comment_review_method": "local_patterns_v1",
                        "comment_review_status": (
                            "potential_conflict"
                            if comment_alerts
                            else "no_explicit_conflict"
                            if f.comments
                            else "no_comments"
                        ),
                        "comment_alerts": comment_alerts,
                    }
                    if deterministic
                    else {}
                ),
            }
        )
    if priority_order is not None:
        rows = [
            r
            for _, r in sorted(
                zip((i for i, _ in indexed), rows, strict=True),
                key=lambda x: x[0],
            )
        ]
    return {
        "checked_at": data.checked_at.isoformat(),
        "currency": data.currency,
        "model": journal.header["model"],
        **({"backup_model": backup.header["model"]} if backup else {}),
        "mode": journal.header["mode"],
        **({"rules_first": True} if rules_first else {}),
        **(
            {
                "selection_sha256": sha256(
                    json.dumps(
                        sorted(selected), separators=(",", ":")
                    ).encode()
                ).hexdigest()
            }
            if selected is not None
            else {}
        ),
        "requests": rows,
        "unlinked_comment_ids": [c.comment_id for c in unlinked],
    }
