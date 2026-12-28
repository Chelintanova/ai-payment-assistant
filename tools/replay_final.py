"""Финальный офлайн-отчёт после повторного прогона 22 заявок.

Сначала воспроизводится исторический отчёт 260/40, затем проверяются
контрольные суммы исходных файлов повторного прогона, точные запросы
и валидность сохранённых ответов Groq. Заменяются только 22 ранее
непринятые рекомендации. Финансовые факты остаются неизменными.
Три независимых эксперимента объединяются офлайн, без вызовов API.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from app.csv_report import render_csv
from app.providers import GROQ, payload_for
from app.report import Journal, cache_key, report
from tools.replay import data, facts, parse, pretty, root, uid
from tools.replay_combined import build as build_historical
from tools.replay_combined import compact, require, sha, write_exact

EVIDENCE = root / "evidence" / "groq-recheck22"
HASHES = {
    "groq.jsonl": (
        "6cf83ac3f49d466e7ff1c0392b981f4666f773c17674aefd368bb4c0e3359e7c"
    ),
    "selected-uuids.json": (
        "a7693a9d10988f83a33b28bdde0e9ab536f06f36bd8731baf81d9ba6599d1c03"
    ),
    "first-metrics.json": (
        "0c0f2ee9bdd4a270068dd3673437f29acaf57c3ad5a318b4cc62b96267e56884"
    ),
    "final-metrics.json": (
        "bdc865d8762f15a181c43ba9abeb8033aee11fec9a6ca5fbc152b8da0ddef961"
    ),
    "first.json": (
        "984362f4cb307260e75b22cc64e433dbbd322bdd558b5e5f47dd96a8e1d73485"
    ),
    "final.json": (
        "2e75c04281989c9cb12383d553ea8523c16f0fad7cb34e8f99c88fc9e8505df5"
    ),
}
RECHECK_STATUSES = {
    "error_503": 15,
    "single_null": 1,
    "invalid_answer": 1,
    "unattempted": 5,
}


def load_evidence(folder: Path) -> dict[str, bytes]:
    """Проверяет неизменность всех файлов двух локальных запусков."""
    values = {}
    for name, digest in HASHES.items():
        raw = (folder / name).read_bytes()
        require(sha(raw) == digest, f"Нарушена целостность: {name}")
        values[name] = raw
    return values


def recheck(
    original: dict[str, Any], files: dict[str, bytes]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Сверяет выборку, журнал, метрики и полностью повторяет валидацию."""
    selection = parse(files["selected-uuids.json"])
    require(
        isinstance(selection, list)
        and len(selection) == len(set(selection)) == 22,
        "Ожидаются 22 уникальных UUID",
    )
    selected = frozenset(selection)
    expected = {
        row["request_uuid"]: row
        for row in original["requests"]
        if not row["structured_valid"]
        and row["evidence"]["status"] in RECHECK_STATUSES
    }
    require(selected == expected.keys(), "Выборка повторного прогона изменена")
    require(
        dict(Counter(r["evidence"]["status"] for r in expected.values()))
        == RECHECK_STATUSES,
        "Не совпали исходные причины ручной проверки",
    )
    fact_map = {uid(f): (i, f) for i, f in enumerate(facts)}
    lines = files["groq.jsonl"].splitlines()
    require(parse(lines[0]) == GROQ.header(), "Неверная модель журнала")
    index: dict[str, dict[str, Any]] = {}
    skipped: set[str] = set()
    for line_no, line in enumerate(lines[1:], 2):
        entry = parse(line)
        if entry.get("event") == "provider_skipped":
            key = entry["uuid"]
            require(
                key in selected
                and key not in skipped
                and entry["cause"] == "limit",
                "Неожиданная запись о пропуске",
            )
            request = payload_for(fact_map[key][1], GROQ.header())
            require(
                entry["key_sha256"] == sha(cache_key(key, request).encode()),
                "Хеш пропущенного запроса не совпал",
            )
            skipped.add(key)
            continue
        key = entry["id"]
        require(
            set(entry) == {"id", "request", "response"}
            and key in selected
            and key not in index
            and isinstance(entry["response"], str),
            "Неверный или повторный ответ",
        )
        position, fact = fact_map[key]
        require(not fact.warnings, "Нельзя отправлять некорректные данные")
        require(
            entry["request"] == payload_for(fact, GROQ.header()),
            "Запрос не соответствует проверенным фактам",
        )
        index[key] = {
            "origin": "groq_recheck22_actual_single",
            "status": "accepted_structured",
            "source_position": position,
            "journal": "evidence/groq-recheck22/groq.jsonl",
            "journal_line": line_no,
            "journal_entry_sha256": sha(line),
            "request_canonical_sha256": sha(compact(entry["request"])),
            "content_utf8_sha256": sha(entry["response"].encode("utf-8")),
            "previous_evidence": expected[key]["evidence"],
        }
    require(len(index) == 22 and len(skipped) == 3, "Неполный журнал")
    first = parse(files["first.json"])
    final = parse(files["final.json"])
    first_ids = {
        r["request_uuid"] for r in first["requests"] if r["structured_valid"]
    }
    require(
        len(first_ids) == 19 and selected - first_ids == skipped,
        "Не совпали 19 ответов первого запуска и 3 пропуска",
    )
    for name, attempts, accepted, sources in (
        (
            "first-metrics.json",
            19,
            19,
            {"input": 278, "live": 19, "breaker": 3},
        ),
        ("final-metrics.json", 3, 22, {"input": 278, "cache": 19, "live": 3}),
    ):
        metrics = parse(files[name])
        require(
            metrics["provider"] == GROQ.name
            and metrics["model"] == GROQ.model
            and metrics["events"].get("http_attempt") == attempts
            and metrics["events"].get("http_200") == attempts
            and metrics["application_outcomes"]["structured_valid"] == accepted
            and metrics["sources"] == sources
            and metrics["network_by_provider"]["groq"]["count"] == attempts,
            "Метрики не согласуются с журналом",
        )
    for key in index:
        index[key]["live_run"] = "first" if key in first_ids else "second"
    journal = Journal(EVIDENCE / "groq.jsonl", None)
    require(len(journal.entries) == 22, "Кэш не содержит 22 ответа")
    replayed = report(data, journal, selected=selected)
    require(replayed == final, "Офлайн-повтор не совпал с live-отчётом")
    return replayed, index


def build(out: Path) -> None:
    """Собирает итог 282/18, сохраняя исходные эксперименты отдельно."""
    files = load_evidence(EVIDENCE)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".historical-replay-") as temp:
        historical = Path(temp)
        build_historical(historical, emit_summary=False)
        original = parse((historical / "main-combined.json").read_bytes())
        stale_json = (historical / "stale.json").read_bytes()
        stale_csv = (historical / "stale.csv").read_bytes()
    replayed, index = recheck(original, files)
    validations = []
    rows = []
    for old, new in zip(
        original["requests"], replayed["requests"], strict=True
    ):
        key = old["request_uuid"]
        require(key == new["request_uuid"], "Порядок UUID различается")
        if key not in index:
            rows.append(old)
            continue
        require(
            new["structured_valid"] and not old["structured_valid"],
            "Неверная замена",
        )
        for field in (
            "client_debt_minor",
            "uncovered_minor",
            "documents_confirmed",
            "due",
        ):
            require(old[field] == new[field], f"Изменились факты: {field}")
        evidence = index[key]
        row = dict(new)
        row["evidence"] = evidence
        row["origin_selection"] = "offline_groq_recheck22"
        rows.append(row)
        validations.append(
            {
                "request_uuid": key,
                "request_number": new["request_number"],
                "accepted": True,
                "action": new["action"],
                "payment_claim_id": new["payment_claim_id"],
                "previous_status": evidence["previous_evidence"]["status"],
                "journal_line": evidence["journal_line"],
                "live_run": evidence["live_run"],
                "request_canonical_sha256": evidence[
                    "request_canonical_sha256"
                ],
                "content_utf8_sha256": evidence["content_utf8_sha256"],
                "operational_explanation": new["explanation"],
            }
        )
    remaining = [row for row in rows if not row["structured_valid"]]
    require(
        len(rows) == len({row["request_uuid"] for row in rows}) == 300
        and len(remaining) == 18
        and all(
            row["warnings"] == ["unknown_nominal"]
            and row["action"] == "review"
            for row in remaining
        )
        and len(validations) == 22,
        "Итог не соответствует 282/18",
    )
    summary = dict(
        total=len(rows),
        structured_valid=282,
        groq_v2_actual=20,
        historical_preview_actual=240,
        groq_recheck22_actual=22,
        unattempted=0,
        manual_review=len(remaining),
        origins=dict(Counter(r["evidence"]["status"] for r in rows)),
        actions=dict(Counter(r["action"] for r in rows)),
        selection=(
            "Отчёт объединяет исторические эксперименты Gemini и Groq и "
            "два запуска повторной проверки 22 заявок офлайн; "
            "это не единый live-прогон и не фактический fallback."
        ),
    )
    result = dict(
        checked_at=original["checked_at"],
        currency=original["currency"],
        mode="offline_combined_actual_evidence",
        summary=summary,
        requests=rows,
        unlinked_comment_ids=original["unlinked_comment_ids"],
    )
    write_exact(out / "main-combined.json", pretty(result))
    write_exact(out / "main-combined.csv", render_csv(result))
    write_exact(out / "summary.json", pretty(summary))
    write_exact(out / "stale.json", stale_json)
    write_exact(out / "stale.csv", stale_csv)
    write_exact(out / "recheck-validation.json", pretty(validations))
    write_exact(
        out / "remaining-uuids.json",
        pretty([r["request_uuid"] for r in remaining]),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=root / "run-output" / "final"
    )
    build(parser.parse_args().out)
