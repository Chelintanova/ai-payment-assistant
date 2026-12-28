"""Воспроизведение полного отчёта из реальных ответов Groq и Gemini.

Назначение: получить итоговый JSON по всем 300 заявкам, не обращаясь
к внешним API и не повторяя уже выполненные эксперименты.

Порядок работы:
1. Проверяет SHA-256 исходных данных, архива Groq v2 и каждого файла
   доказательств. Восстанавливает тела запросов и проверяет их совпадение
   с оригинальными запросами. Создаёт журнал groq-v2-imported.jsonl.
2. Повторно обрабатывает 20 реальных ответов Groq через Python:
   сверяет структуру, действие, источники и комментарий об оплате.
3. Использует Replay из tools/replay.py для восстановления исторических
   ответов Gemini. Эталонные отчёты должны совпасть с результатом.
4. Объединяет результаты по UUID без дублей. Если доступен проверенный
   ответ Groq v2, использует его; иначе — результат эксперимента Gemini.
   Недопустимые или отсутствующие ответы направляет на ручную проверку.
   Финансовые суммы и пояснения формируются из проверенных фактов.
5. Сохраняет main-combined.json, summary.json, stale.json,
   actual-app-validation.json, remaining-uuids.json и импортированный
   журнал и CSV-таблицы в run-output/combined. Повтор даёт те же байты;
   существующие отличающиеся файлы не перезаписываются.

Запуск: make replay или uv run python -m tools.replay_combined.
Результат объединяет два независимых эксперимента, не фактическое
переключение между моделями. Новых сетевых запросов нет.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from app.csv_report import render_csv
from app.providers import GEMINI, GROQ, explain, payload_for
from app.report import Journal, report
from app.rules import Action
from tools.replay import (
    Replay,
    data,
    facts,
    pretty,
    root,
    stale,
    uid,
    verify_historical,
)

ARCHIVE = root / "evidence" / "gpt-oss-v2-same20-evidence.zip"
ARCHIVE_SHA256 = (
    "bc00c8396d0813b5b14f4b8a0be33419ecbf761ecf40d0bd003e9f22e8a47ce9"
)
FACTS_SHA256 = (
    "039213bfd987d15dc185e52fb3bb3d053fd4ec30780b1a8145ef19f8fdca9c16"
)


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def compact(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":")
    ).encode()


def write_exact(path: Path, value: bytes) -> None:
    """Записывает результат; при повторе сверяет байты."""
    if path.exists():
        require(
            path.read_bytes() == value, f"Different existing output: {path}"
        )
    else:
        path.write_bytes(value)


def groq_import(out: Path) -> tuple[Journal, dict[str, dict[str, Any]]]:
    """Проверяет доказательства Groq и создаёт журнал для валидатора."""
    require(
        sha(ARCHIVE.read_bytes()) == ARCHIVE_SHA256, "Archive hash mismatch"
    )
    require(
        sha((root / "Заявки.json").read_bytes()) == FACTS_SHA256,
        "Fixture mismatch",
    )
    journal_rows: list[dict[str, Any]] = [GROQ.header()]
    index: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest = z.read("SHA256SUMS").decode("utf-8").splitlines()
        for line in manifest:
            expected, name = line.split("  ", 1)
            require(
                sha(z.read(name)) == expected,
                f"Evidence hash mismatch: {name}",
            )
        for ordinal in range(20):
            prefix = f"case-{ordinal:02d}/"
            expected = json.loads(z.read(prefix + "expected.json"))
            meta = json.loads(z.read(prefix + "metadata.json"))
            review = json.loads(z.read(prefix + "review.json"))
            req_raw = z.read(prefix + "request.json")
            response = z.read(prefix + "response.raw")
            p = int(expected["source_position"])
            fact = facts[p]
            request = payload_for(fact, GROQ.header())
            key = uid(fact)
            require(key not in index, "Duplicate selected UUID")
            require(expected["position"] == ordinal, "Wrong ordinal")
            require(compact(request) == req_raw, "Request payload mismatch")
            require(
                sha(req_raw) == expected["sha256"] == meta["sha256"],
                "Request hash",
            )
            require(sha(response) == meta["response_sha256"], "Response hash")
            require(meta["status"] == 200, "Non-200 archived response")
            raw = json.loads(response)["choices"][0]["message"]["content"]
            require(isinstance(raw, str), "Missing completion content")
            journal_rows.append(
                {"id": key, "request": request, "response": raw}
            )
            index[key] = {
                "origin": "groq_v2_actual_single",
                "status": "accepted_structured",
                "ordinal": ordinal,
                "source_position": p,
                "request_sha256": sha(req_raw),
                "raw_response_sha256": sha(response),
                "content_utf8_sha256": sha(raw.encode("utf-8")),
                "raw_archive": ARCHIVE.name,
                "member": prefix + "response.raw",
                "standalone_verdict": review["decision"],
                "expected_action": expected["action"],
                "expected_payment_claim_id": expected["payment_claim_id"],
            }
    require(len(index) == 20, "Expected 20 unique actual Groq cases")
    payload = b"".join(compact(x) + b"\n" for x in journal_rows)
    journal_path = out / "groq-v2-imported.jsonl"
    write_exact(journal_path, payload)
    return Journal(journal_path, None), index


def build(out: Path, *, emit_summary: bool = True) -> None:
    """Повторяет оба эксперимента и сохраняет объединённый отчёт."""
    out.mkdir(parents=True, exist_ok=True)
    journal, groq_index = groq_import(out)
    preview = Replay(root / "evidence" / "groups")
    hist = preview.render(data)
    verify_historical("main.json", pretty(json.loads(hist)))
    stale_raw = Replay(root / "evidence" / "groups").render(stale)
    verify_historical("stale.json", pretty(json.loads(stale_raw)))
    old = json.loads(hist)
    actual = report(data, journal)
    require(
        actual == report(data, Journal(journal.path, None)),
        "Groq replay not deterministic",
    )
    validations = []
    full_app_accepted = 0
    rows: list[dict[str, Any]] = []
    remaining: list[str] = []
    for fact, original, rr in zip(
        facts, old["requests"], actual["requests"], strict=True
    ):
        key = uid(fact)
        require(
            key == original["request_uuid"] == rr["request_uuid"],
            "UUID mismatch",
        )
        for k in (
            "client_debt_minor",
            "uncovered_minor",
            "documents_confirmed",
            "due",
        ):
            require(original[k] == rr[k], f"Fact mismatch {key}: {k}")
        row = dict(original)
        status = original["evidence"]["status"]
        if key in groq_index:
            evidence = dict(groq_index[key])
            # Результат должен совпадать с проверенными вручную метками.
            require(
                rr["structured_valid"], "Actual Groq app validation failed"
            )
            require(
                rr["action"] == evidence["expected_action"], "Action mismatch"
            )
            require(
                rr["payment_claim_id"]
                == evidence["expected_payment_claim_id"],
                "Claim mismatch",
            )
            require(
                status == "accepted",
                "Groq and Preview coverage unexpectedly differ",
            )
            row = dict(rr)
            row["evidence"] = evidence
            row["fallback"] = False
            row["origin_selection"] = "offline_priority_groq_v2"
            validations.append(
                dict(
                    ordinal=evidence["ordinal"],
                    source_position=evidence["source_position"],
                    accepted=rr["structured_valid"],
                    expected=evidence["expected_action"],
                    actual=rr["action"],
                    comment=rr["payment_claim_id"]
                    == evidence["expected_payment_claim_id"],
                    error="",
                    standalone=evidence["standalone_verdict"],
                    request_sha256=evidence["request_sha256"],
                    raw_response_sha256=evidence["raw_response_sha256"],
                    response_content_sha256=evidence["content_utf8_sha256"],
                    operational_explanation=rr["explanation"],
                )
            )
            full_app_accepted += 1
        elif status == "accepted":
            answer = preview.answers[key]
            answer.validate_for(fact)
            row.update(
                explanation=explain(fact, answer.payment_claim_id),
                payment_claim_id=answer.payment_claim_id,
                provider=GEMINI.name,
                model=GEMINI.model,
                prompt_version="historical_preview_single_or_group_v1",
                structured_valid=True,
                explanation_source="python",
                llm_wording_validated=False,
                fallback=False,
                origin_selection="offline_historical_preview",
            )
        else:
            row.update(
                provider=None,
                model=None,
                prompt_version=None,
                structured_valid=False,
                payment_claim_id=None,
                explanation_source="python",
                llm_wording_validated=False,
                fallback=False,
                origin_selection="manual_review",
            )
            if status == "unattempted":
                remaining.append(key)
                row["warnings"] = ["llm_unattempted"]
                row["explanation"] = (
                    "Модель ещё не запрашивалась. "
                    "Требуется проверка сотрудником."
                )
            elif status.startswith("error_"):
                row["provider"] = GEMINI.name
                row["model"] = GEMINI.model
                row["warnings"] = ["provider_failed"]
                row["explanation"] = (
                    "API модели не вернул ответ. "
                    "Требуется проверка сотрудником."
                )
            elif status == "invalid_answer":
                row["provider"] = GEMINI.name
                row["model"] = GEMINI.model
                row["warnings"] = ["missing_or_invalid_answer"]
            elif status == "single_null":
                row["provider"] = GEMINI.name
                row["model"] = GEMINI.model
                row["warnings"] = ["model_response_missing"]
                row["explanation"] = (
                    "Ответ модели отсутствует. Требуется проверка сотрудником."
                )
            require(
                row["action"] == Action.REVIEW, "Unverified row must be review"
            )
        rows.append(row)
    require(full_app_accepted == 20 and len(rows) == 300, "Coverage mismatch")
    require(len(remaining) == 5, "Remaining set mismatch")
    require(
        len({r["request_uuid"] for r in rows}) == 300, "Duplicate request UUID"
    )
    summary = dict(
        total=len(rows),
        structured_valid=sum(bool(r["structured_valid"]) for r in rows),
        groq_v2_actual=full_app_accepted,
        historical_preview_actual=sum(
            r.get("origin_selection") == "offline_historical_preview"
            for r in rows
        ),
        unattempted=len(remaining),
        manual_review=sum(r["action"] == Action.REVIEW for r in rows),
        origins=dict(Counter(r["evidence"]["status"] for r in rows)),
        selection=(
            "Отчёт объединяет два отдельных эксперимента офлайн; "
            "это не результат фактического переключения на резервную модель."
        ),
    )
    result = dict(
        checked_at=old["checked_at"],
        currency=old["currency"],
        mode="offline_combined_actual_evidence",
        summary=summary,
        requests=rows,
        unlinked_comment_ids=old["unlinked_comment_ids"],
    )
    validations.sort(key=lambda item: item["ordinal"])
    write_exact(
        out / "actual-app-validation.json",
        json.dumps(validations, ensure_ascii=False, indent=2).encode(),
    )
    write_exact(out / "main-combined.json", pretty(result))
    write_exact(out / "stale.json", pretty(json.loads(stale_raw)))
    write_exact(out / "main-combined.csv", render_csv(result))
    write_exact(out / "stale.csv", render_csv(json.loads(stale_raw)))
    write_exact(out / "remaining-uuids.json", pretty(remaining))
    write_exact(out / "summary.json", pretty(summary))
    for name in (
        "actual-app-validation.json",
        "main-combined.json",
        "main-combined.csv",
        "stale.json",
        "stale.csv",
        "remaining-uuids.json",
        "summary.json",
        "groq-v2-imported.jsonl",
    ):
        verify_historical("combined/" + name, (out / name).read_bytes())
    if emit_summary:
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=root / "run-output" / "combined"
    )
    build(parser.parse_args().out)
