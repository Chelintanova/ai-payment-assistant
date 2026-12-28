"""Табличное представление проверенного JSON-отчёта.

Одна строка соответствует одной заявке, включая ручные проверки и
конфликтующие UUID. Экспорт не выполняет финансовых расчётов, не
вызывает модель и не меняет исходный отчёт. Исходные суммы сохраняются
в копейках, дополнительно отображаются в рублях для удобства Excel.
"""

import csv
import io
import json
from pathlib import Path
from typing import Any

COLUMNS = (
    "request_number",
    "request_uuid",
    "position",
    "request_record_id",
    "request_input_index",
    "currency",
    "client_debt_minor",
    "uncovered_minor",
    "client_debt",
    "uncovered",
    "documents_confirmed",
    "due",
    "action",
    "explanation",
    "source_ids_count",
    "source_ids",
    "warnings",
    "payment_claim_id",
    "provider",
    "model",
    "prompt_version",
    "structured_valid",
    "fallback",
    "primary_status",
    "decision_source",
    "evidence_status",
    "comment_alerts",
)


def csv_path(output: Path) -> Path:
    """Выбирает CSV рядом с JSON, не меняя путь самого отчёта."""
    if output.suffix.lower() == ".csv":
        return output.with_name(output.name + ".csv")
    return output.with_suffix(".csv")


def _cell(value: Any) -> str | int:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    text = str(value)
    # Не интерпретировать пользовательские строки как формулы Excel.
    if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(
        ("\t", "\r", "\n")
    ):
        return "'" + text
    return text


def _major(minor: int | None) -> str:
    """Перевод копеек в рубли без float; неизвестная сумма остаётся пустой."""
    if minor is None:
        return ""
    units, cents = divmod(abs(minor), 100)
    sign = "-" if minor < 0 else ""
    return f"{sign}{units},{cents:02d}"


def render_csv(result: dict[str, Any]) -> bytes:
    """Создаёт воспроизводимый CSV с UTF-8 BOM и разделителем ';'."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS, delimiter=";")
    writer.writeheader()
    for position, row in enumerate(result["requests"]):
        values = {name: _cell(row.get(name)) for name in COLUMNS}
        values.update(
            position=position,
            currency=_cell(result["currency"]),
            client_debt=_major(row.get("client_debt_minor")),
            uncovered=_major(row.get("uncovered_minor")),
            source_ids_count=len(row.get("source_ids", [])),
            evidence_status=_cell(row.get("evidence", {}).get("status")),
            decision_source=_cell(
                row.get("decision_source", row.get("origin_selection"))
            ),
        )
        writer.writerow(values)
    return stream.getvalue().encode("utf-8-sig")


def is_report_csv(path: Path) -> bool:
    """Разрешает повторно обновлять только CSV нашего формата."""
    with path.open("rb") as file:
        return file.readline() == render_csv({"requests": [], "currency": ""})
