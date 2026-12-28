"""Формирует офлайн-бенчмарк на русском по сохранённым замерам времени."""

import json
from math import ceil
from pathlib import Path
from statistics import mean
from typing import Any

from pilots.local20 import EXPECTED, PILOTS


def stats(times: list[float]) -> str:
    if not times:
        return "n=0, время не измерено"
    values = sorted(times)
    n = len(values)
    return (
        f"n={n}, среднее {mean(values):.3f} с, "
        f"p50 {values[ceil(n * 0.50) - 1]:.3f} с, "
        f"p95 {values[ceil(n * 0.95) - 1]:.3f} с"
    )


def provider(path: Path, name: str) -> str:
    if not path.exists():
        return "Не измерено. Число ошибок и таймаутов неизвестно."
    rows = json.loads(path.read_bytes())["cases"]
    if [r["position"] for r in rows] != list(EXPECTED):
        raise ValueError("Different sample")
    times = []
    attempts: list[dict[str, Any]] = []
    failed = rejected = wrong = 0
    for row in rows:
        a = row["groq" if name == "groq" else "local"]
        if name == "groq":
            calls = [row["attempt"]] if row["attempt"] else []
        else:
            calls = row["attempts"]
        if not calls:
            continue
        attempts.extend(calls)
        times.append(
            sum(x.get("ms", x.get("elapsed_ms")) for x in calls) / 1000
        )
        failed += a["status"] == "failed"
        rejected += a["status"] == "rejected"
        wrong += a["status"] == "accepted" and not a["correct_action"]
    errors = sum(x.get("http") != 200 or "error" in x for x in attempts)
    timeouts = sum("timeout" in x.get("error", "").lower() for x in attempts)
    return (
        f"{stats(times)} на заявку. Запросов {len(attempts)}, "
        f"ошибок запросов {errors}, из них таймаутов {timeouts}. "
        f"Заявок со сбоем {failed}, отклонено проверкой {rejected}, "
        f"ошибочно принято действий {wrong}, без попытки {20 - len(times)}."
    )


def benchmark() -> str:
    data = json.loads((PILOTS / "preview-times.json").read_bytes())
    singles = [float(x[2]) for x in data["events"]]
    groups = data["groups"]
    elapsed = [(g["end_ns"] - g["start_ns"]) / 1e9 for g in groups]
    good = [
        t for t, g in zip(elapsed, groups, strict=True) if g["http"] == 200
    ]
    return f"""# Время обработки

**При переходе на локальную модель время ответа может увеличиться.**
Автоматический переход выключен. Для его включения нужна проверка тех же
20 заявок на ноутбуке, сопоставимое качество действий и объяснений,
проверенные ссылки и отсутствие принятых опасных рекомендаций.

## Одиночные запросы

- Groq GPT-OSS-120B.
  {provider(PILOTS / "groq-oss120b-20/comparison.json", "groq")}
- Локальная Qwen 2.5 3B.
  {provider(PILOTS / "local-qwen25-3b/comparison.json", "local")}
- Облачная Gemini Preview. {stats(singles)} на заявку по журналу событий.
  На 20 заявок есть 20 ответов, ошибок и таймаутов в 19 замерах нет.
  Для позиции 8 время неизвестно. Два последующих запроса вне пилота исключены.

Среднее арифметическое включает замеренные попытки со сбоями.
Для одной заявки суммируется время её HTTP-попыток, включая повтор Qwen.
Паузы между вызовами и расчёт Python исключены. Холодный старт может
попасть в первый замер. Перцентили по ближайшему верхнему рангу.
Сравнивайте одинаковые выборки с учётом отказов и качества.

## Исторические группы Gemini Preview

По пять заявок за вызов. Все группы, включая два HTTP 503 и ноль таймаутов,
дают {stats(elapsed)} на группу, в среднем {mean(elapsed) / 5:.3f} с на заявку.
Успешные группы дают {stats(good)} на группу, {mean(good) / 5:.3f} с на заявку.
Длительность оценена по разности времени записи request.json и status.json
на исходной машине с учётом локального ввода-вывода. Отметки сохранены
в preview-times.json. Деление на пять характеризует пропускную способность.
Каждая заявка ждёт завершения всей группы.
"""


if __name__ == "__main__":
    text = benchmark()
    (PILOTS / "benchmark-generated.md").write_text(text, encoding="utf-8")
    print(text)
