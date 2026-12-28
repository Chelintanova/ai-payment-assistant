"""Точка входа CLI: координирует запуск программы и запись результата.

Получает проверенную конфигурацию из cli.py, открывает ресурсы запуска,
передаёт управление report.py, сохраняет JSON, CSV и метрики при наличии.
Финансовая логика и настройки CLI вынесены в отдельные модули.
"""

import json

from app.cli import parse_cli, prepare_run
from app.csv_report import render_csv
from app.report import report


def main() -> None:
    """Запускает обработку заявок с проверенной конфигурацией."""
    config = parse_cli()
    args = config.args
    if config.budget is not None:
        print(
            json.dumps(config.budget.summary(), ensure_ascii=False, indent=2)
        )
    with prepare_run(config) as run:
        result = report(
            config.data,
            run.journal,
            run.client,
            run.monitor,
            run.backup,
            run.backup_client,
            config.selected,
            rules_first=args.rules_first,
            priority_order=config.budget.ordered_uuids
            if config.budget
            else None,
            test_uuid=config.budget.test_uuid if config.budget else None,
        )

    if config.budget is not None:
        result["budget_plan"] = config.budget.summary()
        result["budget_plan"]["actual_new_requests"] = (
            len(config.budget.fresh_uuids) - run.journal.remaining
        )
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.csv_output.write_bytes(render_csv(result))
    if run.monitor and args.metrics:
        run.monitor.write(args.metrics)


if __name__ == "__main__":
    main()
