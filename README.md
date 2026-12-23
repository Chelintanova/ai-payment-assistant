# Помощник по разбору задержек оплаты

Для запуска нужны Python 3.12 и uv. Пока доступна только справка CLI.
Выполните в корне проекта в PowerShell

```powershell
uv sync
uv run python -m app --help
```

## Проверки

| Make | PowerShell без Make |
| --- | --- |
| `make lint` | `uv run ruff check app tests`, затем `uv run ruff format --check app tests` и `uv run mypy` |
| `make format` | `uv run ruff format app tests` |
| `make test` | `uv run pytest` |
