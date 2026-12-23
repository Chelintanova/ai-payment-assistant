.PHONY: lint format test

lint:
	uv run ruff check app tests
	uv run ruff format --check app tests
	uv run mypy

format:
	uv run ruff format app tests

test:
	uv run pytest
