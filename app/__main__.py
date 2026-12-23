"""Запуск CLI командой python -m app."""

import argparse


def main() -> None:
    """Показывает справку по аргументам командной строки."""
    parser = argparse.ArgumentParser(
        prog="python -m app",
        description="Помощник по разбору задержек оплаты.",
    )
    parser.parse_args()
    parser.print_help()


if __name__ == "__main__":
    main()
