"""Офлайн-планирование предстоящего запуска Groq без API и ключей."""

import argparse
import json
from pathlib import Path

from app.budget import build_plan
from app.input_data import load_input


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--requests-left", type=int, default=100)
    parser.add_argument("--tokens-left", type=int, default=200_000)
    parser.add_argument("--rules-first", action="store_true")
    args = parser.parse_args()
    try:
        result = build_plan(
            load_input(args.input),
            args.requests_left,
            args.tokens_left,
            rules_first=args.rules_first,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
