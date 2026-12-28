"""Последовательное сравнение через Ollama.

Без учётных данных, прокси и внешней конечной точки API.
"""

import argparse
import json
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx

from app.input_data import load_input
from app.model import prompt
from app.report import Journal, ProviderFailed, ProviderSkipped, cache_key
from app.rules import Facts, analyze

PILOTS = Path(__file__).resolve().parent
ROOT = PILOTS.parent
URL = "http://127.0.0.1:11434/v1/"
MODEL = "qwen2.5:3b"
HEADER = dict(
    mode="live", model=MODEL, endpoint=sha256(URL.encode()).hexdigest()
)
# Метки зафиксированы по документам, покрытию и проверке комментариев.
EXPECTED = {
    0: "request_documents",
    1: "no_urgency",
    2: "contact_client",
    3: "request_documents",
    4: "verify_payment",
    5: "no_urgency",
    8: "verify_payment",
    11: "no_urgency",
    13: "no_urgency",
    20: "verify_payment",
    23: "contact_client",
    29: "request_documents",
    30: "contact_client",
    33: "contact_client",
    135: "contact_client",
    149: "request_documents",
    154: "request_documents",
    210: "contact_client",
    217: "request_documents",
    26: "verify_payment",
}


def save(path: Path, obj: object) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )


class Capture(httpx.BaseTransport):
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.transport = httpx.HTTPTransport(retries=0, trust_env=False)
        self.count = 0

    def close(self) -> None:
        self.transport.close()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if (
            str(request.url) != URL + "chat/completions"
            or "authorization" in request.headers
        ):
            raise ValueError("unexpected endpoint or credentials")
        self.count += 1
        base = self.folder / f"{self.count:03}"
        base.with_suffix(".request").write_bytes(request.content)
        uid = json.loads(
            json.loads(request.content)["messages"][1]["content"]
        )["request_uuid"]
        meta: dict[str, Any] = dict(
            uuid=uid, url=str(request.url), model=MODEL
        )
        start = time.monotonic()
        try:
            response = self.transport.handle_request(request)
            meta["http"] = response.status_code
            try:
                base.with_suffix(".response").write_bytes(response.read())
            finally:
                response.close()
            return httpx.Response(
                response.status_code, content=response.content
            )
        except httpx.HTTPError as exc:
            meta["error"] = type(exc).__name__
            raise
        finally:
            meta["elapsed_ms"] = round((time.monotonic() - start) * 1000)
            save(base.with_suffix(".json"), meta)


def assess(
    j: Journal, f: Facts, expected: str, client: httpx.Client | None
) -> dict[str, Any]:
    status = "accepted"
    try:
        j.answer(f, client)
    except ProviderSkipped:
        status = "skipped"
    except ProviderFailed:
        status = "failed"
    except (ValueError, RecursionError):
        status = "rejected"
    payload = prompt(f, j.header["model"])
    entry = j.entries.get(cache_key(str(f.request.request_uuid), payload))
    if not entry and status != "skipped":
        raise ValueError("Incomplete journal or different prompt")
    try:
        raw = json.loads((entry or {}).get("response") or "null")
    except (ValueError, RecursionError):
        raw = None
    obj = raw if isinstance(raw, dict) else {}
    ids = obj.get("source_ids")
    return dict(
        status=status,
        action=obj.get("action"),
        correct_action=obj.get("action") == expected,
        explanation=obj.get("explanation"),
        source_ids=ids,
        claim=obj.get("payment_claim_id"),
        cites_all_records=isinstance(ids, list)
        and all(x in ids for x in f.record_ids),
    )


def run(folder: Path, timeout: int, live: bool) -> dict[str, Any]:
    src = ROOT / "Заявки.json"
    if (
        sha256(src.read_bytes()).hexdigest()
        != "039213bfd987d15dc185e52fb3bb3d053fd4ec30780b1a8145ef19f8fdca9c16"
    ):
        raise ValueError("Expected original fixture")
    facts, _ = analyze(load_input(src))
    preview = Journal(ROOT / "evidence" / "payment-preview20.jsonl", None)
    rows = []
    for i, label in EXPECTED.items():
        f = facts[i]
        if f.warnings:
            raise ValueError("Input warning")
        rows.append(
            dict(
                position=i,
                expected=label,
                facts=json.loads(prompt(f, MODEL)["messages"][1]["content"]),
                preview=assess(preview, f, label, None),
            )
        )
    path = folder / "qwen2.5-3b.jsonl"
    if live:
        folder.mkdir(exist_ok=False)
        j = Journal(path, HEADER)
        with httpx.Client(
            base_url=URL,
            timeout=timeout,
            trust_env=False,
            transport=Capture(folder),
            headers={"Accept-Encoding": "identity"},
        ) as client:
            for i, label in EXPECTED.items():
                print(
                    i, assess(j, facts[i], label, client)["status"], flush=True
                )
    j = Journal(path, None)
    if j.header != HEADER:
        raise ValueError("Wrong local journal")
    timings = [
        json.loads(p.read_bytes()) for p in sorted(folder.glob("???.json"))
    ]
    for row in rows:
        f = facts[row["position"]]
        row["local"] = assess(j, f, row["expected"], None)
        row["attempts"] = [
            m for m in timings if m["uuid"] == str(f.request.request_uuid)
        ]
    summary: dict[str, Any] = dict(http_attempts=len(timings))
    for name in ("local", "preview"):
        answers = [row[name] for row in rows]
        summary[name] = dict(
            status=Counter(a["status"] for a in answers),
            raw_correct=sum(a["correct_action"] for a in answers),
            accepted_wrong=sum(
                a["status"] == "accepted" and not a["correct_action"]
                for a in answers
            ),
        )
    return dict(summary=summary, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run", "replay"])
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    folder = PILOTS / "local-qwen25-3b"
    if not 1 <= args.timeout <= 1800:
        parser.error("Use 1..1800 seconds")
    if args.mode == "run" and folder.exists():
        parser.error("Existing local run. Use replay or a new extracted copy.")
    result = run(folder, args.timeout, args.mode == "run")
    save(
        folder
        / ("comparison.json" if args.mode == "run" else "replayed.json"),
        result,
    )
    print(json.dumps(result["summary"]))
