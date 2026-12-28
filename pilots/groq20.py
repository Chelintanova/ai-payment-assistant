"""Режимы планирования и воспроизведения не создают HTTP-клиент."""

import argparse
import json
import os
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx

from app.input_data import load_input
from app.model import Answer, prompt
from app.report import Journal
from app.rules import analyze
from pilots.local20 import EXPECTED, PILOTS, ROOT, assess, save

URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
OUT = PILOTS / "groq-oss120b-20"
LIMITS = (
    "retry-after",
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
)
Record = dict[str, Any]


def plan() -> list[Record]:
    source = ROOT / "Заявки.json"
    if sha256(source.read_bytes()).hexdigest() != (
        "039213bfd987d15dc185e52fb3bb3d053fd4ec30780b1a8145ef19f8fdca9c16"
    ):
        raise ValueError("Changed fixture")
    facts, _ = analyze(load_input(source))
    preview = Journal(ROOT / "evidence/payment-preview20.jsonl", None)
    rows = []
    for i, label in EXPECTED.items():
        f = facts[i]
        body = prompt(f, MODEL)
        body["max_completion_tokens"] = 2048
        reserve = (
            len(json.dumps(body, ensure_ascii=False).encode()) + 2048 + 512
        )
        if f.warnings or reserve > 7500:
            raise ValueError("Unexpected facts or token budget")
        rows.append(
            dict(
                position=i,
                expected=label,
                f=f,
                payload=body,
                reserve=reserve,
                preview=assess(preview, f, label, None),
            )
        )
    return rows


def evaluate(raw: bytes, row: Record) -> Record:
    result: Record = dict(status="rejected", correct_action=False)
    try:
        envelope = json.loads(raw)
        result["usage"] = envelope.get("usage")
        content = envelope["choices"][0]["message"]["content"]
        obj = json.loads(content)
        ids = obj.get("source_ids")
        result.update(
            action=obj.get("action"),
            correct_action=obj.get("action") == row["expected"],
            source_ids=ids,
            explanation=obj.get("explanation"),
            claim=obj.get("payment_claim_id"),
            cites_all_records=isinstance(ids, list)
            and all(k in ids for k in row["f"].record_ids),
        )
        answer = Answer.model_validate_json(content)
        answer.validate_for(row["f"])
        result["status"] = "accepted"
    except (
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        KeyError,
        RecursionError,
    ):
        pass
    return result


def stop(meta: Record, answer: Record) -> str:
    if meta.get("http") != 200:
        return "service_failure"
    if answer["status"] == "accepted" and not answer["correct_action"]:
        return "unsafe_action"
    limits = meta["limits"]
    if "retry-after" in limits:
        return "backoff"
    for name, floor in (
        ("remaining-requests", 1),
        ("remaining-tokens", 1),
        ("limit-tokens", 7500),
    ):
        val = limits.get("x-ratelimit-" + name)
        if val is not None and (not val.isdecimal() or int(val) < floor):
            return "limit"
    return ""


def capture(
    rows: list[Record], folder: Path, client: httpx.Client, key: str
) -> None:
    folder.mkdir(exist_ok=False)
    with (folder / "journal.jsonl").open("x", encoding="utf-8") as journal:
        for n, row in enumerate(rows):
            if n:
                time.sleep(62)
            base = folder / f"{n:02}"
            req = client.build_request(
                "POST",
                URL,
                json=row["payload"],
                headers={
                    "Authorization": "Bearer " + key,
                    "Accept-Encoding": "identity",
                },
            )
            base.with_suffix(".request").write_bytes(req.content)
            meta: Record = dict(
                index=n,
                position=row["position"],
                uuid=str(row["f"].request.request_uuid),
                url=URL,
                request_sha256=sha256(req.content).hexdigest(),
                limits={},
            )
            start = time.monotonic()
            answer: Record = {}
            try:
                response = client.send(req, follow_redirects=False)
                meta["ms"] = round((time.monotonic() - start) * 1000)
                meta["http"] = response.status_code
                if key.encode() in response.content or any(
                    key in response.headers.get(k, "") for k in LIMITS
                ):
                    meta["error"] = "sensitive_response_withheld"
                    meta["stop"] = "sensitive_response"
                else:
                    meta["limits"] = {
                        k: response.headers[k]
                        for k in LIMITS
                        if k in response.headers
                    }
                    base.with_suffix(".response").write_bytes(response.content)
                    meta["response_sha256"] = sha256(
                        response.content
                    ).hexdigest()
                    if response.status_code == 200:
                        answer = evaluate(response.content, row)
                    meta["stop"] = stop(meta, answer)
            except httpx.HTTPError as exc:
                meta.update(
                    error=type(exc).__name__,
                    stop="transport",
                    ms=round((time.monotonic() - start) * 1000),
                )
            print(json.dumps(meta), file=journal, flush=True)
            print(
                n + 1, meta.get("http"), meta["ms"], meta["stop"], flush=True
            )
            if meta["stop"]:
                break


def replay(rows: list[Record], folder: Path) -> Record:
    lines = (folder / "journal.jsonl").read_bytes().splitlines()
    if len(lines) > len(rows) or len(list(folder.glob("*.request"))) != len(
        lines
    ):
        raise ValueError("Uncertain attempt. Inspect files offline.")
    cases = []
    for n, row in enumerate(rows):
        meta = None
        result: Record = dict(status="unattempted", correct_action=False)
        if n < len(lines):
            base = folder / f"{n:02}"
            meta = json.loads(lines[n])
            req = base.with_suffix(".request").read_bytes()
            if (
                meta["index"] != n
                or meta["position"] != row["position"]
                or meta["uuid"] != str(row["f"].request.request_uuid)
                or meta["url"] != URL
                or json.loads(req) != row["payload"]
                or sha256(req).hexdigest() != meta["request_sha256"]
                or (meta["stop"] and n + 1 != len(lines))
            ):
                raise ValueError("Journal mismatch")
            result["status"] = "failed"
            if "response_sha256" in meta:
                raw = base.with_suffix(".response").read_bytes()
                if sha256(raw).hexdigest() != meta["response_sha256"]:
                    raise ValueError("Changed response")
                if meta["http"] == 200:
                    result = evaluate(raw, row)
        cases.append(
            dict(
                position=row["position"],
                expected=row["expected"],
                preview=row["preview"],
                facts=json.loads(row["payload"]["messages"][1]["content"]),
                groq=result,
                attempt=meta,
            )
        )
    summary: Record = {"attempts": len(lines)}
    for name in ("preview", "groq"):
        values = [c[name] for c in cases]
        summary[name] = dict(
            status=Counter(a["status"] for a in values),
            raw_correct=sum(a["correct_action"] for a in values),
            accepted_wrong=sum(
                a["status"] == "accepted" and not a["correct_action"]
                for a in values
            ),
        )
    return dict(summary=summary, cases=cases)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["plan", "run", "replay"], default="plan", nargs="?"
    )
    parser.add_argument("--confirmed-free-org", action="store_true")
    args = parser.parse_args()
    rows = plan()
    if args.mode == "plan":
        print(
            MODEL,
            len(rows),
            max(r["reserve"] for r in rows),
            sum(r["reserve"] for r in rows),
        )
        return
    if args.mode == "run":
        key = os.getenv("GROQ_API_KEY")
        if not args.confirmed_free_org or not key or OUT.exists():
            parser.error(
                "Confirm free org, GROQ_API_KEY and unused output directory"
            )
        with httpx.Client(timeout=90, follow_redirects=False) as client:
            capture(rows, OUT, client, key)
    report = replay(rows, OUT)
    save(
        OUT / ("comparison.json" if args.mode == "run" else "replayed.json"),
        report,
    )
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
