import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.__main__ import main
from app.input_data import load_input
from app.model import demo
from app.rules import Action, analyze

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Заявки.json"
FACTS, UNLINKED = analyze(load_input(SRC))


def test_cli_repeat_and_strict(tmp_path: Path) -> None:
    out = tmp_path / "report"
    log = tmp_path / "journal"

    def run(*flags: str) -> dict[str, Any]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "app",
                str(SRC),
                *flags,
                "--journal",
                str(log),
                "-o",
                str(out),
            ],
            cwd=ROOT,
            check=True,
        )
        return dict(json.loads(out.read_bytes()))

    fast = run("--demo", "--rules-first")
    original = out.read_bytes(), log.read_bytes()
    assert fast["rules_first"]
    assert len(original[1].splitlines()) == 145
    assert fast["unlinked_comment_ids"] == [c.comment_id for c in UNLINKED]
    assert len(UNLINKED) == 15
    for mode in ("--demo", "--replay"):
        run(mode, "--rules-first")
        assert original == (out.read_bytes(), log.read_bytes())
    strict = run("--demo")
    assert "rules_first" not in strict
    assert len(log.read_bytes().splitlines()) == 283
    assert run("--replay", "--rules-first") == fast
    assert run("--replay") == strict
    counts: Counter[str] = Counter()
    for f, row, old in zip(
        FACTS, fast["requests"], strict["requests"], strict=True
    ):
        for k in (
            "request_uuid",
            "request_number",
            "client_debt_minor",
            "uncovered_minor",
            "due",
            "documents_confirmed",
            "action",
        ):
            assert row[k] == old[k]
        assert "decision_source" not in old
        if row["decision_source"] == "rules":
            assert row["source_ids"] == list(f.record_ids)
            assert row["comments_uninterpreted"] is True
            assert not row["structured_valid"] and not row["llm_called"]
            assert row["payment_claim_id"] is row["provider"] is None
            assert row["model"] is row["prompt_version"] is None
            assert row["explanation_source"] == "python"
            if row["action"] == "request_documents":
                counts["documents"] += 1
            elif row["client_debt_minor"] > 0:
                counts["factor"] += 1
                assert "долг клиента остаётся" in row["explanation"]
            else:
                counts["paid"] += 1
        else:
            counts[row["decision_source"]] += 1
    assert counts == dict(
        paid=30, factor=24, documents=84, demo=144, manual_review=18
    )


@pytest.mark.parametrize("status", [200, 503, 429, 0])
def test_live_limits_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    out = tmp_path / "out"
    log = tmp_path / "log"
    metrics = tmp_path / "metrics"
    first = next(f for f in FACTS if f.action() == Action.CONTACT_CLIENT)
    calls = []

    def send(
        self: httpx.Client, request: httpx.Request, **kw: object
    ) -> httpx.Response:
        body = json.loads(request.content)
        uid = json.loads(body["messages"][1]["content"])["request_uuid"]
        assert uid == str(first.request.request_uuid)
        calls.append(uid)
        assert len(calls) == 1
        return httpx.Response(
            status, json={"choices": [{"message": {"content": demo(first)}}]}
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setenv("GROQ_API_KEY", "offline-test")
    source = SRC if status else ROOT / "Устаревшие данные.json"
    args = [
        "app",
        str(source),
        "--rules-first",
        "--journal",
        str(log),
        "-o",
        str(out),
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        args
        + [
            "--live",
            "--provider",
            "groq",
            "--confirm-free",
            "--metrics",
            str(metrics),
        ],
    )
    main()
    before = out.read_bytes(), log.read_bytes()
    rows = json.loads(before[0])["requests"]
    stats = json.loads(metrics.read_bytes())
    assert len(rows) == stats["application_latency"]["count"] == 300
    assert (
        len(calls)
        == stats["events"].get("http_attempt", 0)
        == int(bool(status))
    )
    if status:
        assert stats["sources"]["rules"] == 138
        assert stats["application_outcomes"]["rules"] == 138
        assert stats["network_by_provider"]["groq"]["count"] == 1
        assert sum(r["structured_valid"] for r in rows) == int(status == 200)
        assert sum(r["action"] == "review" for r in rows) == 162 - int(
            status == 200
        )
        warning = "limit_skipped" if status == 200 else "provider_skipped"
        assert sum(warning in r["warnings"] for r in rows) == 143
    else:
        assert all(
            r["action"] == "review" and "stale_bank" in r["warnings"]
            for r in rows
        )
        assert len(before[1].splitlines()) == 1
    monkeypatch.setattr(sys, "argv", args + ["--replay"])
    main()
    assert before == (out.read_bytes(), log.read_bytes())


def test_rules_only_selection_and_missing_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        httpx.Client, "send", lambda *a, **kw: pytest.fail("HTTP")
    )
    monkeypatch.setenv("GROQ_API_KEY", "offline-test")
    chosen = tmp_path / "ids"
    chosen.write_text(json.dumps([str(FACTS[0].request.request_uuid)]))
    out, log = tmp_path / "out", tmp_path / "log"
    args = [
        "app",
        str(SRC),
        "--rules-first",
        "--journal",
        str(log),
        "-o",
        str(out),
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        args
        + [
            "--live",
            "--provider",
            "groq",
            "--confirm-free",
            "--only-uuid-file",
            str(chosen),
        ],
    )
    main()
    assert len(log.read_bytes().splitlines()) == 1
    rows = json.loads(out.read_bytes())["requests"]
    assert sum("outside_selection" in r["warnings"] for r in rows) == 144
    assert sum(r["decision_source"] == "rules" for r in rows) == 138
    monkeypatch.setattr(sys, "argv", args + ["--replay"])
    main()
    rows = json.loads(out.read_bytes())["requests"]
    assert (
        sum("missing_or_invalid_answer" in r["warnings"] for r in rows) == 144
    )
    assert sum(r["action"] == "review" for r in rows) == 162
