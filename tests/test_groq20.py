import json
import sys
import time
from pathlib import Path

import httpx
import pytest

from app.model import demo, prompt
from pilots import groq20 as g


@pytest.mark.parametrize(
    "code,count",
    [(200, 20), (401, 1), (403, 1), (429, 1), (503, 1), (0, 1), (299, 1)],
)
def test_mock_groq(
    code: int, count: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = g.plan()
    calls: list[httpx.Request] = []
    sleeps: list[int] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    def mock(req: httpx.Request) -> httpx.Response:
        row = rows[len(calls)]
        assert str(req.url) == g.URL
        assert req.headers["authorization"] == "Bearer groq-test-only"
        assert json.loads(req.content) == dict(
            prompt(row["f"], g.MODEL), max_completion_tokens=2048
        )
        calls.append(req)
        if not code:
            raise httpx.ReadTimeout("mock")
        return httpx.Response(
            200 if code == 299 else code,
            headers={
                "x-ratelimit-remaining-requests": "0" if code == 299 else "75"
            },
            json={
                "choices": [{"message": {"content": demo(row["f"])}}],
                "usage": {"total_tokens": 1500},
            },
        )

    out = tmp_path / "mock"
    monkeypatch.setattr(g, "OUT", out)
    monkeypatch.setattr(
        sys, "argv", ["groq20.py", "run", "--confirmed-free-org"]
    )
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-test-only")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        g.main()
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-only")
    factory = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: factory(transport=httpx.MockTransport(mock), **kw),
    )
    g.main()
    with pytest.raises(SystemExit):
        g.main()
    assert len(calls) == count and sleeps == [62] * (count - 1)
    assert all(b"test-only" not in p.read_bytes() for p in out.iterdir())
    data = g.replay(rows, out)
    assert data == json.loads((out / "comparison.json").read_bytes())
    if code == 200:
        assert data["summary"]["groq"]["raw_correct"] == 20
        assert data["cases"][0]["groq"]["usage"]["total_tokens"] == 1500
        (out / "00.response").write_bytes(b"changed")
        with pytest.raises(ValueError):
            g.replay(rows, out)
    else:
        assert data["summary"]["groq"]["status"]["unattempted"] == 19
