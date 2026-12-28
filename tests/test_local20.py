import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from app.input_data import load_input
from app.model import demo, prompt
from app.rules import Facts, analyze
from pilots import local20


@pytest.mark.parametrize("status", [200, 503])
def test_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    facts, _ = analyze(load_input(local20.ROOT / "Заявки.json"))
    received: list[tuple[str, str | None, bytes, bytes, Facts]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            f = facts[
                list(local20.EXPECTED)[len(received) if status == 200 else 0]
            ]
            answer = json.dumps(
                {"choices": [{"message": {"content": demo(f)}}]}
            ).encode()
            received.append(
                (self.path, self.headers.get("Authorization"), body, answer, f)
            )
            self.send_response(status)
            self.end_headers()
            self.wfile.write(answer)

    folder = tmp_path / "synthetic"
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("OPENAI_API_KEY", "fake-test-only")
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setattr(
            local20, "URL", f"http://127.0.0.1:{server.server_port}/v1/"
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = local20.run(folder, 10, True)
        finally:
            server.shutdown()
            thread.join()
    assert result == local20.run(folder, 10, False)
    assert len(received) == (20 if status == 200 else 2)
    for n, (path, auth, body, answer, f) in enumerate(received, 1):
        assert auth is None and path == "/v1/chat/completions"
        assert json.loads(body) == prompt(f, local20.MODEL)
        assert (folder / f"{n:03}.request").read_bytes() == body
        assert (folder / f"{n:03}.response").read_bytes() == answer
    assert result["summary"]["preview"]["raw_correct"] == 20
    assert result["summary"]["local"]["status"] == (
        {"accepted": 20} if status == 200 else {"failed": 1, "skipped": 19}
    )
