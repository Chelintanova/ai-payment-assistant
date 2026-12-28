from pathlib import Path

from pilots.benchmark import provider, stats
from pilots.local20 import EXPECTED, save


def test_times(tmp_path: Path) -> None:
    assert "среднее 2.000" in stats([1, 3])
    rows: list[dict[str, object]] = []
    for i in EXPECTED:
        rows.append(
            dict(
                position=i,
                local=dict(status="failed"),
                groq=dict(status="failed"),
                attempts=[],
                attempt=None,
            )
        )
    rows[0]["attempts"] = [{"elapsed_ms": 700}, {"elapsed_ms": 300}]
    rows[0]["attempt"] = dict(ms=2000, error="ReadTimeout")
    path = tmp_path / "mock.json"
    save(path, dict(cases=rows))
    assert "среднее 1.000" in provider(path, "local")
    assert "среднее 2.000" in provider(path, "groq")
    assert "таймаутов 1" in provider(path, "groq")
