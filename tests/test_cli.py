import subprocess
import sys
from pathlib import Path


def test_cli_help() -> None:
    """Проверяет вывод справки при запуске пакета из корня проекта."""
    result = subprocess.run(
        [sys.executable, "-m", "app", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert b"--help" in result.stdout
