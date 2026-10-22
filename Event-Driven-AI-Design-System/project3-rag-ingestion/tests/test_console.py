import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).parent.parent


@pytest.mark.parametrize("module", ["worker", "api", "ingest", "queue_status"])
def test_printing_non_ascii_survives_redirected_output(module):
    # On Windows, redirected stdout defaults to cp1252: printing a title like "Coffee ☕" would crash a worker.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    result = subprocess.run([sys.executable, "-c", f"import {module}; print('Coffee \\u2615 guide')"],
                            cwd=PROJECT, env=env, capture_output=True)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert "Coffee ☕ guide" in result.stdout.decode("utf-8")
