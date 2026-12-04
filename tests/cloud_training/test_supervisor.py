import os
import subprocess
import sys
import time
from pathlib import Path


def test_container_sigterm_requests_checkpoint_before_child_exit(tmp_path):
    script = Path(__file__).with_name("supervisor_fixture.py")
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[2]), "PYTHONDONTWRITEBYTECODE": "1"}
    process = subprocess.Popen([sys.executable, str(script), str(tmp_path)], env=environment)
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / "READY").exists() and time.monotonic() < deadline:
            assert process.poll() is None
            time.sleep(0.02)
        assert (tmp_path / "READY").exists()
        process.terminate()
        assert process.wait(timeout=10) == 0
        assert (tmp_path / "STOP").exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
