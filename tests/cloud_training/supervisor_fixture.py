import sys
from pathlib import Path

from cloud_training.runner import supervise

root = Path(sys.argv[1])
child = "import pathlib,time; p=pathlib.Path(__import__('sys').argv[1]); (p/'READY').touch();\nwhile not (p/'STOP').exists(): time.sleep(.02)"
raise SystemExit(supervise([sys.executable, "-c", child, str(root)], root,
                          __import__("os").environ.copy(), root / "STOP",
                          grace_seconds=3, watch_spot=False))
