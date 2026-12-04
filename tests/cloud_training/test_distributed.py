import os
import subprocess
import sys
from pathlib import Path


def test_two_nodes_publish_all_rank_files_and_restore_onto_new_disks(tmp_path):
    script = Path(__file__).with_name("distributed_fixture.py")
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[2]),
                   "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for mode in ("save", "restore"):
        result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                                 "--nproc_per_node=2", str(script), mode, str(tmp_path)],
                                env=environment, text=True, capture_output=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
