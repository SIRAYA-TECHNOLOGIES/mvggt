"""Two CPU ranks with separate node-local disks and a shared durable-store fixture."""

import json
import os
import shutil
import sys
from pathlib import Path

import torch
from accelerate import Accelerator
from torchdata.stateful_dataloader import StatefulDataLoader

from cloud_training import checkpoint as module
from cloud_training.storage import MARKER, completed_local, read_complete


class DurableFiles:
    def __init__(self, uri):
        self.root = Path(os.environ["FIXTURE_STORE"])
        self.root.mkdir(parents=True, exist_ok=True)

    def completed(self):
        return [p.name for p in completed_local(self.root)]

    def metadata(self, name):
        return read_complete(self.root / name)

    def upload_files(self, path):
        target = self.root / path.name
        target.mkdir(parents=True, exist_ok=True)
        for file in path.iterdir():
            if file.is_file() and file.name != MARKER:
                shutil.copy2(file, target / file.name)

    def commit(self, name, metadata):
        for file, size in metadata["files"].items():
            assert (self.root / name / file).stat().st_size == size
        (self.root / name / MARKER).write_text(json.dumps(metadata))

    def download(self, name, root):
        shutil.copytree(self.root / name, root / name, dirs_exist_ok=True)
        return root / name


def main():
    # Model separate one-process nodes so every node must contribute its own files.
    os.environ["LOCAL_RANK"] = "0"
    os.environ["LOCAL_WORLD_SIZE"] = "1"
    mode, root = sys.argv[1], Path(sys.argv[2])
    rank = int(os.environ["RANK"])
    os.environ.update(MVGGT_CHECKPOINT_DIR=str(root / mode / str(rank)),
                      MVGGT_RUN_SIGNATURE="distributed-fixture",
                      MVGGT_STOP_FILE=str(root / mode / str(rank) / "STOP"),
                      MVGGT_CHECKPOINT_S3_URI="s3://fixture/run", FIXTURE_STORE=str(root / "store"))
    module.S3Store = DurableFiles
    torch.manual_seed(23)
    accelerator = Accelerator(cpu=True)
    assert accelerator.is_local_main_process
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model, optimizer = accelerator.prepare(model, optimizer)
    loader = StatefulDataLoader(torch.arange(1, 9).float().reshape(-1, 1) + rank * 100,
                                generator=torch.Generator().manual_seed(42))
    manager = module.SpotCheckpoint(accelerator, loader)
    if mode == "save":
        iterator = iter(loader)
        optimizer.zero_grad()
        accelerator.backward(model(next(iterator)).square().mean())
        optimizer.step()
        manager.save(step=1, epoch=0, batch=1)
        if accelerator.is_main_process:
            expected = {key: value.tolist() for key, value in accelerator.unwrap_model(model).state_dict().items()}
            (root / "expected.json").write_text(json.dumps(expected))
    else:
        state = manager.restore()
        assert state["step"] == 1 and state["world_size"] == 2
        assert next(iter(loader)).item() == 2 + rank * 100
        expected = json.loads((root / "expected.json").read_text())
        for key, value in accelerator.unwrap_model(model).state_dict().items():
            assert value.tolist() == expected[key]
        assert {"dataloader-rank-0.pt", "dataloader-rank-1.pt", "random_states_0.pkl", "random_states_1.pkl"} <= set(state["files"])
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
