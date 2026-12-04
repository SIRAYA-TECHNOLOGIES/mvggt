"""Collective checkpoint saves for single-node and multi-node Accelerate jobs."""

import json
import os
import shutil
from pathlib import Path
from itertools import islice

from .storage import MARKER, S3Store, checkpoint_name, completed_local, read_complete


class RemainingBatches:
    """A bounded, sized iterator that does not consume an extra prefetched batch."""

    def __init__(self, loader, remaining):
        self.remaining = remaining
        self.iterator = islice(iter(loader), remaining)

    def __iter__(self):
        return self.iterator

    def __len__(self):
        return self.remaining


class SpotCheckpoint:
    def __init__(self, accelerator, dataloader):
        self.accelerator = accelerator
        self.dataloader = dataloader
        self.root = Path(os.environ["MVGGT_CHECKPOINT_DIR"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.signature = os.environ["MVGGT_RUN_SIGNATURE"]
        self.interval = int(os.environ.get("MVGGT_CHECKPOINT_STEPS", "100"))
        self.keep = int(os.environ.get("MVGGT_KEEP_LOCAL_CHECKPOINTS", "2"))
        if self.interval < 1 or self.keep < 1:
            raise ValueError("Checkpoint interval and local retention must be positive")
        self.stop_file = Path(os.environ["MVGGT_STOP_FILE"])
        uri = os.environ.get("MVGGT_CHECKPOINT_S3_URI")
        self.store = S3Store(uri) if uri else None

    def _collective_error(self, error):
        import torch

        flag = torch.tensor(int(error is not None), device=self.accelerator.device)
        failures = self.accelerator.reduce(flag, reduction="sum").item()
        if failures:
            raise RuntimeError("Checkpoint operation failed on at least one rank") from error

    def _check_metadata(self, metadata):
        if metadata["signature"] != self.signature:
            raise ValueError("Run code, data or training configuration changed; choose a new S3 run prefix")
        if metadata["world_size"] != self.accelerator.num_processes:
            raise ValueError("Resume requires the same number of training processes")

    def restore(self):
        import torch

        error = None
        selected = None
        # Every node restores all rank files, including its RNG and DataLoader state.
        try:
            if self.store:
                remote = self.store.completed()
                if remote:
                    selected = remote[-1]
                    self._check_metadata(self.store.metadata(selected))
                    if self.accelerator.is_local_main_process:
                        self.store.download(selected, self.root)
            else:
                local = completed_local(self.root)
                selected = local[-1].name if local else None
        except Exception as exc:
            error = exc
        self._collective_error(error)
        self.accelerator.wait_for_everyone()
        from accelerate.utils import gather_object

        selections = gather_object([selected])
        if len(set(selections)) != 1:
            raise RuntimeError("Ranks selected different checkpoints; retry after the checkpoint store is consistent")
        if selected is None:
            return None
        path = self.root / selected
        metadata = read_complete(path)
        self._check_metadata(metadata)
        self.accelerator.load_state(str(path))
        state = torch.load(path / f"dataloader-rank-{self.accelerator.process_index}.pt",
                           map_location="cpu", weights_only=False)
        self.dataloader.load_state_dict(state)
        return metadata

    def should_stop(self):
        import torch

        flag = torch.tensor(int(self.stop_file.exists()), device=self.accelerator.device)
        stopping = self.accelerator.reduce(flag, reduction="sum").item() > 0
        if stopping:
            self.stop_file.touch()
        return stopping

    def save(self, *, step, epoch, batch, best_metric=None):
        import torch

        name = checkpoint_name(step, epoch, batch)
        target = self.root / name
        # A checkpoint at this exact optimizer/data position is immutable once complete.
        exists = torch.tensor(int(read_complete(target) is not None), device=self.accelerator.device)
        existing_count = self.accelerator.reduce(exists, reduction="sum").item()
        if existing_count == self.accelerator.num_processes:
            return target
        if existing_count:
            raise RuntimeError("Local checkpoint completion differs between ranks; restore a clean S3 checkpoint")
        target.mkdir(parents=True, exist_ok=True)
        self.accelerator.save_state(str(target), safe_serialization=False)
        torch.save(self.dataloader.state_dict(),
                   target / f"dataloader-rank-{self.accelerator.process_index}.pt")
        self.accelerator.wait_for_everyone()
        metadata = {"format": 1, "signature": self.signature,
                    "world_size": self.accelerator.num_processes,
                    "step": step, "epoch": epoch, "batch": batch,
                    "best_metric": best_metric}
        error = None
        local_files = []
        try:
            if self.accelerator.is_local_main_process:
                local_files = [{"path": file.relative_to(target).as_posix(), "size": file.stat().st_size}
                               for file in target.rglob("*") if file.is_file() and file.name != MARKER]
                if self.store:
                    self.store.upload_files(target)
        except Exception as exc:
            error = exc
        self._collective_error(error)
        from accelerate.utils import gather_object

        metadata["files"] = {item["path"]: item["size"] for item in gather_object(local_files)}
        # All nodes' uploads must succeed before global rank zero publishes completion.
        error = None
        try:
            if self.accelerator.is_main_process and self.store:
                self.store.commit(name, metadata)
        except Exception as exc:
            error = exc
        self._collective_error(error)
        error = None
        try:
            if self.accelerator.is_local_main_process:
                marker = target / (MARKER + ".tmp")
                marker.write_text(json.dumps(metadata, sort_keys=True))
                marker.replace(target / MARKER)
                for old in completed_local(self.root)[:-self.keep]:
                    shutil.rmtree(old)
        except Exception as exc:
            error = exc
        self._collective_error(error)
        self.accelerator.wait_for_everyone()
        return target
