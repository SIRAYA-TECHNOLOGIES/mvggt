import json
import random
from pathlib import Path

import boto3
import numpy as np
import pytest
import torch
from accelerate import Accelerator
from moto import mock_aws
from torchdata.stateful_dataloader import StatefulDataLoader

from cloud_training.checkpoint import RemainingBatches, SpotCheckpoint
from cloud_training.storage import MARKER, completed_local


class StatefulSamples(torch.utils.data.Dataset):
    def __init__(self):
        self.rng = np.random.default_rng(42)

    def __len__(self):
        return 12

    def __getitem__(self, index):
        return torch.tensor([index + self.rng.random()], dtype=torch.float32)

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state["rng"]


def setup_training():
    torch.manual_seed(17)
    random.seed(17)
    accelerator = Accelerator(cpu=True)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.9)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    loader = StatefulDataLoader(StatefulSamples(), batch_size=1, num_workers=0,
                                generator=torch.Generator().manual_seed(123))
    return accelerator, model, optimizer, scheduler, loader


def update(model, optimizer, scheduler, batch, accelerator):
    optimizer.zero_grad()
    accelerator.backward((model(batch) ** 2).mean())
    optimizer.step()
    scheduler.step()


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MVGGT_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    monkeypatch.setenv("MVGGT_RUN_SIGNATURE", "fixed-code-data-config")
    monkeypatch.setenv("MVGGT_STOP_FILE", str(tmp_path / "STOP"))
    monkeypatch.setenv("MVGGT_CHECKPOINT_S3_URI", "s3://training-checkpoints/runs/test")
    with mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="training-checkpoints")
        yield tmp_path


def test_remote_restore_preserves_model_optimizer_scheduler_and_data_position(environment, monkeypatch):
    accelerator, model, optimizer, scheduler, loader = setup_training()
    checkpoint = SpotCheckpoint(accelerator, loader)
    iterator = iter(loader)
    for _ in range(3):
        update(model, optimizer, scheduler, next(iterator), accelerator)
    saved = checkpoint.save(step=3, epoch=0, batch=3)
    expected_next = next(iterator).clone()
    update(model, optimizer, scheduler, expected_next, accelerator)
    expected_weights = {k: v.detach().clone() for k, v in accelerator.unwrap_model(model).state_dict().items()}
    expected_lr = optimizer.param_groups[0]["lr"]

    monkeypatch.setenv("MVGGT_CHECKPOINT_DIR", str(environment / "new-machine"))
    other, new_model, new_optimizer, new_scheduler, new_loader = setup_training()
    restored = SpotCheckpoint(other, new_loader)
    progress = restored.restore()
    assert progress["step"] == 3 and progress["batch"] == 3
    assert json.loads((saved / MARKER).read_text())["world_size"] == 1
    actual_next = next(iter(new_loader))
    assert torch.equal(actual_next, expected_next)
    update(new_model, new_optimizer, new_scheduler, actual_next, other)
    for name, value in other.unwrap_model(new_model).state_dict().items():
        assert torch.equal(value, expected_weights[name])
    assert new_optimizer.param_groups[0]["lr"] == expected_lr


def test_partial_checkpoints_are_ignored_and_retention_keeps_complete_saves(environment, monkeypatch):
    monkeypatch.setenv("MVGGT_KEEP_LOCAL_CHECKPOINTS", "1")
    accelerator, model, optimizer, scheduler, loader = setup_training()
    checkpoint = SpotCheckpoint(accelerator, loader)
    iterator = iter(loader)
    for step in (1, 2):
        update(model, optimizer, scheduler, next(iterator), accelerator)
        checkpoint.save(step=step, epoch=0, batch=step)
    assert len(completed_local(checkpoint.root)) == 1
    assert len(checkpoint.store.completed()) == 2


def test_restore_rejects_changed_training_configuration(environment, monkeypatch):
    accelerator, model, optimizer, scheduler, loader = setup_training()
    checkpoint = SpotCheckpoint(accelerator, loader)
    update(model, optimizer, scheduler, next(iter(loader)), accelerator)
    checkpoint.save(step=1, epoch=0, batch=1)
    monkeypatch.setenv("MVGGT_RUN_SIGNATURE", "different-data")
    with pytest.raises(RuntimeError, match="Checkpoint operation failed"):
        SpotCheckpoint(accelerator, loader).restore()


def test_stop_is_observed_at_a_checkpoint_boundary(environment):
    accelerator, _, _, _, loader = setup_training()
    checkpoint = SpotCheckpoint(accelerator, loader)
    assert checkpoint.should_stop() is False
    checkpoint.stop_file.touch()
    assert checkpoint.should_stop() is True


def test_local_publish_failure_keeps_remote_checkpoint_durable(environment, monkeypatch):
    accelerator, model, optimizer, scheduler, loader = setup_training()
    checkpoint = SpotCheckpoint(accelerator, loader)
    update(model, optimizer, scheduler, next(iter(loader)), accelerator)
    original = Path.replace

    def disk_full(path, target):
        if path.name == MARKER + ".tmp":
            raise OSError("disk full")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", disk_full)
    with pytest.raises(RuntimeError, match="Checkpoint operation failed"):
        checkpoint.save(step=1, epoch=0, batch=1)
    assert len(checkpoint.store.completed()) == 1


def test_bounded_loader_does_not_consume_an_extra_batch():
    loader = StatefulDataLoader(torch.arange(10), batch_size=1)
    assert len(list(RemainingBatches(loader, 3))) == 3
    state = loader.state_dict()
    resumed = StatefulDataLoader(torch.arange(10), batch_size=1)
    resumed.load_state_dict(state)
    assert next(iter(resumed)).item() == 3


@pytest.mark.parametrize("stop_after", [3, 6])
def test_official_training_loop_resumes_without_repeating_updates(environment, monkeypatch, stop_after):
    from easydict import EasyDict
    from trainers.base_trainer_accelerate import BaseTrainer

    def trainer(root):
        monkeypatch.setenv("MVGGT_CHECKPOINT_DIR", str(root))
        accelerator, model, optimizer, scheduler, loader = setup_training()
        obj = BaseTrainer.__new__(BaseTrainer)
        obj.accelerator, obj.model = accelerator, model
        obj.optimizer, obj.lr_scheduler, obj.train_loader = optimizer, scheduler, loader
        obj.cfg = EasyDict(train=EasyDict(print_freq=100, model_dtype="float32", gradient_accumulation_steps=1,
                                         num_epoch=1, clip_loss=1e12, clip_grad=1.0))
        obj.iters_per_epoch = 6
        obj.cloud_checkpoint = SpotCheckpoint(accelerator, loader)
        obj.cloud_resume_batch = obj.initial_global_step = obj.first_epoch = 0
        obj.cloud_stop_requested = False
        obj.cloud_best_metric = None
        obj.log_info = obj.log_all = lambda *args, **kwargs: None
        obj.forward_batch = lambda batch, **kwargs: obj.model(batch)
        obj.calculate_loss = lambda output, *args, **kwargs: EasyDict(loss=output.square().mean())
        return obj

    baseline = trainer(environment / "baseline")
    baseline.train_one_epoch(0)
    expected = {k: v.detach().clone() for k, v in baseline.accelerator.unwrap_model(baseline.model).state_dict().items()}

    interrupted = trainer(environment / "interrupted")
    calls = []

    def request_stop(*_):
        calls.append(1)
        if len(calls) == stop_after:
            interrupted.cloud_checkpoint.stop_file.touch()

    hook = interrupted.model.register_forward_hook(request_stop)
    interrupted.train_one_epoch(0)
    hook.remove()
    assert interrupted.global_step == stop_after and interrupted.cloud_stop_requested

    interrupted.cloud_checkpoint.stop_file.unlink()
    resumed = trainer(environment / "resumed")
    state = resumed.cloud_checkpoint.restore()
    resumed.initial_global_step = state["step"]
    resumed.cloud_resume_batch = state["batch"]
    resumed.train_one_epoch(0)
    assert resumed.global_step == 6
    for name, value in resumed.accelerator.unwrap_model(resumed.model).state_dict().items():
        assert torch.equal(value, expected[name])
