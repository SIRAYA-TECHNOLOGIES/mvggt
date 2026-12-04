import json
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from cloud_training.storage import MARKER, S3Store, checkpoint_name, completed_local


@pytest.fixture
def store():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="training-checkpoints")
        yield S3Store("s3://training-checkpoints/runs/test", client=client)


def metadata():
    return {"format": 1, "step": 10, "epoch": 0, "batch": 10,
            "signature": "test", "world_size": 1,
            "files": {"weights.bin": 11, "nested/rng.bin": 9}}


def test_partial_upload_is_not_resumable_and_commit_round_trips(store, tmp_path):
    path = tmp_path / checkpoint_name(10, 0, 10)
    path.mkdir()
    (path / "weights.bin").write_bytes(b"model-state")
    (path / "nested").mkdir()
    (path / "nested/rng.bin").write_bytes(b"rng-state")
    store.upload_files(path)
    assert store.completed() == []
    store.commit(path.name, metadata())
    restored = store.download(path.name, tmp_path / "other-machine")
    assert store.completed() == [path.name]
    assert (restored / "weights.bin").read_bytes() == b"model-state"
    assert (restored / "nested/rng.bin").read_bytes() == b"rng-state"
    assert json.loads((restored / MARKER).read_text()) == metadata()


def test_local_selection_ignores_incomplete_and_sorts_numeric_progress(tmp_path):
    incomplete = tmp_path / checkpoint_name(50, 0, 50)
    incomplete.mkdir()
    for step in (10, 2):
        path = tmp_path / checkpoint_name(step, 0, step)
        path.mkdir()
        (path / MARKER).write_text(json.dumps(metadata()))
    assert [p.name for p in completed_local(tmp_path)] == [checkpoint_name(2, 0, 2), checkpoint_name(10, 0, 10)]


def test_failed_upload_never_commits(store, tmp_path, monkeypatch):
    path = tmp_path / checkpoint_name(10, 0, 10)
    path.mkdir()
    (path / "weights.bin").write_bytes(b"state")
    monkeypatch.setattr(store.client, "upload_file", lambda *_: (_ for _ in ()).throw(OSError("network down")))
    with pytest.raises(OSError, match="network down"):
        store.upload_files(path)
    assert store.completed() == []


def test_download_rejects_paths_outside_checkpoint(store, tmp_path):
    name = checkpoint_name(10, 0, 10)
    store.client.put_object(Bucket=store.bucket, Key=f"{store.prefix}/{name}/../../escape", Body=b"bad")
    corrupted = {**metadata(), "files": {"../../escape": 3}}
    store.commit(name, corrupted)
    with pytest.raises(ValueError, match="Unsafe checkpoint"):
        store.download(name, tmp_path)
    assert not (tmp_path.parent / "escape").exists()


def test_upload_rejects_symbolic_links(store, tmp_path):
    path = tmp_path / checkpoint_name(10, 0, 10)
    path.mkdir()
    (path / "link").symlink_to(Path(__file__))
    with pytest.raises(ValueError, match="symbolic links"):
        store.upload_files(path)
