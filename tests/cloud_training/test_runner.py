import io
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from cloud_training.runner import checkout_repository, extract_archive, prepare_artifacts, validate


@pytest.fixture
def config():
    path = Path(__file__).parents[2] / "deploy/aws/job.example.json"
    data = json.loads(path.read_text())
    data["artifacts"][0]["repo_id"] = "example/scannet"
    data["checkpoint"]["s3_uri"] = "s3://training-checkpoints/runs/test"
    return data


def test_configuration_is_valid_without_network_or_credentials(config):
    validate(config)


@pytest.mark.parametrize("target", ["../escape", "/tmp/data", ".git/hooks", "trainers/code"])
def test_artifact_paths_cannot_replace_code(config, target):
    config["artifacts"][0]["target"] = target
    with pytest.raises(ValueError):
        validate(config)


def test_example_requires_real_dataset_and_bucket():
    data = json.loads((Path(__file__).parents[2] / "deploy/aws/job.example.json").read_text())
    with pytest.raises(ValueError, match="Configure each HF"):
        validate(data)


def test_repository_credentials_cannot_enter_config(config):
    config["repository"]["url"] = "https://token@example.com/repo.git"
    with pytest.raises(ValueError, match="credentials"):
        validate(config)


def test_artifacts_resolve_revisions_and_reuse_local_cache(tmp_path):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = Path(kwargs["local_dir"])
        path.mkdir(parents=True, exist_ok=True)
        (path / "frame.jpg").write_bytes(b"image")

    api = SimpleNamespace(repo_info=lambda *args, **kwargs: SimpleNamespace(sha="f" * 40))
    artifacts = [{"repo_id": "example/scannet", "repo_type": "dataset", "revision": "main", "target": "data/scannet_data"}]
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    resolved = prepare_artifacts(artifacts, tmp_path / "workspace", checkout, api, download)
    link = checkout / "data/scannet_data"
    assert link.is_symlink()
    assert (link / "frame.jpg").read_bytes() == b"image"
    assert resolved[0]["revision"] == "f" * 40
    assert calls[0]["revision"] == "f" * 40
    assert prepare_artifacts(artifacts, tmp_path / "workspace", checkout, api, download) == resolved
    assert artifacts[0]["revision"] == "main"


def test_archive_paths_cannot_escape_destination(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../escape", "bad")
    with pytest.raises(ValueError, match="Unsafe archive"):
        extract_archive(archive, tmp_path / "extracted")
    tar_path = tmp_path / "bad.tar"
    with tarfile.open(tar_path, "w") as output:
        member = tarfile.TarInfo("../escape")
        member.size = 3
        output.addfile(member, io.BytesIO(b"bad"))
    with pytest.raises(tarfile.FilterError):
        extract_archive(tar_path, tmp_path / "extracted")


def test_checkout_uses_the_requested_commit(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / "trainers").mkdir()
    (source / "trainers/base_trainer_accelerate.py").write_text("# SpotCheckpoint integration\n")
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(["git", "-C", str(source), "-c", "user.name=test", "-c", "user.email=test@example.com",
                    "commit", "-qm", "fixture"], check=True)
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    repository = {"url": source.as_uri(), "revision": revision}
    checkout, actual = checkout_repository(repository, tmp_path / "workspace")
    assert actual == revision
    assert "SpotCheckpoint" in (checkout / "trainers/base_trainer_accelerate.py").read_text()
    assert checkout_repository(repository, tmp_path / "workspace")[0] == checkout


def test_prepare_only_does_not_start_training_or_touch_s3(config, tmp_path, monkeypatch):
    from cloud_training import runner

    config["workspace"] = str(tmp_path / "workspace")
    monkeypatch.delenv("HF_TOKEN_SECRET_ID", raising=False)
    monkeypatch.setattr(runner, "checkout_repository", lambda *_: (tmp_path / "checkout", "a" * 40))
    monkeypatch.setattr(runner, "prepare_artifacts", lambda *_: [])
    monkeypatch.setattr(runner, "supervise", lambda *_: pytest.fail("prepare-only started training"))
    assert runner.run(config, prepare_only=True) == 0
    record = json.loads((Path(config["workspace"]) / "runs" / config["run_id"] / "resolved.json").read_text())
    assert record["code_revision"] == "a" * 40
