"""Prepare a configured MVGGT checkout and HF assets, then supervise training."""

import argparse
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlparse

LOG = logging.getLogger("mvggt-cloud")


def relative_path(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a relative path without '..': {value}")
    return path


def validate(config):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", config["run_id"]):
        raise ValueError("run_id must be a short directory-safe experiment name")
    repository = config["repository"]
    parsed = urlparse(repository["url"])
    if parsed.scheme not in {"https", "file"} or parsed.username or parsed.password:
        raise ValueError("Use an HTTPS repository URL without embedded credentials")
    if not repository["revision"] or repository["revision"].startswith("-"):
        raise ValueError("A repository commit, branch or tag is required")
    for artifact in config["artifacts"]:
        if artifact["repo_type"] not in {"dataset", "model"}:
            raise ValueError("HF repo_type must be dataset or model")
        target = relative_path(artifact["target"])
        if len(target.parts) < 2 or target.parts[0] not in {"data", "ckpts"}:
            raise ValueError("HF targets must be inside data/ or ckpts/")
        if "REPLACE" in artifact["repo_id"] or not artifact.get("revision"):
            raise ValueError("Configure each HF repository ID and revision before running")
        for archive in artifact.get("archives", []):
            relative_path(archive["file"])
            relative_path(archive.get("destination", "."))
    checkpoint = config["checkpoint"]
    if "REPLACE" in checkpoint["s3_uri"]:
        raise ValueError("Configure a run-specific checkpoint S3 URI before running")
    from .storage import S3Store

    S3Store(checkpoint["s3_uri"], client=object())  # Validate without requesting credentials.
    if checkpoint["interval_steps"] < 1 or checkpoint.get("keep_local", 2) < 1:
        raise ValueError("Checkpoint interval and local retention must be positive")
    training = config["training"]
    if training["num_processes"] < 1 or training["num_machines"] < 1:
        raise ValueError("Training process and machine counts must be positive")
    if training["num_processes"] % training["num_machines"]:
        raise ValueError("num_processes must be divisible by num_machines")
    if not training["command"] or not all(isinstance(x, str) for x in training["command"]):
        raise ValueError("training.command must be a nonempty argument list")
    if not Path(config["workspace"]).is_absolute():
        raise ValueError("workspace must be an absolute mounted directory")


def git(*args):
    return subprocess.check_output(["git", *map(str, args)], text=True).strip()


def checkout_repository(repository, workspace):
    identity = hashlib.sha256(repository["url"].encode()).hexdigest()[:16]
    cache = workspace / "git" / identity
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        git("clone", "--bare", "--filter=blob:none", repository["url"], cache)
    git("-C", cache, "fetch", "--depth=1", "origin", repository["revision"])
    revision = git("-C", cache, "rev-parse", "FETCH_HEAD")
    checkout = workspace / "checkouts" / identity / revision
    if not checkout.exists():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        git("-C", cache, "worktree", "add", "--detach", checkout, revision)
    adapter = checkout / "trainers/base_trainer_accelerate.py"
    if not adapter.is_file() or "SpotCheckpoint" not in adapter.read_text():
        raise ValueError("Selected repository revision must include this fork's SpotCheckpoint integration")
    return checkout, revision


def extract_archive(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            for item in source.infolist():
                if not (destination / item.filename).resolve().is_relative_to(destination.resolve()):
                    raise ValueError(f"Unsafe archive path: {item.filename}")
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Archive symbolic links are not supported")
            source.extractall(destination)
    else:
        with tarfile.open(archive) as source:
            source.extractall(destination, filter="data")


def prepare_artifacts(artifacts, workspace, checkout, api=None, download=None):
    if api is None or download is None:
        from huggingface_hub import HfApi, snapshot_download

        api = api or HfApi()
        download = download or snapshot_download
    resolved = []
    for artifact in artifacts:
        info = api.repo_info(artifact["repo_id"], repo_type=artifact["repo_type"],
                             revision=artifact["revision"])
        identity = hashlib.sha256((artifact["repo_type"] + ":" + artifact["repo_id"]).encode()).hexdigest()[:16]
        target = workspace / "hf" / identity / info.sha
        download(repo_id=artifact["repo_id"], repo_type=artifact["repo_type"], revision=info.sha,
                 local_dir=str(target), allow_patterns=artifact.get("allow_patterns"))
        extraction = target / ".mvggt-extracted.json"
        archives = artifact.get("archives", [])
        if archives and (not extraction.exists() or json.loads(extraction.read_text()) != archives):
            for archive in archives:
                extract_archive(target / relative_path(archive["file"]),
                                target / relative_path(archive.get("destination", ".")))
            extraction.write_text(json.dumps(archives, sort_keys=True))
        link = checkout / relative_path(artifact["target"])
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if link.resolve() != target.resolve():
                link.unlink()
            else:
                resolved.append({**artifact, "revision": info.sha})
                continue
        if link.exists():
            backup = workspace / "bundled" / checkout.parent.name / checkout.name / artifact["target"]
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.exists():
                raise ValueError(f"Cannot replace existing bundled-data backup: {backup}")
            link.rename(backup)
        link.symlink_to(target, target_is_directory=True)
        resolved.append({**artifact, "revision": info.sha})
    return resolved


def spot_notice():
    """IMDSv2 only; metadata unavailable outside EC2 is a normal outcome."""
    base = "http://169.254.169.254/latest/"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(base + "api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
    with opener.open(request, timeout=1) as response:
        token = response.read().decode()
    request = urllib.request.Request(base + "meta-data/spot/instance-action",
                                     headers={"X-aws-ec2-metadata-token": token})
    with opener.open(request, timeout=1) as response:
        return json.load(response)


def supervise(command, cwd, environment, stop_file, grace_seconds=100, watch_spot=True):
    stopping = threading.Event()

    def request_stop(*_):
        stop_file.touch()
        stopping.set()

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    finished = threading.Event()

    def watch():
        while not finished.wait(5):
            try:
                if spot_notice().get("action") in {"stop", "terminate", "hibernate"}:
                    LOG.warning("Spot interruption: requesting a collective checkpoint")
                    request_stop()
                    return
            except (OSError, ValueError):
                pass

    if watch_spot:
        threading.Thread(target=watch, daemon=True).start()
    child = None
    try:
        child = subprocess.Popen(command, cwd=cwd, env=environment, start_new_session=True)
        deadline = None
        while child.poll() is None:
            if stopping.is_set() and deadline is None:
                deadline = time.monotonic() + grace_seconds
            if deadline is not None and time.monotonic() >= deadline:
                LOG.error("Checkpoint grace period expired; retaining the last completed checkpoint")
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    return child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    return child.wait()
            time.sleep(0.2)
        return child.returncode
    finally:
        finished.set()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def run(config, prepare_only=False):
    validate(config)
    secret_id = os.environ.get("HF_TOKEN_SECRET_ID")
    if secret_id:
        import boto3

        os.environ["HF_TOKEN"] = boto3.client("secretsmanager").get_secret_value(
            SecretId=secret_id)["SecretString"]
    workspace = Path(config["workspace"])
    workspace.mkdir(parents=True, exist_ok=True)
    checkout, revision = checkout_repository(config["repository"], workspace)
    artifacts = prepare_artifacts(config["artifacts"], workspace, checkout)
    run_dir = workspace / "runs" / config["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    stop_file = run_dir / "STOP"
    lock = Path("/opt/mvggt-runtime/requirements.lock")
    environment_lock = hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None
    resolved = {"code_revision": revision, "artifacts": artifacts, "training": config["training"],
                "environment_lock": environment_lock}
    signature = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()
    (run_dir / "resolved.json").write_text(json.dumps(resolved, indent=2))
    if prepare_only:
        LOG.info("Code and HF assets prepared at %s; training was not started", checkout)
        return 0
    stop_file.unlink(missing_ok=True)
    machines = config["training"]["num_machines"]
    rank = int(os.environ.get("MVGGT_MACHINE_RANK", "0"))
    if not 0 <= rank < machines:
        raise ValueError("MVGGT_MACHINE_RANK must be between zero and num_machines - 1")
    if machines > 1 and not os.environ.get("MVGGT_MAIN_PROCESS_IP"):
        raise ValueError("Multi-node training requires MVGGT_MAIN_PROCESS_IP")
    variables = {"workspace": str(workspace), "repository": str(checkout), "run_dir": str(run_dir),
                 "num_processes": str(config["training"]["num_processes"]),
                 "num_machines": str(config["training"]["num_machines"]),
                 "machine_rank": os.environ.get("MVGGT_MACHINE_RANK", "0"),
                 "main_process_ip": os.environ.get("MVGGT_MAIN_PROCESS_IP", "127.0.0.1"),
                 "main_process_port": os.environ.get("MVGGT_MAIN_PROCESS_PORT", "29500")}
    command = []
    for arg in config["training"]["command"]:
        for name, value in variables.items():
            arg = arg.replace("{" + name + "}", value)
        command.append(arg)
    environment = {**os.environ, "MVGGT_CHECKPOINT_DIR": str(checkpoint_dir),
                   "MVGGT_CHECKPOINT_S3_URI": config["checkpoint"]["s3_uri"],
                   "MVGGT_CHECKPOINT_STEPS": str(config["checkpoint"]["interval_steps"]),
                   "MVGGT_KEEP_LOCAL_CHECKPOINTS": str(config["checkpoint"].get("keep_local", 2)),
                   "MVGGT_STOP_FILE": str(stop_file), "MVGGT_RUN_SIGNATURE": signature}
    LOG.info("Starting run %s at code revision %s", config["run_id"], revision)
    return supervise(command, checkout, environment, stop_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = json.loads(args.config.read_text())
    validate(config)
    if args.validate_only:
        LOG.info("Configuration is valid; no cloud or HF requests were made")
        return 0
    return run(config, prepare_only=args.prepare_only)


if __name__ == "__main__":
    raise SystemExit(main())
