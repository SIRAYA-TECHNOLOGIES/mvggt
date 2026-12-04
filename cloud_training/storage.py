"""Publish checkpoint completion only after every checkpoint file is durable."""

import json
import re
from pathlib import Path
from urllib.parse import urlparse

MARKER = "_COMPLETE.json"
CHECKPOINT_NAME = re.compile(r"checkpoint_\d{12}_\d{6}_\d{8}$")


def checkpoint_name(step, epoch, batch):
    return f"checkpoint_{step:012d}_{epoch:06d}_{batch:08d}"


def read_complete(path):
    path = Path(path)
    marker = path / MARKER
    if not CHECKPOINT_NAME.fullmatch(path.name) or not marker.is_file():
        return None
    metadata = json.loads(marker.read_text())
    if metadata.get("format") != 1:
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return metadata


def completed_local(root):
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and read_complete(p))


class S3Store:
    def __init__(self, uri, client=None):
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
            raise ValueError("Use an S3 bucket and run-specific prefix: s3://bucket/runs/run-id")
        self.bucket = parsed.netloc
        self.prefix = parsed.path.strip("/")
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client("s3", config=Config(
                connect_timeout=5, read_timeout=60,
                retries={"mode": "standard", "max_attempts": 3},
            ))
        self.client = client

    def _key(self, name, relative):
        if not CHECKPOINT_NAME.fullmatch(name):
            raise ValueError(f"Invalid checkpoint name: {name}")
        return f"{self.prefix}/{name}/{relative}"

    def upload_files(self, path):
        """Each node uploads its files; the training coordinator commits later."""
        path = Path(path)
        for file in sorted(path.rglob("*")):
            if file.is_symlink():
                raise ValueError(f"Checkpoint files must not be symbolic links: {file}")
            if file.is_file() and file.name != MARKER:
                self.client.upload_file(str(file), self.bucket,
                                        self._key(path.name, file.relative_to(path).as_posix()))

    def commit(self, name, metadata):
        self.client.put_object(Bucket=self.bucket, Key=self._key(name, MARKER),
                               Body=json.dumps(metadata, sort_keys=True).encode(),
                               ContentType="application/json")

    def completed(self):
        names = set()
        prefix = self.prefix + "/"
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix)
        for page in pages:
            for obj in page.get("Contents", []):
                parts = obj["Key"][len(prefix):].split("/")
                if len(parts) == 2 and CHECKPOINT_NAME.fullmatch(parts[0]) and parts[1] == MARKER:
                    names.add(parts[0])
        return sorted(names)

    def metadata(self, name):
        data = self.client.get_object(Bucket=self.bucket, Key=self._key(name, MARKER))
        metadata = json.loads(data["Body"].read())
        if metadata.get("format") != 1:
            raise ValueError(f"Unsupported checkpoint format: {name}")
        return metadata

    def download(self, name, root):
        """Download all ranks' files, then publish the local completion marker."""
        metadata = self.metadata(name)
        target = Path(root) / name
        target.mkdir(parents=True, exist_ok=True)
        (target / MARKER).unlink(missing_ok=True)
        if not metadata.get("files"):
            raise ValueError("Checkpoint has no committed file manifest")
        for relative, size in metadata["files"].items():
            destination = target / relative
            if not destination.resolve().is_relative_to(target.resolve()):
                raise ValueError(f"Unsafe checkpoint object path: {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.client.download_file(self.bucket, self._key(name, relative), str(destination))
            if destination.stat().st_size != size:
                raise ValueError(f"Checkpoint size mismatch: {relative}")
        marker = target / (MARKER + ".tmp")
        marker.write_text(json.dumps(metadata, sort_keys=True))
        marker.replace(target / MARKER)
        return target
