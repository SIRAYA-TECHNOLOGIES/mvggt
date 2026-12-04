#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Run this installer as root" >&2
    exit 1
fi
SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
install -d -m 0755 /opt/mvggt /etc/mvggt
install -m 0755 "$SOURCE_DIR/run.sh" /opt/mvggt/run.sh
install -m 0644 "$SOURCE_DIR/mvggt-training.service" /etc/systemd/system/mvggt-training.service
if [[ ! -f /etc/mvggt/job.json ]]; then
    install -m 0600 "$SOURCE_DIR/job.example.json" /etc/mvggt/job.json
fi
if [[ ! -f /etc/mvggt/environment ]]; then
    install -m 0600 "$SOURCE_DIR/environment.example" /etc/mvggt/environment
fi
systemctl daemon-reload
systemctl enable mvggt-training.service
echo "Service installed and enabled for boot. Fill /etc/mvggt/{job.json,environment} before starting."
