#!/usr/bin/env bash
set -euo pipefail

: "${MVGGT_IMAGE:?Set MVGGT_IMAGE to the built linux/amd64 training image}"
MVGGT_CONFIG="${MVGGT_CONFIG:-/etc/mvggt/job.json}"
MVGGT_WORKSPACE="${MVGGT_WORKSPACE:-/mnt/mvggt}"

[[ -f "$MVGGT_CONFIG" ]] || { echo "Missing job config: $MVGGT_CONFIG" >&2; exit 1; }
[[ -d "$MVGGT_WORKSPACE" ]] || { echo "Missing mounted workspace: $MVGGT_WORKSPACE" >&2; exit 1; }
if ! mountpoint -q "$MVGGT_WORKSPACE"; then
    echo "Workspace must be mounted before training: $MVGGT_WORKSPACE" >&2
    exit 1
fi

exec docker run --rm --name mvggt-training --gpus all \
    --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    --stop-timeout 120 \
    --mount "type=bind,src=$MVGGT_WORKSPACE,dst=/workspace" \
    --mount "type=bind,src=$MVGGT_CONFIG,dst=/config/job.json,readonly" \
    -e AWS_REGION -e AWS_DEFAULT_REGION -e HF_TOKEN -e HF_TOKEN_SECRET_ID \
    -e MVGGT_MACHINE_RANK -e MVGGT_MAIN_PROCESS_IP -e MVGGT_MAIN_PROCESS_PORT \
    "$MVGGT_IMAGE"
