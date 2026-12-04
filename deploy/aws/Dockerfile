FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONPATH=/opt/mvggt-runtime \
    HF_HOME=/workspace/hf-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY deploy/aws/requirements.lock /tmp/requirements.lock
RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_NO_CACHE_DIR=0 python -m pip install --require-hashes -r /tmp/requirements.lock \
    && python -c "import torch, torchvision, torchdata, accelerate; from accelerate.utils.imports import is_pynvml_available; assert torch.__version__.startswith('2.5.1'); assert torch.version.cuda == '12.4'; assert is_pynvml_available()"

COPY cloud_training /opt/mvggt-runtime/cloud_training
COPY deploy/aws/requirements.lock /opt/mvggt-runtime/requirements.lock
WORKDIR /workspace
STOPSIGNAL SIGTERM
ENTRYPOINT ["python", "-m", "cloud_training.runner"]
CMD ["--config", "/config/job.json"]
