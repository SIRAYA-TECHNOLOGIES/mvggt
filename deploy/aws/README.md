# MVGGT on EC2 Spot

Run the official MVGGT trainer in a reusable container. Code and Hugging Face repositories are configurable; the runner resolves them to immutable commits for each experiment. Data is cached on the mounted work disk. Completed training checkpoints are persisted to S3 so another machine can resume.

## Build the environment image

Use the fork's **Actions → Cloud training → Run workflow**, with `build_image=true`. GitHub-hosted Linux runners execute the CPU checks, build the x86-64 image, verify PyTorch/CUDA package imports during the build, and publish it to `ghcr.io/siraya-technologies/mvggt-training`. This requires no local image build or GPU instance.

Published tags are `main` and the full Git commit SHA. Set `MVGGT_IMAGE` to a commit tag or image digest for each experiment. GHCR package access follows the package's configured permissions; private packages require registry authentication with read access on the server before pulling. Keep registry credentials outside this repository.

The image uses Python 3.12, the upstream PyTorch 2.5.1 / torchvision 0.20.1 versions, CUDA 12.4 wheels, Accelerate 1.10.1, and torchdata 0.9.0. The Python base image is digest-pinned and all Python dependencies are hash-locked in `requirements.lock`. `colorlog` is included because upstream Hydra logging references it.

For a manual build on an x86-64 cloud build machine:

```sh
docker build --platform linux/amd64 -f deploy/aws/Dockerfile -t mvggt-training:local .
```

The host needs a compatible NVIDIA driver, Docker and NVIDIA Container Toolkit. Image construction and CPU recovery tests do not allocate AWS GPUs. Building this image does not install an EFA network driver or the AWS OFI NCCL plugin; prepare those separately before using EFA for multi-node training.

To regenerate the Linux/Python 3.12 lock with uv:

```sh
uv pip compile deploy/aws/requirements.in --python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes --emit-index-url --output-file deploy/aws/requirements.lock
```

## Configure the experiment

Copy `job.example.json` to an untracked `job.json` and set:

| Setting | Purpose |
| --- | --- |
| `run_id` | Stable name for this experiment and its local run directory |
| `repository.url`, `repository.revision` | Your fork and desired commit, tag or branch; pin a commit for reproducible runs |
| `artifacts[]` | HF repository ID, `dataset` or `model`, revision, and target under `data/` or `ckpts/` |
| `checkpoint.s3_uri` | A dedicated S3 prefix for this experiment |
| `checkpoint.interval_steps` | Save frequency, checked after completed optimizer work at a batch boundary |
| `checkpoint.keep_local` | Number of completed local checkpoints to retain; S3 history is retained |
| `training.command` | Argument list for the training launcher and Hydra overrides |
| `training.num_processes`, `training.num_machines` | Total GPU process count and node count |

The placeholder dataset and bucket intentionally fail validation. Supply your actual HF dataset ID and S3 bucket before starting a GPU instance. Validate the filled configuration with `python -m cloud_training.runner --config job.json --validate-only`. Repository revisions must include this fork's `SpotCheckpoint` trainer integration. The image contains the runner; code selected at startup is checked out separately. Run only one distributed training job per S3 experiment prefix.

The upstream ScanNet loader expects a local directory containing scene RGB/depth/pose/intrinsic data, instance masks, ScanRefer annotations, and the supplied frame mappings. The runner downloads HF repository files, rather than replacing that loader with HF `datasets`. Set artifact targets and Hydra paths to reproduce the [upstream data layout](../../README.md#-data-preparation). For example, an additional HF artifact can target `data/ScanRefer`. Any bundled directory replaced by a cache symlink is preserved under the workspace's `bundled/` directory.

For archived datasets, add extraction instructions to the corresponding artifact:

```json
"archives": [{"file": "scannet.tar.gz", "destination": "."}]
```

ZIP and tar archives are supported. Extraction is cached by HF commit and archive configuration. The selected files must unpack into the directory structure expected by the training configuration. `allow_patterns` can restrict large HF downloads.

Use an HF read token for private/gated repositories. Supply `HF_TOKEN` through the host environment, or set `HF_TOKEN_SECRET_ID` to a Secrets Manager secret containing the raw token. Keep tokens out of the repository and job configuration. The run record contains resolved code/data commits and the environment-lock hash; changing these inputs while reusing a checkpoint prefix causes resume to fail with an instruction to use a new experiment prefix.

To prefetch code and HF files on a CPU machine before paying for GPU time, attach and mount the work volume there, then run the image without `--gpus`:

```sh
docker run --rm --network host --mount type=bind,src=/mnt/mvggt,dst=/workspace --mount type=bind,src=/etc/mvggt/job.json,dst=/config/job.json,readonly --env HF_TOKEN ghcr.io/siraya-technologies/mvggt-training:main --config /config/job.json --prepare-only
```

This mode prepares the work disk without starting training or contacting the S3 checkpoint store. For private HF credentials stored in Secrets Manager, also pass `HF_TOKEN_SECRET_ID` and the AWS region. Unmount/detach the volume before moving it to the GPU instance in the same AZ. To stage data for other AZs, use a snapshot or fetch from HF into a new work volume there.

## Persistent disk and automatic boot

Mount an EBS work volume at `/mnt/mvggt` using its filesystem UUID in `/etc/fstab`. Configure retention of the work volume when terminating instances. The service requires this mount and refuses to download data onto an unmounted root-disk directory. Ordinary single-AZ EBS volumes must be attached to instances in the same AZ. S3 checkpoints allow recovery on another AZ's machine.

Install the service on the prepared CPU host or GPU machine:

```sh
sudo bash deploy/aws/install-service.sh
```

The installer enables startup on subsequent boots and does not start training immediately. Edit `/etc/mvggt/job.json` and `/etc/mvggt/environment`; ensure the server can pull `MVGGT_IMAGE`. Use the GHCR image built by Actions, preferably pinned to its immutable digest.

The normal boot sequence is:

```text
mounted workspace → configured code checkout → HF assets cached locally
                  → latest complete S3 checkpoint restored → training
```

The default job launches eight local GPU processes. For four-node / 32-GPU DDP, use the same job configuration, code revision and image on all nodes; set `num_processes=32`, `num_machines=4`, `MVGGT_MACHINE_RANK=0..3`, and `MVGGT_MAIN_PROCESS_IP` to node zero's private address. Each node needs its own mounted work disk. Allow inter-node communication and configure rendezvous/network devices. EFA bandwidth and GPU-scale throughput require a separate hardware validation.

## Checkpoint and stop behavior

The trainer uses a StatefulDataLoader in cloud mode, including per-worker dataset RNG state. A checkpoint stores Accelerate model/optimizer/scheduler/scaler/RNG state, per-rank DataLoader state, and the next batch/global step. Checkpoints require the same training process count and unchanged code, assets and training configuration when resuming.

Each node uploads its rank files. Global rank zero publishes `_COMPLETE.json` only after every node reports successful upload. The marker lists all required files and their sizes. Partial uploads are ignored. Local retention runs only after durable publication. The trainer saves before epoch validation so a resume at that boundary can repeat validation without repeating optimizer updates.

On SIGTERM/SIGINT or an IMDSv2 Spot interruption notice, the runner requests a collective checkpoint at the next batch boundary. The stop is best effort: large checkpoints, long batches, network failures and AWS's short interruption window can prevent the final save. Periodic checkpoints remain the recovery path.

For a planned shutdown, first stop training and confirm the completed S3 checkpoint:

```sh
sudo systemctl stop mvggt-training.service
sudo journalctl -u mvggt-training.service -n 100
```

Then stop the EC2 instance through your normal operator tooling. The service does not stop or launch EC2 instances. Container execution has a 120-second stop timeout; the supervisor allows 100 seconds for its trainer to finish checkpointing before terminating the process group. If the checkpoint cannot finish, the previous complete S3 checkpoint remains usable. GPU drivers and model state are not preserved in RAM after a stop.

Manual synchronization is also available inside the image or an environment with the runtime dependencies:

```sh
python -m cloud_training.sync upload --directory /workspace/runs/RUN/checkpoints --s3-uri s3://BUCKET/mvggt/RUN
python -m cloud_training.sync download --directory /workspace/runs/RUN/checkpoints --s3-uri s3://BUCKET/mvggt/RUN
```

Upload skips already committed checkpoint names and requires all files from all ranks. To copy a multi-node checkpoint from a single machine, first download the full committed checkpoint. Configure an S3 lifecycle policy separately if you want to expire older remote checkpoints.

## AWS permissions

Attach an EC2 instance profile trusted by `ec2.amazonaws.com`. The process needs `s3:ListBucket`, `s3:GetObject`, and `s3:PutObject` on its checkpoint bucket/prefix. Adapt `iam-policy.example.json`. Private HF tokens in Secrets Manager additionally need `secretsmanager:GetSecretValue`; customer-managed encryption keys may require KMS permissions. Launching with the instance profile requires the operator's `iam:PassRole` permission on that role.

The container uses host networking so the AWS SDK can obtain instance-profile credentials through IMDSv2. It does not need static AWS keys. The runner polls only the Spot interruption metadata endpoint and never logs credentials.

## Verification

```sh
python -m pytest tests/cloud_training -q
shellcheck deploy/aws/run.sh deploy/aws/install-service.sh
docker run --rm --entrypoint python mvggt-training:local -c 'import torch; print(torch.__version__, torch.version.cuda)'
```

The CPU tests cover complete/partial S3 publication, restoration onto a fresh work directory, model/optimizer/scheduler and DataLoader continuity, dataset configuration, archive paths, and requested Git revisions. GitHub Actions runs these checks and builds/publishes the image on manual dispatch. A real training-dataset run, eight-GPU training and 32-GPU/EFA performance must be validated after dataset IDs, bucket and instance profile are configured. No GPU instance is launched by these scripts or CI.
