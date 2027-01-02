#!/usr/bin/env bash
set -euo pipefail

# Cloud TPU VM (v6e / v5e / v4) bootstrap for MiMo-V2.6-Distill-Qwen-9B post-training.
# Usage: GCS_BUCKET=gs://your-trc-bucket bash scripts/setup_tpu_vm.sh

GCS_BUCKET="${GCS_BUCKET:-gs://llm-project-trc}"

echo "[setup] Installing system sandbox dependencies (bubblewrap, jq, git)..."
sudo apt-get update -qq
sudo apt-get install -y -qq bubblewrap jq git curl

echo "[setup] Installing JAX Cloud TPU + project dependencies..."
pip install --upgrade pip
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
pip install -e ".[tpu,dev]"

echo "[setup] Verifying TPU device visibility..."
python3 -c "import jax; devs = jax.devices(); print('JAX:', jax.__version__, 'Devices:', len(devs), devs[0].device_kind)"

echo "[setup] Verifying Bubblewrap namespace support..."
bwrap --ro-bind / / --unshare-net -- echo "bwrap OK"

echo "[setup] Verifying GCS bucket access (${GCS_BUCKET})..."
gcloud storage ls "${GCS_BUCKET}" >/dev/null && echo "GCS bucket OK" || echo "WARN: check GCS_BUCKET permissions"

echo "[setup] Done. Export GCS_BUCKET=${GCS_BUCKET} before running training."
