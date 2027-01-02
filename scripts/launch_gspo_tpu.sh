#!/usr/bin/env bash
set -euo pipefail

# Stage B GSPO RL launcher for Google Cloud TPU with tmpfs/bwrap sandboxes and vLLM-TPU.
# Usage:
#   GCS_BUCKET=gs://your-trc-bucket \
#   HF_MODEL_DIR=./exports/sft_v1_hf \
#   VLLM_URL=http://127.0.0.1:8000 \
#   STEPS=500 \
#   bash scripts/launch_gspo_tpu.sh

GCS_BUCKET="${GCS_BUCKET:-gs://mimo-qwen9b-trc-354961061635}"
HF_MODEL_DIR="${HF_MODEL_DIR:?Set HF_MODEL_DIR=/path/to/sft_hf_checkpoint}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:8000}"
STEPS="${STEPS:-500}"
SANDBOX_ROOT="${SANDBOX_ROOT:-/dev/shm/gspo_sandboxes}"
WARM_START_RFT="${WARM_START_RFT:-data/rl/rft_telemetry.jsonl}"
CKPT_URI="${CKPT_URI:-${GCS_BUCKET}/checkpoints/account_b/gspo}"

export JAX_COMPILATION_CACHE_DIR="${GCS_BUCKET}/xla_cache/qwen3_5_9b"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=5

mkdir -p "${SANDBOX_ROOT}"

RFT_ARGS=()
if [[ -f "${WARM_START_RFT}" ]]; then
  RFT_ARGS+=(--warm-start-rft "${WARM_START_RFT}")
fi

echo "[launch_gspo] Starting Stage B GSPO (steps=${STEPS}, sandboxes=${SANDBOX_ROOT})..."
python3 -m rl.train_gspo \
  --config configs/high_perf_training_config.yaml \
  --tasks-path data/rl/rl_prompts.jsonl \
  --model-backend qwen3_5 \
  --hf-model-dir "${HF_MODEL_DIR}" \
  --vllm-url "${VLLM_URL}" \
  --sandbox-root "${SANDBOX_ROOT}" \
  --skip-cuda-only \
  --output-dir runs/gspo \
  --checkpoint-uri "${CKPT_URI}" \
  --steps "${STEPS}" \
  "${RFT_ARGS[@]}"
