#!/usr/bin/env bash
set -euo pipefail

# Stage A Full-Parameter SFT launcher for Google Cloud TPU (v6e-8 / v5e-8 / v4-8).
# Usage:
#   GCS_BUCKET=gs://your-trc-bucket \
#   HF_MODEL_DIR=./MiMo-V2.6-Distill-Qwen-9B \
#   PROFILE=v6e_8_sft \
#   STEPS=1200 \
#   bash scripts/launch_sft_tpu.sh

GCS_BUCKET="${GCS_BUCKET:-gs://mimo-qwen9b-trc-354961061635}"
HF_MODEL_DIR="${HF_MODEL_DIR:?Set HF_MODEL_DIR=/path/to/MiMo-V2.6-Distill-Qwen-9B}"
PROFILE="${PROFILE:-v6e_8_sft}"
QUANT_MODE="${QUANT_MODE:-aqt_int8_fwd_bf16_bwd}"
STEPS="${STEPS:-1200}"
DATA_URI="${DATA_URI:-${GCS_BUCKET}/sft/packed}"
CKPT_URI="${CKPT_URI:-${GCS_BUCKET}/checkpoints/account_a/sft_${PROFILE}}"
RESUME_FROM="${RESUME_FROM:-}"

export LIBTPU_INIT_ARGS="--xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_gather=true --xla_tpu_enable_async_collective_fusion_fuse_all_reduce=true --xla_tpu_overlap_compute_collective_tc=true --xla_tpu_enable_data_parallel_all_reduce_opt=true --xla_tpu_megacore_fusion_allow_ags=false"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-${GCS_BUCKET}/xla_cache/qwen3_5_9b}"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=5

echo "[launch_sft] Running preflight verification..."
python3 -m scripts.preflight_check --profile "${PROFILE}" --model-dir "${HF_MODEL_DIR}" --sft-data-dir "${DATA_URI}"

RESUME_ARGS=()
if [[ -n "${RESUME_FROM}" ]]; then
  RESUME_ARGS+=(--resume-from "${RESUME_FROM}")
fi

echo "[launch_sft] Starting Stage A SFT (${PROFILE}, ${QUANT_MODE}, steps=${STEPS})..."
python3 -m sft.train_sft \
  --config configs/high_perf_training_config.yaml \
  --profile "${PROFILE}" \
  --model-backend qwen3_5 \
  --hf-model-dir "${HF_MODEL_DIR}" \
  --quant-mode "${QUANT_MODE}" \
  --data-dir "${DATA_URI}" \
  --output-dir runs/sft_"${PROFILE}" \
  --checkpoint-uri "${CKPT_URI}" \
  --steps "${STEPS}" \
  "${RESUME_ARGS[@]}"
