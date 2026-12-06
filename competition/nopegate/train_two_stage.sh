#!/usr/bin/env bash
set -euo pipefail

# NoPEGate two-stage training script for meta-models/Muse-Glimmer-30B (1x H200).
# Step 0: Offline-guarded snapshot_download pre-step (day-1 reproducibility & air-gap support).
# Step 1: Deterministic dataset generation & 0-overlap hygiene check.
# Step 2: Stage-1 Halo Self-Distillation (scripts/training/distillation/self_distill.py).
# Step 3: Stage-2 Halo Offline GRPO DAPO (scripts/training/grpo/offline.py).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

MODEL_ID="${MODEL_ID:-meta-models/Muse-Glimmer-30B}"
MODEL_REV="${MODEL_REV:-1297fd7dfeac4598948a5d15886968435c81c2b7}"
DATA_DIR="${DATA_DIR:-competition/nopegate/data}"
STAGE1_OUT="${STAGE1_OUT:-checkpoints/nopegate-stage1-self-distill}"
STAGE2_OUT="${STAGE2_OUT:-checkpoints/nopegate-stage2-offline-grpo}"
STAGE1_MAX_STEPS="${STAGE1_MAX_STEPS:--1}"
STAGE2_MAX_STEPS="${STAGE2_MAX_STEPS:--1}"
STAGE2_DATASET="${STAGE2_DATASET:-${DATA_DIR}/stage2_offline_grpo_smoke.jsonl}"
SKIP_STAGE1="${SKIP_STAGE1:-0}"
SKIP_STAGE2="${SKIP_STAGE2:-0}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_DISABLE_XET=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "[nopegate] Step 0: Offline-guarded snapshot_download pre-step for ${MODEL_ID}@${MODEL_REV}"
if [[ "${HF_HUB_OFFLINE:-0}" == "1" ]]; then
  echo "[nopegate] HF_HUB_OFFLINE=1 — skipping network snapshot_download (expecting pre-cached weights)."
else
  python3 -c "
from huggingface_hub import snapshot_download
p = snapshot_download('${MODEL_ID}', revision='${MODEL_REV}', local_files_only=False)
print(f'[nopegate] Snapshot ready: {p}', flush=True)
"
fi

echo "[nopegate] Step 1: Build deterministic datasets & run 13-gram hygiene audit"
python3 -m competition.nopegate.dataset_builder --output-dir "${DATA_DIR}"
python3 -m competition.nopegate.hygiene_check --data-dir "${DATA_DIR}"

if [[ "${SKIP_STAGE1}" != "1" ]]; then
  echo "[nopegate] Step 2: Stage-1 Self-Distillation (max_steps=${STAGE1_MAX_STEPS})"
  STAGE1_ARGS=(
    competition/nopegate/configs/stage1_self_distill.yaml
    "--output_dir=${STAGE1_OUT}"
    "--dataset=${DATA_DIR}/stage1_self_distill.jsonl"
  )
  if [[ "${STAGE1_MAX_STEPS}" != "-1" ]]; then
    STAGE1_ARGS+=("--max_steps=${STAGE1_MAX_STEPS}")
  fi
  python3 scripts/training/distillation/self_distill.py "${STAGE1_ARGS[@]}"
fi

if [[ "${SKIP_STAGE2}" != "1" ]]; then
  echo "[nopegate] Step 3: Stage-2 Offline GRPO DAPO (max_steps=${STAGE2_MAX_STEPS})"
  STAGE2_ARGS=(
    competition/nopegate/configs/stage2_offline_grpo.yaml
    "--output_dir=${STAGE2_OUT}"
    "--dataset=${STAGE2_DATASET}"
  )
  if [[ "${STAGE2_MAX_STEPS}" != "-1" ]]; then
    STAGE2_ARGS+=("--max_steps=${STAGE2_MAX_STEPS}")
  fi
  python3 scripts/training/grpo/offline.py "${STAGE2_ARGS[@]}"
fi

echo "[nopegate] Two-stage pipeline complete."
