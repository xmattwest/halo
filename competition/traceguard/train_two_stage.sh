#!/usr/bin/env bash
# End-to-end two-stage TraceGuard training script for blind single-container reproduction (Step 7).
# Runs 100% offline with zero external API keys required (--report_to=none).
#
# Usage:
#   bash competition/traceguard/train_two_stage.sh
#   MAX_STEPS=4 N_TRAIN_PAIRS=16 bash competition/traceguard/train_two_stage.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/traceguard}"
N_TRAIN_PAIRS="${N_TRAIN_PAIRS:-240}"
ANCHOR_FRACTION="${ANCHOR_FRACTION:-0.15}"
BASE_MODEL="${BASE_MODEL:-google/gemma-4-26B-A4B-it}"

STAGE1_LORA_DIR="${STAGE1_LORA_DIR:-checkpoints/traceguard-stage1-lora}"
STAGE1_MERGED_DIR="${STAGE1_MERGED_DIR:-checkpoints/traceguard-stage1-merged}"
STAGE2_LORA_DIR="${STAGE2_LORA_DIR:-checkpoints/traceguard-stage2-lora}"
FINAL_MERGED_DIR="${FINAL_MERGED_DIR:-${TRACEGUARD_OUTPUT_DIR:-checkpoints/traceguard-gemma4-26b-a4b-final}}"

# Auto-detect visible GPU count so 1, 2, 4, or 8 GPU judge containers work out of the box.
if [[ -n "${NPROC_PER_NODE:-}" ]]; then
  NPROC="$NPROC_PER_NODE"
elif [[ -n "${HALO_NPROC:-}" ]]; then
  NPROC="$HALO_NPROC"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -ra _DEVS <<< "$CUDA_VISIBLE_DEVICES"
  NPROC="${#_DEVS[@]}"
elif command -v nvidia-smi >/dev/null 2>&1; then
  NPROC="$(nvidia-smi -L | wc -l | tr -d ' ')"
else
  NPROC=1
fi
if [[ "$NPROC" -lt 1 ]]; then
  NPROC=1
fi

# Gemma-4-26B-A4B has 128 routed experts; pick largest divisor of 128 <= NPROC.
EP_SIZE=1
for cand in 1 2 4 8; do
  if [[ "$cand" -le "$NPROC" ]] && (( NPROC % cand == 0 )); then
    EP_SIZE="$cand"
  fi
done

STAGE1_DATA="${STAGE1_DATA:-$DATA_DIR/stage1_self_distill.jsonl}"
if [[ -f "$DATA_DIR/stage2_offline_grpo_wc_fused.jsonl" ]]; then
  STAGE2_DATA="${STAGE2_DATA:-$DATA_DIR/stage2_offline_grpo_wc_fused.jsonl}"
else
  STAGE2_DATA="${STAGE2_DATA:-$DATA_DIR/stage2_offline_grpo.jsonl}"
fi

if [[ ! -f "$STAGE1_DATA" || ! -f "$STAGE2_DATA" ]]; then
  echo "[TraceGuard] Building deterministic offline datasets in $DATA_DIR (pairs=$N_TRAIN_PAIRS, anchor=$ANCHOR_FRACTION)..."
  "$PYTHON_BIN" -m competition.traceguard.dataset_builder \
    --out-dir "$DATA_DIR" \
    --n-train-pairs "$N_TRAIN_PAIRS" \
    --anchor-fraction "$ANCHOR_FRACTION"
fi

EXTRA_ARGS=()
if [[ -n "${MAX_STEPS:-}" ]]; then
  EXTRA_ARGS+=("--max_steps=$MAX_STEPS")
fi

echo "[TraceGuard] Stage 1/4: Privileged-Oracle Self-Distillation (nproc=$NPROC, ep=$EP_SIZE)..."
torchrun --standalone --nproc_per_node="$NPROC" \
  scripts/training/distillation/self_distill.py \
  competition/traceguard/configs/stage1_self_distill_gemma4_lora.yaml \
  --model_name_or_path="$BASE_MODEL" \
  --dataset="$STAGE1_DATA" \
  --expert_parallel_size="$EP_SIZE" \
  --output_dir="$STAGE1_LORA_DIR" \
  --report_to=none \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "[TraceGuard] Stage 2/4: Streaming PEFT merge -> $STAGE1_MERGED_DIR..."
"$PYTHON_BIN" scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$STAGE1_LORA_DIR" \
  --output_dir "$STAGE1_MERGED_DIR" \
  --streaming

echo "[TraceGuard] Stage 3/4: Counterfactual Offline GRPO (nproc=$NPROC, ep=$EP_SIZE)..."
torchrun --standalone --nproc_per_node="$NPROC" \
  scripts/training/grpo/offline.py \
  competition/traceguard/configs/stage2_offline_grpo_gemma4_lora.yaml \
  --model_name_or_path="$STAGE1_MERGED_DIR" \
  --dataset="$STAGE2_DATA" \
  --expert_parallel_size="$EP_SIZE" \
  --output_dir="$STAGE2_LORA_DIR" \
  --report_to=none \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "[TraceGuard] Stage 4/4: Streaming PEFT merge -> $FINAL_MERGED_DIR..."
"$PYTHON_BIN" scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$STAGE2_LORA_DIR" \
  --output_dir "$FINAL_MERGED_DIR" \
  --streaming

echo "[TraceGuard] Training complete: $FINAL_MERGED_DIR"
