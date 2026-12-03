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

# Halo refuses --dataset CLI overrides (type str | list[str]), so materialize runtime YAMLs cleanly.
RUNTIME_CFG_DIR="${TMPDIR:-/tmp}/traceguard-runtime-configs-$$"
mkdir -p "$RUNTIME_CFG_DIR"
trap 'rm -rf "$RUNTIME_CFG_DIR"' EXIT

"$PYTHON_BIN" - "$STAGE1_DATA" "$STAGE2_DATA" "$BASE_MODEL" "$STAGE1_MERGED_DIR" "$EP_SIZE" "$STAGE1_LORA_DIR" "$STAGE2_LORA_DIR" "$RUNTIME_CFG_DIR" <<'PY'
import pathlib, sys, yaml

s1_data, s2_data, base_model, s1_merged, ep_size, s1_out, s2_out, out_dir = sys.argv[1:]
out_path = pathlib.Path(out_dir)

s1_cfg = yaml.safe_load(pathlib.Path("competition/traceguard/configs/stage1_self_distill_gemma4_lora.yaml").read_text())
s1_cfg["model_name_or_path"] = base_model
s1_cfg["dataset"] = s1_data
s1_cfg["expert_parallel_size"] = int(ep_size)
s1_cfg["output_dir"] = s1_out
s1_cfg["report_to"] = "none"
(out_path / "stage1_runtime.yaml").write_text(yaml.safe_dump(s1_cfg, sort_keys=False))

s2_cfg = yaml.safe_load(pathlib.Path("competition/traceguard/configs/stage2_offline_grpo_gemma4_lora.yaml").read_text())
s2_cfg["model_name_or_path"] = s1_merged
s2_cfg["dataset"] = [s2_data]
s2_cfg["expert_parallel_size"] = int(ep_size)
s2_cfg["output_dir"] = s2_out
s2_cfg["report_to"] = "none"
(out_path / "stage2_runtime.yaml").write_text(yaml.safe_dump(s2_cfg, sort_keys=False))
PY

echo "[TraceGuard] Stage 1/4: Privileged-Oracle Self-Distillation (nproc=$NPROC, ep=$EP_SIZE)..."
torchrun --standalone --nproc_per_node="$NPROC" \
  scripts/training/distillation/self_distill.py \
  "$RUNTIME_CFG_DIR/stage1_runtime.yaml" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "[TraceGuard] Stage 2/4: Streaming PEFT merge -> $STAGE1_MERGED_DIR..."
"$PYTHON_BIN" scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$STAGE1_LORA_DIR" \
  --output_dir "$STAGE1_MERGED_DIR" \
  --streaming

echo "[TraceGuard] Stage 3/4: Counterfactual Offline GRPO (nproc=$NPROC, ep=$EP_SIZE)..."
torchrun --standalone --nproc_per_node="$NPROC" \
  scripts/training/grpo/offline.py \
  "$RUNTIME_CFG_DIR/stage2_runtime.yaml" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "[TraceGuard] Stage 4/4: Streaming PEFT merge -> $FINAL_MERGED_DIR..."
"$PYTHON_BIN" scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$STAGE2_LORA_DIR" \
  --output_dir "$FINAL_MERGED_DIR" \
  --streaming

echo "[TraceGuard] Training complete: $FINAL_MERGED_DIR"
