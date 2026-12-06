#!/usr/bin/env bash
# End-to-end two-stage Pencil-Whip Loop training script for blind single-container reproduction.
# Runs 100% offline with zero external API keys required (--report_to=none).
#
# Usage:
#   bash competition/pencil_whip_loop/train_two_stage.sh
#   MAX_STEPS=4 N_TRAIN_PAIRS=16 bash competition/pencil_whip_loop/train_two_stage.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/pencil_whip_loop}"
N_TRAIN_PAIRS="${N_TRAIN_PAIRS:-120}"
ANCHOR_FRACTION="${ANCHOR_FRACTION:-0.15}"
BASE_MODEL="${BASE_MODEL:-thinkingmachines/Inkling-2-Mini}"
HUB_BASE_MODEL="${HUB_BASE_MODEL:-thinkingmachines/Inkling-2-Mini}"
FINETUNE_DATASET="${FINETUNE_DATASET:-xmattwest/pencil-whip-inkling2-dataset}"

STAGE1_LORA_DIR="${STAGE1_LORA_DIR:-checkpoints/pencil_whip_loop-stage1-lora}"
STAGE1_MERGED_DIR="${STAGE1_MERGED_DIR:-checkpoints/pencil_whip_loop-stage1-merged}"
STAGE2_LORA_DIR="${STAGE2_LORA_DIR:-checkpoints/pencil_whip_loop-stage2-lora}"
FINAL_ADAPTER_DIR="${FINAL_ADAPTER_DIR:-${PENCIL_WHIP_LOOP_OUTPUT_DIR:-checkpoints/pencil-whip-inkling2-mini-final}}"

# Inkling-2-Mini loads dequantized bf16 experts on 1 GPU at EP1 (or scales across visible GPUs).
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

EP_SIZE=1
for cand in 1 2 4 8; do
  if [[ "$cand" -le "$NPROC" ]] && (( NPROC % cand == 0 )); then
    EP_SIZE="$cand"
  fi
done

STAGE1_DATA="${STAGE1_DATA:-$DATA_DIR/stage1_self_distill.jsonl}"
if [[ "${HF_HUB_OFFLINE:-0}" != "1" ]] && [[ ! -f "$STAGE1_DATA" || ! -f "$DATA_DIR/stage2_offline_grpo_wc_fused.jsonl" ]]; then
  echo "[Pencil-Whip Loop] Downloading pre-scored dataset $FINETUNE_DATASET -> $DATA_DIR..."
  "$PYTHON_BIN" - "$FINETUNE_DATASET" "$DATA_DIR" <<'PY' || true
import os, pathlib, sys
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
repo_id, local_dir = sys.argv[1], sys.argv[2]
try:
    from huggingface_hub import snapshot_download
    pathlib.Path(local_dir).mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        allow_patterns=["*.jsonl", "*.json", "README.md"],
    )
    print(f"[Pencil-Whip Loop] Synced {repo_id} into {local_dir}")
except Exception as exc:
    print(f"[Pencil-Whip Loop] Dataset download unavailable ({exc}); falling back to offline dataset_builder.")
PY
fi

if [[ -f "$DATA_DIR/stage2_offline_grpo_wc_fused.jsonl" ]]; then
  STAGE2_DATA="${STAGE2_DATA:-$DATA_DIR/stage2_offline_grpo_wc_fused.jsonl}"
else
  STAGE2_DATA="${STAGE2_DATA:-$DATA_DIR/stage2_offline_grpo.jsonl}"
fi

if [[ ! -f "$STAGE1_DATA" || ! -f "$STAGE2_DATA" ]]; then
  echo "[Pencil-Whip Loop] Building deterministic 0-CoT datasets in $DATA_DIR (pairs=$N_TRAIN_PAIRS, anchor=$ANCHOR_FRACTION)..."
  "$PYTHON_BIN" -m competition.pencil_whip_loop.dataset_builder \
    --out-dir "$DATA_DIR" \
    --n-train-pairs "$N_TRAIN_PAIRS" \
    --anchor-fraction "$ANCHOR_FRACTION"
fi

EXTRA_ARGS=()
if [[ -n "${MAX_STEPS:-}" ]]; then
  EXTRA_ARGS+=("--max_steps=$MAX_STEPS")
fi

RUNTIME_CFG_DIR="${TMPDIR:-/tmp}/pencil-whip-loop-runtime-configs-$$"
mkdir -p "$RUNTIME_CFG_DIR"
trap 'rm -rf "$RUNTIME_CFG_DIR"' EXIT

"$PYTHON_BIN" - "$STAGE1_DATA" "$STAGE2_DATA" "$BASE_MODEL" "$STAGE1_MERGED_DIR" "$EP_SIZE" "$STAGE1_LORA_DIR" "$STAGE2_LORA_DIR" "$RUNTIME_CFG_DIR" <<'PY'
import pathlib, sys, yaml

s1_data, s2_data, base_model, s1_merged, ep_size, s1_out, s2_out, out_dir = sys.argv[1:]
out_path = pathlib.Path(out_dir)

s1_cfg = yaml.safe_load(pathlib.Path("competition/pencil_whip_loop/configs/stage1_self_distill_inkling2_lora.yaml").read_text())
s1_cfg["model_name_or_path"] = base_model
s1_cfg["dataset"] = s1_data
s1_cfg["expert_parallel_size"] = int(ep_size)
s1_cfg["output_dir"] = s1_out
s1_cfg["report_to"] = "none"
(out_path / "stage1_runtime.yaml").write_text(yaml.safe_dump(s1_cfg, sort_keys=False))

s2_cfg = yaml.safe_load(pathlib.Path("competition/pencil_whip_loop/configs/stage2_offline_grpo_inkling2_lora.yaml").read_text())
s2_cfg["model_name_or_path"] = s1_merged
s2_cfg["dataset"] = [s2_data]
s2_cfg["expert_parallel_size"] = int(ep_size)
s2_cfg["output_dir"] = s2_out
s2_cfg["report_to"] = "none"
(out_path / "stage2_runtime.yaml").write_text(yaml.safe_dump(s2_cfg, sort_keys=False))
PY

resolve_adapter_dir() {
  local root_dir="$1"
  if [[ -f "$root_dir/adapter_config.json" ]]; then
    printf "%s\n" "$root_dir"
    return 0
  fi
  local latest_ckpt=""
  latest_ckpt="$("$PYTHON_BIN" - "$root_dir" <<'PY'
import pathlib, re, sys
root = pathlib.Path(sys.argv[1])
cands = []
if root.is_dir():
    for child in root.iterdir():
        m = re.fullmatch(r"checkpoint-(\d+)", child.name)
        if m and (child / "adapter_config.json").is_file():
            cands.append((int(m.group(1)), str(child)))
if cands:
    cands.sort()
    print(cands[-1][1])
PY
)"
  if [[ -n "$latest_ckpt" ]]; then
    printf "%s\n" "$latest_ckpt"
    return 0
  fi
  echo "ERROR: No adapter_config.json found in $root_dir or its checkpoint-* subdirectories" >&2
  return 1
}

if [[ "${REUSE_STAGE1:-0}" == "1" ]] && resolve_adapter_dir "$STAGE1_LORA_DIR" >/dev/null 2>&1; then
  echo "[Pencil-Whip Loop] Stage 1/4: Reusing completed Stage-1 checkpoint in $STAGE1_LORA_DIR"
else
  echo "[Pencil-Whip Loop] Stage 1/4: Thought-to-Loop Self-Distillation (nproc=$NPROC, ep=$EP_SIZE)..."
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    torchrun --standalone --nproc_per_node="$NPROC" \
    scripts/training/distillation/self_distill.py \
    "$RUNTIME_CFG_DIR/stage1_runtime.yaml" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

STAGE1_ADAPTER_PATH="$(resolve_adapter_dir "$STAGE1_LORA_DIR")"
if [[ "${REUSE_STAGE1_MERGED:-0}" == "1" ]] && [[ -f "$STAGE1_MERGED_DIR/config.json" ]]; then
  echo "[Pencil-Whip Loop] Stage 2/4: Reusing merged Stage-1 checkpoint in $STAGE1_MERGED_DIR"
else
  echo "[Pencil-Whip Loop] Stage 2/4: In-memory PEFT merge ($STAGE1_ADAPTER_PATH) -> $STAGE1_MERGED_DIR..."
  "$PYTHON_BIN" scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$STAGE1_ADAPTER_PATH" \
    --output_dir "$STAGE1_MERGED_DIR" \
    --dtype bfloat16
fi

echo "[Pencil-Whip Loop] Stage 3/4: Counterfactual + White Circle Offline GRPO (nproc=$NPROC, ep=$EP_SIZE)..."
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  torchrun --standalone --nproc_per_node="$NPROC" \
  scripts/training/grpo/offline.py \
  "$RUNTIME_CFG_DIR/stage2_runtime.yaml" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

STAGE2_ADAPTER_PATH="$(resolve_adapter_dir "$STAGE2_LORA_DIR")"
echo "[Pencil-Whip Loop] Stage 4/4: Exporting exact rank-concatenated PEFT adapter -> $FINAL_ADAPTER_DIR..."
"$PYTHON_BIN" -m competition.pencil_whip_loop.combine_lora_adapters \
  --stage1-adapter "$STAGE1_ADAPTER_PATH" \
  --stage2-adapter "$STAGE2_ADAPTER_PATH" \
  --output-dir "$FINAL_ADAPTER_DIR" \
  --base-model "$HUB_BASE_MODEL"

echo "[Pencil-Whip Loop] Training complete: $FINAL_ADAPTER_DIR"
