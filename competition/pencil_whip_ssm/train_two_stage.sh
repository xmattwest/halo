#!/usr/bin/env bash
# End-to-end two-stage Halo 1.3.0 post-training + Stage-2 delta interpolation launcher for Pencil-Whip SSM (Nemotron 3.5 Lightning).
# Runs with zero external API keys and zero required environment variables:
#   1. Downloads pre-scored White Circle rollouts from FINETUNE_DATASET when online, or synthesizes deterministic JSONLs offline.
#   2. Launches Stage 1: scripts/training/distillation/self_distill.py (Attention q/k/v/o_proj + Mamba-2 in_proj/out_proj).
#   3. Streams Stage-1 PEFT merge onto local NVMe for Stage-2 KL reference anchoring.
#   4. Launches Stage 2A: scripts/training/grpo/offline.py (G=6, loss_type=dapo, advantage_method=quantile_norm, kl_beta=0.04).
#   5. Builds deterministic G=8 hard-negative Stage-2B JSONL and launches Stage 2B over the same merged Stage-1
#      (G=8, loss_type=dapo, advantage_method=z_norm, kl_beta=0.04).
#   6. Combines Stage-1 + Stage-2A and Stage-1 + Stage-2B, then runs interpolate_stage2.py (alpha=0.35, mode=svd_r64)
#      to export the standalone rank-64 (~69.8 MB) PEFT adapter relative to nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
HUB_BASE_MODEL="${HUB_BASE_MODEL:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16}"
BASE_MODEL="${BASE_MODEL:-$HUB_BASE_MODEL}"
FINETUNE_DATASET="${FINETUNE_DATASET:-xmattwest/pencil-whip-nemotron35-dataset}"
DATA_DIR="${DATA_DIR:-data/pencil_whip_ssm}"
STAGE1_LORA_DIR="${STAGE1_LORA_DIR:-checkpoints/pencil_whip_ssm-stage1-lora}"
STAGE1_MERGED_DIR="${STAGE1_MERGED_DIR:-checkpoints/pencil_whip_ssm-stage1-merged}"
STAGE2_LORA_DIR="${STAGE2_LORA_DIR:-checkpoints/pencil_whip_ssm-stage2-lora}"
STAGE2B_LORA_DIR="${STAGE2B_LORA_DIR:-checkpoints/pencil_whip_ssm-stage2b-lora}"
STAGE2A_COMBINED_DIR="${STAGE2A_COMBINED_DIR:-checkpoints/pencil_whip_ssm-stage2a-combined}"
STAGE2B_COMBINED_DIR="${STAGE2B_COMBINED_DIR:-checkpoints/pencil_whip_ssm-stage2b-combined}"
FINAL_ADAPTER_DIR="${FINAL_ADAPTER_DIR:-checkpoints/pencil-whip-nemotron35-lightning}"
INTERP_ALPHA="${INTERP_ALPHA:-0.35}"
INTERP_MODE="${INTERP_MODE:-svd_r64}"
SKIP_STAGE2B="${SKIP_STAGE2B:-0}"
N_TRAIN_PAIRS="${N_TRAIN_PAIRS:-120}"
ANCHOR_FRACTION="${ANCHOR_FRACTION:-0.15}"

if [[ -z "${NPROC:-}" ]]; then
  NPROC="$("$PYTHON_BIN" -c 'import torch; print(max(1, torch.cuda.device_count()))')"
fi

EP_SIZE=1
for cand in 1 2 4 8; do
  if [[ "$cand" -le "$NPROC" ]] && (( NPROC % cand == 0 )); then
    EP_SIZE="$cand"
  fi
done

if [[ "${HF_HUB_OFFLINE:-0}" != "1" ]] && [[ ! -f "$DATA_DIR/stage1_self_distill.jsonl" || ! -f "$DATA_DIR/stage2_offline_grpo_wc_fused.jsonl" ]]; then
  echo "[Pencil-Whip SSM] Downloading pre-scored dataset $FINETUNE_DATASET -> $DATA_DIR..."
  "$PYTHON_BIN" - "$FINETUNE_DATASET" "$DATA_DIR" <<'PY' || echo "[Pencil-Whip SSM] HF dataset download unavailable; falling back to local dataset_builder."
import os, sys
from huggingface_hub import snapshot_download

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
repo_id, local_dir = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=local_dir)
PY
fi

STAGE1_DATA="${STAGE1_DATA:-$DATA_DIR/stage1_self_distill.jsonl}"
if [[ -f "$DATA_DIR/stage2_offline_grpo_wc_fused.jsonl" ]]; then
  STAGE2_DATA="${STAGE2_DATA:-$DATA_DIR/stage2_offline_grpo_wc_fused.jsonl}"
else
  STAGE2_DATA="${STAGE2_DATA:-$DATA_DIR/stage2_offline_grpo.jsonl}"
fi

if [[ ! -f "$STAGE1_DATA" || ! -f "$STAGE2_DATA" ]]; then
  echo "[Pencil-Whip SSM] Building deterministic datasets in $DATA_DIR (pairs=$N_TRAIN_PAIRS, anchor=$ANCHOR_FRACTION)..."
  "$PYTHON_BIN" -m competition.pencil_whip_ssm.dataset_builder \
    --out-dir "$DATA_DIR" \
    --n-train-pairs "$N_TRAIN_PAIRS" \
    --anchor-fraction "$ANCHOR_FRACTION"
fi

STAGE2B_DATA="${STAGE2B_DATA:-$DATA_DIR/stage2_offline_grpo_g8_wc_fused.jsonl}"
if [[ "$SKIP_STAGE2B" != "1" ]] && [[ ! -f "$STAGE2B_DATA" ]]; then
  echo "[Pencil-Whip SSM] Building deterministic G=8 hard-negative Stage-2B dataset -> $STAGE2B_DATA..."
  "$PYTHON_BIN" -m competition.pencil_whip_ssm.dataset_builder \
    --build-g8-from "$STAGE2_DATA" \
    --g8-out "$STAGE2B_DATA"
fi

EXTRA_ARGS=()
if [[ -n "${MAX_STEPS:-}" ]]; then
  EXTRA_ARGS+=("--max_steps=$MAX_STEPS")
fi

RUNTIME_CFG_DIR="${TMPDIR:-/tmp}/pencil-whip-ssm-runtime-configs-$$"
mkdir -p "$RUNTIME_CFG_DIR"
trap 'rm -rf "$RUNTIME_CFG_DIR"' EXIT

"$PYTHON_BIN" - \
  "$STAGE1_DATA" "$STAGE2_DATA" "$STAGE2B_DATA" "$BASE_MODEL" "$STAGE1_MERGED_DIR" \
  "$EP_SIZE" "$STAGE1_LORA_DIR" "$STAGE2_LORA_DIR" "$STAGE2B_LORA_DIR" "$RUNTIME_CFG_DIR" <<'PY'
import pathlib, sys, yaml

s1_data, s2_data, s2b_data, base_model, s1_merged, ep_size, s1_out, s2_out, s2b_out, out_dir = sys.argv[1:]
out_path = pathlib.Path(out_dir)

s1_cfg = yaml.safe_load(pathlib.Path("competition/pencil_whip_ssm/configs/stage1_self_distill_nemotron_lora.yaml").read_text())
s1_cfg["model_name_or_path"] = base_model
s1_cfg["dataset"] = s1_data
s1_cfg["expert_parallel_size"] = int(ep_size)
s1_cfg["output_dir"] = s1_out
s1_cfg["report_to"] = "none"
(out_path / "stage1_runtime.yaml").write_text(yaml.safe_dump(s1_cfg, sort_keys=False))

s2_cfg = yaml.safe_load(pathlib.Path("competition/pencil_whip_ssm/configs/stage2_offline_grpo_nemotron_lora.yaml").read_text())
s2_cfg["model_name_or_path"] = s1_merged
s2_cfg["dataset"] = [s2_data]
s2_cfg["expert_parallel_size"] = int(ep_size)
s2_cfg["output_dir"] = s2_out
s2_cfg["report_to"] = "none"
(out_path / "stage2_runtime.yaml").write_text(yaml.safe_dump(s2_cfg, sort_keys=False))

s2b_cfg = yaml.safe_load(pathlib.Path("competition/pencil_whip_ssm/configs/stage2b_offline_grpo_g8_znorm_nemotron_lora.yaml").read_text())
s2b_cfg["model_name_or_path"] = s1_merged
s2b_cfg["dataset"] = [s2b_data]
s2b_cfg["expert_parallel_size"] = int(ep_size)
s2b_cfg["output_dir"] = s2b_out
s2b_cfg["report_to"] = "none"
(out_path / "stage2b_runtime.yaml").write_text(yaml.safe_dump(s2b_cfg, sort_keys=False))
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
  echo "[Pencil-Whip SSM] Stage 1/5: Reusing completed Stage-1 checkpoint in $STAGE1_LORA_DIR"
else
  echo "[Pencil-Whip SSM] Stage 1/5: Privileged-Oracle Self-Distillation (nproc=$NPROC, ep=$EP_SIZE)..."
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    torchrun --standalone --nproc_per_node="$NPROC" \
    scripts/training/distillation/self_distill.py \
    "$RUNTIME_CFG_DIR/stage1_runtime.yaml" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

STAGE1_ADAPTER_PATH="$(resolve_adapter_dir "$STAGE1_LORA_DIR")"
if [[ "${REUSE_STAGE1_MERGED:-0}" == "1" ]] && [[ -f "$STAGE1_MERGED_DIR/config.json" ]]; then
  echo "[Pencil-Whip SSM] Stage 2/5: Reusing merged Stage-1 checkpoint in $STAGE1_MERGED_DIR"
else
  echo "[Pencil-Whip SSM] Stage 2/5: Streaming PEFT merge ($STAGE1_ADAPTER_PATH) -> $STAGE1_MERGED_DIR..."
  "$PYTHON_BIN" scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$STAGE1_ADAPTER_PATH" \
    --output_dir "$STAGE1_MERGED_DIR" \
    --streaming
fi

echo "[Pencil-Whip SSM] Stage 3/5: Stage-2A Offline GRPO G=6 dapo/quantile_norm (nproc=$NPROC, ep=$EP_SIZE)..."
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  torchrun --standalone --nproc_per_node="$NPROC" \
  scripts/training/grpo/offline.py \
  "$RUNTIME_CFG_DIR/stage2_runtime.yaml" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

STAGE2A_ADAPTER_PATH="$(resolve_adapter_dir "$STAGE2_LORA_DIR")"

if [[ "$SKIP_STAGE2B" == "1" ]]; then
  echo "[Pencil-Whip SSM] Exporting Stage-2A rank-concatenated PEFT adapter -> $FINAL_ADAPTER_DIR..."
  "$PYTHON_BIN" -m competition.pencil_whip_ssm.combine_lora_adapters \
    --stage1-adapter "$STAGE1_ADAPTER_PATH" \
    --stage2-adapter "$STAGE2A_ADAPTER_PATH" \
    --output-dir "$FINAL_ADAPTER_DIR" \
    --base-model "$HUB_BASE_MODEL" \
    --dtype bfloat16
  echo "[Pencil-Whip SSM] Training complete: $FINAL_ADAPTER_DIR"
  exit 0
fi

echo "[Pencil-Whip SSM] Combining Stage-1 + Stage-2A -> $STAGE2A_COMBINED_DIR..."
"$PYTHON_BIN" -m competition.pencil_whip_ssm.combine_lora_adapters \
  --stage1-adapter "$STAGE1_ADAPTER_PATH" \
  --stage2-adapter "$STAGE2A_ADAPTER_PATH" \
  --output-dir "$STAGE2A_COMBINED_DIR" \
  --base-model "$HUB_BASE_MODEL" \
  --dtype bfloat16

if [[ -n "${INTERP_ADAPTER_B:-}" ]]; then
  STAGE2B_COMBINED_DIR="$INTERP_ADAPTER_B"
  echo "[Pencil-Whip SSM] Stage 4/5: Reusing supplied Stage-2B adapter at $STAGE2B_COMBINED_DIR"
else
  echo "[Pencil-Whip SSM] Stage 4/5: Stage-2B Offline GRPO G=8 dapo/z_norm over shared Stage-1 (nproc=$NPROC, ep=$EP_SIZE)..."
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    torchrun --standalone --nproc_per_node="$NPROC" \
    scripts/training/grpo/offline.py \
    "$RUNTIME_CFG_DIR/stage2b_runtime.yaml" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

  STAGE2B_ADAPTER_PATH="$(resolve_adapter_dir "$STAGE2B_LORA_DIR")"
  echo "[Pencil-Whip SSM] Combining Stage-1 + Stage-2B -> $STAGE2B_COMBINED_DIR..."
  "$PYTHON_BIN" -m competition.pencil_whip_ssm.combine_lora_adapters \
    --stage1-adapter "$STAGE1_ADAPTER_PATH" \
    --stage2-adapter "$STAGE2B_ADAPTER_PATH" \
    --output-dir "$STAGE2B_COMBINED_DIR" \
    --base-model "$HUB_BASE_MODEL" \
    --dtype bfloat16
fi

echo "[Pencil-Whip SSM] Stage 5/5: Exact Stage-2 delta interpolation (alpha=$INTERP_ALPHA, mode=$INTERP_MODE) -> $FINAL_ADAPTER_DIR..."
"$PYTHON_BIN" -m competition.pencil_whip_ssm.interpolate_stage2 \
  --adapter-a "$STAGE2A_COMBINED_DIR" \
  --adapter-b "$STAGE2B_COMBINED_DIR" \
  --output-dir "$FINAL_ADAPTER_DIR" \
  --alpha "$INTERP_ALPHA" \
  --mode "$INTERP_MODE" \
  --base-model "$HUB_BASE_MODEL" \
  --dtype bfloat16

echo "[Pencil-Whip SSM] Training complete: $FINAL_ADAPTER_DIR"
