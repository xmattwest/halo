#!/usr/bin/env bash
# End-to-end two-stage NoPEGate training script for blind single-container reproduction (Step 7).
# Runs 100% offline when HF_HUB_OFFLINE=1 and local datasets/weights are present (--report_to=none).
#
# Usage:
#   bash competition/nopegate/train_two_stage.sh
#   MAX_STEPS=4 bash competition/nopegate/train_two_stage.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_ID="${MODEL_ID:-meta-models/Muse-Glimmer-30B}"
MODEL_REV="${MODEL_REV:-1297fd7dfeac4598948a5d15886968435c81c2b7}"
FINETUNE_DATASET="${FINETUNE_DATASET:-xmattwest/nopegate-muse-glimmer-dataset}"
DATA_DIR="${DATA_DIR:-competition/nopegate/data}"

STAGE1_OUT="${STAGE1_OUT:-checkpoints/nopegate-stage1-self-distill}"
STAGE1_MERGED_DIR="${STAGE1_MERGED_DIR:-checkpoints/nopegate-stage1-merged}"
STAGE2_OUT="${STAGE2_OUT:-checkpoints/nopegate-stage2-offline-grpo}"
FINAL_ADAPTER_DIR="${FINAL_ADAPTER_DIR:-checkpoints/nopegate-muse-glimmer-30b}"

STAGE1_MAX_STEPS="${STAGE1_MAX_STEPS:-${MAX_STEPS:--1}}"
STAGE2_MAX_STEPS="${STAGE2_MAX_STEPS:-${MAX_STEPS:--1}}"
SKIP_STAGE1="${SKIP_STAGE1:-0}"
SKIP_STAGE2="${SKIP_STAGE2:-0}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_DISABLE_XET=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "[nopegate] Step 0a: Offline-guarded snapshot_download for ${MODEL_ID}@${MODEL_REV}"
if [[ "${HF_HUB_OFFLINE:-0}" == "1" ]]; then
  echo "[nopegate] HF_HUB_OFFLINE=1 -- skipping network snapshot_download (expecting pre-cached weights)."
  MODEL_LOCAL_DIR="${MODEL_LOCAL_DIR:-${MODEL_ID}}"
else
  MODEL_LOCAL_DIR="$("${PYTHON_BIN}" - "${MODEL_ID}" "${MODEL_REV}" <<'PY'
import sys
from huggingface_hub import snapshot_download

model_id, rev = sys.argv[1], sys.argv[2]
print(snapshot_download(model_id, revision=rev, local_files_only=False))
PY
)"
  echo "[nopegate] Base model snapshot ready: ${MODEL_LOCAL_DIR}"
fi

echo "[nopegate] Step 0b: Offline-guarded dataset download (${FINETUNE_DATASET} -> ${DATA_DIR})"
if [[ "${HF_HUB_OFFLINE:-0}" != "1" ]] && [[ -z "${STAGE1_DATA:-}" && -z "${STAGE2_DATA:-}" ]] && [[ ! -f "${DATA_DIR}/stage1_self_distill.jsonl" || ! -f "${DATA_DIR}/stage2_offline_grpo_wc_fused.jsonl" ]]; then
  "${PYTHON_BIN}" - "${FINETUNE_DATASET}" "${DATA_DIR}" <<'PY' || echo "[nopegate] Warning: dataset snapshot_download failed; falling back to local dataset_builder."
import sys
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=local_dir)
PY
fi

STAGE1_DATA="${STAGE1_DATA:-${DATA_DIR}/stage1_self_distill.jsonl}"
if [[ -f "${DATA_DIR}/stage2_offline_grpo_wc_fused.jsonl" ]]; then
  STAGE2_DATA="${STAGE2_DATA:-${DATA_DIR}/stage2_offline_grpo_wc_fused.jsonl}"
else
  STAGE2_DATA="${STAGE2_DATA:-${DATA_DIR}/stage2_offline_grpo_smoke.jsonl}"
fi

if [[ ! -f "${STAGE1_DATA}" || ! -f "${STAGE2_DATA}" ]]; then
  echo "[nopegate] Step 1: Building deterministic offline datasets in ${DATA_DIR} & running hygiene check"
  "${PYTHON_BIN}" -m competition.nopegate.dataset_builder --output-dir "${DATA_DIR}"
  "${PYTHON_BIN}" -m competition.nopegate.hygiene_check --data-dir "${DATA_DIR}"
elif [[ -f "${DATA_DIR}/eval_heldout.jsonl" && -f "${DATA_DIR}/eval_fresh.jsonl" ]]; then
  echo "[nopegate] Step 1: Verifying 0-overlap 13-gram hygiene on ${DATA_DIR}"
  "${PYTHON_BIN}" -m competition.nopegate.hygiene_check --data-dir "${DATA_DIR}"
fi

# Halo rejects --dataset CLI overrides (type str | list[str]), so materialize runtime YAMLs cleanly.
RUNTIME_CFG_DIR="${TMPDIR:-/tmp}/nopegate-runtime-configs-$$"
mkdir -p "${RUNTIME_CFG_DIR}"
trap 'rm -rf "${RUNTIME_CFG_DIR}"' EXIT

"${PYTHON_BIN}" - \
  "${STAGE1_DATA}" \
  "${STAGE2_DATA}" \
  "${MODEL_LOCAL_DIR}" \
  "${MODEL_REV}" \
  "${STAGE1_MERGED_DIR}" \
  "${STAGE1_OUT}" \
  "${STAGE2_OUT}" \
  "${RUNTIME_CFG_DIR}" <<'PY'
import pathlib
import sys
import yaml

s1_data, s2_data, model_loc, model_rev, s1_merged, s1_out, s2_out, out_dir = sys.argv[1:]
out_path = pathlib.Path(out_dir)

s1_cfg = yaml.safe_load(pathlib.Path("competition/nopegate/configs/stage1_self_distill.yaml").read_text(encoding="utf-8"))
s1_cfg["model_name_or_path"] = model_loc
if pathlib.Path(model_loc).is_dir():
    s1_cfg.pop("model_revision", None)
else:
    s1_cfg["model_revision"] = model_rev
s1_cfg["dataset"] = [s1_data]
s1_cfg["output_dir"] = s1_out
s1_cfg["report_to"] = "none"
(out_path / "stage1_runtime.yaml").write_text(yaml.safe_dump(s1_cfg, sort_keys=False), encoding="utf-8")

s2_cfg = yaml.safe_load(pathlib.Path("competition/nopegate/configs/stage2_offline_grpo.yaml").read_text(encoding="utf-8"))
s2_cfg["model_name_or_path"] = s1_merged
s2_cfg.pop("model_revision", None)
s2_cfg["dataset"] = [s2_data]
s2_cfg["output_dir"] = s2_out
s2_cfg["report_to"] = "none"
(out_path / "stage2_runtime.yaml").write_text(yaml.safe_dump(s2_cfg, sort_keys=False), encoding="utf-8")
PY

resolve_adapter_dir() {
  local root_dir="$1"
  if [[ -f "${root_dir}/adapter_config.json" ]]; then
    printf "%s\n" "${root_dir}"
    return 0
  fi
  local latest_ckpt=""
  latest_ckpt="$("${PYTHON_BIN}" - "${root_dir}" <<'PY'
import pathlib
import re
import sys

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
  if [[ -n "${latest_ckpt}" ]]; then
    printf "%s\n" "${latest_ckpt}"
    return 0
  fi
  echo "ERROR: No adapter_config.json found in ${root_dir} or its checkpoint-* subdirectories" >&2
  return 1
}

if [[ "${SKIP_STAGE1}" != "1" ]]; then
  echo "[nopegate] Step 2/5: Stage-1 Self-Distillation (max_steps=${STAGE1_MAX_STEPS})"
  STAGE1_ARGS=(
    "${RUNTIME_CFG_DIR}/stage1_runtime.yaml"
    "--save_strategy=epoch"
    "--save_total_limit=1"
    "--eval_strategy=no"
    "--report_to=none"
  )
  if [[ "${STAGE1_MAX_STEPS}" != "-1" ]]; then
    STAGE1_ARGS+=("--max_steps=${STAGE1_MAX_STEPS}")
  fi
  "${PYTHON_BIN}" scripts/training/distillation/self_distill.py "${STAGE1_ARGS[@]}"
fi

STAGE1_ADAPTER_PATH="$(resolve_adapter_dir "${STAGE1_OUT}")"
echo "[nopegate] Step 3/5: Merging Stage-1 adapter (${STAGE1_ADAPTER_PATH}) -> ${STAGE1_MERGED_DIR}"
if ! "${PYTHON_BIN}" scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "${STAGE1_ADAPTER_PATH}" \
  --output_dir "${STAGE1_MERGED_DIR}" \
  --base_revision "${MODEL_REV}" \
  --streaming; then
  echo "[nopegate] Streaming merge unavailable; falling back to bf16 AutoModelForImageTextToText merge."
  "${PYTHON_BIN}" - "${MODEL_LOCAL_DIR}" "${STAGE1_ADAPTER_PATH}" "${STAGE1_MERGED_DIR}" <<'PY'
import pathlib
import sys
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_dir, s1_adapter, merged_dir = sys.argv[1:4]
local_only = pathlib.Path(base_dir).is_dir()
tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=local_only)
model = AutoModelForImageTextToText.from_pretrained(
    base_dir, dtype=torch.bfloat16, device_map="auto", local_files_only=local_only
)
model = PeftModel.from_pretrained(model, s1_adapter, local_files_only=True)
merged = model.merge_and_unload()
pathlib.Path(merged_dir).mkdir(parents=True, exist_ok=True)
merged.save_pretrained(merged_dir, safe_serialization=True)
tok.save_pretrained(merged_dir)
PY
fi

if [[ "${SKIP_STAGE2}" != "1" ]]; then
  echo "[nopegate] Step 4/5: Stage-2 Offline GRPO DAPO (max_steps=${STAGE2_MAX_STEPS})"
  STAGE2_ARGS=(
    "${RUNTIME_CFG_DIR}/stage2_runtime.yaml"
    "--save_strategy=epoch"
    "--save_total_limit=1"
    "--eval_strategy=no"
    "--report_to=none"
  )
  if [[ "${STAGE2_MAX_STEPS}" != "-1" ]]; then
    STAGE2_ARGS+=("--max_steps=${STAGE2_MAX_STEPS}")
  fi
  "${PYTHON_BIN}" scripts/training/grpo/offline.py "${STAGE2_ARGS[@]}"
fi

STAGE2_ADAPTER_PATH="$(resolve_adapter_dir "${STAGE2_OUT}")"
echo "[nopegate] Step 5/5: Exact rank-64 PEFT combiner -> ${FINAL_ADAPTER_DIR}"
"${PYTHON_BIN}" -m competition.nopegate.combine_lora_adapters \
  --stage1-dir "${STAGE1_ADAPTER_PATH}" \
  --stage2-dir "${STAGE2_ADAPTER_PATH}" \
  --output-dir "${FINAL_ADAPTER_DIR}" \
  --base-model "${MODEL_ID}"
cp jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja "${FINAL_ADAPTER_DIR}/chat_template.jinja"

echo "[nopegate] Two-stage pipeline complete: ${FINAL_ADAPTER_DIR}"
