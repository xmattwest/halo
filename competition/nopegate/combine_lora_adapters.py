"""Exact rank-stacking combiner for Stage-1 + Stage-2 PEFT LoRA adapters over Muse-Glimmer-30B.

Given Stage-1 LoRA (r1, alpha1) and Stage-2 LoRA (r2, alpha2) trained on top of the merged Stage-1
weights with identical scaling ratio s = alpha1/r1 == alpha2/r2, stacking:
    A_cat = cat([A1, A2], dim=0)  # [r1 + r2, in_dim]
    B_cat = cat([B1, B2], dim=1)  # [out_dim, r1 + r2]
with r = r1 + r2 and lora_alpha = alpha1 + alpha2 reproduces the exact combined delta weight
    s * B_cat @ A_cat == s * B1 @ A1 + s * B2 @ A2
with zero approximation error while keeping the base model untouched.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def combine_stage_adapters(
    stage1_dir: Path,
    stage2_dir: Path,
    output_dir: Path,
    *,
    base_model_name_or_path: str | None = None,
) -> dict[str, int | float | str]:
    """Stack Stage-1 and Stage-2 LoRA adapters into a single exact PEFT adapter."""
    cfg1 = json.loads((stage1_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((stage2_dir / "adapter_config.json").read_text(encoding="utf-8"))

    r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    s1, s2 = a1 / r1, a2 / r2
    if abs(s1 - s2) > 1e-6:
        raise ValueError(f"Mismatched LoRA scaling ratios: stage1={s1} vs stage2={s2}")

    w1 = load_file(str(stage1_dir / "adapter_model.safetensors"))
    w2 = load_file(str(stage2_dir / "adapter_model.safetensors"))

    if set(w1.keys()) != set(w2.keys()):
        raise ValueError("Stage-1 and Stage-2 adapters have mismatched tensor keys.")

    combined: dict[str, torch.Tensor] = {}
    for key in sorted(w1.keys()):
        t1, t2 = w1[key], w2[key]
        if ".lora_A." in key:
            combined[key] = torch.cat([t1, t2], dim=0).contiguous()
        elif ".lora_B." in key:
            combined[key] = torch.cat([t1, t2], dim=1).contiguous()
        else:
            raise ValueError(f"Unexpected non-LoRA key in adapter: {key}")

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(combined, str(output_dir / "adapter_model.safetensors"))

    out_cfg = dict(cfg1)
    out_cfg["r"] = r1 + r2
    out_cfg["lora_alpha"] = int(round(a1 + a2))
    if base_model_name_or_path:
        out_cfg["base_model_name_or_path"] = base_model_name_or_path
    (output_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    # Copy tokenizer / chat template files if present in stage2 or stage1
    for fname in (
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
    ):
        src = stage2_dir / fname if (stage2_dir / fname).is_file() else stage1_dir / fname
        if src.is_file():
            shutil.copy2(src, output_dir / fname)

    return {
        "r_stage1": r1,
        "r_stage2": r2,
        "r_combined": r1 + r2,
        "lora_alpha_combined": out_cfg["lora_alpha"],
        "n_tensors": len(combined),
        "output_dir": str(output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine Stage-1 and Stage-2 LoRA adapters exactly.")
    parser.add_argument("--stage1-dir", type=Path, required=True)
    parser.add_argument("--stage2-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default="meta-models/Muse-Glimmer-30B")
    args = parser.parse_args()

    res = combine_stage_adapters(
        args.stage1_dir,
        args.stage2_dir,
        args.output_dir,
        base_model_name_or_path=args.base_model,
    )
    sys.stdout.write(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
