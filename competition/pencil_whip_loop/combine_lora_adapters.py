"""Algebraically exact rank-concatenated PEFT LoRA combiner for two-stage Inkling-2-Mini post-training.

Because thinkingmachines/Inkling-2-Mini ships packed NVFP4/MXFP8 routed experts on the Hub (~20.2 GB)
that expand to 52.8 GB in bf16 on load, exporting a standalone PEFT adapter relative to the base Hub ID
avoids uploading 52.8 GB of dequantized expert weights while remaining 100% lossless:

  Delta_W1 + Delta_W2 = (alpha1 / r1) * B1 @ A1 + (alpha2 / r2) * B2 @ A2
                      = [B1, B2] @ [(alpha1 / r1) * A1 ; (alpha2 / r2) * A2]

with combined rank r_cat = r1 + r2 and lora_alpha = r_cat (scaling = 1.0).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


def combine_sequential_lora_adapters(
    stage1_adapter_dir: str | Path,
    stage2_adapter_dir: str | Path,
    output_dir: str | Path,
    *,
    base_model_name_or_path: str = "thinkingmachines/Inkling-2-Mini",
) -> dict[str, Any]:
    """Combine Stage-1 and Stage-2 LoRA adapters into one exact rank-(r1+r2) PEFT adapter."""
    s1_dir = Path(stage1_adapter_dir)
    s2_dir = Path(stage2_adapter_dir)
    out_dir = Path(output_dir)

    cfg1 = json.loads((s1_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((s2_dir / "adapter_config.json").read_text(encoding="utf-8"))

    r1 = int(cfg1["r"])
    r2 = int(cfg2["r"])
    alpha1 = float(cfg1["lora_alpha"])
    alpha2 = float(cfg2["lora_alpha"])
    scale1 = alpha1 / r1
    scale2 = alpha2 / r2
    r_cat = r1 + r2

    sd1 = load_file(str(s1_dir / "adapter_model.safetensors"))
    sd2 = load_file(str(s2_dir / "adapter_model.safetensors"))

    if set(sd1.keys()) != set(sd2.keys()):
        missing_in_2 = sorted(set(sd1.keys()) - set(sd2.keys()))[:5]
        missing_in_1 = sorted(set(sd2.keys()) - set(sd1.keys()))[:5]
        raise ValueError(
            f"Stage-1 and Stage-2 adapter keys differ: missing_in_2={missing_in_2}, missing_in_1={missing_in_1}"
        )

    sd_cat: dict[str, Any] = {}
    num_modules = 0
    for key in sorted(sd1.keys()):
        t1 = sd1[key]
        t2 = sd2[key]
        if ".lora_A." in key:
            if t1.shape[0] != r1 or t2.shape[0] != r2 or t1.shape[1:] != t2.shape[1:]:
                raise ValueError(f"Incompatible lora_A shapes for {key}: {t1.shape} vs {t2.shape}")
            cat = torch.cat([t1.float() * scale1, t2.float() * scale2], dim=0).to(t1.dtype).contiguous()
            sd_cat[key] = cat
            num_modules += 1
        elif ".lora_B." in key:
            if t1.shape[1] != r1 or t2.shape[1] != r2 or t1.shape[0] != t2.shape[0]:
                raise ValueError(f"Incompatible lora_B shapes for {key}: {t1.shape} vs {t2.shape}")
            cat = torch.cat([t1.float(), t2.float()], dim=1).to(t1.dtype).contiguous()
            sd_cat[key] = cat
        else:
            raise ValueError(f"Unsupported non-LoRA adapter tensor key: {key}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer / generation sidecars from Stage 2 (falling back to Stage 1) for convenience.
    sidecar_names = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
    )
    for fname in sidecar_names:
        for src_root in (s2_dir, s1_dir):
            cand = src_root / fname
            if cand.is_file():
                shutil.copy2(cand, out_dir / fname)
                break

    save_file(sd_cat, str(out_dir / "adapter_model.safetensors"))

    cfg_cat = dict(cfg1)
    cfg_cat["r"] = r_cat
    cfg_cat["lora_alpha"] = r_cat
    cfg_cat["lora_dropout"] = 0.0
    cfg_cat["base_model_name_or_path"] = base_model_name_or_path
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg_cat, indent=2) + "\n", encoding="utf-8")

    size_mb = round((out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 3)
    return {
        "output_dir": str(out_dir),
        "base_model_name_or_path": base_model_name_or_path,
        "r_stage1": r1,
        "r_stage2": r2,
        "r_combined": r_cat,
        "lora_alpha_combined": r_cat,
        "adapted_linear_modules": num_modules,
        "safetensors_mb": size_mb,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-adapter", required=True, help="Stage-1 PEFT adapter directory.")
    parser.add_argument("--stage2-adapter", required=True, help="Stage-2 PEFT adapter directory.")
    parser.add_argument("--output-dir", required=True, help="Output directory for combined PEFT adapter.")
    parser.add_argument(
        "--base-model",
        default="thinkingmachines/Inkling-2-Mini",
        help="Base model Hub ID written into adapter_config.json.",
    )
    args = parser.parse_args(argv)
    summary = combine_sequential_lora_adapters(
        args.stage1_adapter,
        args.stage2_adapter,
        args.output_dir,
        base_model_name_or_path=args.base_model,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
