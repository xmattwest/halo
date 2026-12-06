"""Exact Stage-2 delta-weight LoRA interpolation for two-stage Nemotron 3.5 Lightning adapters.

Given two two-stage rank-(r_s1 + r_s2) PEFT adapters (e.g., C21 and R2b) that share identical Stage-1 weights
in slots [0:r_s1] and independent Stage-2 LoRA initializations in slots [r_s1:r_s1+r_s2]:

  Delta_W(alpha) = Delta_W_s1 + (1 - alpha) * Delta_W_s2_A + alpha * Delta_W_s2_B

Naively averaging lora_A and lora_B creates spurious cross-terms B_A @ A_B and B_B @ A_A.
Instead, this module provides:
  1. `exact_r96`: Exact Rank-(r_s1 + 2*r_s2) block-stacking (zero cross-terms, zero approximation error).
  2. `svd_r64`: Exact Stage-1 slots [0:r_s1] plus fp32 thin-QR + (2*r_s2)x(2*r_s2) SVD projection of the
     interpolated Stage-2 delta back to rank r_s2, keeping the compact r=64 (~69.8 MB) Hub footprint.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors.torch import load_file, save_file

from competition.pencil_whip_ssm.eval_auditor import DEFAULT_NEMOTRON_MODEL

InterpMode = Literal["exact_r96", "svd_r64"]


def _project_stage2_thin_qr_svd(
    b_stack_f32: torch.Tensor,
    a_stack_f32: torch.Tensor,
    target_rank: int,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Exact thin-QR + SVD rank reduction of B_stack @ A_stack to `target_rank` in fp32.

    Returns (B_proj, A_proj, energy_retained, max_discarded_sv).
    """
    # B_stack: [d_out, 2*r2], A_stack: [2*r2, d_in]
    q_b, r_b = torch.linalg.qr(b_stack_f32, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_stack_f32.T, mode="reduced")
    core = r_b @ r_a.T  # [2*r2, 2*r2]
    u, s, vh = torch.linalg.svd(core, full_matrices=False)

    total_energy = float((s * s).sum().item())
    kept_energy = float((s[:target_rank] * s[:target_rank]).sum().item())
    energy_retained = kept_energy / total_energy if total_energy > 0.0 else 1.0
    max_discarded_sv = float(s[target_rank].item()) if s.numel() > target_rank else 0.0

    sqrt_s = s[:target_rank].clamp_min(0.0).sqrt()
    b_proj = q_b @ (u[:, :target_rank] * sqrt_s.unsqueeze(0))
    a_proj = (sqrt_s.unsqueeze(1) * vh[:target_rank, :]) @ q_a.T
    return b_proj, a_proj, energy_retained, max_discarded_sv


def interpolate_stage2_lora_adapters(
    adapter_a_dir: str | Path,
    adapter_b_dir: str | Path,
    output_dir: str | Path,
    *,
    alpha: float,
    mode: InterpMode = "exact_r96",
    r_stage1: int = 32,
    base_model_name_or_path: str = DEFAULT_NEMOTRON_MODEL,
    save_dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Interpolate Stage-2 deltas between adapter A (weight 1-alpha) and adapter B (weight alpha)."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")

    dir_a = Path(adapter_a_dir)
    dir_b = Path(adapter_b_dir)
    out_dir = Path(output_dir)

    cfg_a = json.loads((dir_a / "adapter_config.json").read_text(encoding="utf-8"))
    cfg_b = json.loads((dir_b / "adapter_config.json").read_text(encoding="utf-8"))

    r_a = int(cfg_a["r"])
    r_b = int(cfg_b["r"])
    if r_a != r_b or r_a <= r_stage1:
        raise ValueError(f"Incompatible ranks: r_a={r_a}, r_b={r_b}, r_stage1={r_stage1}")
    r_stage2 = r_a - r_stage1

    scale_a = float(cfg_a["lora_alpha"]) / r_a
    scale_b = float(cfg_b["lora_alpha"]) / r_b

    target_dtype = torch.bfloat16 if save_dtype == "bfloat16" else torch.float32

    sd_a = load_file(str(dir_a / "adapter_model.safetensors"))
    sd_b = load_file(str(dir_b / "adapter_model.safetensors"))
    if set(sd_a.keys()) != set(sd_b.keys()):
        raise ValueError("Adapter A and Adapter B safetensors keys differ")

    module_prefixes: list[str] = []
    for k in sorted(sd_a.keys()):
        if k.endswith(".lora_A.weight"):
            module_prefixes.append(k[: -len(".lora_A.weight")])
        elif not k.endswith(".lora_B.weight"):
            raise ValueError(f"Unsupported non-LoRA tensor key: {k}")

    sd_out: dict[str, torch.Tensor] = {}
    svd_energies: list[float] = []
    svd_max_discarded_sv = 0.0

    for prefix in module_prefixes:
        k_a = f"{prefix}.lora_A.weight"
        k_b = f"{prefix}.lora_B.weight"

        ta_a = sd_a[k_a]
        ta_b = sd_b[k_a]
        tb_a = sd_a[k_b]
        tb_b = sd_b[k_b]

        if ta_a.shape != ta_b.shape or tb_a.shape != tb_b.shape:
            raise ValueError(f"Shape mismatch on {prefix}")
        if not torch.equal(ta_a[:r_stage1], ta_b[:r_stage1]):
            raise ValueError(f"Stage-1 lora_A slots 0:{r_stage1} differ on {prefix}!")
        if not torch.equal(tb_a[:, :r_stage1], tb_b[:, :r_stage1]):
            raise ValueError(f"Stage-1 lora_B slots 0:{r_stage1} differ on {prefix}!")

        a_s1 = ta_a[:r_stage1].float() * scale_a
        b_s1 = tb_a[:, :r_stage1].float()

        a_s2_a = ta_a[r_stage1:].float() * scale_a
        b_s2_a = tb_a[:, r_stage1:].float()

        a_s2_b = ta_b[r_stage1:].float() * scale_b
        b_s2_b = tb_b[:, r_stage1:].float()

        b_s2_stack = torch.cat([(1.0 - alpha) * b_s2_a, alpha * b_s2_b], dim=1)
        a_s2_stack = torch.cat([a_s2_a, a_s2_b], dim=0)

        if mode == "exact_r96":
            a_out = torch.cat([a_s1, a_s2_stack], dim=0)
            b_out = torch.cat([b_s1, b_s2_stack], dim=1)
        elif mode == "svd_r64":
            b_s2_proj, a_s2_proj, energy_ret, max_disc = _project_stage2_thin_qr_svd(
                b_s2_stack, a_s2_stack, target_rank=r_stage2
            )
            svd_energies.append(energy_ret)
            svd_max_discarded_sv = max(svd_max_discarded_sv, max_disc)
            a_out = torch.cat([a_s1, a_s2_proj], dim=0)
            b_out = torch.cat([b_s1, b_s2_proj], dim=1)
        else:
            raise ValueError(f"Unknown interpolation mode: {mode}")

        sd_out[k_a] = a_out.to(target_dtype).contiguous()
        sd_out[k_b] = b_out.to(target_dtype).contiguous()

    r_out = r_stage1 + (2 * r_stage2 if mode == "exact_r96" else r_stage2)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sidecar_names = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
    )
    for fname in sidecar_names:
        for src_root in (dir_a, dir_b):
            cand = src_root / fname
            if cand.is_file():
                shutil.copy2(cand, out_dir / fname)
                break

    save_file(sd_out, str(out_dir / "adapter_model.safetensors"))

    cfg_out = dict(cfg_a)
    cfg_out["r"] = r_out
    cfg_out["lora_alpha"] = r_out
    cfg_out["lora_dropout"] = 0.0
    cfg_out["base_model_name_or_path"] = base_model_name_or_path
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")

    size_mb = round((out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 3)
    summary: dict[str, Any] = {
        "output_dir": str(out_dir),
        "base_model_name_or_path": base_model_name_or_path,
        "alpha": float(alpha),
        "mode": mode,
        "r_stage1": r_stage1,
        "r_stage2_each": r_stage2,
        "r_out": r_out,
        "lora_alpha_out": r_out,
        "save_dtype": save_dtype,
        "adapted_linear_modules": len(module_prefixes),
        "stage1_equal_verified": True,
        "safetensors_mb": size_mb,
    }
    if svd_energies:
        summary["svd_min_energy_retained"] = round(min(svd_energies), 6)
        summary["svd_mean_energy_retained"] = round(sum(svd_energies) / len(svd_energies), 6)
        summary["svd_max_discarded_sv"] = round(svd_max_discarded_sv, 6)
        if math.isnan(summary["svd_min_energy_retained"]):
            raise RuntimeError("NaN encountered in SVD projection")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-a", required=True, help="Base Stage-2 adapter (weight 1 - alpha, e.g. C21).")
    parser.add_argument("--adapter-b", required=True, help="Target Stage-2 adapter (weight alpha, e.g. R2b).")
    parser.add_argument("--output-dir", required=True, help="Output directory for interpolated PEFT adapter.")
    parser.add_argument("--alpha", type=float, required=True, help="Interpolation weight in [0.0, 1.0].")
    parser.add_argument("--mode", choices=("exact_r96", "svd_r64"), default="exact_r96")
    parser.add_argument("--r-stage1", type=int, default=32)
    parser.add_argument("--base-model", default=DEFAULT_NEMOTRON_MODEL)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args(argv)
    summary = interpolate_stage2_lora_adapters(
        args.adapter_a,
        args.adapter_b,
        args.output_dir,
        alpha=args.alpha,
        mode=args.mode,
        r_stage1=args.r_stage1,
        base_model_name_or_path=args.base_model,
        save_dtype=args.dtype,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
