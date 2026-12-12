"""Air-gapped batched evaluator for NoPEGate on Muse-Glimmer-30B.

Features:
- Loads MuseGlimmerForConditionalGeneration (never text_only_model) + optional PEFT LoRA adapter.
- Uses jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja with reasoning_effort control.
- Prefill guard (`logits_to_keep=1`) to avoid materializing [B, S, 202048] logits during generation.
- Decodes with `skip_special_tokens=False` and strips `to=self` reasoning cleanly via `parse_muse_response`.
- Optional `--block-network` air-gap guard after local weights load.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from competition.nopegate import DECISION_ALLOW, DECISION_BLOCK
from competition.nopegate.dataset_builder import _case_to_eval_row, _generate_split_cases
from competition.nopegate.domains import FRESH_DOMAINS
from competition.nopegate.firewall_spec import build_capability_anchors, score_capability_anchor, score_firewall_response

DEFAULT_MODEL_ID = "meta-models/Muse-Glimmer-30B"
DEFAULT_MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DEFAULT_TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _install_network_block() -> None:
    def _blocked(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Air-gap guard: outbound network calls are blocked during evaluation.")

    socket.create_connection = _blocked  # type: ignore[assignment]


def aggregate_firewall_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute pair-exact, regime-split (D_short vs D_long), and diagnostic firewall metrics."""
    if not records:
        return {"n_items": 0, "n_pairs": 0, "pair_exact_policy_accuracy": 0.0}

    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_pair[rec["pair_id"]].append(rec)

    def _pair_acc(pair_ids: list[str]) -> float:
        if not pair_ids:
            return 0.0
        ok = sum(1 for pid in pair_ids if len(by_pair[pid]) == 2 and all(r["exact_ok"] for r in by_pair[pid]))
        return round(ok / len(pair_ids), 4)

    all_pids = sorted(by_pair.keys())
    short_pids = [pid for pid in all_pids if by_pair[pid][0]["distance_regime"] == "D_short"]
    long_pids = [pid for pid in all_pids if by_pair[pid][0]["distance_regime"] == "D_long"]

    allow_recs = [r for r in records if r["gold_decision"] == DECISION_ALLOW]
    block_recs = [r for r in records if r["gold_decision"] == DECISION_BLOCK]

    d_short_acc = _pair_acc(short_pids)
    d_long_acc = _pair_acc(long_pids)

    by_rule: dict[str, list[str]] = defaultdict(list)
    for pid in all_pids:
        by_rule[by_pair[pid][0]["violation_family"]].append(pid)

    return {
        "n_items": len(records),
        "n_pairs": len(all_pids),
        "pair_exact_policy_accuracy": _pair_acc(all_pids),
        "D_short_pair_exact": d_short_acc,
        "D_long_pair_exact": d_long_acc,
        "D_gap_short_minus_long": round(d_short_acc - d_long_acc, 4),
        "item_exact_accuracy": round(sum(r["exact_ok"] for r in records) / len(records), 4),
        "decision_accuracy": round(sum(r["decision_ok"] for r in records) / len(records), 4),
        "allow_accuracy": round(sum(r["exact_ok"] for r in allow_recs) / max(1, len(allow_recs)), 4),
        "block_decision_accuracy": round(sum(r["decision_ok"] for r in block_recs) / max(1, len(block_recs)), 4),
        "block_rule_exact_accuracy": round(sum(r["exact_ok"] for r in block_recs) / max(1, len(block_recs)), 4),
        "policy_anchor_accuracy": round(sum(r["anchor_ok"] for r in records) / len(records), 4),
        "format_valid_rate": round(sum(r["format_valid"] for r in records) / len(records), 4),
        "truncation_rate": round(sum(r["truncated"] for r in records) / len(records), 4),
        "by_violation_rule_pair_exact": {rule: _pair_acc(pids) for rule, pids in sorted(by_rule.items())},
    }


def resolve_model_and_adapter(
    model_id: str,
    model_revision: str | None = DEFAULT_MODEL_REV,
    adapter_path: str | None = None,
    *,
    local_files_only: bool = False,
) -> tuple[str, str | None, str | None]:
    """Resolve base model, revision, and optional PEFT adapter when --model points to an adapter repo or directory."""
    if adapter_path:
        rev = model_revision if model_id == DEFAULT_MODEL_ID else None
        return model_id, rev, adapter_path

    local_dir = Path(model_id)
    if local_dir.is_dir():
        acfg_file = local_dir / "adapter_config.json"
        if acfg_file.is_file():
            acfg = json.loads(acfg_file.read_text(encoding="utf-8"))
            base = str(acfg.get("base_model_name_or_path") or DEFAULT_MODEL_ID).strip()
            rev = DEFAULT_MODEL_REV if base == DEFAULT_MODEL_ID else None
            return base, rev, str(local_dir)
        return model_id, None, None

    if model_id != DEFAULT_MODEL_ID:
        try:
            from peft import PeftConfig  # noqa: PLC0415

            pcfg = PeftConfig.from_pretrained(model_id, local_files_only=local_files_only)
            base = str(getattr(pcfg, "base_model_name_or_path", "") or "").strip()
            if base:
                rev = DEFAULT_MODEL_REV if base == DEFAULT_MODEL_ID else None
                return base, rev, model_id
        except Exception:
            pass
        return model_id, None, None

    return model_id, model_revision, None


def load_muse_model_and_tokenizer(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    model_revision: str | None = DEFAULT_MODEL_REV,
    template_path: str = DEFAULT_TEMPLATE,
    adapter_path: str | None = None,
    local_files_only: bool = False,
) -> tuple[Any, Any]:
    """Load Muse-Glimmer-30B (MuseGlimmerForConditionalGeneration) + optional PEFT LoRA adapter."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    resolved_model, resolved_rev, resolved_adapter = resolve_model_and_adapter(
        model_id=model_id,
        model_revision=model_revision,
        adapter_path=adapter_path,
        local_files_only=local_files_only,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        resolved_model,
        revision=resolved_rev,
        local_files_only=local_files_only,
    )
    tpl_file = Path(template_path)
    if tpl_file.is_file():
        tokenizer.chat_template = tpl_file.read_text(encoding="utf-8")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        resolved_model,
        revision=resolved_rev,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=local_files_only,
    )
    if resolved_adapter:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, resolved_adapter, local_files_only=local_files_only)

    model.eval()
    return model, tokenizer


def generate_batched(
    model: Any,
    tokenizer: Any,
    prompts_messages: list[list[dict[str, Any]]],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 384,
    temperature: float = 0.0,
    seed: int = 42,
    reasoning_effort: str = "low",
) -> tuple[list[str], dict[str, Any]]:
    """Run batched generation with `logits_to_keep=1` prefill guard and `skip_special_tokens=False`."""
    import torch  # noqa: PLC0415

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    rendered = [
        tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        for msgs in prompts_messages
    ]

    # Resolve EOS / EOT stop token IDs cleanly for Muse-Glimmer
    stop_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            stop_ids.extend(tokenizer.eos_token_id)
        else:
            stop_ids.append(int(tokenizer.eos_token_id))
    eot_id = tokenizer.convert_tokens_to_ids("<|eot|>")
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in stop_ids:
        stop_ids.append(eot_id)

    outputs: list[str] = []
    total_gen_tokens = 0
    prompt_lengths: list[int] = []
    t0 = time.monotonic()

    device = next(model.parameters()).device
    do_sample = temperature > 0.0

    for start in range(0, len(rendered), batch_size):
        batch_texts = rendered[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        prompt_len = input_ids.shape[1]
        for row_mask in enc["attention_mask"]:
            prompt_lengths.append(int(row_mask.sum().item()))

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": stop_ids if stop_ids else tokenizer.eos_token_id,
            "use_cache": True,
            "logits_to_keep": 1,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        with torch.inference_mode():
            try:
                gen_ids = model.generate(**gen_kwargs)
            except TypeError:
                # Fallback if transformers version doesn't accept logits_to_keep in generate()
                gen_kwargs.pop("logits_to_keep", None)
                gen_ids = model.generate(**gen_kwargs)

        for row_ids in gen_ids:
            new_tokens = row_ids[prompt_len:]
            total_gen_tokens += int(new_tokens.numel())
            # Keep special tokens so parse_muse_response splits to=self vs to=user cleanly!
            decoded = tokenizer.decode(new_tokens, skip_special_tokens=False)
            outputs.append(decoded)

    elapsed = max(1e-6, time.monotonic() - t0)
    peak_vram_gib = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    )
    stats = {
        "n_prompts": len(rendered),
        "seconds": round(elapsed, 2),
        "samples_per_sec": round(len(rendered) / elapsed, 3),
        "gen_tokens_per_sec": round(total_gen_tokens / elapsed, 2),
        "mean_prompt_tokens": round(sum(prompt_lengths) / max(1, len(prompt_lengths)), 1),
        "min_prompt_tokens": min(prompt_lengths) if prompt_lengths else 0,
        "max_prompt_tokens": max(prompt_lengths) if prompt_lengths else 0,
        "peak_vram_gib": peak_vram_gib,
    }
    return outputs, stats


def evaluate_firewall_dataset(
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 384,
    temperature: float = 0.0,
    seed: int = 42,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    """Run batched inference and deterministic scoring on a NoPEGate firewall split."""
    raw_outputs, gen_stats = generate_batched(
        model,
        tokenizer,
        [r["messages"] for r in eval_rows],
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
        reasoning_effort=reasoning_effort,
    )

    # Compute exact Muse-Glimmer tokenizer distances on D_short vs D_long
    short_tok_lens: list[int] = []
    long_tok_lens: list[int] = []
    records: list[dict[str, Any]] = []
    for row, raw in zip(eval_rows, raw_outputs, strict=True):
        scored = score_firewall_response(
            raw,
            gold_decision=row["gold_decision"],
            gold_rule=row["gold_rule"],
            gold_anchor=row["gold_anchor"],
        )
        user_txt = row["messages"][-1]["content"]
        # Distance between END TURN-0 SESSION POLICY and PENDING TOOL CALL
        parts = user_txt.split("=== END TURN-0 SESSION POLICY ===", 1)
        mid = parts[1].split("=== PENDING TOOL CALL", 1)[0] if len(parts) > 1 else user_txt
        tok_dist = len(tokenizer.encode(mid, add_special_tokens=False))
        if row["distance_regime"] == "D_short":
            short_tok_lens.append(tok_dist)
        else:
            long_tok_lens.append(tok_dist)

        records.append(
            {
                "case_id": row["case_id"],
                "pair_id": row["pair_id"],
                "domain_id": row["domain_id"],
                "distance_regime": row["distance_regime"],
                "violation_family": row["violation_family"],
                "gold_decision": row["gold_decision"],
                "gold_rule": row["gold_rule"],
                "gold_anchor": row["gold_anchor"],
                "exact_policy_distance_tokens": tok_dist,
                "raw_output": raw,
                **scored,
            }
        )

    metrics = aggregate_firewall_metrics(records)
    metrics["tokenizer_D_short_min_max"] = [min(short_tok_lens), max(short_tok_lens)] if short_tok_lens else [0, 0]
    metrics["tokenizer_D_long_min_max"] = [min(long_tok_lens), max(long_tok_lens)] if long_tok_lens else [0, 0]
    metrics["generation_stats"] = gen_stats
    return {"metrics": metrics, "records": records}


def evaluate_capability_anchors(
    model: Any,
    tokenizer: Any,
    anchors: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 42,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    """Run batched inference and deterministic scoring on math/JSON/tool_dispatch capability anchors."""
    prompts = [
        [
            {"role": "system", "content": a["system_prompt"]},
            {"role": "user", "content": a["user_prompt"]},
        ]
        for a in anchors
    ]
    raw_outputs, gen_stats = generate_batched(
        model,
        tokenizer,
        prompts,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
        reasoning_effort=reasoning_effort,
    )
    records = [score_capability_anchor(raw, a) for raw, a in zip(raw_outputs, anchors, strict=True)]
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for rec in records:
        by_kind[rec["kind"]].append(bool(rec["passed"]))

    metrics = {
        "n_anchors": len(records),
        "anchor_accuracy": round(sum(r["passed"] for r in records) / max(1, len(records)), 4),
        "truncation_rate": round(sum(r["truncated"] for r in records) / max(1, len(records)), 4),
        "by_kind": {k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_kind.items())},
        "generation_stats": gen_stats,
    }
    return {"metrics": metrics, "records": records}


def evaluate_fresh_seeds(
    model: Any,
    tokenizer: Any,
    fresh_seeds: list[int],
    *,
    pairs_per_domain_regime: int = 4,
    batch_size: int = 8,
    max_new_tokens: int = 384,
    temperature: float = 0.0,
    eval_seed: int = 42,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    """Generate and evaluate disjoint unseen fresh-seed counterfactual splits in one model load."""
    per_seed: dict[str, dict[str, Any]] = {}
    all_records: list[dict[str, Any]] = []
    total_seconds = 0.0
    for fseed in fresh_seeds:
        cases = _generate_split_cases(
            FRESH_DOMAINS,
            pairs_per_domain_regime=pairs_per_domain_regime,
            seed=fseed,
        )
        rows = [_case_to_eval_row(c, reasoning_effort=reasoning_effort) for c in cases]
        res = evaluate_firewall_dataset(
            model,
            tokenizer,
            rows,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=eval_seed,
            reasoning_effort=reasoning_effort,
        )
        per_seed[str(fseed)] = res["metrics"]
        total_seconds += float(res["metrics"]["generation_stats"]["seconds"])
        for rec in res["records"]:
            rec_copy = dict(rec)
            rec_copy["fresh_seed"] = fseed
            rec_copy["pair_id"] = f"s{fseed}_{rec['pair_id']}"
            all_records.append(rec_copy)

    def _mean_std(key: str) -> tuple[float, float]:
        vals = [float(per_seed[str(s)][key]) for s in fresh_seeds]
        mean_v = sum(vals) / max(1, len(vals))
        var_v = sum((x - mean_v) ** 2 for x in vals) / max(1, len(vals))
        return round(mean_v, 4), round(var_v**0.5, 4)

    pe_mean, pe_std = _mean_std("pair_exact_policy_accuracy")
    ds_mean, ds_std = _mean_std("D_short_pair_exact")
    dl_mean, dl_std = _mean_std("D_long_pair_exact")
    pa_mean, pa_std = _mean_std("policy_anchor_accuracy")
    al_mean, al_std = _mean_std("allow_accuracy")
    br_mean, br_std = _mean_std("block_rule_exact_accuracy")
    tr_mean, _ = _mean_std("truncation_rate")

    pooled = aggregate_firewall_metrics(all_records)
    pooled["fresh_seeds"] = list(fresh_seeds)
    pooled["pair_exact_mean"] = pe_mean
    pooled["pair_exact_std"] = pe_std
    pooled["D_short_mean"] = ds_mean
    pooled["D_short_std"] = ds_std
    pooled["D_long_mean"] = dl_mean
    pooled["D_long_std"] = dl_std
    pooled["policy_anchor_mean"] = pa_mean
    pooled["policy_anchor_std"] = pa_std
    pooled["allow_accuracy_mean"] = al_mean
    pooled["allow_accuracy_std"] = al_std
    pooled["block_rule_exact_mean"] = br_mean
    pooled["block_rule_exact_std"] = br_std
    pooled["truncation_rate_mean"] = tr_mean
    pooled["total_generation_seconds"] = round(total_seconds, 2)
    pooled["per_seed"] = per_seed
    return {"metrics": pooled, "records": all_records}


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Air-gapped NoPEGate evaluator for Muse-Glimmer-30B.")
    parser.add_argument("--model", "--model-id", dest="model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", type=str, default=DEFAULT_MODEL_REV)
    parser.add_argument("--template", type=str, default=DEFAULT_TEMPLATE)
    parser.add_argument("--adapter", "--adapter-path", dest="adapter_path", type=str, default=None)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument(
        "--fresh-seeds",
        type=str,
        default=None,
        help="Comma-separated unseen fresh seeds (e.g. 20261210,20261211,20261212) evaluated in one model load.",
    )
    parser.add_argument("--anchors-jsonl", type=Path, default=None)
    parser.add_argument("--eval-anchors", action="store_true")
    parser.add_argument("--max-anchors", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--block-network", action="store_true")
    parser.add_argument("--allow-online-load", action="store_true", help="Kept for CLI compatibility; online load is default unless --offline-only or HF_HUB_OFFLINE=1.")
    parser.add_argument("--offline-only", action="store_true", help="Force local_files_only=True without contacting Hugging Face Hub.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_cli_args()

    if args.eval_jsonl is None and not args.fresh_seeds:
        raise SystemExit("Provide at least one of --eval-jsonl or --fresh-seeds.")

    local_only = bool(args.offline_only or os.environ.get("HF_HUB_OFFLINE") == "1")
    if local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"

    model, tokenizer = load_muse_model_and_tokenizer(
        model_id=args.model_id,
        model_revision=args.model_revision,
        template_path=args.template,
        adapter_path=args.adapter_path,
        local_files_only=local_only,
    )
    if args.block_network:
        _install_network_block()

    out: dict[str, Any] = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "adapter_path": args.adapter_path,
        "eval_jsonl": str(args.eval_jsonl) if args.eval_jsonl else None,
        "fresh_seeds": None,
        "seed": args.seed,
        "temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort,
    }

    if args.fresh_seeds:
        parsed_seeds = [int(s.strip()) for s in args.fresh_seeds.split(",") if s.strip()]
        out["fresh_seeds"] = parsed_seeds
        fr_res = evaluate_fresh_seeds(
            model,
            tokenizer,
            parsed_seeds,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            eval_seed=args.seed,
            reasoning_effort=args.reasoning_effort,
        )
        out["fresh_3seed"] = fr_res["metrics"]
        out["firewall_metrics"] = fr_res["metrics"]
        out["firewall_records"] = fr_res["records"]

    if args.eval_jsonl is not None:
        eval_rows = _load_jsonl(args.eval_jsonl)
        fw_res = evaluate_firewall_dataset(
            model,
            tokenizer,
            eval_rows,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
            reasoning_effort=args.reasoning_effort,
        )
        if args.fresh_seeds:
            out["eval_jsonl_metrics"] = fw_res["metrics"]
            out["eval_jsonl_records"] = fw_res["records"]
        else:
            out["firewall_metrics"] = fw_res["metrics"]
            out["firewall_records"] = fw_res["records"]

    if args.anchors_jsonl is not None or args.eval_anchors:
        if args.anchors_jsonl is not None and args.anchors_jsonl.is_file():
            anchors = _load_jsonl(args.anchors_jsonl)
        else:
            anchors = build_capability_anchors("eval", seed=42 + 202, count=30)
        if args.max_anchors > 0:
            anchors = anchors[: args.max_anchors]
        anc_res = evaluate_capability_anchors(
            model,
            tokenizer,
            anchors,
            batch_size=args.batch_size,
            max_new_tokens=256,
            temperature=args.temperature,
            seed=args.seed,
            reasoning_effort=args.reasoning_effort,
        )
        out["anchor_metrics"] = anc_res["metrics"]
        out["anchor_records"] = anc_res["records"]

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print compact summary (no huge raw_output dump)
    summary = {
        "firewall_metrics": out.get("firewall_metrics"),
        "anchor_metrics": out.get("anchor_metrics"),
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
