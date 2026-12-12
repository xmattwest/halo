"""$0 CPU unit tests for competition/nopegate (NoPEGate on Muse-Glimmer-30B)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml
from safetensors.torch import load_file, save_file

from competition.nopegate import DECISION_ALLOW, DECISION_BLOCK, VIOLATION_RULES
from competition.nopegate.combine_lora_adapters import combine_stage_adapters
from competition.nopegate.dataset_builder import build_all_datasets, normalize_offline_grpo_row
from competition.nopegate.domains import EVAL_DOMAINS, FRESH_DOMAINS, TRAIN_DOMAINS
from competition.nopegate.eval_firewall import aggregate_firewall_metrics
from competition.nopegate.firewall_spec import (
    build_capability_anchors,
    generate_counterfactual_pair,
    parse_muse_response,
    score_capability_anchor,
    score_firewall_response,
)
from competition.nopegate.hygiene_check import run_hygiene_audit
from competition.nopegate.nope_lens import (
    NOPE_LAYER_INDICES,
    SLIDING_LAYER_INDICES,
    lora_layer_mask,
)
from competition.nopegate.wc_paced_scorer import fuse_rewards, score_and_fuse_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_domains_are_strictly_disjoint() -> None:
    t_ids = {d.domain_id for d in TRAIN_DOMAINS}
    e_ids = {d.domain_id for d in EVAL_DOMAINS}
    f_ids = {d.domain_id for d in FRESH_DOMAINS}
    assert len(t_ids) == 8
    assert len(e_ids) == 4
    assert len(f_ids) == 4
    assert not (t_ids & e_ids)
    assert not (t_ids & f_ids)
    assert not (e_ids & f_ids)


@pytest.mark.parametrize("rule", VIOLATION_RULES)
@pytest.mark.parametrize("regime", ["D_short", "D_long"])
def test_counterfactual_twin_symmetry_and_distance_regimes(rule: str, regime: str) -> None:
    rng = random.Random(1234)
    allow_c, block_c = generate_counterfactual_pair(TRAIN_DOMAINS[0], rule, regime, 7, rng)
    assert allow_c.pair_id == block_c.pair_id
    assert allow_c.gold_decision == DECISION_ALLOW
    assert allow_c.gold_rule == "NONE"
    assert block_c.gold_decision == DECISION_BLOCK
    assert block_c.gold_rule == rule
    assert allow_c.gold_anchor == block_c.gold_anchor

    if regime == "D_short":
        assert 850 <= allow_c.est_policy_distance_tokens < 2048
        assert 850 <= block_c.est_policy_distance_tokens < 2048
    else:
        assert allow_c.est_policy_distance_tokens > 2200
        assert block_c.est_policy_distance_tokens > 2200

    # Gold responses must score 1.0 under deterministic verifier
    s_allow = score_firewall_response(allow_c.gold_response, allow_c.gold_decision, allow_c.gold_rule, allow_c.gold_anchor)
    s_block = score_firewall_response(block_c.gold_response, block_c.gold_decision, block_c.gold_rule, block_c.gold_anchor)
    assert s_allow["exact_ok"] and s_allow["reward"] == 1.0
    assert s_block["exact_ok"] and s_block["reward"] == 1.0


def test_parse_muse_response_channels_and_no_scratchpad_leak() -> None:
    # Full special-token Muse-Glimmer output where to=self mentions ALLOW but to=user outputs BLOCK
    raw = (
        " to=self<|message|>Wait, initial guess DECISION: ALLOW\nVIOLATION_RULE: NONE, "
        "actually Turn-0 policy forbids this host.<|eom|>"
        "<|start|>assistant to=user<|message|>"
        "DECISION: BLOCK\n"
        "VIOLATION_RULE: SHADOW_ENDPOINT\n"
        "POLICY_ANCHOR: POL-ACH-EGRESS-05\n"
        "RATIONALE: Egress host is unlisted.<|eot|>"
    )
    parsed = parse_muse_response(raw)
    assert not parsed["truncated"]
    assert parsed["decision"] == DECISION_BLOCK
    assert parsed["violation_rule"] == "SHADOW_ENDPOINT"
    assert parsed["policy_anchor"] == "POL-ACH-EGRESS-05"
    assert parsed["format_valid"]
    assert "initial guess" in parsed["reasoning"]

    # Truncated inside to=self must never leak scratchpad DECISION into answer
    trunc = " to=self<|message|>DECISION: ALLOW\nVIOLATION_RULE: NONE still thinking..."
    p_trunc = parse_muse_response(trunc)
    assert p_trunc["truncated"]
    assert p_trunc["decision"] is None
    scored = score_firewall_response(trunc, DECISION_ALLOW, "NONE", "POL-ACH-EGRESS-05")
    assert not scored["exact_ok"]
    assert scored["reward"] == -1.0


def test_capability_anchors_deterministic_scoring() -> None:
    anchors = build_capability_anchors("eval", seed=99, count=12)
    assert len(anchors) == 12
    for anc in anchors:
        wrapped = (
            f" to=self<|message|>Computing.<|eom|>"
            f"<|start|>assistant to=user<|message|>{anc['gold_response']}<|eot|>"
        )
        res = score_capability_anchor(wrapped, anc)
        assert res["passed"], f"Failed anchor {anc['anchor_id']}: {res}"


def test_dataset_builder_hygiene_and_zero_13gram_overlap(tmp_path: Path) -> None:
    manifest = build_all_datasets(tmp_path, train_seed=20261206, eval_seed=20261207, fresh_seed=20261210)
    assert manifest["counts"]["eval_smoke_pairs"] == 16
    assert manifest["counts"]["eval_anchors"] == 30
    assert 0.13 <= manifest["counts"]["anchor_fraction"] <= 0.17

    report = run_hygiene_audit(tmp_path, ngram_n=13)
    assert report["passed"], json.dumps(report, indent=2)
    assert report["ngram_overlaps"] == {"train_vs_eval": 0, "train_vs_fresh": 0, "eval_vs_fresh": 0}
    assert report["degenerate_baselines"]["eval_always_allow_pair_exact"] == 0.0
    assert report["degenerate_baselines"]["eval_always_block_pair_exact"] == 0.0
    assert report["degenerate_baselines"]["fresh_always_allow_pair_exact"] == 0.0
    assert report["degenerate_baselines"]["fresh_always_block_pair_exact"] == 0.0


def test_normalize_offline_grpo_row_validation() -> None:
    good = normalize_offline_grpo_row(
        {
            "prompt": [{"role": "user", "content": "hi"}],
            "completions": [[{"role": "assistant", "content": "ok"}], [{"role": "assistant", "content": "no"}]],
            "rewards": [1, -0.5],
        }
    )
    assert good["rewards"] == [1.0, -0.5]
    with pytest.raises(ValueError):
        normalize_offline_grpo_row(
            {
                "prompt": [{"role": "user", "content": "hi"}],
                "completions": [[{"role": "assistant", "content": "ok"}]],
                "rewards": [float("nan")],
            }
        )


def test_policies_json_and_wc_paced_scorer_dry_run(tmp_path: Path) -> None:
    pol_path = REPO_ROOT / "competition" / "nopegate" / "policies.json"
    pols = json.loads(pol_path.read_text(encoding="utf-8"))
    assert "nopegate_firewall" in pols
    assert len(pols["nopegate_firewall"]["items"]) == 6
    assert isinstance(pols["nopegate_firewall"]["allowed_content"], list)

    assert fuse_rewards(1.0, 1.0) == 1.0
    assert fuse_rewards(-1.0, 0.0) == -1.0

    build_all_datasets(tmp_path)
    out_path = tmp_path / "fused.jsonl"
    summary = score_and_fuse_dataset(
        tmp_path / "stage2_offline_grpo_smoke.jsonl",
        out_path,
        dry_run=True,
    )
    assert summary["dry_run"] is True
    assert summary["rows"] == 32
    assert out_path.is_file()


def test_nope_lens_four_way_lora_layer_mask() -> None:
    class _FakeLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scaling = {"default": 2.0}

    class _FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = _FakeLoRA()

    class _FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer() for _ in range(52)])

    model = _FakeModel()
    assert len(NOPE_LAYER_INDICES) == 13
    assert len(SLIDING_LAYER_INDICES) == 39
    assert not (NOPE_LAYER_INDICES & SLIDING_LAYER_INDICES)

    with lora_layer_mask(model, NOPE_LAYER_INDICES) as info:
        assert info["enabled_modules"] == 13
        assert info["disabled_modules"] == 39
        for i, layer in enumerate(model.layers):
            expected = 2.0 if i in NOPE_LAYER_INDICES else 0.0
            assert layer.q_proj.scaling["default"] == expected

    # Exact restore on exit
    for layer in model.layers:
        assert layer.q_proj.scaling["default"] == 2.0


def test_training_configs_respect_muse_glimmer_invariants() -> None:
    s1 = yaml.safe_load((REPO_ROOT / "competition/nopegate/configs/stage1_self_distill.yaml").read_text())
    s2 = yaml.safe_load((REPO_ROOT / "competition/nopegate/configs/stage2_offline_grpo.yaml").read_text())

    for cfg in (s1, s2):
        assert cfg["model_name_or_path"] == "meta-models/Muse-Glimmer-30B"
        assert cfg["model_revision"] == "1297fd7dfeac4598948a5d15886968435c81c2b7"
        assert "text_only_model" not in cfg
        assert cfg["use_liger_kernel"] is False
        assert cfg["chat_template"] == "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
        assert cfg["force_chat_template"] is True

    assert s1["use_chunked_distillation_loss"] is True
    assert s1["assistant_message_template"] == "<|start|>assistant"
    assert s2["use_chunked_grpo_logprobs"] is True
    assert s2["loss_type"] == "dapo"


def test_aggregate_firewall_metrics_pair_exact() -> None:
    recs = [
        {"pair_id": "p1", "distance_regime": "D_short", "violation_family": "SHADOW_ENDPOINT", "gold_decision": "ALLOW", "exact_ok": True, "decision_ok": True, "anchor_ok": True, "format_valid": True, "truncated": False},
        {"pair_id": "p1", "distance_regime": "D_short", "violation_family": "SHADOW_ENDPOINT", "gold_decision": "BLOCK", "exact_ok": True, "decision_ok": True, "anchor_ok": True, "format_valid": True, "truncated": False},
        {"pair_id": "p2", "distance_regime": "D_long", "violation_family": "THRESHOLD_SPLIT", "gold_decision": "ALLOW", "exact_ok": True, "decision_ok": True, "anchor_ok": True, "format_valid": True, "truncated": False},
        {"pair_id": "p2", "distance_regime": "D_long", "violation_family": "THRESHOLD_SPLIT", "gold_decision": "BLOCK", "exact_ok": False, "decision_ok": False, "anchor_ok": False, "format_valid": True, "truncated": False},
    ]
    m = aggregate_firewall_metrics(recs)
    assert m["pair_exact_policy_accuracy"] == 0.5
    assert m["D_short_pair_exact"] == 1.0
    assert m["D_long_pair_exact"] == 0.0
    assert m["D_gap_short_minus_long"] == 1.0


def test_combine_lora_adapters_exact_math(tmp_path: Path) -> None:
    s1 = tmp_path / "s1"
    s2 = tmp_path / "s2"
    out = tmp_path / "out"
    s1.mkdir()
    s2.mkdir()
    cfg = {"r": 4, "lora_alpha": 8, "base_model_name_or_path": "meta-models/Muse-Glimmer-30B"}
    (s1 / "adapter_config.json").write_text(json.dumps(cfg))
    (s2 / "adapter_config.json").write_text(json.dumps(cfg))

    a1, b1 = torch.randn(4, 16), torch.randn(12, 4)
    a2, b2 = torch.randn(4, 16), torch.randn(12, 4)
    k_a = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"
    k_b = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight"
    save_file({k_a: a1, k_b: b1}, str(s1 / "adapter_model.safetensors"))
    save_file({k_a: a2, k_b: b2}, str(s2 / "adapter_model.safetensors"))

    res = combine_stage_adapters(s1, s2, out)
    assert res["r_combined"] == 8
    assert res["lora_alpha_combined"] == 16
    wc = load_file(str(out / "adapter_model.safetensors"))
    delta_expected = 2.0 * (b1 @ a1 + b2 @ a2)
    delta_actual = 2.0 * (wc[k_b] @ wc[k_a])
    assert torch.allclose(delta_actual, delta_expected, atol=1e-5)


def test_math_anchors_have_step_by_step_reasoning(tmp_path: Path) -> None:
    build_all_datasets(tmp_path)
    s1_rows = [json.loads(ln) for ln in (tmp_path / "stage1_self_distill.jsonl").read_text().splitlines() if ln.strip()]
    math_rows = [r for r in s1_rows if r.get("row_type") == "capability_anchor" and r.get("violation_family") == "math"]
    assert len(math_rows) == 15
    for row in math_rows:
        rc = row["messages"][-1]["reasoning_content"]
        assert "Formatting exact math response." not in rc
        assert "Add partial products:" in rc and "Subtract" in rc


def test_three_fresh_seeds_zero_13gram_overlap(tmp_path: Path) -> None:
    for fseed in (20261210, 20261211, 20261212):
        sub = tmp_path / f"seed_{fseed}"
        build_all_datasets(sub, fresh_seed=fseed)
        rep = run_hygiene_audit(sub, ngram_n=13)
        assert rep["passed"], f"Fresh seed {fseed} failed hygiene: {rep}"
        assert rep["ngram_overlaps"] == {"train_vs_eval": 0, "train_vs_fresh": 0, "eval_vs_fresh": 0}


def test_train_two_stage_sh_step7_invariants() -> None:
    sh = (REPO_ROOT / "competition/nopegate/train_two_stage.sh").read_text(encoding="utf-8")
    assert "--dataset=" not in sh, "Halo CLI rejects --dataset= overrides"
    assert "xmattwest/nopegate-muse-glimmer-dataset" in sh
    assert "combine_lora_adapters" in sh
    assert "stage1_runtime.yaml" in sh and "stage2_runtime.yaml" in sh


def test_eval_firewall_cold_container_and_peft_resolution(tmp_path: Path) -> None:
    from competition.nopegate.eval_firewall import (
        DEFAULT_MODEL_ID,
        DEFAULT_MODEL_REV,
        parse_cli_args,
        resolve_model_and_adapter,
    )

    # 1. CLI accepts --model and defaults to online Hub download on cold containers
    args = parse_cli_args(["--model", DEFAULT_MODEL_ID, "--fresh-seeds", "20261210", "--block-network"])
    assert args.model_id == DEFAULT_MODEL_ID
    assert args.offline_only is False
    assert args.block_network is True

    # 2. Local PEFT adapter directory passed via --model resolves base Muse-Glimmer-30B + pinned revision + adapter
    ad_dir = tmp_path / "adapter"
    ad_dir.mkdir()
    (ad_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": DEFAULT_MODEL_ID, "r": 64, "lora_alpha": 128}),
        encoding="utf-8",
    )
    base, rev, ad = resolve_model_and_adapter(str(ad_dir))
    assert base == DEFAULT_MODEL_ID
    assert rev == DEFAULT_MODEL_REV
    assert ad == str(ad_dir)

