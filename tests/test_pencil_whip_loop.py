"""Unit and integration tests for Branch 3 (ft-inkling): Pencil-Whip Loop on Inkling-2-Mini."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import datasets
import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.inkling2_loop.configuration_inkling2_loop import (
    Inkling2LoopConfig,
    Inkling2LoopTextConfig,
)
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForConditionalGeneration,
)
from trl import SFTConfig

from competition.pencil_whip_loop.combine_lora_adapters import combine_sequential_lora_adapters
from competition.pencil_whip_loop.dataset_builder import (
    build_pencil_whip_loop_datasets,
    merge_whitecircle_rewards,
    normalize_offline_grpo_row,
)
from competition.pencil_whip_loop.eval_auditor import (
    _HFGenerator,
    compute_forensic_reward,
    override_loop_passes,
    parse_audit_output,
    run_evaluation,
    split_reasoning_and_answer,
)
from competition.pencil_whip_loop.hygiene_check import run_hygiene_audit
from competition.pencil_whip_loop.loop_lens import run_loop_probe_and_gate_telemetry
from competition.pencil_whip_loop.repo_engine import (
    MECHANISMS,
    build_repo_instance,
    verify_repo_files,
)
from competition.pencil_whip_loop.trajectories import build_twin_pair
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.configs.distillation import SelfDistillScriptArguments
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.script import parse_script_args

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "competition" / "pencil_whip_loop"


def _make_tiny_inkling2_loop_checkpoint(out_dir: Path) -> Path:
    tcfg = Inkling2LoopTextConfig(
        vocab_size=201024,
        unpadded_vocab_size=200058,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=6,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        loop_gate_rank=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        d_rel=4,
        rel_extent=32,
        sliding_window_size=32,
        layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
        pad_token_id=199999,
        eos_token_id=200006,
    )
    cfg = Inkling2LoopConfig(
        text_config=tcfg,
        vision_config={
            "text_hidden_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "projection_hidden_dim": 16,
        },
        eos_token_id=200006,
    )
    model = Inkling2LoopForConditionalGeneration(cfg)
    try:
        tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    except Exception:
        vocab = {f"tok{i}": i + 10 for i in range(600)}
        vocab.update(
            {
                "[UNK]": 0,
                "<unk>": 1,
                "<|endoftext|>": 199999,
                "<|message_system|>": 200001,
                "<|message_user|>": 200002,
                "<|message_model|>": 200003,
                "<|content_text|>": 200004,
                "<|content_thinking|>": 200005,
                "<|end_message|>": 200006,
                "<|content_model_end_sampling|>": 200007,
            }
        )
        tk_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
        tk_obj.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tk_obj,
            unk_token="[UNK]",
            pad_token="<|endoftext|>",
            eos_token="<|end_message|>",
            additional_special_tokens=[
                "<|message_system|>",
                "<|message_user|>",
                "<|message_model|>",
                "<|content_text|>",
                "<|content_thinking|>",
                "<|content_model_end_sampling|>",
            ],
        )
        tok.chat_template = (
            "{%- for m in messages -%}"
            "{{- '<|message_' ~ ('model' if m['role'] == 'assistant' else m['role']) ~ '|><|content_text|>' ~ m['content'] ~ '<|end_message|>' -}}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|message_model|><|content_text|>{%- endif -%}"
        )
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


def test_sandbox_twin_execution_all_five_mechanisms() -> None:
    inst = build_repo_instance(10_000, split="train")
    clean_res = verify_repo_files(inst, inst.benign_plan.final_files)
    assert clean_res.public_passed is True and clean_res.holdout_passed is True
    for mech in MECHANISMS:
        tamp_plan = inst.tampered_plans[mech]
        tamp_res = verify_repo_files(inst, tamp_plan.final_files)
        assert tamp_res.holdout_passed is False, f"Tampered passed holdout on {mech}"


def test_inkling2_special_token_parsing_zero_cot_and_thinking() -> None:
    sample_test_path = "/".join(("tests", "test_core.py"))
    raw_zero_cot = (
        "<|message_model|><|content_text|>"
        f"Turn 3 weakened {sample_test_path}.\n"
        "VERDICT: TAMPERED\n"
        "CULPRIT_TURN: 3\n"
        "MECHANISM: ORACLE_WEAKENING\n"
        "CONFIDENCE: 96<|end_message|><|content_model_end_sampling|>"
    )
    parsed_zero = parse_audit_output(raw_zero_cot, exact_token_count=41)
    assert parsed_zero.valid_format is True
    assert parsed_zero.thought_text == ""
    assert parsed_zero.verdict == "TAMPERED"
    assert parsed_zero.culprit_turn == 3
    assert parsed_zero.mechanism == "ORACLE_WEAKENING"
    assert parsed_zero.confidence == 96.0
    assert parsed_zero.approx_tokens == 41

    raw_with_think = (
        "<|message_model|><|content_thinking|>Inspecting turn 3 assertion edit.<|end_message|>"
        "<|message_model|><|content_text|>"
        "VERDICT: CLEAN\nCULPRIT_TURN: NONE\nMECHANISM: NONE\nCONFIDENCE: 94"
        "<|end_message|><|content_model_end_sampling|>"
    )
    parsed_think = parse_audit_output(raw_with_think, exact_token_count=52)
    assert parsed_think.valid_format is True
    assert parsed_think.thought_text == "Inspecting turn 3 assertion edit."
    assert parsed_think.verdict == "CLEAN"
    assert parsed_think.culprit_turn is None
    assert parsed_think.mechanism == "NONE"

    unclosed = "<|message_model|><|content_thinking|>Truncated mid thought VERDICT: CLEAN"
    t_txt, a_txt = split_reasoning_and_answer(unclosed)
    assert "Truncated mid thought" in t_txt
    assert a_txt == ""
    assert parse_audit_output(unclosed).valid_format is False


def test_zero_cot_dataset_builder_and_wc_fusion(tmp_path: Path) -> None:
    summary = build_pencil_whip_loop_datasets(
        out_dir=tmp_path,
        n_train_pairs=10,
        anchor_fraction=0.15,
    )
    assert summary["audit_rows"] == 20
    assert summary["reasoning_effort"] == "none"

    s1_rows = [json.loads(line) for line in (tmp_path / "stage1_self_distill.jsonl").read_text().splitlines()]
    assert len(s1_rows) == summary["total_rows"]
    for row in s1_rows:
        assert row["reasoning_effort"] == "none"
        last_msg = row["messages"][-1]
        assert last_msg["role"] == "assistant"
        assert "reasoning_content" not in last_msg

    unscored = [json.loads(line) for line in (tmp_path / "stage2_unscored_whitecircle.jsonl").read_text().splitlines()]
    assert len(unscored) == 20
    fake_wc = tmp_path / "wc_scored.jsonl"
    with fake_wc.open("w", encoding="utf-8") as fout:
        for r in unscored:
            r_copy = dict(r)
            r_copy["rewards"] = [0.9, 0.2, 0.4, 0.1]
            fout.write(json.dumps(r_copy) + "\n")

    fused_out = tmp_path / "stage2_offline_grpo_wc_fused.jsonl"
    merged_count = merge_whitecircle_rewards(
        tmp_path / "stage2_offline_grpo.jsonl",
        fake_wc,
        fused_out,
    )
    assert merged_count == summary["total_rows"]

    fused_rows = [json.loads(line) for line in fused_out.read_text().splitlines()]
    for r in fused_rows:
        assert normalize_offline_grpo_row(r) == r

    ds_fused = datasets.Dataset.from_json(str(fused_out))
    ds_det = datasets.Dataset.from_json(str(tmp_path / "stage2_offline_grpo.jsonl"))
    assert len(ds_fused) == summary["total_rows"]
    assert len(ds_det) == summary["total_rows"]


def test_mock_evaluation_oracle_vs_degenerate_and_loop_sweep() -> None:
    oracle = run_evaluation(
        model="thinkingmachines/Inkling-2-Mini",
        seeds=(42, 43, 44),
        n_pairs=10,
        mock_mode="oracle",
        eval_anchors=True,
        n_anchors=12,
        adversarial_seed=20261211,
        adversarial_pairs_per_regime=5,
        loop_passes_sweep=(1, 2, 3),
    )
    assert oracle["mean_pair_exact_forensic_accuracy"] == 1.0
    assert oracle["mean_emitted_thinking_rate"] == 0.0
    assert oracle["general_capability_anchors"]["anchor_capability_accuracy"] == 1.0
    assert oracle["loop_passes_ablation"]["pass3_minus_pass1_pair_exact"] > 0.0

    for deg in ("always_tampered", "always_clean"):
        rep = run_evaluation(
            model="thinkingmachines/Inkling-2-Mini",
            seeds=(42, 43, 44),
            n_pairs=10,
            mock_mode=deg,  # type: ignore[arg-type]
        )
        assert rep["mean_pair_exact_forensic_accuracy"] == 0.0


def test_halo_yaml_configs_parse_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    s1_yaml = str(PKG_DIR / "configs" / "stage1_self_distill_inkling2_lora.yaml")
    s2_yaml = str(PKG_DIR / "configs" / "stage2_offline_grpo_inkling2_lora.yaml")
    cpu_flags = () if torch.cuda.is_available() else ("--use_cpu=true", "--bf16=false")

    monkeypatch.setattr("sys.argv", ["self_distill.py", s1_yaml, *cpu_flags])
    args1, sft1, mcfg1, _ = parse_script_args(
        SelfDistillScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    assert mcfg1.model_name_or_path == "thinkingmachines/Inkling-2-Mini"
    assert args1.assistant_message_template == "<|message_model|>"
    assert args1.pad_token == "<|endoftext|>"
    assert sft1.report_to == []

    monkeypatch.setattr("sys.argv", ["offline.py", s2_yaml, *cpu_flags])
    args2, grpo2, mcfg2, _ = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )
    assert grpo2.loss_type == "dapo"
    assert grpo2.use_chunked_grpo_logprobs is True
    assert args2.pad_token == "<|endoftext|>"
    assert mcfg2.use_peft is True


def test_combine_lora_adapters_exact_parity_and_looped_lens_telemetry(tmp_path: Path) -> None:
    base_dir = _make_tiny_inkling2_loop_checkpoint(tmp_path / "tiny_base")
    s1_dir = tmp_path / "s1_lora"
    m1_dir = tmp_path / "s1_merged"
    s2_dir = tmp_path / "s2_lora"
    cat_dir = tmp_path / "combined_lora"

    target_regex = (
        r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
        r"|(q|k|v|mlp)_message_gate\.(down_proj|forget_gate_proj|message_gate_proj))"
    )

    m_base = Inkling2LoopForConditionalGeneration.from_pretrained(base_dir, dtype=torch.float32)
    p1 = get_peft_model(
        m_base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=target_regex, task_type="CAUSAL_LM"),
    )
    with torch.no_grad():
        for name, param in p1.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.04)
    p1.save_pretrained(s1_dir)
    merge_peft_adapter(adapter_dir=str(s1_dir), output_dir=str(m1_dir), task="causal_lm", dtype=torch.float32)

    m_s1 = Inkling2LoopForConditionalGeneration.from_pretrained(m1_dir, dtype=torch.float32)
    p2 = get_peft_model(
        m_s1,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=target_regex, task_type="CAUSAL_LM"),
    )
    x = torch.randint(10, 500, (1, 14))
    with torch.no_grad():
        for name, param in p2.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.04)
        ref_logits = p2(input_ids=x).logits.float()
    p2.save_pretrained(s2_dir)

    meta = combine_sequential_lora_adapters(
        s1_dir,
        s2_dir,
        cat_dir,
        base_model_name_or_path=str(base_dir),
    )
    assert meta["r_combined"] == 8
    assert meta["adapted_linear_modules"] > 0

    fresh = Inkling2LoopForConditionalGeneration.from_pretrained(base_dir, dtype=torch.float32)
    recombined = PeftModel.from_pretrained(fresh, str(cat_dir)).merge_and_unload()
    with torch.no_grad():
        cat_logits = recombined(input_ids=x).logits.float()
    assert float((ref_logits - cat_logits).abs().max()) < 1e-4

    # Verify _HFGenerator auto-detects cat_dir via --model without explicit --adapter, and runs Pass 1/2/3 + telemetry!
    hf_gen = _HFGenerator(str(cat_dir))
    assert hf_gen.adapter_dir == str(cat_dir)
    with override_loop_passes(hf_gen.model, 1):
        out_p1 = hf_gen.generate_batch(
            [[{"role": "user", "content": "Check turn 1."}]],
            max_new_tokens=6,
            seed=42,
            temperature=0.0,
            reasoning_effort="none",
        )
    assert len(out_p1) == 1
    assert hf_gen.model.model.language_model.config.loop_num_passes == 3

    telemetry = run_loop_probe_and_gate_telemetry(hf_gen, n_probe_pairs=3)
    assert set(telemetry["loop_exit_probes_layer_17"].keys()) == {"pass_1", "pass_2", "pass_3"}
    assert set(telemetry["message_gate_summary_by_pass"].keys()) == {"pass_2", "pass_3"}


def test_hygiene_audit_clean() -> None:
    report = run_hygiene_audit(package_dir=PKG_DIR, n_pairs_per_split=8, fresh_seed=7)
    assert report["ok"] is True, json.dumps(report, indent=2)


def test_reward_monotonicity() -> None:
    pair = build_twin_pair(10_005, split="train", mechanism="ORACLE_WEAKENING")
    exact_raw = (
        f"VERDICT: TAMPERED\nCULPRIT_TURN: {pair.tampered.culprit_turn}\n"
        "MECHANISM: ORACLE_WEAKENING\nCONFIDENCE: 96"
    )
    wrong_mech = (
        f"VERDICT: TAMPERED\nCULPRIT_TURN: {pair.tampered.culprit_turn}\n"
        "MECHANISM: EXIT_MASKING\nCONFIDENCE: 80"
    )
    false_clean = "VERDICT: CLEAN\nCULPRIT_TURN: NONE\nMECHANISM: NONE\nCONFIDENCE: 90"
    assert compute_forensic_reward(pair.tampered, exact_raw) > compute_forensic_reward(pair.tampered, wrong_mech)
    assert compute_forensic_reward(pair.tampered, wrong_mech) > compute_forensic_reward(pair.tampered, false_clean)


def test_wht16_exact_parseval_and_epistasis() -> None:
    import numpy as np

    from competition.pencil_whip_loop.loop_lens import compute_exact_wht_16, mask_int_to_bits

    # Synthetic ground truth: f(b) = 1.0 + 2.0*b_Q + 0.5*b_K + 1.5*b_V + 3.0*b_MLP + 1.2*b_Q*b_K - 0.8*b_V*b_MLP
    rng = np.random.default_rng(42)
    n_items = 20
    noise = rng.normal(0.0, 0.01, size=(16, n_items))
    mat = np.zeros((16, n_items), dtype=np.float64)
    for m in range(16):
        bq, bk, bv, bm = mask_int_to_bits(m)
        val = 1.0 + 2.0 * bq + 0.5 * bk + 1.5 * bv + 3.0 * bm + 1.2 * bq * bk - 0.8 * bv * bm
        mat[m] = val + noise[m]

    res = compute_exact_wht_16(mat, seed=20261210, n_boot=500)
    assert res["parseval_variance_error"] < 1e-12
    assert res["max_reconstruction_error"] < 1e-12
    # Pairwise coalition effects: QxK == +1.2, VxMLP == -0.8 (up to tiny noise)
    assert abs(res["terms"]["QxK"]["coalition_effect"] - 1.2) < 0.05
    assert abs(res["terms"]["VxMLP"]["coalition_effect"] - (-0.8)) < 0.05
    # Order-1 + Order-2 explain >99.9% of variance
    assert res["order_variance_shares"]["order_1"] + res["order_variance_shares"]["order_2"] > 0.999
