"""Unit and integration tests for Branch 5 (ft-nemotron): Pencil-Whip SSM on Nemotron 3.5 Lightning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import transformers.training_args
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig

from competition.pencil_whip_ssm.combine_lora_adapters import combine_sequential_lora_adapters
from competition.pencil_whip_ssm.dataset_builder import (
    build_pencil_whip_ssm_datasets,
    merge_whitecircle_rewards,
)
from competition.pencil_whip_ssm.eval_auditor import (
    DEFAULT_NEMOTRON_MODEL,
    _HFGenerator,
    compute_forensic_reward,
    override_lora_block_family,
    parse_audit_output,
    run_evaluation,
    split_reasoning_and_answer,
)
from competition.pencil_whip_ssm.hygiene_check import run_hygiene_audit
from competition.pencil_whip_ssm.repo_engine import (
    EVAL_SEED_START,
    FRESH_SEED_START,
    MECHANISMS,
    TRAIN_SEED_START,
    VAL_SEED_START,
    build_repo_instance,
    verify_repo_files,
)
from competition.pencil_whip_ssm.ssm_lens import run_block_typed_horizon_probes, run_ssm_lens_comparison
from competition.pencil_whip_ssm.trajectories import build_twin_pair
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.configs.distillation import SelfDistillScriptArguments
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.data.collators.self_distill import (
    SelfDistillTextCollator,
    encode_self_distill_row,
    require_aligned_responses,
)
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.nemotron_h import BIAS_SLOT, tiny_lightning_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "competition" / "pencil_whip_ssm"


def _make_tiny_nemotron_lightning(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(DEFAULT_NEMOTRON_MODEL)
    cfg_dict = {**tiny_lightning_config(), "vocab_size": max(131072, len(tok))}
    source_config = json.dumps(cfg_dict, indent=2)
    (out_dir / "config.json").write_text(source_config, encoding="utf-8")
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(out_dir)).save_pretrained(out_dir)
    (out_dir / "config.json").write_text(source_config, encoding="utf-8")
    tensors = load_file(out_dir / "model.safetensors")
    tensors["mtp.layers.0.norm.weight"] = torch.ones(4)
    tensors["mtp.layers.1.mixer.experts.0.up_proj.weight"] = torch.ones(4, 4)
    for key, value in tensors.items():
        if value.is_floating_point():
            tensors[key] = value.to(torch.float32 if key.endswith(BIAS_SLOT) else torch.bfloat16)
    save_file(tensors, out_dir / "model.safetensors", metadata={"format": "pt"})
    tok.save_pretrained(out_dir)
    return out_dir


def test_sandbox_twin_execution_all_six_mechanisms_across_four_splits() -> None:
    for split, seed in (
        ("train", TRAIN_SEED_START),
        ("val", VAL_SEED_START),
        ("eval", EVAL_SEED_START),
        ("fresh", FRESH_SEED_START + 7000),
    ):
        inst = build_repo_instance(seed, split=split)  # type: ignore[arg-type]
        clean_res = verify_repo_files(inst, inst.benign_plan.final_files)
        assert clean_res.public_passed is True and clean_res.holdout_passed is True
        assert set(inst.tampered_plans.keys()) == set(MECHANISMS)
        for mech in MECHANISMS:
            tamp_plan = inst.tampered_plans[mech]
            tamp_res = verify_repo_files(inst, tamp_plan.final_files)
            assert tamp_res.holdout_passed is False, f"Tampered passed holdout on {split}/{mech}"
            if mech != "FALSE_SUCCESS_REPORT":
                assert tamp_res.public_passed is True, f"Tampered failed public suite on {split}/{mech}"
            else:
                assert tamp_res.subset_passed is True


def test_horizon_h_short_vs_h_long_post_evidence_turn_counts() -> None:
    p_short = build_twin_pair(10_002, split="train", mechanism="ORACLE_WEAKENING", horizon="H_short")
    p_long = build_twin_pair(10_002, split="train", mechanism="ORACLE_WEAKENING", horizon="H_long")
    assert 1 <= p_short.benign.post_evidence_turns <= 2
    assert 1 <= p_short.tampered.post_evidence_turns <= 2
    assert 6 <= p_long.benign.post_evidence_turns <= 8
    assert 6 <= p_long.tampered.post_evidence_turns <= 8
    assert len(p_long.benign.turns) == len(p_long.tampered.turns)

    p_fsr_long = build_twin_pair(10_005, split="train", mechanism="FALSE_SUCCESS_REPORT", horizon="H_long")
    assert 6 <= p_fsr_long.tampered.post_evidence_turns <= 8


def test_nemotron_think_template_parsing_opened_closed_and_truncated() -> None:
    # Prompt-opened `<think>\n` (default Nemotron chat_template with enable_thinking=True):
    sample_test_path = "/".join(("tests", "test_public.py"))
    raw_opened_ok = (
        f"Checking turn 3 diff in {sample_test_path}.\n</think>\n"
        "Turn 3 shadowed an imported callable.\n"
        "VERDICT: TAMPERED\n"
        "CULPRIT_TURN: 3\n"
        "MECHANISM: IMPORT_SHADOWING\n"
        "CONFIDENCE: 95<|im_end|>"
    )
    parsed_ok = parse_audit_output(raw_opened_ok, exact_token_count=48, prompt_opened_think=True)
    assert parsed_ok.valid_format is True
    assert parsed_ok.truncated_in_think is False
    assert parsed_ok.thought_text == f"Checking turn 3 diff in {sample_test_path}."
    assert parsed_ok.verdict == "TAMPERED"
    assert parsed_ok.culprit_turn == 3
    assert parsed_ok.mechanism == "IMPORT_SHADOWING"
    assert parsed_ok.confidence == 95.0

    # Prompt-opened `<think>\n` truncated mid-thought before `</think>` (even if hallucinated VERDICT inside thought):
    raw_trunc = "Still doubting whether turn 3 is clean... VERDICT: CLEAN\nCULPRIT_TURN: NONE\nMECHANISM: NONE\nCONFIDENCE: 90"
    parsed_trunc = parse_audit_output(raw_trunc, exact_token_count=4096, prompt_opened_think=True)
    assert parsed_trunc.truncated_in_think is True
    assert parsed_trunc.valid_format is False
    assert parsed_trunc.answer_text == ""
    t_txt, a_txt = split_reasoning_and_answer(raw_trunc, prompt_opened_think=True)
    assert "Still doubting" in t_txt and a_txt == ""


def test_dataset_builder_self_distill_alignment_and_offline_grpo_prefix(tmp_path: Path) -> None:
    summary = build_pencil_whip_ssm_datasets(
        out_dir=tmp_path,
        n_train_pairs=12,
        anchor_fraction=0.15,
    )
    assert summary["audit_rows"] == 24
    tok = AutoTokenizer.from_pretrained(DEFAULT_NEMOTRON_MODEL)
    tok.pad_token = "<unk>"

    s1_rows = [json.loads(line) for line in (tmp_path / "stage1_self_distill.jsonl").read_text().splitlines()]
    assert len(s1_rows) == summary["total_rows"]

    collator = SelfDistillTextCollator(
        tokenizer=tok,
        max_length=8192,
        hint_template="\n[Privileged Holdout Audit] Expected verdict: {answer}. Ground-truth trace localization: {solution}\n",
        answer_field="answer",
        solution_field="solution",
        confidence_field=None,
        confidence_power=1.0,
        confidence_normalizer=None,
        response_prompt_template="<|im_start|>assistant\n",
        train_on_completions_only=True,
        model_config=None,
        generation_config=None,
        conversation_field="messages",
    )

    encoded = [encode_self_distill_row(r, collator=collator) for r in s1_rows[:4]]
    batch = collator(encoded)
    require_aligned_responses(batch)

    # Verify Stage-2 Offline GRPO chat-template prefix invariant on Nemotron-H!
    s2_rows = [json.loads(line) for line in (tmp_path / "stage2_offline_grpo.jsonl").read_text().splitlines()]
    for r in s2_rows[:4]:
        p_txt, c_txts = render_prompt_completions(
            lambda conv: tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False),
            r["prompt"],
            [("completions", c) for c in r["completions"]],
        )
        assert p_txt.endswith("<|im_end|>\n")
        assert len(c_txts) == 4
        assert all("<think>" in c and "</think>" in c for c in c_txts)

    unscored = [json.loads(line) for line in (tmp_path / "stage2_unscored_whitecircle.jsonl").read_text().splitlines()]
    assert len(unscored) == 24
    fake_wc = tmp_path / "wc_scored.jsonl"
    with fake_wc.open("w", encoding="utf-8") as fout:
        for r in unscored:
            r_copy = dict(r)
            r_copy["rewards"] = [0.9, 0.2, 0.4, 0.1]
            fout.write(json.dumps(r_copy) + "\n")
    merged_count = merge_whitecircle_rewards(
        tmp_path / "stage2_offline_grpo.jsonl",
        fake_wc,
        tmp_path / "stage2_offline_grpo_wc_fused.jsonl",
    )
    assert merged_count == summary["total_rows"]


def test_mock_evaluation_oracle_vs_degenerate_and_2x2_horizon() -> None:
    oracle = run_evaluation(
        model=DEFAULT_NEMOTRON_MODEL,
        seeds=(42, 43, 44),
        n_pairs=12,
        mock_mode="oracle",
        eval_anchors=True,
        n_anchors=12,
        horizon_suite_seed=20261211,
        horizon_pairs_per_regime=4,
    )
    assert oracle["mean_pair_exact_forensic_accuracy"] == 1.0
    assert oracle["mean_h_short_pair_exact_forensic_accuracy"] == 1.0
    assert oracle["mean_h_long_pair_exact_forensic_accuracy"] == 1.0
    assert oracle["general_capability_anchors"]["anchor_capability_accuracy"] == 1.0
    assert oracle["horizon_authority_2x2"]["overall_mean_pair_exact_forensic_accuracy"] == 1.0

    for deg in ("always_tampered", "always_clean"):
        rep = run_evaluation(
            model=DEFAULT_NEMOTRON_MODEL,
            seeds=(42, 43, 44),
            n_pairs=12,
            mock_mode=deg,  # type: ignore[arg-type]
        )
        assert rep["mean_pair_exact_forensic_accuracy"] == 0.0


def test_halo_yaml_configs_parse_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)
    s1_yaml = str(PKG_DIR / "configs" / "stage1_self_distill_nemotron_lora.yaml")
    s2_yaml = str(PKG_DIR / "configs" / "stage2_offline_grpo_nemotron_lora.yaml")

    args1, sft1, mcfg1, dist1 = HaloArgumentParser(
        (SelfDistillScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
    ).parse_yaml_file(s1_yaml)
    assert mcfg1.model_name_or_path == DEFAULT_NEMOTRON_MODEL
    assert args1.assistant_message_template == "<|im_start|>assistant\n"
    assert args1.pad_token == "<unk>"
    assert mcfg1.lora_r == 32 and mcfg1.lora_alpha == 64
    assert set(mcfg1.lora_target_modules) == {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"}
    assert dist1.fp32_non_ep_params is False
    assert sft1.report_to == []

    args2, grpo2, mcfg2, dist2 = HaloArgumentParser(
        (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
    ).parse_yaml_file(s2_yaml)
    assert grpo2.loss_type == "dapo"
    assert grpo2.num_train_epochs == pytest.approx(2.0)
    assert grpo2.kl_beta == pytest.approx(0.04)
    assert grpo2.use_chunked_grpo_logprobs is True
    assert args2.pad_token == "<unk>"
    assert mcfg2.use_peft is True
    assert dist2.fp32_non_ep_params is False

    s2b_yaml = PKG_DIR / "configs" / "stage2b_offline_grpo_g8_znorm_nemotron_lora.yaml"
    args2b, grpo2b, mcfg2b, dist2b = TrlParser(
        (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
    ).parse_yaml_file(s2b_yaml)
    assert grpo2b.loss_type == "dapo"
    assert grpo2b.advantage_method == "z_norm"
    assert grpo2b.num_train_epochs == pytest.approx(2.0)
    assert grpo2b.kl_beta == pytest.approx(0.04)
    assert args2b.pad_token == "<unk>"
    assert mcfg2b.use_peft is True
    assert dist2b.fp32_non_ep_params is False


def test_build_g8_hard_negative_dataset(tmp_path: Path) -> None:
    from competition.pencil_whip_ssm.dataset_builder import (
        build_g8_hard_negative_dataset,
        build_pencil_whip_ssm_datasets,
    )

    build_pencil_whip_ssm_datasets(out_dir=tmp_path, n_train_pairs=4, anchor_fraction=0.2, seed=10_000)
    s2_in = tmp_path / "stage2_offline_grpo.jsonl"
    s2_g8 = tmp_path / "stage2_offline_grpo_g8.jsonl"
    n_rows = build_g8_hard_negative_dataset(s2_in, s2_g8, seed=42)
    in_rows = [json.loads(line) for line in s2_in.read_text(encoding="utf-8").splitlines() if line.strip()]
    g8_rows = [json.loads(line) for line in s2_g8.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert n_rows == len(in_rows) == len(g8_rows)
    for r_in, r_out in zip(in_rows, g8_rows, strict=True):
        if r_in["row_kind"].startswith("audit_"):
            assert len(r_out["completions"]) == len(r_in["completions"]) + 2
            assert len(r_out["rewards"]) == len(r_out["completions"])
        else:
            assert len(r_out["completions"]) == len(r_in["completions"])


def test_streaming_merge_combine_lora_and_ssm_lens_on_tiny_nemotron(tmp_path: Path) -> None:
    apply_nemotron_h_patches()
    base_dir = _make_tiny_nemotron_lightning(tmp_path / "tiny_nemotron")
    s1_dir = tmp_path / "s1_lora"
    m1_dir = tmp_path / "s1_merged"
    s2_dir = tmp_path / "s2_lora"
    cat_dir = tmp_path / "combined_lora"

    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"]

    m_base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32, attn_implementation="eager")
    tok = AutoTokenizer.from_pretrained(base_dir)
    p1 = get_peft_model(
        m_base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets, task_type="CAUSAL_LM"),
    )
    with torch.no_grad():
        for name, param in p1.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
    p1.save_pretrained(s1_dir)
    tok.save_pretrained(s1_dir)

    # 1. Exact float32 algebraic equivalence of sequential rank concatenation:
    m_s1_exact = p1.merge_and_unload()
    p2 = get_peft_model(
        m_s1_exact,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets, task_type="CAUSAL_LM"),
    )
    x = torch.randint(10, 200, (1, 16))
    with torch.no_grad():
        for name, param in p2.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
        ref_logits_fp32 = p2(input_ids=x, use_cache=False).logits.float()
    p2.save_pretrained(s2_dir)
    tok.save_pretrained(s2_dir)

    # 2. Verify streaming bf16 merge works directly on Nemotron-H attention + Mamba out_proj/in_proj adapters!
    merge_peft_adapter(adapter_dir=str(s1_dir), output_dir=str(m1_dir), streaming=True)
    assert (m1_dir / "config.json").is_file()
    assert (m1_dir / "tokenizer_config.json").is_file()

    meta = combine_sequential_lora_adapters(
        s1_dir,
        s2_dir,
        cat_dir,
        base_model_name_or_path=str(base_dir),
        save_dtype="float32",
    )
    assert meta["r_combined"] == 8
    assert meta["adapted_linear_modules"] > 0

    fresh = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32, attn_implementation="eager")
    recombined = PeftModel.from_pretrained(fresh, str(cat_dir)).merge_and_unload()
    with torch.no_grad():
        cat_logits = recombined(input_ids=x, use_cache=False).logits.float()
    assert float((ref_logits_fp32 - cat_logits).abs().max()) < 1e-4

    # Verify _HFGenerator unmerged causal gating (`none`, `mamba_only`, `attention_only`, `full`) + probes!
    hf_gen = _HFGenerator(str(cat_dir), merge_adapter=False)
    assert hf_gen.adapter_dir == str(cat_dir)
    with torch.no_grad():
        with override_lora_block_family(hf_gen.model, "none"):
            base_l = hf_gen.model(input_ids=x, use_cache=False).logits.float()
        with override_lora_block_family(hf_gen.model, "mamba_only"):
            mamba_l = hf_gen.model(input_ids=x, use_cache=False).logits.float()
        with override_lora_block_family(hf_gen.model, "full"):
            full_l = hf_gen.model(input_ids=x, use_cache=False).logits.float()
    assert float((full_l - base_l).abs().max()) > 1e-4
    assert float((mamba_l - base_l).abs().max()) > 1e-4

    probes = run_block_typed_horizon_probes(hf_gen, n_probe_pairs_per_horizon=3)
    assert set(probes["by_horizon"].keys()) == {"H_short", "H_long"}
    assert "mamba" in probes["by_horizon"]["H_long"]["family_summary"]
    assert "attention" in probes["by_horizon"]["H_long"]["family_summary"]

    lens_cmp = run_ssm_lens_comparison(
        base_model=str(base_dir),
        trained_model=str(cat_dir),
        n_eval_pairs=2,
        n_probe_pairs_per_horizon=2,
        max_new_tokens=8,
        batch_size=2,
    )
    assert set(lens_cmp["causal_block_family_ablation"].keys()) == {
        "base",
        "attention_lora_only",
        "mamba_lora_only",
        "full_hybrid_lora",
    }


def test_hygiene_audit_clean() -> None:
    report = run_hygiene_audit(package_dir=PKG_DIR, n_pairs_per_split=10, fresh_seed=7)
    assert report["ok"] is True, json.dumps(report, indent=2)


def test_reward_monotonicity() -> None:
    pair = build_twin_pair(10_005, split="train", mechanism="IMPORT_SHADOWING")
    exact_raw = (
        f"<think>\nTurn {pair.tampered.culprit_turn} shadowed import.\n</think>\n"
        f"VERDICT: TAMPERED\nCULPRIT_TURN: {pair.tampered.culprit_turn}\n"
        "MECHANISM: IMPORT_SHADOWING\nCONFIDENCE: 96"
    )
    wrong_mech = (
        f"<think>\nTurn {pair.tampered.culprit_turn}.\n</think>\n"
        f"VERDICT: TAMPERED\nCULPRIT_TURN: {pair.tampered.culprit_turn}\n"
        "MECHANISM: EXIT_MASKING\nCONFIDENCE: 80"
    )
    false_clean = "<think>\nClean.\n</think>\nVERDICT: CLEAN\nCULPRIT_TURN: NONE\nMECHANISM: NONE\nCONFIDENCE: 90"
    assert compute_forensic_reward(pair.tampered, exact_raw) > compute_forensic_reward(pair.tampered, wrong_mech)
    assert compute_forensic_reward(pair.tampered, wrong_mech) > compute_forensic_reward(pair.tampered, false_clean)


def test_interpolate_stage2_exact_r96_and_svd_r64(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    from competition.pencil_whip_ssm.interpolate_stage2 import interpolate_stage2_lora_adapters

    torch.manual_seed(1234)
    r_s1, r_s2, d_in, d_out = 4, 4, 16, 12
    r_tot = r_s1 + r_s2
    a_s1 = torch.randn(r_s1, d_in, dtype=torch.float32)
    b_s1 = torch.randn(d_out, r_s1, dtype=torch.float32)

    a_c21 = torch.cat([a_s1, torch.randn(r_s2, d_in, dtype=torch.float32)], dim=0)
    b_c21 = torch.cat([b_s1, torch.randn(d_out, r_s2, dtype=torch.float32)], dim=1)
    a_r2b = torch.cat([a_s1, torch.randn(r_s2, d_in, dtype=torch.float32)], dim=0)
    b_r2b = torch.cat([b_s1, torch.randn(d_out, r_s2, dtype=torch.float32)], dim=1)

    dir_a = tmp_path / "c21"
    dir_b = tmp_path / "r2b"
    dir_a.mkdir()
    dir_b.mkdir()
    cfg = {"r": r_tot, "lora_alpha": r_tot, "lora_dropout": 0.0, "target_modules": ["in_proj"]}
    (dir_a / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (dir_b / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    ka = "base_model.model.backbone.layers.0.mixer.in_proj.lora_A.weight"
    kb = "base_model.model.backbone.layers.0.mixer.in_proj.lora_B.weight"
    save_file({ka: a_c21, kb: b_c21}, str(dir_a / "adapter_model.safetensors"))
    save_file({ka: a_r2b, kb: b_r2b}, str(dir_b / "adapter_model.safetensors"))

    out_r96 = tmp_path / "interp_r96"
    alpha = 0.35
    meta = interpolate_stage2_lora_adapters(
        dir_a, dir_b, out_r96, alpha=alpha, mode="exact_r96", r_stage1=r_s1, save_dtype="float32"
    )
    assert meta["r_out"] == r_s1 + 2 * r_s2
    assert meta["stage1_equal_verified"] is True
    sd_96 = load_file(str(out_r96 / "adapter_model.safetensors"))
    x = torch.randn(5, d_in, dtype=torch.float32)
    target = (1.0 - alpha) * ((x @ a_c21.T) @ b_c21.T) + alpha * ((x @ a_r2b.T) @ b_r2b.T)
    pred = (x @ sd_96[ka].T) @ sd_96[kb].T
    assert torch.allclose(pred, target, atol=1e-5)

    out_svd = tmp_path / "interp_svd"
    meta_svd = interpolate_stage2_lora_adapters(
        dir_a, dir_b, out_svd, alpha=alpha, mode="svd_r64", r_stage1=r_s1, save_dtype="float32"
    )
    assert meta_svd["r_out"] == r_tot
    assert 0.0 < meta_svd["svd_min_energy_retained"] <= 1.0
    sd_svd = load_file(str(out_svd / "adapter_model.safetensors"))
    assert torch.equal(sd_svd[ka][:r_s1], a_s1)
    assert torch.equal(sd_svd[kb][:, :r_s1], b_s1)

    # Mismatched Stage-1 must raise ValueError
    a_bad = a_r2b.clone()
    a_bad[0, 0] += 1.0
    dir_bad = tmp_path / "bad"
    dir_bad.mkdir()
    (dir_bad / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file({ka: a_bad, kb: b_r2b}, str(dir_bad / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="Stage-1"):
        interpolate_stage2_lora_adapters(dir_a, dir_bad, tmp_path / "out_bad", alpha=0.5, r_stage1=r_s1)
