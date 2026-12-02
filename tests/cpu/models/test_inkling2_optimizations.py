#!/usr/bin/env python
"""Inkling 2 and Inkling-2-Mini optimizations: supervised-token softcapped linear cross-entropy head (``skip_logits``,
``num_items_in_batch``, all-ignored batches, ``token_accuracy``), fused attention-residual kernel algebra and dispatch,
and fused message-gate norms/combine with LoRA adapter preservation."""

from __future__ import annotations

import copy
import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model

import halo.models.families.inkling2 as inkling2_family
from halo.models.families.inkling2 import (
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    _message_gate_forward,
    apply_inkling2_patches,
)
from halo.models.head_transform import HeadTransform, resolve_head_transform
from tests.common.fake_cuda import CudaLike
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _attn_res_kernel_oracle(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    eps: float,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pass-by-pass algebraic mirror of ``halo/kernels/inkling2_residual.py``'s five Triton kernels."""
    b_fin = block_states.shape[-2]
    s_tot = b_fin + 1
    hidden = partial_block_states.shape[-1]
    lead = partial_block_states.shape[:-1]
    x_part = partial_block_states.reshape(-1, 1, hidden)
    n_tok = x_part.shape[0]
    x_blocks = block_states.reshape(n_tok, b_fin, hidden)
    q = query.double()
    g = grad_out.reshape(n_tok, query.shape[0], hidden).double()

    # Pass 1: per-(token, stream) rstd and raw dot-product scores
    x_f = torch.cat([x_blocks.double(), x_part.double()], dim=1) if b_fin else x_part.double()
    rstd = torch.rsqrt(x_f.square().mean(dim=-1) + eps)
    scores = (x_f @ q.T) * rstd.unsqueeze(-1) * (hidden**-0.5)
    weights = torch.softmax(scores, dim=1)

    # Pass 2: weighted stream combination
    u = x_f * rstd.unsqueeze(-1)
    out = weights.transpose(1, 2) @ u

    # Pass 3: grad_u and sum_q P_{q,s} (g_q . u_s)
    grad_u = weights @ g
    gu_dot = (weights * torch.einsum("tqh,tsh->tsq", g, u)).sum(dim=-1)

    # Pass 4: single-pass dx via dot(c_s, x_s) = rstd^{-1} * (gu_dot + sum_q ds_{s,q} * (q_q . u_s))
    gy_dot = (weights * torch.einsum("tqh,tsh->tsq", g, u)).sum(dim=1)  # [T, Q] = g_q . y_q
    ds = weights * (torch.einsum("tqh,tsh->tsq", g, u) - gy_dot.unsqueeze(1)) * (hidden**-0.5)
    c_s_exact = grad_u + ds @ q
    dot_exact = (c_s_exact * x_f).sum(dim=-1)
    assert s_tot >= 1 and n_tok >= 1
    q_dot_u = scores * (hidden**0.5)  # q_q . u_s
    dot_kernel = (gu_dot + (ds * q_dot_u).sum(dim=-1)) / rstd
    torch.testing.assert_close(dot_kernel, dot_exact, rtol=0, atol=1e-12)
    dx = rstd.unsqueeze(-1) * (c_s_exact - (rstd.square() / hidden * dot_kernel).unsqueeze(-1) * x_f)

    # Pass 5: dquery = sum_{t,s} ds_{s,q} * u_{t,s}
    dq = torch.einsum("tsq,tsh->qh", ds, u)

    dx_blocks = dx[:, :b_fin, :].reshape(*lead, b_fin, hidden).to(block_states.dtype)
    dx_part = dx[:, b_fin, :].reshape(*lead, hidden).to(partial_block_states.dtype)
    return out.reshape(*lead, query.shape[0], hidden).float(), dx_blocks, dx_part, dq.to(query.dtype)


def _dual_rms_norm_and_combine_oracle(
    h: torch.Tensor,
    m: torch.Tensor,
    eps: float,
    proj_dtype: torch.dtype,
    fg_raw: torch.Tensor,
    mg_raw: torch.Tensor,
    grad_out: torch.Tensor,
):
    """Algebraic mirror of ``_DualRMSNormCat`` and ``_TanhGateCombine``."""
    hd, md = h.double(), m.double()
    rh = torch.rsqrt(hd.square().mean(dim=-1, keepdim=True) + eps)
    rm = torch.rsqrt(md.square().mean(dim=-1, keepdim=True) + eps)
    cat = torch.cat([(hd * rh).to(proj_dtype), (md * rm).to(proj_dtype)], dim=-1)

    fg = torch.tanh(fg_raw.double())
    mg = torch.tanh(mg_raw.double())
    one_minus_fg = 1.0 - fg
    out = (one_minus_fg * hd + mg * md).float()

    go = grad_out.double()
    dfg = -go * hd * (1.0 - fg.square())
    dmg = go * md * (1.0 - mg.square())
    dh_comb = go * one_minus_fg
    dm_comb = go * mg
    return cat, out, dfg.to(fg_raw.dtype), dmg.to(mg_raw.dtype), dh_comb.to(h.dtype), dm_comb.to(m.dtype)


def test_message_gate_combine_algebra_matches_autograd():
    torch.manual_seed(11)
    h = torch.randn(2, 6, 32, dtype=torch.float32, requires_grad=True)
    m = torch.randn(2, 6, 32, dtype=torch.float32, requires_grad=True)
    fg_raw = torch.randn(2, 6, 32, dtype=torch.float32, requires_grad=True)
    mg_raw = torch.randn(2, 6, 32, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn(2, 6, 32, dtype=torch.float32)

    ref_out = (1.0 - torch.tanh(fg_raw)) * h + torch.tanh(mg_raw) * m
    (ref_out * grad_out).sum().backward()

    _, out, dfg, dmg, dh, dm = _dual_rms_norm_and_combine_oracle(
        h.detach(), m.detach(), 1e-6, torch.bfloat16, fg_raw.detach(), mg_raw.detach(), grad_out
    )
    torch.testing.assert_close(out, ref_out.detach(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(dfg, fg_raw.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(dmg, mg_raw.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(dh, h.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(dm, m.grad, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("num_queries", [1, 3, 4])
@pytest.mark.parametrize("blocks", [0, 1, 5])
@pytest.mark.parametrize("block_dtype", [torch.bfloat16, torch.float32])
def test_attention_residual_kernel_algebra_matches_autograd_including_mixed_dtypes(num_queries, blocks, block_dtype):
    torch.manual_seed(7)
    hidden = 64
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=0.8)

    # Mirror decoder layers' mlp_input: bf16 block_states beside fp32 partial_block_states.
    block_states = torch.randn(2, 5, blocks, hidden, dtype=block_dtype, requires_grad=True)
    partial = torch.randn(2, 5, hidden, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn(2, 5, num_queries, hidden, dtype=torch.float32)

    ref_out = torch.stack(_block_attention_residual_forward(module, block_states, partial), dim=-2)
    (ref_out * grad_out).sum().backward()

    kern_out, kern_db, kern_dp, kern_dq = _attn_res_kernel_oracle(
        block_states.detach(),
        partial.detach(),
        module.query.detach().view(num_queries, hidden),
        module.norm.eps,
        grad_out,
    )
    torch.testing.assert_close(kern_out, ref_out.detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(kern_db.float(), block_states.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(kern_dp, partial.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(kern_dq, module.query.grad.view(num_queries, hidden), rtol=1e-5, atol=1e-5)


def test_residual_and_message_gate_cuda_dispatch_and_env_switch(monkeypatch):
    calls: list[str] = []

    def fake_attn_res(block_states, partial_block_states, query, eps):
        calls.append("attn_res")
        b, p, q = (t.as_subclass(torch.Tensor) for t in (block_states, partial_block_states, query))
        stacked = torch.cat([b, p.unsqueeze(-2)], dim=-2).float()
        rstd = torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
        normed = stacked * rstd
        w = (normed @ q.float().T * (p.shape[-1] ** -0.5)).softmax(dim=-2)
        return (w.transpose(-1, -2) @ normed).as_subclass(CudaLike)

    def fake_dual_norm(h, m, eps, out_dtype):
        calls.append("dual_norm")
        hp, mp = h.as_subclass(torch.Tensor).float(), m.as_subclass(torch.Tensor).float()
        nh = hp * torch.rsqrt(hp.square().mean(dim=-1, keepdim=True) + eps)
        nm = mp * torch.rsqrt(mp.square().mean(dim=-1, keepdim=True) + eps)
        return torch.cat([nh.to(out_dtype), nm.to(out_dtype)], dim=-1).as_subclass(CudaLike)

    def fake_combine(fg, mg, h, m):
        calls.append("combine")
        fgp, mgp, hp, mp = (t.as_subclass(torch.Tensor).float() for t in (fg, mg, h, m))
        return ((1.0 - torch.tanh(fgp)) * hp + torch.tanh(mgp) * mp).as_subclass(CudaLike)

    monkeypatch.setattr(inkling2_family, "attention_residual", fake_attn_res)
    monkeypatch.setattr(inkling2_family, "dual_rms_norm_cat", fake_dual_norm)
    monkeypatch.setattr(inkling2_family, "tanh_gate_combine", fake_combine)

    cfg = loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    block_mod = loop_modeling.Inkling2LoopBlockAttentionResidual(cfg, num_queries=2)
    msg_mod = loop_modeling.Inkling2LoopMessageAttentionResidual(cfg)
    gate_mod = loop_modeling.Inkling2LoopMessageGate(cfg)
    with torch.no_grad():
        block_mod.query.data = block_mod.query.data.as_subclass(CudaLike)
        msg_mod.query.data = msg_mod.query.data.as_subclass(CudaLike)
        for p in gate_mod.parameters():
            p.normal_(std=0.2)
            p.data = p.data.as_subclass(CudaLike)

    b_cpu = torch.randn(1, 4, 2, cfg.hidden_size)
    p_cpu = torch.randn(1, 4, cfg.hidden_size)
    m_cpu = torch.randn(1, 4, cfg.hidden_size)

    out_block = _block_attention_residual_forward(block_mod, b_cpu.as_subclass(CudaLike), p_cpu.as_subclass(CudaLike))
    out_msg = _message_attention_residual_forward(msg_mod, b_cpu.as_subclass(CudaLike), p_cpu.as_subclass(CudaLike), 0)
    out_gate = _message_gate_forward(gate_mod, p_cpu.as_subclass(CudaLike), m_cpu.as_subclass(CudaLike))
    assert calls == ["attn_res", "attn_res", "dual_norm", "combine"]

    monkeypatch.setenv("HALO_INKLING2_KERNELS", "0")
    calls.clear()
    ref_block = _block_attention_residual_forward(block_mod, b_cpu.as_subclass(CudaLike), p_cpu.as_subclass(CudaLike))
    ref_msg = _message_attention_residual_forward(msg_mod, b_cpu.as_subclass(CudaLike), p_cpu.as_subclass(CudaLike), 0)
    ref_gate = _message_gate_forward(gate_mod, p_cpu.as_subclass(CudaLike), m_cpu.as_subclass(CudaLike))
    assert calls == []
    for got, want in zip(out_block, ref_block, strict=True):
        torch.testing.assert_close(got.as_subclass(torch.Tensor), want.as_subclass(torch.Tensor), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        out_msg.as_subclass(torch.Tensor), ref_msg.as_subclass(torch.Tensor), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        out_gate.as_subclass(torch.Tensor), ref_gate.as_subclass(torch.Tensor), rtol=1e-5, atol=1e-6
    )


def test_message_gate_fused_path_trains_peft_lora_adapters(monkeypatch):
    def cpu_dual_norm(h, m, eps, out_dtype):
        hp, mp = h.float(), m.float()
        nh = hp * torch.rsqrt(hp.square().mean(dim=-1, keepdim=True) + eps)
        nm = mp * torch.rsqrt(mp.square().mean(dim=-1, keepdim=True) + eps)
        return torch.cat([nh.to(out_dtype), nm.to(out_dtype)], dim=-1)

    def cpu_combine(fg, mg, h, m):
        return (1.0 - torch.tanh(fg.float())) * h.float() + torch.tanh(mg.float()) * m.float()

    monkeypatch.setattr(inkling2_family, "_can_fuse_message_gate", lambda *_: True)
    monkeypatch.setattr(inkling2_family, "dual_rms_norm_cat", cpu_dual_norm)
    monkeypatch.setattr(inkling2_family, "tanh_gate_combine", cpu_combine)

    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=r".*_message_gate\.(down_proj|forget_gate_proj|message_gate_proj)",
        ),
    )
    for name, param in peft_model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.1)
    ids = torch.randint(3, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 12))
    peft_model(input_ids=ids, labels=ids, skip_logits=True).loss.backward()
    lora_grads = [p.grad for n, p in peft_model.named_parameters() if "lora_" in n]
    assert lora_grads and all(g is not None and g.abs().sum() > 0 for g in lora_grads)


@pytest.mark.parametrize(
    ("family_key", "vlm"),
    [
        ("inkling2_text", False),
        ("inkling2", True),
        ("inkling2_loop_text", False),
        ("inkling2_loop", True),
    ],
)
@pytest.mark.parametrize("num_items", [None, 13, torch.tensor(13)], ids=["mean", "sum_int", "sum_tensor"])
def test_supervised_softcap_head_matches_stock_loss_accuracy_and_gradients_across_all_four_classes(
    family_key, vlm, num_items
):
    torch.manual_seed(3)
    spec = TINY_MOE_VLM_FAMILIES[family_key] if vlm else TINY_MOE_FAMILIES[family_key]
    ref_model = tiny_family_model(spec).train()
    if "loop" in family_key:
        excite_messages(ref_model)
    fused_model = copy.deepcopy(ref_model).train()

    assert "skip_logits" in inspect.signature(fused_model.forward).parameters
    assert resolve_head_transform(fused_model) == HeadTransform(
        softcap=30.0, vocab_size=fused_model.lm_head.out_features
    )

    vocab = TINY_INKLING2_TEXT["unpadded_vocab_size"]
    input_ids = torch.randint(3, vocab, (2, 16), generator=torch.Generator().manual_seed(9))
    # Completion-only mask: prompt prefix and tail positions set to -100, leaving 11 supervised positions.
    labels = input_ids.clone()
    labels[:, :6] = -100
    labels[1, 13:] = -100

    extra = {} if num_items is None else {"num_items_in_batch": num_items}
    ref_out = ref_model(input_ids=input_ids, labels=labels, skip_logits=False, **extra)
    ref_out.loss.backward()

    # Spy on F.linear to verify the fused head projects only the 11 supervised tokens, not 2 * 16 = 32.
    head_rows: list[int] = []
    real_linear = F.linear

    def spy_linear(x, w, b=None):
        if w is fused_model.lm_head.weight:
            head_rows.append(x.shape[0])
        return real_linear(x, w, b)

    inkling2_family.F.linear = spy_linear
    try:
        fused_out = fused_model(
            input_ids=input_ids, labels=labels, skip_logits=True, return_token_accuracy=True, **extra
        )
    finally:
        inkling2_family.F.linear = real_linear

    fused_out.loss.backward()

    shift_logits = ref_out.logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    expected_supervised = int(mask.sum().item())
    assert sum(head_rows) == 2 * expected_supervised  # once for chunked CE, once for no-grad accuracy
    assert fused_out.logits is None
    expected_acc = (shift_logits.argmax(dim=-1)[mask] == shift_labels[mask]).float().mean()
    torch.testing.assert_close(fused_out["token_accuracy"], expected_acc, rtol=0, atol=0)
    torch.testing.assert_close(fused_out.loss, ref_out.loss, rtol=1e-5, atol=1e-6)

    for (name, f_param), (_, r_param) in zip(
        fused_model.named_parameters(), ref_model.named_parameters(), strict=True
    ):
        assert (f_param.grad is None) == (r_param.grad is None), name
        if f_param.grad is not None:
            torch.testing.assert_close(f_param.grad, r_param.grad, rtol=1e-4, atol=1e-5, msg=name)


def test_all_ignored_labels_keep_live_zero_grad_graph_and_match_forcausallmloss():
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(model)
    ids = torch.randint(3, 100, (1, 10))
    all_ignored = torch.full_like(ids, -100)

    out_scaled = model(input_ids=ids, labels=all_ignored, skip_logits=True, num_items_in_batch=8)
    assert out_scaled.loss.item() == 0.0
    assert out_scaled.loss.requires_grad
    out_scaled.loss.backward()
    assert model.lm_head.weight.grad is not None and model.lm_head.weight.grad.abs().max().item() == 0.0

    model.zero_grad(set_to_none=True)
    out_mean = model(input_ids=ids, labels=all_ignored, skip_logits=True)
    assert torch.isnan(out_mean.loss) and out_mean.loss.requires_grad


def test_skip_logits_guards_and_halo_inkling2_kernels_override(monkeypatch):
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    ids = torch.randint(3, 100, (1, 8))

    with pytest.raises(ValueError, match="skip_logits is True"):
        model(input_ids=ids, skip_logits=True)

    # Unlabelled, eval without explicit skip_logits, return_dict=False, use_token_scaling=True all return full logits.
    assert model(input_ids=ids).logits is not None
    model.eval()
    assert model(input_ids=ids, labels=ids).logits is not None
    model.train()
    tuple_out = model(input_ids=ids, labels=ids, skip_logits=True, return_dict=False)
    assert isinstance(tuple_out, tuple) and tuple_out[1] is not None
    assert model(input_ids=ids, labels=ids, skip_logits=True, use_token_scaling=True).logits is not None

    # HALO_INKLING2_KERNELS=0 overrides even an explicit skip_logits=True from DistributedSFTTrainer.
    monkeypatch.setenv("HALO_INKLING2_KERNELS", "0")
    out_disabled = model(input_ids=ids, labels=ids, skip_logits=True)
    assert out_disabled.logits is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
