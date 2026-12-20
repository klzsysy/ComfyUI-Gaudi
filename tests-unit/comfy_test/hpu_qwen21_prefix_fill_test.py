import json

import pytest
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
import comfy.quant_ops
from comfy.cli_args import args
from comfy.ldm.modules import hpu_attention
from comfy.ldm.modules.attention import AttentionTensorContainer, attention_pytorch
from comfy.ldm.qwen_image21 import hpu as qwen_hpu
from comfy.ldm.qwen_image21 import model as qwen


@pytest.fixture
def hpu_prefix_env(monkeypatch):
    if not hasattr(torch, "hpu") or not torch.hpu.is_available():
        pytest.skip("HPU required")
    monkeypatch.setattr(comfy.model_management, "in_training", False)
    monkeypatch.setattr(args, "disable_comfy_compiler", False)
    monkeypatch.setattr(qwen, "optimized_attention", attention_pytorch)
    torch._dynamo.reset()
    yield
    hpu_attention.release_inflight()
    torch._dynamo.reset()


@pytest.mark.parametrize("in_training", [False, True])
@pytest.mark.parametrize("prefix_len", [0, 5, 16])
def test_modulated_norm_and_gated_residual_exact(monkeypatch, in_training, prefix_len):
    dev = "hpu" if (hasattr(torch, "hpu") and torch.hpu.is_available()) else "cpu"
    dtype = torch.bfloat16 if dev == "hpu" else torch.float32
    monkeypatch.setattr(comfy.model_management, "in_training", in_training)

    torch.manual_seed(41)
    norm = torch.nn.LayerNorm(128, elementwise_affine=False, eps=1e-6).to(dev)
    x = torch.randn((2, 16, 128), device=dev, dtype=dtype)
    y = torch.randn((2, 16, 128), device=dev, dtype=dtype)
    s_prefix = torch.randn((1, 1, 128), device=dev, dtype=dtype) * 0.1
    s_target = torch.randn((2, 1, 128), device=dev, dtype=dtype) * 0.1
    g_prefix = torch.randn((1, 1, 128), device=dev, dtype=dtype) * 0.1
    g_target = torch.randn((2, 1, 128), device=dev, dtype=dtype) * 0.1
    zero = torch.zeros((1, 1, 128), device=dev, dtype=dtype)

    adaln_calls = 0
    orig_adaln = comfy.quant_ops.ck.adaln

    def counted_adaln(*a, **kw):
        nonlocal adaln_calls
        adaln_calls += 1
        return orig_adaln(*a, **kw)

    monkeypatch.setattr(comfy.quant_ops.ck, "adaln", counted_adaln)

    with torch.no_grad():
        got_norm = qwen._modulated_norm(norm, x, (s_prefix, s_target), prefix_len, zero)
        normed = norm(x)
        ref_norm = torch.cat([normed[:, :prefix_len] * (1 + s_prefix), normed[:, prefix_len:] * (1 + s_target)], dim=1)
        torch.testing.assert_close(got_norm.cpu().float(), ref_norm.cpu().float(), rtol=2e-2, atol=2e-2)
        if not in_training and prefix_len in (0, 16):
            assert adaln_calls == 1

        working = x.clone()
        got_res = qwen._gated_residual(working, y, (g_prefix, g_target), prefix_len)
        assert (got_res.data_ptr() == working.data_ptr()) == (not in_training)
        ref_res = x.clone()
        ref_res[:, prefix_len:].addcmul_(y[:, prefix_len:], g_target)
        if prefix_len:
            ref_res[:, :prefix_len].addcmul_(y[:, :prefix_len], g_prefix)
        torch.testing.assert_close(got_res.cpu(), ref_res.cpu(), rtol=0, atol=0)


def test_prefix_segment_attention_masked_fsdpa_and_cache(hpu_prefix_env, monkeypatch):
    torch.manual_seed(53)
    B, N, H, D = 1, 4200, 32, 128
    q = (torch.randn((B, N, H, D), dtype=torch.bfloat16) * 0.6).to("hpu")
    k = (torch.randn((B, N, H, D), dtype=torch.bfloat16) * 0.6).to("hpu")
    v = (torch.randn((B, N, H, D), dtype=torch.bfloat16) * 0.4).to("hpu")

    m0 = torch.ones((8, 8), dtype=torch.bool, device="hpu").tril(0)
    m2 = torch.ones((96, N), dtype=torch.bool, device="hpu").tril(4104)
    opts = {"_qwen21_hpu_add_masks": {}}

    with torch.no_grad():
        for start, end, bmask in ((0, 8, m0), (4104, N, m2)):
            got = qwen_hpu.prefix_segment_attention(q, k, v, start, end, H, bmask, transformer_options=opts)
            assert got is not None
            assert id(bmask) in opts["_qwen21_hpu_add_masks"]
            ref = F.scaled_dot_product_attention(
                q[:, start:end].transpose(1, 2), k[:, :end].transpose(1, 2), v[:, :end].transpose(1, 2), attn_mask=bmask
            ).transpose(1, 2).reshape(B, end - start, H * D)
            rel = (got.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm()
            assert rel.item() < 0.01, f"masked FusedSDPA rel={rel.item():.5f}"

        # Override or disable_comfy_compiler must bypass.
        assert qwen_hpu.prefix_segment_attention(
            q, k, v, 0, 8, H, m0, transformer_options={"optimized_attention_override": lambda *a, **kw: None}
        ) is None
        monkeypatch.setattr(args, "disable_comfy_compiler", True)
        assert qwen_hpu.prefix_segment_attention(q, k, v, 0, 8, H, m0, transformer_options=opts) is None


@pytest.mark.parametrize(
    "mode,start,end,max_rel",
    [
        ("bf16", 8, 4104, 0.015),
        ("bf16", 8, 10504, 0.015),
        ("fp8", 8, 4104, 0.055),
        ("fp8", 0, 4096, 0.055),
        ("fp8", 8, 14600, 0.055),
    ],
)
def test_prefix_segment_attention_rmw_bf16_and_fp8(hpu_prefix_env, monkeypatch, mode, start, end, max_rel):
    from comfy.text_encoders import hpu_qwen35_tpc

    if not hpu_qwen35_tpc.available:
        pytest.skip("Gaudi2 TPC library not built")

    torch.manual_seed(61 + end)
    Q, K = end - start, end
    q = (torch.randn((1, K, 32, 128), dtype=torch.bfloat16) * 0.7).to("hpu")
    k = (torch.randn((1, K, 32, 128), dtype=torch.bfloat16) * 0.7).to("hpu")
    v = (torch.randn((1, K, 32, 128), dtype=torch.bfloat16) * 0.5).to("hpu")
    opts = {"hpu_fast_attention": mode == "fp8"}

    with torch.no_grad():
        got = qwen_hpu.prefix_segment_attention(q, k, v, start, end, 32, None, transformer_options=opts)
        assert got is not None
        assert tuple(got.shape) == (1, Q, 4096)
        assert torch.isfinite(got.cpu()).all()
        if mode == "bf16":
            assert hpu_attention._bf16_expmax_runtime().last_workspace <= 256
        else:
            expected_blocks, _, _ = hpu_attention.rmw_qwen_fp8_expmax_layout(K)
            assert hpu_attention._qwen_fp8_expmax_runtime().last_num_blocks == expected_blocks

        idx = torch.linspace(0, Q - 1, 64).long()
        q_sl = q[:, start:end][:, idx].transpose(1, 2)
        ref_sl = F.scaled_dot_product_attention(q_sl, k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).reshape(1, 64, 4096)
        got_sl = got[:, idx]
        rel = (got_sl.cpu().float() - ref_sl.cpu().float()).norm() / ref_sl.cpu().float().norm()
        cos = F.cosine_similarity(got_sl.cpu().float().flatten(), ref_sl.cpu().float().flatten(), dim=0)
        assert rel.item() < max_rel, f"mode={mode} start={start} end={end} rel={rel.item():.5f}"
        assert cos.item() > 0.9985, f"mode={mode} start={start} end={end} cos={cos.item():.6f}"

    # Verify opt-out flags and TPC unavailable fallback cleanly return None.
    opt_key = "hpu_fp8_rmw" if mode == "fp8" else "hpu_bf16_rmw"
    with torch.no_grad():
        assert qwen_hpu.prefix_segment_attention(q, k, v, start, end, 32, None, transformer_options={**opts, opt_key: False}) is None
        monkeypatch.setattr(hpu_qwen35_tpc, "available", False)
        assert qwen_hpu.prefix_segment_attention(q, k, v, start, end, 32, None, transformer_options=opts) is None


def test_prefix_fill_attn_fp8_accuracy_and_bypass(hpu_prefix_env, monkeypatch):
    from comfy.text_encoders import hpu_qwen35_tpc

    if not hpu_qwen35_tpc.available:
        pytest.skip("Gaudi2 TPC library not built")

    torch.manual_seed(73)
    fp8_ops = comfy.ops.mixed_precision_ops({"formats": ["float8_e4m3fn"]}, torch.bfloat16, load_device=torch.device("hpu"))
    block = qwen.QwenImage21TransformerBlock(4096, 32, 128, mlp_ratio=3, fused_mlp=True, dtype=torch.bfloat16, device="cpu", operations=fp8_ops)
    sd = {}
    for nm, sh in [
        ("attn.to_q", (4096, 4096)),
        ("attn.to_k", (4096, 4096)),
        ("attn.to_v", (4096, 4096)),
        ("attn.to_out.0", (4096, 4096)),
        ("img_mlp.gate_up", (24576, 4096)),
        ("img_mlp.out", (4096, 12288)),
    ]:
        sd[nm + ".weight"] = (torch.randn(sh) * 18).to(torch.float8_e4m3fn)
        sd[nm + ".weight_scale"] = torch.tensor(0.0008)
        sd[nm + ".comfy_quant"] = torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8)
    sd["attn.norm_q.weight"] = (torch.randn(128) * 0.05 + 1.0).to(torch.bfloat16)
    sd["attn.norm_k.weight"] = (torch.randn(128) * 0.05 + 1.0).to(torch.bfloat16)
    block.load_state_dict(sd)
    block.to("hpu")

    N = 128
    x = (torch.randn((1, N, 4096), dtype=torch.bfloat16) * 0.5).to("hpu")
    mod = tuple((torch.randn(1, 1, 4096, device="hpu", dtype=torch.bfloat16) * 0.1,
                 torch.randn(1, 1, 4096, device="hpu", dtype=torch.bfloat16) * 0.1) for _ in range(4))
    mod += (torch.zeros(1, 1, 4096, device="hpu", dtype=torch.bfloat16),)
    angle = torch.randn(1, N, 1, 64)
    pe = torch.stack((angle.cos(), -angle.sin(), angle.sin(), angle.cos()), -1).reshape(1, N, 1, 64, 2, 2).to("hpu")
    segs = [(0, 16, torch.ones((16, 16), dtype=torch.bool, device="hpu").tril()), (16, N, None)]
    opts = {"hpu_fast_attention": True, "_qwen21_hpu_add_masks": {}}

    with torch.no_grad():
        got = qwen_hpu.prefix_fill_attn_fp8(block, x, mod, pe, qwen.block_causal_attention(segs, opts), opts)
        assert got is not None
        h1 = qwen._modulated_norm(block.img_norm1, x, mod[0], N, mod[4])
        ref = block.attn(h1, pe, qwen.block_causal_attention(segs, opts), N, opts)
        rel = (got.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm()
        assert rel.item() < 0.04, f"prefix_fill_attn_fp8 rel={rel.item():.5f}"

        # Hooks and patches must bypass.
        assert qwen_hpu.prefix_fill_attn_fp8(block, x, mod, pe, qwen.block_causal_attention(segs, opts), {"patches": {"attn1_patch": [lambda *a: None]}}) is None
        handle = block.attn.to_q.register_forward_hook(lambda m, i, o: o)
        try:
            assert qwen_hpu.prefix_fill_attn_fp8(block, x, mod, pe, qwen.block_causal_attention(segs, opts), opts) is None
        finally:
            handle.remove()
