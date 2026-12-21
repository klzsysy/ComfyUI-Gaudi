import json
import math
import warnings

import pytest
import torch
import torch.nn.functional as F

from comfy import model_base, model_management, ops, quant_ops
from comfy.cli_args import args
from comfy.ldm.flux.layers import EmbedND
from comfy.ldm.flux.math import apply_rope
from comfy.ldm.krea2 import hpu as krea2_hpu
from comfy.ldm.krea2 import model as krea2_model
from comfy.ldm.modules import hpu_attention


def _make_fp8_state(shape, scale=0.002, full_precision_mm=False):
    torch.manual_seed(int(shape[0] * 13 + shape[1] * 7 + int(full_precision_mm)))
    w = (torch.randn(shape) * 90.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w[0, 0] = torch.tensor(448.0, dtype=torch.float8_e4m3fn)
    return {
        "weight": w,
        "weight_scale": torch.tensor(scale, dtype=torch.float32),
        "comfy_quant": torch.tensor(
            list(json.dumps({"format": "float8_e4m3fn", "full_precision_matrix_mult": full_precision_mm}).encode()),
            dtype=torch.uint8,
        ),
    }


def _make_block(features=256, heads=4, kvheads=1, multiplier=2, device="hpu"):
    fp8_ops = ops.mixed_precision_ops({"formats": ["float8_e4m3fn"]}, torch.bfloat16, load_device=torch.device("hpu"))
    block = krea2_model.SingleStreamBlock(
        features=features, heads=heads, multiplier=multiplier, bias=False, kvheads=kvheads,
        device="cpu", dtype=torch.bfloat16, operations=fp8_ops,
    )
    mlpdim = int(2 * features / 3) * multiplier
    mlpdim = 128 * ((mlpdim + 127) // 128)
    hd = features // heads
    sd = {
        "mod.lin": torch.randn(6 * features, dtype=torch.bfloat16) * 0.05,
        "prenorm.scale": torch.randn(features, dtype=torch.bfloat16) * 0.05,
        "postnorm.scale": torch.randn(features, dtype=torch.bfloat16) * 0.05,
        "attn.qknorm.qnorm.scale": torch.randn(hd, dtype=torch.bfloat16) * 0.05,
        "attn.qknorm.knorm.scale": torch.randn(hd, dtype=torch.bfloat16) * 0.05,
    }
    specs = [
        ("attn.wq", (heads * hd, features), False),
        ("attn.wk", (kvheads * hd, features), False),
        ("attn.wv", (kvheads * hd, features), False),
        ("attn.gate", (features, features), True),
        ("attn.wo", (features, features), True),
        ("mlp.gate", (mlpdim, features), False),
        ("mlp.up", (mlpdim, features), False),
        ("mlp.down", (features, mlpdim), True),
    ]
    for prefix, shape, fp_mm in specs:
        for k, v in _make_fp8_state(shape, scale=0.001, full_precision_mm=fp_mm).items():
            sd[f"{prefix}.{k}"] = v
    res = block.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    return block.to(device).eval()


def _make_mini_dit(device="hpu"):
    fp8_ops = ops.mixed_precision_ops({"formats": ["float8_e4m3fn"]}, torch.bfloat16, load_device=torch.device("hpu"))
    dit = krea2_model.SingleStreamDiT(
        features=256, tdim=64, txtdim=128, heads=4, kvheads=1, multiplier=2,
        layers=1, patch=2, channels=16, bias=False, theta=1000, txtlayers=2,
        txtheads=4, txtkvheads=2, device="cpu", dtype=torch.bfloat16, operations=fp8_ops,
    )
    torch.manual_seed(101)
    sd = {}
    for name, p in dit.named_parameters():
        if p.dtype == torch.float8_e4m3fn or name.endswith(".weight_scale") or name.endswith(".comfy_quant"):
            continue
        if isinstance(p, quant_ops.QuantizedTensor):
            continue
        if name.endswith(".scale"):
            sd[name] = torch.randn(p.shape, dtype=torch.bfloat16) * 0.05
        else:
            sd[name] = torch.randn(p.shape, dtype=torch.bfloat16) * 0.02
    for name, m in dit.named_modules():
        if isinstance(m, fp8_ops.Linear):
            fp_mm = name.endswith(("attn.gate", "attn.wo", "mlp.down"))
            if name.startswith(("blocks.", "txtfusion.")) and not name.endswith("projector"):
                for k, v in _make_fp8_state((m.out_features, m.in_features), scale=0.001, full_precision_mm=fp_mm).items():
                    sd[f"{name}.{k}"] = v
            else:
                sd[f"{name}.weight"] = torch.randn(m.out_features, m.in_features, dtype=torch.bfloat16) * 0.02
                if m.bias is not None:
                    sd[f"{name}.bias"] = torch.randn(m.out_features, dtype=torch.bfloat16) * 0.02
    res = dit.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys
    return dit.to(device).eval()


@pytest.fixture
def krea2_env(monkeypatch):
    if not hasattr(torch, "hpu") or not torch.hpu.is_available():
        pytest.skip("HPU required")
    monkeypatch.setenv("COMFY_HPU_DISABLE_KREA2_OPT", "0")
    monkeypatch.setenv("COMFY_HPU_KREA2_STRICT_FP_MM", "0")
    monkeypatch.delenv("COMFY_HPU_KREA2_PHASE1_ONLY", raising=False)
    monkeypatch.setenv("COMFY_HPU_KREA2_SDPA_MODE", "None")
    monkeypatch.setenv("COMFY_HPU_KREA2_DISABLE_RMW_ATTN", "0")
    monkeypatch.setenv("COMFY_HPU_KREA2_DISABLE_TPC_KERNELS", "0")
    monkeypatch.setattr(model_management, "in_training", False)
    monkeypatch.setattr(args, "disable_comfy_compiler", False)
    krea2_hpu.clear_rope_cache()
    torch._dynamo.reset()
    yield
    hpu_attention.release_inflight()
    krea2_hpu.clear_rope_cache()
    torch._dynamo.reset()


def test_e4m3_rescale_256_byte_parity_and_skip():
    all_bytes = torch.arange(256, dtype=torch.uint8)
    expected = (
        (all_bytes.view(torch.float8_e4m3fn).float() * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    scale = torch.tensor(0.25, dtype=torch.float32)

    # C/OpenMP path
    out_c, s_c = quant_ops.hpu_rescale_e4m3_weight_for_gaudi2(all_bytes.view(torch.float8_e4m3fn), scale, _use_c=True)
    torch.testing.assert_close(out_c.view(torch.uint8), expected, rtol=0, atol=0)
    assert s_c.item() == pytest.approx(0.5)

    # Python/NumPy fallback path
    out_py, s_py = quant_ops.hpu_rescale_e4m3_weight_for_gaudi2(all_bytes.view(torch.float8_e4m3fn), scale, _use_c=False)
    torch.testing.assert_close(out_py.view(torch.uint8), expected, rtol=0, atol=0)
    assert s_py.item() == pytest.approx(0.5)

    # Values <= 240.0 (plus NaN 0x7F/0xFF) must skip allocation and keep exact scale.
    safe_bytes = torch.cat([torch.arange(0, 120, dtype=torch.uint8), torch.tensor([127, 128, 247, 255], dtype=torch.uint8)])
    safe_fp8 = safe_bytes.view(torch.float8_e4m3fn)
    out_safe_c, s_safe_c = quant_ops.hpu_rescale_e4m3_weight_for_gaudi2(safe_fp8, scale, _use_c=True)
    out_safe_py, s_safe_py = quant_ops.hpu_rescale_e4m3_weight_for_gaudi2(safe_fp8, scale, _use_c=False)
    assert out_safe_c.data_ptr() == safe_fp8.data_ptr()
    assert out_safe_py.data_ptr() == safe_fp8.data_ptr()
    assert s_safe_c.item() == pytest.approx(0.25)
    assert s_safe_py.item() == pytest.approx(0.25)

    # Empty tensor & non-contiguous tensor
    empty = torch.empty(0, 4, dtype=torch.float8_e4m3fn)
    out_e, s_e = quant_ops.hpu_rescale_e4m3_weight_for_gaudi2(empty, scale, _use_c=True)
    assert out_e.numel() == 0 and s_e.item() == pytest.approx(0.25)

    noncontig = all_bytes.reshape(16, 16).t().view(torch.float8_e4m3fn)
    assert not noncontig.is_contiguous()
    out_nc, s_nc = quant_ops.hpu_rescale_e4m3_weight_for_gaudi2(noncontig, scale, _use_c=True)
    torch.testing.assert_close(out_nc.view(torch.uint8), expected.reshape(16, 16).t(), rtol=0, atol=0)
    assert s_nc.item() == pytest.approx(0.5)


@pytest.mark.parametrize("bs", [1, 2])
def test_pairwise_rope_exactness_hpu(krea2_env, bs):
    embedder = EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])
    txtlen, h_, w_ = 16, 8, 6
    seqlen = txtlen + h_ * w_
    pos = torch.zeros(bs, seqlen, 3, device="hpu", dtype=torch.float32)
    pos[:, txtlen:, 1] = torch.arange(h_, device="hpu", dtype=torch.float32).repeat_interleave(w_)
    pos[:, txtlen:, 2] = torch.arange(w_, device="hpu", dtype=torch.float32).repeat(h_)
    freqs = embedder(pos)
    cos, sin = krea2_hpu.get_krea2_rope_cs(embedder, txtlen, h_, w_, torch.device("hpu"))
    assert tuple(cos.shape) == (1, seqlen, 1, 128)
    assert tuple(sin.shape) == (1, seqlen, 1, 128)

    torch.manual_seed(7 + bs)
    q = torch.randn(bs, seqlen, 4, 128, device="hpu", dtype=torch.bfloat16)
    k = torch.randn(bs, seqlen, 2, 128, device="hpu", dtype=torch.bfloat16)
    ref_q, ref_k = apply_rope(q.transpose(1, 2), k.transpose(1, 2), freqs)
    ref_q = ref_q.transpose(1, 2)
    ref_k = ref_k.transpose(1, 2)

    got_q = torch.ops.hpu.rotary_pos_embedding(q.float(), sin, cos, None, 0, 1).to(q.dtype)
    got_k = torch.ops.hpu.rotary_pos_embedding(k.float(), sin, cos, None, 0, 1).to(k.dtype)
    torch.testing.assert_close(got_q.cpu().float(), ref_q.cpu().float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(got_k.cpu().float(), ref_k.cpu().float(), atol=2e-2, rtol=2e-2)
    assert (got_q.cpu().float() - ref_q.cpu().float()).abs().max().item() < 5e-3
    assert (got_k.cpu().float() - ref_k.cpu().float()).abs().max().item() < 5e-3


@pytest.mark.parametrize("bs", [1, 2])
@pytest.mark.parametrize("strict_mm", [False, True])
def test_compiled_block_parity_and_dynamic_seqlen(krea2_env, monkeypatch, bs, strict_mm):
    monkeypatch.setenv("COMFY_HPU_KREA2_STRICT_FP_MM", "1" if strict_mm else "0")
    block = _make_block(device="hpu")
    embedder = EmbedND(dim=64, theta=1000, axes_dim=[16, 24, 24])
    expected_mode = "strict_fp_mm" if strict_mm else "fp8"
    with torch.inference_mode():
        assert krea2_hpu.can_run_compiled_block(block, torch.empty(bs, 128, 256, device="hpu", dtype=torch.bfloat16), {}) == expected_mode

        for seqlen in (128, 192, 256):
            h_, w_ = 8, (seqlen - 64) // 8
            txtlen = seqlen - h_ * w_
            torch.manual_seed(20 + seqlen + bs)
            x = torch.randn(bs, seqlen, 256, device="hpu", dtype=torch.bfloat16) * 0.5
            tvec = torch.randn(bs, 1, 6 * 256, device="hpu", dtype=torch.bfloat16) * 0.1
            pos = torch.zeros(bs, seqlen, 3, device="hpu", dtype=torch.float32)
            pos[:, txtlen:, 1] = torch.arange(h_, device="hpu", dtype=torch.float32).repeat_interleave(w_)
            pos[:, txtlen:, 2] = torch.arange(w_, device="hpu", dtype=torch.float32).repeat(h_)
            freqs = embedder(pos)
            cos, sin = krea2_hpu.get_krea2_rope_cs(embedder, txtlen, h_, w_, torch.device("hpu"))
            pending = []
            got = krea2_hpu.run_compiled_block(block, x, tvec, cos, sin, expected_mode, pending)
            for ev in pending:
                ev.synchronize()
            ref = block(x, tvec, freqs, None)
            assert got.shape == ref.shape and got.dtype == ref.dtype
            assert torch.isfinite(got.cpu().float()).all()
            rel = (got.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm()
            assert rel.item() < 0.03, f"bs={bs} seqlen={seqlen} strict={strict_mm} rel={rel.item():.5f}"


def test_dynamo_explain_zero_graph_breaks(krea2_env):
    block = _make_block(device="hpu")
    bs, seqlen, dim, heads, kvheads = 1, 128, 256, 4, 1
    hd = dim // heads
    x = torch.randn(bs, seqlen, dim, device="hpu", dtype=torch.bfloat16) * 0.5
    tvec = torch.randn(bs, 1, 6 * dim, device="hpu", dtype=torch.bfloat16) * 0.1
    mod_lin = block.mod.lin
    prenorm_s = block.prenorm.scale.float()
    postnorm_s = block.postnorm.scale.float()
    qnorm_s = block.attn.qknorm.qnorm.scale.float()
    knorm_s = block.attn.qknorm.knorm.scale.float()
    divisor = krea2_hpu._fp8_divisor(0)
    cos = torch.ones(1, seqlen, 1, hd, device="hpu", dtype=torch.float32)
    sin = torch.zeros(1, seqlen, 1, hd, device="hpu", dtype=torch.float32)

    with torch.inference_mode():
        pre_args = (
            x, tvec, mod_lin, prenorm_s, 1e-5, divisor,
            block.attn.wq.weight._qdata, block.attn.wq.weight._params.scale,
            block.attn.wk.weight._qdata, block.attn.wk.weight._params.scale,
            block.attn.wv.weight._qdata, block.attn.wv.weight._params.scale,
            block.attn.gate.weight._qdata, block.attn.gate.weight._params.scale,
            qnorm_s, knorm_s, 1e-5, 1e-5, cos, sin, heads, kvheads,
        )
        for fn in (krea2_hpu._krea2_pre_fp8, krea2_hpu._krea2_pre_strict):
            exp = torch._dynamo.explain(fn)(*pre_args)
            assert exp.graph_break_count == 0, f"{fn.__name__} breaks={exp.break_reasons}"

        q, k, v, gate, pregate, postscale, postshift, postgate = krea2_hpu._krea2_pre_fp8(*pre_args)
        attn_out = torch.randn_like(q)
        post_args = (
            x, attn_out, gate, pregate, postscale, postshift, postgate,
            postnorm_s, 1e-5, divisor,
            block.attn.wo.weight._qdata, block.attn.wo.weight._params.scale,
            block.mlp.gate.weight._qdata, block.mlp.gate.weight._params.scale,
            block.mlp.up.weight._qdata, block.mlp.up.weight._params.scale,
            block.mlp.down.weight._qdata, block.mlp.down.weight._params.scale,
        )
        for fn in (krea2_hpu._krea2_post_fp8, krea2_hpu._krea2_post_strict):
            exp = torch._dynamo.explain(fn)(*post_args)
            assert exp.graph_break_count == 0, f"{fn.__name__} breaks={exp.break_reasons}"


def test_bypasses_and_extra_conds_5d(krea2_env, monkeypatch):
    block = _make_block(device="hpu")
    x = torch.randn(1, 128, 256, device="hpu", dtype=torch.bfloat16)

    # Env switches
    monkeypatch.setenv("COMFY_HPU_DISABLE_KREA2_OPT", "1")
    assert krea2_hpu.can_run_compiled_block(block, x, {}) is None
    monkeypatch.setenv("COMFY_HPU_DISABLE_KREA2_OPT", "0")
    monkeypatch.setenv("COMFY_HPU_KREA2_PHASE1_ONLY", "1")
    assert krea2_hpu.can_run_compiled_block(block, x, {}) is None
    monkeypatch.delenv("COMFY_HPU_KREA2_PHASE1_ONLY", raising=False)

    # Options, compiler flag, training flag
    for opt in ("patches", "patches_replace", "wrappers", "callbacks", "optimized_attention_override", "seamless_tiling", "torus"):
        assert krea2_hpu.can_run_compiled_block(block, x, {opt: True}) is None
    monkeypatch.setattr(args, "disable_comfy_compiler", True)
    assert krea2_hpu.can_run_compiled_block(block, x, {}) is None
    monkeypatch.setattr(args, "disable_comfy_compiler", False)
    monkeypatch.setattr(model_management, "in_training", True)
    assert krea2_hpu.can_run_compiled_block(block, x, {}) is None
    monkeypatch.setattr(model_management, "in_training", False)

    # Hooks & LoRA weight_function
    with torch.inference_mode():
        h = block.attn.wq.register_forward_hook(lambda m, i, o: o)
        try:
            assert krea2_hpu.can_run_compiled_block(block, x, {}) is None
        finally:
            h.remove()
        block.attn.wo.weight_function = [lambda w: w]
        assert krea2_hpu.can_run_compiled_block(block, x, {}) is None
        block.attn.wo.weight_function = []
        assert krea2_hpu.can_run_compiled_block(block, x, {}) == "fp8"
    # Grad enabled must bypass
    assert krea2_hpu.can_run_compiled_block(block, x, {}) is None

    # Krea2.extra_conds caching on 5D Wan21 latent + invalidation + txtfusion HPU execution
    dit = _make_mini_dit(device="hpu")
    wrapper = object.__new__(model_base.Krea2)
    torch.nn.Module.__init__(wrapper)
    wrapper.diffusion_model = dit
    wrapper.current_patcher = None
    wrapper.get_dtype_inference = lambda: torch.bfloat16
    wrapper.concat_cond = lambda **kw: None
    wrapper.encode_adm = lambda **kw: None
    wrapper.process_latent_in = lambda lat: lat

    cross_attn = torch.randn(1, 16, 2 * 128, dtype=torch.bfloat16, device="cpu")
    noise5d = torch.zeros(1, 16, 1, 16, 12, dtype=torch.bfloat16, device="cpu")
    with torch.inference_mode():
        out = wrapper.extra_conds(cross_attn=cross_attn, noise=noise5d, device=torch.device("hpu"))
        assert "prepared_context" in out and "prepared_rope" in out
        rope = out["prepared_rope"].cond
        assert rope["shape"] == (8, 6) and rope["txtlen"] == 16
        # Verify forward uses prepared_context/prepared_rope and matches uncached forward
        x5 = torch.randn(1, 16, 1, 16, 12, dtype=torch.bfloat16, device="hpu") * 0.5
        ts = torch.tensor([0.5], dtype=torch.bfloat16, device="hpu")
        c_h = cross_attn.to("hpu")
        got = dit._forward(x5, ts, c_h, prepared_context=out["prepared_context"].cond, prepared_rope=rope)
        ref = dit._forward(x5, ts, c_h)
        assert got.shape == (1, 16, 1, 16, 12)
        torch.testing.assert_close(got.cpu().float(), ref.cpu().float(), atol=1e-2, rtol=1e-2)

        # Invalidation when hooks or reference_latents or env switches are present
        out_ref = wrapper.extra_conds(cross_attn=cross_attn, noise=noise5d, device=torch.device("hpu"), reference_latents=[noise5d])
        assert "prepared_context" not in out_ref
        monkeypatch.setenv("COMFY_HPU_DISABLE_KREA2_OPT", "1")
        out_dis = wrapper.extra_conds(cross_attn=cross_attn, noise=noise5d, device=torch.device("hpu"))
        assert "prepared_context" not in out_dis


def _permute_v_all_lanes_cpu(v_fp8: torch.Tensor) -> torch.Tensor:
    kv, keys, dim = v_fp8.shape
    return v_fp8.view(kv, keys // 256, 2, 128, dim).permute(0, 1, 3, 2, 4).reshape(kv, keys, dim).contiguous()


def _merge_gqa_rmw_out(res: tuple, v_scales: torch.Tensor, queries: int, kv_heads: int) -> torch.Tensor:
    heads = res[0].shape[0]
    gqa = heads // kv_heads
    hd = res[0].shape[2]
    vs = v_scales.view(kv_heads, 1, 1, 1).float()
    if len(res) == 2:
        o0, s0 = res
        num = o0.float().view(kv_heads, gqa, queries, hd)
        den = s0[:, :queries].view(kv_heads, gqa, queries, 1)
        return (num * (vs / den)).to(o0.dtype).reshape(heads, queries, hd)
    o0, s0, m0, o1, s1, m1 = res
    s0, m0 = s0[:, :queries], m0[:, :queries]
    s1, m1 = s1[:, :queries], m1[:, :queries]
    mm = torch.maximum(m0, m1)
    w0 = torch.exp(m0 - mm)
    w1 = torch.exp(m1 - mm)
    num = (o0.float() * w0.unsqueeze(-1) + o1.float() * w1.unsqueeze(-1)).view(kv_heads, gqa, queries, hd)
    den = (w0 * s0 + w1 * s1).view(kv_heads, gqa, queries, 1)
    return (num * (vs / den)).to(o0.dtype).reshape(heads, queries, hd)


@pytest.mark.parametrize(
    "kv_len,expected_blocks",
    [
        (256, 1),
        (512, 1),
        (1828, 1),
        (4863, 1),
        (4864, 1),
        (4865, 1),
        (4932, 1),
        (8658, 1),
        (9032, 1),
        (13088, 1),
        (14336, 1),
        (14337, 2),
        (17220, 2),
        (29000, 3),
    ],
)
def test_gqa_rmw_layout_invariants(kv_len, expected_blocks):
    num_blocks, total_k_pad, blocks = hpu_attention.rmw_gqa_fp8_expmax_layout(kv_len)
    assert num_blocks == expected_blocks
    assert len(blocks) == expected_blocks
    assert total_k_pad == ((kv_len + 255) // 256) * 256
    assert sum(valid_b for _, valid_b, _ in blocks) == kv_len
    off = 0
    for idx, (b_off, valid_b, kb_pad) in enumerate(blocks):
        assert b_off == off
        assert 1 <= valid_b <= kb_pad <= 14336
        assert kb_pad % 256 == 0
        if idx < len(blocks) - 1:
            assert valid_b == kb_pad
        tile = hpu_attention._rmw_gqa_fp8_expmax_tile(kv_len, kb_pad)
        assert tile is not None and tile >= 24
        off += kb_pad
    assert off == total_k_pad
    assert hpu_attention.rmw_gqa_fp8_expmax_supported(kv_len, kv_len, 48, 12)


@pytest.mark.parametrize(
    "kv_len,expected_blocks,shift_second_half",
    [
        (4932, 1, False),
        (8658, 1, False),
        (13088, 1, False),
        (17220, 2, True),
    ],
)
def test_gqa_rmw_fp8_attention_accuracy_and_stress(krea2_env, kv_len, expected_blocks, shift_second_half):
    heads, kv_heads = 48, 12
    num_blocks, total_k_pad, _ = hpu_attention.rmw_gqa_fp8_expmax_layout(kv_len)
    assert num_blocks == expected_blocks
    pad = total_k_pad - kv_len
    torch.manual_seed(4040 + kv_len)
    q = (torch.randn((heads, kv_len, 128), dtype=torch.bfloat16) * 0.5).to("hpu")
    k = (torch.randn((kv_heads, kv_len, 128), dtype=torch.bfloat16) * 0.5).to("hpu")
    v = (torch.randn((kv_heads, kv_len, 128), dtype=torch.bfloat16) * 0.5).to("hpu")
    if shift_second_half:
        k[:, kv_len // 2 : kv_len // 2 + 16, :] = q[::4, :16, :] * 3.0

    qh = (q.float() * hpu_attention.QWEN_FP8_EXPMAX_Q_SCALE).to(torch.bfloat16).contiguous()
    if pad:
        z = torch.zeros((kv_heads, pad, 128), dtype=torch.bfloat16, device="hpu")
        kh = torch.cat((k, z), dim=1).contiguous()
        vp = torch.cat((v, z), dim=1).cpu().float()
    else:
        kh = k.contiguous()
        vp = v.cpu().float()
    vs = vp.abs().amax(dim=(-2, -1)).clamp_min(1e-12) / 240.0
    v_q = (vp / vs.view(kv_heads, 1, 1)).clamp(-240.0, 240.0).to(torch.float8_e4m3fn)
    vh_fp8 = _permute_v_all_lanes_cpu(v_q).to("hpu").contiguous()
    qh_s, kh_s, vh_s = qh.cpu().clone(), kh.cpu().clone(), vh_fp8.view(torch.uint8).cpu().clone()

    with torch.inference_mode():
        res = hpu_attention.rmw_gqa_fp8_expmax_attention_prepared(qh, kh, vh_fp8, kv_len)
        actual = _merge_gqa_rmw_out(res, vs.to("hpu"), kv_len, kv_heads).cpu().float()
        rt = hpu_attention._gqa_fp8_expmax_runtime()
        assert rt.last_num_blocks == expected_blocks
        assert rt.last_workspace <= 20 * 1024 * 1024
        assert torch.equal(qh.cpu(), qh_s)
        assert torch.equal(kh.cpu(), kh_s)
        assert torch.equal(vh_fp8.view(torch.uint8).cpu(), vh_s)
        assert torch.isfinite(actual).all()

        idx = torch.linspace(0, kv_len - 1, 64).long()
        q64 = q[:, idx].cpu().double()
        k64 = k.repeat_interleave(4, dim=0).cpu().double()
        v64 = v.repeat_interleave(4, dim=0).cpu().double()
        ref = torch.matmul(torch.softmax(torch.matmul(q64, k64.transpose(-1, -2)) / math.sqrt(128.0), dim=-1), v64).float()
        got = actual[:, idx]
        rrmse = float((got - ref).norm() / ref.norm())
        cos = float(F.cosine_similarity(got.flatten(), ref.flatten(), dim=0))
        assert rrmse < (0.035 if shift_second_half else 0.055), f"kv_len={kv_len} rrmse={rrmse:.5f}"
        assert cos > 0.9985, f"kv_len={kv_len} cos={cos:.6f}"

        # 24-iteration alternating-input async stress check (UAF / _InflightTracker safety).
        if kv_len == 4932:
            qh2 = (qh * -0.8).contiguous()
            ref_a = actual.clone()
            ref_b = _merge_gqa_rmw_out(
                hpu_attention.rmw_gqa_fp8_expmax_attention_prepared(qh2, kh, vh_fp8, kv_len),
                vs.to("hpu"), kv_len, kv_heads,
            ).cpu().float()
            assert not torch.equal(ref_a, ref_b)
            outs = []
            for i in range(24):
                r_i = hpu_attention.rmw_gqa_fp8_expmax_attention_prepared(qh if (i % 2 == 0) else qh2, kh, vh_fp8, kv_len)
                outs.append(_merge_gqa_rmw_out(r_i, vs.to("hpu"), kv_len, kv_heads))
            hpu_attention.release_inflight()
            for i, out_t in enumerate(outs):
                got_i = out_t.cpu().float()
                assert torch.isfinite(got_i).all()
                assert torch.equal(got_i, ref_a if (i % 2 == 0) else ref_b)


@pytest.mark.parametrize("strict_mm", [False, True])
def test_phase3_block_parity_and_dynamic_seqlen(krea2_env, monkeypatch, strict_mm):
    monkeypatch.setenv("COMFY_HPU_KREA2_STRICT_FP_MM", "1" if strict_mm else "0")
    block = _make_block(features=512, heads=4, kvheads=1, multiplier=2, device="hpu")
    embedder = EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])
    expected_mode = "strict_fp_mm" if strict_mm else "fp8"
    seq_cases = [1536, 1535, 1534, 1400, 1600, 1791, 1792, 1790, 2048, 1536]
    if not strict_mm:
        seq_cases.append(14592)

    with torch.inference_mode(), warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        for seqlen in seq_cases:
            h_, w_ = 16, 64
            txtlen = seqlen - h_ * w_
            assert txtlen >= 0
            torch.manual_seed(900 + seqlen)
            x = torch.randn(1, seqlen, 512, device="hpu", dtype=torch.bfloat16) * 0.5
            tvec = torch.randn(1, 1, 6 * 512, device="hpu", dtype=torch.bfloat16) * 0.1
            assert krea2_hpu.can_use_rmw_attention(block, x)
            pos = torch.zeros(1, seqlen, 3, device="hpu", dtype=torch.float32)
            pos[:, txtlen:, 1] = torch.arange(h_, device="hpu", dtype=torch.float32).repeat_interleave(w_)
            pos[:, txtlen:, 2] = torch.arange(w_, device="hpu", dtype=torch.float32).repeat(h_)
            cos, sin = krea2_hpu.get_krea2_rope_cs(embedder, txtlen, h_, w_, torch.device("hpu"))
            pending = []
            got = krea2_hpu.run_compiled_block(block, x, tvec, cos, sin, expected_mode, pending)
            for ev in pending:
                ev.synchronize()
            assert got.shape == x.shape and got.dtype == x.dtype
            assert torch.isfinite(got.cpu().float()).all()
            if seqlen in (1536, 1535, 1534, 1400, 14592):
                freqs = embedder(pos)
                ref = block(x, tvec, freqs, None)
                rel = float((got.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm())
                assert rel < 0.045, f"strict={strict_mm} seqlen={seqlen} rel={rel:.5f}"

        bad_warns = [
            str(w.message)
            for w in ws
            if "recompile_limit" in str(w.message).lower() or "batch_as_strided" in str(w.message).lower()
        ]
        assert bad_warns == [], f"Unexpected Dynamo warnings: {bad_warns}"


def test_dynamo_explain_zero_graph_breaks_phase3(krea2_env):
    block = _make_block(features=512, heads=4, kvheads=1, multiplier=2, device="hpu")
    seqlen, dim, heads, kvheads, k_pad = 1400, 512, 4, 1, 1536
    pad_len = k_pad - seqlen
    stat_stride = ((seqlen + 31) // 32) * 32
    x = torch.randn(1, seqlen, dim, device="hpu", dtype=torch.bfloat16) * 0.5
    tvec = torch.randn(1, 1, 6 * dim, device="hpu", dtype=torch.bfloat16) * 0.1
    mod_lin = block.mod.lin
    prenorm_s = block.prenorm.scale.float()
    postnorm_s = block.postnorm.scale.float()
    qnorm_s = block.attn.qknorm.qnorm.scale.float()
    knorm_s = block.attn.qknorm.knorm.scale.float()
    divisor = krea2_hpu._fp8_divisor(0)
    q_scale = krea2_hpu._q_scale_tensor(0)
    z_pad = krea2_hpu._zero_pad_kv(0, kvheads)[:, :pad_len]
    cos = torch.ones(1, seqlen, 1, 128, device="hpu", dtype=torch.float32)
    sin = torch.zeros(1, seqlen, 1, 128, device="hpu", dtype=torch.float32)

    with torch.inference_mode():
        pre_np_args = (
            x, tvec, mod_lin, prenorm_s, 1e-5, divisor, q_scale,
            block.attn.wq.weight._qdata, block.attn.wq.weight._params.scale,
            block.attn.wk.weight._qdata, block.attn.wk.weight._params.scale,
            block.attn.wv.weight._qdata, block.attn.wv.weight._params.scale,
            block.attn.gate.weight._qdata, block.attn.gate.weight._params.scale,
            qnorm_s, knorm_s, 1e-5, 1e-5, cos, sin, heads, kvheads,
        )
        for fn in (krea2_hpu._krea2_pre_rmw_nopad_fp8, krea2_hpu._krea2_pre_rmw_nopad_strict):
            exp = torch._dynamo.explain(fn)(*pre_np_args)
            assert exp.graph_break_count == 0, f"{fn.__name__} breaks={exp.break_reasons}"

        pre_pad_args = pre_np_args + (z_pad,)
        for fn in (krea2_hpu._krea2_pre_rmw_pad_fp8, krea2_hpu._krea2_pre_rmw_pad_strict):
            exp = torch._dynamo.explain(fn)(*pre_pad_args)
            assert exp.graph_break_count == 0, f"{fn.__name__} breaks={exp.break_reasons}"

        _, _, v_fp8_lin, v_scales, gate, pregate, postscale, postshift, postgate = krea2_hpu._krea2_pre_rmw_pad_fp8(*pre_pad_args)
        v_blks = v_fp8_lin.view(kvheads, k_pad // 256, 2, 128, 128)
        exp_pv = torch._dynamo.explain(krea2_hpu._permute_v_all_lanes)(v_blks)
        assert exp_pv.graph_break_count == 0, f"_permute_v_all_lanes breaks={exp_pv.break_reasons}"

        o0 = torch.randn(heads, seqlen, 128, device="hpu", dtype=torch.bfloat16)
        s0 = torch.rand(heads, stat_stride, device="hpu", dtype=torch.float32) + 1.0
        m0 = torch.randn(heads, stat_stride, device="hpu", dtype=torch.float32)
        post_w = (
            postnorm_s, 1e-5, divisor,
            block.attn.wo.weight._qdata, block.attn.wo.weight._params.scale,
            block.mlp.gate.weight._qdata, block.mlp.gate.weight._params.scale,
            block.mlp.up.weight._qdata, block.mlp.up.weight._params.scale,
            block.mlp.down.weight._qdata, block.mlp.down.weight._params.scale,
            heads, kvheads,
        )
        post1_args = (x, o0, s0, v_scales, gate, pregate, postscale, postshift, postgate) + post_w
        for fn in (krea2_hpu._krea2_post_rmw_1blk_fp8, krea2_hpu._krea2_post_rmw_1blk_strict):
            exp = torch._dynamo.explain(fn)(*post1_args)
            assert exp.graph_break_count == 0, f"{fn.__name__} breaks={exp.break_reasons}"

        post2_args = (x, o0, s0, m0, o0, s0, m0, v_scales, gate, pregate, postscale, postshift, postgate) + post_w
        for fn in (krea2_hpu._krea2_post_rmw_2blk_fp8, krea2_hpu._krea2_post_rmw_2blk_strict):
            exp = torch._dynamo.explain(fn)(*post2_args)
            assert exp.graph_break_count == 0, f"{fn.__name__} breaks={exp.break_reasons}"


def test_phase3_env_disable_and_bs2_fallback(krea2_env, monkeypatch):
    block = _make_block(features=512, heads=4, kvheads=1, multiplier=2, device="hpu")
    embedder = EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])
    seqlen, h_, w_ = 1536, 16, 64
    txtlen = seqlen - h_ * w_
    x1 = torch.randn(1, seqlen, 512, device="hpu", dtype=torch.bfloat16) * 0.5
    x2 = torch.randn(2, seqlen, 512, device="hpu", dtype=torch.bfloat16) * 0.5
    tvec1 = torch.randn(1, 1, 6 * 512, device="hpu", dtype=torch.bfloat16) * 0.1
    tvec2 = torch.randn(2, 1, 6 * 512, device="hpu", dtype=torch.bfloat16) * 0.1
    cos, sin = krea2_hpu.get_krea2_rope_cs(embedder, txtlen, h_, w_, torch.device("hpu"))

    monkeypatch.setattr(hpu_attention, "rmw_gqa_fp8_expmax_attention_prepared", lambda *a, **kw: pytest.fail("must bypass RMW"))
    with torch.inference_mode():
        # bs=2 must bypass RMW to Phase 2 FusedSDPA.
        assert not krea2_hpu.can_use_rmw_attention(block, x2)
        pending = []
        out2 = krea2_hpu.run_compiled_block(block, x2, tvec2, cos, sin, "fp8", pending)
        for ev in pending:
            ev.synchronize()
        assert out2.shape == x2.shape and torch.isfinite(out2.cpu().float()).all()

        # COMFY_HPU_KREA2_DISABLE_RMW_ATTN=1 must bypass RMW to Phase 2 FusedSDPA.
        monkeypatch.setenv("COMFY_HPU_KREA2_DISABLE_RMW_ATTN", "1")
        assert not krea2_hpu.can_use_rmw_attention(block, x1)
        pending = []
        out1 = krea2_hpu.run_compiled_block(block, x1, tvec1, cos, sin, "fp8", pending)
        for ev in pending:
            ev.synchronize()
        assert out1.shape == x1.shape and torch.isfinite(out1.cpu().float()).all()


def test_phase3_extreme_qknorm_block_fallback(krea2_env, monkeypatch):
    block = _make_block(features=512, heads=4, kvheads=1, multiplier=2, device="hpu")
    embedder = EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])
    seqlen, h_, w_ = 1536, 16, 64
    txtlen = seqlen - h_ * w_
    torch.manual_seed(777)
    x = torch.randn(1, seqlen, 512, device="hpu", dtype=torch.bfloat16) * 0.5
    tvec = torch.randn(1, 1, 6 * 512, device="hpu", dtype=torch.bfloat16) * 0.1
    pos = torch.zeros(1, seqlen, 3, device="hpu", dtype=torch.float32)
    pos[:, txtlen:, 1] = torch.arange(h_, device="hpu", dtype=torch.float32).repeat_interleave(w_)
    pos[:, txtlen:, 2] = torch.arange(w_, device="hpu", dtype=torch.float32).repeat(h_)
    freqs = embedder(pos)
    cos, sin = krea2_hpu.get_krea2_rope_cs(embedder, txtlen, h_, w_, torch.device("hpu"))

    monkeypatch.setattr(hpu_attention, "rmw_gqa_fp8_expmax_attention_prepared", lambda *a, **kw: pytest.fail("must fall back on extreme QK-norm"))
    with torch.inference_mode():
        assert krea2_hpu.can_use_rmw_attention(block, x)
        for fill_val in (50.0, 5.0):
            block.attn.qknorm.qnorm.scale.fill_(fill_val)
            block.attn.qknorm.knorm.scale.fill_(fill_val)
            assert not krea2_hpu.can_use_rmw_attention(block, x), f"expected fallback for scale={fill_val}"
            pending = []
            got = krea2_hpu.run_compiled_block(block, x, tvec, cos, sin, "fp8", pending)
            for ev in pending:
                ev.synchronize()
            assert torch.isfinite(got.cpu().float()).all()
            # Must match explicit Phase 2 FusedSDPA fallback (arg-max at scale=50 amplifies FP8 Q/K rounding vs eager).
            monkeypatch.setenv("COMFY_HPU_KREA2_DISABLE_RMW_ATTN", "1")
            pending_ref = []
            ref_p2 = krea2_hpu.run_compiled_block(block, x, tvec, cos, sin, "fp8", pending_ref)
            for ev in pending_ref:
                ev.synchronize()
            monkeypatch.setenv("COMFY_HPU_KREA2_DISABLE_RMW_ATTN", "0")
            torch.testing.assert_close(got.cpu().float(), ref_p2.cpu().float(), atol=1e-4, rtol=1e-4)

        # Restoring normal scales must invalidate the _version cache and re-enable RMW.
        block.attn.qknorm.qnorm.scale.fill_(0.05)
        block.attn.qknorm.knorm.scale.fill_(0.05)
        assert krea2_hpu.can_use_rmw_attention(block, x)

        # Inference-mode tensors do not track _version; gate must handle them without raising.
        block.attn.qknorm.qnorm.scale = torch.nn.Parameter(torch.full_like(block.attn.qknorm.qnorm.scale, 50.0), requires_grad=False)
        block.attn.qknorm.knorm.scale = torch.nn.Parameter(torch.full_like(block.attn.qknorm.knorm.scale, 50.0), requires_grad=False)
        assert block.attn.qknorm.qnorm.scale.is_inference()
        assert not krea2_hpu.can_use_rmw_attention(block, x)
        block.attn.qknorm.qnorm.scale = torch.nn.Parameter(torch.full_like(block.attn.qknorm.qnorm.scale, 0.05), requires_grad=False)
        block.attn.qknorm.knorm.scale = torch.nn.Parameter(torch.full_like(block.attn.qknorm.knorm.scale, 0.05), requires_grad=False)
        assert krea2_hpu.can_use_rmw_attention(block, x)


def _require_krea2_tpc():
    from comfy.text_encoders import hpu_qwen35_tpc as tpc

    if not tpc.available:
        pytest.skip("Krea2 TPC library not built / not in GC_KERNEL_PATH")
    return tpc


@pytest.mark.parametrize("has_res", [0, 1])
@pytest.mark.parametrize("dim", [512, 6144])
def test_phase4_tpc_res_adaln_quant_parity(krea2_env, has_res, dim):
    tpc = _require_krea2_tpc()
    rows = 128
    torch.manual_seed(1400 + dim + has_res)
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device="hpu") * 0.8
    res = torch.randn(rows, dim, dtype=torch.bfloat16, device="hpu") * 0.5
    gate = torch.randn(dim, dtype=torch.bfloat16, device="hpu") * 0.3
    eff_scale = torch.randn(dim, dtype=torch.bfloat16, device="hpu") * 0.3 + 1.0
    shift = torch.randn(dim, dtype=torch.bfloat16, device="hpu") * 0.2
    eps = 1e-5
    with torch.inference_mode():
        ox, oq, os_ = tpc.krea2_res_adaln_quant(x, res, gate, eff_scale, shift, has_res, eps)
        mid = (x.cpu().float() + res.cpu().float() * gate.cpu().float()) if has_res else x.cpu().float()
        if has_res:
            mid_bf = mid.to(torch.bfloat16).float()
            ox_rr = float((ox.cpu().float() - mid_bf).norm() / mid_bf.norm())
            assert ox_rr < 2e-3
        else:
            assert tuple(ox.shape) == (1, 1)
        h_ref = F.rms_norm(mid, (dim,), eps=eps) * eff_scale.cpu().float() + shift.cpu().float()
        got_d = oq.cpu().float() * os_.cpu().unsqueeze(-1)
        assert torch.isfinite(got_d).all()
        rr = float((got_d - h_ref).norm() / h_ref.norm())
        cos = float(F.cosine_similarity(got_d.flatten(), h_ref.flatten(), dim=0))
        assert rr < 0.035, f"has_res={has_res} dim={dim} rrmse={rr:.5f}"
        assert cos > 0.999, f"has_res={has_res} dim={dim} cos={cos:.6f}"


@pytest.mark.parametrize(
    "seqlen,heads,kvheads,pad_align",
    [
        (16, 48, 12, 256),
        (17, 48, 12, 256),
        (256, 48, 12, 256),
        (1400, 48, 12, 1),
        (1400, 48, 12, 256),
        (33, 5, 3, 256),
    ],
)
def test_phase4_tpc_gqa_qk_rope_parity(krea2_env, seqlen, heads, kvheads, pad_align):
    tpc = _require_krea2_tpc()
    torch.manual_seed(2400 + seqlen + heads * 7 + pad_align)
    q = torch.randn(seqlen, heads * 128, dtype=torch.bfloat16, device="hpu")
    k = torch.randn(seqlen, kvheads * 128, dtype=torch.bfloat16, device="hpu")
    qw = torch.randn(128, dtype=torch.bfloat16, device="hpu") * 0.2
    kw = torch.randn(128, dtype=torch.bfloat16, device="hpu") * 0.2
    ang = torch.randn(seqlen, 64, dtype=torch.float32, device="hpu")
    pe = torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1).contiguous()
    eps, q_scale = 1e-5, 0.5
    with torch.inference_mode():
        gq, gk = tpc.krea2_gqa_qk_rope_fp8(q, k, qw, kw, pe, heads, kvheads, pad_align, eps, q_scale)
        k_pad = ((seqlen + pad_align - 1) // pad_align) * pad_align
        assert tuple(gq.shape) == (heads, seqlen, 128)
        assert tuple(gk.shape) == (kvheads, k_pad, 128)
        assert torch.isfinite(gq.cpu().float()).all() and torch.isfinite(gk.cpu().float()).all()
        qf = q.cpu().view(seqlen, heads, 128).float()
        kf = k.cpu().view(seqlen, kvheads, 128).float()
        qn = qf * torch.rsqrt((qf * qf).mean(-1, keepdim=True) + eps) * ((qw.cpu().float() + 1.0) * q_scale)
        kn = kf * torch.rsqrt((kf * kf).mean(-1, keepdim=True) + eps) * (kw.cpu().float() + 1.0)
        c = pe.cpu()[:, :64].unsqueeze(1)
        s = pe.cpu()[:, 64:].unsqueeze(1)
        qe, qo = qn[..., 0::2], qn[..., 1::2]
        ke, ko = kn[..., 0::2], kn[..., 1::2]
        rq = torch.stack((qe * c - qo * s, qo * c + qe * s), dim=-1).flatten(-2).transpose(0, 1)
        rk = torch.stack((ke * c - ko * s, ko * c + ke * s), dim=-1).flatten(-2).transpose(0, 1)
        q_rr = float((gq.cpu().float() - rq).norm() / rq.norm())
        k_rr = float((gk[:, :seqlen].cpu().float() - rk).norm() / rk.norm())
        assert q_rr < 3e-3 and k_rr < 3e-3, f"q_rr={q_rr:.6f} k_rr={k_rr:.6f}"
        if k_pad > seqlen:
            assert float(gk[:, seqlen:].cpu().abs().max()) == 0.0


@pytest.mark.parametrize("seqlen", [16, 256, 1400])
def test_phase4_tpc_gqa_v_quant_bit_exact(krea2_env, seqlen):
    tpc = _require_krea2_tpc()
    kvheads = 12
    k_pad = ((seqlen + 255) // 256) * 256
    torch.manual_seed(3400 + seqlen)
    v = torch.randn(seqlen, kvheads * 128, dtype=torch.bfloat16, device="hpu") * 2.0
    v_scales_1d = (v.view(seqlen, kvheads, 128).abs().amax(dim=(0, 2)).float().clamp_min(1e-12) / 240.0)
    v_scales = v_scales_1d.unsqueeze(-1).expand(kvheads, 64).contiguous()
    with torch.inference_mode():
        got = tpc.krea2_gqa_v_quant_fp8(v, v_scales, kvheads, 8)
        assert tuple(got.shape) == (kvheads, k_pad // 2, 256)
        vh = v.view(seqlen, kvheads, 128).transpose(0, 1)
        if k_pad > seqlen:
            z = torch.zeros((kvheads, k_pad - seqlen, 128), dtype=torch.bfloat16, device="hpu")
            vh = torch.cat((vh, z), dim=1)
        inv_s_bf = (1.0 / v_scales_1d).to(torch.bfloat16).view(kvheads, 1, 1)
        v_scaled = vh * inv_s_bf
        v_fp8_lin = torch.ops.hpu.cast_to_fp8_v2(
            v_scaled, torch.tensor(1.0, dtype=torch.float32, device="hpu"), False, False, torch.float8_e4m3fn
        )[0]
        ref = krea2_hpu._permute_v_all_lanes(v_fp8_lin.view(kvheads, k_pad // 256, 2, 128, 128))
        diff = (got.view(kvheads, k_pad, 128).view(torch.uint8).cpu().int() - ref.view(torch.uint8).cpu().int()).abs()
        assert int(diff.max().item()) == 0, f"seqlen={seqlen} max_u8_diff={int(diff.max().item())}"


@pytest.mark.parametrize("has_sum", [0, 1])
@pytest.mark.parametrize("heads,kvheads,gate_amp", [(4, 1, 3.0), (48, 12, 3.0), (48, 12, 15.0)])
def test_phase4_tpc_hnd_gate_quant_parity(krea2_env, has_sum, heads, kvheads, gate_amp):
    tpc = _require_krea2_tpc()
    rows = 128
    stat_stride = 128
    gqa = heads // kvheads
    torch.manual_seed(4400 + heads + has_sum + int(gate_amp))
    attn = torch.randn(heads, rows, 128, dtype=torch.bfloat16, device="hpu")
    gate = torch.randn(rows, heads * 128, dtype=torch.bfloat16, device="hpu") * gate_amp
    vs = torch.rand(kvheads, 64, dtype=torch.float32, device="hpu") * 0.05 + 0.001
    sm = torch.rand(heads, stat_stride, dtype=torch.float32, device="hpu") * 200.0 + 1.0
    with torch.inference_mode():
        oq, os_ = tpc.krea2_hnd_gate_quant_fp8(attn, gate, vs, sm, heads, kvheads, has_sum)
        af = attn.cpu().transpose(0, 1).reshape(rows, heads, 128).double()
        gf = gate.cpu().view(rows, heads, 128).double()
        y = af * torch.sigmoid(gf)
        if has_sum:
            vs_h = vs.cpu()[:, 0].double().repeat_interleave(gqa).view(1, heads, 1)
            sm_h = sm.cpu()[:, :rows].transpose(0, 1).double().clamp_min(1e-12).view(rows, heads, 1)
            y = y * (vs_h / sm_h)
        y = y.reshape(rows, heads * 128)
        rs = y.abs().amax(-1).clamp_min(1e-12) / 240.0
        got_d = oq.cpu().float() * os_.cpu().unsqueeze(-1)
        assert torch.isfinite(got_d).all()
        rr = float((got_d - y.float()).norm() / y.float().norm())
        cos = float(F.cosine_similarity(got_d.flatten(), y.float().flatten(), dim=0))
        sr = float(((os_.cpu() - rs.float()).abs() / rs.float().clamp_min(1e-12)).max())
        assert rr < 0.035, f"has_sum={has_sum} heads={heads} amp={gate_amp} rrmse={rr:.5f}"
        assert cos > 0.999 and sr < 0.02, f"cos={cos:.6f} scale_max_rel={sr:.4%}"


def test_phase4_residual_chain_with_fallback_block(krea2_env):
    _require_krea2_tpc()
    b0 = _make_block(features=512, heads=4, kvheads=1, multiplier=2, device="hpu")
    b1 = _make_block(features=512, heads=4, kvheads=1, multiplier=2, device="hpu")
    b2 = _make_block(features=512, heads=4, kvheads=1, multiplier=2, device="hpu")
    embedder = EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])
    seqlen, h_, w_ = 1400, 16, 64
    txtlen = seqlen - h_ * w_
    torch.manual_seed(5400)
    x = torch.randn(1, seqlen, 512, device="hpu", dtype=torch.bfloat16) * 0.4
    tvec = torch.randn(1, 1, 6 * 512, device="hpu", dtype=torch.bfloat16) * 0.1
    pos = torch.zeros(1, seqlen, 3, device="hpu", dtype=torch.float32)
    pos[:, txtlen:, 1] = torch.arange(h_, device="hpu", dtype=torch.float32).repeat_interleave(w_)
    pos[:, txtlen:, 2] = torch.arange(w_, device="hpu", dtype=torch.float32).repeat(h_)
    freqs = embedder(pos)
    cos, sin, pe_cs = krea2_hpu.get_krea2_rope_tables(embedder, txtlen, h_, w_, torch.device("hpu"))
    with torch.inference_mode():
        # Reference eager 3-block pass
        ref = b2(b1(b0(x, tvec, freqs, None), tvec, freqs, None), tvec, freqs, None)
        # TPC b0 (deferred) -> flush -> fallback b1 (non-TPC) -> TPC b2 (deferred) -> final flush
        pending = []
        assert krea2_hpu.can_use_tpc_kernels(b0, x, "fp8", pe_cs)
        _, deferred = krea2_hpu.run_compiled_block_tpc(b0, x, tvec, pe_cs, pending, deferred_res=None, allow_defer=True)
        mid = krea2_hpu.flush_deferred_residual(deferred)
        mid = b1(mid, tvec, freqs, None)
        _, deferred2 = krea2_hpu.run_compiled_block_tpc(b2, mid, tvec, pe_cs, pending, deferred_res=None, allow_defer=True)
        got = krea2_hpu.flush_deferred_residual(deferred2)
        for ev in pending:
            ev.synchronize()
        assert torch.isfinite(got.cpu().float()).all()
        rel = float((got.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm())
        assert rel < 0.06, f"chain-with-fallback rel={rel:.5f}"

        # Pure 3-block TPC chained pass (b0 -> b1 -> b2 -> flush)
        _, d0 = krea2_hpu.run_compiled_block_tpc(b0, x, tvec, pe_cs, pending, deferred_res=None, allow_defer=True)
        _, d1 = krea2_hpu.run_compiled_block_tpc(b1, x, tvec, pe_cs, pending, deferred_res=d0, allow_defer=True)
        _, d2 = krea2_hpu.run_compiled_block_tpc(b2, x, tvec, pe_cs, pending, deferred_res=d1, allow_defer=True)
        got_c = krea2_hpu.flush_deferred_residual(d2)
        for ev in pending:
            ev.synchronize()
        assert torch.isfinite(got_c.cpu().float()).all()
        rel_c = float((got_c.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm())
        assert rel_c < 0.06, f"pure-chain rel={rel_c:.5f}"


def test_dynamo_explain_zero_graph_breaks_phase4(krea2_env):
    _require_krea2_tpc()
    block = _make_block(features=512, heads=4, kvheads=1, multiplier=2, device="hpu")
    seqlen, dim, heads, kvheads = 1400, 512, 4, 1
    stat_stride = ((seqlen + 31) // 32) * 32
    x2d = torch.randn(seqlen, dim, device="hpu", dtype=torch.bfloat16) * 0.5
    p_mid = torch.randn(seqlen, dim, device="hpu", dtype=torch.bfloat16) * 0.5
    p_mlp = torch.randn(seqlen, dim, device="hpu", dtype=torch.bfloat16) * 0.5
    p_gate = torch.randn(dim, device="hpu", dtype=torch.bfloat16) * 0.2
    tvec = torch.randn(1, 1, 6 * dim, device="hpu", dtype=torch.bfloat16) * 0.1
    mod_lin = block.mod.lin
    prenorm_s = block.prenorm.scale.to(torch.bfloat16).contiguous()
    postnorm_s = block.postnorm.scale.to(torch.bfloat16).contiguous()
    qnorm_s = block.attn.qknorm.qnorm.scale.to(torch.bfloat16).contiguous()
    knorm_s = block.attn.qknorm.knorm.scale.to(torch.bfloat16).contiguous()
    divisor = krea2_hpu._fp8_divisor(0)
    pe_cs = torch.randn(seqlen, 128, device="hpu", dtype=torch.float32)

    with torch.inference_mode():
        pre_w = (
            block.attn.wq.weight._qdata, block.attn.wq.weight._params.scale,
            block.attn.wk.weight._qdata, block.attn.wk.weight._params.scale,
            block.attn.wv.weight._qdata, block.attn.wv.weight._params.scale,
            block.attn.gate.weight._qdata, block.attn.gate.weight._params.scale,
        )
        init_args = (x2d, tvec, mod_lin, prenorm_s, 1e-5, divisor, *pre_w, qnorm_s, knorm_s, 1e-5, pe_cs, heads, kvheads)
        chain_args = (p_mid, p_mlp, p_gate, tvec, mod_lin, prenorm_s, 1e-5, divisor, *pre_w, qnorm_s, knorm_s, 1e-5, pe_cs, heads, kvheads)
        for fn in (krea2_hpu._krea2_pre_tpc_rmw_init, krea2_hpu._krea2_pre_tpc_sdpa_init):
            exp = torch._dynamo.explain(fn)(*init_args)
            assert exp.graph_break_count == 0, f"{fn.__name__} breaks={exp.break_reasons}"
        for fn in (krea2_hpu._krea2_pre_tpc_rmw_chain, krea2_hpu._krea2_pre_tpc_sdpa_chain):
            exp = torch._dynamo.explain(fn)(*chain_args)
            assert exp.graph_break_count == 0, f"{fn.__name__} breaks={exp.break_reasons}"

        x_cur, _, _, _, v_scales, gate, pregate, postscale, postshift, postgate = krea2_hpu._krea2_pre_tpc_rmw_init(*init_args)
        o0 = torch.randn(heads, seqlen, 128, device="hpu", dtype=torch.bfloat16)
        s0 = torch.rand(heads, stat_stride, device="hpu", dtype=torch.float32) + 1.0
        m0 = torch.randn(heads, stat_stride, device="hpu", dtype=torch.float32)
        post_w = (
            postnorm_s, 1e-5, divisor,
            block.attn.wo.weight._qdata, block.attn.wo.weight._params.scale,
            block.mlp.gate.weight._qdata, block.mlp.gate.weight._params.scale,
            block.mlp.up.weight._qdata, block.mlp.up.weight._params.scale,
            block.mlp.down.weight._qdata, block.mlp.down.weight._params.scale,
            heads, kvheads,
        )
        exp1 = torch._dynamo.explain(krea2_hpu._krea2_post_tpc_rmw_1blk)(x_cur, o0, s0, v_scales, gate, pregate, postscale, postshift, postgate, *post_w)
        assert exp1.graph_break_count == 0, f"_krea2_post_tpc_rmw_1blk breaks={exp1.break_reasons}"
        exp2 = torch._dynamo.explain(krea2_hpu._krea2_post_tpc_rmw_2blk)(x_cur, o0, s0, m0, o0, s0, m0, v_scales, gate, pregate, postscale, postshift, postgate, *post_w)
        assert exp2.graph_break_count == 0, f"_krea2_post_tpc_rmw_2blk breaks={exp2.break_reasons}"
        exp_s = torch._dynamo.explain(krea2_hpu._krea2_post_tpc_sdpa)(
            x_cur, o0, krea2_hpu._dummy_v_scales(0, kvheads), krea2_hpu._dummy_sum_in(0, heads),
            gate, pregate, postscale, postshift, postgate, *post_w,
        )
        assert exp_s.graph_break_count == 0, f"_krea2_post_tpc_sdpa breaks={exp_s.break_reasons}"


def test_phase4_dynamic_seqlen_sweep(krea2_env):
    _require_krea2_tpc()
    block = _make_block(features=512, heads=4, kvheads=1, multiplier=2, device="hpu")
    embedder = EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])
    seq_cases = [1400, 1534, 1535, 1536, 1791, 1792, 2048, 14592]
    with torch.inference_mode(), warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        for seqlen in seq_cases:
            h_, w_ = 16, 64
            txtlen = seqlen - h_ * w_
            torch.manual_seed(6400 + seqlen)
            x = torch.randn(1, seqlen, 512, device="hpu", dtype=torch.bfloat16) * 0.4
            tvec = torch.randn(1, 1, 6 * 512, device="hpu", dtype=torch.bfloat16) * 0.1
            _, _, pe_cs = krea2_hpu.get_krea2_rope_tables(embedder, txtlen, h_, w_, torch.device("hpu"))
            assert krea2_hpu.can_use_tpc_kernels(block, x, "fp8", pe_cs)
            pending = []
            got, _ = krea2_hpu.run_compiled_block_tpc(block, x, tvec, pe_cs, pending, deferred_res=None, allow_defer=False)
            for ev in pending:
                ev.synchronize()
            assert got.shape == x.shape and torch.isfinite(got.cpu().float()).all()
            if seqlen in (1400, 1535, 1536, 14592):
                pos = torch.zeros(1, seqlen, 3, device="hpu", dtype=torch.float32)
                pos[:, txtlen:, 1] = torch.arange(h_, device="hpu", dtype=torch.float32).repeat_interleave(w_)
                pos[:, txtlen:, 2] = torch.arange(w_, device="hpu", dtype=torch.float32).repeat(h_)
                ref = block(x, tvec, embedder(pos), None)
                rel = float((got.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm())
                assert rel < 0.055, f"phase4 seqlen={seqlen} rel={rel:.5f}"

        bad_warns = [
            str(w.message)
            for w in ws
            if "recompile_limit" in str(w.message).lower() or "batch_as_strided" in str(w.message).lower()
        ]
        assert bad_warns == [], f"Unexpected Dynamo warnings: {bad_warns}"


def test_phase4_env_fallbacks_and_bs2(krea2_env, monkeypatch):
    _require_krea2_tpc()
    block = _make_block(features=512, heads=4, kvheads=1, multiplier=2, device="hpu")
    embedder = EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])
    seqlen, h_, w_ = 1536, 16, 64
    txtlen = seqlen - h_ * w_
    x1 = torch.randn(1, seqlen, 512, device="hpu", dtype=torch.bfloat16) * 0.4
    x2 = torch.randn(2, seqlen, 512, device="hpu", dtype=torch.bfloat16) * 0.4
    tvec1 = torch.randn(1, 1, 6 * 512, device="hpu", dtype=torch.bfloat16) * 0.1
    _, _, pe_cs = krea2_hpu.get_krea2_rope_tables(embedder, txtlen, h_, w_, torch.device("hpu"))

    with torch.inference_mode():
        assert krea2_hpu.can_use_tpc_kernels(block, x1, "fp8", pe_cs)
        assert not krea2_hpu.can_use_tpc_kernels(block, x2, "fp8", pe_cs)
        assert not krea2_hpu.can_use_tpc_kernels(block, x1, "strict_fp_mm", pe_cs)

        monkeypatch.setenv("COMFY_HPU_KREA2_DISABLE_TPC_KERNELS", "1")
        assert not krea2_hpu.can_use_tpc_kernels(block, x1, "fp8", pe_cs)
        monkeypatch.setenv("COMFY_HPU_KREA2_DISABLE_TPC_KERNELS", "0")

        orig_tpc = krea2_hpu._hpu_tpc
        monkeypatch.setattr(krea2_hpu, "_hpu_tpc", None)
        assert not krea2_hpu.can_use_tpc_kernels(block, x1, "fp8", pe_cs)
        monkeypatch.setattr(krea2_hpu, "_hpu_tpc", orig_tpc)

        monkeypatch.setenv("COMFY_HPU_KREA2_DISABLE_RMW_ATTN", "1")
        monkeypatch.setattr(hpu_attention, "rmw_gqa_fp8_expmax_attention_prepared", lambda *a, **kw: pytest.fail("must bypass RMW"))
        pending = []
        got, _ = krea2_hpu.run_compiled_block_tpc(block, x1, tvec1, pe_cs, pending, deferred_res=None, allow_defer=False)
        for ev in pending:
            ev.synchronize()
        assert got.shape == x1.shape and torch.isfinite(got.cpu().float()).all()


def _make_mini_krea2_config(features=256, txtdim=128):
    from comfy import supported_models

    cfg = supported_models.Krea2(
        {
            "image_model": "krea2",
            "features": features,
            "tdim": 64,
            "txtdim": txtdim,
            "heads": 4,
            "kvheads": 1,
            "multiplier": 2,
            "layers": 1,
            "patch": 2,
            "channels": 16,
            "bias": False,
            "theta": 1000,
            "txtlayers": 2,
            "txtheads": 4,
            "txtkvheads": 2,
        }
    )
    return cfg


def _make_mini_dit_float_sd(features=256, heads=4, kvheads=1, multiplier=2, txtdim=128, seed=202):
    torch.manual_seed(seed)
    tmp_dit = krea2_model.SingleStreamDiT(
        features=features, tdim=64, txtdim=txtdim, heads=heads, kvheads=kvheads, multiplier=multiplier,
        layers=1, patch=2, channels=16, bias=False, theta=1000, txtlayers=2,
        txtheads=4, txtkvheads=2, device="cpu", dtype=torch.bfloat16, operations=ops.disable_weight_init,
    )
    sd = {}
    for name, p in tmp_dit.named_parameters():
        if name.endswith(".scale"):
            sd[name] = torch.randn(p.shape, dtype=torch.bfloat16) * 0.05
        elif p.ndim == 2:
            sd[name] = torch.randn(p.shape, dtype=torch.bfloat16) * 0.04
        else:
            sd[name] = torch.randn(p.shape, dtype=torch.bfloat16) * 0.02
    return sd


def test_e4m3_pow2_scale_lossless_and_gt240():
    for amax in (0.75, 1.25, 1.875, 3.5, 52.0):
        torch.manual_seed(int(amax * 100))
        raw = (torch.randn(1024, 512) * (amax * 0.08)).clamp(-amax, amax).to(torch.float8_e4m3fn)
        raw[0, 0] = torch.tensor(amax, dtype=torch.float8_e4m3fn)
        q_c, s_c = quant_ops.hpu_e4m3_pow2_scale_for_gaudi2(raw, _use_c=True)
        q_np, s_np = quant_ops.hpu_e4m3_pow2_scale_for_gaudi2(raw, _use_c=False)
        assert torch.equal(q_c.view(torch.uint8), q_np.view(torch.uint8))
        assert float(s_c.item()) == float(s_np.item())
        assert float(q_c.float().abs().max().item()) <= 224.0
        # Exact bit-for-bit lossless reconstruction for amax <= 224.0
        rec = q_c.float() * s_c
        assert float((rec - raw.float()).abs().max().item()) == 0.0
        mag = q_c.view(torch.uint8) & 0x7F
        assert int(((mag > 0) & (mag < 8)).sum().item()) == 0 or amax <= 52.0

    # Above 240.0 must halve safely into <= 224.0
    hi = torch.tensor([448.0, -448.0, 256.0, 1.0, 0.0], dtype=torch.float8_e4m3fn)
    q_hi, s_hi = quant_ops.hpu_e4m3_pow2_scale_for_gaudi2(hi)
    assert float(q_hi.float().abs().max().item()) <= 224.0
    assert float(s_hi.item()) == 2.0

    # All-zero tensor
    z = torch.zeros(16, 16, dtype=torch.float8_e4m3fn)
    q_z, s_z = quant_ops.hpu_e4m3_pow2_scale_for_gaudi2(z)
    assert float(s_z.item()) == 1.0 and int(q_z.view(torch.uint8).sum().item()) == 0


def test_int8_to_e4m3_direct_256_parity():
    all_i8 = torch.arange(-128, 128, dtype=torch.int8)
    q_c = quant_ops.hpu_int8_to_e4m3_direct(all_i8, _use_c=True)
    q_np = quant_ops.hpu_int8_to_e4m3_direct(all_i8, _use_c=False)
    ref = all_i8.float().to(torch.float8_e4m3fn)
    assert torch.equal(q_c.view(torch.uint8), q_np.view(torch.uint8))
    assert torch.equal(q_c.view(torch.uint8), ref.view(torch.uint8))
    assert float(q_c.float().abs().max().item()) <= 128.0


def test_prepare_krea2_unscaled_fp8_state_dict(krea2_env, monkeypatch):
    _require_krea2_tpc()
    float_sd = _make_mini_dit_float_sd(features=512, heads=4, kvheads=1, multiplier=2, txtdim=256, seed=303)
    raw_sd = {k: v.to(torch.float8_e4m3fn) for k, v in float_sd.items()}

    # Explicit dtype override or disable env must skip promotion.
    cfg_skip = _make_mini_krea2_config(features=512, txtdim=256)
    assert not krea2_hpu.prepare_krea2_hpu_fp8_state_dict(
        dict(raw_sd), cfg_skip, torch.device("hpu"), prefix="", requested_dtype=torch.bfloat16
    )
    assert cfg_skip.quant_config is None
    monkeypatch.setenv("COMFY_HPU_DISABLE_KREA2_OPT", "1")
    assert not krea2_hpu.prepare_krea2_hpu_fp8_state_dict(
        dict(raw_sd), cfg_skip, torch.device("hpu"), prefix=""
    )
    monkeypatch.setenv("COMFY_HPU_DISABLE_KREA2_OPT", "0")

    # Promote raw unscaled FP8 -> native HPU FP8.
    cfg = _make_mini_krea2_config(features=512, txtdim=256)
    sd_promoted = dict(raw_sd)
    assert krea2_hpu.prepare_krea2_hpu_fp8_state_dict(sd_promoted, cfg, torch.device("hpu"), prefix="")
    assert cfg.quant_config == {"mixed_ops": True, "formats": ["float8_e4m3fn"]}
    assert sd_promoted["blocks.0.attn.wq.weight"].dtype == torch.float8_e4m3fn
    assert "blocks.0.attn.wq.weight_scale" in sd_promoted
    assert "blocks.0.attn.wq.comfy_quant" in sd_promoted
    assert sd_promoted["blocks.0.prenorm.scale"].dtype == torch.bfloat16
    assert sd_promoted["txtfusion.projector.weight"].dtype == torch.bfloat16

    fp8_ops = ops.mixed_precision_ops(cfg.quant_config, torch.bfloat16, load_device=torch.device("hpu"))
    dit_fp8 = krea2_model.SingleStreamDiT(
        features=512, tdim=64, txtdim=256, heads=4, kvheads=1, multiplier=2,
        layers=1, patch=2, channels=16, bias=False, theta=1000, txtlayers=2,
        txtheads=4, txtkvheads=2, device="cpu", dtype=torch.bfloat16, operations=fp8_ops,
    )
    res = dit_fp8.load_state_dict(sd_promoted, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    dit_fp8 = dit_fp8.to("hpu").eval()

    dit_ref = krea2_model.SingleStreamDiT(
        features=512, tdim=64, txtdim=256, heads=4, kvheads=1, multiplier=2,
        layers=1, patch=2, channels=16, bias=False, theta=1000, txtlayers=2,
        txtheads=4, txtkvheads=2, device="cpu", dtype=torch.bfloat16, operations=ops.disable_weight_init,
    )
    dit_ref.load_state_dict({k: v.to(torch.bfloat16) for k, v in raw_sd.items()}, strict=True)
    dit_ref = dit_ref.to("hpu").eval()

    torch.manual_seed(7)
    x = torch.randn(1, 16, 16, 16, device="hpu", dtype=torch.bfloat16) * 0.2
    t = torch.tensor([0.5], device="hpu", dtype=torch.float32)
    ctx = torch.randn(1, 16, 512, device="hpu", dtype=torch.bfloat16) * 0.2
    with torch.inference_mode():
        _, _, pe_cs = krea2_hpu.get_krea2_rope_tables(dit_fp8.pe_embedder, 16, 8, 8, torch.device("hpu"))
        dummy_tok = torch.zeros(1, 80, 512, device="hpu", dtype=torch.bfloat16)
        assert krea2_hpu.can_run_compiled_block(dit_fp8.blocks[0], dummy_tok, {}) == "fp8"
        assert krea2_hpu.can_use_tpc_kernels(dit_fp8.blocks[0], dummy_tok, "fp8", pe_cs)
        got = dit_fp8(x, t, ctx)
        ref = dit_ref(x, t, ctx)
        rrmse = float((got.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm())
        assert rrmse < 0.04, f"unscaled FP8 promotion RRMSE={rrmse:.5f}"


def test_prepare_krea2_plain_int8_state_dict(krea2_env, monkeypatch):
    _require_krea2_tpc()
    float_sd = _make_mini_dit_float_sd(features=256, heads=4, kvheads=1, multiplier=2, txtdim=128, seed=404)
    int8_sd = dict(float_sd)
    cq_plain = torch.tensor(list(b'{"format": "int8_tensorwise"}'), dtype=torch.uint8)
    for k, v in list(float_sd.items()):
        if k.startswith("blocks.") and k.endswith(".weight") and v.ndim == 2:
            lk = k[:-len(".weight")]
            sc = v.float().abs().amax().clamp_min(1e-12) / 127.0
            int8_sd[k] = (v.float() / sc).round().clamp(-127, 127).to(torch.int8)
            int8_sd[f"{lk}.weight_scale"] = sc
            int8_sd[f"{lk}.comfy_quant"] = cq_plain.clone()

    cfg_dis = _make_mini_krea2_config()
    cfg_dis.quant_config = {"mixed_ops": True, "formats": ["int8_tensorwise"]}
    monkeypatch.setenv("COMFY_HPU_KREA2_DISABLE_INT8_TO_FP8", "1")
    assert not krea2_hpu.prepare_krea2_hpu_fp8_state_dict(dict(int8_sd), cfg_dis, torch.device("hpu"))
    monkeypatch.setenv("COMFY_HPU_KREA2_DISABLE_INT8_TO_FP8", "0")

    cfg = _make_mini_krea2_config()
    cfg.quant_config = {"mixed_ops": True, "formats": ["int8_tensorwise"]}
    sd_out = dict(int8_sd)
    assert krea2_hpu.prepare_krea2_hpu_fp8_state_dict(sd_out, cfg, torch.device("hpu"))
    assert cfg.quant_config == {"mixed_ops": True, "formats": ["float8_e4m3fn"]}
    assert sd_out["blocks.0.attn.wq.weight"].dtype == torch.float8_e4m3fn
    assert torch.allclose(sd_out["blocks.0.attn.wq.weight_scale"], int8_sd["blocks.0.attn.wq.weight_scale"])

    fp8_ops = ops.mixed_precision_ops(cfg.quant_config, torch.bfloat16, load_device=torch.device("hpu"))
    dit_fp8 = krea2_model.SingleStreamDiT(
        features=256, tdim=64, txtdim=128, heads=4, kvheads=1, multiplier=2,
        layers=1, patch=2, channels=16, bias=False, theta=1000, txtlayers=2,
        txtheads=4, txtkvheads=2, device="cpu", dtype=torch.bfloat16, operations=fp8_ops,
    )
    dit_fp8.load_state_dict(sd_out, strict=True)
    dit_fp8 = dit_fp8.to("hpu").eval()

    ref_sd = dict(float_sd)
    for k, v in int8_sd.items():
        if k.startswith("blocks.") and k.endswith(".weight") and v.dtype == torch.int8:
            lk = k[:-len(".weight")]
            ref_sd[k] = (v.float() * int8_sd[f"{lk}.weight_scale"]).to(torch.bfloat16)
    dit_ref = krea2_model.SingleStreamDiT(
        features=256, tdim=64, txtdim=128, heads=4, kvheads=1, multiplier=2,
        layers=1, patch=2, channels=16, bias=False, theta=1000, txtlayers=2,
        txtheads=4, txtkvheads=2, device="cpu", dtype=torch.bfloat16, operations=ops.disable_weight_init,
    )
    dit_ref.load_state_dict(ref_sd, strict=True)
    dit_ref = dit_ref.to("hpu").eval()

    torch.manual_seed(9)
    x = torch.randn(1, 16, 16, 16, device="hpu", dtype=torch.bfloat16) * 0.2
    t = torch.tensor([0.5], device="hpu", dtype=torch.float32)
    ctx = torch.randn(1, 16, 256, device="hpu", dtype=torch.bfloat16) * 0.2
    with torch.inference_mode():
        dummy_tok = torch.zeros(1, 80, 256, device="hpu", dtype=torch.bfloat16)
        assert krea2_hpu.can_run_compiled_block(dit_fp8.blocks[0], dummy_tok, {}) == "fp8"
        got = dit_fp8(x, t, ctx)
        ref = dit_ref(x, t, ctx)
        rrmse = float((got.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm())
        assert rrmse < 0.04, f"plain INT8->FP8 RRMSE={rrmse:.5f}"


def test_prepare_krea2_convrot_int8_state_dict_hpu_parity(krea2_env):
    _require_krea2_tpc()
    from comfy_kitchen.backends.eager.quantization import DTYPE_TO_CODE, dequantize_int8_convrot_weight_dtype

    float_sd = _make_mini_dit_float_sd(features=512, heads=4, kvheads=1, multiplier=2, txtdim=256, seed=505)
    # Build ConvRot INT8 checkpoint including quantized non-block layers (last.linear, tmlp.2).
    convrot_sd = dict(float_sd)
    cq_rot = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()),
        dtype=torch.uint8,
    )
    h_t = krea2_hpu._build_convrot_hadamard_t(256, torch.device("cpu"))
    ref_deq_sd = dict(float_sd)
    for k, v in list(float_sd.items()):
        if not (k.endswith(".weight") and v.ndim == 2 and v.shape[1] % 256 == 0):
            continue
        if (k.startswith(("blocks.", "txtfusion.")) and not k.endswith("projector.weight")) or k in ("last.linear.weight", "tmlp.2.weight"):
            lk = k[:-len(".weight")]
            wf = v.float()
            w_rot = torch.matmul(wf.reshape(wf.shape[0], wf.shape[1] // 256, 256), h_t.T.contiguous()).reshape(wf.shape)
            sc = w_rot.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            wi = (w_rot / sc).round().clamp(-127, 127).to(torch.int8)
            convrot_sd[k] = wi
            convrot_sd[f"{lk}.weight_scale"] = sc
            convrot_sd[f"{lk}.comfy_quant"] = cq_rot.clone()
            # Parity check against comfy_kitchen eager reference
            ck_ref = dequantize_int8_convrot_weight_dtype(wi, sc, 256, DTYPE_TO_CODE[torch.float32])
            h_cache = {}
            q_fp8, sc_fp8 = krea2_hpu._transcode_int8_weight_to_fp8_or_bf16(
                wi, sc, True, 256, True, torch.device("hpu"), h_cache
            )
            h_cache.clear()
            assert float(q_fp8.float().abs().max().item()) <= 224.0
            rec = q_fp8.float() * sc_fp8
            rrmse_w = float((rec - ck_ref).norm() / ck_ref.norm())
            assert rrmse_w < 0.035, f"{lk} weight RRMSE={rrmse_w:.5f}"
            ref_deq_sd[k] = ck_ref.to(torch.bfloat16)

    cfg = _make_mini_krea2_config(features=512, txtdim=256)
    cfg.quant_config = {"mixed_ops": True, "formats": ["int8_tensorwise"]}
    sd_out = dict(convrot_sd)
    assert krea2_hpu.prepare_krea2_hpu_fp8_state_dict(sd_out, cfg, torch.device("hpu"))
    assert cfg.quant_config == {"mixed_ops": True, "formats": ["float8_e4m3fn"]}
    assert sd_out["blocks.0.attn.wq.weight"].dtype == torch.float8_e4m3fn
    assert sd_out["last.linear.weight"].dtype == torch.bfloat16
    assert "last.linear.comfy_quant" not in sd_out and "last.linear.weight_scale" not in sd_out
    assert sd_out["tmlp.2.weight"].dtype == torch.bfloat16
    assert "tmlp.2.comfy_quant" not in sd_out and "tmlp.2.weight_scale" not in sd_out

    fp8_ops = ops.mixed_precision_ops(cfg.quant_config, torch.bfloat16, load_device=torch.device("hpu"))
    dit_fp8 = krea2_model.SingleStreamDiT(
        features=512, tdim=64, txtdim=256, heads=4, kvheads=1, multiplier=2,
        layers=1, patch=2, channels=16, bias=False, theta=1000, txtlayers=2,
        txtheads=4, txtkvheads=2, device="cpu", dtype=torch.bfloat16, operations=fp8_ops,
    )
    res = dit_fp8.load_state_dict(sd_out, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    dit_fp8 = dit_fp8.to("hpu").eval()

    dit_ref = krea2_model.SingleStreamDiT(
        features=512, tdim=64, txtdim=256, heads=4, kvheads=1, multiplier=2,
        layers=1, patch=2, channels=16, bias=False, theta=1000, txtlayers=2,
        txtheads=4, txtkvheads=2, device="cpu", dtype=torch.bfloat16, operations=ops.disable_weight_init,
    )
    dit_ref.load_state_dict(ref_deq_sd, strict=True)
    dit_ref = dit_ref.to("hpu").eval()

    torch.manual_seed(11)
    x = torch.randn(1, 16, 16, 16, device="hpu", dtype=torch.bfloat16) * 0.2
    t = torch.tensor([0.5], device="hpu", dtype=torch.float32)
    ctx = torch.randn(1, 16, 512, device="hpu", dtype=torch.bfloat16) * 0.2
    with torch.inference_mode():
        _, _, pe_cs = krea2_hpu.get_krea2_rope_tables(dit_fp8.pe_embedder, 16, 8, 8, torch.device("hpu"))
        dummy_tok = torch.zeros(1, 80, 512, device="hpu", dtype=torch.bfloat16)
        assert krea2_hpu.can_run_compiled_block(dit_fp8.blocks[0], dummy_tok, {}) == "fp8"
        assert krea2_hpu.can_use_tpc_kernels(dit_fp8.blocks[0], dummy_tok, "fp8", pe_cs)
        got = dit_fp8(x, t, ctx)
        ref = dit_ref(x, t, ctx)
        rrmse = float((got.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm())
        assert rrmse < 0.05, f"convrot INT8->FP8 RRMSE={rrmse:.5f}"


def test_convert_krea2_fp8_cli_all_formats(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from scripts.gaudi import convert_krea2_fp8

    float_sd = _make_mini_dit_float_sd(features=256, heads=4, kvheads=1, multiplier=2, txtdim=256, seed=606)
    pref = "model.diffusion_model."
    h_t = krea2_hpu._build_convrot_hadamard_t(256, torch.device("cpu"))

    # 1. BF16
    src_bf16 = tmp_path / "bf16.safetensors"
    dst_bf16 = tmp_path / "bf16_fp8.safetensors"
    save_file(float_sd, str(src_bf16))
    info = convert_krea2_fp8.convert(src_bf16, dst_bf16)
    assert info["stats"]["fp8_from_float"] > 0
    with pytest.raises(FileExistsError):
        convert_krea2_fp8.convert(src_bf16, dst_bf16)

    # 2. Raw unscaled FP8
    src_raw = tmp_path / "raw_fp8.safetensors"
    dst_raw = tmp_path / "raw_fp8_out.safetensors"
    save_file({f"{pref}{k}": v.to(torch.float8_e4m3fn) for k, v in float_sd.items()}, str(src_raw))
    info = convert_krea2_fp8.convert(src_raw, dst_raw)
    assert info["stats"]["fp8_from_raw_fp8"] > 0 and info["stats"]["bf16_from_raw_fp8"] > 0

    # 3. Plain scalar INT8
    src_i8 = tmp_path / "plain_i8.safetensors"
    dst_i8 = tmp_path / "plain_i8_out.safetensors"
    sd_i8 = {f"{pref}{k}": v for k, v in float_sd.items()}
    cq_plain = torch.tensor(list(b'{"format": "int8_tensorwise"}'), dtype=torch.uint8)
    for k, v in float_sd.items():
        if k.startswith("blocks.") and k.endswith(".weight") and v.ndim == 2:
            lk = f"{pref}{k[:-len('.weight')]}"
            sc = v.float().abs().amax().clamp_min(1e-12) / 127.0
            sd_i8[f"{pref}{k}"] = (v.float() / sc).round().clamp(-127, 127).to(torch.int8)
            sd_i8[f"{lk}.weight_scale"] = sc
            sd_i8[f"{lk}.comfy_quant"] = cq_plain.clone()
    save_file(sd_i8, str(src_i8))
    info = convert_krea2_fp8.convert(src_i8, dst_i8)
    assert info["stats"]["fp8_from_int8_direct"] == 8

    # 4. ConvRot INT8 via _quantization_metadata including non-block layer
    src_rot = tmp_path / "convrot_i8.safetensors"
    dst_rot = tmp_path / "convrot_i8_out.safetensors"
    sd_rot = {f"{pref}{k}": v for k, v in float_sd.items()}
    qm_layers = {}
    for k, v in float_sd.items():
        if ((k.startswith(("blocks.", "txtfusion.")) and not k.endswith("projector.weight")) or k == "last.linear.weight") and k.endswith(".weight") and v.ndim == 2 and v.shape[1] % 256 == 0:
            lk = f"{pref}{k[:-len('.weight')]}"
            wf = v.float()
            w_rot = torch.matmul(wf.reshape(wf.shape[0], wf.shape[1] // 256, 256), h_t.T.contiguous()).reshape(wf.shape)
            sc = w_rot.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            sd_rot[f"{pref}{k}"] = (w_rot / sc).round().clamp(-127, 127).to(torch.int8)
            sd_rot[f"{lk}.weight_scale"] = sc
            qm_layers[lk] = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    save_file(sd_rot, str(src_rot), metadata={"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": qm_layers})})
    info = convert_krea2_fp8.convert(src_rot, dst_rot)
    assert info["stats"]["bf16_from_int8"] == 1 and info["stats"]["fp8_from_int8_fp32"] > 0

    for dst in (dst_bf16, dst_raw, dst_i8, dst_rot):
        with safe_open(str(dst), framework="pt", device="cpu") as h:
            meta = h.metadata() or {}
            qm = json.loads(meta["_quantization_metadata"])
            assert qm["format_version"] == "1.0"
            assert not any(k.endswith(".comfy_quant") for k in h.keys())
            for lk, conf in qm["layers"].items():
                assert conf == {"format": "float8_e4m3fn"}
                w = h.get_tensor(f"{lk}.weight")
                assert w.dtype == torch.float8_e4m3fn
                assert float(w.float().abs().max().item()) <= 224.0
                sc = h.get_tensor(f"{lk}.weight_scale")
                assert sc.ndim == 0 and sc.dtype == torch.float32
            assert h.get_tensor("blocks.0.prenorm.scale").dtype == torch.bfloat16


def test_e4m3_parallel_scan_large_tensors():
    n = 2_097_152  # >= 1M triggers OpenMP parallel paths
    raw_u8 = torch.full((n,), 100, dtype=torch.uint8)
    raw_u8[7] = 127  # +NaN must be ignored
    raw_u8[n // 2] = 0xFF  # -NaN must be ignored
    raw_u8[n - 13] = 119  # max <= 224 (no rescale needed)
    raw_f8 = raw_u8.view(torch.float8_e4m3fn)
    lib = quant_ops._get_hpu_e4m3_rescale_lib()
    if lib is not None:
        assert int(lib.e4m3_max_finite_mag_u8(raw_u8.data_ptr(), n, 4)) == 119
        assert int(lib.e4m3_needs_rescale_u8(raw_u8.data_ptr(), n, 4)) == 0
    q_c, s_c = quant_ops.hpu_e4m3_pow2_scale_for_gaudi2(raw_f8, _use_c=True)
    q_np, s_np = quant_ops.hpu_e4m3_pow2_scale_for_gaudi2(raw_f8, _use_c=False)
    assert torch.equal(q_c.view(torch.uint8), q_np.view(torch.uint8))
    assert float(s_c.item()) == float(s_np.item())
    q_r, s_r = quant_ops.hpu_rescale_e4m3_weight_for_gaudi2(raw_f8, torch.tensor(1.0), _use_c=True)
    assert float(s_r.item()) == 1.0 and q_r.data_ptr() == raw_f8.data_ptr()

    # Place a single >240 finite value near the end (triggers parallel rescale).
    hi_u8 = raw_u8.clone()
    hi_u8[n - 3] = 0x80 | 122
    hi_f8 = hi_u8.view(torch.float8_e4m3fn)
    if lib is not None:
        assert int(lib.e4m3_max_finite_mag_u8(hi_u8.data_ptr(), n, 4)) == 122
        assert int(lib.e4m3_needs_rescale_u8(hi_u8.data_ptr(), n, 4)) == 1
    q_h1, s_h1 = quant_ops.hpu_rescale_e4m3_weight_for_gaudi2(hi_f8, torch.tensor(1.0), _use_c=True)
    q_h2, s_h2 = quant_ops.hpu_rescale_e4m3_weight_for_gaudi2(hi_f8, torch.tensor(1.0), _use_c=False)
    assert torch.equal(q_h1.view(torch.uint8), q_h2.view(torch.uint8))
    assert float(s_h1.item()) == float(s_h2.item()) == 2.0


def test_prepare_krea2_convrot_pipeline_bit_exact_and_oversized_fallback(krea2_env, monkeypatch):
    float_sd = _make_mini_dit_float_sd(features=512, heads=4, kvheads=1, multiplier=2, txtdim=256, seed=707)
    cq_rot = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()),
        dtype=torch.uint8,
    )
    h_t = krea2_hpu._build_convrot_hadamard_t(256, torch.device("cpu"))
    convrot_sd = dict(float_sd)
    direct_ref = {}
    h_cache = {}
    for k, v in list(float_sd.items()):
        if not (k.endswith(".weight") and v.ndim == 2 and v.shape[1] % 256 == 0):
            continue
        if (k.startswith(("blocks.", "txtfusion.")) and not k.endswith("projector.weight")) or k in ("last.linear.weight", "tmlp.2.weight"):
            lk = k[:-len(".weight")]
            wf = v.float()
            w_rot = torch.matmul(wf.reshape(wf.shape[0], wf.shape[1] // 256, 256), h_t.T.contiguous()).reshape(wf.shape)
            sc = w_rot.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            wi = (w_rot / sc).round().clamp(-127, 127).to(torch.int8)
            convrot_sd[k] = wi
            convrot_sd[f"{lk}.weight_scale"] = sc
            convrot_sd[f"{lk}.comfy_quant"] = cq_rot.clone()
            to_fp8 = krea2_hpu._is_krea2_fp8_target_layer(lk)
            q_d, s_d = krea2_hpu._transcode_int8_weight_to_fp8_or_bf16(
                wi, sc, True, 256, to_fp8, torch.device("hpu"), h_cache
            )
            direct_ref[lk] = (to_fp8, q_d, s_d)
    h_cache.clear()

    # Run pipelined path with normal stage cap AND tiny cap (forces oversized fallback).
    for cap in (128 << 20, 128 << 10):
        monkeypatch.setattr(krea2_hpu, "_MAX_PINNED_STAGE_BYTES", cap)
        cfg = _make_mini_krea2_config(features=512, txtdim=256)
        cfg.quant_config = {"mixed_ops": True, "formats": ["int8_tensorwise"]}
        sd_out = dict(convrot_sd)
        assert krea2_hpu.prepare_krea2_hpu_fp8_state_dict(sd_out, cfg, torch.device("hpu"))
        for lk, (to_fp8, q_d, s_d) in direct_ref.items():
            if to_fp8:
                assert torch.equal(sd_out[f"{lk}.weight"].view(torch.uint8), q_d.view(torch.uint8)), f"cap={cap} mismatch on {lk}"
                assert torch.equal(sd_out[f"{lk}.weight_scale"], s_d), f"cap={cap} scale mismatch on {lk}"
            else:
                assert torch.equal(sd_out[f"{lk}.weight"], q_d), f"cap={cap} bf16 mismatch on {lk}"
                assert f"{lk}.weight_scale" not in sd_out and f"{lk}.comfy_quant" not in sd_out


def test_convert_krea2_fp8_hpu_device(krea2_env, tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from scripts.gaudi import convert_krea2_fp8

    float_sd = _make_mini_dit_float_sd(features=512, heads=4, kvheads=1, multiplier=2, txtdim=256, seed=808)
    pref = "model.diffusion_model."
    h_t = krea2_hpu._build_convrot_hadamard_t(256, torch.device("cpu"))
    sd_rot = {f"{pref}{k}": v for k, v in float_sd.items()}
    qm_layers = {}
    for k, v in float_sd.items():
        if ((k.startswith(("blocks.", "txtfusion.")) and not k.endswith("projector.weight")) or k == "last.linear.weight") and k.endswith(".weight") and v.ndim == 2 and v.shape[1] % 256 == 0:
            lk = f"{pref}{k[:-len('.weight')]}"
            wf = v.float()
            w_rot = torch.matmul(wf.reshape(wf.shape[0], wf.shape[1] // 256, 256), h_t.T.contiguous()).reshape(wf.shape)
            sc = w_rot.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            sd_rot[f"{pref}{k}"] = (w_rot / sc).round().clamp(-127, 127).to(torch.int8)
            sd_rot[f"{lk}.weight_scale"] = sc
            qm_layers[lk] = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    src = tmp_path / "convrot_hpu_src.safetensors"
    dst = tmp_path / "convrot_hpu_dst.safetensors"
    save_file(sd_rot, str(src), metadata={"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": qm_layers})})
    info = convert_krea2_fp8.convert(src, dst, device="hpu")
    assert info["stats"]["bf16_from_int8"] == 1 and info["stats"]["fp8_from_int8_fp32"] > 0
    with safe_open(str(dst), framework="pt", device="cpu") as h:
        qm = json.loads((h.metadata() or {})["_quantization_metadata"])
        assert qm["format_version"] == "1.0"
        assert h.get_tensor("last.linear.weight").dtype == torch.bfloat16
        assert h.get_tensor("blocks.0.attn.wq.weight").dtype == torch.float8_e4m3fn


