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
