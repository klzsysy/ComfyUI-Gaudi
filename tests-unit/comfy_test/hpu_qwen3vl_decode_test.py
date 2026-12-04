import json

import pytest
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
from comfy.cli_args import args
from comfy.text_encoders import hpu_qwen35_tpc, hpu_qwen3vl, llama, qwen3vl


@pytest.fixture
def hpu_env(monkeypatch):
    if not hasattr(torch, "hpu") or not torch.hpu.is_available():
        pytest.skip("HPU required")
    monkeypatch.setattr(args, "disable_comfy_compiler", False)
    monkeypatch.setattr(comfy.model_management, "in_training", False)
    monkeypatch.delenv("COMFY_HPU_DISABLE_QWEN3VL_DECODE", raising=False)
    monkeypatch.delenv("COMFY_HPU_QWEN3VL_KV_INIT_SLACK", raising=False)
    monkeypatch.delenv("COMFY_HPU_QWEN3VL_KV_GROW_STEP", raising=False)
    torch._dynamo.reset()
    hpu_qwen3vl.reset_compile_caches()
    yield
    torch._dynamo.reset()
    hpu_qwen3vl.reset_compile_caches()


def _make_small_qwen3vl(device="hpu", dtype=torch.bfloat16, quantized=False, num_layers=4,
                        hidden_size=512, intermediate_size=1024, num_heads=4, num_kv_heads=2,
                        vocab_size=256, seed=71):
    cfg = llama.Qwen3VL_8BConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        lm_head=True,
    )
    base = qwen3vl.Qwen3VL.__new__(qwen3vl.Qwen3VL)
    torch.nn.Module.__init__(base)
    base.num_layers = num_layers
    base.dtype = dtype
    base.model = llama.Llama2_(cfg, device="cpu", dtype=dtype, ops=comfy.ops.manual_cast)

    rng = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in base.model.named_parameters():
            if "norm" in name and p.ndim == 1:
                p.copy_((torch.randn(p.shape, generator=rng) * 0.08 + 1.0).to(dtype))
            elif name == "lm_head.weight":
                p.copy_((torch.randn(p.shape, generator=rng) * 0.5).to(dtype))
            else:
                p.copy_((torch.randn(p.shape, generator=rng) * 0.06).to(dtype))

    if not quantized:
        return base.to(device)

    sd = base.model.state_dict()
    for name, sub in base.model.named_modules():
        if isinstance(sub, torch.nn.Linear) and name != "lm_head":
            w = sd[name + ".weight"].float()
            scale = w.abs().amax().clamp_min(1e-12) / 224.0
            sd[name + ".weight"] = (w / scale).to(torch.float8_e4m3fn)
            sd[name + ".weight_scale"] = scale
            sd[name + ".comfy_quant"] = torch.tensor(
                list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8
            )

    ops = comfy.ops.mixed_precision_ops({"formats": ["float8_e4m3fn"]}, dtype, load_device=torch.device(device))
    model = qwen3vl.Qwen3VL.__new__(qwen3vl.Qwen3VL)
    torch.nn.Module.__init__(model)
    model.num_layers = num_layers
    model.dtype = dtype
    model.model = llama.Llama2_(cfg, device="cpu", dtype=dtype, ops=ops)
    model.model.load_state_dict(sd)
    return model.to(device)


def test_tpc_qwen3vl_qk_norm_rope_matches_fp64(hpu_env):
    if not hpu_qwen35_tpc.available:
        pytest.skip("TPC kernels unavailable")
    dev = torch.device("hpu")
    g = torch.Generator().manual_seed(11)
    theta_num = torch.arange(0, 128, 2, dtype=torch.float32)
    inv_freq = 1.0 / (5000000.0 ** (theta_num / 128))
    freqs = torch.outer(torch.arange(3000, dtype=torch.float32), inv_freq)
    rot_tab = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dev).contiguous()

    for add_one in (0, 1):
        for rows in (1, 4):
            q_in = (torch.randn(rows, 16 * 128, generator=g) * 0.5).to(dev, dtype=torch.bfloat16)
            k_in = (torch.randn(rows, 4 * 128, generator=g) * 0.5).to(dev, dtype=torch.bfloat16)
            qn_w = (torch.randn(128, generator=g) * 0.1 + (0.0 if add_one else 1.0)).to(dev, dtype=torch.bfloat16)
            kn_w = (torch.randn(128, generator=g) * 0.1 + (0.0 if add_one else 1.0)).to(dev, dtype=torch.bfloat16)
            for pos in (0, 17, 2778):
                pos_i32 = torch.tensor([pos], device=dev, dtype=torch.int32)
                xq, xk = hpu_qwen35_tpc.qwen3vl_qk_norm_rope(
                    q_in, k_in, qn_w, kn_w, rot_tab, pos_i32, 16, 4, add_one, 1e-6,
                )
                assert tuple(xq.shape) == (1, 16, rows, 128)
                assert tuple(xk.shape) == (1, 4, rows, 128)

                def _ref(x, w, nh):
                    xf = x.cpu().double().view(1, rows, nh, 128)
                    wf = w.cpu().double() + (1.0 if add_one else 0.0)
                    xn = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * wf
                    c = freqs[pos:pos + rows].double().cos().view(1, rows, 1, 64)
                    s = freqs[pos:pos + rows].double().sin().view(1, rows, 1, 64)
                    x0, x1 = xn[..., :64], xn[..., 64:]
                    return torch.cat((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1).transpose(1, 2)

                rq = _ref(q_in, qn_w, 16)
                rk = _ref(k_in, kn_w, 4)
                q_rrmse = ((xq.cpu().double() - rq).square().sum() / rq.square().sum()).sqrt().item()
                k_rrmse = ((xk.cpu().double() - rk).square().sum() / rk.square().sum()).sqrt().item()
                assert q_rrmse < 1e-2 and k_rrmse < 1e-2


def test_tpc_qwen3vl_sample_step_matches_reference(hpu_env):
    if not hpu_qwen35_tpc.available:
        pytest.skip("TPC kernels unavailable")
    dev = torch.device("hpu")
    top_vals = torch.tensor([[6.0, 5.4, 4.9, 3.8, 2.0, 0.5, -1.0, -3.0]], device=dev, dtype=torch.float32)
    top_idx = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88]], device=dev, dtype=torch.int32)
    pos_in = torch.tensor([123], device=dev, dtype=torch.int32)

    # Greedy mode
    tok_g, npos_g = hpu_qwen35_tpc.qwen3vl_sample_step(
        top_vals, top_idx, torch.tensor([[0.5]], device=dev, dtype=torch.float32), pos_in, 0, 1.0, 1.0, 0.0,
    )
    assert int(tok_g.item()) == 11 and int(npos_g.item()) == 124

    # Sampled mode with temperature, top_p, min_p
    for temp, top_p, min_p in ((1.0, 0.95, 0.0), (0.7, 0.85, 0.05)):
        lg = top_vals.cpu() / temp
        if min_p > 0.0:
            p0 = torch.softmax(lg, dim=-1)
            lg = lg.masked_fill(p0 < min_p * p0.max(dim=-1, keepdim=True).values, float("-inf"))
        if top_p < 1.0:
            p1 = torch.softmax(lg, dim=-1)
            rem = p1.cumsum(-1) >= top_p
            rem = torch.cat((torch.zeros_like(rem[..., :1]), rem[..., :-1]), dim=-1)
            lg = lg.masked_fill(rem, float("-inf"))
        cdf = torch.softmax(lg, dim=-1).cumsum(-1)
        for u_val in (0.01, 0.35, 0.72, 0.99):
            ru = torch.tensor([[u_val]], device=dev, dtype=torch.float32)
            tok, npos = hpu_qwen35_tpc.qwen3vl_sample_step(top_vals, top_idx, ru, pos_in, 1, temp, top_p, min_p)
            exp_idx = int((cdf <= u_val).sum().clamp(max=top_vals.shape[-1] - 1).item())
            assert int(tok.item()) == int(top_idx[0, exp_idx].item())
            assert int(npos.item()) == 124


def test_tpc_rmsnorm_bf16_only_mode_matches_fp64(hpu_env):
    if not hpu_qwen35_tpc.available:
        pytest.skip("TPC kernels unavailable")
    dev = torch.device("hpu")
    g = torch.Generator().manual_seed(33)
    x = (torch.randn(1, 512, generator=g) * 0.5).to(dev, dtype=torch.bfloat16)
    res = (torch.randn(1, 512, generator=g) * 0.5).to(dev, dtype=torch.bfloat16)
    w = (torch.randn(512, generator=g) * 0.2 + 1.0).to(dev, dtype=torch.bfloat16)
    dummy = torch.zeros((1, 1), device=dev, dtype=torch.bfloat16)

    for has_res in (0, 1):
        for add_one in (0, 1):
            ox, oy, oq, os_ = hpu_qwen35_tpc.rmsnorm_quant(x, res if has_res else dummy, w, has_res, add_one, 2, 1e-6)
            assert tuple(oq.shape) == (1, 1) and tuple(os_.shape) == (1, 1)
            assert tuple(oy.shape) == (1, 512)
            rx = (x.cpu().double() + res.cpu().double()) if has_res else x.cpu().double()
            ry = rx * torch.rsqrt(rx.square().mean(-1, keepdim=True) + 1e-6) * (w.cpu().double() + (1.0 if add_one else 0.0))
            if has_res:
                assert ((ox.cpu().double() - rx).square().sum() / rx.square().sum()).sqrt().item() < 1e-2
            assert ((oy.cpu().double() - ry).square().sum() / ry.square().sum()).sqrt().item() < 1e-2


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("use_tpc", [True, False])
def test_qwen3vl_decode_greedy_matches_eager(hpu_env, monkeypatch, quantized, use_tpc):
    if use_tpc and not hpu_qwen35_tpc.available:
        pytest.skip("TPC kernels unavailable")
    model = _make_small_qwen3vl(quantized=quantized, seed=71)
    g = torch.Generator().manual_seed(19)
    embeds = (torch.randn(1, 12, 512, generator=g) * 0.2).to("hpu", dtype=torch.bfloat16)
    embeds_ref = embeds.clone()

    with torch.no_grad():
        monkeypatch.setenv("COMFY_HPU_DISABLE_QWEN3VL_DECODE", "1")
        eager_ids = model.generate(
            embeds=embeds.clone(), do_sample=False, max_length=20,
            temperature=1.0, top_k=20, top_p=0.95, repetition_penalty=1.1, presence_penalty=1.5,
            initial_tokens=[1, 2, 3], stop_tokens=[999],
        )
        monkeypatch.delenv("COMFY_HPU_DISABLE_QWEN3VL_DECODE", raising=False)
        comp_ids = hpu_qwen3vl.generate_hpu(
            model, embeds=embeds, do_sample=False, max_length=20,
            temperature=1.0, top_k=20, top_p=0.95, repetition_penalty=1.1, presence_penalty=1.5,
            initial_tokens=[1, 2, 3], stop_tokens=[999], use_tpc=use_tpc, layers_per_stage=2, batch_steps=4,
        )

    assert torch.equal(embeds, embeds_ref), "generate_hpu must not mutate caller embeds"
    assert len(comp_ids) == 20
    if not quantized:
        assert comp_ids == eager_ids
    else:
        assert comp_ids[0] == eager_ids[0]
        # Verify step-1 decode logits closely match eager under synthetic FP8 quantization noise.
        dev = embeds.device
        cfg = model.model.config
        with torch.no_grad():
            pkv_e = model.init_kv_cache(1, 48, dev, torch.bfloat16)
            xe, _, pkv_e = model.model.forward(None, embeds=embeds.clone(), past_key_values=pkv_e)
            tok0 = int(model.logits(xe)[:, -1].argmax(-1).item())
            xe1, _, _ = model.model.forward(torch.tensor([[tok0]], device=dev), past_key_values=pkv_e)
            lge1 = model.logits(xe1)[:, -1].float().cpu()

            pkv_c = [
                (torch.zeros((1, cfg.num_key_value_heads, 48, cfg.head_dim), device=dev, dtype=torch.bfloat16),
                 torch.zeros((1, cfg.num_key_value_heads, 48, cfg.head_dim), device=dev, dtype=torch.bfloat16), 0)
                for _ in range(cfg.num_hidden_layers)
            ]
            _, _, pkv_c = model.model.forward(None, embeds=embeds.clone(), past_key_values=pkv_c)
            ks_c = [kv[0] for kv in pkv_c]
            vs_c = [kv[1] for kv in pkv_c]
            rt = hpu_qwen3vl._build_rot_tab(cfg, 0, 48, dev)
            ka = torch.arange(48, device=dev, dtype=torch.int32).view(1, 1, 1, 48)
            pi = torch.tensor([embeds.shape[1]], device=dev, dtype=torch.int32)
            ti = torch.tensor([tok0], device=dev, dtype=torch.int32)
            div = hpu_qwen3vl._divisor(dev)
            dbf = hpu_qwen3vl._dummy_bf16(dev)
            cfg_t = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, bool(cfg.rms_norm_add))
            lws = [
                (l.input_layernorm.weight,
                 *hpu_qwen3vl._weight_pair(l.self_attn.q_proj),
                 *hpu_qwen3vl._weight_pair(l.self_attn.k_proj),
                 *hpu_qwen3vl._weight_pair(l.self_attn.v_proj),
                 l.self_attn.q_norm.weight, l.self_attn.k_norm.weight,
                 *hpu_qwen3vl._weight_pair(l.self_attn.o_proj),
                 l.post_attention_layernorm.weight,
                 *hpu_qwen3vl._weight_pair(l.mlp.gate_proj),
                 *hpu_qwen3vl._weight_pair(l.mlp.up_proj),
                 *hpu_qwen3vl._weight_pair(l.mlp.down_proj))
                for l in model.model.layers
            ]
            sf = hpu_qwen3vl._compiled_stage_first()
            sm = hpu_qwen3vl._compiled_stage_mid()
            xc, resc, am = sf(ti, model.model.embed_tokens.weight, tuple(lws[:2]), tuple(ks_c[:2]), tuple(vs_c[:2]),
                              ka, rt, pi, div, dbf, cfg_t, True, use_tpc, use_tpc, False, use_tpc)
            xc, resc = sm(xc, resc, am, tuple(lws[2:]), tuple(ks_c[2:]), tuple(vs_c[2:]),
                          rt, pi, div, dbf, cfg_t, True, use_tpc, use_tpc, False, use_tpc)
            _, xf = hpu_qwen3vl._rms_bf16_raw(xc, resc if use_tpc else None, model.model.norm.weight,
                                              cfg.rms_norm_eps, bool(cfg.rms_norm_add), use_tpc, use_tpc, dbf)
            lgc1 = model.model.lm_head(xf)[:, -1].float().cpu()
            cos = F.cosine_similarity(lgc1, lge1, dim=-1).item()
            assert cos > 0.985, f"FP8 step-1 logit cosine too low: {cos}"


def test_qwen3vl_decode_sampling_and_topk_fallback(hpu_env):
    model = _make_small_qwen3vl(quantized=True, seed=73)
    g = torch.Generator().manual_seed(29)
    embeds = (torch.randn(1, 10, 512, generator=g) * 0.2).to("hpu", dtype=torch.bfloat16)

    with torch.no_grad():
        # TPC top_k <= 24 path (determinism across runs with same seed)
        ids_a = model.generate(
            embeds=embeds, do_sample=True, max_length=18, temperature=0.9, top_k=20, top_p=0.95,
            min_p=0.02, repetition_penalty=1.05, presence_penalty=1.5, seed=12345, stop_tokens=[999],
        )
        ids_b = model.generate(
            embeds=embeds, do_sample=True, max_length=18, temperature=0.9, top_k=20, top_p=0.95,
            min_p=0.02, repetition_penalty=1.05, presence_penalty=1.5, seed=12345, stop_tokens=[999],
        )
        assert ids_a == ids_b and len(ids_a) == 18

        # top_k > 24 and top_k == 0 PyTorch compiled fallback paths
        ids_k40 = model.generate(
            embeds=embeds, do_sample=True, max_length=12, temperature=1.0, top_k=40, top_p=0.9,
            presence_penalty=1.0, seed=77, stop_tokens=[999],
        )
        ids_k0 = model.generate(
            embeds=embeds, do_sample=True, max_length=12, temperature=1.0, top_k=0, top_p=0.9,
            presence_penalty=0.0, seed=77, stop_tokens=[999],
        )
        assert len(ids_k40) == 12 and len(ids_k0) == 12

        # Stop token truncation inside batch
        stop_tok = ids_a[5]
        ids_stop = model.generate(
            embeds=embeds, do_sample=True, max_length=18, temperature=0.9, top_k=20, top_p=0.95,
            min_p=0.02, repetition_penalty=1.05, presence_penalty=1.5, seed=12345, stop_tokens=[stop_tok],
        )
        assert ids_stop == ids_a[:6]


def test_qwen3vl_decode_multimodal_mrope_and_deepstack(hpu_env, monkeypatch):
    model = _make_small_qwen3vl(quantized=False, seed=83)
    g = torch.Generator().manual_seed(41)
    prompt_len = 14
    embeds = (torch.randn(1, prompt_len, 512, generator=g) * 0.2).to("hpu", dtype=torch.bfloat16)
    # 3D MRoPE position_ids where image patch tokens share lower spatial indices (rope_offset != 0)
    pos_1d = torch.tensor([0, 1, 2, 2, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9], device="hpu", dtype=torch.long)
    pos_h = torch.tensor([0, 1, 2, 2, 3, 3, 2, 3, 4, 5, 6, 7, 8, 9], device="hpu", dtype=torch.long)
    pos_w = torch.tensor([0, 1, 2, 3, 2, 3, 2, 3, 4, 5, 6, 7, 8, 9], device="hpu", dtype=torch.long)
    position_ids = torch.stack([pos_1d, pos_h, pos_w], dim=0)
    vis_mask = torch.zeros((1, prompt_len), device="hpu", dtype=torch.bool)
    vis_mask[0, 2:8] = True
    deepstack = [(torch.randn(6, 512, generator=g) * 0.1).to("hpu", dtype=torch.bfloat16) for _ in range(2)]

    with torch.no_grad():
        monkeypatch.setenv("COMFY_HPU_DISABLE_QWEN3VL_DECODE", "1")
        eager_ids = model.generate(
            embeds=embeds.clone(), do_sample=False, max_length=16, stop_tokens=[999],
            position_ids=position_ids, deepstack_embeds=deepstack, visual_pos_masks=vis_mask,
        )
        monkeypatch.delenv("COMFY_HPU_DISABLE_QWEN3VL_DECODE", raising=False)
        comp_notpc = hpu_qwen3vl.generate_hpu(
            model, embeds=embeds.clone(), do_sample=False, max_length=16, stop_tokens=[999],
            position_ids=position_ids, deepstack_embeds=deepstack, visual_pos_masks=vis_mask,
            use_tpc=False,
        )
        comp_tpc = model.generate(
            embeds=embeds.clone(), do_sample=False, max_length=16, stop_tokens=[999],
            position_ids=position_ids, deepstack_embeds=deepstack, visual_pos_masks=vis_mask,
        )
    assert comp_notpc == eager_ids
    # TPC fused QK-norm+RoPE keeps intermediate norm in FP32 (vs eager BF16), matching prefix exactly.
    assert comp_tpc[:8] == eager_ids[:8]


def test_qwen3vl_decode_kv_grow_and_dynamic_capacity(hpu_env, monkeypatch):
    model = _make_small_qwen3vl(quantized=False, seed=89)
    g = torch.Generator().manual_seed(53)
    # prompt_len=240, max_length=64 -> max_cache_len=328; with KV_INIT_SLACK=8, init_cap=264 < 304 -> triggers growth!
    embeds = (torch.randn(1, 240, 512, generator=g) * 0.2).to("hpu", dtype=torch.bfloat16)

    with torch.no_grad():
        fixed_ids = hpu_qwen3vl.generate_hpu(
            model, embeds=embeds, do_sample=False, max_length=64, stop_tokens=[999],
            layers_per_stage=2, batch_steps=4,
        )
        monkeypatch.setenv("COMFY_HPU_QWEN3VL_KV_INIT_SLACK", "8")
        monkeypatch.setenv("COMFY_HPU_QWEN3VL_KV_GROW_STEP", "16")
        grown_ids = hpu_qwen3vl.generate_hpu(
            model, embeds=embeds, do_sample=False, max_length=64, stop_tokens=[999],
            layers_per_stage=2, batch_steps=4,
        )
        assert grown_ids == fixed_ids

        # Directly verify runner state.grow_count >= 1 on explicit contiguous KV growth.
        cfg = model.model.config
        pkv = [
            (
                torch.zeros((1, cfg.num_key_value_heads, 20, cfg.head_dim), device="hpu", dtype=torch.bfloat16),
                torch.zeros((1, cfg.num_key_value_heads, 20, cfg.head_dim), device="hpu", dtype=torch.bfloat16),
                0,
            )
            for _ in range(cfg.num_hidden_layers)
        ]
        runner = hpu_qwen3vl.build_decode_runner(
            model, embeds[:, :8], pkv, do_sample=False, init_pos=8, init_token=1,
            max_cache_len=80, layers_per_stage=2, batch_steps=4,
        )
        for _ in range(8):
            runner["run_batch"](4)
        assert runner["state"]["grow_count"] >= 1
        assert runner["state"]["cur_cap"] > 20

        # Varying prompt lengths reuse the dynamic dim-2 compiled decode graph without failing.
        monkeypatch.delenv("COMFY_HPU_QWEN3VL_KV_INIT_SLACK", raising=False)
        monkeypatch.delenv("COMFY_HPU_QWEN3VL_KV_GROW_STEP", raising=False)
        e_short = embeds[:, :16]
        for pad in (0, 5, 19, 37):
            e_var = F.pad(e_short, (0, 0, 0, pad)) if pad > 0 else e_short
            ids = hpu_qwen3vl.generate_hpu(
                model, embeds=e_var, do_sample=False, max_length=10, stop_tokens=[999],
                layers_per_stage=2, batch_steps=4,
            )
            assert len(ids) == 10


def test_qwen3vl_decode_fallbacks(hpu_env, monkeypatch):
    model = _make_small_qwen3vl(quantized=False, seed=97)
    embeds = torch.randn(1, 8, 512, device="hpu", dtype=torch.bfloat16) * 0.1

    # Grad enabled must bypass compiled decode
    assert not hpu_qwen3vl.can_compile_decode(model, embeds)

    with torch.no_grad():
        assert hpu_qwen3vl.can_compile_decode(model, embeds)

        # Env disable
        monkeypatch.setenv("COMFY_HPU_DISABLE_QWEN3VL_DECODE", "1")
        assert not hpu_qwen3vl.can_compile_decode(model, embeds)
        assert hpu_qwen3vl.generate_hpu(model, embeds=embeds, max_length=4) is None
        monkeypatch.delenv("COMFY_HPU_DISABLE_QWEN3VL_DECODE", raising=False)

        # Global compiler disable
        monkeypatch.setattr(args, "disable_comfy_compiler", True)
        assert not hpu_qwen3vl.can_compile_decode(model, embeds)
        monkeypatch.setattr(args, "disable_comfy_compiler", False)

        # Forward hook bypass
        handle = model.model.layers[0].register_forward_hook(lambda m, i, o: o)
        try:
            assert not hpu_qwen3vl.can_compile_decode(model, embeds)
        finally:
            handle.remove()

        # LoRA / weight_function bypass
        model.model.layers[0].self_attn.q_proj.weight_function = [lambda w: w]
        try:
            assert not hpu_qwen3vl.can_compile_decode(model, embeds)
        finally:
            model.model.layers[0].self_attn.q_proj.weight_function = []

        assert hpu_qwen3vl.can_compile_decode(model, embeds)


def test_llama_shared_fp8_prefill_matches_separate(hpu_env):
    model = _make_small_qwen3vl(quantized=True, num_layers=1, seed=103)
    layer = model.model.layers[0]
    g = torch.Generator().manual_seed(61)
    x = (torch.randn(1, 16, 512, generator=g) * 0.3).to("hpu", dtype=torch.bfloat16)

    with torch.no_grad():
        # MLP shared FP8 prequant vs separate gate_proj / up_proj calls
        mlp = layer.mlp
        out_shared = mlp(x)
        out_sep = mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
        assert torch.equal(out_shared, out_sep)

        # Attention shared FP8 prequant vs separate q/k/v projections
        attn = layer.self_attn
        flat = x.reshape(-1, x.shape[-1])
        scale = flat.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
        q_flat = torch.ops.hpu.cast_to_fp8_v2(flat, scale.reciprocal(), False, False, torch.float8_e4m3fn)[0]
        scale_1d = scale.squeeze(-1)
        q_sh = comfy.ops.hpu_fp8_linear_prequant(attn.q_proj, x, q_flat, scale_1d)
        k_sh = comfy.ops.hpu_fp8_linear_prequant(attn.k_proj, x, q_flat, scale_1d)
        v_sh = comfy.ops.hpu_fp8_linear_prequant(attn.v_proj, x, q_flat, scale_1d)
        assert torch.equal(q_sh, attn.q_proj(x))
        assert torch.equal(k_sh, attn.k_proj(x))
        assert torch.equal(v_sh, attn.v_proj(x))
