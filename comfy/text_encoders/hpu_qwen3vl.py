"""Modular HPU compilation, Gaudi2 TPC kernels, and batched on-device decode for Qwen3-VL."""
from functools import lru_cache
import os

import torch
import torch.nn.functional as F
from tqdm import tqdm

import comfy.model_management
import comfy.ops
import comfy.utils

from . import hpu_qwen35_tpc
from .hpu_qwen35 import (
    _divisor,
    _dummy_bf16,
    _dummy_f32_2d,
    _dummy_u8,
    _finish_topk_probs,
    _fp8_proj_raw,
    _linear_raw,
    _rms_norm,
    _rms_quant_raw,
    _weight_pair,
)
from .llama import Llama2_, TransformerBlock, apply_penalty, generate_dtype, penalty_active

if comfy.model_management.hpu_available:
    from habana_frameworks.torch.hpex.kernels import FusedSDPA


MAX_BATCH_STEPS = 16
DEFAULT_BATCH_STEPS = 8
DEFAULT_LAYERS_PER_STAGE = 6
KV_HEADROOM = MAX_BATCH_STEPS + 8
KV_INIT_SLACK = 512
KV_GROW_STEP = 1024
KV_BUCKET_ALIGN = 256


@lru_cache(maxsize=4)
def _dummy_anc_neg1(device):
    return torch.full((1, 1), -1, dtype=torch.int32, device=device)


def _bucket_cap(need, max_cap, align=KV_BUCKET_ALIGN):
    return min(max_cap, ((need + align - 1) // align) * align)


def _rms_norm_fp32(x, weight, eps, add_one=False):
    w = (weight + 1.0) if add_one else weight
    return F.rms_norm(x, weight.shape, weight=w, eps=eps)


def _rms_bf16_raw(x, res, weight, eps, add_one, use_tpc_rms, has_res=False, dummy_bf=None):
    if use_tpc_rms:
        flat_x = x.reshape(-1, x.shape[-1])
        flat_r = res.reshape(-1, res.shape[-1]) if has_res else dummy_bf
        ox, oy, _, _ = hpu_qwen35_tpc.rmsnorm_quant(
            flat_x, flat_r, weight, int(has_res), int(add_one), 2, eps,
        )
        nx = ox.reshape(x.shape) if has_res else x
        return nx, oy.reshape(x.shape)
    nx = (x + res) if has_res else x
    return nx, _rms_norm_fp32(nx, weight, eps, add_one)


def _qwen3vl_mlp_raw(x, o_out, post_nw, eps, add_one, gate_w, gate_s, up_w, up_s, down_w, down_s,
                     divisor, shared_quant, use_tpc_rms, use_tpc_silu, dummy_bf, split_out=False):
    if shared_quant and gate_s is not None and up_s is not None:
        x, _, qm, sm = _rms_quant_raw(
            x, o_out, post_nw, eps, add_one, divisor, use_tpc_rms,
            has_res=True, store_norm=False, dummy_bf=dummy_bf,
        )
        gate = _fp8_proj_raw(qm, sm, gate_w, gate_s, x.shape, x.dtype)
        up = _fp8_proj_raw(qm, sm, up_w, up_s, x.shape, x.dtype)
    else:
        x, xm = _rms_bf16_raw(
            x, o_out, post_nw, eps, add_one, use_tpc_rms, has_res=True, dummy_bf=dummy_bf,
        )
        gate = _linear_raw(xm, gate_w, gate_s, divisor)
        up = _linear_raw(xm, up_w, up_s, divisor)
    if use_tpc_silu and down_s is not None:
        qd, sd = hpu_qwen35_tpc.silu_mul_quant(
            gate.reshape(-1, gate.shape[-1]), up.reshape(-1, up.shape[-1]),
        )
        down_out = _fp8_proj_raw(qd, sd, down_w, down_s, x.shape, x.dtype)
    else:
        down_out = _linear_raw(F.silu(gate) * up, down_w, down_s, divisor)
    if split_out:
        return x, down_out
    return x + down_out


def _qwen3vl_layer_core(x, in_res, w_tup, kc, vc, attn_mask, rot_tab, pos_i32, divisor, dummy_bf,
                        cfg_tup, shared_quant, use_tpc_rms, use_tpc_qk, use_tpc_silu, split_out=False):
    (in_nw, q_w, q_s, k_w, k_s, v_w, v_s, qn_w, kn_w, o_w, o_s,
     post_nw, gate_w, gate_s, up_w, up_s, down_w, down_s) = w_tup
    num_heads, num_kv_heads, head_dim, eps, add_one = cfg_tup
    bs, seq, _ = x.shape

    if shared_quant and q_s is not None and k_s is not None and v_s is not None:
        x, _, qx, sx = _rms_quant_raw(
            x, in_res, in_nw, eps, add_one, divisor, use_tpc_rms,
            has_res=(in_res is not None), store_norm=False, dummy_bf=dummy_bf,
        )
        xq = _fp8_proj_raw(qx, sx, q_w, q_s, x.shape, x.dtype)
        xk = _fp8_proj_raw(qx, sx, k_w, k_s, x.shape, x.dtype)
        xv = _fp8_proj_raw(qx, sx, v_w, v_s, x.shape, x.dtype)
    else:
        x, xn = _rms_bf16_raw(
            x, in_res, in_nw, eps, add_one, use_tpc_rms,
            has_res=(in_res is not None), dummy_bf=dummy_bf,
        )
        xq = _linear_raw(xn, q_w, q_s, divisor)
        xk = _linear_raw(xn, k_w, k_s, divisor)
        xv = _linear_raw(xn, v_w, v_s, divisor)

    if use_tpc_qk:
        xq, xk = hpu_qwen35_tpc.qwen3vl_qk_norm_rope(
            xq.reshape(seq, -1), xk.reshape(seq, -1), qn_w, kn_w, rot_tab, pos_i32,
            num_heads, num_kv_heads, int(add_one), eps,
        )
        xv = xv.view(bs, seq, num_kv_heads, head_dim).transpose(1, 2)
    else:
        xq = _rms_norm(xq.view(bs, seq, num_heads, head_dim), qn_w, eps, add_one).transpose(1, 2)
        xk = _rms_norm(xk.view(bs, seq, num_kv_heads, head_dim), kn_w, eps, add_one).transpose(1, 2)
        xv = xv.view(bs, seq, num_kv_heads, head_dim).transpose(1, 2)
        cs = rot_tab.index_select(0, pos_i32)
        cos128 = torch.cat((cs[:, :64], cs[:, :64]), dim=-1).view(1, 1, seq, 128)
        sin128 = torch.cat((cs[:, 64:], cs[:, 64:]), dim=-1).view(1, 1, seq, 128)
        xq = torch.ops.hpu.rotary_pos_embedding(xq.float(), sin128, cos128, None, 0, 0).to(xq.dtype)
        xk = torch.ops.hpu.rotary_pos_embedding(xk.float(), sin128, cos128, None, 0, 0).to(xk.dtype)

    kc.index_copy_(2, pos_i32, xk)
    vc.index_copy_(2, pos_i32, xv)

    attn_out = FusedSDPA.apply(xq, kc, vc, attn_mask, 0.0, False, None, "fp32", False)
    attn_out = attn_out.transpose(1, 2).reshape(bs, seq, -1)
    o_out = _linear_raw(attn_out, o_w, o_s, divisor)

    return _qwen3vl_mlp_raw(
        x, o_out, post_nw, eps, add_one, gate_w, gate_s, up_w, up_s, down_w, down_s,
        divisor, shared_quant, use_tpc_rms, use_tpc_silu, dummy_bf, split_out=split_out,
    )


def _stage_first_fn(tok_i32, embed_w, w_tups, ks, vs, kv_arange, rot_tab, pos_i32, divisor, dummy_bf,
                    cfg_tup, shared_quant, use_tpc_rms, use_tpc_qk, use_tpc_silu, chain_res):
    x = F.embedding(tok_i32.view(1, 1), embed_w).to(ks[0].dtype)
    visible = kv_arange <= pos_i32.view(1, 1, 1, 1)
    attn_mask = torch.zeros(visible.shape, device=x.device, dtype=x.dtype).masked_fill(~visible, float("-inf"))
    res = None
    for idx in range(len(w_tups)):
        out = _qwen3vl_layer_core(
            x, res, w_tups[idx], ks[idx], vs[idx], attn_mask, rot_tab, pos_i32, divisor, dummy_bf,
            cfg_tup, shared_quant, use_tpc_rms, use_tpc_qk, use_tpc_silu, split_out=chain_res,
        )
        if chain_res:
            x, res = out
        else:
            x, res = out, None
    return (x, res, attn_mask) if chain_res else (x, dummy_bf, attn_mask)


def _stage_mid_fn(x, in_res, attn_mask, w_tups, ks, vs, rot_tab, pos_i32, divisor, dummy_bf,
                  cfg_tup, shared_quant, use_tpc_rms, use_tpc_qk, use_tpc_silu, chain_res):
    res = in_res if chain_res else None
    for idx in range(len(w_tups)):
        out = _qwen3vl_layer_core(
            x, res, w_tups[idx], ks[idx], vs[idx], attn_mask, rot_tab, pos_i32, divisor, dummy_bf,
            cfg_tup, shared_quant, use_tpc_rms, use_tpc_qk, use_tpc_silu, split_out=chain_res,
        )
        if chain_res:
            x, res = out
        else:
            x, res = out, None
    return (x, res) if chain_res else (x, dummy_bf)


def _head_step_fn(x, in_res, final_nw, lm_w, lm_s, pen_mask_u8, rand_u, pos_i32, tok_buf, ring_slot,
                  divisor, dummy_bf, dummy_u8, dummy_anc, dummy_f32_2d,
                  eps, add_one, chain_res, do_sample, temperature, top_k, top_p, min_p,
                  repetition_penalty, presence_penalty, has_pen, use_tpc_rms, use_tpc_topk, use_tpc_sample):
    if final_nw is not None:
        if use_tpc_rms and lm_s is not None:
            _, _, qlm, slm = _rms_quant_raw(
                x, in_res if chain_res else None, final_nw, eps, add_one, divisor, True,
                has_res=chain_res, store_norm=False, dummy_bf=dummy_bf,
            )
            logits = _fp8_proj_raw(qlm, slm, lm_w, lm_s, x.shape, x.dtype)
        elif use_tpc_rms:
            _, x = _rms_bf16_raw(
                x, in_res if chain_res else None, final_nw, eps, add_one, True,
                has_res=chain_res, dummy_bf=dummy_bf,
            )
            logits = _linear_raw(x, lm_w, lm_s, divisor)
        else:
            if chain_res:
                x = x + in_res
            x = _rms_norm(x, final_nw, eps, add_one)
            logits = _linear_raw(x, lm_w, lm_s, divisor)
    else:
        if chain_res:
            x = x + in_res
        logits = _linear_raw(x, lm_w, lm_s, divisor)

    rows_lg = logits[0]  # [1, vocab]

    if not do_sample:
        if has_pen and use_tpc_topk:
            _, top_idx_i32 = hpu_qwen35_tpc.topk(
                rows_lg, pen_mask_u8, dummy_anc, 1, 1, float(presence_penalty), float(repetition_penalty),
            )
            if use_tpc_sample:
                next_tok, new_pos = hpu_qwen35_tpc.qwen3vl_sample_step(
                    dummy_f32_2d, top_idx_i32, dummy_f32_2d, pos_i32, 0, 1.0, 1.0, 0.0,
                )
            else:
                next_tok = top_idx_i32.reshape(1)
                new_pos = pos_i32 + 1
        elif has_pen:
            pen_lg = torch.where(
                pen_mask_u8.to(torch.bool).unsqueeze(0),
                apply_penalty(rows_lg.float(), repetition_penalty, presence_penalty),
                rows_lg.float(),
            )
            next_tok = pen_lg.argmax(dim=-1).to(torch.int32)
            new_pos = pos_i32 + 1
        else:
            next_tok = rows_lg.argmax(dim=-1).to(torch.int32)
            new_pos = pos_i32 + 1
    elif use_tpc_topk and use_tpc_sample and 0 < top_k <= 24:
        pm_arg = pen_mask_u8 if has_pen else dummy_u8
        k = min(top_k, rows_lg.shape[-1])
        top_vals, top_idx_i32 = hpu_qwen35_tpc.topk(
            rows_lg, pm_arg, dummy_anc, k, int(has_pen), float(presence_penalty), float(repetition_penalty),
        )
        next_tok, new_pos = hpu_qwen35_tpc.qwen3vl_sample_step(
            top_vals, top_idx_i32, rand_u, pos_i32, 1, float(temperature), float(top_p), float(min_p),
        )
    else:
        lg_f = rows_lg.float()
        if has_pen:
            lg_f = torch.where(
                pen_mask_u8.to(torch.bool).unsqueeze(0),
                apply_penalty(lg_f, repetition_penalty, presence_penalty),
                lg_f,
            )
        if temperature != 1.0:
            lg_f = lg_f / temperature
        top_indices = None
        if top_k > 0:
            k = min(top_k, lg_f.shape[-1])
            lg_f, top_indices = torch.topk(lg_f, k, dim=-1)
        probs = _finish_topk_probs(lg_f, 1.0, top_p, min_p)
        cdf = probs.cumsum(dim=-1)
        sampled = (cdf <= rand_u).sum(dim=-1, keepdim=True).clamp(max=probs.shape[-1] - 1)
        if top_indices is not None:
            next_tok = top_indices.to(torch.int32).gather(1, sampled).reshape(1)
        else:
            next_tok = sampled.to(torch.int32).reshape(1)
        new_pos = pos_i32 + 1

    pos_i32.copy_(new_pos)
    tok_buf.copy_(next_tok)
    ring_slot.copy_(next_tok)
    if has_pen:
        pen_mask_u8.index_fill_(0, next_tok.long(), 1)
    return next_tok


@lru_cache(maxsize=1)
def _compiled_stage_first():
    return torch.compile(_stage_first_fn, backend="hpu_backend", fullgraph=True, dynamic=None,
                         options={"force_static_compile": True})


@lru_cache(maxsize=1)
def _compiled_stage_mid():
    return torch.compile(_stage_mid_fn, backend="hpu_backend", fullgraph=True, dynamic=None,
                         options={"force_static_compile": True})


@lru_cache(maxsize=1)
def _compiled_head_step():
    return torch.compile(_head_step_fn, backend="hpu_backend", fullgraph=True, dynamic=None,
                         options={"force_static_compile": True})


def reset_compile_caches():
    for fn in (_compiled_stage_first, _compiled_stage_mid, _compiled_head_step):
        fn.cache_clear()


def can_compile_decode(qwen, embeds, past_key_values=None):
    if (embeds.device.type != "hpu"
            or embeds.dtype != torch.bfloat16
            or embeds.shape[0] != 1
            or os.environ.get("COMFY_HPU_DISABLE_QWEN3VL_DECODE", "0") == "1"
            or comfy.model_management.args.disable_comfy_compiler
            or comfy.model_management.in_training
            or torch.is_grad_enabled()
            or type(qwen.model) is not Llama2_
            or "forward" in qwen.model.__dict__
            or comfy.ops.has_forward_hooks(qwen.model)):
        return False
    cfg = qwen.model.config
    if (cfg.transformer_type != "llama"
            or cfg.head_dim != 128
            or cfg.mlp_activation != "silu"
            or cfg.qkv_bias
            or cfg.q_norm != "gemma3"
            or cfg.k_norm != "gemma3"
            or cfg.num_attention_heads % cfg.num_key_value_heads != 0):
        return False
    if any(p.device != embeds.device or p.dtype != torch.bfloat16 for p in qwen.model.parameters()):
        return False
    for module in qwen.model.modules():
        if isinstance(module, comfy.ops.CastWeightBiasOp):
            if (module.weight_function or module.bias_function or hasattr(module, "_v")
                    or getattr(module, "weight_lowvram_function", None) is not None
                    or getattr(module, "bias_lowvram_function", None) is not None
                    or getattr(module, "_full_precision_mm", False)
                    or getattr(module, "bias", None) is not None
                    or getattr(module, "input_scale", None) is not None
                    or getattr(module, "pre_quant_scale", None) is not None):
                return False
    for layer in qwen.model.layers:
        if type(layer) is not TransformerBlock or layer.self_attn.merged_qkv or layer.mlp.merged_mlp:
            return False
        if layer.self_attn.q_norm is None or layer.self_attn.k_norm is None:
            return False
    if past_key_values is not None:
        if len(past_key_values) != len(qwen.model.layers):
            return False
        for kv in past_key_values:
            if not (isinstance(kv, tuple) and len(kv) == 3 and torch.is_tensor(kv[0]) and torch.is_tensor(kv[1])):
                return False
            if kv[0].ndim != 4 or kv[0].device != embeds.device or kv[0].dtype != torch.bfloat16:
                return False
    return True


def _build_rot_tab(cfg, rope_offset, cap, device):
    theta_num = torch.arange(0, cfg.head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (cfg.rope_theta ** (theta_num / cfg.head_dim))
    if cfg.rope_scale is not None:
        scale = cfg.rope_scale[0] if isinstance(cfg.rope_scale, list) else cfg.rope_scale
        inv_freq = inv_freq / scale
    positions = torch.arange(rope_offset, rope_offset + cap, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()


def build_decode_runner(qwen, embeds, pkv, rope_offset=0, *,
                        do_sample=True, temperature=1.0, top_k=50, top_p=0.9, min_p=0.0,
                        repetition_penalty=1.0, presence_penalty=0.0, seed=42,
                        pen_mask=None, init_pos=0, init_token=None, max_cache_len=None,
                        use_tpc=None, use_tpc_rms=None, use_tpc_silu=None, use_tpc_qk=None,
                        use_tpc_topk=None, use_tpc_sample=None,
                        layers_per_stage=None, batch_steps=None):
    """Build request-local modular compiled HPU decode runner for Qwen3-VL (BF16 & FP8)."""
    if not can_compile_decode(qwen, embeds, pkv):
        return None

    device = embeds.device
    cfg = qwen.model.config
    divisor = _divisor(device)
    dummy_bf = _dummy_bf16(device)
    dummy_u8 = _dummy_u8(device)
    dummy_anc = _dummy_anc_neg1(device)
    dummy_f32_2d = _dummy_f32_2d(device)

    lps = layers_per_stage if layers_per_stage is not None else int(
        os.environ.get("COMFY_HPU_QWEN3VL_STAGE_LAYERS", str(DEFAULT_LAYERS_PER_STAGE))
    )
    lps = max(1, min(lps, len(qwen.model.layers)))
    b_steps = batch_steps if batch_steps is not None else int(
        os.environ.get("COMFY_HPU_QWEN3VL_BATCH_STEPS", str(DEFAULT_BATCH_STEPS))
    )
    b_steps = max(1, min(b_steps, MAX_BATCH_STEPS))

    ks = [kv[0] for kv in pkv]
    vs = [kv[1] for kv in pkv]
    cur_cap = ks[0].shape[2]
    max_cap = max(cur_cap, int(max_cache_len)) if max_cache_len is not None else cur_cap
    for kc, vc in zip(ks, vs):
        torch._dynamo.mark_dynamic(kc, 2)
        torch._dynamo.mark_dynamic(vc, 2)

    rot_tab = _build_rot_tab(cfg, rope_offset, cur_cap, device)
    torch._dynamo.mark_dynamic(rot_tab, 0)
    kv_arange = torch.arange(cur_cap, device=device, dtype=torch.int32).view(1, 1, 1, cur_cap)
    torch._dynamo.mark_dynamic(kv_arange, 3)

    eps = cfg.rms_norm_eps
    add_one = bool(cfg.rms_norm_add)
    nh = cfg.num_attention_heads
    nkvh = cfg.num_key_value_heads
    cfg_tup = (nh, nkvh, cfg.head_dim, eps, add_one)

    tpc_enabled = hpu_qwen35_tpc.available if use_tpc is None else (bool(use_tpc) and hpu_qwen35_tpc.available)
    _use_tpc_rms = (tpc_enabled and cfg.hidden_size % 256 == 0 and cfg.hidden_size <= 4096) if use_tpc_rms is None else (bool(use_tpc_rms) and tpc_enabled)
    # Default off: Synapse bundles PyTorch silu*up + fp8 quant in SRAM with MME gate/up/down.
    _use_tpc_silu = False if use_tpc_silu is None else (bool(use_tpc_silu) and tpc_enabled and cfg.intermediate_size % 256 == 0)
    _use_tpc_qk = (tpc_enabled and cfg.head_dim == 128) if use_tpc_qk is None else (bool(use_tpc_qk) and tpc_enabled)
    lm_head = getattr(qwen.model, "lm_head", None)
    vocab_size = lm_head.weight.shape[0] if lm_head is not None else qwen.model.embed_tokens.weight.shape[0]
    _use_tpc_topk = (tpc_enabled and vocab_size <= 327680) if use_tpc_topk is None else (bool(use_tpc_topk) and tpc_enabled)
    _use_tpc_sample = tpc_enabled if use_tpc_sample is None else (bool(use_tpc_sample) and tpc_enabled)

    layer_ws = []
    all_fp8_layers = True
    for layer in qwen.model.layers:
        a = layer.self_attn
        m = layer.mlp
        qw, qs = _weight_pair(a.q_proj)
        kw, ksc = _weight_pair(a.k_proj)
        vw, vsc = _weight_pair(a.v_proj)
        ow, osc = _weight_pair(a.o_proj)
        gw, gsc = _weight_pair(m.gate_proj)
        uw, usc = _weight_pair(m.up_proj)
        dw, dsc = _weight_pair(m.down_proj)
        if qs is None or ksc is None or vsc is None or gsc is None or usc is None:
            all_fp8_layers = False
        layer_ws.append((
            layer.input_layernorm.weight,
            qw, qs, kw, ksc, vw, vsc,
            a.q_norm.weight, a.k_norm.weight,
            ow, osc,
            layer.post_attention_layernorm.weight,
            gw, gsc, uw, usc, dw, dsc,
        ))

    chain_res = bool(_use_tpc_rms)
    shared_quant = True

    stage_bounds = []
    stages = []
    n_layers = len(layer_ws)
    for start in range(0, n_layers, lps):
        end = min(start + lps, n_layers)
        stage_bounds.append((start, end))
        stages.append([
            tuple(layer_ws[start:end]),
            tuple(ks[start:end]),
            tuple(vs[start:end]),
        ])

    final_nw = qwen.model.norm.weight if qwen.model.norm is not None else None
    if lm_head is not None:
        lm_w, lm_s = _weight_pair(lm_head)
    else:
        lm_w, lm_s = qwen.model.embed_tokens.weight, None
    embed_w = qwen.model.embed_tokens.weight

    stage_first_compiled = _compiled_stage_first()
    stage_mid_compiled = _compiled_stage_mid()
    head_step_compiled = _compiled_head_step()

    pos_i32 = torch.tensor([int(init_pos)], device=device, dtype=torch.int32)
    tok_buf = torch.tensor([int(init_token) if init_token is not None else 0], device=device, dtype=torch.int32)
    ring_toks = torch.zeros((MAX_BATCH_STEPS,), device=device, dtype=torch.int32)

    eff_sample = bool(do_sample and temperature != 0.0)
    cpu_gen = torch.Generator(device="cpu").manual_seed(seed if seed is not None else 42) if eff_sample else None
    u_batch_buf = torch.empty((MAX_BATCH_STEPS, 1, 1), device=device, dtype=torch.float32) if eff_sample else None

    has_pen = bool(pen_mask is not None and penalty_active(repetition_penalty, presence_penalty))
    pen_mask_u8 = pen_mask.to(torch.uint8) if has_pen else dummy_u8

    state = {
        "cur_cap": cur_cap,
        "cur_pos": int(init_pos),
        "grow_count": 0,
        "rot_tab": rot_tab,
        "kv_arange": kv_arange,
    }

    def maybe_grow(n_steps):
        if state["cur_pos"] + n_steps < state["cur_cap"] or state["cur_cap"] >= max_cap:
            return
        grow_step = int(os.environ.get("COMFY_HPU_QWEN3VL_KV_GROW_STEP", str(KV_GROW_STEP)))
        need = state["cur_pos"] + n_steps + 1
        target = max(need + KV_HEADROOM, state["cur_cap"] + grow_step)
        new_cap = min(max_cap, max(need, _bucket_cap(target, max_cap)))
        if new_cap <= state["cur_cap"]:
            return
        valid = state["cur_pos"]
        new_ks = []
        new_vs = []
        for k_old, v_old in zip(ks, vs):
            k_new = torch.zeros((k_old.shape[0], k_old.shape[1], new_cap, k_old.shape[3]), device=device, dtype=k_old.dtype)
            v_new = torch.zeros((v_old.shape[0], v_old.shape[1], new_cap, v_old.shape[3]), device=device, dtype=v_old.dtype)
            if valid > 0:
                k_new[:, :, :valid].copy_(k_old[:, :, :valid])
                v_new[:, :, :valid].copy_(v_old[:, :, :valid])
            torch._dynamo.mark_dynamic(k_new, 2)
            torch._dynamo.mark_dynamic(v_new, 2)
            new_ks.append(k_new)
            new_vs.append(v_new)
        ks[:] = new_ks
        vs[:] = new_vs
        for idx, (s_start, s_end) in enumerate(stage_bounds):
            stages[idx][1] = tuple(ks[s_start:s_end])
            stages[idx][2] = tuple(vs[s_start:s_end])
        new_rot = _build_rot_tab(cfg, rope_offset, new_cap, device)
        torch._dynamo.mark_dynamic(new_rot, 0)
        new_ar = torch.arange(new_cap, device=device, dtype=torch.int32).view(1, 1, 1, new_cap)
        torch._dynamo.mark_dynamic(new_ar, 3)
        state["rot_tab"] = new_rot
        state["kv_arange"] = new_ar
        state["cur_cap"] = new_cap
        state["grow_count"] += 1

    def run_batch(n_steps):
        comfy.model_management.throw_exception_if_processing_interrupted()
        maybe_grow(n_steps)
        if eff_sample:
            u_cpu = torch.rand((n_steps, 1, 1), dtype=torch.float32, generator=cpu_gen)
            u_batch_buf[:n_steps].copy_(u_cpu, non_blocking=True)
        rt = state["rot_tab"]
        ka = state["kv_arange"]
        for s in range(n_steps):
            w0, k0, v0 = stages[0]
            x, res, attn_mask = stage_first_compiled(
                tok_buf, embed_w, w0, k0, v0, ka, rt, pos_i32, divisor, dummy_bf,
                cfg_tup, shared_quant, _use_tpc_rms, _use_tpc_qk, _use_tpc_silu, chain_res,
            )
            torch._dynamo.mark_dynamic(attn_mask, 3)
            for ws_s, ks_s, vs_s in stages[1:]:
                x, res = stage_mid_compiled(
                    x, res, attn_mask, ws_s, ks_s, vs_s, rt, pos_i32, divisor, dummy_bf,
                    cfg_tup, shared_quant, _use_tpc_rms, _use_tpc_qk, _use_tpc_silu, chain_res,
                )
            u_arg = u_batch_buf[s] if eff_sample else dummy_f32_2d
            head_step_compiled(
                x, res, final_nw, lm_w, lm_s, pen_mask_u8, u_arg, pos_i32, tok_buf, ring_toks[s:s + 1],
                divisor, dummy_bf, dummy_u8, dummy_anc, dummy_f32_2d,
                eps, add_one, chain_res, eff_sample, float(temperature), int(top_k), float(top_p), float(min_p),
                float(repetition_penalty), float(presence_penalty), has_pen,
                _use_tpc_rms, _use_tpc_topk, _use_tpc_sample,
            )
        state["cur_pos"] += n_steps
        return ring_toks[:n_steps].tolist()

    return {
        "run_batch": run_batch,
        "batch_steps": b_steps,
        "layers_per_stage": lps,
        "all_fp8_layers": all_fp8_layers,
        "chain_res": chain_res,
        "use_tpc_rms": _use_tpc_rms,
        "use_tpc_qk": _use_tpc_qk,
        "use_tpc_silu": _use_tpc_silu,
        "use_tpc_topk": _use_tpc_topk,
        "use_tpc_sample": _use_tpc_sample,
        "pos_i32": pos_i32,
        "tok_buf": tok_buf,
        "state": state,
    }


def generate_hpu(qwen, embeds, do_sample=True, max_length=256, temperature=1.0, top_k=50, top_p=0.9,
                 min_p=0.0, repetition_penalty=1.0, seed=42, stop_tokens=None, initial_tokens=[],
                 execution_dtype=None, min_tokens=0, presence_penalty=0.0, initial_input_ids=None,
                 position_ids=None, deepstack_embeds=None, visual_pos_masks=None, embeds_info=None,
                 **runner_kwargs):
    """Accelerated HPU generation entrypoint for Qwen3VL (returns None to signal caller fallback)."""
    if initial_input_ids is not None or embeds is None:
        return None
    device = embeds.device
    if execution_dtype is None:
        execution_dtype = generate_dtype(device)
    embeds = embeds.to(execution_dtype)
    if embeds.ndim == 2:
        embeds = embeds.unsqueeze(0)
    if not can_compile_decode(qwen, embeds):
        return None

    if stop_tokens is None:
        stop_tokens = qwen.model.config.stop_tokens
    stop_set = set(stop_tokens)

    prompt_len = embeds.shape[1]
    max_cache_len = prompt_len + max_length + KV_HEADROOM
    init_slack = int(os.environ.get("COMFY_HPU_QWEN3VL_KV_INIT_SLACK", str(KV_INIT_SLACK)))
    init_cap = min(max_cache_len, max(prompt_len + KV_HEADROOM, _bucket_cap(prompt_len + init_slack, max_cache_len)))

    # Zero-initialized contiguous KV cache so FusedSDPA masked tail never sees NaNs.
    cfg = qwen.model.config
    pkv = [
        (
            torch.zeros((embeds.shape[0], cfg.num_key_value_heads, init_cap, cfg.head_dim), device=device, dtype=execution_dtype),
            torch.zeros((embeds.shape[0], cfg.num_key_value_heads, init_cap, cfg.head_dim), device=device, dtype=execution_dtype),
            0,
        )
        for _ in range(cfg.num_hidden_layers)
    ]
    if not can_compile_decode(qwen, embeds, pkv):
        return None

    # Prefill (step 0): clone embeds so TransformerBlock in-place residual never mutates caller's tensor.
    extra = {}
    if deepstack_embeds is not None:
        extra["deepstack_embeds"] = deepstack_embeds
        extra["visual_pos_masks"] = visual_pos_masks
    x, _, pkv = qwen.model.forward(
        None, embeds=embeds.clone(), attention_mask=None, past_key_values=pkv,
        position_ids=position_ids, embeds_info=embeds_info, **extra,
    )
    lg0 = qwen.logits(x)[:, -1]

    penalize = penalty_active(repetition_penalty, presence_penalty)
    pen_mask = None
    if penalize:
        pen_mask = torch.zeros((lg0.shape[-1],), dtype=torch.bool, device=device)
        if len(initial_tokens) > 0:
            pen_mask.index_fill_(0, torch.tensor(initial_tokens, device=device, dtype=torch.long), 1)

    generator = torch.Generator(device=device).manual_seed(seed if seed is not None else 42) if do_sample else None
    tok0_t = qwen.sample_token(
        lg0, temperature, top_k, top_p, min_p, repetition_penalty, [], generator,
        do_sample=do_sample, presence_penalty=presence_penalty, penalty_mask=pen_mask,
    )
    if pen_mask is not None:
        pen_mask.index_fill_(0, tok0_t.reshape(-1), 1)
    tok0 = int(tok0_t[0].item())
    del x, lg0, tok0_t

    generated_ids = [tok0]
    pbar = comfy.utils.ProgressBar(max_length)
    console = tqdm(total=max_length, desc="Generating tokens", initial=1)
    pbar.update(1)
    if tok0 in stop_set or max_length <= 1:
        console.close()
        return generated_ids

    rope_offset = (int(position_ids[:, -1].max()) + 1 - prompt_len) if position_ids is not None else 0
    runner = build_decode_runner(
        qwen, embeds, pkv, rope_offset=rope_offset,
        do_sample=do_sample, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
        repetition_penalty=repetition_penalty, presence_penalty=presence_penalty,
        seed=(seed + 1 if seed is not None else 43),
        pen_mask=pen_mask, init_pos=prompt_len, init_token=tok0, max_cache_len=max_cache_len,
        **runner_kwargs,
    )
    if runner is None:
        console.close()
        return None

    b_steps = runner["batch_steps"]
    run_batch = runner["run_batch"]
    try:
        while len(generated_ids) < max_length:
            rem = max_length - len(generated_ids)
            n = b_steps if rem >= b_steps else rem
            chunk = run_batch(n)
            stop_idx = next((i for i, t in enumerate(chunk) if t in stop_set), None)
            if stop_idx is not None:
                chunk = chunk[:stop_idx + 1]
            generated_ids.extend(chunk)
            pbar.update(len(chunk))
            console.update(len(chunk))
            if stop_idx is not None:
                break
    finally:
        console.close()

    return generated_ids
