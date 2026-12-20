"""Krea 2 (K2) — single-stream MMDiT.

Text tokens produced by a Qwen3-VL-4B 12-layer ``txtfusion`` adapter and patchified image tokens are
concatenated into one sequence and run through ``layers`` shared transformer blocks with
AdaLN-single modulation, GQA + per-head QK-norm + sigmoid-gated attention, SwiGLU MLP, and 3-axis RoPE.
"""

from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

import comfy.model_management
import comfy.model_prefetch
import comfy.patcher_extension
import comfy.ldm.common_dit
import comfy.utils
from comfy.ldm.flux.layers import EmbedND, timestep_embedding
from comfy.ldm.flux.math import apply_rope
from comfy.ldm.krea2 import hpu as krea2_hpu
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_masked
from comfy.ldm.modules.torus import torus_layout


class RMSNorm(nn.Module):
    """RMSNorm with the reference ``(1 + scale)`` weight convention (scale stored zero-centered)."""

    def __init__(self, features: int, eps: float = 1e-5, device=None, dtype=None, operations=None):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.empty(features, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        weight = comfy.model_management.cast_to(self.scale, dtype=torch.float32, device=x.device) + 1.0
        return F.rms_norm(x.float(), (x.shape[-1],), weight=weight, eps=self.eps).to(dtype)


class QKNorm(nn.Module):
    def __init__(self, dim: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.qnorm = RMSNorm(dim, device=device, dtype=dtype, operations=operations)
        self.knorm = RMSNorm(dim, device=device, dtype=dtype, operations=operations)

    def forward(self, q, k):
        return self.qnorm(q), self.knorm(k)


class SwiGLU(nn.Module):
    def __init__(self, features: int, multiplier: int, bias: bool = False, multiple: int = 128,
                 device=None, dtype=None, operations=None):
        super().__init__()
        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)
        self.gate = operations.Linear(features, mlpdim, bias=bias, device=device, dtype=dtype)
        self.up = operations.Linear(features, mlpdim, bias=bias, device=device, dtype=dtype)
        self.down = operations.Linear(mlpdim, features, bias=bias, device=device, dtype=dtype)

    def forward(self, x):
        if x.device.type == "hpu" and not krea2_hpu.krea2_opt_disabled():
            g = krea2_hpu.krea2_fp8_linear(self.gate, x)
            u = krea2_hpu.krea2_fp8_linear(self.up, x)
            return krea2_hpu.krea2_fp8_linear(self.down, F.silu(g).mul_(u))
        return self.down(F.silu(self.gate(x)).mul_(self.up(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, kvheads: Optional[int] = None, bias: bool = False,
                 device=None, dtype=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // self.heads
        self.wq = operations.Linear(dim, self.headdim * self.heads, bias=bias, device=device, dtype=dtype)
        self.wk = operations.Linear(dim, self.headdim * self.kvheads, bias=bias, device=device, dtype=dtype)
        self.wv = operations.Linear(dim, self.headdim * self.kvheads, bias=bias, device=device, dtype=dtype)
        self.gate = operations.Linear(dim, dim, bias=bias, device=device, dtype=dtype)
        self.qknorm = QKNorm(self.headdim, device=device, dtype=dtype, operations=operations)
        self.wo = operations.Linear(dim, dim, bias=bias, device=device, dtype=dtype)

    def forward(self, x, freqs=None, mask=None, transformer_options={}):
        transformer_patches = transformer_options.get("patches", {})
        extra_options = transformer_options.copy()
        if x.device.type == "hpu" and not krea2_hpu.krea2_opt_disabled():
            q = krea2_hpu.krea2_fp8_linear(self.wq, x)
            k = krea2_hpu.krea2_fp8_linear(self.wk, x)
            v = krea2_hpu.krea2_fp8_linear(self.wv, x)
            gate = krea2_hpu.krea2_fp8_linear(self.gate, x)
        else:
            q, k, v, gate = self.wq(x), self.wk(x), self.wv(x), self.gate(x)
        q = rearrange(q, "B L (H D) -> B H L D", H=self.heads)
        k = rearrange(k, "B L (H D) -> B H L D", H=self.kvheads)
        v = rearrange(v, "B L (H D) -> B H L D", H=self.kvheads)
        q, k = self.qknorm(q, k)

        if "block_index" in transformer_options and "attn1_patch" in transformer_patches:
            for p in transformer_patches["attn1_patch"]:
                out = p(q, k, v, pe=freqs, attn_mask=mask, extra_options=extra_options)
                q, k, v = out.get("q", q), out.get("k", k), out.get("v", v)
                freqs, mask = out.get("pe", freqs), out.get("attn_mask", mask)

        if freqs is not None:
            q, k = apply_rope(q, k, freqs)
        if self.kvheads != self.heads:
            rep = self.heads // self.kvheads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        out = optimized_attention_masked(q, k, v, self.heads, mask=mask, skip_reshape=True,
                                         preferred_attention=self.comfy_attention, transformer_options=transformer_options)

        if "block_index" in transformer_options and "attn1_output_patch" in transformer_patches:
            for p in transformer_patches["attn1_output_patch"]:
                out = p(out, extra_options)

        if x.device.type == "hpu" and not krea2_hpu.krea2_opt_disabled():
            return krea2_hpu.krea2_fp8_linear(self.wo, out * F.sigmoid(gate))
        return self.wo(out * F.sigmoid(gate))


class SimpleModulation(nn.Module):
    def __init__(self, dim: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.lin = nn.Parameter(torch.empty(2, dim, device=device, dtype=dtype))

    def forward(self, vec):
        out = vec + comfy.model_management.cast_to(self.lin, dtype=vec.dtype, device=vec.device).unsqueeze(0)
        scale, shift = out.chunk(2, dim=1)
        return scale, shift


class DoubleSharedModulation(nn.Module):
    def __init__(self, dim: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.lin = nn.Parameter(torch.empty(6 * dim, device=device, dtype=dtype))

    def forward(self, vec):
        out = vec + comfy.model_management.cast_to(self.lin, dtype=vec.dtype, device=vec.device)
        return out.chunk(6, dim=-1)


class TextFusionBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None, device=None, dtype=None, operations=None):
        super().__init__()
        self.prenorm = RMSNorm(features, device=device, dtype=dtype, operations=operations)
        self.postnorm = RMSNorm(features, device=device, dtype=dtype, operations=operations)
        self.attn = Attention(features, heads, kvheads=kvheads, bias=bias, device=device, dtype=dtype, operations=operations)
        self.mlp = SwiGLU(features, multiplier, bias, device=device, dtype=dtype, operations=operations)

    def forward(self, x, mask=None, transformer_options={}):
        x = x + self.attn(self.prenorm(x), mask=mask, transformer_options=transformer_options)
        x = x + self.mlp(self.postnorm(x))
        return x


class TextFusionTransformer(nn.Module):
    def __init__(self, num_txt_layers, txt_dim, heads, multiplier, bias=False, kvheads=None, device=None, dtype=None, operations=None):
        super().__init__()
        self.layerwise_blocks = nn.ModuleList([
            TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads, device=device, dtype=dtype, operations=operations)
            for _ in range(2)
        ])
        self.projector = operations.Linear(num_txt_layers, 1, bias=False, device=device, dtype=dtype)
        self.refiner_blocks = nn.ModuleList([
            TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads, device=device, dtype=dtype, operations=operations)
            for _ in range(2)
        ])

    def forward(self, x, mask=None, transformer_options={}):
        hpu_out = krea2_hpu.run_txtfusion_hpu(self, x, mask, transformer_options)
        if hpu_out is not None:
            return hpu_out
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        for block in self.layerwise_blocks:
            x = block(x.contiguous(), mask=None, transformer_options=transformer_options)
        x = rearrange(x, "(b l) n d -> b l d n", b=b, l=l)
        x = self.projector(x).squeeze(-1)
        for block in self.refiner_blocks:
            x = block(x, mask=mask, transformer_options=transformer_options)
        return x


class SingleStreamBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None, device=None, dtype=None, operations=None):
        super().__init__()
        self.mod = DoubleSharedModulation(features, device=device, dtype=dtype, operations=operations)
        self.prenorm = RMSNorm(features, device=device, dtype=dtype, operations=operations)
        self.postnorm = RMSNorm(features, device=device, dtype=dtype, operations=operations)
        self.attn = Attention(features, heads, kvheads=kvheads, bias=bias, device=device, dtype=dtype, operations=operations)
        self.mlp = SwiGLU(features, multiplier, bias, device=device, dtype=dtype, operations=operations)

    def forward(self, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options={}):
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        if timestep_zero_index is not None:
            bs = x.shape[0]
            ref_prescale = prescale[bs:]
            ref_preshift = preshift[bs:]
            ref_pregate = pregate[bs:]
            ref_postscale = postscale[bs:]
            ref_postshift = postshift[bs:]
            ref_postgate = postgate[bs:]
            prescale = prescale[:bs]
            preshift = preshift[:bs]
            pregate = pregate[:bs]
            postscale = postscale[:bs]
            postshift = postshift[:bs]
            postgate = postgate[:bs]

            pre = self.prenorm(x)
            pre[:, :timestep_zero_index].mul_(1 + prescale).add_(preshift)
            pre[:, timestep_zero_index:].mul_(1 + ref_prescale).add_(ref_preshift)
            attn = self.attn(pre, freqs, mask, transformer_options=transformer_options)
            del pre
            attn[:, :timestep_zero_index].mul_(pregate)
            attn[:, timestep_zero_index:].mul_(ref_pregate)
            x = x + attn
            del attn

            post = self.postnorm(x)
            post[:, :timestep_zero_index].mul_(1 + postscale).add_(postshift)
            post[:, timestep_zero_index:].mul_(1 + ref_postscale).add_(ref_postshift)
            mlp = self.mlp(post)
            del post
            mlp[:, :timestep_zero_index].mul_(postgate)
            mlp[:, timestep_zero_index:].mul_(ref_postgate)
            x = x + mlp
            del mlp
            return x

        x = x + pregate * self.attn((1 + prescale) * self.prenorm(x) + preshift, freqs, mask, transformer_options=transformer_options)
        x = x + postgate * self.mlp((1 + postscale) * self.postnorm(x) + postshift)
        return x


class LastLayer(nn.Module):
    def __init__(self, features, patch, channels, device=None, dtype=None, operations=None):
        super().__init__()
        self.norm = RMSNorm(features, device=device, dtype=dtype, operations=operations)
        self.linear = operations.Linear(features, patch * patch * channels, bias=True, device=device, dtype=dtype)
        self.modulation = SimpleModulation(features, device=device, dtype=dtype, operations=operations)

    def forward(self, x, tvec):
        scale, shift = self.modulation(tvec)
        x = (1 + scale) * self.norm(x) + shift
        return self.linear(x)


class SingleStreamDiT(nn.Module):
    def __init__(self, features=6144, tdim=256, txtdim=2560, heads=48, kvheads=12, multiplier=4,
                 layers=28, patch=2, channels=16, bias=False, theta=1e3, txtlayers=12,
                 txtheads=20, txtkvheads=20, default_ref_method=None, image_model=None,
                 device=None, dtype=None, operations=None, **kwargs):
        super().__init__()
        self.dtype = dtype
        self.diffusion_graphs = comfy.model_prefetch.diffusion_graphs_enabled()
        self.patch = patch
        self.channels = channels
        self.tdim = tdim
        self.heads = heads
        self.txtdim = txtdim
        self.txtlayers = txtlayers
        self.default_ref_method = default_ref_method

        headdim = features // heads
        axes = [headdim - 12 * (headdim // 16), 6 * (headdim // 16), 6 * (headdim // 16)]
        assert sum(axes) == headdim, f"axes {axes} sum != headdim {headdim}"
        self.pe_embedder = EmbedND(dim=headdim, theta=int(theta), axes_dim=axes)

        self.first = operations.Linear(channels * patch ** 2, features, bias=True, device=device, dtype=dtype)
        self.blocks = nn.ModuleList([
            SingleStreamBlock(features, heads, multiplier, bias, kvheads, device=device, dtype=dtype, operations=operations)
            for _ in range(layers)
        ])
        self.tmlp = nn.Sequential(
            operations.Linear(tdim, features, device=device, dtype=dtype),
            nn.GELU(approximate="tanh"),
            operations.Linear(features, features, device=device, dtype=dtype),
        )
        self.txtfusion = TextFusionTransformer(txtlayers, txtdim, txtheads, multiplier, bias, txtkvheads,
                                               device=device, dtype=dtype, operations=operations)
        self.txtmlp = nn.Sequential(
            RMSNorm(txtdim, device=device, dtype=dtype, operations=operations),
            operations.Linear(txtdim, features, device=device, dtype=dtype),
            nn.GELU(approximate="tanh"),
            operations.Linear(features, features, device=device, dtype=dtype),
        )
        self.last = LastLayer(features, patch, channels, device=device, dtype=dtype, operations=operations)
        self.tproj = nn.Sequential(
            nn.GELU(approximate="tanh"),
            operations.Linear(features, features * 6, device=device, dtype=dtype),
        )

    def forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        # Attention patches can retain KV tensors across steps and training saves activations for backward.
        compile_allocations = not comfy.model_management.in_training and not transformer_options.get("patches")
        with comfy.model_prefetch.malloc_graph_scope(x.device) if compile_allocations else nullcontext():
            return comfy.patcher_extension.WrapperExecutor.new_class_executor(
                self._forward,
                self,
                comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options),
            ).execute(x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs)

    def process_img(self, x, index=0):
        patch = self.patch
        x = comfy.ldm.common_dit.pad_to_patch_size(x, (patch, patch))
        h, w = x.shape[-2] // patch, x.shape[-1] // patch
        img = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)

        img_ids = torch.zeros(h, w, 3, device=x.device, dtype=torch.float32)
        img_ids[..., 0] = index
        img_ids[..., 1] = torch.arange(h, device=x.device, dtype=torch.float32)[:, None]
        img_ids[..., 2] = torch.arange(w, device=x.device, dtype=torch.float32)[None, :]
        return img, img_ids.reshape(1, h * w, 3).repeat(x.shape[0], 1, 1), h, w

    def preprocess_text(self, context, height, width, transformer_options={}):
        unpacked = self._unpack_context(context)
        txt = self.txtfusion(unpacked, mask=None, transformer_options=transformer_options)
        txt = self.txtmlp(txt)
        h_ = (height + self.patch - 1) // self.patch
        w_ = (width + self.patch - 1) // self.patch
        txtlen = txt.shape[1]
        cos, sin, pe_cs = krea2_hpu.get_krea2_rope_tables(self.pe_embedder, txtlen, h_, w_, txt.device)
        rope = {"cos": cos, "sin": sin, "pe_cs": pe_cs, "shape": (h_, w_), "txtlen": txtlen}
        return txt, rope

    def _forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={},
                 prepared_context=None, prepared_rope=None, **kwargs):
        transformer_options = transformer_options.copy()
        temporal = x.ndim == 5
        if temporal:
            b5, c5, t5, h5, w5 = x.shape
            x = x.reshape(b5 * t5, c5, h5, w5)
        bs, _, h_orig, w_orig = x.shape
        patch = self.patch

        img, imgpos, h_, w_ = self.process_img(x)
        img_tokens = img.shape[1]
        grids = [0]  # target and same-size references, which wrap together
        timestep_zero_index = None
        ref_method = kwargs.get("ref_latents_method", self.default_ref_method)
        has_refs = ref_method is not None and ref_latents is not None and len(ref_latents) > 0
        if has_refs:
            ref_tokens = []
            ref_pos = []
            ref_num_tokens = []
            for index, ref in enumerate(ref_latents, 1):
                if ref.ndim == 5:
                    rb, rc, rt, rh5, rw5 = ref.shape
                    ref = ref.reshape(rb * rt, rc, rh5, rw5)
                ref = comfy.utils.repeat_to_batch_size(ref, bs)
                kontext, kontext_ids, ref_h, ref_w = self.process_img(ref, index=index)
                if (ref_h, ref_w) == (h_, w_):
                    grids.append(img_tokens + sum(ref_num_tokens))
                ref_tokens.append(kontext)
                ref_pos.append(kontext_ids)
                ref_num_tokens.append(kontext.shape[1])
            img = torch.cat([img] + ref_tokens, dim=1)
            imgpos = torch.cat([imgpos] + ref_pos, dim=1)
            del ref_tokens, ref_pos
            if ref_method == "index_timestep_zero":
                timestep_zero_index = img_tokens
            transformer_options["reference_image_num_tokens"] = ref_num_tokens

        img = self.first(img)

        t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
        tvec = self.tproj(t)
        if timestep_zero_index is not None:
            t0 = self.tmlp(timestep_embedding(torch.zeros_like(timesteps), self.tdim).unsqueeze(1).to(img.dtype))
            tvec = torch.cat((tvec, self.tproj(t0)), dim=0)

        patches = transformer_options.get("patches", {})
        tiling = transformer_options.get("seamless_tiling")
        static_inputs = (
            not krea2_hpu.krea2_opt_disabled()
            and not krea2_hpu.krea2_phase1_only()
            and not comfy.model_management.in_training
            and not torch.is_grad_enabled()
            and not comfy.ops.has_forward_hooks(self)
            and not has_refs
            and timestep_zero_index is None
            and attention_mask is None
            and not tiling
            and not any(transformer_options.get(name) for name in ("patches", "patches_replace", "wrappers", "callbacks", "optimized_attention_override"))
        )
        use_prepared = (
            static_inputs
            and prepared_context is not None
            and isinstance(prepared_rope, dict)
            and prepared_rope.get("shape") == (h_, w_)
            and prepared_rope.get("txtlen") == context.shape[1]
            and prepared_context.shape[0] == bs
            and prepared_context.dtype == img.dtype
            and prepared_context.device == img.device
            and prepared_rope.get("cos") is not None
            and prepared_rope.get("sin") is not None
            and prepared_rope["cos"].device == img.device
            and prepared_rope["sin"].device == img.device
        )

        if use_prepared:
            context = prepared_context
        else:
            # context arrives as (B, seq, txtlayers*txtdim); reshape to (B, txtlayers, seq, txtdim).
            context = self._unpack_context(context)
            context = self.txtfusion(context, mask=None, transformer_options=transformer_options)
            context = self.txtmlp(context)

        txtlen = context.shape[1]
        device = context.device
        txtpos = None
        if not use_prepared:
            txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)

        if "post_input" in patches:
            for p in patches["post_input"]:
                out = p({"img": img, "txt": context, "img_ids": imgpos, "txt_ids": txtpos, "transformer_options": transformer_options})
                img, context = out["img"], out["txt"]
                imgpos, txtpos = out["img_ids"], out["txt_ids"]

        combined = torch.cat((context, img), dim=1)
        del context, img
        if timestep_zero_index is not None:
            timestep_zero_index += txtlen

        cos = sin = pe_cs = freqs = None
        if use_prepared:
            cos = prepared_rope["cos"]
            sin = prepared_rope["sin"]
            pe_cs = prepared_rope.get("pe_cs")
        elif static_inputs and device.type == "hpu" and combined.dtype == torch.bfloat16:
            cos, sin, pe_cs = krea2_hpu.get_krea2_rope_tables(self.pe_embedder, txtlen, h_, w_, device)
        else:
            # Position ids: text at 0, image at (0, h_idx, w_idx).
            pos = torch.cat((txtpos, imgpos), dim=1)
            freqs = self.pe_embedder(pos)
            del pos

        def _ensure_freqs():
            nonlocal freqs, txtpos
            if freqs is None:
                if txtpos is None:
                    txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)
                pos = torch.cat((txtpos, imgpos), dim=1)
                freqs = self.pe_embedder(pos)
            return freqs

        if tiling:
            _ensure_freqs()
            # one key per position: a KV cache drops the reference tokens but keeps their keys
            transformer_options["torus"] = [torus_layout(freqs.shape[2], [(txtlen + g, 1) for g in grids], [(0, txtlen)], (1, h_, w_), tiling, freqs[0, 0, txtlen:txtlen + h_ * w_])]

        transformer_options["total_blocks"] = len(self.blocks)
        transformer_options["block_type"] = "single"
        transformer_options["img_slice"] = [txtlen, combined.shape[1]]
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), x.device, transformer_options)
        enable_graph = self.diffusion_graphs and not patches and "optimized_attention_override" not in transformer_options
        pending_events = []
        deferred_res = None
        for i, block in enumerate(self.blocks):
            transformer_options["block_index"] = i
            def core():
                nonlocal combined, deferred_res
                mode = None
                if timestep_zero_index is None and attention_mask is None and cos is not None:
                    mode = krea2_hpu.can_run_compiled_block(block, combined, transformer_options)
                if mode is not None and krea2_hpu.can_use_tpc_kernels(block, combined, mode, pe_cs):
                    _, deferred_res = krea2_hpu.run_compiled_block_tpc(
                        block, combined, tvec, pe_cs, pending_events, deferred_res=deferred_res, allow_defer=True
                    )
                    return
                if deferred_res is not None:
                    flush_out = krea2_hpu.flush_deferred_residual(deferred_res)
                    deferred_res = None
                    if comfy.model_management.in_training or not comfy.model_prefetch.malloc_graph_recording():
                        combined = flush_out
                    else:
                        combined.copy_(flush_out)
                if mode is not None:
                    output = krea2_hpu.run_compiled_block(block, combined, tvec, cos, sin, mode, pending_events)
                else:
                    output = block(combined, tvec, _ensure_freqs(), attention_mask, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)
                if comfy.model_management.in_training or not comfy.model_prefetch.malloc_graph_recording():
                    combined = output
                else:
                    combined.copy_(output)

            comfy.model_prefetch.prefetch_queue_pop(
                prefetch_queue, x.device, block, combined.dtype, core=core, enable_graph=enable_graph,
                malloc_scope="block",
            )

        if deferred_res is not None:
            flush_out = krea2_hpu.flush_deferred_residual(deferred_res)
            deferred_res = None
            if comfy.model_management.in_training or not comfy.model_prefetch.malloc_graph_recording():
                combined = flush_out
            else:
                combined.copy_(flush_out)

        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")
        del txtpos, imgpos

        with comfy.model_prefetch.pause_malloc_graph():
            final = self.last(combined, t)
            out = final[:, txtlen:txtlen + img_tokens, :]
            out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)",
                            h=h_, w=w_, ph=patch, pw=patch, c=self.channels)
            out = out[:, :, :h_orig, :w_orig]
            if temporal:
                out = out.reshape(b5, t5, self.channels, h_orig, w_orig).movedim(1, 2)
        return out

    def _unpack_context(self, context):
        # context: (B, seq, txtlayers*txtdim) -> (B, seq, txtlayers, txtdim).
        b, seq, fused = context.shape
        if fused != self.txtlayers * self.txtdim:
            raise ValueError(
                f"Krea2 expects conditioning with {self.txtlayers}x{self.txtdim}={self.txtlayers * self.txtdim} "
                f"features (a {self.txtlayers}-layer Qwen3-VL stack) but got {fused}. "
                f"Load the text encoder with CLIPLoader type 'krea2'."
            )
        return context.reshape(b, seq, self.txtlayers, self.txtdim)
