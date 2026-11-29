from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
from comfy.text_encoders import llama, qwen35, qwen3vl
from comfy_extras import nodes_qwen


def _small_vision_config():
    return dict(
        hidden_size=256,
        num_heads=4,
        intermediate_size=512,
        depth=4,
        patch_size=16,
        temporal_patch_size=2,
        in_channels=3,
        spatial_merge_size=2,
        num_position_embeddings=64,
        out_hidden_size=256,
        deepstack_visual_indexes=[1, 3],
    )


def _init_module_weights(mod, device, dtype, seed=123):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "norm" in name and p.ndim == 1:
                p.copy_((torch.randn(p.shape, generator=g) * 0.05 + 1.0).to(device=device, dtype=dtype))
            elif "bias" in name:
                p.copy_((torch.randn(p.shape, generator=g) * 0.02).to(device=device, dtype=dtype))
            else:
                p.copy_((torch.randn(p.shape, generator=g) * 0.03).to(device=device, dtype=dtype))


def _reference_fast_pos_embed_interpolate(model, grid_thw):
    grid_thw_list = grid_thw.tolist()
    grid_ts = [int(row[0]) for row in grid_thw_list]
    grid_hs = [int(row[1]) for row in grid_thw_list]
    grid_ws = [int(row[2]) for row in grid_thw_list]
    device = model.pos_embed.weight.device
    idx_list = [[] for _ in range(4)]
    weight_list = [[] for _ in range(4)]
    for t, h, w in grid_thw_list:
        h, w = int(h), int(w)
        h_idxs = torch.linspace(0, model.num_grid_per_side - 1, h, device=device)
        w_idxs = torch.linspace(0, model.num_grid_per_side - 1, w, device=device)
        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()
        h_idxs_ceil = (h_idxs.int() + 1).clip(max=model.num_grid_per_side - 1)
        w_idxs_ceil = (w_idxs.int() + 1).clip(max=model.num_grid_per_side - 1)
        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor
        base_h = h_idxs_floor * model.num_grid_per_side
        base_h_ceil = h_idxs_ceil * model.num_grid_per_side
        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]
        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]
        for j in range(4):
            idx_list[j].extend(indices[j].tolist())
            weight_list[j].extend(weights[j].tolist())
    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
    weight_tensor = torch.tensor(weight_list, dtype=model.pos_embed.weight.dtype, device=device)
    pos_embeds = model.pos_embed(idx_tensor).to(device) * weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
    patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])
    out = []
    merge_size = model.spatial_merge_size
    for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
        pos_embed = pos_embed.repeat(t, 1)
        pos_embed = (
            pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
        out.append(pos_embed)
    return torch.cat(out)


@pytest.mark.parametrize(
    "grid",
    [
        [[1, 6, 8]],
        [[1, 6, 6], [1, 4, 8]],
        [[2, 6, 6]],
    ],
)
def test_fast_pos_embed_interpolate_matches_reference(grid):
    dev = "hpu" if (hasattr(torch, "hpu") and torch.hpu.is_available()) else "cpu"
    dtype = torch.bfloat16 if dev == "hpu" else torch.float32
    vis = qwen3vl.Qwen3VLVisionModel(_small_vision_config(), device=dev, dtype=dtype, ops=comfy.ops.manual_cast)
    _init_module_weights(vis, dev, dtype, seed=7)
    grid_thw = torch.tensor(grid, dtype=torch.long)
    with torch.no_grad():
        got = vis.fast_pos_embed_interpolate(grid_thw).cpu()
        ref = _reference_fast_pos_embed_interpolate(vis, grid_thw).cpu()
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_vision_embed_cache_reuse_invalidation_and_hooks(monkeypatch):
    dev = "hpu" if (hasattr(torch, "hpu") and torch.hpu.is_available()) else "cpu"
    dtype = torch.bfloat16 if dev == "hpu" else torch.float32
    cfg = dict(
        vocab_size=256,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    monkeypatch.setitem(qwen3vl.QWEN3VL_VISION, "qwen3vl_8b", dict(
        hidden_size=256, intermediate_size=512, depth=2, deepstack_visual_indexes=[0, 1]
    ))
    monkeypatch.setitem(qwen3vl.QWEN3VL_VISION_COMMON, "num_heads", 4)
    monkeypatch.setitem(qwen3vl.QWEN3VL_VISION_COMMON, "num_position_embeddings", 64)
    model = qwen3vl.Qwen3VL(cfg, dtype=dtype, device=dev, operations=comfy.ops.manual_cast)
    _init_module_weights(model, dev, dtype, seed=11)

    calls = 0
    orig_visual = model.visual.forward

    def counted_visual(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_visual(*args, **kwargs)

    monkeypatch.setattr(model.visual, "forward", counted_visual)
    img = torch.rand((1, 64, 64, 3), dtype=torch.float32)

    with torch.no_grad():
        with model.vision_embed_cache():
            m1, e1 = model.preprocess_embed({"type": "image", "data": img}, dev)
            m2, e2 = model.preprocess_embed({"type": "image", "data": img}, dev)
            assert calls == 1
            assert m1 is m2
            assert e1 is e2

            # In-place mutation increments _version and must miss cache.
            img.mul_(0.5)
            m3, _ = model.preprocess_embed({"type": "image", "data": img}, dev)
            assert calls == 2
            assert m3 is not m1

        # Cache must be cleared after context exit.
        assert getattr(model, "_vision_embed_cache", None) is None
        model.preprocess_embed({"type": "image", "data": img}, dev)
        assert calls == 3

        # Cache must also work cleanly on inference-mode tensors (no _version counter).
        with torch.inference_mode():
            inf_img = torch.rand((1, 64, 64, 3), dtype=torch.float32)
            calls_before = calls
            with model.vision_embed_cache():
                mi1, ei1 = model.preprocess_embed({"type": "image", "data": inf_img}, dev)
                mi2, ei2 = model.preprocess_embed({"type": "image", "data": inf_img}, dev)
            assert calls == calls_before + 1
            assert mi1 is mi2
            assert ei1 is ei2

        # Cache must be cleared on exception.
        with pytest.raises(RuntimeError):
            with model.vision_embed_cache():
                model.preprocess_embed({"type": "image", "data": img}, dev)
                raise RuntimeError("boom")
        assert getattr(model, "_vision_embed_cache", None) is None

        # Forward hook on visual must bypass cache.
        handle = model.visual.register_forward_hook(lambda m, i, o: o)
        try:
            calls_before = calls
            with model.vision_embed_cache():
                model.preprocess_embed({"type": "image", "data": img}, dev)
                model.preprocess_embed({"type": "image", "data": img}, dev)
            assert calls == calls_before + 2
        finally:
            handle.remove()


def test_text_encode_qwen_image21_reuses_vision_unless_hooked():
    class FakeTransformer:
        def __init__(self):
            self.cache_entries = 0
            self.active = False

        def vision_embed_cache(self):
            import contextlib

            @contextlib.contextmanager
            def _cm():
                self.cache_entries += 1
                self.active = True
                try:
                    yield
                finally:
                    self.active = False

            return _cm()

    class FakeClip:
        def __init__(self, forced_hooks=None):
            self.transformer = FakeTransformer()
            self.cond_stage_model = SimpleNamespace(qwen3vl_8b=SimpleNamespace(transformer=self.transformer))
            self.patcher = SimpleNamespace(forced_hooks=forced_hooks)
            self.apply_hooks_to_conds = None
            self.seen_active = []

        def tokenize(self, text, images=None, keep_vision=False, prevent_empty_text=True):
            return {"text": text, "images": images}

        def encode_from_tokens_scheduled(self, tokens):
            self.seen_active.append(self.transformer.active)
            return [[torch.zeros(1, 4, 8), {}]]

    img = torch.rand((1, 64, 64, 3), dtype=torch.float32)

    clip = FakeClip(forced_hooks=None)
    nodes_qwen.TextEncodeQwenImage21.execute(clip, "pos", "neg", vae=None, resolution=64, images={"image_1": img})
    assert clip.transformer.cache_entries == 1
    assert clip.seen_active == [True, True]
    assert not clip.transformer.active

    clip_hooked = FakeClip(forced_hooks=object())
    nodes_qwen.TextEncodeQwenImage21.execute(clip_hooked, "pos", "neg", vae=None, resolution=64, images={"image_1": img})
    assert clip_hooked.transformer.cache_entries == 0
    assert clip_hooked.seen_active == [False, False]


def test_qwen35_vision_hpu_bf16_accuracy_and_bypass(monkeypatch):
    if not hasattr(torch, "hpu") or not torch.hpu.is_available():
        pytest.skip("HPU required")
    monkeypatch.setattr(comfy.model_management, "in_training", False)
    vis = qwen3vl.Qwen3VLVisionModel(_small_vision_config(), device="hpu", dtype=torch.bfloat16, ops=comfy.ops.manual_cast)
    _init_module_weights(vis, "hpu", torch.bfloat16, seed=19)

    for grid in ([[1, 6, 8]], [[1, 4, 6], [1, 6, 4]]):
        grid_thw = torch.tensor(grid, dtype=torch.long)
        total_patches = sum(t * h * w for t, h, w in grid)
        x_fp32 = torch.randn((total_patches, 3 * 2 * 16 * 16), device="hpu", dtype=torch.float32) * 0.5
        pre_ref = {2: None}
        pre_got = {2: None}

        with torch.no_grad():
            monkeypatch.setenv("COMFY_HPU_DISABLE_VISION_BF16", "1")
            ref_m, ref_ds = vis(x_fp32, grid_thw, premerge=pre_ref)
            monkeypatch.delenv("COMFY_HPU_DISABLE_VISION_BF16", raising=False)
            got_m, got_ds = vis(x_fp32.to(torch.bfloat16), grid_thw, premerge=pre_got)

        assert got_m.dtype == torch.bfloat16
        assert torch.isfinite(got_m.cpu()).all()
        cos_m = F.cosine_similarity(got_m.cpu().float().flatten(), ref_m.cpu().float().flatten(), dim=0)
        assert cos_m.item() > 0.998, f"vision merged cos={cos_m.item():.6f}"
        for d_g, d_r in zip(got_ds, ref_ds):
            cos_d = F.cosine_similarity(d_g.cpu().float().flatten(), d_r.cpu().float().flatten(), dim=0)
            assert cos_d.item() > 0.998, f"deepstack cos={cos_d.item():.6f}"
        cos_p = F.cosine_similarity(pre_got[2].cpu().float().flatten(), pre_ref[2].cpu().float().flatten(), dim=0)
        assert cos_p.item() > 0.998

    # Verify bypass under hooks, disable env var, and training mode.
    monkeypatch.setattr(qwen35, "_hpu_vision_sdpa", lambda *a, **kw: pytest.fail("HPU vision SDPA must be bypassed"))
    grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)
    x_bf = torch.randn((16, 3 * 2 * 16 * 16), device="hpu", dtype=torch.bfloat16) * 0.5

    monkeypatch.setenv("COMFY_HPU_DISABLE_VISION_BF16", "1")
    with torch.no_grad():
        out_dis, _ = vis(x_bf, grid_thw)
    assert torch.isfinite(out_dis.cpu()).all()
    monkeypatch.delenv("COMFY_HPU_DISABLE_VISION_BF16", raising=False)

    handle = vis.blocks[0].register_forward_hook(lambda m, i, o: o)
    try:
        with torch.no_grad():
            out_hook, _ = vis(x_bf, grid_thw)
        assert torch.isfinite(out_hook.cpu()).all()
    finally:
        handle.remove()

    monkeypatch.setattr(comfy.model_management, "in_training", True)
    with torch.no_grad():
        out_train, _ = vis(x_bf, grid_thw)
    assert torch.isfinite(out_train.cpu()).all()


def test_qwen3vl_llm_hpu_bf16_causal_gqa_deepstack_and_padding(monkeypatch):
    if not hasattr(torch, "hpu") or not torch.hpu.is_available():
        pytest.skip("HPU required")
    monkeypatch.setattr(comfy.model_management, "in_training", False)
    cfg = dict(
        vocab_size=256,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    monkeypatch.setitem(qwen3vl.QWEN3VL_VISION, "qwen3vl_8b", dict(
        hidden_size=256, intermediate_size=512, depth=2, deepstack_visual_indexes=[0, 1]
    ))
    monkeypatch.setitem(qwen3vl.QWEN3VL_VISION_COMMON, "num_heads", 4)
    monkeypatch.setitem(qwen3vl.QWEN3VL_VISION_COMMON, "num_position_embeddings", 64)
    model = qwen3vl.Qwen3VL(cfg, dtype=torch.bfloat16, device="hpu", operations=comfy.ops.manual_cast)
    _init_module_weights(model, "hpu", torch.bfloat16, seed=29)

    # 1. Unpadded batch=1 with 2 image spans + DeepStack
    seq_len = 40
    embeds = torch.randn((1, seq_len, 512), device="hpu", dtype=torch.float32) * 0.5
    attn_mask = torch.ones((1, seq_len), device="hpu", dtype=torch.long)
    ds_img1 = [torch.randn((6, 512), device="hpu", dtype=torch.bfloat16) * 0.1 for _ in range(2)]
    ds_img2 = [torch.randn((4, 512), device="hpu", dtype=torch.bfloat16) * 0.1 for _ in range(2)]
    embeds_info = [
        {"type": "image", "index": 4, "size": 6, "extra": {"grid": torch.tensor([[1, 4, 6]]), "deepstack": ds_img1}},
        {"type": "image", "index": 20, "size": 4, "extra": {"grid": torch.tensor([[1, 4, 4]]), "deepstack": ds_img2}},
    ]

    with torch.no_grad():
        monkeypatch.setenv("COMFY_HPU_DISABLE_QWEN3VL_BF16", "1")
        ref_out, ref_int = model(None, attention_mask=attn_mask, embeds=embeds.clone(), num_tokens=[seq_len],
                                 intermediate_output=-1, final_layer_norm_intermediate=False,
                                 dtype=torch.float32, embeds_info=embeds_info)
        monkeypatch.delenv("COMFY_HPU_DISABLE_QWEN3VL_BF16", raising=False)
        got_out, got_int = model(None, attention_mask=attn_mask, embeds=embeds.clone(), num_tokens=[seq_len],
                                 intermediate_output=-1, final_layer_norm_intermediate=False,
                                 dtype=torch.float32, embeds_info=embeds_info)

    assert got_out.dtype == torch.bfloat16
    cos = F.cosine_similarity(got_int.cpu().float().flatten(), ref_int.cpu().float().flatten(), dim=0)
    assert cos.item() > 0.998, f"Qwen3VL LLM BF16 cos={cos.item():.6f}"

    # Verify slice-based DeepStack matches boolean mask path bit-for-bit in BF16.
    with torch.no_grad():
        pos_ids, vis_mask, ds_all = model.build_image_inputs(embeds.to(torch.bfloat16), embeds_info)
        got_mask_out, got_mask_int = model.model(
            None, attention_mask=attn_mask, embeds=embeds.clone().to(torch.bfloat16), num_tokens=[seq_len],
            intermediate_output=-1, final_layer_norm_intermediate=False, dtype=torch.bfloat16,
            position_ids=pos_ids, embeds_info=[], visual_pos_masks=vis_mask, deepstack_embeds=ds_all,
        )
    torch.testing.assert_close(got_int.cpu(), got_mask_int.cpu(), rtol=0, atol=0)

    # 2. Padded batch=2 must bypass zero-mask causal SDPA and match FP32 reference.
    embeds_b2 = torch.randn((2, 16, 512), device="hpu", dtype=torch.float32) * 0.5
    mask_b2 = torch.ones((2, 16), device="hpu", dtype=torch.long)
    mask_b2[1, 10:] = 0
    with torch.no_grad():
        monkeypatch.setenv("COMFY_HPU_DISABLE_QWEN3VL_BF16", "1")
        _, ref_b2 = model(None, attention_mask=mask_b2, embeds=embeds_b2.clone(), num_tokens=[16, 10],
                          intermediate_output=-1, final_layer_norm_intermediate=False, dtype=torch.float32)
        monkeypatch.delenv("COMFY_HPU_DISABLE_QWEN3VL_BF16", raising=False)
        monkeypatch.setattr(llama, "_hpu_causal_sdpa", lambda *a, **kw: pytest.fail("padded batch must bypass zero-mask causal SDPA"))
        _, got_b2 = model(None, attention_mask=mask_b2, embeds=embeds_b2.clone(), num_tokens=[16, 10],
                          intermediate_output=-1, final_layer_norm_intermediate=False, dtype=torch.float32)
    cos_b2 = F.cosine_similarity(got_b2[1, :10].cpu().float().flatten(), ref_b2[1, :10].cpu().float().flatten(), dim=0)
    assert cos_b2.item() > 0.998, f"padded batch cos={cos_b2.item():.6f}"
