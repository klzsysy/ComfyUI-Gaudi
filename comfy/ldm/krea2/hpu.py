"""Gaudi2 HPU acceleration helpers for Krea2 SingleStreamDiT."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
import json
import logging
import math
import os
import queue
import sys
import threading
import time

import torch
import torch.nn.functional as F

from comfy.cli_args import args as comfy_args
import comfy.model_management
import comfy.ops
import comfy.quant_ops
from comfy.ldm.modules import hpu_attention

_hpu_tpc = None
_FusedSDPA = None
if hasattr(torch, "hpu"):
    try:
        from comfy.text_encoders import hpu_qwen35_tpc as _hpu_tpc
    except Exception:
        _hpu_tpc = None
    try:
        from habana_frameworks.torch.hpex.kernels import FusedSDPA as _FusedSDPA
    except Exception:
        _FusedSDPA = None

_RMW_MIN_SEQLEN = 1280
_RMW_MAX_QKNORM_PROD = 12.0
_V_QUANT_CHUNKS = 8
_PREFETCH_LOOKAHEAD = 4
_MAX_PINNED_STAGE_BYTES = 128 << 20
_MADVISE_WILLNEED = 3
_LIBC_MADVISE = False
_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def _get_madvise_fn():
    global _LIBC_MADVISE
    if _LIBC_MADVISE is not False:
        return _LIBC_MADVISE
    if not sys.platform.startswith("linux"):
        _LIBC_MADVISE = None
        return None
    try:
        fn = ctypes.CDLL(None).madvise
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        fn.restype = ctypes.c_int
        _LIBC_MADVISE = fn
    except Exception:
        _LIBC_MADVISE = None
    return _LIBC_MADVISE


def _madvise_willneed(tensor: torch.Tensor) -> None:
    if tensor.device.type != "cpu":
        return
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes < 262144:
        return
    fn = _get_madvise_fn()
    if fn is None:
        return
    try:
        addr = tensor.data_ptr()
        aligned_addr = addr & ~(_PAGE_SIZE - 1)
        aligned_end = (addr + nbytes + _PAGE_SIZE - 1) & ~(_PAGE_SIZE - 1)
        fn(aligned_addr, aligned_end - aligned_addr, _MADVISE_WILLNEED)
    except Exception:
        pass


def _clone_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clone()


def _commit_transcoded_layer(
    sd: dict,
    lk: str,
    to_fp8: bool,
    q_out: torch.Tensor,
    sc_out: torch.Tensor | None,
) -> None:
    w_key = f"{lk}.weight"
    s_key = f"{lk}.weight_scale"
    cq_key = f"{lk}.comfy_quant"
    if to_fp8:
        sd[w_key] = q_out
        sd[s_key] = sc_out
        sd[cq_key] = _make_fp8_comfy_quant_tensor()
    else:
        sd[w_key] = q_out
        sd.pop(s_key, None)
        sd.pop(cq_key, None)


def _transcode_int8_layers_hpu_pipelined(
    sd: dict,
    int8_layers: list[tuple[str, bool, int, bool, bool]],
    work_device: torch.device,
    h_cache: dict,
) -> tuple[int, int]:
    """Double-buffered pinned H2D/D2H pipeline with lookahead MADV_WILLNEED."""
    cap = _MAX_PINNED_STAGE_BYTES
    max_in_bytes = 0
    max_out_bytes = 0
    for lk, convrot, group_size, to_fp8, needs_math in int8_layers:
        if not needs_math:
            continue
        w = sd[f"{lk}.weight"]
        in_bytes = w.numel() * w.element_size()
        out_bytes = w.numel() * (1 if to_fp8 else 2)
        if in_bytes <= cap and in_bytes > max_in_bytes:
            max_in_bytes = in_bytes
        if out_bytes <= cap and out_bytes > max_out_bytes:
            max_out_bytes = out_bytes

    if max_in_bytes == 0 and max_out_bytes == 0:
        fp8_count = 0
        bf16_count = 0
        for idx, (lk, convrot, group_size, to_fp8, _needs_math) in enumerate(int8_layers):
            for ahead in range(idx + 1, min(len(int8_layers), idx + 1 + _PREFETCH_LOOKAHEAD)):
                _madvise_willneed(sd[f"{int8_layers[ahead][0]}.weight"])
            q_out, sc_out = _transcode_int8_weight_to_fp8_or_bf16(
                sd[f"{lk}.weight"], sd.get(f"{lk}.weight_scale"), convrot, group_size, to_fp8, work_device, h_cache
            )
            _commit_transcoded_layer(sd, lk, to_fp8, q_out, sc_out)
            if to_fp8:
                fp8_count += 1
            else:
                bf16_count += 1
        return fp8_count, bf16_count

    h2d_slots = []
    d2h_slots = []
    try:
        if max_in_bytes > 0:
            h2d_slots = [torch.empty(max_in_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        if max_out_bytes > 0:
            d2h_slots = [torch.empty(max_out_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    except Exception as e:
        logging.debug("Krea2 HPU: pinned staging unavailable (%s), falling back to direct transcode", e)
        h2d_slots.clear()
        d2h_slots.clear()
        fp8_count = 0
        bf16_count = 0
        for idx, (lk, convrot, group_size, to_fp8, _needs_math) in enumerate(int8_layers):
            for ahead in range(idx + 1, min(len(int8_layers), idx + 1 + _PREFETCH_LOOKAHEAD)):
                _madvise_willneed(sd[f"{int8_layers[ahead][0]}.weight"])
            q_out, sc_out = _transcode_int8_weight_to_fp8_or_bf16(
                sd[f"{lk}.weight"], sd.get(f"{lk}.weight_scale"), convrot, group_size, to_fp8, work_device, h_cache
            )
            _commit_transcoded_layer(sd, lk, to_fp8, q_out, sc_out)
            if to_fp8:
                fp8_count += 1
            else:
                bf16_count += 1
        return fp8_count, bf16_count

    free_h2d_q: queue.Queue = queue.Queue()
    ready_h2d_q: queue.Queue = queue.Queue(maxsize=2)
    stop_evt = threading.Event()
    for buf in h2d_slots:
        free_h2d_q.put(buf)

    def _put_ready(item) -> bool:
        while not stop_evt.is_set():
            try:
                ready_h2d_q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _prefetch_worker():
        try:
            n_layers = len(int8_layers)
            for ahead in range(min(n_layers, _PREFETCH_LOOKAHEAD + 1)):
                _madvise_willneed(sd[f"{int8_layers[ahead][0]}.weight"])
            for idx, (lk, _convrot, _gs, _to_fp8, needs_math) in enumerate(int8_layers):
                if stop_evt.is_set():
                    return
                ahead_idx = idx + _PREFETCH_LOOKAHEAD
                if ahead_idx < n_layers:
                    _madvise_willneed(sd[f"{int8_layers[ahead_idx][0]}.weight"])
                w_src = sd[f"{lk}.weight"]
                w_bytes = w_src.numel() * w_src.element_size()
                if not needs_math or not h2d_slots or w_bytes > max_in_bytes:
                    if not _put_ready((idx, None, None, None)):
                        return
                    continue
                buf = None
                while not stop_evt.is_set():
                    try:
                        buf = free_h2d_q.get(timeout=0.05)
                        break
                    except queue.Empty:
                        continue
                if buf is None:
                    return
                buf_view = buf[:w_bytes].view(w_src.dtype).view(w_src.shape)
                buf_view.copy_(w_src if w_src.is_contiguous() else w_src.contiguous())
                if not _put_ready((idx, buf, buf_view, None)):
                    return
        except Exception as exc:
            _put_ready((-1, None, None, exc))

    fp8_count = 0
    bf16_count = 0
    d2h_step = 0
    slot_pending: list[tuple | None] = [None, None]
    d2h_pool = ThreadPoolExecutor(max_workers=1) if d2h_slots else None
    producer = threading.Thread(target=_prefetch_worker, name="krea2-hpu-prefetch", daemon=True)
    producer.start()
    failed = False
    try:
        with torch.no_grad():
            for expected_idx in range(len(int8_layers)):
                item = ready_h2d_q.get()
                idx, h2d_buf, h2d_view, err = item
                if err is not None:
                    raise err
                assert idx == expected_idx
                lk, convrot, group_size, to_fp8, needs_math = int8_layers[idx]
                w_key = f"{lk}.weight"
                s_key = f"{lk}.weight_scale"
                scale = sd.get(s_key)

                if h2d_view is None:
                    q_out, sc_out = _transcode_int8_weight_to_fp8_or_bf16(
                        sd[w_key], scale, convrot, group_size, to_fp8, work_device, h_cache
                    )
                    _commit_transcoded_layer(sd, lk, to_fp8, q_out, sc_out)
                else:
                    q_dev = h2d_view.to(device=work_device)
                    free_h2d_q.put(h2d_buf)
                    wf = q_dev.float()
                    del q_dev
                    if scale is not None:
                        s_dev = scale.to(device=work_device, dtype=torch.float32)
                        wf = wf * s_dev
                        del s_dev
                    if convrot:
                        out_f, in_f = wf.shape
                        cache_key = (group_size, work_device)
                        h_t = h_cache.get(cache_key)
                        if h_t is None:
                            h_t = _build_convrot_hadamard_t(group_size, work_device)
                            h_cache[cache_key] = h_t
                        wf = torch.matmul(wf.reshape(out_f, in_f // group_size, group_size), h_t).reshape(out_f, in_f)
                    if not to_fp8:
                        out_dev = wf.to(torch.bfloat16)
                        del wf
                        sc_cpu = None
                    else:
                        sc = wf.abs().amax().clamp_min(1e-12) / 224.0
                        out_dev = (wf / sc).to(torch.float8_e4m3fn)
                        del wf
                        sc_cpu = sc.to(device="cpu", dtype=torch.float32).reshape(())
                        del sc

                    out_bytes = out_dev.numel() * out_dev.element_size()
                    if d2h_pool is not None and out_bytes <= max_out_bytes:
                        slot_idx = d2h_step & 1
                        prev = slot_pending[slot_idx]
                        if prev is not None:
                            p_lk, p_to_fp8, p_fut, p_sc = prev
                            _commit_transcoded_layer(sd, p_lk, p_to_fp8, p_fut.result(), p_sc)
                            slot_pending[slot_idx] = None
                        dst_view = d2h_slots[slot_idx][:out_bytes].view(out_dev.dtype).view(out_dev.shape)
                        dst_view.copy_(out_dev)
                        del out_dev
                        fut = d2h_pool.submit(_clone_cpu_tensor, dst_view)
                        slot_pending[slot_idx] = (lk, to_fp8, fut, sc_cpu)
                        d2h_step += 1
                    else:
                        q_out = out_dev.to(device="cpu").contiguous()
                        del out_dev
                        _commit_transcoded_layer(sd, lk, to_fp8, q_out, sc_cpu)

                if to_fp8:
                    fp8_count += 1
                else:
                    bf16_count += 1
    except Exception:
        failed = True
        stop_evt.set()
        raise
    finally:
        stop_evt.set()
        producer.join(timeout=10.0)
        for slot_idx in range(len(slot_pending)):
            prev = slot_pending[slot_idx]
            if prev is not None:
                p_lk, p_to_fp8, p_fut, p_sc = prev
                try:
                    q_done = p_fut.result()
                    if not failed:
                        _commit_transcoded_layer(sd, p_lk, p_to_fp8, q_done, p_sc)
                except Exception:
                    if not failed:
                        raise
                slot_pending[slot_idx] = None
        if d2h_pool is not None:
            d2h_pool.shutdown(wait=True)
        h2d_slots.clear()
        d2h_slots.clear()
    return fp8_count, bf16_count

_FORBIDDEN_OPTIONS = (
    "patches",
    "patches_replace",
    "wrappers",
    "callbacks",
    "optimized_attention_override",
    "torus",
    "seamless_tiling",
)


def krea2_opt_disabled() -> bool:
    return os.environ.get("COMFY_HPU_DISABLE_KREA2_OPT", "0") == "1"


def krea2_strict_fp_mm() -> bool:
    return os.environ.get("COMFY_HPU_KREA2_STRICT_FP_MM", "0") == "1"


def krea2_phase1_only() -> bool:
    return os.environ.get("COMFY_HPU_KREA2_PHASE1_ONLY", "0") == "1"


def krea2_sdpa_softmax_mode() -> str:
    mode = os.environ.get("COMFY_HPU_KREA2_SDPA_MODE", "None")
    return mode if mode in ("None", "fast", "fp32") else "None"


def krea2_disable_rmw_attn() -> bool:
    return os.environ.get("COMFY_HPU_KREA2_DISABLE_RMW_ATTN", "0") == "1"


def krea2_disable_tpc_kernels() -> bool:
    return os.environ.get("COMFY_HPU_KREA2_DISABLE_TPC_KERNELS", "0") == "1"


def krea2_disable_int8_to_fp8() -> bool:
    return os.environ.get("COMFY_HPU_KREA2_DISABLE_INT8_TO_FP8", "0") == "1"


_KREA2_BLOCK_LINEAR_SUFFIXES = (
    "attn.wq",
    "attn.wk",
    "attn.wv",
    "attn.gate",
    "attn.wo",
    "mlp.gate",
    "mlp.up",
    "mlp.down",
)


def _make_fp8_comfy_quant_tensor() -> torch.Tensor:
    return torch.tensor(list(b'{"format": "float8_e4m3fn"}'), dtype=torch.uint8)


def _is_krea2_fp8_target_layer(rel_prefix: str) -> bool:
    if rel_prefix.startswith("blocks."):
        return True
    if rel_prefix.startswith("txtfusion.") and rel_prefix != "txtfusion.projector" and not rel_prefix.endswith(".projector"):
        return True
    return False


def _is_valid_hadamard_size(size: int) -> bool:
    return size >= 4 and (size & (size - 1)) == 0 and (math.log(size, 4) % 1 == 0)


def _build_convrot_hadamard_t(group_size: int, device: torch.device) -> torch.Tensor:
    if not _is_valid_hadamard_size(group_size):
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {group_size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
        device="cpu",
    )
    h = h4
    cur = 4
    while cur < group_size:
        h = torch.kron(h, h4)
        cur *= 4
    h_t = (h / (group_size ** 0.5)).T.contiguous()
    return h_t.to(device=device) if device.type != "cpu" else h_t


def _transcode_int8_weight_to_fp8_or_bf16(
    weight_i8: torch.Tensor,
    scale: torch.Tensor | None,
    convrot: bool,
    group_size: int,
    to_fp8: bool,
    work_device: torch.device,
    h_cache: dict,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not convrot and to_fp8 and (scale is None or scale.numel() == 1):
        q_fp8 = comfy.quant_ops.hpu_int8_to_e4m3_direct(weight_i8)
        if scale is None:
            out_scale = torch.ones((), dtype=torch.float32)
        else:
            out_scale = scale.detach().to(device="cpu", dtype=torch.float32).reshape(())
        return q_fp8, out_scale

    with torch.no_grad():
        q_dev = weight_i8.to(device=work_device)
        wf = q_dev.float()
        del q_dev
        if scale is not None:
            s_dev = scale.to(device=work_device, dtype=torch.float32)
            wf = wf * s_dev
            del s_dev
        if convrot:
            out_f, in_f = wf.shape
            cache_key = (group_size, work_device)
            h_t = h_cache.get(cache_key)
            if h_t is None:
                h_t = _build_convrot_hadamard_t(group_size, work_device)
                h_cache[cache_key] = h_t
            wf = torch.matmul(wf.reshape(out_f, in_f // group_size, group_size), h_t).reshape(out_f, in_f)
        if not to_fp8:
            out_bf16 = wf.to(device="cpu", dtype=torch.bfloat16).contiguous()
            del wf
            return out_bf16, None
        sc = wf.abs().amax().clamp_min(1e-12) / 224.0
        q_fp8_dev = (wf / sc).to(torch.float8_e4m3fn)
        del wf
        q_fp8 = q_fp8_dev.to(device="cpu").contiguous()
        out_scale = sc.to(device="cpu", dtype=torch.float32).reshape(())
        del q_fp8_dev, sc
        return q_fp8, out_scale


def prepare_krea2_hpu_fp8_state_dict(
    sd: dict,
    model_config,
    load_device: torch.device | None,
    prefix: str = "",
    requested_dtype=None,
) -> bool:
    """Promote raw unscaled FP8 or transcode INT8/ConvRot Krea2 checkpoints to native HPU FP8."""
    if load_device is None or load_device.type != "hpu" or krea2_opt_disabled():
        return False
    import comfy.supported_models

    if not isinstance(model_config, comfy.supported_models.Krea2):
        return False
    if requested_dtype not in (None, torch.float8_e4m3fn):
        return False
    if any(
        (
            comfy_args.fp32_unet,
            comfy_args.fp64_unet,
            comfy_args.bf16_unet,
            comfy_args.fp16_unet,
            comfy_args.fp8_e5m2_unet,
            comfy_args.fp8_e8m0fnu_unet,
        )
    ):
        return False

    n_blocks = int(model_config.unet_config.get("layers", 28))
    req_keys = [
        f"{prefix}blocks.{b}.{sub}.weight"
        for b in range(n_blocks)
        for sub in _KREA2_BLOCK_LINEAR_SUFFIXES
    ]

    # Branch A: Raw unscaled FP8 (no quant_config, all block Linears are raw F8_E4M3).
    if model_config.quant_config is None:
        if any(f"{k[:-len('.weight')]}.weight_scale" in sd for k in req_keys):
            return False
        if not all(
            k in sd and sd[k].ndim == 2 and sd[k].dtype == torch.float8_e4m3fn
            for k in req_keys
        ):
            return False
        t0 = time.monotonic()
        promoted = 0
        cast_non_linear = 0
        fp8_target_keys = []
        fp8_aux_keys = []
        for k in list(sd.keys()):
            if not k.startswith(prefix):
                continue
            rel = k[len(prefix):]
            val = sd[k]
            if (
                rel.endswith(".weight")
                and val.ndim == 2
                and val.dtype == torch.float8_e4m3fn
                and _is_krea2_fp8_target_layer(rel[:-len(".weight")])
            ):
                fp8_target_keys.append(k)
            elif val.dtype == torch.float8_e4m3fn:
                fp8_aux_keys.append(k)
        fp8_target_keys.sort(key=lambda key: sd[key].data_ptr())
        for ahead in range(min(len(fp8_target_keys), _PREFETCH_LOOKAHEAD + 1)):
            _madvise_willneed(sd[fp8_target_keys[ahead]])
        for idx, k in enumerate(fp8_target_keys):
            ahead_idx = idx + _PREFETCH_LOOKAHEAD
            if ahead_idx < len(fp8_target_keys):
                _madvise_willneed(sd[fp8_target_keys[ahead_idx]])
            layer_key = k[:-len(".weight")]
            q_scaled, scale = comfy.quant_ops.hpu_e4m3_pow2_scale_for_gaudi2(sd[k])
            sd[k] = q_scaled
            sd[f"{layer_key}.weight_scale"] = scale
            sd[f"{layer_key}.comfy_quant"] = _make_fp8_comfy_quant_tensor()
            promoted += 1
        for k in fp8_aux_keys:
            sd[k] = sd[k].to(torch.bfloat16)
            cast_non_linear += 1
        model_config.quant_config = {"mixed_ops": True, "formats": ["float8_e4m3fn"]}
        logging.info(
            "Krea2 HPU: promoted unscaled FP8 checkpoint to native HPU FP8 (%d layers, %d aux -> bf16, %.2fs)",
            promoted,
            cast_non_linear,
            time.monotonic() - t0,
        )
        return True

    # Branch B: Plain INT8 or ConvRot INT8 -> native HPU FP8.
    formats = model_config.quant_config.get("formats", [])
    if "int8_tensorwise" not in formats or krea2_disable_int8_to_fp8():
        return False

    cq_suffix = ".comfy_quant"
    layer_confs: dict[str, dict] = {}
    for k, v in sd.items():
        if k.startswith(prefix) and k.endswith(cq_suffix):
            layer_key = k[:-len(cq_suffix)]
            layer_confs[layer_key] = json.loads(v.numpy().tobytes())

    req_layers = [k[:-len(".weight")] for k in req_keys]
    if not all(
        lk in layer_confs and layer_confs[lk].get("format") in ("int8_tensorwise", "float8_e4m3fn")
        for lk in req_layers
    ):
        return False

    int8_layers = []
    needs_device_math = False
    for lk, conf in sorted(layer_confs.items()):
        if conf.get("format") != "int8_tensorwise":
            continue
        w_key = f"{lk}.weight"
        s_key = f"{lk}.weight_scale"
        if w_key not in sd or sd[w_key].dtype != torch.int8:
            return False
        w = sd[w_key]
        scale = sd.get(s_key)
        params_conf = conf.get("params", {}) if isinstance(conf.get("params"), dict) else {}
        convrot = bool(conf.get("convrot", params_conf.get("convrot", False)))
        group_size = int(conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256)))
        if convrot and (w.ndim != 2 or not _is_valid_hadamard_size(group_size) or (w.shape[1] % group_size) != 0):
            return False
        rel_layer = lk[len(prefix):]
        to_fp8 = _is_krea2_fp8_target_layer(rel_layer)
        layer_needs_math = bool(convrot or not to_fp8 or (scale is not None and scale.numel() != 1))
        if layer_needs_math:
            needs_device_math = True
        int8_layers.append((lk, convrot, group_size, to_fp8, layer_needs_math))

    if not int8_layers:
        return False

    int8_layers.sort(key=lambda item: sd[f"{item[0]}.weight"].data_ptr())

    work_device = torch.device("cpu")
    if needs_device_math and hasattr(torch, "hpu") and torch.hpu.is_available():
        try:
            if comfy.model_management.get_free_memory(load_device) >= (1536 << 20):
                work_device = load_device
        except Exception:
            work_device = torch.device("cpu")

    t0 = time.monotonic()
    h_cache: dict = {}
    fp8_count = 0
    bf16_count = 0
    try:
        if work_device.type == "hpu":
            fp8_count, bf16_count = _transcode_int8_layers_hpu_pipelined(sd, int8_layers, work_device, h_cache)
        else:
            for ahead in range(min(len(int8_layers), _PREFETCH_LOOKAHEAD + 1)):
                _madvise_willneed(sd[f"{int8_layers[ahead][0]}.weight"])
            for idx, (lk, convrot, group_size, to_fp8, _needs_math) in enumerate(int8_layers):
                ahead_idx = idx + _PREFETCH_LOOKAHEAD
                if ahead_idx < len(int8_layers):
                    _madvise_willneed(sd[f"{int8_layers[ahead_idx][0]}.weight"])
                q_out, sc_out = _transcode_int8_weight_to_fp8_or_bf16(
                    sd[f"{lk}.weight"], sd.get(f"{lk}.weight_scale"), convrot, group_size, to_fp8, work_device, h_cache
                )
                _commit_transcoded_layer(sd, lk, to_fp8, q_out, sc_out)
                if to_fp8:
                    fp8_count += 1
                else:
                    bf16_count += 1
    finally:
        h_cache.clear()
        if work_device.type == "hpu":
            torch.hpu.synchronize()

    remaining_formats = set()
    for k, v in sd.items():
        if k.startswith(prefix) and k.endswith(cq_suffix):
            remaining_formats.add(json.loads(v.numpy().tobytes())["format"])
    if remaining_formats:
        model_config.quant_config = {"mixed_ops": True, "formats": sorted(remaining_formats)}
    else:
        model_config.quant_config = None
    logging.info(
        "Krea2 HPU: transcoded %d INT8 layers to native HPU FP8 (%d non-block -> bf16, device=%s, %.2fs)",
        fp8_count,
        bf16_count,
        work_device,
        time.monotonic() - t0,
    )
    return True


@lru_cache(maxsize=4)
def _fp8_divisor(device_index: int) -> torch.Tensor:
    return torch.tensor(240.0, dtype=torch.float32, device=torch.device("hpu", device_index))


@lru_cache(maxsize=4)
def _q_scale_tensor(device_index: int) -> torch.Tensor:
    return torch.tensor(hpu_attention.QWEN_FP8_EXPMAX_Q_SCALE, dtype=torch.float32, device=torch.device("hpu", device_index))


@lru_cache(maxsize=8)
def _zero_pad_kv(device_index: int, kvheads: int) -> torch.Tensor:
    return torch.zeros((kvheads, 256, 128), dtype=torch.bfloat16, device=torch.device("hpu", device_index))


@lru_cache(maxsize=8)
def _dummy_v_scales(device_index: int, kvheads: int) -> torch.Tensor:
    return torch.ones((kvheads, 64), dtype=torch.float32, device=torch.device("hpu", device_index))


@lru_cache(maxsize=8)
def _dummy_sum_in(device_index: int, heads: int) -> torch.Tensor:
    return torch.ones((heads, 32), dtype=torch.float32, device=torch.device("hpu", device_index))


def pack_krea2_rope_cs(freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack EmbedND [B, 1, L, 64, 2, 2] freqs into Pairwise RoPE (cos, sin) [1, L, 1, 128] FP32."""
    pe = freqs[:1, 0]
    cos = torch.stack((pe[..., 0, 0], pe[..., 1, 1]), dim=-1).flatten(-2).unsqueeze(2).float().contiguous()
    sin = torch.stack((-pe[..., 0, 1], pe[..., 1, 0]), dim=-1).flatten(-2).unsqueeze(2).float().contiguous()
    return cos, sin


def pack_krea2_rope_pe_cs(freqs: torch.Tensor) -> torch.Tensor:
    """Pack EmbedND [B, 1, L, 64, 2, 2] freqs into [L, 128] FP32 ([cos64, sin64]) for krea2_gqa_qk_rope_fp8."""
    pe = freqs[0, 0]
    return torch.cat((pe[..., 0, 0], pe[..., 1, 0]), dim=-1).float().contiguous()


@lru_cache(maxsize=32)
def _cached_krea2_rope_tables(
    txtlen: int,
    h_: int,
    w_: int,
    dim: int,
    theta: int,
    axes_dim: tuple[int, ...],
    device_type: str,
    device_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from comfy.ldm.flux.layers import EmbedND

    device = torch.device(device_type, device_index) if device_type == "hpu" else torch.device(device_type)
    img_tokens = h_ * w_
    pos = torch.zeros(1, txtlen + img_tokens, 3, device=device, dtype=torch.float32)
    pos[0, txtlen:, 1] = torch.arange(h_, device=device, dtype=torch.float32).repeat_interleave(w_)
    pos[0, txtlen:, 2] = torch.arange(w_, device=device, dtype=torch.float32).repeat(h_)
    embedder = EmbedND(dim=dim, theta=theta, axes_dim=list(axes_dim))
    freqs = embedder(pos)
    cos, sin = pack_krea2_rope_cs(freqs)
    pe_cs = pack_krea2_rope_pe_cs(freqs)
    return cos, sin, pe_cs


def get_krea2_rope_tables(
    pe_embedder, txtlen: int, h_: int, w_: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else 0
    return _cached_krea2_rope_tables(
        int(txtlen),
        int(h_),
        int(w_),
        int(pe_embedder.dim),
        int(pe_embedder.theta),
        tuple(int(a) for a in pe_embedder.axes_dim),
        device.type,
        dev_idx,
    )


def get_krea2_rope_cs(pe_embedder, txtlen: int, h_: int, w_: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin, _ = get_krea2_rope_tables(pe_embedder, txtlen, h_, w_, device)
    return cos, sin


def clear_rope_cache() -> None:
    _cached_krea2_rope_tables.cache_clear()


def _has_no_patches_or_hooks(linear) -> bool:
    if getattr(linear, "weight_function", None) or getattr(linear, "bias_function", None):
        return False
    if getattr(linear, "weight_lowvram_function", None) is not None or getattr(linear, "bias_lowvram_function", None) is not None:
        return False
    if getattr(linear, "pre_quant_scale", None) is not None:
        return False
    if not isinstance(getattr(linear, "weight", None), comfy.quant_ops.QuantizedTensor):
        return False
    return True


def is_eligible_fp8_linear(linear, allow_fp_mm_promote: bool = True, require_no_bias: bool = False) -> bool:
    if getattr(linear, "layout_type", None) != "HPUFP8E4M3Layout":
        return False
    if getattr(linear, "_full_precision_mm", False) and (not allow_fp_mm_promote or krea2_strict_fp_mm()):
        return False
    if require_no_bias and getattr(linear, "bias", None) is not None:
        return False
    if require_no_bias and getattr(linear, "input_scale", None) is not None:
        return False
    return _has_no_patches_or_hooks(linear)


def is_eligible_strict_bf16_linear(linear, require_no_bias: bool = True) -> bool:
    if getattr(linear, "layout_type", None) != "HPUFP8E4M3Layout":
        return False
    if not getattr(linear, "_full_precision_mm", False):
        return False
    if require_no_bias and getattr(linear, "bias", None) is not None:
        return False
    return _has_no_patches_or_hooks(linear)


def krea2_fp8_linear(linear, x: torch.Tensor, allow_fp_mm_promote: bool = True) -> torch.Tensor:
    """Run per-row dynamic FP8 linear on HPU for eligible Krea2 HPUFP8E4M3Layout layers."""
    if (
        krea2_opt_disabled()
        or x.device.type != "hpu"
        or x.dtype not in (torch.bfloat16, torch.float32)
        or x.requires_grad
        or comfy.model_management.in_training
        or not is_eligible_fp8_linear(linear, allow_fp_mm_promote=allow_fp_mm_promote)
    ):
        return linear(x)
    with comfy.ops.CastBiasWeightContext(
        linear,
        x,
        dtype=linear.weight.dtype,
        bias_dtype=x.dtype,
        offloadable=True,
        compute_dtype=x.dtype,
        want_requant=True,
    ) as (weight, bias):
        scale = getattr(linear, "input_scale", None)
        if scale is not None:
            scale = comfy.model_management.cast_to_device(scale, x.device, torch.float32) * 2.0
        return comfy.quant_ops.hpu_fp8_linear(x, weight._qdata, weight._params.scale, bias, scale)


def _rmsnorm_f32_weight(x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    w = scale.float() + 1.0
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)


def _quantize_rows(flat: torch.Tensor, divisor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = flat.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / divisor
    q = torch.ops.hpu.cast_to_fp8_v2(flat, scale.reciprocal(), False, False, torch.float8_e4m3fn)[0]
    return q, scale


def _fp8_proj(qx: torch.Tensor, sx: torch.Tensor, w: torch.Tensor, sw: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return torch.ops.hpu.fp8_gemm_v2(qx, False, w, True, None, out_dtype, sx, sw, None, False)


def _bf16_dequant_proj(x: torch.Tensor, w: torch.Tensor, sw: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return F.linear(x, w.to(out_dtype) * sw.to(out_dtype))


def _krea2_pre_fp8(
    x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
    cos, sin, heads, kvheads,
):
    prescale, preshift, pregate, postscale, postshift, postgate = (tvec + mod_lin.to(tvec.dtype)).chunk(6, dim=-1)
    h = (1.0 + prescale) * _rmsnorm_f32_weight(x, prenorm_scale, prenorm_eps) + preshift
    bs, seqlen, dim = h.shape
    hd = dim // heads
    qx, sx = _quantize_rows(h.reshape(bs * seqlen, dim), divisor)
    q = _fp8_proj(qx, sx, wq, sq, h.dtype).view(bs, seqlen, heads, hd)
    k = _fp8_proj(qx, sx, wk, sk, h.dtype).view(bs, seqlen, kvheads, hd)
    v = _fp8_proj(qx, sx, wv, sv, h.dtype).view(bs, seqlen, kvheads, hd)
    gate = _fp8_proj(qx, sx, wg, sg, h.dtype).view(bs, seqlen, dim)
    q = _rmsnorm_f32_weight(q, qnorm_scale, qnorm_eps)
    k = _rmsnorm_f32_weight(k, knorm_scale, knorm_eps)
    q = torch.ops.hpu.rotary_pos_embedding(q.float(), sin, cos, None, 0, 1).to(q.dtype)
    k = torch.ops.hpu.rotary_pos_embedding(k.float(), sin, cos, None, 0, 1).to(k.dtype)
    return q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous(), gate, pregate, postscale, postshift, postgate


def _krea2_post_fp8(
    x, attn_out, gate, pregate, postscale, postshift, postgate,
    postnorm_scale, postnorm_eps, divisor,
    wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
):
    bs, seqlen, dim = x.shape
    gated = attn_out.transpose(1, 2).reshape(bs * seqlen, dim) * F.sigmoid(gate.reshape(bs * seqlen, dim))
    qg, sg = _quantize_rows(gated, divisor)
    wo_out = _fp8_proj(qg, sg, wo, so, x.dtype).view(bs, seqlen, dim)
    mid = torch.addcmul(x, wo_out, pregate)
    h2 = (1.0 + postscale) * _rmsnorm_f32_weight(mid, postnorm_scale, postnorm_eps) + postshift
    q2, s2 = _quantize_rows(h2.reshape(bs * seqlen, dim), divisor)
    g_mlp = _fp8_proj(q2, s2, w_mlp_gate, s_mlp_gate, x.dtype)
    u_mlp = _fp8_proj(q2, s2, w_mlp_up, s_mlp_up, x.dtype)
    act = F.silu(g_mlp) * u_mlp
    qa, sa = _quantize_rows(act, divisor)
    mlp_out = _fp8_proj(qa, sa, w_mlp_down, s_mlp_down, x.dtype).view(bs, seqlen, dim)
    return torch.addcmul(mid, mlp_out, postgate)


def _krea2_pre_strict(
    x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
    cos, sin, heads, kvheads,
):
    prescale, preshift, pregate, postscale, postshift, postgate = (tvec + mod_lin.to(tvec.dtype)).chunk(6, dim=-1)
    h = (1.0 + prescale) * _rmsnorm_f32_weight(x, prenorm_scale, prenorm_eps) + preshift
    bs, seqlen, dim = h.shape
    hd = dim // heads
    h2d = h.reshape(bs * seqlen, dim)
    qx, sx = _quantize_rows(h2d, divisor)
    q = _fp8_proj(qx, sx, wq, sq, h.dtype).view(bs, seqlen, heads, hd)
    k = _fp8_proj(qx, sx, wk, sk, h.dtype).view(bs, seqlen, kvheads, hd)
    v = _fp8_proj(qx, sx, wv, sv, h.dtype).view(bs, seqlen, kvheads, hd)
    gate = _bf16_dequant_proj(h2d, wg, sg, h.dtype).view(bs, seqlen, dim)
    q = _rmsnorm_f32_weight(q, qnorm_scale, qnorm_eps)
    k = _rmsnorm_f32_weight(k, knorm_scale, knorm_eps)
    q = torch.ops.hpu.rotary_pos_embedding(q.float(), sin, cos, None, 0, 1).to(q.dtype)
    k = torch.ops.hpu.rotary_pos_embedding(k.float(), sin, cos, None, 0, 1).to(k.dtype)
    return q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous(), gate, pregate, postscale, postshift, postgate


def _krea2_post_strict(
    x, attn_out, gate, pregate, postscale, postshift, postgate,
    postnorm_scale, postnorm_eps, divisor,
    wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
):
    bs, seqlen, dim = x.shape
    gated = attn_out.transpose(1, 2).reshape(bs * seqlen, dim) * F.sigmoid(gate.reshape(bs * seqlen, dim))
    wo_out = _bf16_dequant_proj(gated, wo, so, x.dtype).view(bs, seqlen, dim)
    mid = torch.addcmul(x, wo_out, pregate)
    h2 = (1.0 + postscale) * _rmsnorm_f32_weight(mid, postnorm_scale, postnorm_eps) + postshift
    q2, s2 = _quantize_rows(h2.reshape(bs * seqlen, dim), divisor)
    g_mlp = _fp8_proj(q2, s2, w_mlp_gate, s_mlp_gate, x.dtype)
    u_mlp = _fp8_proj(q2, s2, w_mlp_up, s_mlp_up, x.dtype)
    act = F.silu(g_mlp) * u_mlp
    mlp_out = _bf16_dequant_proj(act, w_mlp_down, s_mlp_down, x.dtype).view(bs, seqlen, dim)
    return torch.addcmul(mid, mlp_out, postgate)


def _krea2_pre_rmw_core(
    x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor, q_scale,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
    cos, sin, heads, kvheads, z_pad, strict_gate: bool,
):
    prescale, preshift, pregate, postscale, postshift, postgate = (tvec + mod_lin.to(tvec.dtype)).chunk(6, dim=-1)
    h = (1.0 + prescale) * _rmsnorm_f32_weight(x, prenorm_scale, prenorm_eps) + preshift
    bs, seqlen, dim = h.shape
    hd = dim // heads
    h2d = h.reshape(bs * seqlen, dim)
    qx, sx = _quantize_rows(h2d, divisor)
    q = _fp8_proj(qx, sx, wq, sq, h.dtype).view(bs, seqlen, heads, hd)
    k = _fp8_proj(qx, sx, wk, sk, h.dtype).view(bs, seqlen, kvheads, hd)
    v = _fp8_proj(qx, sx, wv, sv, h.dtype).view(bs, seqlen, kvheads, hd)
    if strict_gate:
        gate = _bf16_dequant_proj(h2d, wg, sg, h.dtype).view(bs, seqlen, dim)
    else:
        gate = _fp8_proj(qx, sx, wg, sg, h.dtype).view(bs, seqlen, dim)
    q = _rmsnorm_f32_weight(q, qnorm_scale, qnorm_eps)
    k = _rmsnorm_f32_weight(k, knorm_scale, knorm_eps)
    q = (torch.ops.hpu.rotary_pos_embedding(q.float(), sin, cos, None, 0, 1) * q_scale).to(q.dtype)
    k = torch.ops.hpu.rotary_pos_embedding(k.float(), sin, cos, None, 0, 1).to(k.dtype)
    qh = q[0].transpose(0, 1).contiguous()
    k_hnd = k[0].transpose(0, 1)
    v_hnd = v[0].transpose(0, 1)
    if z_pad is not None:
        kh = torch.cat((k_hnd, z_pad), dim=1).contiguous()
        v_pad = torch.cat((v_hnd, z_pad), dim=1)
    else:
        kh = k_hnd.contiguous()
        v_pad = v_hnd
    v_scales = v_pad.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / divisor
    v_fp8_lin = torch.ops.hpu.cast_to_fp8_v2(v_pad, v_scales.reciprocal(), False, False, torch.float8_e4m3fn)[0].contiguous()
    return qh, kh, v_fp8_lin, v_scales, gate, pregate, postscale, postshift, postgate


def _krea2_pre_rmw_nopad_fp8(
    x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor, q_scale,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
    cos, sin, heads, kvheads,
):
    return _krea2_pre_rmw_core(
        x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor, q_scale,
        wq, sq, wk, sk, wv, sv, wg, sg,
        qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
        cos, sin, heads, kvheads, None, False,
    )


def _krea2_pre_rmw_pad_fp8(
    x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor, q_scale,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
    cos, sin, heads, kvheads, z_pad,
):
    return _krea2_pre_rmw_core(
        x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor, q_scale,
        wq, sq, wk, sk, wv, sv, wg, sg,
        qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
        cos, sin, heads, kvheads, z_pad, False,
    )


def _krea2_pre_rmw_nopad_strict(
    x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor, q_scale,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
    cos, sin, heads, kvheads,
):
    return _krea2_pre_rmw_core(
        x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor, q_scale,
        wq, sq, wk, sk, wv, sv, wg, sg,
        qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
        cos, sin, heads, kvheads, None, True,
    )


def _krea2_pre_rmw_pad_strict(
    x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor, q_scale,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
    cos, sin, heads, kvheads, z_pad,
):
    return _krea2_pre_rmw_core(
        x, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor, q_scale,
        wq, sq, wk, sk, wv, sv, wg, sg,
        qnorm_scale, knorm_scale, qnorm_eps, knorm_eps,
        cos, sin, heads, kvheads, z_pad, True,
    )


def _permute_v_all_lanes(v_blks: torch.Tensor) -> torch.Tensor:
    kv, nb, _, _, hd = v_blks.shape
    return v_blks.permute(0, 1, 3, 2, 4).reshape(kv, nb * 256, hd).contiguous()


def _krea2_post_rmw_mlp(
    x, attn_out, gate, pregate, postscale, postshift, postgate,
    postnorm_scale, postnorm_eps, divisor,
    wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
    strict_wo_down: bool,
):
    seqlen = x.shape[1]
    dim = x.shape[2]
    gated = attn_out.transpose(0, 1).reshape(seqlen, dim) * F.sigmoid(gate.reshape(seqlen, dim))
    if strict_wo_down:
        wo_out = _bf16_dequant_proj(gated, wo, so, x.dtype).view(1, seqlen, dim)
    else:
        qg, sg = _quantize_rows(gated, divisor)
        wo_out = _fp8_proj(qg, sg, wo, so, x.dtype).view(1, seqlen, dim)
    mid = torch.addcmul(x, wo_out, pregate)
    h2 = (1.0 + postscale) * _rmsnorm_f32_weight(mid, postnorm_scale, postnorm_eps) + postshift
    q2, s2 = _quantize_rows(h2.reshape(seqlen, dim), divisor)
    g_mlp = _fp8_proj(q2, s2, w_mlp_gate, s_mlp_gate, x.dtype)
    u_mlp = _fp8_proj(q2, s2, w_mlp_up, s_mlp_up, x.dtype)
    act = F.silu(g_mlp) * u_mlp
    if strict_wo_down:
        mlp_out = _bf16_dequant_proj(act, w_mlp_down, s_mlp_down, x.dtype).view(1, seqlen, dim)
    else:
        qa, sa = _quantize_rows(act, divisor)
        mlp_out = _fp8_proj(qa, sa, w_mlp_down, s_mlp_down, x.dtype).view(1, seqlen, dim)
    return torch.addcmul(mid, mlp_out, postgate)


def _krea2_post_rmw_1blk_fp8(
    x, o0, s0, v_scales, gate, pregate, postscale, postshift, postgate,
    postnorm_scale, postnorm_eps, divisor,
    wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
    heads, kvheads,
):
    seqlen = x.shape[1]
    hd = x.shape[2] // heads
    gqa_ratio = heads // kvheads
    s0_ = s0[:, :seqlen].view(kvheads, gqa_ratio, seqlen, 1)
    vs = v_scales.view(kvheads, 1, 1, 1)
    attn_out = (o0.float().view(kvheads, gqa_ratio, seqlen, hd) * (vs / s0_)).to(x.dtype).reshape(heads, seqlen, hd)
    return _krea2_post_rmw_mlp(
        x, attn_out, gate, pregate, postscale, postshift, postgate,
        postnorm_scale, postnorm_eps, divisor,
        wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
        False,
    )


def _krea2_post_rmw_2blk_fp8(
    x, o0, s0, m0, o1, s1, m1, v_scales, gate, pregate, postscale, postshift, postgate,
    postnorm_scale, postnorm_eps, divisor,
    wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
    heads, kvheads,
):
    seqlen = x.shape[1]
    hd = x.shape[2] // heads
    gqa_ratio = heads // kvheads
    s0_ = s0[:, :seqlen]
    m0_ = m0[:, :seqlen]
    s1_ = s1[:, :seqlen]
    m1_ = m1[:, :seqlen]
    mm = torch.maximum(m0_, m1_)
    w0 = torch.exp(m0_ - mm)
    w1 = torch.exp(m1_ - mm)
    denom = (w0 * s0_ + w1 * s1_).view(kvheads, gqa_ratio, seqlen, 1)
    num = (o0.float() * w0.unsqueeze(-1) + o1.float() * w1.unsqueeze(-1)).view(kvheads, gqa_ratio, seqlen, hd)
    vs = v_scales.view(kvheads, 1, 1, 1)
    attn_out = (num * (vs / denom)).to(x.dtype).reshape(heads, seqlen, hd)
    return _krea2_post_rmw_mlp(
        x, attn_out, gate, pregate, postscale, postshift, postgate,
        postnorm_scale, postnorm_eps, divisor,
        wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
        False,
    )


def _krea2_post_rmw_1blk_strict(
    x, o0, s0, v_scales, gate, pregate, postscale, postshift, postgate,
    postnorm_scale, postnorm_eps, divisor,
    wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
    heads, kvheads,
):
    seqlen = x.shape[1]
    hd = x.shape[2] // heads
    gqa_ratio = heads // kvheads
    s0_ = s0[:, :seqlen].view(kvheads, gqa_ratio, seqlen, 1)
    vs = v_scales.view(kvheads, 1, 1, 1)
    attn_out = (o0.float().view(kvheads, gqa_ratio, seqlen, hd) * (vs / s0_)).to(x.dtype).reshape(heads, seqlen, hd)
    return _krea2_post_rmw_mlp(
        x, attn_out, gate, pregate, postscale, postshift, postgate,
        postnorm_scale, postnorm_eps, divisor,
        wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
        True,
    )


def _krea2_post_rmw_2blk_strict(
    x, o0, s0, m0, o1, s1, m1, v_scales, gate, pregate, postscale, postshift, postgate,
    postnorm_scale, postnorm_eps, divisor,
    wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
    heads, kvheads,
):
    seqlen = x.shape[1]
    hd = x.shape[2] // heads
    gqa_ratio = heads // kvheads
    s0_ = s0[:, :seqlen]
    m0_ = m0[:, :seqlen]
    s1_ = s1[:, :seqlen]
    m1_ = m1[:, :seqlen]
    mm = torch.maximum(m0_, m1_)
    w0 = torch.exp(m0_ - mm)
    w1 = torch.exp(m1_ - mm)
    denom = (w0 * s0_ + w1 * s1_).view(kvheads, gqa_ratio, seqlen, 1)
    num = (o0.float() * w0.unsqueeze(-1) + o1.float() * w1.unsqueeze(-1)).view(kvheads, gqa_ratio, seqlen, hd)
    vs = v_scales.view(kvheads, 1, 1, 1)
    attn_out = (num * (vs / denom)).to(x.dtype).reshape(heads, seqlen, hd)
    return _krea2_post_rmw_mlp(
        x, attn_out, gate, pregate, postscale, postshift, postgate,
        postnorm_scale, postnorm_eps, divisor,
        wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
        True,
    )


def _krea2_pre_tpc_rmw_core(
    x_in, res_in, gate_in, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qk_eps,
    pe_cs, heads, kvheads, has_res: int, q_scale: float,
):
    prescale, preshift, pregate, postscale, postshift, postgate = (
        tvec.reshape(-1) + mod_lin.to(tvec.dtype)
    ).chunk(6, dim=-1)
    eff_pre = ((1.0 + prescale.float()) * (1.0 + prenorm_scale.float())).to(torch.bfloat16).contiguous()
    preshift_b = preshift.to(torch.bfloat16).contiguous()
    x_out, qx, sx = _hpu_tpc.krea2_res_adaln_quant(x_in, res_in, gate_in, eff_pre, preshift_b, has_res, prenorm_eps)
    x_cur = x_out if has_res else x_in
    sx2 = sx.unsqueeze(-1)
    seqlen = x_cur.shape[0]
    qr = _fp8_proj(qx, sx2, wq, sq, torch.bfloat16)
    kr = _fp8_proj(qx, sx2, wk, sk, torch.bfloat16)
    vr = _fp8_proj(qx, sx2, wv, sv, torch.bfloat16)
    gate = _fp8_proj(qx, sx2, wg, sg, torch.bfloat16)
    qh, kh = _hpu_tpc.krea2_gqa_qk_rope_fp8(
        qr, kr, qnorm_scale, knorm_scale, pe_cs,
        heads, kvheads, 256, qk_eps, q_scale,
    )
    v_scales = (
        vr.view(seqlen, kvheads, 128).abs().amax(dim=(0, 2)).float().clamp_min(1e-12) / divisor
    ).unsqueeze(-1).expand(kvheads, 64).contiguous()
    vh_q256 = _hpu_tpc.krea2_gqa_v_quant_fp8(vr, v_scales, kvheads, _V_QUANT_CHUNKS)
    return (
        x_cur, qh, kh, vh_q256, v_scales, gate,
        pregate.to(torch.bfloat16).contiguous(),
        postscale,
        postshift.to(torch.bfloat16).contiguous(),
        postgate.to(torch.bfloat16).contiguous(),
    )


def _krea2_pre_tpc_rmw_init(
    x_in, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qk_eps,
    pe_cs, heads, kvheads,
):
    return _krea2_pre_tpc_rmw_core(
        x_in, x_in, prenorm_scale, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
        wq, sq, wk, sk, wv, sv, wg, sg,
        qnorm_scale, knorm_scale, qk_eps,
        pe_cs, heads, kvheads, 0, hpu_attention.QWEN_FP8_EXPMAX_Q_SCALE,
    )


def _krea2_pre_tpc_rmw_chain(
    prev_mid, prev_mlp, prev_gate, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qk_eps,
    pe_cs, heads, kvheads,
):
    return _krea2_pre_tpc_rmw_core(
        prev_mid, prev_mlp, prev_gate, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
        wq, sq, wk, sk, wv, sv, wg, sg,
        qnorm_scale, knorm_scale, qk_eps,
        pe_cs, heads, kvheads, 1, hpu_attention.QWEN_FP8_EXPMAX_Q_SCALE,
    )


def _krea2_pre_tpc_sdpa_core(
    x_in, res_in, gate_in, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qk_eps,
    pe_cs, heads, kvheads, has_res: int,
):
    prescale, preshift, pregate, postscale, postshift, postgate = (
        tvec.reshape(-1) + mod_lin.to(tvec.dtype)
    ).chunk(6, dim=-1)
    eff_pre = ((1.0 + prescale.float()) * (1.0 + prenorm_scale.float())).to(torch.bfloat16).contiguous()
    preshift_b = preshift.to(torch.bfloat16).contiguous()
    x_out, qx, sx = _hpu_tpc.krea2_res_adaln_quant(x_in, res_in, gate_in, eff_pre, preshift_b, has_res, prenorm_eps)
    x_cur = x_out if has_res else x_in
    sx2 = sx.unsqueeze(-1)
    seqlen = x_cur.shape[0]
    qr = _fp8_proj(qx, sx2, wq, sq, torch.bfloat16)
    kr = _fp8_proj(qx, sx2, wk, sk, torch.bfloat16)
    vr = _fp8_proj(qx, sx2, wv, sv, torch.bfloat16)
    gate = _fp8_proj(qx, sx2, wg, sg, torch.bfloat16)
    qh, kh = _hpu_tpc.krea2_gqa_qk_rope_fp8(
        qr, kr, qnorm_scale, knorm_scale, pe_cs,
        heads, kvheads, 1, qk_eps, 1.0,
    )
    vh = vr.view(seqlen, kvheads, 128).transpose(0, 1).contiguous()
    return (
        x_cur, qh.unsqueeze(0), kh.unsqueeze(0), vh.unsqueeze(0), gate,
        pregate.to(torch.bfloat16).contiguous(),
        postscale,
        postshift.to(torch.bfloat16).contiguous(),
        postgate.to(torch.bfloat16).contiguous(),
    )


def _krea2_pre_tpc_sdpa_init(
    x_in, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qk_eps,
    pe_cs, heads, kvheads,
):
    return _krea2_pre_tpc_sdpa_core(
        x_in, x_in, prenorm_scale, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
        wq, sq, wk, sk, wv, sv, wg, sg,
        qnorm_scale, knorm_scale, qk_eps,
        pe_cs, heads, kvheads, 0,
    )


def _krea2_pre_tpc_sdpa_chain(
    prev_mid, prev_mlp, prev_gate, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
    wq, sq, wk, sk, wv, sv, wg, sg,
    qnorm_scale, knorm_scale, qk_eps,
    pe_cs, heads, kvheads,
):
    return _krea2_pre_tpc_sdpa_core(
        prev_mid, prev_mlp, prev_gate, tvec, mod_lin, prenorm_scale, prenorm_eps, divisor,
        wq, sq, wk, sk, wv, sv, wg, sg,
        qnorm_scale, knorm_scale, qk_eps,
        pe_cs, heads, kvheads, 1,
    )


def _krea2_post_tpc_rmw_1blk(
    x_cur, o0, s0, v_scales, gate, pregate, postscale, postshift, postgate,
    postnorm_scale, postnorm_eps, divisor,
    wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
    heads, kvheads,
):
    oq, os_ = _hpu_tpc.krea2_hnd_gate_quant_fp8(o0, gate, v_scales, s0, heads, kvheads, 1)
    wo_out = _fp8_proj(oq, os_.unsqueeze(-1), wo, so, torch.bfloat16)
    eff_post = ((1.0 + postscale.float()) * (1.0 + postnorm_scale.float())).to(torch.bfloat16).contiguous()
    mid, q2, s2 = _hpu_tpc.krea2_res_adaln_quant(x_cur, wo_out, pregate, eff_post, postshift, 1, postnorm_eps)
    s2u = s2.unsqueeze(-1)
    g_mlp = _fp8_proj(q2, s2u, w_mlp_gate, s_mlp_gate, torch.bfloat16)
    u_mlp = _fp8_proj(q2, s2u, w_mlp_up, s_mlp_up, torch.bfloat16)
    # Keep native PyTorch SwiGLU + cast_to_fp8_v2 so Synapse SRAM-bundles it with MLP GEMMs.
    act = F.silu(g_mlp) * u_mlp
    qa, sa = _quantize_rows(act, divisor)
    mlp_out = _fp8_proj(qa, sa, w_mlp_down, s_mlp_down, torch.bfloat16)
    return mid, mlp_out, postgate


def _krea2_post_tpc_rmw_2blk(
    x_cur, o0, s0, m0, o1, s1, m1, v_scales, gate, pregate, postscale, postshift, postgate,
    postnorm_scale, postnorm_eps, divisor,
    wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
    heads, kvheads,
):
    seqlen = o0.shape[1]
    s0_ = s0[:, :seqlen]
    m0_ = m0[:, :seqlen]
    s1_ = s1[:, :seqlen]
    m1_ = m1[:, :seqlen]
    mm = torch.maximum(m0_, m1_)
    w0 = torch.exp(m0_ - mm)
    w1 = torch.exp(m1_ - mm)
    s_merged = (w0 * s0_ + w1 * s1_).contiguous()
    o_merged = (o0.float() * w0.unsqueeze(-1) + o1.float() * w1.unsqueeze(-1)).to(o0.dtype).contiguous()
    return _krea2_post_tpc_rmw_1blk(
        x_cur, o_merged, s_merged, v_scales, gate, pregate, postscale, postshift, postgate,
        postnorm_scale, postnorm_eps, divisor,
        wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
        heads, kvheads,
    )


def _krea2_post_tpc_sdpa(
    x_cur, attn_out, dummy_vs, dummy_s, gate, pregate, postscale, postshift, postgate,
    postnorm_scale, postnorm_eps, divisor,
    wo, so, w_mlp_gate, s_mlp_gate, w_mlp_up, s_mlp_up, w_mlp_down, s_mlp_down,
    heads, kvheads,
):
    oq, os_ = _hpu_tpc.krea2_hnd_gate_quant_fp8(attn_out, gate, dummy_vs, dummy_s, heads, kvheads, 0)
    wo_out = _fp8_proj(oq, os_.unsqueeze(-1), wo, so, torch.bfloat16)
    eff_post = ((1.0 + postscale.float()) * (1.0 + postnorm_scale.float())).to(torch.bfloat16).contiguous()
    mid, q2, s2 = _hpu_tpc.krea2_res_adaln_quant(x_cur, wo_out, pregate, eff_post, postshift, 1, postnorm_eps)
    s2u = s2.unsqueeze(-1)
    g_mlp = _fp8_proj(q2, s2u, w_mlp_gate, s_mlp_gate, torch.bfloat16)
    u_mlp = _fp8_proj(q2, s2u, w_mlp_up, s_mlp_up, torch.bfloat16)
    act = F.silu(g_mlp) * u_mlp
    qa, sa = _quantize_rows(act, divisor)
    mlp_out = _fp8_proj(qa, sa, w_mlp_down, s_mlp_down, torch.bfloat16)
    return mid, mlp_out, postgate


@lru_cache(maxsize=1)
def _compiled_tpc_regions():
    opts = {"force_static_compile": True}
    return tuple(
        torch.compile(fn, backend="hpu_backend", dynamic=None, options=opts)
        for fn in (
            _krea2_pre_tpc_rmw_init,
            _krea2_pre_tpc_rmw_chain,
            _krea2_pre_tpc_sdpa_init,
            _krea2_pre_tpc_sdpa_chain,
            _krea2_post_tpc_rmw_1blk,
            _krea2_post_tpc_rmw_2blk,
            _krea2_post_tpc_sdpa,
        )
    )


def flush_deferred_residual(deferred_res: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    mid, mlp_out, postgate = deferred_res
    return torch.addcmul(mid, mlp_out, postgate).unsqueeze(0)


@lru_cache(maxsize=1)
def _compiled_regions():
    opts = {"force_static_compile": True}
    return tuple(
        torch.compile(fn, backend="hpu_backend", dynamic=None, options=opts)
        for fn in (_krea2_pre_fp8, _krea2_post_fp8, _krea2_pre_strict, _krea2_post_strict)
    )


@lru_cache(maxsize=1)
def _compiled_rmw_regions():
    opts = {"force_static_compile": True}
    return tuple(
        torch.compile(fn, backend="hpu_backend", dynamic=None, options=opts)
        for fn in (
            _krea2_pre_rmw_nopad_fp8,
            _krea2_pre_rmw_pad_fp8,
            _krea2_pre_rmw_nopad_strict,
            _krea2_pre_rmw_pad_strict,
            _permute_v_all_lanes,
            _krea2_post_rmw_1blk_fp8,
            _krea2_post_rmw_2blk_fp8,
            _krea2_post_rmw_1blk_strict,
            _krea2_post_rmw_2blk_strict,
        )
    )


def _tensor_version_key(t: torch.Tensor) -> tuple[int, int | None]:
    return (t.data_ptr(), None if t.is_inference() else t._version)


def _block_qknorm_rmw_safe(block) -> bool:
    qs = block.attn.qknorm.qnorm.scale
    ks = block.attn.qknorm.knorm.scale
    key = (_tensor_version_key(qs), _tensor_version_key(ks))
    cached = getattr(block, "_hpu_rmw_qknorm_safe_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    q_max = float((qs.detach().float() + 1.0).abs().max().item())
    k_max = float((ks.detach().float() + 1.0).abs().max().item())
    safe = (q_max * k_max) <= _RMW_MAX_QKNORM_PROD
    block._hpu_rmw_qknorm_safe_cache = (key, safe)
    return safe


def can_use_rmw_attention(block, x: torch.Tensor) -> bool:
    if krea2_disable_rmw_attn() or _hpu_tpc is None or not _hpu_tpc.available:
        return False
    if x.ndim != 3 or x.shape[0] != 1:
        return False
    attn = block.attn
    if attn.headdim != 128 or attn.heads % attn.kvheads != 0:
        return False
    seqlen = int(x.shape[1])
    if seqlen < _RMW_MIN_SEQLEN:
        return False
    if not _block_qknorm_rmw_safe(block):
        return False
    return hpu_attention.rmw_gqa_fp8_expmax_supported(seqlen, seqlen, attn.heads, attn.kvheads)


def can_use_tpc_kernels(block, x: torch.Tensor, mode: str, pe_cs: torch.Tensor | None) -> bool:
    if krea2_disable_tpc_kernels() or _hpu_tpc is None or not _hpu_tpc.available:
        return False
    if mode != "fp8" or pe_cs is None or x.ndim != 3 or x.shape[0] != 1:
        return False
    if pe_cs.device != x.device or pe_cs.dtype != torch.float32 or pe_cs.ndim != 2 or pe_cs.shape[1] != 128:
        return False
    dim = int(x.shape[2])
    if dim == 0 or dim > 6144 or (dim % 256) != 0:
        return False
    attn = block.attn
    if (
        attn.headdim != 128
        or attn.heads <= 0
        or attn.heads > 48
        or (attn.heads % 4) != 0
        or (attn.heads % attn.kvheads) != 0
        or attn.qknorm.qnorm.eps != attn.qknorm.knorm.eps
    ):
        return False
    return True


def can_run_compiled_block(block, x: torch.Tensor, transformer_options: dict) -> str | None:
    if (
        krea2_opt_disabled()
        or krea2_phase1_only()
        or _FusedSDPA is None
        or x.device.type != "hpu"
        or x.dtype != torch.bfloat16
        or x.requires_grad
        or torch.is_grad_enabled()
        or comfy.model_management.in_training
        or comfy.model_management.args.disable_comfy_compiler
        or comfy.ops.has_forward_hooks(block)
    ):
        return None
    if transformer_options and any(transformer_options.get(k) for k in _FORBIDDEN_OPTIONS):
        return None
    attn = block.attn
    if attn.comfy_attention.method is not None or attn.heads % attn.kvheads != 0:
        return None
    mlp = block.mlp
    fp8_always = (attn.wq, attn.wk, attn.wv, mlp.gate, mlp.up)
    if not all(is_eligible_fp8_linear(m, allow_fp_mm_promote=False, require_no_bias=True) for m in fp8_always):
        return None
    promoted = (attn.gate, attn.wo, mlp.down)
    if krea2_strict_fp_mm():
        if all(is_eligible_strict_bf16_linear(m, require_no_bias=True) for m in promoted):
            return "strict_fp_mm"
        if all(is_eligible_fp8_linear(m, allow_fp_mm_promote=False, require_no_bias=True) for m in promoted):
            return "fp8"
        return None
    if all(is_eligible_fp8_linear(m, allow_fp_mm_promote=True, require_no_bias=True) for m in promoted):
        return "fp8"
    return None


def _enter_quant_weight(stack: contextlib.ExitStack, linear, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weight, _ = stack.enter_context(
        comfy.ops.CastBiasWeightContext(
            linear,
            x,
            dtype=linear.weight.dtype,
            bias_dtype=x.dtype,
            compute_dtype=x.dtype,
            offloadable=True,
            want_requant=True,
        )
    )
    return weight._qdata, weight._params.scale


def run_compiled_block_tpc(
    block,
    x: torch.Tensor,
    tvec: torch.Tensor,
    pe_cs: torch.Tensor,
    pending: list,
    deferred_res: tuple | None = None,
    allow_defer: bool = True,
) -> tuple[torch.Tensor | None, tuple | None]:
    if len(pending) == 2:
        completed = pending.pop(0)
        completed.synchronize()
    else:
        completed = torch.hpu.Event()

    attn = block.attn
    mlp = block.mlp
    dev_idx = x.device.index if x.device.index is not None else 0
    divisor = _fp8_divisor(dev_idx)
    seqlen = int(x.shape[1])
    use_rmw = can_use_rmw_attention(block, x)

    (
        pre_rmw_i, pre_rmw_c,
        pre_sdpa_i, pre_sdpa_c,
        post_rmw_1, post_rmw_2, post_sdpa,
    ) = _compiled_tpc_regions()

    with contextlib.ExitStack() as stack:
        pre_w = []
        for lin in (attn.wq, attn.wk, attn.wv, attn.gate):
            pre_w.extend(_enter_quant_weight(stack, lin, x))
        mod_lin = comfy.model_management.cast_to(block.mod.lin, dtype=tvec.dtype, device=x.device)
        prenorm_s = comfy.model_management.cast_to(block.prenorm.scale, dtype=torch.bfloat16, device=x.device).contiguous()
        qnorm_s = comfy.model_management.cast_to(attn.qknorm.qnorm.scale, dtype=torch.bfloat16, device=x.device).contiguous()
        knorm_s = comfy.model_management.cast_to(attn.qknorm.knorm.scale, dtype=torch.bfloat16, device=x.device).contiguous()
        torch._dynamo.mark_dynamic(pe_cs, 0)
        if deferred_res is not None:
            p_mid, p_mlp, p_gate = deferred_res
            torch._dynamo.mark_dynamic(p_mid, 0)
            torch._dynamo.mark_dynamic(p_mlp, 0)
            pre_args = (
                p_mid, p_mlp, p_gate, tvec, mod_lin, prenorm_s, float(block.prenorm.eps), divisor,
                *pre_w, qnorm_s, knorm_s, float(attn.qknorm.qnorm.eps),
                pe_cs, attn.heads, attn.kvheads,
            )
            pre_fn = pre_rmw_c if use_rmw else pre_sdpa_c
        else:
            x2d = x[0].contiguous()
            torch._dynamo.mark_dynamic(x2d, 0)
            pre_args = (
                x2d, tvec, mod_lin, prenorm_s, float(block.prenorm.eps), divisor,
                *pre_w, qnorm_s, knorm_s, float(attn.qknorm.qnorm.eps),
                pe_cs, attn.heads, attn.kvheads,
            )
            pre_fn = pre_rmw_i if use_rmw else pre_sdpa_i

        if use_rmw:
            x_cur, qh, kh, vh_q256, v_scales, gate, pregate, postscale, postshift, postgate = pre_fn(*pre_args)
        else:
            x_cur, q_sdpa, k_sdpa, v_sdpa, gate, pregate, postscale, postshift, postgate = pre_fn(*pre_args)

    if use_rmw:
        vh_fp8 = vh_q256.view(attn.kvheads, kh.shape[1], 128)
        attn_res = hpu_attention.rmw_gqa_fp8_expmax_attention_prepared(qh, kh, vh_fp8, seqlen)
    else:
        attn_out = _FusedSDPA.apply(q_sdpa, k_sdpa, v_sdpa, None, 0.0, False, None, krea2_sdpa_softmax_mode(), False)[0]

    with contextlib.ExitStack() as stack:
        post_w = []
        for lin in (attn.wo, mlp.gate, mlp.up, mlp.down):
            post_w.extend(_enter_quant_weight(stack, lin, x))
        postnorm_s = comfy.model_management.cast_to(block.postnorm.scale, dtype=torch.bfloat16, device=x.device).contiguous()
        torch._dynamo.mark_dynamic(x_cur, 0)
        torch._dynamo.mark_dynamic(gate, 0)
        if use_rmw:
            if len(attn_res) == 2:
                o0, s0 = attn_res
                torch._dynamo.mark_dynamic(o0, 1)
                torch._dynamo.mark_dynamic(s0, 1)
                new_def = post_rmw_1(
                    x_cur, o0, s0, v_scales, gate, pregate, postscale, postshift, postgate,
                    postnorm_s, float(block.postnorm.eps), divisor,
                    *post_w, attn.heads, attn.kvheads,
                )
            else:
                o0, s0, m0, o1, s1, m1 = attn_res
                for t_ in (o0, s0, m0, o1, s1, m1):
                    torch._dynamo.mark_dynamic(t_, 1)
                new_def = post_rmw_2(
                    x_cur, o0, s0, m0, o1, s1, m1, v_scales, gate, pregate, postscale, postshift, postgate,
                    postnorm_s, float(block.postnorm.eps), divisor,
                    *post_w, attn.heads, attn.kvheads,
                )
        else:
            torch._dynamo.mark_dynamic(attn_out, 1)
            new_def = post_sdpa(
                x_cur, attn_out, _dummy_v_scales(dev_idx, attn.kvheads), _dummy_sum_in(dev_idx, attn.heads),
                gate, pregate, postscale, postshift, postgate,
                postnorm_s, float(block.postnorm.eps), divisor,
                *post_w, attn.heads, attn.kvheads,
            )

    completed.record()
    pending.append(completed)
    if allow_defer:
        return None, new_def
    return flush_deferred_residual(new_def), None


def run_compiled_block(
    block,
    x: torch.Tensor,
    tvec: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mode: str,
    pending: list,
) -> torch.Tensor:
    if len(pending) == 2:
        completed = pending.pop(0)
        completed.synchronize()
    else:
        completed = torch.hpu.Event()

    attn = block.attn
    mlp = block.mlp
    dev_idx = x.device.index if x.device.index is not None else 0
    divisor = _fp8_divisor(dev_idx)
    seqlen = int(x.shape[1])
    use_rmw = can_use_rmw_attention(block, x)

    if use_rmw:
        (
            pre_rmw_np_fp8, pre_rmw_pad_fp8,
            pre_rmw_np_strict, pre_rmw_pad_strict,
            permute_v,
            post_rmw_1_fp8, post_rmw_2_fp8,
            post_rmw_1_strict, post_rmw_2_strict,
        ) = _compiled_rmw_regions()
        if mode == "strict_fp_mm":
            pre_np, pre_pad = pre_rmw_np_strict, pre_rmw_pad_strict
            post_1, post_2 = post_rmw_1_strict, post_rmw_2_strict
        else:
            pre_np, pre_pad = pre_rmw_np_fp8, pre_rmw_pad_fp8
            post_1, post_2 = post_rmw_1_fp8, post_rmw_2_fp8
        q_scale = _q_scale_tensor(dev_idx)
        _, total_k_pad, _ = hpu_attention.rmw_gqa_fp8_expmax_layout(seqlen)
        pad_len = total_k_pad - seqlen

        with contextlib.ExitStack() as stack:
            pre_w = []
            for lin in (attn.wq, attn.wk, attn.wv, attn.gate):
                pre_w.extend(_enter_quant_weight(stack, lin, x))
            mod_lin = comfy.model_management.cast_to(block.mod.lin, dtype=tvec.dtype, device=x.device)
            prenorm_s = comfy.model_management.cast_to(block.prenorm.scale, dtype=torch.float32, device=x.device)
            qnorm_s = comfy.model_management.cast_to(attn.qknorm.qnorm.scale, dtype=torch.float32, device=x.device)
            knorm_s = comfy.model_management.cast_to(attn.qknorm.knorm.scale, dtype=torch.float32, device=x.device)
            torch._dynamo.mark_dynamic(x, 1)
            torch._dynamo.mark_dynamic(cos, 1)
            torch._dynamo.mark_dynamic(sin, 1)
            if pad_len == 0:
                qh, kh, v_fp8_lin, v_scales, gate, pregate, postscale, postshift, postgate = pre_np(
                    x, tvec, mod_lin, prenorm_s, float(block.prenorm.eps), divisor, q_scale,
                    *pre_w, qnorm_s, knorm_s, float(attn.qknorm.qnorm.eps), float(attn.qknorm.knorm.eps),
                    cos, sin, attn.heads, attn.kvheads,
                )
            else:
                z_pad = _zero_pad_kv(dev_idx, attn.kvheads)[:, :pad_len]
                if pad_len >= 2:
                    torch._dynamo.mark_dynamic(z_pad, 1)
                qh, kh, v_fp8_lin, v_scales, gate, pregate, postscale, postshift, postgate = pre_pad(
                    x, tvec, mod_lin, prenorm_s, float(block.prenorm.eps), divisor, q_scale,
                    *pre_w, qnorm_s, knorm_s, float(attn.qknorm.qnorm.eps), float(attn.qknorm.knorm.eps),
                    cos, sin, attn.heads, attn.kvheads, z_pad,
                )

        n_blks = total_k_pad // 256
        v_blks = v_fp8_lin.view(attn.kvheads, n_blks, 2, 128, 128)
        if n_blks > 1:
            torch._dynamo.mark_dynamic(v_blks, 1)
        vh_fp8 = permute_v(v_blks)
        attn_res = hpu_attention.rmw_gqa_fp8_expmax_attention_prepared(qh, kh, vh_fp8, seqlen)

        with contextlib.ExitStack() as stack:
            post_w = []
            for lin in (attn.wo, mlp.gate, mlp.up, mlp.down):
                post_w.extend(_enter_quant_weight(stack, lin, x))
            postnorm_s = comfy.model_management.cast_to(block.postnorm.scale, dtype=torch.float32, device=x.device)
            torch._dynamo.mark_dynamic(x, 1)
            torch._dynamo.mark_dynamic(gate, 1)
            if len(attn_res) == 2:
                o0, s0 = attn_res
                torch._dynamo.mark_dynamic(o0, 1)
                torch._dynamo.mark_dynamic(s0, 1)
                out = post_1(
                    x, o0, s0, v_scales, gate, pregate, postscale, postshift, postgate,
                    postnorm_s, float(block.postnorm.eps), divisor,
                    *post_w, attn.heads, attn.kvheads,
                )
            else:
                o0, s0, m0, o1, s1, m1 = attn_res
                for t_ in (o0, s0, m0, o1, s1, m1):
                    torch._dynamo.mark_dynamic(t_, 1)
                out = post_2(
                    x, o0, s0, m0, o1, s1, m1, v_scales, gate, pregate, postscale, postshift, postgate,
                    postnorm_s, float(block.postnorm.eps), divisor,
                    *post_w, attn.heads, attn.kvheads,
                )

        completed.record()
        pending.append(completed)
        return out

    pre_fp8, post_fp8, pre_strict, post_strict = _compiled_regions()
    if mode == "strict_fp_mm":
        pre_fn, post_fn = pre_strict, post_strict
    else:
        pre_fn, post_fn = pre_fp8, post_fp8

    with contextlib.ExitStack() as stack:
        pre_w = []
        for lin in (attn.wq, attn.wk, attn.wv, attn.gate):
            pre_w.extend(_enter_quant_weight(stack, lin, x))
        mod_lin = comfy.model_management.cast_to(block.mod.lin, dtype=tvec.dtype, device=x.device)
        prenorm_s = comfy.model_management.cast_to(block.prenorm.scale, dtype=torch.float32, device=x.device)
        qnorm_s = comfy.model_management.cast_to(attn.qknorm.qnorm.scale, dtype=torch.float32, device=x.device)
        knorm_s = comfy.model_management.cast_to(attn.qknorm.knorm.scale, dtype=torch.float32, device=x.device)
        if seqlen > 1:
            torch._dynamo.mark_dynamic(x, 1)
            torch._dynamo.mark_dynamic(cos, 1)
            torch._dynamo.mark_dynamic(sin, 1)
        q, k, v, gate, pregate, postscale, postshift, postgate = pre_fn(
            x, tvec, mod_lin, prenorm_s, float(block.prenorm.eps), divisor,
            *pre_w, qnorm_s, knorm_s, float(attn.qknorm.qnorm.eps), float(attn.qknorm.knorm.eps),
            cos, sin, attn.heads, attn.kvheads,
        )

    attn_out = _FusedSDPA.apply(q, k, v, None, 0.0, False, None, krea2_sdpa_softmax_mode(), False)

    with contextlib.ExitStack() as stack:
        post_w = []
        for lin in (attn.wo, mlp.gate, mlp.up, mlp.down):
            post_w.extend(_enter_quant_weight(stack, lin, x))
        postnorm_s = comfy.model_management.cast_to(block.postnorm.scale, dtype=torch.float32, device=x.device)
        if seqlen > 1:
            torch._dynamo.mark_dynamic(attn_out, 2)
            torch._dynamo.mark_dynamic(gate, 1)
        out = post_fn(
            x, attn_out, gate, pregate, postscale, postshift, postgate,
            postnorm_s, float(block.postnorm.eps), divisor,
            *post_w,
        )

    completed.record()
    pending.append(completed)
    return out


def _run_txtfusion_attn_hpu(attn, x: torch.Tensor) -> torch.Tensor:
    q = krea2_fp8_linear(attn.wq, x)
    k = krea2_fp8_linear(attn.wk, x)
    v = krea2_fp8_linear(attn.wv, x)
    gate = krea2_fp8_linear(attn.gate, x)
    bs, seqlen, _ = x.shape
    q = q.view(bs, seqlen, attn.heads, attn.headdim).transpose(1, 2)
    k = k.view(bs, seqlen, attn.kvheads, attn.headdim).transpose(1, 2)
    v = v.view(bs, seqlen, attn.kvheads, attn.headdim).transpose(1, 2)
    q, k = attn.qknorm(q, k)
    out = _FusedSDPA.apply(q.contiguous(), k.contiguous(), v.contiguous(), None, 0.0, False, None, "None", False)
    out = out.transpose(1, 2).reshape(bs, seqlen, -1)
    return krea2_fp8_linear(attn.wo, out * F.sigmoid(gate))


def run_txtfusion_hpu(txtfusion, x: torch.Tensor, mask, transformer_options: dict) -> torch.Tensor | None:
    if (
        mask is not None
        or krea2_opt_disabled()
        or krea2_phase1_only()
        or _FusedSDPA is None
        or x.device.type != "hpu"
        or x.dtype != torch.bfloat16
        or x.requires_grad
        or torch.is_grad_enabled()
        or comfy.model_management.in_training
        or comfy.ops.has_forward_hooks(txtfusion)
    ):
        return None
    if transformer_options and any(transformer_options.get(k) for k in _FORBIDDEN_OPTIONS):
        return None
    for block in (*txtfusion.layerwise_blocks, *txtfusion.refiner_blocks):
        if block.attn.comfy_attention.method is not None or block.attn.heads % block.attn.kvheads != 0:
            return None

    b, l, n, d = x.shape
    h = x.reshape(b * l, n, d)
    for block in txtfusion.layerwise_blocks:
        hc = h.contiguous()
        hc = hc + _run_txtfusion_attn_hpu(block.attn, block.prenorm(hc))
        h = hc + block.mlp(block.postnorm(hc))
    h = h.view(b, l, n, d).transpose(2, 3)
    h = txtfusion.projector(h).squeeze(-1)
    for block in txtfusion.refiner_blocks:
        h = h + _run_txtfusion_attn_hpu(block.attn, block.prenorm(h))
        h = h + block.mlp(block.postnorm(h))
    return h
