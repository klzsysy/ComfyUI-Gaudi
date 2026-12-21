import concurrent.futures
import ctypes
from functools import lru_cache
import hashlib
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import numpy as np
import torch

from comfy.cli_args import args


try:
    import comfy_kitchen as ck
    from comfy_kitchen.tensor import (
        QuantizedTensor,
        QuantizedLayout,
        TensorCoreFP8Layout as _CKFp8Layout,
        TensorCoreNVFP4Layout as _CKNvfp4Layout,
        TensorCoreConvRotW4A4Layout as _CKTensorCoreConvRotW4A4Layout,
        TensorWiseINT8Layout as _CKTensorWiseINT8Layout,
        AsymW4A8Int8Layout as _CKAsymW4A8Int8Layout,
        register_layout_op,
        register_layout_class,
        get_layout_class,
    )
    _CK_AVAILABLE = True
    if torch.version.cuda is None:
        ck.registry.disable("cuda")
    else:
        cuda_version = tuple(map(int, str(torch.version.cuda).split('.')))
        if cuda_version < (13,):
            ck.registry.disable("cuda")
            logging.warning("WARNING: You need pytorch with cu130 or higher to use optimized CUDA operations.\nWARNING WARNING WARNING\nIf you are on nvidia 20 series and above it is required that you update your pytorch to cu130 or higher.\n")

    # comfy-kitchen picks its accelerated backend on import: the HIP backend registers
    # itself on a supported AMD device and takes dispatch priority there, CUDA on NVIDIA.
    # Triton is an opt-in override, off by default on every platform.
    if args.enable_triton_backend and not args.disable_triton_backend:
        try:
            import triton
            logging.info("Found triton %s. Enabling comfy-kitchen triton backend.", triton.__version__)
        except ImportError as e:
            logging.error(f"Failed to import triton, Error: {e}, the comfy-kitchen triton backend will not be available.")
            ck.registry.disable("triton")
    else:
        ck.registry.disable("triton")
    for k, v in ck.list_backends().items():
        logging.info(f"Found comfy_kitchen backend {k}: {v}")
except ImportError as e:
    logging.error(f"Failed to import comfy_kitchen, Error: {e}, fp8 and fp4 support will not be available.")
    _CK_AVAILABLE = False

    class QuantizedTensor:
        pass

    class _CKFp8Layout:
        pass

    class _CKNvfp4Layout:
        pass

    class _CKTensorWiseINT8Layout:
        pass

    class _CKTensorCoreConvRotW4A4Layout:
        pass

    class _CKAsymW4A8Int8Layout:
        pass

    def register_layout_class(name, cls):
        pass

    def get_layout_class(name):
        return None

_CK_MXFP8_AVAILABLE = False
if _CK_AVAILABLE:
    try:
        from comfy_kitchen.tensor import TensorCoreMXFP8Layout as _CKMxfp8Layout
        _CK_MXFP8_AVAILABLE = True
    except ImportError:
        logging.warning("comfy_kitchen does not support MXFP8, please update comfy_kitchen.")

if not _CK_MXFP8_AVAILABLE:
    class _CKMxfp8Layout:
        pass

import comfy.float

# ==============================================================================
# FP8 Layouts with Comfy-Specific Extensions
# ==============================================================================

_HPU_E4M3_DECODE_LUTS = {}
_HPU_E4M3_HALF_U8_LUTS = {}
_E4M3_HALF_U8_LUT_NP = (
    (torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float() * 0.5)
    .to(torch.float8_e4m3fn)
    .view(torch.uint8)
    .numpy()
    .copy()
)
_E4M3_MAG_FLOAT_NP = (
    torch.arange(128, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy().copy()
)
_E4M3_MAG_FLOAT_NP[127] = 0.0
_INT8_TO_E4M3_U8_LUT_NP = (
    torch.arange(256, dtype=torch.uint8)
    .view(torch.int8)
    .float()
    .to(torch.float8_e4m3fn)
    .view(torch.uint8)
    .numpy()
    .copy()
)

_E4M3_RESCALE_C_SOURCE = r"""
#include <stddef.h>
#include <stdint.h>

int e4m3_needs_rescale_u8(const uint8_t* src, size_t n, int num_threads) {
    if (n < 1048576u || num_threads < 2) {
        for (size_t i = 0; i < n; i += 4096) {
            size_t end = (i + 4096 < n) ? (i + 4096) : n;
            for (size_t j = i; j < end; ++j) {
                uint8_t m = src[j] & 0x7Fu;
                if ((uint8_t)(m - 120u) < 7u) {
                    return 1;
                }
            }
        }
        return 0;
    }
    int found = 0;
    volatile int stop = 0;
    const size_t chunk = 65536u;
    size_t n_chunks = (n + chunk - 1u) / chunk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:found) num_threads(num_threads)
#endif
    for (size_t c = 0; c < n_chunks; ++c) {
        if (stop) {
            continue;
        }
        size_t start = c * chunk;
        size_t end = (start + chunk < n) ? (start + chunk) : n;
        for (size_t j = start; j < end; ++j) {
            uint8_t m = src[j] & 0x7Fu;
            if ((uint8_t)(m - 120u) < 7u) {
                found = 1;
                stop = 1;
                break;
            }
        }
    }
    return found ? 1 : 0;
}

uint8_t e4m3_max_finite_mag_u8(const uint8_t* src, size_t n, int num_threads) {
    if (num_threads < 1) {
        num_threads = 1;
    }
    uint8_t max_m = 0u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:max_m) num_threads(num_threads) if(n >= 1048576)
#endif
    for (size_t i = 0; i < n; ++i) {
        uint8_t m = src[i] & 0x7Fu;
        uint8_t v = (m < 127u) ? m : 0u;
        if (v > max_m) {
            max_m = v;
        }
    }
    return max_m;
}

void u8_apply_lut256(const uint8_t* src, uint8_t* dst, const uint8_t* lut, size_t n, int num_threads) {
    if (num_threads < 1) {
        num_threads = 1;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads) if(n >= 1048576)
#endif
    for (size_t i = 0; i < n; ++i) {
        dst[i] = lut[src[i]];
    }
}

void e4m3_halve_u8(const uint8_t* src, uint8_t* dst, size_t n, int num_threads) {
    if (num_threads < 1) {
        num_threads = 1;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads) if(n >= 1048576)
#endif
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = src[i];
        uint8_t s = b & 0x80u;
        uint8_t m = b & 0x7Fu;
        uint8_t out_m = (m >= 16u) ? ((m < 127u) ? (uint8_t)(m - 8u) : m)
                                   : (uint8_t)((m >> 1) + (m & 1u & (m >> 1)));
        dst[i] = (uint8_t)(s | out_m);
    }
}
"""

_E4M3_RESCALE_LIB_LOCK = threading.Lock()
_E4M3_RESCALE_LIB = False  # False = uninitialized, None = unavailable


def _hpu_e4m3_rescale_threads():
    env = os.environ.get("COMFY_HPU_E4M3_RESCALE_THREADS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return min(16, max(1, (os.cpu_count() or 1) // 2))


def _get_hpu_e4m3_rescale_lib():
    global _E4M3_RESCALE_LIB
    if _E4M3_RESCALE_LIB is not False:
        return _E4M3_RESCALE_LIB
    with _E4M3_RESCALE_LIB_LOCK:
        if _E4M3_RESCALE_LIB is not False:
            return _E4M3_RESCALE_LIB
        try:
            digest = hashlib.sha256(_E4M3_RESCALE_C_SOURCE.encode("utf-8")).hexdigest()[:16]
            tmpdir = tempfile.gettempdir()
            so_path = os.path.join(tmpdir, f"comfy_hpu_e4m3_rescale_{digest}.so")
            if not os.path.isfile(so_path):
                cc = shutil.which("gcc") or shutil.which("cc")
                if not cc:
                    _E4M3_RESCALE_LIB = None
                    return None
                fd_c, c_path = tempfile.mkstemp(prefix="comfy_hpu_e4m3_", suffix=".c", dir=tmpdir)
                tmp_so = os.path.join(tmpdir, f"comfy_hpu_e4m3_rescale_{digest}.{os.getpid()}.tmp.so")
                try:
                    with os.fdopen(fd_c, "w", encoding="utf-8") as f:
                        f.write(_E4M3_RESCALE_C_SOURCE)
                    cmd = [cc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", c_path, "-o", tmp_so]
                    res = subprocess.run(cmd, capture_output=True)
                    if res.returncode != 0:
                        cmd_no_omp = [cc, "-O3", "-march=native", "-shared", "-fPIC", c_path, "-o", tmp_so]
                        subprocess.check_call(cmd_no_omp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    os.replace(tmp_so, so_path)
                finally:
                    for p in (c_path, tmp_so):
                        if os.path.exists(p):
                            try:
                                os.unlink(p)
                            except OSError:
                                pass
            lib = ctypes.CDLL(so_path)
            lib.e4m3_needs_rescale_u8.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.e4m3_needs_rescale_u8.restype = ctypes.c_int
            lib.e4m3_max_finite_mag_u8.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.e4m3_max_finite_mag_u8.restype = ctypes.c_uint8
            lib.u8_apply_lut256.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.u8_apply_lut256.restype = None
            lib.e4m3_halve_u8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.e4m3_halve_u8.restype = None
            _E4M3_RESCALE_LIB = lib
        except Exception as e:
            logging.debug("Falling back to NumPy E4M3 rescale helper: %s", e)
            _E4M3_RESCALE_LIB = None
        return _E4M3_RESCALE_LIB


def _cpu_has_e4m3_gt240_np(arr):
    flat = arr.ravel()
    n = flat.size
    step = 65536
    for i in range(0, n, step):
        c = flat[i:i + step]
        m = np.bitwise_and(c, np.uint8(0x7F))
        if np.any(np.subtract(m, np.uint8(120)) < np.uint8(7)):
            return True
    return False


def _device_cache_key(device):
    return (device.type, device.index if device.index is not None else 0)


def _hpu_e4m3_decode_lut(device, dtype):
    key = (*_device_cache_key(device), dtype)
    lut = _HPU_E4M3_DECODE_LUTS.get(key)
    if lut is None:
        lut = (
            torch.arange(256, dtype=torch.uint8, device="cpu")
            .view(torch.float8_e4m3fn)
            .float()
            .to(dtype)
            .to(device)
        )
        _HPU_E4M3_DECODE_LUTS[key] = lut
    return lut


def _hpu_e4m3_half_u8_lut(device):
    key = _device_cache_key(device)
    lut = _HPU_E4M3_HALF_U8_LUTS.get(key)
    if lut is None:
        lut = torch.from_numpy(_E4M3_HALF_U8_LUT_NP).to(device)
        _HPU_E4M3_HALF_U8_LUTS[key] = lut
    return lut


def _cpu_max_e4m3_finite_mag_np(arr):
    flat = arr.ravel()
    n = flat.size
    step = 65536
    max_m = 0
    for i in range(0, n, step):
        m = np.bitwise_and(flat[i:i + step], np.uint8(0x7F))
        finite = m[m < np.uint8(127)]
        if finite.size:
            cand = int(finite.max())
            if cand > max_m:
                max_m = cand
                if max_m == 126:
                    return 126
    return max_m


def _apply_u8_lut_cpu(w_u8, lut_np, _use_c=True):
    if not w_u8.is_contiguous():
        w_u8 = w_u8.contiguous()
    n = w_u8.numel()
    out_t = torch.empty(w_u8.shape, dtype=torch.uint8)
    lib = _get_hpu_e4m3_rescale_lib() if _use_c else None
    threads = _hpu_e4m3_rescale_threads()
    if lib is not None:
        lib.u8_apply_lut256(w_u8.data_ptr(), out_t.data_ptr(), lut_np.ctypes.data, n, threads)
        return out_t
    flat = w_u8.numpy().ravel()
    out = out_t.numpy().ravel()
    if threads > 1 and n >= 1048576:
        step = (n + threads - 1) // threads

        def _apply_chunk(idx):
            start = idx * step
            end = min(n, start + step)
            if start < end:
                np.take(lut_np, flat[start:end], out=out[start:end])

        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(_apply_chunk, range(threads)))
    else:
        np.take(lut_np, flat, out=out)
    return out_t


@lru_cache(maxsize=32)
def _e4m3_pow2_u8_lut_np(shift_exp: int):
    lut = (
        (torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float() * (2.0 ** shift_exp))
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .numpy()
        .copy()
    )
    lut.setflags(write=False)
    return lut


def hpu_e4m3_pow2_scale_for_gaudi2(weight, _use_c=True):
    """Promote E4M3FN weights by an exact power-of-two factor so finite values sit in <= 224.0."""
    w_u8 = weight.view(torch.uint8)
    if w_u8.numel() == 0:
        return weight.view(torch.float8_e4m3fn), torch.ones((), dtype=torch.float32, device=weight.device)
    if w_u8.device.type == "cpu":
        if not w_u8.is_contiguous():
            w_u8 = w_u8.contiguous()
        lib = _get_hpu_e4m3_rescale_lib() if _use_c else None
        if lib is not None:
            max_mag = int(lib.e4m3_max_finite_mag_u8(w_u8.data_ptr(), w_u8.numel(), _hpu_e4m3_rescale_threads()))
        else:
            max_mag = _cpu_max_e4m3_finite_mag_np(w_u8.numpy())
        if max_mag == 0:
            return weight.view(torch.float8_e4m3fn), torch.ones((), dtype=torch.float32)
        amax = float(_E4M3_MAG_FLOAT_NP[max_mag])
        k = math.floor(math.log2(224.0 / amax))
        if k == 0:
            return weight.view(torch.float8_e4m3fn), torch.ones((), dtype=torch.float32)
        out_t = _apply_u8_lut_cpu(w_u8, _e4m3_pow2_u8_lut_np(k), _use_c=_use_c)
        return out_t.view(torch.float8_e4m3fn), torch.tensor(2.0 ** (-k), dtype=torch.float32)
    mag = w_u8 & 0x7F
    finite = mag < 127
    if not bool(finite.any().item()):
        return weight.view(torch.float8_e4m3fn), torch.ones((), dtype=torch.float32, device=weight.device)
    amax = float(weight.view(torch.float8_e4m3fn).float().abs().masked_fill(~finite, 0.0).amax().item())
    if amax == 0.0:
        return weight.view(torch.float8_e4m3fn), torch.ones((), dtype=torch.float32, device=weight.device)
    k = math.floor(math.log2(224.0 / amax))
    if k == 0:
        return weight.view(torch.float8_e4m3fn), torch.ones((), dtype=torch.float32, device=weight.device)
    lut = torch.from_numpy(_e4m3_pow2_u8_lut_np(k)).to(w_u8.device)
    rescaled = lut[w_u8.int()].view(torch.float8_e4m3fn)
    return rescaled, torch.tensor(2.0 ** (-k), dtype=torch.float32, device=weight.device)


def hpu_int8_to_e4m3_direct(weight, _use_c=True):
    """Map INT8 [-128, 127] directly to E4M3FN bytes without changing scalar weight_scale."""
    if weight.dtype != torch.int8:
        raise ValueError(f"Expected int8 tensor, got {weight.dtype}")
    if weight.numel() == 0:
        return torch.empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
    if weight.device.type == "cpu":
        out_t = _apply_u8_lut_cpu(weight.view(torch.uint8), _INT8_TO_E4M3_U8_LUT_NP, _use_c=_use_c)
        return out_t.view(torch.float8_e4m3fn)
    return weight.float().to(torch.float8_e4m3fn)


def hpu_rescale_e4m3_weight_for_gaudi2(weight, scale, _use_c=True):
    """Halve E4M3FN weights in-byte when any finite value exceeds Gaudi2's 240.0 range."""
    w_u8 = weight.view(torch.uint8)
    if w_u8.numel() == 0:
        return weight.view(torch.float8_e4m3fn), scale
    if w_u8.device.type == "cpu":
        if not w_u8.is_contiguous():
            w_u8 = w_u8.contiguous()
        n = w_u8.numel()
        lib = _get_hpu_e4m3_rescale_lib() if _use_c else None
        if lib is not None:
            threads = _hpu_e4m3_rescale_threads()
            if not lib.e4m3_needs_rescale_u8(w_u8.data_ptr(), n, threads):
                return weight.view(torch.float8_e4m3fn), scale
            out_t = torch.empty(w_u8.shape, dtype=torch.uint8)
            lib.e4m3_halve_u8(w_u8.data_ptr(), out_t.data_ptr(), n, threads)
            return out_t.view(torch.float8_e4m3fn), scale.float() * 2.0
        arr = w_u8.numpy()
        if not _cpu_has_e4m3_gt240_np(arr):
            return weight.view(torch.float8_e4m3fn), scale
        flat = arr.ravel()
        out_t = torch.empty(w_u8.shape, dtype=torch.uint8)
        out = out_t.numpy().ravel()
        threads = _hpu_e4m3_rescale_threads()
        if threads > 1 and n >= 1048576:
            step = (n + threads - 1) // threads

            def _apply_chunk(idx):
                start = idx * step
                end = min(n, start + step)
                if start < end:
                    np.take(_E4M3_HALF_U8_LUT_NP, flat[start:end], out=out[start:end])

            with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
                list(pool.map(_apply_chunk, range(threads)))
        else:
            np.take(_E4M3_HALF_U8_LUT_NP, flat, out=out)
        return out_t.view(torch.float8_e4m3fn), scale.float() * 2.0
    mag = w_u8 & 0x7F
    max_mag = int(mag.amax().item())
    needs_rescale = max_mag >= 120 and (max_mag < 127 or bool(((mag >= 120) & (mag < 127)).any().item()))
    if not needs_rescale:
        return weight.view(torch.float8_e4m3fn), scale
    lut = _hpu_e4m3_half_u8_lut(w_u8.device) if w_u8.device.type == "hpu" else torch.from_numpy(_E4M3_HALF_U8_LUT_NP).to(w_u8.device)
    rescaled = lut[w_u8.int()].view(torch.float8_e4m3fn)
    return rescaled, scale.float() * 2.0


class _TensorCoreFP8LayoutBase(_CKFp8Layout):
    FP8_DTYPE = None  # Must be overridden in subclass

    @classmethod
    def dequantize(cls, qdata, params):
        if qdata.device.type == "hpu" and qdata.dtype == torch.float8_e4m3fn:
            # Gaudi2 / Synapse 1.24.2 casts E4M3FN values above 240 to inf/NaN.
            # Decode the storage bytes with the full PyTorch E4M3FN range.
            values = _hpu_e4m3_decode_lut(qdata.device, params.orig_dtype)
            decoded = values[qdata.view(torch.uint8).int()]
            return decoded * params.scale.to(params.orig_dtype)
        return super().dequantize(qdata, params)

    @classmethod
    def quantize(cls, tensor, scale=None, stochastic_rounding=0, inplace_ops=False):
        if cls.FP8_DTYPE is None:
            raise NotImplementedError(f"{cls.__name__} must define FP8_DTYPE")

        orig_dtype = tensor.dtype
        orig_shape = tuple(tensor.shape)

        if isinstance(scale, str) and scale == "recalculate":
            scale = torch.amax(tensor.abs()).to(dtype=torch.float32) / torch.finfo(cls.FP8_DTYPE).max
            if tensor.dtype not in [torch.float32, torch.bfloat16]:  # Prevent scale from being too small
                tensor_info = torch.finfo(tensor.dtype)
                scale = (1.0 / torch.clamp((1.0 / scale), min=tensor_info.min, max=tensor_info.max))

        if scale is None:
            scale = torch.ones((), device=tensor.device, dtype=torch.float32)
        if not isinstance(scale, torch.Tensor):
            scale = torch.tensor(scale, device=tensor.device, dtype=torch.float32)

        if stochastic_rounding > 0:
            if inplace_ops:
                tensor *= (1.0 / scale).to(tensor.dtype)
            else:
                tensor = tensor * (1.0 / scale).to(tensor.dtype)
            qdata = comfy.float.stochastic_rounding(tensor, dtype=cls.FP8_DTYPE, seed=stochastic_rounding)
        else:
            qdata = ck.quantize_per_tensor_fp8(tensor, scale, cls.FP8_DTYPE)

        params = cls.Params(scale=scale.float(), orig_dtype=orig_dtype, orig_shape=orig_shape)
        return qdata, params


class TensorCoreMXFP8Layout(_CKMxfp8Layout):
    @classmethod
    def quantize(cls, tensor, scale=None, stochastic_rounding=0, inplace_ops=False):
        if tensor.dim() != 2:
            raise ValueError(f"MXFP8 requires 2D tensor, got {tensor.dim()}D")

        orig_dtype = tensor.dtype
        orig_shape = tuple(tensor.shape)

        padded_shape = cls.get_padded_shape(orig_shape)
        needs_padding = padded_shape != orig_shape

        if stochastic_rounding > 0:
            qdata, block_scale = comfy.float.stochastic_round_quantize_mxfp8_by_block(tensor, pad_32x=needs_padding, seed=stochastic_rounding)
        else:
            qdata, block_scale = ck.quantize_mxfp8(tensor, pad_32x=needs_padding)

        params = cls.Params(
            scale=block_scale,
            orig_dtype=orig_dtype,
            orig_shape=orig_shape,
        )
        return qdata, params


class TensorCoreNVFP4Layout(_CKNvfp4Layout):
    @classmethod
    def quantize(cls, tensor, scale=None, stochastic_rounding=0, inplace_ops=False):
        if tensor.dim() != 2:
            raise ValueError(f"NVFP4 requires 2D tensor, got {tensor.dim()}D")

        orig_dtype = tensor.dtype
        orig_shape = tuple(tensor.shape)

        if scale is None or (isinstance(scale, str) and scale == "recalculate"):
            scale = torch.amax(tensor.abs()) / (ck.float_utils.F8_E4M3_MAX * ck.float_utils.F4_E2M1_MAX)

        if not isinstance(scale, torch.Tensor):
            scale = torch.tensor(scale)
        scale = scale.to(device=tensor.device, dtype=torch.float32)

        padded_shape = cls.get_padded_shape(orig_shape)
        needs_padding = padded_shape != orig_shape

        if stochastic_rounding > 0:
            qdata, block_scale = comfy.float.stochastic_round_quantize_nvfp4_by_block(tensor, scale, pad_16x=needs_padding, seed=stochastic_rounding)
        else:
            qdata, block_scale = ck.quantize_nvfp4(tensor, scale, pad_16x=needs_padding)

        params = cls.Params(
            scale=scale,
            orig_dtype=orig_dtype,
            orig_shape=orig_shape,
            block_scale=block_scale,
        )
        return qdata, params


class TensorCoreFP8E4M3Layout(_TensorCoreFP8LayoutBase):
    FP8_DTYPE = torch.float8_e4m3fn


class TensorCoreFP8E5M2Layout(_TensorCoreFP8LayoutBase):
    FP8_DTYPE = torch.float8_e5m2


class HPUFP8E4M3Layout(TensorCoreFP8E4M3Layout):
    @classmethod
    def quantize(cls, tensor, scale=None, stochastic_rounding=0, inplace_ops=False):
        # Gaudi2 E4M3 has a finite range of 240. Keep saved weights portable.
        if scale is None or isinstance(scale, str):
            scale = tensor.abs().amax().float().clamp_min(1e-12) / 224.0
        return super().quantize(tensor, scale, stochastic_rounding, inplace_ops)

    @classmethod
    def dequantize(cls, qdata, params):
        return qdata.to(params.orig_dtype) * params.scale.to(params.orig_dtype)


def hpu_fp8_linear(input, weight, weight_scale, bias=None, input_scale=None):
    flat = input.reshape(-1, input.shape[-1])
    if input_scale is None:
        input_scale = flat.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
    quantized = torch.ops.hpu.cast_to_fp8_v2(flat, input_scale.reciprocal(), False, False, torch.float8_e4m3fn)[0]
    output = torch.ops.hpu.fp8_gemm_v2(quantized, False, weight, True, None, input.dtype,
                                    input_scale, weight_scale, bias, False)
    return output.reshape(*input.shape[:-1], weight.shape[0])


# Backward compatibility alias - default to E4M3
TensorCoreFP8Layout = TensorCoreFP8E4M3Layout
TensorWiseINT8Layout = _CKTensorWiseINT8Layout
TensorCoreConvRotW4A4Layout = _CKTensorCoreConvRotW4A4Layout
AsymW4A8Int8Layout = _CKAsymW4A8Int8Layout

# ==============================================================================
# Registry
# ==============================================================================

register_layout_class("TensorCoreFP8Layout", TensorCoreFP8Layout)
register_layout_class("TensorCoreFP8E4M3Layout", TensorCoreFP8E4M3Layout)
register_layout_class("TensorCoreFP8E5M2Layout", TensorCoreFP8E5M2Layout)
register_layout_class("HPUFP8E4M3Layout", HPUFP8E4M3Layout)
register_layout_class("TensorCoreNVFP4Layout", TensorCoreNVFP4Layout)
register_layout_class("TensorWiseINT8Layout", _CKTensorWiseINT8Layout)
register_layout_class("TensorCoreConvRotW4A4Layout", _CKTensorCoreConvRotW4A4Layout)
if _CK_MXFP8_AVAILABLE:
    register_layout_class("TensorCoreMXFP8Layout", TensorCoreMXFP8Layout)
register_layout_class("AsymW4A8Int8Layout", _CKAsymW4A8Int8Layout)

QUANT_ALGOS = {
    "float8_e4m3fn": {
        "storage_t": torch.float8_e4m3fn,
        "parameters": {"weight_scale", "input_scale"},
        "comfy_tensor_layout": "TensorCoreFP8E4M3Layout",
    },
    "float8_e5m2": {
        "storage_t": torch.float8_e5m2,
        "parameters": {"weight_scale", "input_scale"},
        "comfy_tensor_layout": "TensorCoreFP8E5M2Layout",
    },
    "nvfp4": {
        "storage_t": torch.uint8,
        "parameters": {"weight_scale", "weight_scale_2", "input_scale", "pre_quant_scale"},
        "comfy_tensor_layout": "TensorCoreNVFP4Layout",
        "group_size": 16,
    },
}

if _CK_MXFP8_AVAILABLE:
    QUANT_ALGOS["mxfp8"] = {
        "storage_t": torch.float8_e4m3fn,
        "parameters": {"weight_scale", "input_scale"},
        "comfy_tensor_layout": "TensorCoreMXFP8Layout",
        "group_size": 32,
    }

QUANT_ALGOS["int8_tensorwise"] = {
    "storage_t": torch.int8,
    "parameters": {"weight_scale"},
    "comfy_tensor_layout": "TensorWiseINT8Layout",
    "quantize_input": False,
}

QUANT_ALGOS["convrot_w4a4"] = {
    "storage_t": torch.int8,
    "parameters": {"weight_scale"},
    "comfy_tensor_layout": "TensorCoreConvRotW4A4Layout",
    "quantize_input": False,
}

QUANT_ALGOS["asym_w4a8_int8"] = {
    "storage_t": torch.int8,
    "parameters": {"weight_scale"},
    "comfy_tensor_layout": "AsymW4A8Int8Layout",
    "quantize_input": False,
}

# Same layout class and kernels, 6-bit uniform codes: weight is int8 [N, 3K/4], no codebook.
QUANT_ALGOS["w6a8_int8"] = {
    "storage_t": torch.int8,
    "parameters": {"weight_scale"},
    "comfy_tensor_layout": "AsymW4A8Int8Layout",
    "quantize_input": False,
}
# 3-bit (8-entry codebook, 3K/8-byte rows) and 5-bit (uniform, 5K/8-byte rows) widths of the same layout
for _fmt in ("w3a8_int8", "w5a8_int8"):
    QUANT_ALGOS[_fmt] = dict(QUANT_ALGOS["w6a8_int8"])


# ==============================================================================
# Re-exports for backward compatibility
# ==============================================================================

__all__ = [
    "QuantizedTensor",
    "QuantizedLayout",
    "TensorCoreFP8Layout",
    "TensorCoreFP8E4M3Layout",
    "TensorCoreFP8E5M2Layout",
    "TensorCoreNVFP4Layout",
    "TensorCoreConvRotW4A4Layout",
    "TensorWiseINT8Layout",
    "AsymW4A8Int8Layout",
    "QUANT_ALGOS",
    "register_layout_op",
]
