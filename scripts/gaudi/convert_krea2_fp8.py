"""Convert Krea2 DiT checkpoints (BF16/FP16/FP32, raw FP8, INT8, INT8 ConvRot) to Gaudi2-safe FP8.

Block and txtfusion Linears (excluding txtfusion.projector) are converted to E4M3FN with
values kept within Gaudi2's safe range (<= 224.0):
  - Raw unscaled E4M3FN weights use exact lossless power-of-two scaling to eliminate subnormals.
  - Plain scalar-scale INT8 weights use a direct INT8 -> E4M3FN LUT preserving the source scale.
  - ConvRot INT8 and per-row INT8 weights are dequantized (and inverse Hadamard rotated) in FP32
    before E4M3FN quantization (range 224.0).
  - Floating-point weights are quantized in FP32 (range 224.0).
  - Already-scaled E4M3FN weights exceeding 240.0 are safely halved and full_precision_matrix_mult
    flags are normalized into clean ComfyUI _quantization_metadata.
Non-block quantized INT8 layers are stored in BF16. Raw non-linear FP8 tensors are cast to BF16.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from comfy import quant_ops


def _is_krea2_fp8_target_layer(rel_prefix: str, *, quantize_txtfusion: bool = True) -> bool:
    if rel_prefix.startswith("blocks."):
        return True
    if quantize_txtfusion and rel_prefix.startswith("txtfusion.") and rel_prefix != "txtfusion.projector" and not rel_prefix.endswith(".projector"):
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


def _read_quant_configs(handle, metadata: dict, source_keys: list[str], prefix: str) -> tuple[dict[str, dict], set[str]]:
    configs: dict[str, dict] = {}
    removed: set[str] = set()
    if "_quantization_metadata" in metadata:
        qm = json.loads(metadata["_quantization_metadata"])
        for layer_key, conf in qm.get("layers", {}).items():
            full_key = layer_key if layer_key.startswith(prefix) else f"{prefix}{layer_key}"
            configs[full_key] = dict(conf)
    for key in source_keys:
        if not key.endswith(".comfy_quant"):
            continue
        layer_key = key[:-len(".comfy_quant")]
        conf = json.loads(handle.get_tensor(key).numpy().tobytes().decode("utf-8"))
        configs[layer_key] = conf
        removed.add(key)
    for lk in configs:
        removed.add(f"{lk}.weight_scale")
    return configs, removed


def _quantize_float_to_fp8(value: torch.Tensor, work_device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        wf = value.to(device=work_device, dtype=torch.float32)
        if not wf.isfinite().all():
            raise ValueError("Nonfinite source weight encountered during FP8 quantization")
        scale = wf.abs().amax().clamp_min(1e-12) / 224.0
        q_fp8 = (wf / scale).to(torch.float8_e4m3fn)
        return q_fp8.to(device="cpu").contiguous(), scale.to(device="cpu", dtype=torch.float32).reshape(())


def _dequantize_int8_fp32(
    weight_i8: torch.Tensor,
    scale: torch.Tensor | None,
    convrot: bool,
    group_size: int,
    work_device: torch.device,
    h_cache: dict,
) -> torch.Tensor:
    wf = weight_i8.to(device=work_device).float()
    if scale is not None:
        wf = wf * scale.to(device=work_device, dtype=torch.float32)
    if convrot:
        out_f, in_f = wf.shape
        if (in_f % group_size) != 0:
            raise ValueError(f"in_features {in_f} not divisible by convrot_groupsize {group_size}")
        key = (group_size, work_device)
        h_t = h_cache.get(key)
        if h_t is None:
            h_t = _build_convrot_hadamard_t(group_size, work_device)
            h_cache[key] = h_t
        wf = torch.matmul(wf.reshape(out_f, in_f // group_size, group_size), h_t).reshape(out_f, in_f)
    if not wf.isfinite().all():
        raise ValueError("Nonfinite value produced while dequantizing INT8 weight")
    return wf


def convert(source, destination, *, device: str = "cpu", quantize_txtfusion: bool = True) -> dict:
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)

    work_device = torch.device(device)
    if work_device.type == "hpu" and not (hasattr(torch, "hpu") and torch.hpu.is_available()):
        raise RuntimeError("HPU requested via --device hpu but torch.hpu is not available")

    output: dict[str, torch.Tensor] = {}
    layers: dict[str, dict] = {}
    h_cache: dict = {}
    stats = {"fp8_from_float": 0, "fp8_from_raw_fp8": 0, "fp8_rescaled": 0, "fp8_from_int8_direct": 0, "fp8_from_int8_fp32": 0, "bf16_from_int8": 0, "bf16_from_raw_fp8": 0}
    started = time.monotonic()
    source_conversion = ""

    try:
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            source_keys = list(handle.keys())
            key_set = set(source_keys)
            prefix = "model.diffusion_model." if "model.diffusion_model.blocks.0.attn.wq.weight" in key_set else ""
            if f"{prefix}blocks.0.attn.wq.weight" not in key_set:
                raise ValueError("Expected a Krea2 ComfyUI checkpoint (missing blocks.0.attn.wq.weight)")

            configs, removed = _read_quant_configs(handle, metadata, source_keys, prefix)
            source_conversion = metadata.get("conversion", "")
            raw_unscaled_fp8 = not configs and handle.get_slice(f"{prefix}blocks.0.attn.wq.weight").get_dtype() == "F8_E4M3"

            for key in source_keys:
                if key in removed:
                    continue
                value = handle.get_tensor(key)
                if not key.startswith(prefix) or not key.endswith(".weight"):
                    if raw_unscaled_fp8 and value.dtype == torch.float8_e4m3fn:
                        output[key] = value.to(torch.bfloat16).contiguous()
                        stats["bf16_from_raw_fp8"] += 1
                    else:
                        output[key] = value.contiguous()
                    continue

                layer_key = key[:-len(".weight")]
                rel_layer = layer_key[len(prefix):]
                target_fp8 = value.ndim == 2 and _is_krea2_fp8_target_layer(rel_layer, quantize_txtfusion=quantize_txtfusion)
                conf = configs.get(layer_key)

                if conf is not None:
                    fmt = conf.get("format")
                    if fmt == "float8_e4m3fn":
                        scale = handle.get_tensor(f"{layer_key}.weight_scale").float() if f"{layer_key}.weight_scale" in key_set else torch.ones((), dtype=torch.float32)
                        if scale.ndim > 0 and scale.numel() == 1:
                            scale = scale.reshape(())
                        q_out, sc_out = quant_ops.hpu_rescale_e4m3_weight_for_gaudi2(value, scale)
                        output[key] = q_out.contiguous()
                        output[f"{layer_key}.weight_scale"] = sc_out.reshape(()).contiguous()
                        layers[rel_layer] = {"format": "float8_e4m3fn"}
                        stats["fp8_rescaled"] += 1
                    elif fmt == "int8_tensorwise":
                        scale = handle.get_tensor(f"{layer_key}.weight_scale").float() if f"{layer_key}.weight_scale" in key_set else None
                        params_conf = conf.get("params", {}) if isinstance(conf.get("params"), dict) else {}
                        convrot = bool(conf.get("convrot", params_conf.get("convrot", False)))
                        group_size = int(conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256)))
                        if target_fp8 and not convrot and (scale is None or scale.numel() == 1):
                            q_out = quant_ops.hpu_int8_to_e4m3_direct(value)
                            sc_out = torch.ones((), dtype=torch.float32) if scale is None else scale.reshape(())
                            output[key] = q_out.contiguous()
                            output[f"{layer_key}.weight_scale"] = sc_out.contiguous()
                            layers[rel_layer] = {"format": "float8_e4m3fn"}
                            stats["fp8_from_int8_direct"] += 1
                        else:
                            with torch.no_grad():
                                wf = _dequantize_int8_fp32(value, scale, convrot, group_size, work_device, h_cache)
                                if target_fp8:
                                    sc_out = wf.abs().amax().clamp_min(1e-12) / 224.0
                                    q_out = (wf / sc_out).to(torch.float8_e4m3fn)
                                    output[key] = q_out.to(device="cpu").contiguous()
                                    output[f"{layer_key}.weight_scale"] = sc_out.to(device="cpu", dtype=torch.float32).reshape(())
                                    layers[rel_layer] = {"format": "float8_e4m3fn"}
                                    stats["fp8_from_int8_fp32"] += 1
                                else:
                                    output[key] = wf.to(device="cpu", dtype=torch.bfloat16).contiguous()
                                    stats["bf16_from_int8"] += 1
                                del wf
                    else:
                        raise ValueError(f"Unsupported quantization format for {layer_key}: {conf}")
                elif value.dtype == torch.float8_e4m3fn:
                    if target_fp8:
                        q_out, sc_out = quant_ops.hpu_e4m3_pow2_scale_for_gaudi2(value)
                        output[key] = q_out.contiguous()
                        output[f"{layer_key}.weight_scale"] = sc_out.reshape(()).contiguous()
                        layers[rel_layer] = {"format": "float8_e4m3fn"}
                        stats["fp8_from_raw_fp8"] += 1
                    else:
                        output[key] = value.to(torch.bfloat16).contiguous()
                        stats["bf16_from_raw_fp8"] += 1
                elif target_fp8 and value.dtype in (torch.float32, torch.bfloat16, torch.float16):
                    q_out, sc_out = _quantize_float_to_fp8(value, work_device)
                    output[key] = q_out
                    output[f"{layer_key}.weight_scale"] = sc_out
                    layers[rel_layer] = {"format": "float8_e4m3fn"}
                    stats["fp8_from_float"] += 1
                else:
                    output[key] = value.contiguous()

            if prefix:
                output = {
                    (k[len(prefix):] if k.startswith(prefix) else k): v
                    for k, v in output.items()
                }
    finally:
        h_cache.clear()
        if work_device.type == "hpu":
            torch.hpu.synchronize()

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.part-{os.getpid()}")
    out_metadata = {
        "format": "pt",
        "source": source.name,
        "source_conversion": source_conversion,
        "conversion": "krea2_linear_e4m3_range224_gaudi2",
        "_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers}),
    }
    try:
        save_file(output, str(temporary), metadata=out_metadata)
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "source": str(source),
        "destination": str(destination),
        "converted_fp8_layers": len(layers),
        "stats": stats,
        "bytes": destination.stat().st_size,
        "seconds": round(time.monotonic() - started, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", choices=("cpu", "hpu"), default="cpu")
    parser.add_argument("--no-quantize-txtfusion", action="store_true", help="Keep floating-point txtfusion Linears unquantized")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(16)
    print(json.dumps(convert(args.source, args.destination, device=args.device, quantize_txtfusion=not args.no_quantize_txtfusion), indent=2))
