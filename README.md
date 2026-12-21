<div align="center">

# ComfyUI

**The most powerful and modular AI engine for content creation.**

[![Website](https://img.shields.io/badge/comfy.org-4285F4?style=flat)](https://www.comfy.org/)
[![Discord](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Finvites%2Fcomfyorg%3Fwith_counts%3Dtrue&query=%24.approximate_member_count&logo=discord&logoColor=white&label=Discord&color=green&suffix=%20total)](https://discord.com/invite/comfyorg)
[![Twitter](https://img.shields.io/twitter/follow/ComfyUI)](https://x.com/ComfyUI)
<br>
[![Release](https://img.shields.io/github/v/release/Comfy-Org/ComfyUI?style=flat&sort=semver)](https://docs.comfy.org/changelog)
[![Downloads](https://img.shields.io/github/downloads/Comfy-Org/ComfyUI/total?style=flat)](https://github.com/Comfy-Org/ComfyUI/releases)

<img width="1024" height="720" alt="ComfyDefaultWorkflow" src="https://github.com/user-attachments/assets/59232d56-277e-4144-9a77-9fc972925874" />

</div>

ComfyUI is the AI creation engine for visual professionals who demand control over every model, every parameter, and every output. Its powerful and modular node graph interface empowers creatives to generate images, videos, 3D models, audio, and more...

- ComfyUI natively supports the latest open-source state of the art models.
- It is by far the most optimized inference engine for diffusion models in the world with a focus on local consumer hardware.
- Can run even the biggest open source models on as low as 4GB vram + 8GB ram relatively quickly (saturating your GPU compute) using our state of the art asynchronous weight streaming technology.
- [Partner nodes](https://docs.comfy.org/tutorials/partner-nodes/overview#partner-nodes) provide access to the best closed source models such as Nano Banana, Seedance, Hunyuan3D, etc.
- It is available on Windows, Linux, and macOS, locally with our [desktop application](https://www.comfy.org/download), our [portable install](docs/installation.md#windows-portable) or on our [cloud](https://www.comfy.org/cloud).
- The most sophisticated workflows can be exposed through a simple UI thanks to App Mode.
- It integrates seamlessly into production pipelines with our API endpoints.

## Intel Gaudi2 (HPU) Support

This repository extends ComfyUI with native **Intel Gaudi2 HPU** support (validated on single-card Gaudi2 HL-225, Habana Gaudi Software 1.24.2, and Habana PyTorch in eager mode `PT_HPU_LAZY_MODE=0`).

### 1. Driver & Host Environment Setup

Before initializing ComfyUI, make sure the Gaudi2 driver, firmware, Synapse runtime, and Habana PyTorch base environment are installed and `hl-smi` reports the HPU as operational.

- **Non-OEM / Single-Card Hosts (Recommended):** For non-OEM server environments (such as a single Gaudi2 OAM card on a PCIe adapter), we recommend using [gaudi2-single-card-driver](https://github.com/klzsysy/gaudi2-single-card-driver) to initialize the host environment, configure `iommu=pt`, install the patched Gaudi2 DKMS driver, and set up the Habana PyTorch venv under `/opt/gaudi-install/venv-*`.
- **OEM Gaudi2 Servers:** Use Intel's standard Gaudi Software installer and pass your Habana PyTorch venv path via `--base-venv` or `GAUDI_BASE_VENV` if it is not under `/opt/gaudi-install/venv-*`.

### 2. Verified & Optimized Models on Gaudi2

While other standard ComfyUI models that rely on generic PyTorch/BF16 operators may also run on HPU, the following models and workflows have been verified end-to-end and optimized specifically for single-card Gaudi2:

| Model / Family | Verified Precisions & Components | Key Gaudi2 Optimizations |
| :--- | :--- | :--- |
| **Qwen-Image-2.1 Turbo** | DiT: BF16 & native FP8 (`float8_e4m3fn`)<br>CLIP: Qwen3-VL 8B (BF16 / INT8 ConvRot / native FP8)<br>VAE: Qwen Image 2.1 VAE (BF16)<br>Prompt Enhancer: Qwen3.5 9B (BF16 / FP8 / FP8 + MTP) | Pure-BF16 in-place RMW SRAM expmax attention (`comfy_qwen_expmax_bf16`, 0 B VLM / 256 B workspace) with zero-copy multi-block K Flash-RMW (`K_blk <= 10240`) and 3-stage compiled block fusion across 2MP–5MP+; FP8 RMW SRAM attention & fused projections; HPU-safe VAE residual path; modular HPU MTP compilation and 13 custom Qwen3.5 TPC-C kernels with on-device batched speculative decoding |
| **MOSS-Image** | **MOSS Image SFT** (BF16 DiT) & **Moody-Moss-Mix** (native FP8 DiT)<br>Text Encoder / `TextGenerate`: Qwen3.5 9B (BF16 / INT8 ConvRot / native FP8, with MTP)<br>VAE: Flux2 VAE | 6 custom Gaudi2 MOSS FP8 TPC-C fused kernels (`comfy_moss_expmax_fp8` 16 KiB VLM double-row RMW SRAM attention, `moss_qkv_prep`, `moss_situ_quant`, `moss_res_adaln_quant`, `moss_hnd_scale_quant`, `moss_hnd_scale_sum_quant`), 0-graph-break FP8 block pipeline, native HPU FP8 Linear, `synEvent`-tracked RMW async lifetime, and compiled GDN/KV decoding |
| **Krea 2** | DiT: **Krea2 FP8** (`float8_e4m3fn`, scaled & unscaled; automatic HPU FP8 promotion for INT8 / INT8 ConvRot checkpoints)<br>CLIP: Qwen3-VL 4B FP8<br>VAE: Qwen Image VAE | C/OpenMP E4M3FN rescaling, lossless power-of-2 unscaled FP8 promotion, direct INT8→E4M3 LUT & load-time ConvRot INT8→FP8 transcoding; cached LUT decoding; native HPU FP8 Linear with safe `float_mm` promotion; cached Pairwise RoPE & `preprocess_text`; 0-graph-break compiled DiT blocks; native 4:1 GQA multi-block K RMW FP8 SRAM attention (`comfy_qwen_expmax_fp8`) with automatic outlier-block SDPA routing; 4 custom Krea2 TPC-C kernels (`krea2_res_adaln_quant`, `krea2_gqa_qk_rope_fp8`, `krea2_gqa_v_quant_fp8`, `krea2_hnd_gate_quant_fp8`) with cross-block residual chaining |
| **Qwen3.5 9B & Qwen3-VL Text Generation** | BF16, INT8 ConvRot, and native FP8 E4M3 (with optional MTP speculative decoding) | Compiled GDN prefill/decode, dynamic KV capacity reuse, HPU-safe sampling & boolean penalty masks, and 13 custom TPC-C kernels for FP8 MTP decoding |

Optional portable conversion tools for creating Gaudi2-safe native FP8 checkpoints are included under `scripts/gaudi/`:

```bash
# Convert Krea2 DiT (BF16 / raw FP8 / INT8 / INT8 ConvRot) to portable Gaudi2-safe FP8 E4M3
.venv/bin/python -m scripts.gaudi.convert_krea2_fp8 <src_krea2.safetensors> <dst_krea2_fp8.safetensors>

# Convert Qwen-Image-2.1 BF16 DiT to Gaudi2-safe FP8 E4M3
.venv/bin/python -m scripts.gaudi.convert_qwen21_fp8 <src_bf16.safetensors> <dst_fp8.safetensors>

# Convert Qwen3.5 9B (BF16 or INT8 ConvRot) to Gaudi2-safe FP8 E4M3 (optionally attaching/quantizing MTP)
.venv/bin/python -m scripts.gaudi.convert_qwen35_fp8 --from-int8-convrot \
  --attach-mtp <mtp_donor.safetensors> --quantize-mtp \
  <src_pe.safetensors> <dst_pe_mtp_fp8.safetensors>
```

### 3. Initializing and Starting ComfyUI on Gaudi2

Environment initialization and server startup are separated into dedicated root scripts:

#### Initialize the Environment (first-time setup or after pulling kernel/dependency updates)

```bash
git clone https://github.com/klzsysy/ComfyUI-Gaudi.git
cd ComfyUI-Gaudi

# Automatically discovers /opt/gaudi-install/venv-*, creates .venv linked via gaudi-base.pth,
# installs ComfyUI Python dependencies (including ComfyUI-Manager) without shadowing vendor Habana PyTorch,
# and compiles the 33-kernel Gaudi2 TPC-C library into build/hpu/.
./init-hpu.sh
```

Useful `./init-hpu.sh` options:
- `--base-venv PATH` (or `GAUDI_BASE_VENV=PATH`): explicitly specify the Habana PyTorch base venv.
- `--skip-deps`: skip `pip` installs (useful when only rebuilding TPC-C kernels).
- `--rebuild-tpc`: force rebuild of `build/hpu/*.so`.
- `--skip-tpc`: skip compiling the optional Qwen3.5 TPC-C kernels.
- `--recreate-venv`: recreate `.venv` from scratch.

Optional smoke check before starting the server:

```bash
PT_HPU_LAZY_MODE=0 GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so \
  .venv/bin/python -m scripts.gaudi.smoke
```

#### Start and Stop ComfyUI

- **Managed background service (default `127.0.0.1:8189`):**

  ```bash
  ./start-hpu.sh      # starts ComfyUI in the background and waits until /system_stats is ready
  tail -f logs/hpu.log
  ./stop-hpu.sh       # gracefully stops the running HPU server
  ```

  To customize the bind address or port, create a `.gaudi.env` file in the repository root:

  ```bash
  COMFYUI_LISTEN=0.0.0.0
  COMFYUI_PORT=8189
  ```

- **Foreground launch (pass custom `main.py` flags directly):**

  ```bash
  bash scripts/gaudi/start.sh --listen 0.0.0.0 --port 8189
  ```

  `scripts/gaudi/start.sh` always runs `.venv/bin/python main.py` with `PT_HPU_LAZY_MODE=0`, appends `build/hpu/libcomfy_qwen35_tpc.so` to `GC_KERNEL_PATH`, exports `UV_CONFIG_FILE` (`uv.toml`) to protect vendor Habana PyTorch during ComfyUI-Manager package installs, and passes the HPU-compatible ComfyUI flags (`--disable-dynamic-vram --disable-pinned-memory --disable-async-offload --disable-xformers --use-pytorch-cross-attention --enable-manager`). Set `COMFY_HPU_DISABLE_QWEN35_TPC=1` to explicitly fall back to PyTorch kernels.

### 4. Docker Compose Quick Start

The container image is based on `intel/gaudi-pytorch-installer:1.24.2-481-ptfork-2.13.0-ubuntu24.04` (Python 3.12, Habana PyTorch `2.13.0a0`) and precompiles all **33 Gaudi2 TPC-C kernels** into `/workspace/ComfyUI-Gaudi/build/hpu/`. Default tags follow the ComfyUI baseline version: `docker.io/klzsysy/comfyui-gaudi:v0.49.0`, `:v0.49.0-gaudi2-1.24.2`, and `:latest`.

[`docker-compose.yml`](docker-compose.yml) passes `/dev/accel` and `/dev/infiniband` directly (no `habana-container-runtime` required), shares host `/dev/shm` (`ipc: host`) so host `hl-smi` reports real active HBM usage instead of the 100% kernel pool reservation, and runs as a non-root user (`COMFYUI_UID`/`COMFYUI_GID`, default `1000:1000`) so `/dev/shm/mem_usage_accel*`, `output/`, and `user/` stay non-root owned (avoiding `fs.protected_regular>=1` permission errors).

#### Start with Docker Compose

```bash
MODELS_DIR=/path/to/models docker compose up -d
docker compose ps
docker compose logs -f comfyui-gaudi
```

Create a local `.env` file (gitignored) beside `docker-compose.yml` to persist overrides (shell env vars take precedence):

```dotenv
COMFYUI_GAUDI_IMAGE=docker.io/klzsysy/comfyui-gaudi:v0.49.0
MODELS_DIR=/path/to/models
OUTPUT_DIR=./output
INPUT_DIR=./input
USER_DIR=./user
CUSTOM_NODES_DIR=./custom_nodes
COMFYUI_LISTEN=0.0.0.0
COMFYUI_PORT=8189
COMFYUI_UID=1000
COMFYUI_GID=1000
# Optional: pin a single card by module_id on multi-card hosts
# HABANA_VISIBLE_MODULES=7
# Optional: install custom_nodes/*/requirements.txt into the persistent thin venv (excludes torch*)
# COMFYUI_INSTALL_CUSTOM_NODE_REQS=1
# IPC_MODE=host
```

When `COMFYUI_PERSIST_VENV=1` (default), the entrypoint creates a thin `--system-site-packages` venv under `${CACHE_DIR:-~/.cache/comfyui-gaudi}/venv` so ComfyUI-Manager and optional custom-node installs persist across container recreations while keeping the vendor Habana PyTorch and precompiled TPC-C kernels intact (`UV_CONFIG_FILE=uv.toml`).

#### Build, Verify, and Push from Source (`Makefile`)

```bash
make build                                          # builds :v0.49.0, :v0.49.0-gaudi2-1.24.2, and :latest
make verify                                         # offline check of scripts, imports, version, and 33 TPC kernels
make push-staging STAGING_IMAGE=my.registry/repo    # optional internal staging push (or set in .make.env)
make push-public                                    # push verified tags to Docker Hub
```

---

## Features

- A visual node graph for building and reusing image, video, audio, 3D, and text workflows without code.
- Broad native model support. This is a representative list; browse the [workflow library](https://comfy.org/workflows/) for maintained, ready-to-run templates.
  - [Image generation](https://comfy.org/workflows/tag/text-to-image/): Stable Diffusion 1.5, SDXL, SD3.5, Flux.1, Flux.2, Qwen Image, Z-Image, Hunyuan Image 2.1, HiDream, Lumina Image 2.0, Chroma, Anima, LongCat Image, Ideogram 4, Krea 2, MageFlow, Microsoft Lens, PixelDiT, Kandinsky 5, Ernie Image and Moss Image.
  - [Image editing](https://comfy.org/workflows/tag/image-edit/): Flux Kontext, Flux.2 Klein, Qwen Image Edit, HiDream E1.1 and O1, OmniGen2, Boogu, JoyImage Edit, MageFlow Edit, LongCat Image Edit, Fibo 2.0, Flux 3 image klein.
  - [Video generation](https://comfy.org/workflows/tag/video-generation/): Wan 2.1 and 2.2, LTX-Video 2 and 2.3, HunyuanVideo 1.5, Kandinsky 5 Video, CogVideoX, Cosmos Predict2, Bernini-R, SCAIL 2, and Mochi.
  - [Audio and video generation](https://comfy.org/workflows/): MiniMax H3 and LTX-AV.
  - [Audio generation](https://comfy.org/workflows/tag/text-to-audio/): ACE-Step 1.5, Stable Audio 3, MiniMax Music 3 and Yue 2.
  - [3D and vision](https://comfy.org/workflows/): Hunyuan3D 2.1, TripoSplat, SeedVR2, SUPIR, Depth Anything 3, MoGe, SAM 3 and 3.1, RT-DETRv4, and BiRefNet.
  - [Text generation](https://comfy.org/workflows/tag/text-generation/): Gemma 3 and 4, Qwen3, Qwen3.5, and Qwen3-VL, including multimodal inputs.
- Efficient local execution with asynchronous queueing, partial graph re-execution, smart VRAM and RAM management, model offloading, and support for quantized models.
- Reusable subgraphs, workflow templates, [App Mode](https://docs.comfy.org/interface/app-mode), and a [local API](https://docs.comfy.org/development/comfyui-server/api-examples) for integrating workflows into applications.
- Load complete checkpoints or separate diffusion models, VAEs, text encoders, LoRAs, ControlNets, adapters, and upscalers from supported model formats.
- Built-in tools for inpainting, outpainting, reference conditioning, masks and compositing, model merging, upscaling, frame interpolation, segmentation, depth estimation, and media processing.
- Save and load workflows as JSON. You can also drag any image, video, audio, or 3D file made with ComfyUI onto the canvas to get back the full workflow that made it, seeds included.
- Runs fully offline: core does not download anything unless you request it. Use `--offline` to disable the optional paid [Comfy API nodes](https://docs.comfy.org/tutorials/api-nodes/overview) and force all built-in functionality to stay offline, or `--disable-partner-nodes` to only disable the API nodes.
- Extend ComfyUI with custom nodes, installed and updated through [ComfyUI-Manager](docs/installation.md#comfyui-manager).
- Configure additional model locations with [`extra_model_paths.yaml`](extra_model_paths.yaml.example).
- Support for saving and loading high bit depth images and videos: 16 bit PNG images, 32 bit EXR, 10 bit AVIF are supported and more, including HDR.

## Products

| Product | Who it's for |
| --- | --- |
| [Comfy Desktop](https://www.comfy.org/download) | Anyone who wants ComfyUI running locally from a normal installer, on Windows or macOS. The easiest way to start. |
| [Developer Platform](https://www.comfy.org/platform) | Developers who want to take Comfy to production. Deploy a workflow as an API endpoint that scales, or call thousands of models through one API. |
| [Comfy Cloud](https://www.comfy.org/cloud) | Running Comfy without local hardware. Good for experimentation and lightweight workflows. |
| [Comfy Agent](https://www.comfy.org/agent) | Describing what you want inside ComfyUI and having it plan, build and run the workflow, editing the canvas alongside you. |
| [Comfy MCP](https://www.comfy.org/mcp) | Driving ComfyUI from an MCP client, local or cloud: generate media, search models, nodes and templates, and run real workflows. |
| [Comfy CLI](https://www.comfy.org/cli) | Driving the whole engine from a terminal. Built for CI jobs, scripting, and piping outputs somewhere else. |
| [Comfy Enterprise](https://www.comfy.org/enterprise) | Organizations standardizing ComfyUI across teams: one approved reproducible build everywhere, dedicated GPU capacity and SLAs, commercial licensing and security review. |

## Installing

### [Comfy Desktop](https://www.comfy.org/download) is the recommended way to install ComfyUI

It is the easiest and best way to get started, on Windows and macOS.

Other paths:

- **[Windows Portable](docs/installation.md#windows-portable)** for a self-contained build you can unzip and run.
- **[Comfy Cloud](https://www.comfy.org/cloud)** if you would rather not run it locally at all.
- **[comfy-cli](https://www.comfy.org/cli)** if you prefer a CLI: `pip install comfy-cli && comfy install`.
- **[Developer Platform](https://www.comfy.org/platform)** if you are deploying a workflow as a production API endpoint rather than running the app yourself.
- **Manual install**, below, when you need control over your Python and Torch versions.

### Manual install

First you need a python environment with a working pytorch, you can find instructions for that in the [docs/installation.md](docs/installation.md).

```bash
git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI
pip install -r requirements.txt
python main.py
```

Python 3.12 to 3.14 are recommended. Python 3.15 works but there may be dependency and custom nodes issues. torch 2.7 is minimally supported and cu130 or above is required on Nvidia 20 series and above; if your pytorch is more than 6 months old, please update it.

Put your checkpoints in `models/checkpoints` and your VAE in `models/vae`.

**[docs/installation.md](docs/installation.md) has the full detail:** PyTorch commands
for NVIDIA, AMD ROCm on Linux and Windows, Intel Arc, Apple Silicon, Huawei Ascend NPU,
Cambricon MLU and Iluvatar Corex, plus ComfyUI-Manager setup, portable builds, previews
and TLS.

## Troubleshooting

Here are the most common things you can do to fix ComfyUI performance and other issues:

* Nvidia: Make sure you are on pytorch cu130 or higher.
* Remove all GGUF related nodes and models and delete them completely from your system. Use ComfyUI native formats like convrot int8 or w6a8 instead, they will be more than 2x faster.
* Try the --disable-all-custom-nodes to disable all your custom nodes. Temporarily renaming the custom_nodes directory also works.
* Remove all command line flags from ComfyUI. All of the command line flags that people claim improve performance do the opposite.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to ask questions, report issues, open pull
requests, and how releases are cut across core, Desktop and the frontend.

## Community

Ask questions in [#help or #feedback on Discord](https://comfy.org/discord).

_psst, we're hiring:_ [comfy.org/careers](https://www.comfy.org/careers)

## References

| Resource | Link |
| --- | --- |
| Documentation | https://docs.comfy.org |
| Installing (this repo) | [docs/installation.md](docs/installation.md) |
| Keyboard shortcuts | https://docs.comfy.org/interface/shortcuts |
| Launch / startup flags | https://docs.comfy.org/development/comfyui-server/startup-flags |
| Changelog | https://docs.comfy.org/changelog |
| Workflow templates | https://comfy.org/workflows |
| Older example workflows | https://comfyanonymous.github.io/ComfyUI_examples/ |
| Built-in node reference | https://docs.comfy.org/built-in-nodes/overview |
| Writing custom nodes | https://docs.comfy.org/custom-nodes/overview |
| Prompt syntax: weighting, `{wildcards}`, `embedding:`, `//` comments | https://docs.comfy.org/built-in-nodes/ClipTextEncode |
| Recovering a workflow from generated media | https://docs.comfy.org/development/api-development/workflow-metadata |
| Troubleshooting | https://docs.comfy.org/troubleshooting/overview |
| Which GPU should I buy? | https://github.com/Comfy-Org/ComfyUI/wiki/Which-GPU-should-I-buy-for-ComfyUI |
| Blog | https://blog.comfy.org |
| Discord | https://comfy.org/discord |
| Frontend repository | https://github.com/Comfy-Org/ComfyUI_frontend |
