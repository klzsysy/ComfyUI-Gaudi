#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$(pwd -P)"

export PT_HPU_LAZY_MODE="${PT_HPU_LAZY_MODE:-0}"
export GC_KERNEL_PATH="${GC_KERNEL_PATH:-/usr/lib/habanalabs/libtpc_kernels.so}"
export UV_CONFIG_FILE="${UV_CONFIG_FILE:-$root/uv.toml}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

# Ensure HOME and tool caches are writable when running as a non-root UID.
if mkdir -p /cache/comfyui-gaudi 2>/dev/null && [[ -w /cache/comfyui-gaudi ]]; then
    cache_root="/cache/comfyui-gaudi"
else
    cache_root="/tmp/comfyui-gaudi"
    mkdir -p "$cache_root"
fi
if [[ -z "${HOME:-}" || "${HOME}" == "/" || ! -d "${HOME}" || ! -w "${HOME}" ]]; then
    export HOME="$cache_root/home"
fi
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$cache_root/cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$cache_root/uv-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$cache_root/mpl}"
export HF_HOME="${HF_HOME:-/cache/huggingface}"
export HABANA_LOGS="${cache_root}/habana_logs/"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$UV_CACHE_DIR" "$MPLCONFIGDIR" "$HABANA_LOGS"

if [[ "${COMFY_HPU_DISABLE_QWEN35_TPC:-0}" != "1" ]]; then
    qwen35_tpc_library="$root/build/hpu/libcomfy_qwen35_tpc.so"
    qwen35_tpc_bridge="$root/build/hpu/comfy_qwen35_tpc_bridge.so"
    if [[ ! -f "$qwen35_tpc_library" || ! -f "$qwen35_tpc_bridge" ]]; then
        echo "Missing Gaudi2 TPC kernels in $root/build/hpu (or set COMFY_HPU_DISABLE_QWEN35_TPC=1 to disable)." >&2
        exit 1
    fi
    if [[ ":$GC_KERNEL_PATH:" != *":$qwen35_tpc_library:"* ]]; then
        export GC_KERNEL_PATH="$GC_KERNEL_PATH:$qwen35_tpc_library"
    fi
fi

base_python="$(command -v python3)"
base_python_real="$(realpath "$base_python")"
PYTHON_BIN="$base_python"

if [[ "${COMFYUI_PERSIST_VENV:-1}" == "1" ]]; then
    venv_dir="${COMFYUI_VENV_DIR:-/cache/comfyui-gaudi/venv}"
    venv_parent="$(dirname "$venv_dir")"
    if mkdir -p "$venv_parent" 2>/dev/null && [[ -w "$venv_parent" ]]; then
        need_create=0
        if [[ ! -x "$venv_dir/bin/python3" || ! -f "$venv_dir/pyvenv.cfg" ]] || \
           ! grep -qx 'include-system-site-packages = true' "$venv_dir/pyvenv.cfg" 2>/dev/null; then
            rm -rf "$venv_dir"
            need_create=1
        else
            venv_python_real="$(realpath "$venv_dir/bin/python3" 2>/dev/null || true)"
            if [[ "$venv_python_real" != "$base_python_real" ]]; then
                echo "[entrypoint] Recreating persistent venv ($venv_dir): base Python changed ($venv_python_real -> $base_python_real)"
                rm -rf "$venv_dir"
                need_create=1
            fi
        fi
        if (( need_create )); then
            echo "[entrypoint] Creating persistent thin venv at $venv_dir (--system-site-packages --without-pip)..."
            if ! "$base_python" -m venv --system-site-packages --without-pip "$venv_dir"; then
                rm -rf "$venv_dir"
                echo "[entrypoint] ERROR: Failed to create persistent venv at $venv_dir." >&2
                exit 1
            fi
        fi
        PYTHON_BIN="$venv_dir/bin/python3"
        export VIRTUAL_ENV="$venv_dir"
        export PATH="$venv_dir/bin:$PATH"
        stamp_file="$venv_dir/.custom_nodes_reqs.sha256"
    else
        echo "[entrypoint] WARNING: COMFYUI_VENV_DIR parent ($venv_parent) is not writable; using system Python." >&2
        stamp_file="/tmp/.custom_nodes_reqs.sha256"
    fi
else
    stamp_file="/tmp/.custom_nodes_reqs.sha256"
fi

if [[ "${COMFYUI_INSTALL_CUSTOM_NODE_REQS:-0}" == "1" ]]; then
    mapfile -t req_files < <(find "$root/custom_nodes" -mindepth 2 -maxdepth 2 -type f -name 'requirements.txt' 2>/dev/null | sort)
    if (( ${#req_files[@]} > 0 )); then
        req_hash="$("$PYTHON_BIN" - "$root" "${req_files[@]}" <<'PY'
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
h = hashlib.sha256()
for arg in sys.argv[2:]:
    p = pathlib.Path(arg)
    rel = str(p.relative_to(root))
    h.update(rel.encode("utf-8"))
    h.update(b"\0")
    h.update(p.read_bytes())
    h.update(b"\0")
print(h.hexdigest())
PY
)"
        saved_hash=""
        [[ -f "$stamp_file" ]] && saved_hash="$(cat "$stamp_file" 2>/dev/null || true)"
        if [[ "$req_hash" != "$saved_hash" ]]; then
            echo "[entrypoint] Syncing requirements from ${#req_files[@]} custom node(s)..."
            tmp_reqs="$(mktemp /tmp/custom-node-reqs.XXXXXX.txt)"
            tmp_uv_toml="$(mktemp /tmp/uv-custom-nodes.XXXXXX.toml)"
            "$base_python" - "$tmp_reqs" "$tmp_uv_toml" "${req_files[@]}" <<'PY'
import importlib.metadata as md, json, pathlib, re, sys
base_pkgs = {"torch", "torchvision", "torchaudio", "triton", "xformers"}
for d in md.distributions():
    name = d.metadata.get("Name")
    if name:
        base_pkgs.add(re.sub(r"[-_.]+", "-", name).lower())
pathlib.Path(sys.argv[2]).write_text(
    "exclude-dependencies = " + json.dumps(sorted(base_pkgs)) + "\n",
    encoding="utf-8",
)
out = []
seen = set()
for arg in sys.argv[3:]:
    p = pathlib.Path(arg)
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        pkg = re.split(r"[<>=!~;\[\s@]", line, maxsplit=1)[0].strip().lower()
        pkg = re.sub(r"[-_.]+", "-", pkg)
        if not pkg or pkg in base_pkgs:
            continue
        if line not in seen:
            seen.add(line)
            out.append(line)
pathlib.Path(sys.argv[1]).write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
PY
            if [[ -s "$tmp_reqs" ]]; then
                base_torch_info="$("$base_python" -c 'import os, torch; print(torch.__version__, os.path.realpath(torch.__file__))')"
                if command -v uv >/dev/null 2>&1; then
                    uv_cmd=(uv pip install --python "$PYTHON_BIN" -r "$tmp_reqs")
                else
                    uv_cmd=("$base_python" -m uv pip install --python "$PYTHON_BIN" -r "$tmp_reqs")
                fi
                if UV_CONFIG_FILE="$tmp_uv_toml" "${uv_cmd[@]}"; then
                    cur_torch_info="$("$PYTHON_BIN" -c 'import os, torch; print(torch.__version__, os.path.realpath(torch.__file__))')"
                    if [[ "$cur_torch_info" != "$base_torch_info" ]]; then
                        echo "[entrypoint] ERROR: custom node install altered Habana PyTorch! base=($base_torch_info) cur=($cur_torch_info)" >&2
                        rm -f "$tmp_reqs" "$tmp_uv_toml"
                        exit 1
                    fi
                    printf '%s\n' "$req_hash" > "$stamp_file"
                    echo "[entrypoint] Custom node requirements synced (Habana PyTorch verified unchanged)."
                else
                    rm -f "$tmp_reqs" "$tmp_uv_toml"
                    if [[ "${COMFYUI_CUSTOM_NODE_REQS_STRICT:-0}" == "1" ]]; then
                        echo "[entrypoint] ERROR: Failed to install custom node requirements." >&2
                        exit 1
                    fi
                    echo "[entrypoint] WARNING: Failed to install some custom node requirements; continuing startup." >&2
                fi
            else
                printf '%s\n' "$req_hash" > "$stamp_file"
            fi
            rm -f "$tmp_reqs" "$tmp_uv_toml"
        else
            echo "[entrypoint] Custom node requirements unchanged (stamp hit); skipping install."
        fi
    fi
fi

if [[ "${COMFY_HPU_DISABLE_QWEN35_TPC:-0}" != "1" ]] && [[ -f "$root/scripts/gaudi/build_qwen35_tpc.py" ]]; then
    if ! tpc_check_err="$("$PYTHON_BIN" "$root/scripts/gaudi/build_qwen35_tpc.py" --check 2>&1)"; then
        echo "Gaudi2 TPC kernels in $root/build/hpu failed verification (or set COMFY_HPU_DISABLE_QWEN35_TPC=1 to disable)." >&2
        [[ -n "$tpc_check_err" ]] && printf '%s\n' "$tpc_check_err" >&2
        exit 1
    fi
fi

args=(
    --disable-dynamic-vram
    --disable-pinned-memory
    --disable-async-offload
    --disable-xformers
    --use-pytorch-cross-attention
    --listen "${COMFYUI_LISTEN:-0.0.0.0}"
    --port "${COMFYUI_PORT:-8189}"
)

if [[ "${COMFYUI_ENABLE_MANAGER:-1}" == "1" ]]; then
    args+=(--enable-manager)
fi

if [[ -n "${COMFYUI_EXTRA_MODEL_PATHS:-}" && -f "${COMFYUI_EXTRA_MODEL_PATHS}" ]]; then
    args+=(--extra-model-paths-config "${COMFYUI_EXTRA_MODEL_PATHS}")
fi

if [[ -n "${COMFYUI_EXTRA_ARGS:-}" ]]; then
    read -r -a extra_arr <<< "${COMFYUI_EXTRA_ARGS}"
    args+=("${extra_arr[@]}")
fi

exec "$PYTHON_BIN" main.py "${args[@]}" "$@"
