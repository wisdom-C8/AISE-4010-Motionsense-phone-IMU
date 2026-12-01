#!/usr/bin/env bash
# Create a virtual environment and install only what the chosen backends need, then verify it.
#
#   bash setup_env.sh --trt                 # TensorRT only (no torch, no onnxruntime)
#   bash setup_env.sh --trt --onnx          # any combination of --trt --onnx --torch
#   bash setup_env.sh                       # no flag = all three
#   VENV=/path/to/venv bash setup_env.sh --trt
#   TORCH_INDEX=https://download.pytorch.org/whl/cu130 bash setup_env.sh --torch   # Jetson: force a torch wheel index
#
#   --trt    tensorrt + numpy              -> python infer.py --trt     (and python compile_trt.py)
#   --onnx   onnxruntime (CPU) + numpy     -> python infer.py --onnx
#   --torch  torch (CUDA build) + numpy    -> python infer.py --torch
#
# Why it looks the way it does (each point was a real failure):
#   * Ubuntu 24.04 refuses system-wide `pip install` (PEP 668)      -> everything goes into a venv, pip runs as `python -m pip`
#   * the PyPI `tensorrt` package is a wheel-stub that only builds on x86-64  -> on Jetson / aarch64 TensorRT comes from apt (NVIDIA's
#     Jetson repo) and the venv is created with --system-site-packages so it can import it
#   * PyPI's aarch64 torch is CPU-only (torch.version.cuda is None)  -> on Jetson a CUDA build is installed from a CUDA wheel index
#
# x86-64 + NVIDIA GPU (driver >= 525): numpy 1.26.4, tensorrt 10.3.0, onnxruntime 1.19.2, torch 2.4.1 (CUDA 12.1 wheel).
# Jetson / aarch64: TensorRT = whatever the NVIDIA apt repo offers (JetPack 7.2 / R39: 11.4.1), onnxruntime = latest,
#                   torch = latest CUDA wheel for the release.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

WANT_TRT=0; WANT_ONNX=0; WANT_TORCH=0
for arg in "$@"; do
    case "$arg" in
        --trt) WANT_TRT=1 ;;
        --onnx) WANT_ONNX=1 ;;
        --torch) WANT_TORCH=1 ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) printf 'ERROR: unknown option %s (use --trt, --onnx, --torch)\n' "$arg" >&2; exit 1 ;;
    esac
done
if [ $((WANT_TRT + WANT_ONNX + WANT_TORCH)) -eq 0 ]; then WANT_TRT=1; WANT_ONNX=1; WANT_TORCH=1; fi

VENV="${VENV:-$HOME/trt-venv}"
# slow links (the torch CUDA wheels are large): generous timeouts and retries for every pip call
export PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10

say() { printf '\n==> %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

ARCH="$(uname -m)"
JETSON=0
if [ -f /etc/nv_tegra_release ] || [ "$ARCH" = "aarch64" ]; then JETSON=1; fi
L4T_MAJOR=""
if [ -f /etc/nv_tegra_release ]; then L4T_MAJOR="$(sed -n 's/^# R\([0-9]*\).*/\1/p' /etc/nv_tegra_release | head -n1)"; fi
say "Python $(python3 --version 2>&1 | cut -d' ' -f2) | $ARCH | $([ "$JETSON" = 1 ] && echo "Jetson/aarch64 (L4T R${L4T_MAJOR:-?})" || echo 'generic Linux x86-64')"
say "Backends: $([ $WANT_TRT = 1 ] && echo -n 'trt ')$([ $WANT_ONNX = 1 ] && echo -n 'onnx ')$([ $WANT_TORCH = 1 ] && echo -n 'torch')"

# 1. venv support
if ! python3 -c "import ensurepip, venv" 2>/dev/null; then
    say "Installing python3-full / python3-venv (sudo)"
    sudo apt-get update
    sudo apt-get install -y python3-full python3-venv python3-pip
fi

# 2. Jetson + --trt: TensorRT python bindings from the NVIDIA apt repo (must exist before the venv can see them)
SYSTEM_SITE=0
if [ "$JETSON" = 1 ] && [ "$WANT_TRT" = 1 ]; then
    SYSTEM_SITE=1
    if ! /usr/bin/python3 -c "import tensorrt" 2>/dev/null; then
        say "Installing TensorRT python bindings from apt (sudo)"
        sudo apt-get update
        if apt-cache policy python3-libnvinfer | grep -q "Candidate: (none)"; then
            die "apt has no python3-libnvinfer. Is the NVIDIA Jetson repo configured? (ls /etc/apt/sources.list.d/; apt-cache policy | grep -i nvidia)"
        fi
        sudo apt-get install -y python3-libnvinfer python3-libnvinfer-dev
    fi
    /usr/bin/python3 -c "import tensorrt; print('system tensorrt', tensorrt.__version__)" \
        || die "TensorRT installed but not importable by /usr/bin/python3"
fi

# 3. the venv
if [ ! -x "$VENV/bin/python" ]; then
    say "Creating virtual environment $VENV"
    if [ "$SYSTEM_SITE" = 1 ]; then python3 -m venv --system-site-packages "$VENV"; else python3 -m venv "$VENV"; fi
else
    say "Re-using virtual environment $VENV"
    if [ "$SYSTEM_SITE" = 1 ] && grep -q "include-system-site-packages = false" "$VENV/pyvenv.cfg"; then
        sed -i 's/include-system-site-packages = false/include-system-site-packages = true/' "$VENV/pyvenv.cfg"
        echo "enabled system site-packages in $VENV/pyvenv.cfg"
    fi
fi
PY="$VENV/bin/python"
# (no `pip install --upgrade pip`: not needed, and it aborted the script on slow / flaky links)

# 4. packages (only for the selected backends)
say "Installing numpy"
if [ "$JETSON" = 0 ]; then "$PY" -m pip install "numpy==1.26.4"; else "$PY" -m pip install numpy; fi

if [ "$WANT_TRT" = 1 ] && [ "$JETSON" = 0 ]; then
    say "Installing tensorrt 10.3.0 (x86-64)"
    "$PY" -m pip install "tensorrt==10.3.0" --extra-index-url https://pypi.nvidia.com
fi

if [ "$WANT_ONNX" = 1 ]; then
    say "Installing onnxruntime"
    if [ "$JETSON" = 0 ]; then "$PY" -m pip install "onnxruntime==1.19.2"; else "$PY" -m pip install onnxruntime; fi
fi

if [ "$WANT_TORCH" = 1 ]; then
    if [ "$JETSON" = 0 ]; then
        say "Installing torch 2.4.1 (x86-64)"
        "$PY" -m pip install "torch==2.4.1"
    else
        # CUDA wheel index for this L4T release (R38/R39 = JetPack 7 = CUDA 13). Override with TORCH_INDEX=...
        if [ -z "${TORCH_INDEX:-}" ]; then
            if [ -n "$L4T_MAJOR" ] && [ "$L4T_MAJOR" -ge 38 ]; then
                TORCH_INDEX="https://download.pytorch.org/whl/cu130"
            else
                TORCH_INDEX=""
            fi
        fi
        if "$PY" -c "import sys, torch; sys.exit(0 if torch.version.cuda else 1)" 2>/dev/null; then
            say "torch with CUDA already installed: $("$PY" -c 'import torch; print(torch.__version__, torch.version.cuda)')"
        else
            [ -n "$TORCH_INDEX" ] || die "No known CUDA torch wheel index for L4T R${L4T_MAJOR:-?}. Install NVIDIA's CUDA torch wheel for your JetPack into $VENV, or set TORCH_INDEX=<index url>, then re-run."
            if "$PY" -c "import torch" 2>/dev/null; then
                say "Removing the CPU-only torch ($("$PY" -c 'import torch; print(torch.__version__)'))"
                "$PY" -m pip uninstall -y torch
            fi
            say "Installing torch (CUDA) from $TORCH_INDEX"
            "$PY" -m pip install torch --index-url "$TORCH_INDEX"
        fi
    fi
fi

# 5. verify (only what was selected)
say "Verifying"
WANT_TRT=$WANT_TRT WANT_ONNX=$WANT_ONNX WANT_TORCH=$WANT_TORCH "$PY" - <<'EOF'
import os, sys
import numpy
print("numpy", numpy.__version__)
want = lambda k: os.environ["WANT_" + k] == "1"
if want("TRT"):
    import tensorrt
    sys.path.insert(0, os.getcwd())
    import infer
    cuda = infer.CudaRT()                                   # loads libcuda (driver) or libcudart through ctypes
    cuda.sync()
    cuda.malloc(64)                                         # a real device allocation
    print("tensorrt", tensorrt.__version__, "| GPU memory OK via the CUDA", cuda.mode, "library")
    if int(tensorrt.__version__.split(".")[0]) >= 11:
        print("note: TensorRT 11 - the default FP32 build is expected to work; compile_trt.py --fp16 is untested on it")
if want("ONNX"):
    import onnxruntime
    print("onnxruntime", onnxruntime.__version__, "| providers", onnxruntime.get_available_providers())
if want("TORCH"):
    import torch
    print("torch", torch.__version__, "| torch CUDA", torch.version.cuda)
    if torch.version.cuda is None:
        sys.exit("torch is a CPU-only build (torch.version.cuda is None); a CUDA build is needed for the GPU baseline "
                 "(python infer.py --torch --torch-device cpu still works with it)")
    if not torch.cuda.is_available():
        sys.exit("torch cannot see the GPU: wrong CUDA wheel for this JetPack/driver, or the GPU is unsupported by this build")
    x = torch.ones(8, device="cuda") * 2                    # a real CUDA kernel, not just device discovery
    assert float(x.sum().item()) == 16.0
    print("GPU:", torch.cuda.get_device_name(0))
EOF

FLAGS=""
[ "$WANT_TRT" = 1 ] && FLAGS="$FLAGS --trt"
[ "$WANT_ONNX" = 1 ] && FLAGS="$FLAGS --onnx"
[ "$WANT_TORCH" = 1 ] && FLAGS="$FLAGS --torch"
cat <<EOF

Done. Activate the environment, then run:
    source $VENV/bin/activate
    python compile_trt.py                 # needs only tensorrt
    python infer.py$FLAGS
EOF
