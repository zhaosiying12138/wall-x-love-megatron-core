#!/bin/bash
# Build one of the two Python environments this repository was developed with (uv, Python 3.12, CUDA 13 wheels):
#     bash scripts/build_env.sh             torch 2.10.0 -> $VENV (default ~/venvs/wallmcore)
#     bash scripts/build_env.sh 2.14.1      torch 2.14.1 -> $VENV (default ~/venvs/wallmcore214): --cuda-graph full
# Needs: an NVIDIA driver, a CUDA 13 toolkit (nvcc; 13.3 was used), a C++ compiler, and the upstream checkout
# ($WALLX_ROOT, see README).  Compiles TransformerEngine's torch binding (and, for torch 2.14, flash-attn) for
# the GPU's compute capability (CUDA_ARCH, default 120) -- the compile steps take tens of minutes.
set -euo pipefail
TORCH="${1:-2.10.0}"
case "$TORCH" in
  2.10.0) export VENV="${VENV:-$HOME/venvs/wallmcore}" ;;
  2.14.1) export VENV="${VENV:-$HOME/venvs/wallmcore214}" ;;
  *) echo "torch $TORCH is not a tested version (2.10.0, 2.14.1)"; exit 1 ;;
esac
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
ARCH="${CUDA_ARCH:-120}"
MAX_JOBS="${MAX_JOBS:-8}"
BUILD="${BUILD_DIR:-$HOME/.cache/wall-x-love-mcore-build}"      # NOT /tmp: it may be wiped while compiling
mkdir -p "$BUILD"
[ -d "$WALLX_ROOT/wall_x" ] || { echo "upstream checkout not found at $WALLX_ROOT (set WALLX_ROOT): git clone https://github.com/X-Square-Robot/wall-x.git && git -C wall-x checkout 7b0ca33"; exit 1; }
[ -x "$UV" ] || { echo "uv not found (https://docs.astral.sh/uv/); set UV=/path/to/uv"; exit 1; }
export PATH="/usr/local/cuda/bin:$PATH" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
command -v nvcc >/dev/null || { echo "nvcc not found: install a CUDA 13 toolkit"; exit 1; }

echo "== 1/5 venv + pinned wheels ($VENV)"
[ -x "$PY" ] || $UV venv "$VENV" --python 3.12
# the file is a complete freeze, installed as is (--no-deps: it pins nvidia-cublas above torch's own pin, which
# TransformerEngine 2.21 needs); the torch 2.10 file adds the PyTorch index for the +cu130 builds, and uv has to
# be allowed to match a pinned version on either index (it would otherwise take certifi, numpy, ... only from the
# first index that carries the name)
REQ="$WXLM_ROOT/requirements/torch-${TORCH%.*}.txt"
$UV pip install --python "$PY" --no-deps --index-strategy unsafe-best-match -r "$REQ"
if [ "$TORCH" = "2.14.1" ]; then
  # that freeze also carries nvidia-nccl-cu12 (a dependency of another package), which installs the very same
  # nvidia/nccl/lib/libnccl.so.2 as nvidia-nccl-cu13; whoever is unpacked last wins, and torch 2.14 needs the
  # cu13 one (else "undefined symbol: ncclCommResume" at import) -- put the cu13 files back on top
  $UV pip install --python "$PY" --no-deps --no-cache --reinstall "$(grep -oE '^nvidia-nccl-cu13==[0-9.]+' "$REQ")"
fi

SP="$VENV/lib/python3.12/site-packages"
export NVTE_CUDA_ARCHS="$ARCH" NVTE_FRAMEWORK=pytorch MAX_JOBS="$MAX_JOBS"

echo "== 2/5 TransformerEngine torch binding 2.21.0 (sdist; compiled against torch $TORCH)"
# the build needs NCCL / cuDNN / cuBLAS headers + libs of the venv's NVIDIA wheels; never build in isolation
# (it would pull another torch), and force a real build (the sdist otherwise fetches a wheel built for torch 2.9)
if [ "$TORCH" = "2.14.1" ]; then
  DIRS=(cu13 cudnn nccl)                     # torch 2.14 ships the CUDA 13 libs under nvidia/cu13
else
  DIRS=(nccl cudnn)
fi
INC=""; LIB=""
for d in "${DIRS[@]}"; do INC="$INC$SP/nvidia/$d/include:"; LIB="$LIB$SP/nvidia/$d/lib:"; done
export CPATH="${INC}${CPATH:-}" LIBRARY_PATH="${LIB}${LIBRARY_PATH:-}" LD_LIBRARY_PATH="${LIB}${LD_LIBRARY_PATH:-}"
for d in "${DIRS[@]}"; do                   # the linker wants unversioned .so names
  for so in "$SP/nvidia/$d"/lib/*.so.*; do b=$(basename "$so" | sed -E 's/\.so\.[0-9.]+$//'); [ -e "$SP/nvidia/$d/lib/$b.so" ] || ln -s "$(basename "$so")" "$SP/nvidia/$d/lib/$b.so"; done
done
export NVTE_PYTORCH_FORCE_BUILD=TRUE
$UV pip install --python "$PY" --no-build-isolation --no-deps --no-cache --reinstall "transformer-engine-torch==2.21.0"
$UV pip install --python "$PY" --no-deps "transformer-engine==2.21.0"   # meta package (its dependency would rebuild the sdist)

echo "== 3/5 flash-attn 2.8.3"
if [ "$TORCH" = "2.14.1" ]; then
  # no prebuilt wheel for this torch: compile the sdist; torch >= 2.14 headers need C++20
  SRC="$BUILD/flash_attn-2.8.3"
  if [ ! -d "$SRC" ]; then
    URL=$(curl -s --max-time 30 https://pypi.org/pypi/flash-attn/2.8.3/json | "$PY" -c "import json,sys; d=json.load(sys.stdin); print([u['url'] for u in d['urls'] if u['packagetype']=='sdist'][0])")
    curl -sL --max-time 300 -o "$BUILD/fa.tar.gz" "$URL" && tar xzf "$BUILD/fa.tar.gz" -C "$BUILD"
  fi
  sed -i "s/-std=c++17/-std=c++20/g" "$SRC/setup.py" "$SRC/hopper/setup.py"
  export FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS="$ARCH" NVCC_THREADS="${NVCC_THREADS:-2}"
  (cd "$SRC" && $UV pip install --python "$PY" --no-build-isolation --no-deps --no-cache --force-reinstall .)
else
  # no compile needed: the release wheel built for torch 2.10 / CUDA 13 / C++11 ABI (the one the tested environment
  # uses).  Taken from the release directly -- flash-attn's setup.py path may hand uv a cached, differently
  # linked wheel (libcudart.so.12) that then fails to import.
  FA="flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
  FA_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${FA/+/%2B}"
  n=0; until "$PY" -m zipfile -t "$BUILD/$FA" >/dev/null 2>&1; do     # 244 MB; resume until the zip is complete
    n=$((n + 1)); [ $n -le 8 ] || { echo "could not download $FA_URL"; exit 1; }
    curl -L -C - -sS --retry 5 --retry-all-errors --retry-delay 5 --max-time 900 -o "$BUILD/$FA" "$FA_URL" || sleep 5
  done
  $UV pip install --python "$PY" --no-deps --no-cache --reinstall "$BUILD/$FA"
fi

echo "== 4/5 Megatron-Core, the Muon backend, LeRobot v0.4.4, this package"
$UV pip install --python "$PY" --no-deps "megatron-core==0.20.1" "emerging-optimizers==0.3.0"
[ -d "$WXLM_ROOT/vendor/lerobot/.git" ] || git clone --depth 1 --branch v0.4.4 https://github.com/huggingface/lerobot.git "$WXLM_ROOT/vendor/lerobot"
$UV pip install --python "$PY" --no-deps -e "$WXLM_ROOT/vendor/lerobot"
$UV pip install --python "$PY" --no-deps -e "$WXLM_ROOT"

echo "== 5/5 import check"
"$PY" - <<'PY'
import torch, transformer_engine, transformer_engine.pytorch, megatron.core, flash_attn, emerging_optimizers, lerobot
print("torch", torch.__version__, "| TE", transformer_engine.__version__, "| mcore", megatron.core.package_info.__version__,
      "| flash-attn", flash_attn.__version__, "| cuda graph api (torch >= 2.14):", hasattr(torch.autograd.graph, "set_override_stale_capture_stream"))
PY
echo "done -> $VENV.  next: VENV=$VENV bash tests/run_all.sh quick"
