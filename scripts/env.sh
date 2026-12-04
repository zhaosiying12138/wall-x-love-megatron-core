# shellcheck shell=bash
# Environment of every script in this repository -- source it:
#     source scripts/env.sh                 torch 2.10 -> ~/venvs/wallmcore (default)
#     VENV=~/venvs/wallmcore214 source scripts/env.sh   torch 2.14 (--cuda-graph full)
# It also puts the selected environment's executables first on PATH, so a plain `python` / `torchrun` in the
# same shell runs inside it.  WALLX_ROOT is the upstream checkout (data pipeline + reference model).
export WXLM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WALLX_ROOT="${WALLX_ROOT:-$HOME/codebase/wall-x}"
export VENV="${VENV:-$HOME/venvs/wallmcore}"
export PY="$VENV/bin/python"
case ":${PATH:-}:" in *":$VENV/bin:"*) ;; *) export PATH="$VENV/bin:$PATH" ;; esac
case ":${PYTHONPATH:-}:" in *":$WXLM_ROOT:"*) ;; *) export PYTHONPATH="$WXLM_ROOT:$WALLX_ROOT${PYTHONPATH:+:$PYTHONPATH}" ;; esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
# TransformerEngine's core library loads nccl / cublas / cudnn from the venv's bundled NVIDIA wheels
# (${VAR:-} everywhere: this file is also sourced by scripts that run under `set -u`)
for _d in "$VENV"/lib/python3*/site-packages/nvidia/*/lib; do
    case ":${LD_LIBRARY_PATH:-}:" in *":$_d:"*) ;; *) export LD_LIBRARY_PATH="$_d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;; esac
done
unset _d
