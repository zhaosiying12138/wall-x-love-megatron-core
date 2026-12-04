#!/bin/bash
# Record the exact software stack of an environment (the paper's appendix cites these files):
#     bash scripts/env_manifest.sh > requirements/torch-2.10.manifest.txt     (VENV=... for the other one)
#     VENV=~/venvs/wallmcore214 bash scripts/env_manifest.sh > requirements/torch-2.14.manifest.txt
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
UV="${UV:-$HOME/.local/bin/uv}"
{
  echo "# wall-x-love-mcore environment manifest  ($(date -Iseconds))"
  echo "# VENV: $VENV"
  echo "# GPU: $(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader 2>/dev/null)"
  echo "# kernel: $(uname -r)  |  $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")"
  echo "# nvcc: $(nvcc --version 2>/dev/null | tail -1 | sed 's/^ *//')"
  echo "# upstream wall-x: $WALLX_ROOT @ $(git -C "$WALLX_ROOT" rev-parse HEAD 2>/dev/null) (dirty files: $(git -C "$WALLX_ROOT" status --short 2>/dev/null | wc -l))"
  echo "# LeRobot: $WXLM_ROOT/vendor/lerobot @ $(git -C "$WXLM_ROOT/vendor/lerobot" rev-parse HEAD 2>/dev/null || echo 'not vendored')"
  "$PY" - <<'PY' 2>/dev/null
import torch, transformer_engine, megatron.core, os
out = [f"# python {os.sys.version.split()[0]}", f"# torch {torch.__version__} (cuda {torch.version.cuda})",
       f"# transformer-engine {transformer_engine.__version__}", f"# megatron-core {megatron.core.package_info.__version__}"]
for name in ("flash_attn", "emerging_optimizers", "lerobot", "transformers", "numpy", "av"):
    try:
        m = __import__(name)
        out.append(f"# {name} {getattr(m, '__version__', '?')}")
    except Exception as e:  # noqa: BLE001
        out.append(f"# {name} not importable ({type(e).__name__})")
print("\n".join(out))
PY
  "$UV" pip freeze --python "$PY" 2>/dev/null || "$PY" -m pip freeze 2>/dev/null
}
