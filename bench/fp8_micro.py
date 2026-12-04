"""fp8 micro-benchmark (go / no-go for the fp8 experiments): TransformerEngine Linear forward + backward at the
model's GEMM shapes, bf16 vs fp8 delayed scaling vs fp8 block scaling vs MXFP8.  Reports TFLOPS and the relative
error of output / weight gradient / input gradient against fp32 references.

usage:  python bench/fp8_micro.py [--out results/e8_fp8_micro.json]
"""
import argparse
import json
import os
import time
import traceback

import torch
import transformer_engine
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Float8BlockScaling, MXFP8BlockScaling

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPES = [("LM fc1 @B4x256px", 968, 2048, 22016), ("LM fc2 @B4x256px", 968, 11008, 2048),
          ("ViT fc1 @448px", 10368, 1280, 6912), ("LM fc1 @B4x448px", 3872, 2048, 22016),
          ("large square", 8192, 8192, 8192)]
out = {"gpu": torch.cuda.get_device_name(0), "capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
       "te": transformer_engine.__version__, "torch": torch.__version__}
try:
    from transformer_engine.pytorch.utils import is_fp8_available
    out["is_fp8_available"] = bool(is_fp8_available())
except Exception as e:  # noqa: BLE001
    out["is_fp8_available"] = f"error: {e}"
for name, fn in (("mxfp8", "check_mxfp8_support"), ("fp8_block", "check_fp8_block_support"), ("fp8", "check_fp8_support")):
    try:
        out[name] = str(getattr(torch.ops.transformer_engine, fn)()) if hasattr(torch.ops.transformer_engine, fn) else "n/a"
    except Exception as e:  # noqa: BLE001
        out[name] = f"error: {e}"
print({k: v for k, v in out.items() if k != "shapes"})


def bench(M, K, N, mode, iters=30, warm=8):
    torch.manual_seed(0)
    lin = te.Linear(K, N, bias=False, params_dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        lin.weight.copy_(torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    recipe, enabled = None, False
    if mode == "fp8_delayed":
        enabled, recipe = True, DelayedScaling()
    elif mode == "fp8_block":
        enabled, recipe = True, Float8BlockScaling()
    elif mode == "mxfp8":
        enabled, recipe = True, MXFP8BlockScaling()

    def step():
        lin.weight.grad = None
        x.grad = None
        with te.fp8_autocast(enabled=enabled, fp8_recipe=recipe):
            y = lin(x)
            y.backward(go)
        return y

    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    y = step()
    xf, wf, gf = x.float(), lin.weight.float(), go.float()

    def rel(a, b):
        return (a.float() - b).norm().item() / (b.norm().item() + 1e-12)

    return {"ms": dt * 1e3, "tflops": 6 * M * K * N / dt / 1e12,
            "out_rel_err": rel(y, xf @ wf.T), "wgrad_rel_err": rel(lin.weight.grad, gf.T @ xf),
            "dgrad_rel_err": rel(x.grad, gf @ wf)}


out["shapes"] = {}
for name, M, K, N in SHAPES:
    out["shapes"][name] = {"M": M, "K": K, "N": N}
    for mode in ("bf16", "fp8_delayed", "fp8_block", "mxfp8"):
        try:
            r = bench(M, K, N, mode)
            out["shapes"][name][mode] = r
            print(f"{name:18s} {mode:12s} {r['ms']:7.3f} ms {r['tflops']:7.1f} TFLOPS  err out {r['out_rel_err']:.2e} "
                  f"wgrad {r['wgrad_rel_err']:.2e} dgrad {r['dgrad_rel_err']:.2e}", flush=True)
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {str(e)[:200]}"
            out["shapes"][name][mode] = {"error": msg}
            print(f"{name:18s} {mode:12s} FAILED {msg}", flush=True)
            traceback.print_exc(limit=1)
            torch.cuda.synchronize()
    if out["shapes"][name].get("fp8_delayed", {}).get("tflops") and out["shapes"][name].get("bf16", {}).get("tflops"):
        out["shapes"][name]["fp8_vs_bf16"] = out["shapes"][name]["fp8_delayed"]["tflops"] / out["shapes"][name]["bf16"]["tflops"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(REPO, "results", "e8_fp8_micro.json"))
path = ap.parse_args().out
os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
json.dump(out, open(path, "w"), indent=1)
print("->", path)
