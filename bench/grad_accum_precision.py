"""Gradient-accumulation precision (micro-benchmark): K per-micro-batch gradients whose per-element magnitudes
follow a heavy-tailed distribution (like real gradients), accumulated in bf16 versus in an fp32 buffer, against
an fp64 reference.

usage:  python bench/grad_accum_precision.py [--out results/e4_grad_accum_precision.json]
"""
import argparse
import json
import os

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(0)
dev = "cuda"
out = {}
shape = (2048, 2048)
base = torch.randn(*shape, device=dev, dtype=torch.float64) * 1e-3
for K in (1, 4, 16, 64):
    micro = [(base * (0.2 + i) / K) * (0.5 + torch.rand(*shape, device=dev, dtype=torch.float64)) for i in range(K)]
    ref = sum(micro)                                           # fp64 reference of the accumulated gradient
    acc_bf16 = torch.zeros(*shape, device=dev, dtype=torch.bfloat16)
    for m in micro:
        acc_bf16 += m.to(torch.bfloat16)                        # bf16 += bf16
    acc_fp32 = torch.zeros(*shape, device=dev, dtype=torch.float32)
    for m in micro:
        acc_fp32 += m.to(torch.bfloat16).float()                # bf16 grad (the kernel output) added into an fp32 buffer

    def rel(a):
        return float((a.double() - ref).norm() / ref.norm())

    out[f"K{K}"] = {"rel_err_bf16_accum": rel(acc_bf16), "rel_err_fp32_accum_of_bf16_grads": rel(acc_fp32)}
    r = out[f"K{K}"]
    print(f"K={K:3d}  bf16 accumulation rel err {r['rel_err_bf16_accum']:.3e}   fp32 accumulation (of bf16 grads) rel err "
          f"{r['rel_err_fp32_accum_of_bf16_grads']:.3e}   ratio {r['rel_err_bf16_accum'] / r['rel_err_fp32_accum_of_bf16_grads']:.1f}x")

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(REPO, "results", "e4_grad_accum_precision.json"))
path = ap.parse_args().out
os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
json.dump(out, open(path, "w"), indent=1)
print("->", path)
