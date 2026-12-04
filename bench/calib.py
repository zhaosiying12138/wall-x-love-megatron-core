"""Calibration of THIS GPU for the MFU numbers: measured bf16 (fp32-accumulate) GEMM peak, the efficiency at the
model's own GEMM shapes, and the analytic FLOPs of the T4 proxy per optimizer step at micro-batch 4 / 256px.

usage:  python bench/calib.py [--out results/calibration.json]
"""
import argparse
import json
import os

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dev = "cuda"
torch.manual_seed(0)
out = {"gpu": torch.cuda.get_device_name(0), "cc": list(torch.cuda.get_device_capability(0))}


def gemm_tflops(M, K, N, iters=20, dtype=torch.bfloat16):
    a = torch.randn(M, K, device=dev, dtype=dtype)
    b = torch.randn(N, K, device=dev, dtype=dtype)
    for _ in range(3):
        a @ b.t()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        a @ b.t()
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    return 2 * M * K * N / (ms * 1e-3) / 1e12, ms


peak = 0.0
for n in (4096, 8192):
    tf, _ = gemm_tflops(n, n, n)
    peak = max(peak, tf)
    out[f"gemm_{n}"] = tf
out["bf16_gemm_peak_tflops"] = peak
shapes = {"LM fc1 (gate_up) M=968,K=2048,N=22016": (968, 2048, 22016), "LM fc2 M=968,K=11008,N=2048": (968, 11008, 2048),
          "LM qkv M=968,K=2048,N=2560": (968, 2048, 2560), "LM o_proj M=968,K=2048,N=2048": (968, 2048, 2048),
          "action fc1 M=40,K=1024,N=4096": (40, 1024, 4096), "ViT fc1 M=2592,K=1280,N=6912": (2592, 1280, 6912),
          "ViT fc2 M=2592,K=3456,N=1280": (2592, 3456, 1280), "ViT qkv M=2592,K=1280,N=3840": (2592, 1280, 3840),
          "ViT proj M=2592,K=1280,N=1280": (2592, 1280, 1280), "merger fc1 M=648,K=5120,N=5120": (648, 5120, 5120),
          "merger fc2 M=648,K=5120,N=2048": (648, 5120, 2048)}
out["shapes"] = {}
for name, (M, K, N) in shapes.items():
    tf, ms = gemm_tflops(M, K, N)
    out["shapes"][name] = {"tflops": tf, "ms": ms, "frac_of_peak": tf / peak}

# analytic FLOPs of the T4 proxy at B=4, 256px (per optimizer step, forward + backward = 3x forward), real token counts
B, T_lm, P_vit, n_img_tok, n_act, L_lm, L_vit = 4, 240, 324 * 8, 648, 10, 4, 4
H, FFN, HQKV, HVIT, FFNV = 2048, 11008, 2560, 1280, 3456
AH, AFFN = 1024, 2048
flops = {}
flops["vit"] = L_vit * P_vit * 2 * (HVIT * 3840 + HVIT * HVIT + 3 * HVIT * FFNV) \
    + n_img_tok * 2 * (5120 * 5120 + 5120 * 2048) + P_vit * 2 * 1280 * 1176
flops["vit_attn"] = L_vit * 8 * 4 * 1024 ** 2 * 1280            # 8 sequences of 1024 patches (window / global approx)
lm_tok = T_lm * B
flops["lm_vl"] = L_lm * lm_tok * 2 * (2048 * HQKV + 2048 * 2048 + 3 * 2048 * FFN)
flops["lm_act"] = L_lm * n_act * B * 2 * (1024 * HQKV + 2048 * 1024 + 3 * 1024 * AFFN)
flops["lm_attn"] = L_lm * B * 4 * T_lm ** 2 * 2048
flops["heads"] = n_act * B * 2 * (2 * 26 * 1024 + 1024 * 2048 + 1024 * 1024 + 1024 * 26)
fwd = sum(flops.values())
out["flops_fwd_B4_256px"] = {k: v / 1e9 for k, v in flops.items()}
out["flops_fwd_B4_256px_GFLOP_total"] = fwd / 1e9
out["fwd_bwd_GFLOP_B4"] = 3 * fwd / 1e9

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(REPO, "results", "calibration.json"))
path = ap.parse_args().out
os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
json.dump(out, open(path, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "shapes"}, indent=1))
for k, v in out["shapes"].items():
    print(f"{k:50s} {v['tflops']:7.1f} TFLOPS  ({100 * v['frac_of_peak']:4.1f}% of peak)  {v['ms']:.3f} ms")
print("->", path)
