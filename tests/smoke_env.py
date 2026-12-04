"""Kernel sanity of an environment against fp32 references, with explicit tolerances: the TransformerEngine
layers the model is built from, TransformerEngine attention on every backend the port can select, and
flash-attn's varlen (THD) kernel.  Run right after building an environment (scripts/build_env.sh).

usage:  python tests/smoke_env.py
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

from common import Checks  # noqa: E402  (same directory)

c = Checks("env")
ATOL = 0.06            # max |bf16 attention - fp32 reference| for inputs ~ N(0, 1): bf16 keeps ~3 decimal digits
REL = 3e-2             # max relative L2 error of a bf16 GEMM against fp32
T, CU = 320, [0, 200, 320]


def attn_ref(q, k, v, causal=True):
    """fp32 SDPA reference.  q/k/v: [T, h, d] with h possibly different for q and k/v (GQA)."""
    g = q.shape[1] // k.shape[1]
    kk, vv = (x.float().repeat_interleave(g, dim=1).transpose(0, 1) for x in (k, v))
    o = F.scaled_dot_product_attention(q.float().transpose(0, 1), kk, vv, is_causal=causal)
    return o.transpose(0, 1)


def packed_ref(q, k, v, cu, causal=True):
    return torch.cat([attn_ref(q[s:e], k[s:e], v[s:e], causal) for s, e in zip(CU[:-1], CU[1:])])


def main():
    import transformer_engine
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch.attention import DotProductAttention as TEDPA
    import megatron.core
    try:
        import flash_attn
        from flash_attn import flash_attn_varlen_func
    except Exception as e:  # noqa: BLE001
        flash_attn, flash_attn_varlen_func = None, None
        print(f"flash-attn not importable: {type(e).__name__}: {str(e)[:120]}")
    dev = "cuda"
    print(f"torch {torch.__version__} | TE {transformer_engine.__version__} | mcore {megatron.core.package_info.__version__}"
          f" | flash-attn {getattr(flash_attn, '__version__', None)} | {torch.cuda.get_device_name(0)} sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}")

    # 1) fused RMSNorm + GEMM + bias against fp32
    torch.manual_seed(0)
    lnl = te.LayerNormLinear(2048, 2560, bias=True, normalization="RMSNorm", eps=1e-6, params_dtype=torch.bfloat16).to(dev)
    x = torch.randn(T, 1, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
    t0 = time.time()
    y = lnl(x)
    y.float().sum().backward()
    torch.cuda.synchronize()
    w, b = lnl.weight.float(), lnl.bias.float()
    xn = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    ref = xn @ w.t() + b
    c.le("TE LayerNormLinear(RMSNorm) fwd", (y.float() - ref).norm().item() / ref.norm().item(), REL)
    c.true("TE LayerNormLinear bwd", x.grad is not None and bool(torch.isfinite(x.grad).all()),
           f"grad finite, {time.time() - t0:.2f}s")

    # 2) gated MLP (SwiGLU) through TE
    fc1 = te.LayerNormLinear(2048, 2 * 11008, bias=False, normalization="RMSNorm", params_dtype=torch.bfloat16).to(dev)
    fc2 = te.Linear(11008, 2048, bias=False, params_dtype=torch.bfloat16).to(dev)
    x.grad = None
    h = fc1(x)
    g, u = h.chunk(2, dim=-1)
    out = fc2(F.silu(g) * u)
    out.float().sum().backward()
    torch.cuda.synchronize()
    hf = xn @ fc1.weight.float().t()
    ref = (F.silu(hf[:, :, :11008].float()) * hf[:, :, 11008:].float()) @ fc2.weight.float().t()
    c.le("TE gated MLP 2048->11008->2048 fwd", (out.float() - ref).norm().item() / ref.norm().item(), REL)
    c.true("TE gated MLP bwd", x.grad is not None and bool(torch.isfinite(x.grad).all()), "grad finite")

    # 3) attention: sbhd causal GQA and the two THD layouts of the model (LM joint attention, ViT windows)
    q = torch.randn(T, 1, 16, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(T, 1, 2, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q3, k3, v3 = (t.squeeze(1) for t in (q, k, v))
    cu = torch.tensor(CU, device=dev, dtype=torch.int32)
    for backend in ("auto", "flash_attention_2", "fused_attention", "unfused_attention"):
        if backend != "auto":
            os.environ["NVTE_BACKEND"] = backend
        t0 = time.time()
        try:
            a = TEDPA(num_attention_heads=16, kv_channels=128, num_gqa_groups=2, attn_mask_type="causal", attention_dropout=0.0).to(dev)
            o = a(q, k, v).view(T, 1, 16, 128)                       # TE returns [s, b, h*d]
            e1 = (o.float() - attn_ref(q3, k3, v3).unsqueeze(1)).abs().max().item()
            a = TEDPA(num_attention_heads=16, kv_channels=128, num_gqa_groups=2, attn_mask_type="padding_causal", attention_dropout=0.0).to(dev)
            o = a(q3, k3, v3, attn_mask_type="padding_causal", qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu,
                  max_seqlen_q=200, max_seqlen_kv=200).view(T, 16, 128)
            e2 = (o.float() - packed_ref(q3, k3, v3, cu)).abs().max().item()
            qv = torch.randn(T, 16, 80, device=dev, dtype=torch.bfloat16)
            kv, vv = torch.randn_like(qv), torch.randn_like(qv)
            a = TEDPA(num_attention_heads=16, kv_channels=80, attn_mask_type="padding", attention_dropout=0.0).to(dev)
            o = a(qv, kv, vv, attn_mask_type="padding", qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu,
                  max_seqlen_q=200, max_seqlen_kv=200).view(T, 16, 80)
            e3 = (o.float() - packed_ref(qv, kv, vv, cu, causal=False)).abs().max().item()
            c.le(f"TE DPA sbhd causal GQA [{backend}]", e1, ATOL)
            c.le(f"TE DPA thd padding_causal (LM) [{backend}]", e2, ATOL)
            c.le(f"TE DPA thd padding (ViT) [{backend}]", e3, ATOL)
        except Exception as e:  # noqa: BLE001
            c.true(f"TE DPA [{backend}]", False, f"{type(e).__name__}: {str(e)[:160]}")
        print(f"   backend {backend}: {time.time() - t0:.1f}s")
    os.environ.pop("NVTE_BACKEND", None)

    # 4) flash-attn varlen kernel (the backend TE picks for THD on this GPU)
    if flash_attn_varlen_func is not None:
        for name, lens, hq, hkv, hd, causal in (("LM joint attention GQA 8:1", [242, 238, 235, 246], 16, 2, 128, True),
                                                ("ViT window MHA", [64, 64, 64, 64], 16, 16, 80, False),
                                                ("ViT full image MHA", [1024], 16, 16, 80, False)):
            cu_t = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=dev, dtype=torch.int32)
            n = int(cu_t[-1])
            qq = torch.randn(n, hq, hd, device=dev, dtype=torch.bfloat16)
            kk = torch.randn(n, hkv, hd, device=dev, dtype=torch.bfloat16)
            vv = torch.randn_like(kk)
            try:
                o = flash_attn_varlen_func(qq, kk, vv, cu_t, cu_t, max_seqlen_q=max(lens), max_seqlen_k=max(lens), causal=causal)
                ref = torch.cat([attn_ref(qq[s:e], kk[s:e], vv[s:e], causal) for s, e in zip(cu_t[:-1].tolist(), cu_t[1:].tolist())])
                c.le(f"flash-attn varlen {name}", (o.float() - ref).norm().item() / ref.norm().item(), 2e-2)
            except Exception as e:  # noqa: BLE001
                c.true(f"flash-attn varlen {name}", False, f"{type(e).__name__}: {str(e)[:160]}")

    # 5) Muon backend (optional: --optimizer muon needs it)
    try:
        import emerging_optimizers  # noqa: F401
        c.true("emerging_optimizers importable", True)
    except Exception as e:  # noqa: BLE001
        c.true("emerging_optimizers importable", False, f"{type(e).__name__}: {str(e)[:160]}")
    sys.exit(c.report())


if __name__ == "__main__":
    main()
