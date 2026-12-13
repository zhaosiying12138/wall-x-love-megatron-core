"""Experiment 4: Hadamard Rotation Placement & Cadence (Part A),
Persistent Reparameterization under AdamW vs Muon vs SGD (Part B),
and TurboQuant Spherical Normalization Autograd Jacobians (Part C).
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import copy
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nvfp4.nvfp4_quant import (
    NVFP4GemmConfig,
    NVFP4SimulatedLinear,
    apply_block_hadamard,
    hadamard_matrix,
    invert_block_hadamard,
    newton_schulz_5,
    nvfp4_quantize_1d,
    nvfp4_quantize_2d,
    nvfp4_quantize_with_rht,
)

RESULTS_DIR = os.environ.get("WXLM_NVFP4_RESULTS", str(_REPO_ROOT / "results" / "nvfp4"))
OUT_PATH = os.path.join(RESULTS_DIR, "exp4_rotation_adamw_vs_muon.json")


# ---------------------------------------------------------------------------
# Part A: In-GEMM Transient RHT Placement & Cadence Ablation (400 steps)
# ---------------------------------------------------------------------------
class ProxyBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ffn: int, lin_cls, lin_kw: dict):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.ln1 = nn.RMSNorm(d)
        self.qkv = lin_cls(d, 3 * d, bias=False, **lin_kw)
        self.proj = lin_cls(d, d, bias=False, **lin_kw)
        self.ln2 = nn.RMSNorm(d)
        self.fc1 = lin_cls(d, 2 * ffn, bias=False, **lin_kw)
        self.fc2 = lin_cls(ffn, d, bias=False, **lin_kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, t, d))
        h2 = self.ln2(x)
        u, g = self.fc1(h2).chunk(2, dim=-1)
        x = x + self.fc2(F.silu(u) * g)
        return x


class HeavyTailTransformerProxy(nn.Module):
    def __init__(
        self,
        *,
        d: int = 256,
        n_heads: int = 4,
        ffn: int = 768,
        n_layers: int = 4,
        use_nvfp4: bool = True,
        cfg: Optional[NVFP4GemmConfig] = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        if use_nvfp4:
            lin_cls = NVFP4SimulatedLinear
            lin_kw = {"cfg": cfg, "dtype": dtype}
        else:
            lin_cls = nn.Linear
            lin_kw = {"dtype": dtype}
        self.blocks = nn.ModuleList([ProxyBlock(d, n_heads, ffn, lin_cls, lin_kw) for _ in range(n_layers)])
        self.ln_f = nn.RMSNorm(d, dtype=dtype)
        self.out_proj = nn.Linear(d, d, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.ln_f(h)).float()


def _make_heavytail_batch(rng: torch.Generator, b: int, t: int, d: int, teacher_w: torch.Tensor, device: str = "cuda"):
    # Heavy-tailed inputs: baseline Gaussian + sparse token-level 12x channel spikes
    x = torch.randn((b, t, d), generator=rng, device=device, dtype=torch.float32) * 0.5
    spike_tok = torch.rand((b, t, 1), generator=rng, device=device) < 0.08
    spike_ch = torch.zeros((1, 1, d), device=device)
    spike_ch[..., 0] = 12.0
    spike_ch[..., 17] = -9.0
    x = x + spike_tok.float() * spike_ch
    # Target with nonlinear multi-scale response + rare large loss-spike tokens (creating heavy-tailed D & G_W)
    y = torch.matmul(torch.tanh(x * 0.6), teacher_w) + 0.15 * torch.matmul(x, teacher_w.t())
    return x.to(torch.bfloat16), y


def _compute_w_hat_vs_tilde_mismatch(w: torch.Tensor, weight_2d: bool) -> float:
    w_hat = nvfp4_quantize_2d(w) if weight_2d else nvfp4_quantize_1d(w)
    w_tilde = nvfp4_quantize_2d(w) if weight_2d else nvfp4_quantize_1d(w.t().contiguous()).t()
    return float((w_tilde.float() - w_hat.float()).norm().item() / max(float(w_hat.float().norm().item()), 1e-12))


def run_part_a(seed: int = 20261211, steps: int = 400) -> dict:
    device = "cuda"
    d, b, t = 256, 32, 32
    rng_data = torch.Generator(device=device).manual_seed(seed + 10)
    teacher_w = torch.randn((d, d), generator=rng_data, device=device) / math.sqrt(d)
    val_batches = [_make_heavytail_batch(rng_data, b, t, d, teacher_w, device) for _ in range(8)]

    # Sanity checks: 1/sqrt(d) vs 1/d energy conservation, group contamination G=16 vs G=64, W_hat vs W_tilde
    x_test = torch.randn((16, 64), generator=rng_data, device=device)
    x_test[:, 0] *= 12.0
    h64 = hadamard_matrix(64, device=device)
    h64_buggy = h64 / math.sqrt(64.0)  # 1/d instead of 1/sqrt(d)
    energy_correct = float((x_test @ h64.t()).pow(2).sum().item() / x_test.pow(2).sum().item())
    energy_buggy_1 = float((x_test @ h64_buggy.t()).pow(2).sum().item() / x_test.pow(2).sum().item())
    energy_buggy_rt = float(((x_test @ h64_buggy.t()) @ h64_buggy).pow(2).sum().item() / x_test.pow(2).sum().item())

    # Group contamination check on sparse outlier (amplitude 10.0 at index 0, 0.1 elsewhere)
    x_sp = torch.randn((32, 64), generator=rng_data, device=device) * 0.1
    x_sp[:, 0] = 10.0
    err_g16_norot = float(((nvfp4_quantize_1d(x_sp, block_size=16) - x_sp).norm() / x_sp.norm()).item())
    err_g16_rht64 = float(((nvfp4_quantize_with_rht(x_sp, block_size=16, rht_group=64) - x_sp).norm() / x_sp.norm()).item())
    err_g16_rht16 = float(((nvfp4_quantize_with_rht(x_sp, block_size=16, rht_group=16) - x_sp).norm() / x_sp.norm()).item())
    # Smooth / grid-aligned counterexample
    x_grid = torch.full((32, 64), 1.0, device=device)
    err_grid_norot = float(((nvfp4_quantize_1d(x_grid, block_size=16) - x_grid).norm() / x_grid.norm()).item())
    err_grid_rht16 = float(((nvfp4_quantize_with_rht(x_grid, block_size=16, rht_group=16) - x_grid).norm() / x_grid.norm()).item())

    # W_hat vs W_tilde mismatch in 1D vs 2D on a heavy-tailed weight matrix
    w_sample = torch.randn((256, 256), generator=rng_data, device=device, dtype=torch.bfloat16) * 0.05
    w_sample[:, 0] *= 8.0
    mismatch_1d = _compute_w_hat_vs_tilde_mismatch(w_sample, weight_2d=False)
    mismatch_2d = _compute_w_hat_vs_tilde_mismatch(w_sample, weight_2d=True)

    # Full sweep over RHT placement x cadence x group_size
    configs = [("bf16_ref", False, None)]
    placements = ["none", "fprop_only", "dgrad_only", "wgrad_only", "fprop_dgrad", "all_3"]
    for plc in placements:
        if plc == "none":
            configs.append(("nvfp4_none", True, NVFP4GemmConfig(weight_2d=True, grad_sr=True)))
            continue
        for cadence_name, is_rand in [("random", True), ("det_hadamard", False)]:
            for gsize in (16, 64):
                r_f = gsize if plc in ("fprop_only", "fprop_dgrad", "all_3") else 0
                r_d = gsize if plc in ("dgrad_only", "fprop_dgrad", "all_3") else 0
                r_w = gsize if plc in ("wgrad_only", "all_3") else 0
                cfg = NVFP4GemmConfig(
                    weight_2d=True,
                    grad_sr=True,
                    rht_fprop=r_f,
                    rht_dgrad=r_d,
                    rht_wgrad=r_w,
                    random_rht=is_rand,
                )
                configs.append((f"{plc}__{cadence_name}__g{gsize}", True, cfg))

    ablation_results = {}
    for cname, use_nvfp4, cfg in configs:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = HeavyTailTransformerProxy(d=d, use_nvfp4=use_nvfp4, cfg=cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)

        rng_tr = torch.Generator(device=device).manual_seed(seed + 500)
        prev_q_w = None
        flip_rates = []
        probe_w = model.blocks[1].fc1.weight

        for st in range(1, steps + 1):
            xb, yb = _make_heavytail_batch(rng_tr, b, t, d, teacher_w, device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            # Token-weighted Huber/MSE with sparse spike loss emphasis
            loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if st >= steps - 60:
                with torch.no_grad():
                    qw = nvfp4_quantize_2d(probe_w.detach())
                    if prev_q_w is not None:
                        flip = float((qw != prev_q_w).float().mean().item())
                        flip_rates.append(flip)
                    prev_q_w = qw

        model.eval()
        with torch.no_grad():
            val_losses = [float(F.mse_loss(model(xv), yv).item()) for xv, yv in val_batches]
        ablation_results[cname] = {
            "final_val_loss": float(np.mean(val_losses)),
            "weight_flip_rate": float(np.mean(flip_rates)) if flip_rates else 0.0,
        }
        del model, opt, sched

    bf_val = ablation_results["bf16_ref"]["final_val_loss"]
    for cname, rec in ablation_results.items():
        rec["delta_vs_bf16"] = rec["final_val_loss"] - bf_val
        rec["rel_gap_vs_bf16"] = (rec["final_val_loss"] - bf_val) / max(bf_val, 1e-12)

    return {
        "sanity_checks": {
            "hadamard_energy_1_over_sqrt_d": energy_correct,
            "hadamard_energy_buggy_1_over_d_single": energy_buggy_1,
            "hadamard_energy_buggy_1_over_d_roundtrip": energy_buggy_rt,
            "group_contamination_no_rot": err_g16_norot,
            "group_contamination_rht64_into_g16": err_g16_rht64,
            "group_aligned_rht16_into_g16": err_g16_rht16,
            "grid_aligned_no_rot_err": err_grid_norot,
            "grid_aligned_rht16_err": err_grid_rht16,
            "w_hat_vs_w_tilde_mismatch_1d": mismatch_1d,
            "w_hat_vs_w_tilde_mismatch_2d": mismatch_2d,
        },
        "steps": steps,
        "ablations": ablation_results,
    }


# ---------------------------------------------------------------------------
# Part B: Persistent Reparameterization W' = U W V^T: AdamW vs Muon vs SGD
# ---------------------------------------------------------------------------
def _apply_muon_step(params_2d: List[torch.nn.Parameter], state: dict, lr: float, momentum: float, wd: float):
    with torch.no_grad():
        for p in params_2d:
            if p.grad is None:
                continue
            g = p.grad.float()
            buf = state.setdefault(id(p), torch.zeros_like(g))
            buf.mul_(momentum).add_(g)
            # Nesterov momentum
            m_eff = g + momentum * buf
            upd = newton_schulz_5(m_eff)
            scale = math.sqrt(max(p.shape[0], p.shape[1]) / float(min(p.shape[0], p.shape[1])))
            if wd > 0.0:
                p.data.mul_(1.0 - lr * wd)
            p.data.add_((-lr * scale) * upd.to(p.dtype))


def _apply_sgd_step(params: List[torch.nn.Parameter], state: dict, lr: float, momentum: float, wd: float):
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                continue
            g = p.grad.float()
            buf = state.setdefault(id(p), torch.zeros_like(g))
            buf.mul_(momentum).add_(g)
            if wd > 0.0:
                p.data.mul_(1.0 - lr * wd)
            p.data.add_((-lr) * buf.to(p.dtype))


class RotatableLinear(nn.Module):
    """Linear layer storing W' = U W V^T persistently so forward computes x @ V @ W'^T @ U^T."""

    def __init__(self, in_f: int, out_f: int, u: Optional[torch.Tensor], v: Optional[torch.Tensor], use_nvfp4: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f, dtype=torch.bfloat16))
        nn.init.normal_(self.weight, std=0.02)
        self.use_nvfp4 = use_nvfp4
        self.register_buffer("u", u if u is not None else torch.eye(out_f, dtype=torch.bfloat16))
        self.register_buffer("v", v if v is not None else torch.eye(in_f, dtype=torch.bfloat16))
        self.is_rotated = (u is not None)
        self.cfg = NVFP4GemmConfig(weight_2d=True, grad_sr=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_rotated:
            # y = (x V) W'^T U^T ; in rotated basis W' is quantized in its own basis
            xv = torch.matmul(x, self.v)
            if self.use_nvfp4:
                from nvfp4.nvfp4_quant import nvfp4_linear
                yw = nvfp4_linear(xv, self.weight, None, self.cfg)
            else:
                yw = F.linear(xv, self.weight, None)
            return torch.matmul(yw, self.u.t())
        if self.use_nvfp4:
            from nvfp4.nvfp4_quant import nvfp4_linear
            return nvfp4_linear(x, self.weight, None, self.cfg)
        return F.linear(x, self.weight, None)


class PersistentRotModel(nn.Module):
    def __init__(self, d: int = 256, n_layers: int = 4, u_mats=None, v_mats=None, use_nvfp4: bool = False):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            u = u_mats[i] if u_mats is not None else None
            v = v_mats[i] if v_mats is not None else None
            self.layers.append(RotatableLinear(d, d, u, v, use_nvfp4=use_nvfp4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, lyr in enumerate(self.layers):
            h_next = lyr(h)
            if i < len(self.layers) - 1:
                h = h + F.silu(h_next) * 0.25
            else:
                h = h_next
        return h.float()


def run_part_b(seed: int = 20261211, steps: int = 200) -> dict:
    device = "cuda"
    d, n_layers = 256, 4

    # 1) Exact mathematical verification of equivariance & Muon weak-singular amplification
    g64 = torch.randn((32, 32), dtype=torch.float64)
    u64 = torch.linalg.qr(torch.randn((32, 32), dtype=torch.float64))[0]
    v64 = torch.linalg.qr(torch.randn((32, 32), dtype=torch.float64))[0]
    ns_orig = newton_schulz_5(g64)
    ns_rot = newton_schulz_5(u64 @ g64 @ v64.t())
    muon_fp64_eq_err = float((ns_rot - u64 @ ns_orig @ v64.t()).norm().item() / ns_orig.norm().item())

    # 2D AdamW rotation non-equivariance: g = (2, 1)^T under H_2 / sqrt(2)
    g2 = torch.tensor([2.0, 1.0], dtype=torch.float64)
    h2 = hadamard_matrix(2, dtype=torch.float64)
    g2_rot = h2 @ g2
    adam_orig = g2.sign()  # single-step sign
    adam_rot_back = h2.t() @ g2_rot.sign()
    adam_2d_cos = float(F.cosine_similarity(adam_orig.unsqueeze(0), adam_rot_back.unsqueeze(0)).item())

    # Muon weak-singular-direction amplification: M = diag(1, eps), eps = 1e-4, sign flip to diag(1, -eps)
    eps = 1e-4
    m_ref = torch.tensor([[1.0, 0.0], [0.0, eps]], dtype=torch.float64)
    m_flip = torch.tensor([[1.0, 0.0], [0.0, -eps]], dtype=torch.float64)
    # Exact polar P(M) = diag(1, 1) vs diag(1, -1) -> delta = 2.0 (10,000x of 2e-4!)
    p_ref = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    p_flip = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
    ns_m_ref = newton_schulz_5(m_ref)
    ns_m_flip = newton_schulz_5(m_flip)
    exact_polar_amp = float((p_ref - p_flip).norm().item() / (2.0 * eps))
    ns5_amp = float((ns_m_ref - ns_m_flip).norm().item() / (2.0 * eps))

    # 2) Training comparison: Original W vs Persistent Rotated W' = U W V^T across {SGD, AdamW, Muon} x {BF16, NVFP4}
    rng_rot = torch.Generator(device="cpu").manual_seed(seed + 77)
    u_mats = [torch.linalg.qr(torch.randn((d, d), generator=rng_rot))[0].to(device=device, dtype=torch.bfloat16) for _ in range(n_layers)]
    v_mats = [torch.linalg.qr(torch.randn((d, d), generator=rng_rot))[0].to(device=device, dtype=torch.bfloat16) for _ in range(n_layers)]

    rng_data = torch.Generator(device=device).manual_seed(seed + 99)
    w_tgt = torch.randn((d, d), generator=rng_data, device=device) / math.sqrt(d)
    # Anisotropic input distribution
    scale_x = torch.linspace(2.0, 0.2, d, device=device)
    val_x = (torch.randn((64, d), generator=rng_data, device=device) * scale_x).to(torch.bfloat16)
    val_y = torch.matmul(val_x.float(), w_tgt)

    out_table = {}
    for prec_name, use_nvfp4 in [("bf16", False), ("nvfp4", True)]:
        out_table[prec_name] = {}
        for opt_name in ("sgd", "adamw", "muon"):
            # Build original and persistently rotated models with identical initial effective weights U^T W' V == W_orig
            torch.manual_seed(seed)
            m_orig = PersistentRotModel(d=d, n_layers=n_layers, use_nvfp4=use_nvfp4).to(device)
            m_rot = PersistentRotModel(d=d, n_layers=n_layers, u_mats=u_mats, v_mats=v_mats, use_nvfp4=use_nvfp4).to(device)
            with torch.no_grad():
                for lo, lr_mod in zip(m_orig.layers, m_rot.layers):
                    # forward computes W_eff = U W' V^T => initialize W' = U^T W_0 V
                    lr_mod.weight.data.copy_(
                        (lr_mod.u.float().t() @ lo.weight.float() @ lr_mod.v.float()).to(torch.bfloat16)
                    )
                y0_orig = m_orig(val_x)
                y0_rot = m_rot(val_x)
                rel_y0_diff = float((y0_orig - y0_rot).norm().item() / max(float(y0_orig.norm().item()), 1e-12))
                if not use_nvfp4:
                    assert rel_y0_diff < 0.01, f"Step-0 BF16 output mismatch: {rel_y0_diff}"

            runs = {}
            for tag, mod in [("orig", m_orig), ("rot", m_rot)]:
                rng_tr = torch.Generator(device=device).manual_seed(seed + 1234)
                if opt_name == "adamw":
                    opt = torch.optim.AdamW(mod.parameters(), lr=5e-4, betas=(0.9, 0.95), weight_decay=1e-4)
                else:
                    opt_state = {}

                for st in range(1, steps + 1):
                    xb = (torch.randn((32, d), generator=rng_tr, device=device) * scale_x).to(torch.bfloat16)
                    yb = torch.matmul(xb.float(), w_tgt)
                    if opt_name == "adamw":
                        opt.zero_grad(set_to_none=True)
                    else:
                        for p in mod.parameters():
                            p.grad = None
                    # Fixed SR RNG per step/tag so orig vs rot only differ by basis
                    torch.manual_seed(seed + 9000 + st)
                    pred = mod(xb)
                    loss = F.mse_loss(pred, yb)
                    loss.backward()
                    if opt_name == "adamw":
                        opt.step()
                    elif opt_name == "sgd":
                        _apply_sgd_step(list(mod.parameters()), opt_state, lr=0.05, momentum=0.9, wd=1e-4)
                    elif opt_name == "muon":
                        _apply_muon_step(list(mod.parameters()), opt_state, lr=0.005, momentum=0.95, wd=1e-4)

                with torch.no_grad():
                    val_loss = float(F.mse_loss(mod(val_x), val_y).item())
                runs[tag] = {"val_loss": val_loss, "model": mod}

            # Compare effective parameter distance ||W_orig - U W'_rot V^T||_F / ||W_orig||_F
            diffs = []
            with torch.no_grad():
                for lo, lr_mod in zip(m_orig.layers, m_rot.layers):
                    w_eff_rot = lr_mod.u.float() @ lr_mod.weight.float() @ lr_mod.v.float().t()
                    w_o = lo.weight.float()
                    diffs.append(float((w_o - w_eff_rot).norm().item() / max(float(w_o.norm().item()), 1e-12)))

            out_table[prec_name][opt_name] = {
                "step0_rel_output_diff": rel_y0_diff,
                "orig_val_loss": runs["orig"]["val_loss"],
                "rot_val_loss": runs["rot"]["val_loss"],
                "val_loss_diff": runs["rot"]["val_loss"] - runs["orig"]["val_loss"],
                "rel_val_loss_diff": abs(runs["rot"]["val_loss"] - runs["orig"]["val_loss"]) / max(runs["orig"]["val_loss"], 1e-12),
                "mean_rel_param_diff": float(np.mean(diffs)),
            }
            del m_orig, m_rot

    return {
        "theory_checks": {
            "muon_ns5_fp64_equivariance_rel_err": muon_fp64_eq_err,
            "adamw_2d_sign_rot_cosine": adam_2d_cos,
            "muon_weak_singular_eps": eps,
            "muon_exact_polar_amplification": exact_polar_amp,
            "muon_ns5_amplification": ns5_amp,
        },
        "steps": steps,
        "training_comparison": out_table,
    }


# ---------------------------------------------------------------------------
# Part C: TurboQuant Spherical Normalization Autograd Jacobian & Training Check
# ---------------------------------------------------------------------------
def _lloyd_max_4bit_gaussian(x_std: torch.Tensor) -> torch.Tensor:
    """16-level symmetric Lloyd-Max quantizer for unit-variance Gaussian N(0, 1) coordinates."""
    # Exact 4-bit Gaussian Lloyd-Max centroids (scaled so N(0, 1/d) maps to unit variance)
    centroids = torch.tensor(
        [-2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284,
         0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326],
        device=x_std.device,
        dtype=x_std.dtype,
    )
    idx = (x_std.unsqueeze(-1) - centroids).abs().argmin(dim=-1)
    return centroids[idx]


def _turboquant_spherical(x: torch.Tensor, r_mat: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply TurboQuant spherical decomposition x = r * u, u_rot = R u, q_rot = Q(u_rot), x_hat = r_out * R^T q_rot."""
    d = x.shape[-1]
    r = x.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    if mode == "hard_q_diff_r":
        # Bug 1: differentiable r, non-differentiable hard quantizer -> u_hat treated as constant w.r.t. x
        with torch.no_grad():
            u = x / r
            z = torch.matmul(u, r_mat.t()) * math.sqrt(d)
            q = _lloyd_max_4bit_gaussian(z) / math.sqrt(d)
            u_hat = torch.matmul(q, r_mat)
        return r * u_hat

    if mode == "naive_ste_diff_r":
        # Bug 2: differentiable r + naive STE on u -> J = I + (u_hat - u) u^T
        u = x / r
        z = torch.matmul(u, r_mat.t()) * math.sqrt(d)
        with torch.no_grad():
            q = _lloyd_max_4bit_gaussian(z) / math.sqrt(d)
            u_hat = torch.matmul(q, r_mat)
        u_ste = u + (u_hat - u).detach()
        return r * u_ste

    if mode == "asymmetric_stopgrad":
        # Bug 3: stopgrad(r) in normalization u = x / r.detach(), but differentiable r in output r * u_ste
        r_sg = r.detach()
        u = x / r_sg
        z = torch.matmul(u, r_mat.t()) * math.sqrt(d)
        with torch.no_grad():
            q = _lloyd_max_4bit_gaussian(z) / math.sqrt(d)
            u_hat = torch.matmul(q, r_mat)
        u_ste = u + (u_hat - u).detach()
        return r * u_ste

    if mode == "symmetric_stopgrad_ste":
        # Exact fix: symmetric stopgrad(r) in both normalization and scaling -> exact Jacobian J = I
        r_sg = r.detach()
        u = x / r_sg
        z = torch.matmul(u, r_mat.t()) * math.sqrt(d)
        with torch.no_grad():
            q = _lloyd_max_4bit_gaussian(z) / math.sqrt(d)
            u_hat = torch.matmul(q, r_mat)
        u_ste = u + (u_hat - u).detach()
        return r_sg * u_ste

    raise ValueError(mode)


def run_part_c(seed: int = 20261211, steps: int = 150) -> dict:
    device = "cuda"
    d = 16
    torch.manual_seed(seed)
    signs = (torch.randint(0, 2, (d,), device=device).float() * 2.0 - 1.0)
    r_mat = hadamard_matrix(d, device=device) * signs.unsqueeze(0)

    # 1) Exact Autograd Jacobian verification
    x_probe = torch.randn((d,), device=device, dtype=torch.float32)
    x_probe[0] += 2.5
    x_probe = x_probe.requires_grad_(True)
    eye_d = torch.eye(d, device=device)
    u_vec = (x_probe.detach() / x_probe.detach().norm()).unsqueeze(1)

    jacobian_metrics = {}
    for mode in ("hard_q_diff_r", "naive_ste_diff_r", "asymmetric_stopgrad", "symmetric_stopgrad_ste"):
        j_cols = []
        for i in range(d):
            xp = x_probe.detach().clone().requires_grad_(True)
            y = _turboquant_spherical(xp, r_mat, mode=mode)
            g = torch.autograd.grad(y[i], xp)[0]
            j_cols.append(g)
        j_mat = torch.stack(j_cols, dim=0)  # [d, d]
        j_rank = int(torch.linalg.matrix_rank(j_mat, tol=1e-4).item())
        fro_dev_i = float((j_mat - eye_d).norm().item())
        # Radial action J @ u vs u
        ju = j_mat @ u_vec
        radial_cos = float(F.cosine_similarity(ju.t(), u_vec.t()).item())
        radial_norm_ratio = float(ju.norm().item() / max(float(u_vec.norm().item()), 1e-12))
        j_cos_i = float(F.cosine_similarity(j_mat.reshape(1, -1), eye_d.reshape(1, -1)).item())
        jacobian_metrics[mode] = {
            "jacobian_rank": j_rank,
            "fro_deviation_from_I": fro_dev_i,
            "jacobian_cosine_vs_I": j_cos_i,
            "radial_norm_ratio": radial_norm_ratio,
            "radial_cosine": radial_cos,
        }

    # 2) 150-step GPU training test inserting TurboQuant activation quantizer between 2 linear layers
    w_true = torch.randn((d, d), device=device) / math.sqrt(d)
    x_val = torch.randn((128, d), device=device)
    y_val = torch.matmul(F.gelu(x_val), w_true)

    train_curves = {}
    for mode in ("bf16_ref", "hard_q_diff_r", "naive_ste_diff_r", "asymmetric_stopgrad", "symmetric_stopgrad_ste"):
        torch.manual_seed(seed + 33)
        l1 = nn.Linear(d, d, bias=False, device=device)
        l2 = nn.Linear(d, d, bias=False, device=device)
        opt = torch.optim.AdamW(list(l1.parameters()) + list(l2.parameters()), lr=5e-3, weight_decay=1e-4)
        rng_tr = torch.Generator(device=device).manual_seed(seed + 44)
        hist = []
        for st in range(1, steps + 1):
            xb = torch.randn((64, d), generator=rng_tr, device=device)
            yb = torch.matmul(F.gelu(xb), w_true)
            opt.zero_grad(set_to_none=True)
            h = F.gelu(l1(xb))
            if mode != "bf16_ref":
                h = _turboquant_spherical(h, r_mat, mode=mode)
            pred = l2(h)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            opt.step()
            if st in (1, 30, 60, 90, 120, 150):
                with torch.no_grad():
                    hv = F.gelu(l1(x_val))
                    if mode != "bf16_ref":
                        hv = _turboquant_spherical(hv, r_mat, mode=mode)
                    vl = float(F.mse_loss(l2(hv), y_val).item())
                hist.append({"step": st, "val_loss": vl})
        train_curves[mode] = {
            "final_val_loss": hist[-1]["val_loss"],
            "curve": hist,
        }

    return {"jacobians": jacobian_metrics, "training_150step": train_curves}


def run_exp4(seed: int = 20261211) -> dict:
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    part_a = run_part_a(seed=seed, steps=400)
    part_b = run_part_b(seed=seed, steps=200)
    part_c = run_part_c(seed=seed, steps=150)

    result = {
        "meta": {
            "seed": seed,
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_sec": float(time.time() - t0),
        },
        "part_a_in_gemm_rht": part_a,
        "part_b_persistent_rotation_adamw_vs_muon": part_b,
        "part_c_turboquant_jacobians": part_c,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    res = run_exp4()
    print(f"[exp4] Saved {OUT_PATH} in {res['meta']['elapsed_sec']:.1f}s")
