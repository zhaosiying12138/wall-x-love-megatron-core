"""First-principles PyTorch NVFP4 (E2M1) two-level microscaling operator,
hardware-calibrated against TransformerEngine 2.21.0 on Blackwell SM120,
plus spectral, gradient-zeroing, and THD pad32 utilities.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
NVFP4_BLOCK_SIZE = 16

_HADAMARD_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def hadamard_matrix(n: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return an orthonormal Sylvester Hadamard matrix H_n / sqrt(n) of power-of-2 size n."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    dev_str = str(device)
    key = (n, dev_str, dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), dtype=torch.float64, device="cpu")
    cur = 1
    while cur < n:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
        cur *= 2
    h = (h / math.sqrt(float(n))).to(device=device, dtype=dtype)
    _HADAMARD_CACHE[key] = h
    return h


def apply_block_hadamard(
    x: torch.Tensor,
    group_size: int = 16,
    *,
    random_signs: bool = True,
    signs: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Apply orthonormal block-wise Hadamard transform (H_g @ diag(s)) along the last dimension.

    Pads trailing elements with zeros if last dim is not divisible by group_size.
    Returns (transformed_x, signs, orig_last_dim).
    """
    orig_k = x.shape[-1]
    pad_k = (-orig_k) % group_size
    xw = F.pad(x, (0, pad_k)) if pad_k else x
    k_pad = xw.shape[-1]
    h = hadamard_matrix(group_size, device=x.device, dtype=torch.float32)
    if signs is None:
        if random_signs:
            rnd = torch.randint(0, 2, (k_pad,), device=x.device, generator=generator)
            signs = rnd.to(torch.float32) * 2.0 - 1.0
        else:
            signs = torch.ones((k_pad,), device=x.device, dtype=torch.float32)
    xf = xw.float() * signs
    lead = xf.shape[:-1]
    xf = xf.reshape(*lead, k_pad // group_size, group_size)
    out = torch.matmul(xf, h.t()).reshape(*lead, k_pad)
    return out, signs, orig_k


def invert_block_hadamard(
    x_rot: torch.Tensor,
    signs: torch.Tensor,
    orig_k: int,
    group_size: int = 16,
) -> torch.Tensor:
    """Inverse of apply_block_hadamard: (diag(s) @ H_g^T) along last dim and slice to orig_k."""
    k_pad = x_rot.shape[-1]
    h = hadamard_matrix(group_size, device=x_rot.device, dtype=torch.float32)
    lead = x_rot.shape[:-1]
    xr = x_rot.float().reshape(*lead, k_pad // group_size, group_size)
    back = torch.matmul(xr, h).reshape(*lead, k_pad) * signs
    if orig_k != k_pad:
        back = back[..., :orig_k]
    return back


def quantize_e2m1_rtn(x_scaled: torch.Tensor) -> torch.Tensor:
    """IEEE round-to-nearest-even onto E2M1 levels {0, 0.5, 1, 1.5, 2, 3, 4, 6} with saturation."""
    ax = x_scaled.abs()
    q = torch.zeros_like(ax)
    q = torch.where(ax > 0.25, torch.full_like(ax, 0.5), q)
    q = torch.where(ax >= 0.75, torch.full_like(ax, 1.0), q)
    q = torch.where(ax > 1.25, torch.full_like(ax, 1.5), q)
    q = torch.where(ax >= 1.75, torch.full_like(ax, 2.0), q)
    q = torch.where(ax > 2.50, torch.full_like(ax, 3.0), q)
    q = torch.where(ax >= 3.50, torch.full_like(ax, 4.0), q)
    q = torch.where(ax > 5.00, torch.full_like(ax, 6.0), q)
    return torch.copysign(q, x_scaled)


def quantize_e2m1_sr(
    x_scaled: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Unbiased stochastic rounding onto E2M1 levels {0, 0.5, 1, 1.5, 2, 3, 4, 6} (saturated at 6.0)."""
    ax = x_scaled.abs().clamp(max=E2M1_MAX)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x_scaled.device, dtype=torch.float32)
    # Find interval index i in [0, 6] such that levels[i] <= ax <= levels[i+1]
    idx_hi = torch.searchsorted(levels, ax, right=True).clamp(min=1, max=7)
    idx_lo = idx_hi - 1
    lo = levels[idx_lo]
    hi = levels[idx_hi]
    span = (hi - lo).clamp(min=1e-12)
    prob_hi = ((ax - lo) / span).clamp(0.0, 1.0)
    u = torch.rand(ax.shape, device=ax.device, dtype=torch.float32, generator=generator)
    q = torch.where(u < prob_hi, hi, lo)
    return torch.copysign(q, x_scaled)


def nvfp4_quantize_1d(
    x: torch.Tensor,
    *,
    block_size: int = NVFP4_BLOCK_SIZE,
    stochastic_rounding: bool = False,
    generator: Optional[torch.Generator] = None,
    return_stats: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, float]]:
    """Two-level NVFP4 E2M1 quantization along the last dimension (1D block_size=16).

    Matches Blackwell TE NVFP4Quantizer(with_2d_quantization=False):
      global_encode_scale = (6 * 448) / tensor_amax
      block_decode_fp8 = float8_e4m3fn(min(448, (block_amax / 6) * global_encode_scale))
      eff_decode_scale = block_decode_fp8 * (tensor_amax / (6 * 448))
    """
    orig_dtype = x.dtype
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).float()
    rows, cols = x2d.shape
    pad_c = (-cols) % block_size
    if pad_c:
        x2d = F.pad(x2d, (0, pad_c))
    cols_pad = x2d.shape[1]

    amax = x2d.abs().max()
    if float(amax.item()) == 0.0:
        out = torch.zeros(orig_shape, device=x.device, dtype=orig_dtype)
        if return_stats:
            return out, {"amax": 0.0, "global_encode_scale": 1.0}
        return out

    global_encode_scale = (E2M1_MAX * FP8_E4M3_MAX) / amax
    global_decode_scale = amax / (E2M1_MAX * FP8_E4M3_MAX)

    xb = x2d.view(rows, cols_pad // block_size, block_size)
    b_amax = xb.abs().amax(dim=-1, keepdim=True)
    b_dec_raw = ((b_amax / E2M1_MAX) * global_encode_scale).clamp(max=FP8_E4M3_MAX)
    b_dec_fp8 = b_dec_raw.to(torch.float8_e4m3fn).float()
    eff_dec = b_dec_fp8 * global_decode_scale
    eff_enc = torch.where(eff_dec > 0.0, 1.0 / eff_dec, torch.zeros_like(eff_dec))

    x_scaled = xb * eff_enc
    q = quantize_e2m1_sr(x_scaled, generator=generator) if stochastic_rounding else quantize_e2m1_rtn(x_scaled)
    dq = (q * eff_dec).view(rows, cols_pad)[:, :cols].reshape(orig_shape).to(orig_dtype)

    if return_stats:
        return dq, {
            "amax": float(amax.item()),
            "global_encode_scale": float(global_encode_scale.item()),
        }
    return dq


def nvfp4_quantize_2d(
    w: torch.Tensor,
    *,
    block_size: int = NVFP4_BLOCK_SIZE,
    stochastic_rounding: bool = False,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Two-level NVFP4 E2M1 2D (16x16) block quantization for weight matrices [M, K].

    Matches Blackwell TE NVFP4Quantizer(with_2d_quantization=True) so forward W_hat and
    backward W_tilde share identical scales and quantized values.
    """
    if w.ndim != 2:
        raise ValueError(f"2D NVFP4 requires a 2D matrix, got shape {tuple(w.shape)}")
    orig_dtype = w.dtype
    m, k = w.shape
    pad_m = (-m) % block_size
    pad_k = (-k) % block_size
    wf = F.pad(w.float(), (0, pad_k, 0, pad_m)) if (pad_m or pad_k) else w.float()
    mp, kp = wf.shape

    amax = wf.abs().max()
    if float(amax.item()) == 0.0:
        return torch.zeros_like(w)

    global_encode_scale = (E2M1_MAX * FP8_E4M3_MAX) / amax
    global_decode_scale = amax / (E2M1_MAX * FP8_E4M3_MAX)

    wb = wf.view(mp // block_size, block_size, kp // block_size, block_size)
    b_amax = wb.abs().amax(dim=(1, 3), keepdim=True)
    b_dec_raw = ((b_amax / E2M1_MAX) * global_encode_scale).clamp(max=FP8_E4M3_MAX)
    b_dec_fp8 = b_dec_raw.to(torch.float8_e4m3fn).float()
    eff_dec = b_dec_fp8 * global_decode_scale
    eff_enc = torch.where(eff_dec > 0.0, 1.0 / eff_dec, torch.zeros_like(eff_dec))

    w_scaled = wb * eff_enc
    q = quantize_e2m1_sr(w_scaled, generator=generator) if stochastic_rounding else quantize_e2m1_rtn(w_scaled)
    dq = (q * eff_dec).view(mp, kp)[:m, :k].to(orig_dtype)
    return dq


def nvfp4_quantize_with_rht(
    x: torch.Tensor,
    *,
    block_size: int = NVFP4_BLOCK_SIZE,
    rht_group: int = 0,
    random_rht: bool = True,
    stochastic_rounding: bool = False,
    signs: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    decode: bool = True,
) -> torch.Tensor:
    """Quantize x along last dim with optional Hadamard rotation (rht_group > 0).

    If decode=False, returns the quantized tensor in the rotated coordinate basis
    (used exclusively for inspecting the 'fake rescue' rotated-code trap).
    """
    if rht_group and rht_group > 0:
        x_rot, used_signs, orig_k = apply_block_hadamard(
            x, group_size=rht_group, random_signs=random_rht, signs=signs, generator=generator
        )
        q_rot = nvfp4_quantize_1d(
            x_rot, block_size=block_size, stochastic_rounding=stochastic_rounding, generator=generator
        )
        if not decode:
            return q_rot[..., :orig_k].to(x.dtype)
        return invert_block_hadamard(q_rot, used_signs, orig_k, group_size=rht_group).to(x.dtype)
    return nvfp4_quantize_1d(
        x, block_size=block_size, stochastic_rounding=stochastic_rounding, generator=generator
    )


@dataclass
class NVFP4GemmConfig:
    """Per-GEMM precision and rotation switches for simulated 3-GEMM NVFP4 linear."""
    quant_fprop: bool = True
    quant_act: bool = True      # False = W4A16 weight-only quantization in Fprop
    quant_dgrad: bool = True
    quant_wgrad: bool = True
    weight_2d: bool = True
    grad_sr: bool = True
    rht_fprop: int = 0          # 0 (disabled), 16, or 64
    rht_dgrad: int = 0
    rht_wgrad: int = 0
    random_rht: bool = True     # True = fresh RHT signs per call; False = deterministic Hadamard


class _NVFP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        cfg: NVFP4GemmConfig,
    ) -> torch.Tensor:
        # x: [M, K], weight: [N, K]
        x_2d = x.reshape(-1, x.shape[-1])
        m_dim, k_dim = x_2d.shape
        n_dim = weight.shape[0]

        if cfg.quant_fprop:
            if not cfg.quant_act:
                wq = nvfp4_quantize_2d(weight) if cfg.weight_2d else nvfp4_quantize_1d(weight, stochastic_rounding=False)
                out_2d = torch.matmul(x_2d.float(), wq.float().t()).to(x.dtype)
            elif cfg.rht_fprop > 0:
                x_rot, s_f, orig_k = apply_block_hadamard(
                    x_2d, group_size=cfg.rht_fprop, random_signs=cfg.random_rht
                )
                w_rot, _, _ = apply_block_hadamard(
                    weight, group_size=cfg.rht_fprop, random_signs=False, signs=s_f
                )
                xq_rot = nvfp4_quantize_1d(x_rot, stochastic_rounding=False)
                wq_rot = (
                    nvfp4_quantize_2d(w_rot)
                    if cfg.weight_2d and not cfg.random_rht
                    else nvfp4_quantize_1d(w_rot, stochastic_rounding=False)
                )
                # Note: (X R^T)(W R^T)^T = X R^T R W^T = X W^T
                out_2d = torch.matmul(xq_rot.float(), wq_rot.float().t()).to(x.dtype)
            else:
                xq = nvfp4_quantize_1d(x_2d, stochastic_rounding=False)
                wq = nvfp4_quantize_2d(weight) if cfg.weight_2d else nvfp4_quantize_1d(weight, stochastic_rounding=False)
                out_2d = torch.matmul(xq.float(), wq.float().t()).to(x.dtype)
        else:
            out_2d = torch.matmul(x_2d, weight.t())

        if bias is not None and bias.numel() > 0:
            out_2d = out_2d + bias.to(out_2d.dtype)

        ctx.save_for_backward(x_2d, weight)
        ctx.x_shape = x.shape
        ctx.has_bias = (bias is not None and bias.numel() > 0)
        ctx.cfg = cfg
        return out_2d.reshape(*x.shape[:-1], n_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        cfg: NVFP4GemmConfig = ctx.cfg
        d_2d = grad_out.reshape(-1, grad_out.shape[-1])  # [M, N]

        # 1) Dgrad: G_X = D @ W  (reduction over N = out_features)
        if cfg.quant_dgrad:
            if cfg.rht_dgrad > 0:
                d_rot, s_d, _ = apply_block_hadamard(
                    d_2d, group_size=cfg.rht_dgrad, random_signs=cfg.random_rht
                )
                wt_rot, _, _ = apply_block_hadamard(
                    weight.t().contiguous(), group_size=cfg.rht_dgrad, random_signs=False, signs=s_d
                )
                dq_rot = nvfp4_quantize_1d(d_rot, stochastic_rounding=cfg.grad_sr)
                wtq_rot = nvfp4_quantize_1d(wt_rot, stochastic_rounding=False)
                gx_2d = torch.matmul(dq_rot.float(), wtq_rot.float().t()).to(x_2d.dtype)
            else:
                dq = nvfp4_quantize_1d(d_2d, stochastic_rounding=cfg.grad_sr)
                if cfg.weight_2d:
                    # 2D weight scaling is symmetric across row/col -> W_tilde == W_hat!
                    wq_bwd = nvfp4_quantize_2d(weight)
                else:
                    # 1D scaling along N (rows of W^T are columns of W, reduce along N)
                    wq_bwd = nvfp4_quantize_1d(weight.t().contiguous(), stochastic_rounding=False).t()
                gx_2d = torch.matmul(dq.float(), wq_bwd.float()).to(x_2d.dtype)
        else:
            gx_2d = torch.matmul(d_2d.float(), weight.float()).to(x_2d.dtype)

        # 2) Wgrad: G_W = D^T @ X  (reduction over M = tokens)
        if cfg.quant_wgrad:
            dt = d_2d.t().contiguous()  # [N, M]
            xt = x_2d.t().contiguous()  # [K, M]
            if cfg.rht_wgrad > 0:
                dt_rot, s_w, _ = apply_block_hadamard(
                    dt, group_size=cfg.rht_wgrad, random_signs=cfg.random_rht
                )
                xt_rot, _, _ = apply_block_hadamard(
                    xt, group_size=cfg.rht_wgrad, random_signs=False, signs=s_w
                )
                dtq_rot = nvfp4_quantize_1d(dt_rot, stochastic_rounding=cfg.grad_sr)
                xtq_rot = nvfp4_quantize_1d(xt_rot, stochastic_rounding=False)
                gw = torch.matmul(dtq_rot.float(), xtq_rot.float().t()).to(weight.dtype)
            else:
                dtq = nvfp4_quantize_1d(dt, stochastic_rounding=cfg.grad_sr)
                xtq = nvfp4_quantize_1d(xt, stochastic_rounding=False)
                gw = torch.matmul(dtq.float(), xtq.float().t()).to(weight.dtype)
        else:
            gw = torch.matmul(d_2d.t().float(), x_2d.float()).to(weight.dtype)

        gb = d_2d.float().sum(dim=0).to(weight.dtype) if ctx.has_bias else None
        return gx_2d.reshape(ctx.x_shape), gw, gb, None


def nvfp4_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    cfg: Optional[NVFP4GemmConfig] = None,
) -> torch.Tensor:
    if cfg is None:
        cfg = NVFP4GemmConfig()
    return _NVFP4LinearFn.apply(x, weight, bias, cfg)


class NVFP4SimulatedLinear(nn.Module):
    """Drop-in simulated NVFP4 linear module matching 3-GEMM training semantics."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        cfg: Optional[NVFP4GemmConfig] = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.cfg = cfg or NVFP4GemmConfig()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nvfp4_linear(x, self.weight, self.bias, self.cfg)


# ---------------------------------------------------------------------------
# THD pad32 helper for SM120 TE wgrad_gemm (M % 32 == 0)
# ---------------------------------------------------------------------------
def pack_batch_pad32(
    batch: dict,
    tok: Dict[str, int],
    device: str | torch.device = "cuda",
    *,
    pad_prefix: bool = True,
    pad_action: bool = False,
) -> dict:
    """Pack a LIBERO-10 collated batch into WallOssMcore THD inputs with M % 32 == 0 alignment.

    Appends trailing isolated dummy document tokens so:
      - real tokens never attend to dummy tokens under causal attention;
      - dummy action tokens (if pad_action=True) are zeroed out via flow_loss_mask.
    """
    from wall_mcore.data import pack_batch

    if pad_action:
        # Pad action_chunk & dof_mask along action_horizon so B * H_pad % 32 == 0
        b_size, h_real, act_dim = batch["action_chunk"].shape
        h_pad = h_real
        while (b_size * h_pad) % 32 != 0:
            h_pad += 1
        if h_pad > h_real:
            batch = dict(batch)
            extra_h = h_pad - h_real
            batch["action_chunk"] = F.pad(batch["action_chunk"], (0, 0, 0, extra_h))
            batch["dof_mask"] = F.pad(batch["dof_mask"], (0, 0, 0, extra_h))
            # Extend input_ids / attention_mask / moe_token_types with dummy action tokens
            # at the trailing end (Wait: they will be placed in an isolated trailing doc below!)
            flow_mask = torch.cat(
                [
                    torch.ones((b_size, h_real), dtype=torch.float32),
                    torch.zeros((b_size, extra_h), dtype=torch.float32),
                ],
                dim=1,
            )
            batch["flow_loss_mask"] = flow_mask
            # Append dummy action tokens ONLY as placeholders in input_ids/am/tt, then isolate them in cu_all
            out_real = pack_batch(
                {k: v for k, v in batch.items() if k != "flow_loss_mask"},
                tok,
                device=device,
            )
            # Note: out_real packed b_size * h_real real action tokens, and action_preprocessor
            # on padded action_chunk will emit b_size * h_pad = T_a_pad rows!
            # In a_emb.reshape(-1, H), sample i has [0..h_real) real and [h_real..h_pad) dummy.
            t_real = out_real["T_total"]
            dev = out_real["idx_p"].device
            pad_p = (-out_real["idx_p"].numel()) % 32 if pad_prefix else 0
            # Re-map pk_a: for sample i, real slots map to original pk_a[i*h_real:(i+1)*h_real]
            # and dummy slots map to trailing isolated document [t_real + pad_p, t_real + pad_p + b_size*extra_h)
            pk_a_real = out_real["pk_a"].view(b_size, h_real)
            dummy_pk_a = torch.arange(
                t_real + pad_p,
                t_real + pad_p + b_size * extra_h,
                device=dev,
                dtype=pk_a_real.dtype,
            ).view(b_size, extra_h)
            pk_a_full = torch.cat([pk_a_real, dummy_pk_a], dim=1).reshape(-1)

            pos_a_real = out_real["pos_a"].view(3, b_size, h_real)
            dummy_pos_a = torch.zeros((3, b_size, extra_h), device=dev, dtype=pos_a_real.dtype)
            pos_a_full = torch.cat([pos_a_real, dummy_pos_a], dim=2).reshape(3, -1)

            idx_p = out_real["idx_p"]
            pk_p = out_real["pk_p"]
            pos_p = out_real["pos_p"]
            if pad_p > 0:
                idx_p = torch.cat([idx_p, torch.zeros(pad_p, dtype=idx_p.dtype, device=dev)])
                pk_p = torch.cat([pk_p, torch.arange(t_real, t_real + pad_p, device=dev, dtype=pk_p.dtype)])
                pos_p = torch.cat([pos_p, torch.zeros((3, pad_p), dtype=pos_p.dtype, device=dev)], dim=1)

            tail = []
            if pad_p > 0:
                tail.append(t_real + pad_p)
            t_total_new = t_real + pad_p + b_size * extra_h
            tail.append(t_total_new)
            cu_all = torch.cat([out_real["cu_all"], torch.tensor(tail, dtype=torch.int32, device=dev)])
            lens = cu_all[1:] - cu_all[:-1]
            out_real.update(
                idx_p=idx_p,
                pk_p=pk_p,
                pos_p=pos_p,
                pk_a=pk_a_full,
                pos_a=pos_a_full,
                cu_all=cu_all,
                T_total=int(t_total_new),
                max_len=int(lens.max().item()),
                flow_loss_mask=flow_mask.to(dev),
            )
            return out_real

    out = pack_batch(batch, tok, device=device)
    if not pad_prefix:
        return out
    t_real = out["T_total"]
    pad_p = (-out["idx_p"].numel()) % 32
    if pad_p == 0:
        return out
    dev = out["idx_p"].device
    out["idx_p"] = torch.cat([out["idx_p"], torch.zeros(pad_p, dtype=out["idx_p"].dtype, device=dev)])
    out["pk_p"] = torch.cat([out["pk_p"], torch.arange(t_real, t_real + pad_p, device=dev, dtype=out["pk_p"].dtype)])
    out["pos_p"] = torch.cat([out["pos_p"], torch.zeros((3, pad_p), dtype=out["pos_p"].dtype, device=dev)], dim=1)
    t_new = t_real + pad_p
    out["cu_all"] = torch.cat([out["cu_all"], torch.tensor([t_new], dtype=torch.int32, device=dev)])
    out["T_total"] = int(t_new)
    out["max_len"] = int((out["cu_all"][1:] - out["cu_all"][:-1]).max().item())
    return out


# ---------------------------------------------------------------------------
# Spectral, Error-Norm, EoRA rho_k, and Gradient Diagnostic Primitives
# ---------------------------------------------------------------------------
def compute_weight_spectrum(w: torch.Tensor) -> Dict[str, float]:
    """Compute pre-quantization spectral and tail diagnostics of a 2D weight matrix."""
    wf = w.detach().float()
    if wf.ndim != 2:
        wf = wf.reshape(wf.shape[0], -1)
    s = torch.linalg.svdvals(wf)
    s_pos = s[s > 1e-12]
    s_max = float(s[0].item()) if s.numel() else 0.0
    s_min = float(s_pos[-1].item()) if s_pos.numel() else 1e-12
    kappa = s_max / max(s_min, 1e-12)
    sq_sum = float((s * s).sum().item())
    stable_rank = sq_sum / max(s_max * s_max, 1e-24)
    p = (s * s) / max(sq_sum, 1e-24)
    p = p[p > 0]
    spec_entropy = float(-(p * p.log()).sum().item())

    rms = float(wf.pow(2).mean().sqrt().item())
    crest = float(wf.abs().max().item()) / max(rms, 1e-12)
    centered = wf.double() - wf.double().mean()
    std = float(centered.std(unbiased=False).item())
    kurtosis = 0.0 if std == 0.0 else float(((centered / std).pow(4).mean()).item())
    return {
        "sigma_max": s_max,
        "sigma_min": s_min,
        "kappa": float(kappa),
        "stable_rank": float(stable_rank),
        "spectral_entropy": spec_entropy,
        "weight_crest": float(crest),
        "weight_kurtosis": float(kurtosis),
        "fro_norm": float(math.sqrt(sq_sum)),
    }


def compute_error_norms(
    w: torch.Tensor,
    w_hat: torch.Tensor,
    x_cal: Optional[torch.Tensor] = None,
    dy_cal: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute elementwise MSE, Frobenius, operator spectral, activation-weighted, and bilateral errors."""
    wf = w.detach().float()
    whf = w_hat.detach().float()
    e = whf - wf
    w_fro = float(torch.linalg.norm(wf, ord="fro").item())
    e_fro = float(torch.linalg.norm(e, ord="fro").item())
    w_spec = float(torch.linalg.norm(wf, ord=2).item())
    e_spec = float(torch.linalg.norm(e, ord=2).item())
    rel_mse = float((e.pow(2).mean() / wf.pow(2).mean().clamp(min=1e-24)).item())

    out = {
        "mse": float(e.pow(2).mean().item()),
        "rel_mse": rel_mse,
        "rel_fro": e_fro / max(w_fro, 1e-12),
        "rel_spectral": e_spec / max(w_spec, 1e-12),
    }
    if x_cal is not None:
        xf = x_cal.detach().float().reshape(-1, wf.shape[1])  # [K, d_in]
        inv_sqrt_k = 1.0 / math.sqrt(max(xf.shape[0], 1))
        # E C_x^{1/2} has identical singular values and Frobenius norm to (1/sqrt(K)) E X_cal^T
        b_err = torch.matmul(e, xf.t()) * inv_sqrt_k
        b_ref = torch.matmul(wf, xf.t()) * inv_sqrt_k
        e_act_fro = float(torch.linalg.norm(b_err, ord="fro").item())
        w_act_fro = float(torch.linalg.norm(b_ref, ord="fro").item())
        out["e_act"] = e_act_fro / max(w_act_fro, 1e-12)

        if dy_cal is not None:
            df = dy_cal.detach().float().reshape(-1, wf.shape[0])  # [K_d, d_out]
            k_min = min(xf.shape[0], df.shape[0])
            # Bilateral empirical energy E[(d_y^T E x)^2] / E[(d_y^T W x)^2]
            ex = torch.matmul(xf[:k_min], e.t())
            wx = torch.matmul(xf[:k_min], wf.t())
            bilat_e = float((df[:k_min] * ex).sum(dim=-1).pow(2).mean().sqrt().item())
            bilat_w = float((df[:k_min] * wx).sum(dim=-1).pow(2).mean().sqrt().item())
            out["e_bilateral"] = bilat_e / max(bilat_w, 1e-12)
    return out


def compute_rho_k(
    err: torch.Tensor,
    x_cal: Optional[torch.Tensor] = None,
    ranks: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
) -> Dict[int, float]:
    """Compute closed-form Eckart-Young / EoRA rank-k residual ratio rho_k = sum_{i>k} s_i^2 / sum s_i^2."""
    ef = err.detach().float()
    if x_cal is not None:
        xf = x_cal.detach().float().reshape(-1, ef.shape[1])
        mat = torch.matmul(ef, xf.t()) / math.sqrt(max(xf.shape[0], 1))
    else:
        mat = ef
    s = torch.linalg.svdvals(mat)
    sq = s * s
    total = float(sq.sum().item())
    if total <= 1e-24:
        return {int(k): 0.0 for k in ranks}
    out = {}
    for k in ranks:
        if k <= 0:
            out[0] = 1.0
        elif k >= sq.numel():
            out[int(k)] = 0.0
        else:
            out[int(k)] = float(sq[k:].sum().item() / total)
    return out


def newton_schulz_5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step Muon Newton-Schulz orthogonalization with quintic coefficients (3.4445, -4.7750, 2.0315)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g if g.dtype == torch.float64 else g.float()
    transposed = False
    if x.shape[0] > x.shape[1]:
        x = x.t()
        transposed = True
    norm = x.norm()
    if float(norm.item()) <= eps:
        return torch.zeros_like(g)
    x = x / (norm + eps)
    for _ in range(steps):
        gram = x @ x.t()
        gram2 = gram @ gram
        x = a * x + (b * gram + c * gram2) @ x
    if transposed:
        x = x.t()
    return x.to(g.dtype)


def compute_grad_zeroing_and_adamw_muon_cosine(
    g: torch.Tensor,
    g_hat: torch.Tensor,
    adam_m: Optional[torch.Tensor] = None,
    adam_v: Optional[torch.Tensor] = None,
    muon_m: Optional[torch.Tensor] = None,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    muon_momentum: float = 0.95,
) -> Dict[str, float]:
    """Measure gradient zeroing, projection gain alpha, perpendicular noise, and AdamW/Muon update cosines."""
    gf = g.detach().float()
    ghf = g_hat.detach().float()
    nz_mask = gf != 0.0
    n_nz = int(nz_mask.sum().item())
    n_newzero = int((nz_mask & (ghf == 0.0)).sum().item())
    p_newzero = float(n_newzero / max(n_nz, 1))
    native_zero_rate = float((~nz_mask).sum().item() / max(gf.numel(), 1))

    g_norm = float(gf.norm().item())
    gh_norm = float(ghf.norm().item())
    dot = float((gf * ghf).sum().item())
    cos_grad = dot / max(g_norm * gh_norm, 1e-24)
    alpha = dot / max(g_norm * g_norm, 1e-24)
    e_perp = float((ghf - alpha * gf).norm().item()) / max(g_norm, 1e-24)
    rel_err = float((ghf - gf).norm().item()) / max(g_norm, 1e-24)

    rms = float(gf.pow(2).mean().sqrt().item())
    crest = float(gf.abs().max().item()) / max(rms, 1e-24)
    centered = gf.double() - gf.double().mean()
    std = float(centered.std(unbiased=False).item())
    kurtosis = 0.0 if std == 0.0 else float(((centered / std).pow(4).mean()).item())

    # Stateful single-step AdamW update cosine
    if adam_m is None:
        m_ref = (1.0 - beta1) * gf
        m_q = (1.0 - beta1) * ghf
    else:
        am = adam_m.detach().float()
        m_ref = beta1 * am + (1.0 - beta1) * gf
        m_q = beta1 * am + (1.0 - beta1) * ghf
    if adam_v is None:
        v_ref = (1.0 - beta2) * (gf * gf)
        v_q = (1.0 - beta2) * (ghf * ghf)
    else:
        av = adam_v.detach().float()
        v_ref = beta2 * av + (1.0 - beta2) * (gf * gf)
        v_q = beta2 * av + (1.0 - beta2) * (ghf * ghf)
    upd_adam_ref = m_ref / (v_ref.sqrt() + eps)
    upd_adam_q = m_q / (v_q.sqrt() + eps)
    adam_cos = float(
        (upd_adam_ref * upd_adam_q).sum().item()
        / max(float(upd_adam_ref.norm().item() * upd_adam_q.norm().item()), 1e-24)
    )

    out = {
        "native_zero_rate": native_zero_rate,
        "p_newzero": p_newzero,
        "kurtosis": float(kurtosis),
        "crest_factor": float(crest),
        "grad_rel_err": rel_err,
        "grad_cosine": cos_grad,
        "projection_alpha": alpha,
        "e_perp": e_perp,
        "adamw_update_cosine": adam_cos,
    }

    if gf.ndim == 2 and min(gf.shape) >= 2:
        if muon_m is None:
            mm_ref = gf
            mm_q = ghf
        else:
            mm = muon_m.detach().float()
            mm_ref = muon_momentum * mm + gf
            mm_q = muon_momentum * mm + ghf
        ns_ref = newton_schulz_5(mm_ref)
        ns_q = newton_schulz_5(mm_q)
        muon_cos = float(
            (ns_ref * ns_q).sum().item()
            / max(float(ns_ref.norm().item() * ns_q.norm().item()), 1e-24)
        )
        out["muon_update_cosine"] = muon_cos
    return out


# ---------------------------------------------------------------------------
# Hardware Parity & 1/K SR Unbiasedness Self-Checks
# ---------------------------------------------------------------------------
def run_nvfp4_self_checks(seed: int = 20261211) -> Dict[str, dict]:
    """Verify deterministic TE parity (1D & 2D) on SM120 and statistical 1/K SR unbiasedness."""
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import NVFP4BlockScaling

    device = torch.device("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    x = torch.randn(128, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(128, 256, device=device, dtype=torch.bfloat16)

    parity = {}
    for mode, disable_2d in [("1d", True), ("2d", False)]:
        torch.manual_seed(seed + 7)
        lin_te = te.Linear(256, 256, bias=False, params_dtype=torch.bfloat16).to(device)
        w_init = lin_te.weight.detach().clone()

        x_te = x.detach().clone().requires_grad_(True)
        recipe = NVFP4BlockScaling(
            disable_rht=True,
            disable_stochastic_rounding=True,
            disable_2d_quantization=disable_2d,
        )
        with te.autocast(enabled=True, recipe=recipe):
            y_te = lin_te(x_te)
            y_te.backward(dy)

        x_sim = x.detach().clone().requires_grad_(True)
        w_sim = w_init.clone().requires_grad_(True)
        cfg = NVFP4GemmConfig(
            quant_fprop=True,
            quant_dgrad=True,
            quant_wgrad=True,
            weight_2d=(not disable_2d),
            grad_sr=False,
        )
        y_sim = nvfp4_linear(x_sim, w_sim, None, cfg)
        y_sim.backward(dy)

        # Elementwise quantizer dequantize parity against TE's own NVFP4Quantizer
        qx_te = lin_te.quantizers["scaling_fwd"][0](x.detach()).dequantize()
        qx_sim = nvfp4_quantize_1d(x.detach(), stochastic_rounding=False)
        x_exact = float((qx_te == qx_sim).float().mean().item())

        qw_te = lin_te.quantizers["scaling_fwd"][1](w_init).dequantize()
        qw_sim = (
            nvfp4_quantize_1d(w_init, stochastic_rounding=False)
            if disable_2d
            else nvfp4_quantize_2d(w_init, stochastic_rounding=False)
        )
        w_exact = float((qw_te == qw_sim).float().mean().item())

        y_rel = float((y_sim.float() - y_te.float()).norm().item() / max(float(y_te.float().norm().item()), 1e-12))
        dx_rel = float(
            (x_sim.grad.float() - x_te.grad.float()).norm().item() / max(float(x_te.grad.float().norm().item()), 1e-12)
        )
        dw_rel = float(
            (w_sim.grad.float() - lin_te.weight.grad.float()).norm().item()
            / max(float(lin_te.weight.grad.float().norm().item()), 1e-12)
        )
        parity[mode] = {
            "x_dequant_exact_frac": x_exact,
            "w_dequant_exact_frac": w_exact,
            "y_rel_diff": y_rel,
            "dx_rel_diff": dx_rel,
            "dw_rel_diff": dw_rel,
        }

    # Statistical 1/K SR unbiasedness sweep (both pure E2M1 SR and two-level FP8-scale-rounded NVFP4 SR)
    torch.manual_seed(seed + 19)
    g = torch.randn(64, 64, device=device, dtype=torch.float32) * 0.35
    g[:, 0] *= 15.0  # outlier column
    gb = g.view(64, 4, 16)
    pure_scale = gb.abs().amax(dim=-1, keepdim=True) / E2M1_MAX
    g_scaled = torch.where(pure_scale > 0, gb / pure_scale, torch.zeros_like(gb))

    k_list = [1, 4, 16, 64, 256]
    pure_sr_mse_by_k = {}
    nvfp4_sr_mse_by_k = {}
    rtn_mse = float((nvfp4_quantize_1d(g, stochastic_rounding=False) - g).pow(2).mean().item())
    n_trials = 8
    for k in k_list:
        errs_pure, errs_nv = [], []
        for _ in range(n_trials):
            acc_p = torch.zeros_like(g)
            acc_n = torch.zeros_like(g)
            for _ in range(k):
                acc_p += (quantize_e2m1_sr(g_scaled) * pure_scale).view(64, 64)
                acc_n += nvfp4_quantize_1d(g, stochastic_rounding=True)
            errs_pure.append(float((acc_p / float(k) - g).pow(2).mean().item()))
            errs_nv.append(float((acc_n / float(k) - g).pow(2).mean().item()))
        pure_sr_mse_by_k[str(k)] = float(np.mean(errs_pure))
        nvfp4_sr_mse_by_k[str(k)] = float(np.mean(errs_nv))

    ks_log = np.log(np.array(k_list, dtype=np.float64))
    slope_pure = float(np.polyfit(ks_log, np.log(np.array([pure_sr_mse_by_k[str(k)] for k in k_list])), 1)[0])
    slope_nv = float(np.polyfit(ks_log, np.log(np.array([nvfp4_sr_mse_by_k[str(k)] for k in k_list])), 1)[0])
    sr_check = {
        "rtn_mse": rtn_mse,
        "pure_e2m1_sr_mse_by_k": pure_sr_mse_by_k,
        "pure_e2m1_log_log_slope": slope_pure,
        "two_level_nvfp4_sr_mse_by_k": nvfp4_sr_mse_by_k,
        "two_level_nvfp4_log_log_slope": slope_nv,
    }
    return {"te_parity": parity, "sr_unbiasedness": sr_check}


if __name__ == "__main__":
    import json
    res = run_nvfp4_self_checks()
    print(json.dumps(res, indent=2))
