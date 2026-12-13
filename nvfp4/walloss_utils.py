"""Shared WallOssMcore + LIBERO-10 utilities for CRN evaluation, 10-step ODE rollout,
and single-layer NVFP4 / TE perturbation hooks.
"""
from __future__ import annotations

import contextlib
import gc
import json
import os
import socket
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nvfp4.nvfp4_quant import (
    NVFP4GemmConfig,
    nvfp4_linear,
    nvfp4_quantize_1d,
    nvfp4_quantize_2d,
    pack_batch_pad32,
)

REPO_WXLM = str(Path(__file__).resolve().parents[1])
CFG_LIBERO = os.environ.get("WXLM_CONFIG", os.path.join(REPO_WXLM, "configs/libero_t4.yaml"))
CKPT_WALLOSS = os.environ.get("WXLM_CKPT", os.path.join(REPO_WXLM, "weights/wall-oss-0.5-T4"))

T_BUCKETS = [
    ("t_0_025", 0.0, 0.25),
    ("t_025_050", 0.25, 0.50),
    ("t_050_075", 0.50, 0.75),
    ("t_075_100", 0.75, 1.01),
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def init_walloss_env(seed: int = 20261211) -> None:
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("LOCAL_WORLD_SIZE", "1")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = str(_free_port())
    from wall_mcore.initialize import initialize_distributed

    initialize_distributed(seed)


def load_walloss_data(seed: int = 20261211, resolution: int = 256, num_workers: int = 2) -> dict:
    init_walloss_env(seed)
    from wall_mcore.data import build_data_bundle, load_recipe, token_ids

    recipe = load_recipe(
        CFG_LIBERO,
        overrides={"data.num_workers": int(num_workers)},
        resolution=resolution,
    )
    data = build_data_bundle(recipe, rank=0, world_size=1, need_process_group=False)
    data["recipe"] = recipe
    data["tok"] = token_ids(data["processor"].tokenizer)
    return data


def build_walloss_model(data: dict):
    from wall_mcore.model import McoreOpts
    from wall_mcore.training import load_model

    with open(os.path.join(CKPT_WALLOSS, "truncation_meta.json")) as f:
        meta = json.load(f)
    opts = McoreOpts(
        lm_layers=len(meta["lm_layers"]),
        vit_layers=len(meta["vit_layers"]),
        vit_fullatt=tuple(meta.get("fullatt_block_indexes", [])),
    )
    tokenizer = data["processor"].tokenizer
    model, stats = load_model(data["model_config"], opts, len(tokenizer), data["tok"], CKPT_WALLOSS)
    return model, opts, stats


def cleanup_cuda(*objs) -> None:
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def make_crn_batches(
    loader,
    n_val: int = 16,
    seed: int = 20261211,
) -> Tuple[List[dict], object]:
    """Pull n_val fixed batches from loader for CRN validation, and return the iterator
    positioned immediately after them so training batches have zero overlap with validation.
    """
    it = iter(loader)
    rng = np.random.default_rng(seed)
    val_batches = []
    base_strata = np.array([0.125, 0.375, 0.625, 0.875], dtype=np.float32)
    for i in range(n_val):
        raw = next(it)
        b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in raw.items()}
        bs = int(b["action_chunk"].shape[0])
        jitter = rng.uniform(-0.08, 0.08, size=bs).astype(np.float32)
        t_vals = np.clip(base_strata[:bs] + jitter, 0.02, 0.995)
        b["sample_time"] = torch.from_numpy(t_vals)
        # Store deterministic noise seed per batch for CRN ActionProcessor.forward
        b["_crn_seed"] = int(seed + 1000 + i)
        val_batches.append(b)
    return val_batches, it


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xn.to(x.dtype)) * weight


def forward_with_crn_velocity(
    model,
    raw_batch: dict,
    tok: Dict[str, int],
    *,
    pad_prefix: bool = True,
    pad_action: bool = False,
    device: str = "cuda",
) -> Tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run WallOssMcore.forward with deterministic CRN noise and return:
    (out_dict, v_pred_real [B, H, 26], v_target_real [B, H, 26], dof_mask_real [B, H, 26], sample_time [B]).
    """
    b_size, h_real, act_dim = raw_batch["action_chunk"].shape
    pb = pack_batch_pad32(raw_batch, tok, device=device, pad_prefix=pad_prefix, pad_action=pad_action)
    pb["return_hidden"] = True

    crn_seed = int(raw_batch.get("_crn_seed", 20261211))
    h_pad = pb["action_chunk"].shape[1]
    if h_pad > h_real:
        # Generate noise with exact unpadded [B, H_real, act_dim] shape under crn_seed, then pad to H_pad
        torch.manual_seed(crn_seed)
        torch.cuda.manual_seed_all(crn_seed)
        noise_real = torch.randn((b_size, h_real, act_dim), device=device, dtype=torch.float32)
        noise_padded = F.pad(noise_real, (0, 0, 0, h_pad - h_real))
        orig_randn_like = torch.randn_like

        def _fixed_randn_like(t, *a, **kw):
            if t.shape == (b_size, h_pad, act_dim):
                return noise_padded.to(dtype=t.dtype, device=t.device)
            return orig_randn_like(t, *a, **kw)

        torch.randn_like = _fixed_randn_like
        try:
            out = model(pb)
        finally:
            torch.randn_like = orig_randn_like
    else:
        torch.manual_seed(crn_seed)
        torch.cuda.manual_seed_all(crn_seed)
        out = model(pb)

    ap = model.action_preprocessor
    h_a = out["hidden_a"]  # [B*H_pad, aH]
    with torch.no_grad():
        v_pred_all = ap.action_proj_back(h_a[:, : ap.action_hidden_size].float())
        h_pad = v_pred_all.shape[0] // b_size
        v_pred_real = v_pred_all.view(b_size, h_pad, act_dim)[:, :h_real, :]
        # Reconstruct exact noise drawn by ActionProcessor.forward using stored noisy_action & time_expanded
        # noisy_action = (1-t)*noise + t*x_1  => flow = x_1 - noise = (x_1 - noisy_action)/(1-t)
        t_exp = ap.time_expanded[:, :h_real, :]
        x1 = pb["action_chunk"][:, :h_real, :].float()
        noisy = ap.noisy_action[:, :h_real, :].float()
        v_target_real = (x1 - noisy) / (1.0 - t_exp).clamp(min=1e-6)
        dof_real = pb["dof_mask"][:, :h_real, :].float()
    return out, v_pred_real, v_target_real, dof_real, pb["sample_time"].float()


def ode_rollout_10step(
    model,
    raw_batch: dict,
    tok: Dict[str, int],
    *,
    num_steps: int = 10,
    pad_prefix: bool = True,
    pad_action: bool = False,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run deterministic 10-step Euler ODE integration from shared CRN eps_0 over t in [0, 0.999].

    Returns (x_1_pred [B, H_real, 26], x_1_gt [B, H_real, 26], dof_mask_real [B, H_real, 26]).
    """
    from megatron.core.packed_seq_params import PackedSeqParams

    b_size, h_real, act_dim = raw_batch["action_chunk"].shape
    pb = pack_batch_pad32(raw_batch, tok, device=device, pad_prefix=pad_prefix, pad_action=pad_action)
    h_pad = pb["action_chunk"].shape[1]

    crn_seed = int(raw_batch.get("_crn_seed", 20261211)) + 7777
    g_cpu = torch.Generator(device="cpu").manual_seed(crn_seed)
    x_t = torch.randn((b_size, h_real, act_dim), generator=g_cpu, dtype=torch.float32).to(device)
    if h_pad > h_real:
        x_t_pad = F.pad(x_t, (0, 0, 0, h_pad - h_real))
    else:
        x_t_pad = x_t

    H = model.cfg_p.hidden_size
    ap = model.action_preprocessor
    times = ap.get_inference_times(num_steps, device=device, dtype=torch.float32)

    with torch.no_grad():
        if "psp_win" not in pb:
            pb["psp_win"] = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=pb["cu_win"],
                cu_seqlens_kv=pb["cu_win"],
                max_seqlen_q=pb["max_win"],
                max_seqlen_kv=pb["max_win"],
            )
            pb["psp_img"] = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=pb["cu_img"],
                cu_seqlens_kv=pb["cu_img"],
                max_seqlen_q=pb["max_img"],
                max_seqlen_kv=pb["max_img"],
            )
        img = model.visual(
            pb["pixel_values"], pb["vit_pos"], pb["win_idx"], pb["win_inv"], pb["psp_win"], pb["psp_img"]
        )
        emb = model.embed(pb["input_ids"].reshape(1, -1)).reshape(-1, H)
        emb = emb.index_copy(0, pb["image_pos"], img.to(emb.dtype))
        propri = ap.proprioception_proj(
            pb["proprioception"], None, pb["agent_pos_mask"], use_history=pb["proprioception"].shape[1] > 1
        )
        emb = emb.index_copy(0, pb["propri_pos"], propri[:, 0, :H].to(emb.dtype))
        x_p_init = emb[pb["idx_p"]].unsqueeze(1)
        idx_p, idx_a, T = pb["pk_p"], pb["pk_a"], pb["T_total"]
        rope_p, rope_a = model.rope_p(pb["pos_p"]), model.rope_a(pb["pos_a"])
        psp = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=pb["cu_all"],
            cu_seqlens_kv=pb["cu_all"],
            max_seqlen_q=pb["max_len"],
            max_seqlen_kv=pb["max_len"],
        )

        for k in range(num_steps):
            t_cur = times[k].expand(b_size)
            dt = float((times[k + 1] - times[k]).item())
            a_emb, _ = ap.step(t_cur, x_t_pad, pb["dof_mask"])
            x_p = x_p_init
            x_a = a_emb.reshape(-1, a_emb.shape[-1])[:, : model.action_hidden].unsqueeze(1).to(x_p.dtype)
            for layer in model.layers:
                x_p, x_a = layer(x_p, x_a, idx_p, idx_a, T, rope_p, rope_a, psp)
            h_a = model.a_norm(x_a).squeeze(1)
            v_pred = ap.action_proj_back(h_a[:, : ap.action_hidden_size].float()).view(b_size, h_pad, act_dim)
            x_t_pad = x_t_pad + dt * v_pred

    x1_pred = x_t_pad[:, :h_real, :]
    x1_gt = pb["action_chunk"][:, :h_real, :].float()
    dof_real = pb["dof_mask"][:, :h_real, :].float()
    return x1_pred, x1_gt, dof_real


def evaluate_walloss_crn(
    model,
    val_batches: List[dict],
    tok: Dict[str, int],
    *,
    pad_prefix: bool = True,
    pad_action: bool = False,
    ref_cache: Optional[dict] = None,
    ode_batches: int = 4,
    autocast_ctx_factory=None,
) -> Tuple[dict, dict]:
    """Evaluate CRN flow_loss, stratified v_mse, cosine vs BF16, and 10-step ODE rollout metrics.

    Returns (metrics_dict, cache_dict_for_reference_bf16).
    """
    was_training = model.training
    model.eval()
    flow_losses = []
    v_preds, v_targets, dofs, t_all = [], [], [], []
    ode_preds, ode_gts, ode_dofs = [], [], []

    ctx_fn = autocast_ctx_factory if autocast_ctx_factory is not None else contextlib.nullcontext
    with torch.no_grad():
        for i, rb in enumerate(val_batches):
            with ctx_fn():
                out, vp, vt, dof, t_b = forward_with_crn_velocity(
                    model, rb, tok, pad_prefix=pad_prefix, pad_action=pad_action
                )
            flow_losses.append(float(out["flow_loss"].item()))
            v_preds.append(vp.cpu())
            v_targets.append(vt.cpu())
            dofs.append(dof.cpu())
            t_all.append(t_b.cpu())
            if i < ode_batches:
                with ctx_fn():
                    xp, xgt, xdof = ode_rollout_10step(
                        model, rb, tok, num_steps=10, pad_prefix=pad_prefix, pad_action=pad_action
                    )
                ode_preds.append(xp.cpu())
                ode_gts.append(xgt.cpu())
                ode_dofs.append(xdof.cpu())

    vp_cat = torch.cat(v_preds, dim=0)       # [N_val, H, 26]
    vt_cat = torch.cat(v_targets, dim=0)
    dof_cat = torch.cat(dofs, dim=0)
    t_cat = torch.cat(t_all, dim=0)          # [N_val]

    sq_err = (vp_cat - vt_cat).pow(2) * dof_cat
    v_mse_overall = float(sq_err.sum().item() / max(float(dof_cat.sum().item()), 1e-12))

    v_mse_buckets = {}
    for bname, lo, hi in T_BUCKETS:
        mask = (t_cat >= lo) & (t_cat < hi)
        if mask.any():
            num = float(sq_err[mask].sum().item())
            den = float(dof_cat[mask].sum().item())
            v_mse_buckets[bname] = num / max(den, 1e-12)
        else:
            v_mse_buckets[bname] = 0.0

    # ODE metrics vs GT
    if ode_preds:
        op_cat = torch.cat(ode_preds, dim=0)
        og_cat = torch.cat(ode_gts, dim=0)
        od_cat = torch.cat(ode_dofs, dim=0)
        abs_err = (op_cat - og_cat).abs() * od_cat
        ode_mae_vs_gt = float(abs_err.sum().item() / max(float(od_cat.sum().item()), 1e-12))
        per_dof = {
            "pos": float(abs_err[..., 0:3].sum().item() / max(float(od_cat[..., 0:3].sum().item()), 1e-12)),
            "rot": float(abs_err[..., 3:6].sum().item() / max(float(od_cat[..., 3:6].sum().item()), 1e-12)),
            "gripper": float(abs_err[..., 6:7].sum().item() / max(float(od_cat[..., 6:7].sum().item()), 1e-12)),
        }
    else:
        op_cat = None
        ode_mae_vs_gt = 0.0
        per_dof = {"pos": 0.0, "rot": 0.0, "gripper": 0.0}

    # Comparison against BF16 reference teacher outputs
    if ref_cache is not None:
        vp_ref = ref_cache["v_preds"]
        vp_m = (vp_cat * dof_cat).reshape(vp_cat.shape[0], -1)
        vr_m = (vp_ref * dof_cat).reshape(vp_ref.shape[0], -1)
        cos_per_sample = F.cosine_similarity(vp_m, vr_m, dim=-1)
        v_cos_vs_bf16 = float(cos_per_sample.mean().item())
        v_rel_l2_vs_bf16 = float(
            (vp_m - vr_m).norm().item() / max(float(vr_m.norm().item()), 1e-12)
        )
        if op_cat is not None and ref_cache.get("ode_preds") is not None:
            op_ref = ref_cache["ode_preds"]
            ode_l2_vs_bf16 = float(
                ((op_cat - op_ref) * od_cat).pow(2).sum().sqrt().item()
                / max(float((od_cat.sum() / 7.0).sqrt().item()), 1e-12)
            )
            ode_rel_l2_vs_bf16 = float(
                ((op_cat - op_ref) * od_cat).norm().item()
                / max(float((op_ref * od_cat).norm().item()), 1e-12)
            )
        else:
            ode_l2_vs_bf16 = 0.0
            ode_rel_l2_vs_bf16 = 0.0
    else:
        v_cos_vs_bf16 = 1.0
        v_rel_l2_vs_bf16 = 0.0
        ode_l2_vs_bf16 = 0.0
        ode_rel_l2_vs_bf16 = 0.0

    metrics = {
        "flow_loss": float(np.mean(flow_losses)),
        "v_mse_overall": v_mse_overall,
        "v_mse_by_t_bucket": v_mse_buckets,
        "v_cos_vs_bf16": v_cos_vs_bf16,
        "v_rel_l2_vs_bf16": v_rel_l2_vs_bf16,
        "ode_10step_l2_vs_bf16": ode_l2_vs_bf16,
        "ode_10step_rel_l2_vs_bf16": ode_rel_l2_vs_bf16,
        "ode_10step_mae_vs_gt": ode_mae_vs_gt,
        "ode_per_dof_mae": per_dof,
    }
    cache = {"v_preds": vp_cat, "ode_preds": op_cat}
    if was_training:
        model.train()
    return metrics, cache


@contextlib.contextmanager
def patch_single_layer_nvfp4(
    model,
    layer_name: str,
    cfg: NVFP4GemmConfig,
):
    """Temporarily replace ONE named layer in WallOssMcore with simulated NVFP4 forward/backward."""
    from megatron.core.extensions.transformer_engine import (
        TELayerNormColumnParallelLinear,
        TERowParallelLinear,
    )

    if layer_name == "visual.patch_w":
        orig_w = model.visual.patch_w.data.clone()
        # Wrap visual.forward to quantize patch_w + patches via nvfp4_linear
        orig_fwd = model.visual.forward

        def wrapped_visual(patches, vit_pos, win_idx, win_inv, psp_win, psp_img):
            hidden = model.visual.patch_w.shape[0]
            x = nvfp4_linear(patches.to(model.visual.patch_w.dtype), model.visual.patch_w.view(hidden, -1), None, cfg)
            x = x.view(-1, model.visual.merge, x.shape[-1])[win_idx].reshape(-1, x.shape[-1]).unsqueeze(1)
            emb = model.visual.rope(vit_pos[1:])
            for i, blk in enumerate(model.visual.blocks):
                x = blk(x, emb, psp_img if i in model.visual.fullatt else psp_win)
            x = model.visual.ln_q(x).reshape(-1, model.visual.merge * x.shape[-1])
            x = model.visual.merger_fc2(F.gelu(model.visual.merger_fc1(x)))
            return x[win_inv]

        model.visual.forward = wrapped_visual
        try:
            yield
        finally:
            model.visual.forward = orig_fwd
            model.visual.patch_w.data.copy_(orig_w)
        return

    if layer_name == "embed":
        orig_fwd = model.embed.forward

        def wrapped_embed(input_ids):
            w = model.embed.weight
            wq = nvfp4_quantize_2d(w) if cfg.weight_2d else nvfp4_quantize_1d(w, stochastic_rounding=False)
            w_ste = w + (wq - w).detach()
            return F.embedding(input_ids, w_ste)

        model.embed.forward = wrapped_embed
        try:
            yield
        finally:
            model.embed.forward = orig_fwd
        return

    mod = model.get_submodule(layer_name)
    orig_fwd = mod.forward

    if isinstance(mod, TELayerNormColumnParallelLinear):
        def wrapped_ln_col(x):
            xn = rms_norm(x, mod.layer_norm_weight, eps=1e-6)
            b = mod.bias if (mod.bias is not None and mod.bias.numel() > 0) else None
            out = nvfp4_linear(xn, mod.weight, b, cfg)
            return out, None
        mod.forward = wrapped_ln_col
    elif isinstance(mod, TERowParallelLinear):
        def wrapped_row(x):
            b = mod.bias if (mod.bias is not None and mod.bias.numel() > 0) else None
            out = nvfp4_linear(x, mod.weight, b, cfg)
            return out, None
        mod.forward = wrapped_row
    elif isinstance(mod, nn.Linear):
        def wrapped_lin(x):
            b = mod.bias if (mod.bias is not None and mod.bias.numel() > 0) else None
            return nvfp4_linear(x, mod.weight, b, cfg)
        mod.forward = wrapped_lin
    else:
        raise TypeError(f"Unsupported module type for {layer_name}: {type(mod)}")

    try:
        yield
    finally:
        mod.forward = orig_fwd
