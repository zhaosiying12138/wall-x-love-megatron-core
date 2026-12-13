"""Experiment 2: Progressive NVFP4 Loss-Gap Compression Recipes on wall-oss-0.5-T4 (Part A)
and Controlled Dual-Head CE vs Flow-Matching Metric Comparison (Part B).
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import contextlib
import gc
import itertools
import json
import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nvfp4.nvfp4_quant import (
    NVFP4GemmConfig,
    NVFP4SimulatedLinear,
    nvfp4_quantize_1d,
    nvfp4_quantize_2d,
    pack_batch_pad32,
)
from nvfp4.walloss_utils import (
    build_walloss_model,
    evaluate_walloss_crn,
    load_walloss_data,
    make_crn_batches,
)

RESULTS_DIR = os.environ.get("WXLM_NVFP4_RESULTS", str(_REPO_ROOT / "results" / "nvfp4"))
OUT_PATH = os.path.join(RESULTS_DIR, "exp2_loss_gap_recipes.json")


@contextlib.contextmanager
def _wrap_module_autocast(mod: nn.Module, recipe_fn):
    import transformer_engine.pytorch as te

    orig_fwd = mod.forward

    def wrapped(*args, **kwargs):
        rec = recipe_fn()
        if rec is None:
            return orig_fwd(*args, **kwargs)
        with te.autocast(enabled=True, recipe=rec):
            return orig_fwd(*args, **kwargs)

    mod.forward = wrapped
    try:
        yield
    finally:
        mod.forward = orig_fwd


class _ToggleAutocastCtx:
    """Mutable context manager for MoTLayer.fp8_p / VitBlock.fp8 supporting BF16 cool-down."""

    def __init__(self, recipe, enabled: bool = True):
        self.recipe = recipe
        self.enabled = enabled
        self._ctx = None

    def __enter__(self):
        if self.enabled and self.recipe is not None:
            import transformer_engine.pytorch as te

            self._ctx = te.autocast(enabled=True, recipe=self.recipe)
            return self._ctx.__enter__()
        self._ctx = None
        return None

    def __exit__(self, exc_type, exc, tb):
        if self._ctx is not None:
            ret = self._ctx.__exit__(exc_type, exc, tb)
            self._ctx = None
            return ret
        return False


def _configure_recipe_on_model(model, recipe_name: str):
    """Apply native TE NVFP4BlockScaling recipe onto WallOssMcore layers and return toggle handles."""
    from transformer_engine.common.recipe import NVFP4BlockScaling

    if recipe_name == "bf16_baseline":
        return [], False

    naive = (recipe_name == "te_nvfp4_naive_prefix_vit")
    rec = NVFP4BlockScaling(
        disable_rht=True,
        disable_stochastic_rounding=naive,
        disable_2d_quantization=naive,
    )
    handles: List[_ToggleAutocastCtx] = []

    if recipe_name in ("te_nvfp4_naive_prefix_vit", "te_nvfp4_sr2d_prefix_vit", "te_nvfp4_all_mot_pad32"):
        for lyr in model.layers:
            ctx = _ToggleAutocastCtx(rec, enabled=True)
            lyr.fp8_p = ctx
            handles.append(ctx)
        for blk in model.visual.blocks:
            ctx = _ToggleAutocastCtx(rec, enabled=True)
            blk.fp8 = ctx
            handles.append(ctx)

        pad_action = (recipe_name == "te_nvfp4_all_mot_pad32")
        if pad_action:
            import transformer_engine.pytorch as te

            for lyr in model.layers:
                for sub_name in ("a_qkv", "a_proj", "a_mlp"):
                    sub = getattr(lyr, sub_name)
                    orig = sub.forward

                    def make_w(fn):
                        def _w(*a, **kw):
                            with te.autocast(enabled=True, recipe=rec):
                                return fn(*a, **kw)
                        return _w

                    sub.forward = make_w(orig)
        return handles, pad_action

    if recipe_name in ("te_nvfp4_mixed_optimal", "te_nvfp4_mixed_annealed"):
        # Keep visual.patch_w, visual.blocks[0], visual.merger_*, layers[0].p_qkv, a_*, ActionProcessor, embed in BF16/FP32.
        # Quantize visual.blocks[1..3] (12 linears) + layers[0].{p_proj, p_mlp} + layers[1..3].{p_qkv, p_proj, p_mlp} (15 linears)
        import transformer_engine.pytorch as te

        state = {"enabled": True}
        for b_idx in range(1, len(model.visual.blocks)):
            ctx = _ToggleAutocastCtx(rec, enabled=True)
            model.visual.blocks[b_idx].fp8 = ctx
            handles.append(ctx)
        for l_idx in range(1, len(model.layers)):
            ctx = _ToggleAutocastCtx(rec, enabled=True)
            model.layers[l_idx].fp8_p = ctx
            handles.append(ctx)

        # Layer 0: only p_proj and p_mlp (keep p_qkv in BF16)
        for sub_name in ("p_proj", "p_mlp"):
            sub = getattr(model.layers[0], sub_name)
            orig = sub.forward

            def make_w(fn):
                def _w(*a, **kw):
                    if state["enabled"]:
                        with te.autocast(enabled=True, recipe=rec):
                            return fn(*a, **kw)
                    return fn(*a, **kw)
                return _w

            sub.forward = make_w(orig)

        return (handles, state), False

    raise ValueError(f"Unknown recipe: {recipe_name}")


def _run_one_walloss_recipe(
    recipe_name: str,
    data: dict,
    val_batches: List[dict],
    train_microbatches: List[dict],
    *,
    num_steps: int = 150,
    accum_steps: int = 4,
    eval_every: int = 30,
    seed: int = 20261211,
    bf16_cache_by_step: Optional[Dict[int, dict]] = None,
) -> Tuple[dict, Optional[Dict[int, dict]]]:
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from wall_mcore.training import LambdaLRSchedule, get_optimizer, warmup_cosine_lr_lambda, make_ddp

    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model, opts, _ = build_walloss_model(data)
    tok = data["tok"]
    cfg_ret, pad_action = _configure_recipe_on_model(model, recipe_name)

    ddp = make_ddp(model, opts, grad_reduce_fp32=True)
    opt, _ = get_optimizer(
        ddp,
        optimizer="adam",
        lr=5e-5,
        weight_decay=1e-8,
        betas=(0.9, 0.95),
        eps=1e-8,
        clip_grad=1.0,
        grad_reduce_fp32=True,
    )
    sched = LambdaLRSchedule(
        opt,
        warmup_cosine_lr_lambda(
            num_warmup=max(1, int(0.1 * num_steps)),
            num_training=num_steps,
            end_ratio=0.1,
        ),
    )

    eval_history = []
    train_loss_curve = []
    anneal_step = int(0.8 * num_steps)  # step 120 for 150-step run
    out_caches: Dict[int, dict] = {}

    # Evaluate step 0
    ref0 = bf16_cache_by_step.get(0) if bf16_cache_by_step else None
    m0, cache0 = evaluate_walloss_crn(
        model,
        val_batches,
        tok,
        pad_prefix=True,
        pad_action=pad_action,
        ref_cache=ref0,
        ode_batches=8,
    )
    eval_history.append({"step": 0, "phase": "bf16" if recipe_name == "bf16_baseline" else "nvfp4", **m0})
    if recipe_name == "bf16_baseline":
        out_caches[0] = cache0

    step_times = []
    mb_idx = 0
    for step in range(1, num_steps + 1):
        # Precision cool-down for annealed recipe
        if recipe_name == "te_nvfp4_mixed_annealed" and step == anneal_step + 1:
            handles, state = cfg_ret
            for h in handles:
                h.enabled = False
            state["enabled"] = False

        t_step0 = time.perf_counter()
        ddp.zero_grad_buffer()
        opt.zero_grad()
        step_loss_acc = 0.0

        for m in range(accum_steps):
            raw_b = train_microbatches[mb_idx % len(train_microbatches)]
            mb_idx += 1
            pb = pack_batch_pad32(raw_b, tok, device="cuda", pad_prefix=True, pad_action=pad_action)
            # Fixed CRN per-(step, micro) seed so BF16 and every NVFP4 recipe see identical noise
            mb_seed = seed + 50000 + step * 16 + m
            torch.manual_seed(mb_seed)
            torch.cuda.manual_seed_all(mb_seed)
            with (contextlib.nullcontext() if m == accum_steps - 1 else ddp.no_sync()):
                out = ddp(pb)
                loss = out["loss"] / float(accum_steps)
                loss.backward()
            step_loss_acc += float(out["flow_loss"].detach().item()) / float(accum_steps)
            del out, loss, pb

        finalize_model_grads([ddp])
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t_step0)
        train_loss_curve.append({"step": step, "train_flow_loss": step_loss_acc})

        if step % eval_every == 0 or step == num_steps:
            phase = (
                "bf16_anneal"
                if (recipe_name == "te_nvfp4_mixed_annealed" and step > anneal_step)
                else ("bf16" if recipe_name == "bf16_baseline" else "nvfp4")
            )
            ref_k = bf16_cache_by_step.get(step) if bf16_cache_by_step else None
            mk, ck = evaluate_walloss_crn(
                model,
                val_batches,
                tok,
                pad_prefix=True,
                pad_action=pad_action,
                ref_cache=ref_k,
                ode_batches=8,
            )
            if recipe_name == "bf16_baseline":
                out_caches[step] = ck
            eval_history.append({"step": step, "phase": phase, **mk})
            print(
                f"[exp2A][{recipe_name:26s}] step={step:3d}/{num_steps} "
                f"flow={mk['flow_loss']:.5f} v_hi={mk['v_mse_by_t_bucket']['t_075_100']:.4f} "
                f"ode_l2={mk['ode_10step_l2_vs_bf16']:.5f} mae={mk['ode_10step_mae_vs_gt']:.5f}",
                flush=True,
            )

    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    mean_step_sec = float(np.mean(step_times[5:])) if len(step_times) > 5 else float(np.mean(step_times))
    final_eval = eval_history[-1]

    summary = {
        "recipe": recipe_name,
        "pad_action": pad_action,
        "peak_vram_mib": peak_vram_mib,
        "mean_step_sec": mean_step_sec,
        "final_eval": final_eval,
        "eval_history": eval_history,
        "train_loss_curve_every10": [x for x in train_loss_curve if x["step"] % 10 == 0],
    }

    del sched, opt, ddp, model
    return summary, (out_caches if recipe_name == "bf16_baseline" else None)


# ---------------------------------------------------------------------------
# Part B: Controlled Dual-Head CE + Flow-Matching Proxy (300 steps)
# ---------------------------------------------------------------------------
class DualHeadBlock(nn.Module):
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


class DualHeadProxyModel(nn.Module):
    """Compact 4-layer Transformer (d=512, ffn=1536) jointly predicting Next-Token CE and Flow Velocity."""

    def __init__(
        self,
        *,
        vocab: int = 256,
        d: int = 512,
        n_heads: int = 8,
        ffn: int = 1536,
        n_layers: int = 4,
        act_dim: int = 8,
        act_horizon: int = 8,
        quant_mode: str = "bf16",
    ):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.act_dim = act_dim
        self.act_horizon = act_horizon
        self.quant_mode = quant_mode

        self.tok_emb = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(128, d)
        self.act_in = nn.Linear(act_dim + 16, d, bias=False)

        if quant_mode == "bf16":
            lin_cls = nn.Linear
            lin_kw = {"dtype": torch.bfloat16}
        else:
            if quant_mode == "naive":
                cfg = NVFP4GemmConfig(weight_2d=False, grad_sr=False, rht_wgrad=0)
            elif quant_mode == "sr2d":
                cfg = NVFP4GemmConfig(weight_2d=True, grad_sr=True, rht_wgrad=0)
            elif quant_mode == "mixed_rht":
                cfg = NVFP4GemmConfig(weight_2d=True, grad_sr=True, rht_wgrad=16, random_rht=False)
            else:
                raise ValueError(quant_mode)
            lin_cls = NVFP4SimulatedLinear
            lin_kw = {"cfg": cfg, "dtype": torch.bfloat16}

        self.blocks = nn.ModuleList([DualHeadBlock(d, n_heads, ffn, lin_cls, lin_kw) for _ in range(n_layers)])
        self.ln_f = nn.RMSNorm(d)
        self.ce_head = nn.Linear(d, vocab, bias=False)
        self.flow_head = nn.Linear(d, act_dim, bias=False)
        self.to(torch.bfloat16)
        if quant_mode in ("bf16", "mixed_rht"):
            self.tok_emb.float()
            self.ce_head.float()
            self.act_in.float()
            self.flow_head.float()

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(-math.log(1000.0) * torch.arange(8, device=t.device, dtype=torch.float32) / 8.0)
        ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([ang.sin(), ang.cos()], dim=-1)  # [B, 16]

    def forward_dual(self, tokens: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor):
        b, s = tokens.shape
        pos = torch.arange(s + self.act_horizon, device=tokens.device)
        e_tok = self.tok_emb(tokens).to(torch.bfloat16)
        te_vec = self._time_embed(t).unsqueeze(1).expand(b, self.act_horizon, -1)
        act_inp = torch.cat([x_t.float(), te_vec], dim=-1).to(self.act_in.weight.dtype)
        e_act = self.act_in(act_inp).to(torch.bfloat16)
        h = torch.cat([e_tok, e_act], dim=1) + self.pos_emb(pos).to(torch.bfloat16).unsqueeze(0)
        if self.quant_mode in ("naive", "sr2d"):
            # Simulate quantized embed in naive/sr2d
            h = nvfp4_quantize_1d(h)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        h_tok = h[:, :s, :]
        h_act = h[:, s:, :]
        logits = self.ce_head(h_tok.to(self.ce_head.weight.dtype)).float()
        v_pred = self.flow_head(h_act.to(self.flow_head.weight.dtype)).float()
        return logits, v_pred


def _sample_dual_batch(
    rng: torch.Generator,
    batch_size: int,
    seq_len: int = 32,
    act_horizon: int = 8,
    act_dim: int = 8,
    vocab: int = 256,
    device: str = "cuda",
    stratified_t: bool = False,
):
    # Structured discrete task (modular arithmetic + noisy bigram context) + coupled multi-modal continuous action
    x_tok = torch.randint(0, vocab, (batch_size, seq_len), generator=rng, device=device)
    # Next token follows structured rule with 15% stochasticity so Bayes CE > 0
    noise_tok = torch.randint(0, 4, (batch_size, seq_len - 1), generator=rng, device=device)
    for t_i in range(1, seq_len):
        x_tok[:, t_i] = (x_tok[:, t_i - 1] * 3 + (t_i % 7) + noise_tok[:, t_i - 1]) % vocab

    # Continuous target action trajectory smoothly conditioned on prefix summary
    phase = (x_tok[:, :act_horizon].float() / float(vocab)) * (2.0 * math.pi)  # [B, H]
    freq = torch.arange(1, act_dim + 1, device=device, dtype=torch.float32).view(1, 1, act_dim)
    x_1 = 0.8 * torch.sin(phase.unsqueeze(-1) * 0.5 * freq) + 0.3 * torch.cos(phase.unsqueeze(-1))

    if stratified_t:
        strata = torch.linspace(0.05, 0.95, batch_size, device=device)
        t = strata
    else:
        u1 = torch.rand((batch_size,), generator=rng, device=device).clamp(1e-4, 1.0)
        u2 = torch.rand((batch_size,), generator=rng, device=device).clamp(1e-4, 1.0)
        # Beta(1.5, 1.0) via inverse CDF u^(1/1.5)
        t = (u1.pow(1.0 / 1.5) * 0.999).clamp(0.001, 0.999)
    eps = torch.randn(x_1.shape, generator=rng, device=device, dtype=torch.float32)
    return x_tok, x_1, t, eps


def run_exp2_part_b(seed: int = 20261211, steps: int = 300) -> dict:
    device = "cuda"
    # Fixed CRN validation set (8 batches x 32 = 256 samples)
    g_val = torch.Generator(device=device).manual_seed(seed + 8888)
    val_set = [_sample_dual_batch(g_val, 32, device=device, stratified_t=True) for _ in range(8)]

    modes = ["bf16", "naive", "sr2d", "mixed_rht"]
    results = {}
    bf16_logits_cache = None
    bf16_v_cache = None
    bf16_ode_cache = None

    for mode in modes:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = DualHeadProxyModel(quant_mode=mode).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)

        g_tr = torch.Generator(device=device).manual_seed(seed + 100)
        for st in range(1, steps + 1):
            x_tok, x_1, t, eps = _sample_dual_batch(g_tr, 32, device=device, stratified_t=False)
            t_exp = t.view(-1, 1, 1)
            x_t = (1.0 - t_exp) * eps + t_exp * x_1
            v_tgt = x_1 - eps

            opt.zero_grad(set_to_none=True)
            logits, v_pred = model.forward_dual(x_tok[:, :-1], x_t, t)
            ce_loss = F.cross_entropy(logits.reshape(-1, model.vocab), x_tok[:, 1:].reshape(-1))
            x_pred = (1.0 - t_exp) * v_pred + x_t
            x_loss = F.mse_loss(x_pred, x_1)
            loss = ce_loss + 2.0 * x_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        # Evaluation
        model.eval()
        ce_list, x_list, v_preds, v_tgts, t_list, logits_list, ode_preds = [], [], [], [], [], [], []
        with torch.no_grad():
            for x_tok, x_1, t, eps in val_set:
                t_exp = t.view(-1, 1, 1)
                x_t = (1.0 - t_exp) * eps + t_exp * x_1
                v_tgt = x_1 - eps
                logits, v_pred = model.forward_dual(x_tok[:, :-1], x_t, t)
                ce_list.append(float(F.cross_entropy(logits.reshape(-1, model.vocab), x_tok[:, 1:].reshape(-1)).item()))
                x_pred = (1.0 - t_exp) * v_pred + x_t
                x_list.append(float(F.mse_loss(x_pred, x_1).item()))
                v_preds.append(v_pred.cpu())
                v_tgts.append(v_tgt.cpu())
                t_list.append(t.cpu())
                logits_list.append(logits.cpu())

                # 10-step ODE rollout
                xt_ode = eps.clone()
                ts = torch.linspace(0.0, 0.999, 11, device=device)
                for k in range(10):
                    dt = float((ts[k + 1] - ts[k]).item())
                    _, vk = model.forward_dual(x_tok[:, :-1], xt_ode, ts[k].expand(x_1.shape[0]))
                    xt_ode = xt_ode + dt * vk
                ode_preds.append(xt_ode.cpu())

        vp_all = torch.cat(v_preds, dim=0)
        vt_all = torch.cat(v_tgts, dim=0)
        t_all = torch.cat(t_list, dim=0)
        lg_all = torch.cat(logits_list, dim=0)
        ode_all = torch.cat(ode_preds, dim=0)

        v_mse_all = float((vp_all - vt_all).pow(2).mean().item())
        hi = t_all >= 0.75
        v_mse_hi = float((vp_all[hi] - vt_all[hi]).pow(2).mean().item())
        ce_mean = float(np.mean(ce_list))
        x_mean = float(np.mean(x_list))

        if mode == "bf16":
            bf16_logits_cache = lg_all
            bf16_v_cache = vp_all
            bf16_ode_cache = ode_all
            kl_vs_bf16 = 0.0
            v_cos = 1.0
            ode_l2 = 0.0
        else:
            p_t = F.softmax(bf16_logits_cache, dim=-1)
            log_p_s = F.log_softmax(lg_all, dim=-1)
            kl_vs_bf16 = float((p_t * (p_t.clamp(min=1e-12).log() - log_p_s)).sum(dim=-1).mean().item())
            v_cos = float(F.cosine_similarity(vp_all.reshape(vp_all.shape[0], -1), bf16_v_cache.reshape(vp_all.shape[0], -1), dim=-1).mean().item())
            ode_l2 = float((ode_all - bf16_ode_cache).pow(2).mean().sqrt().item())

        results[mode] = {
            "ce_loss": ce_mean,
            "perplexity": float(math.exp(min(ce_mean, 20.0))),
            "kl_div_vs_bf16": kl_vs_bf16,
            "flow_x_loss": x_mean,
            "v_mse_overall": v_mse_all,
            "v_mse_t_ge_075": v_mse_hi,
            "v_cos_vs_bf16": v_cos,
            "ode_10step_l2_vs_bf16": ode_l2,
        }
        del model, opt, sched
        gc.collect()
        torch.cuda.empty_cache()

    bf = results["bf16"]
    for mode, r in results.items():
        r["delta_ce"] = r["ce_loss"] - bf["ce_loss"]
        r["rel_ce_gap"] = r["delta_ce"] / max(bf["ce_loss"], 1e-12)
        r["delta_x_loss"] = r["flow_x_loss"] - bf["flow_x_loss"]
        r["rel_x_loss_gap"] = r["delta_x_loss"] / max(bf["flow_x_loss"], 1e-12)
        r["delta_v_mse_high_t"] = r["v_mse_t_ge_075"] - bf["v_mse_t_ge_075"]
        r["rel_v_mse_high_t_gap"] = r["delta_v_mse_high_t"] / max(bf["v_mse_t_ge_075"], 1e-12)

    return {"steps": steps, "recipes": results}


def run_exp2(seed: int = 20261211) -> dict:
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data = load_walloss_data(seed=seed, resolution=256, num_workers=2)
    data["bundle"].set_epoch(0)
    val_batches, train_it = make_crn_batches(data["bundle"].train_loader, n_val=16, seed=seed)

    num_steps = 150
    accum_steps = 4
    n_train_mb = num_steps * accum_steps
    # Materialize fixed deterministic 600 CPU training microbatches with zero overlap with val_batches
    train_microbatches = []
    for _ in range(n_train_mb):
        try:
            raw = next(train_it)
        except StopIteration:
            data["bundle"].set_epoch(0)
            train_it = iter(data["bundle"].train_loader)
            raw = next(train_it)
        train_microbatches.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in raw.items()})

    recipe_names = [
        "bf16_baseline",
        "te_nvfp4_naive_prefix_vit",
        "te_nvfp4_sr2d_prefix_vit",
        "te_nvfp4_all_mot_pad32",
        "te_nvfp4_mixed_optimal",
        "te_nvfp4_mixed_annealed",
    ]
    part_a_recipes = {}
    bf16_cache_by_step = None

    for rname in recipe_names:
        summary, caches = _run_one_walloss_recipe(
            rname,
            data,
            val_batches,
            train_microbatches,
            num_steps=num_steps,
            accum_steps=accum_steps,
            eval_every=30,
            seed=seed,
            bf16_cache_by_step=bf16_cache_by_step,
        )
        if rname == "bf16_baseline":
            bf16_cache_by_step = caches
        part_a_recipes[rname] = summary
        gc.collect()
        torch.cuda.empty_cache()

    # Compute explicit gaps vs bf16_baseline
    bf_final = part_a_recipes["bf16_baseline"]["final_eval"]
    for rname, summary in part_a_recipes.items():
        fe = summary["final_eval"]
        summary["final_gaps_vs_bf16"] = {
            "delta_flow_loss": fe["flow_loss"] - bf_final["flow_loss"],
            "rel_flow_loss_gap": (fe["flow_loss"] - bf_final["flow_loss"]) / max(bf_final["flow_loss"], 1e-12),
            "delta_v_mse_overall": fe["v_mse_overall"] - bf_final["v_mse_overall"],
            "rel_v_mse_overall_gap": (fe["v_mse_overall"] - bf_final["v_mse_overall"]) / max(bf_final["v_mse_overall"], 1e-12),
            "delta_v_mse_high_t": fe["v_mse_by_t_bucket"]["t_075_100"] - bf_final["v_mse_by_t_bucket"]["t_075_100"],
            "rel_v_mse_high_t_gap": (fe["v_mse_by_t_bucket"]["t_075_100"] - bf_final["v_mse_by_t_bucket"]["t_075_100"])
            / max(bf_final["v_mse_by_t_bucket"]["t_075_100"], 1e-12),
            "ode_10step_l2_vs_bf16": fe["ode_10step_l2_vs_bf16"],
            "ode_10step_mae_vs_gt_delta": fe["ode_10step_mae_vs_gt"] - bf_final["ode_10step_mae_vs_gt"],
        }

    del train_microbatches, val_batches, data
    gc.collect()
    torch.cuda.empty_cache()

    print("[exp2B] Running controlled Dual-Head CE vs Flow-Matching proxy (300 steps)...", flush=True)
    part_b = run_exp2_part_b(seed=seed, steps=300)

    result = {
        "meta": {
            "seed": seed,
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_sec": float(time.time() - t0),
        },
        "part_a_walloss_libero10": {
            "num_steps": num_steps,
            "batch_size": 4,
            "grad_accum": accum_steps,
            "lr": 5e-5,
            "recipes": part_a_recipes,
        },
        "part_b_dual_head_ce_vs_flow": part_b,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    res = run_exp2()
    print(f"[exp2] Saved {OUT_PATH} in {res['meta']['elapsed_sec']:.1f}s")
