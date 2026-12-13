#!/usr/bin/env python3
"""
Academic figure generator for the NVFP4 VLA training study.
Reads exclusively from results/nvfp4/*.json and outputs 13 300-DPI PNGs
into paper/nvfp4/ (or --out <dir>).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.ticker as mticker
import numpy as np


# ---------------------------------------------------------------------------
# Paths & Global Styling (Okabe-Ito / ICLR academic style)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results" / "nvfp4"
FIG_DIR = ROOT_DIR / "paper" / "nvfp4"

PALETTE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "navy": "#332288",
    "wine": "#882255",
    "gray": "#5A5A5A",
    "lightgray": "#D9D9D9",
    "dark": "#1F2937",
}

def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "mathtext.fontset": "stixsans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelcolor": PALETTE["dark"],
        "axes.edgecolor": "#4B5563",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.55,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CBD5E1",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    })


def load_json(filename: str) -> Dict[str, Any]:
    path = RESULTS_DIR / filename
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig: plt.Figure, filename: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_fig = FIG_DIR / filename
    fig.savefig(out_fig, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def e2m1_positive_levels() -> np.ndarray:
    """Compute exact IEEE-like FP4 E2M1 non-negative levels from bit patterns (e in 0..3, m in 0..1)."""
    vals = []
    for e in range(4):
        for m in range(2):
            if e == 0:
                val = 0.5 * m  # subnormal: 0.0, 0.5
            else:
                val = (1.0 + 0.5 * m) * (2.0 ** (e - 1))  # normal: 1.0,1.5,2.0,3.0,4.0,6.0
            vals.append(val)
    return np.array(sorted(vals), dtype=float)


def quantize_e2m1_rtn_scalar(x: np.ndarray, absmax: float) -> np.ndarray:
    """Apply RTN to E2M1 grid with absmax scale s = absmax / 6.0."""
    levels = e2m1_positive_levels()
    s = absmax / 6.0
    x_scaled = np.clip(np.abs(x) / s, 0.0, 6.0)
    idx = np.argmin(np.abs(x_scaled[:, None] - levels[None, :]), axis=1)
    # tie-to-even / nearest deterministic check (midpoint 0.25 -> 0 for abs < a/24)
    q_mag = levels[idx] * s
    return np.sign(x) * q_mag


# ---------------------------------------------------------------------------
# Fig 01: E2M1 Discrete Grid, a/24 Dead Zone, 3-GEMM Axes & WallOssMcore MoT
# ---------------------------------------------------------------------------
def plot_fig01(env: Dict[str, Any], exp1: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(15.0, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.34, wspace=0.22)

    # Panel A: E2M1 grid & a/24 dead zone
    ax_a = fig.add_subplot(gs[0, 0])
    pos_levels = e2m1_positive_levels()
    all_levels = np.unique(np.concatenate([-pos_levels, pos_levels]))
    a_val = 6.0
    x_cont = np.linspace(-a_val, a_val, 2400)
    q_cont = quantize_e2m1_rtn_scalar(x_cont, absmax=a_val)

    dead = a_val / 24.0
    ax_a.axvspan(-dead, dead, color=PALETTE["vermillion"], alpha=0.16, label=r"Dead Zone $|x| < a/24$ ($4.17\%\,a$)")
    ax_a.plot(x_cont, x_cont, color=PALETTE["gray"], ls="--", lw=1.1, label="Identity $y=x$")
    ax_a.step(x_cont, q_cont, where="mid", color=PALETTE["blue"], lw=1.8, label="E2M1 RTN $Q_{\\mathrm{E2M1}}(x)$")
    ax_a.scatter(all_levels, all_levels, color=PALETTE["navy"], s=24, zorder=5, label="15 E2M1 Codes")

    ax_a.annotate("Step: 0.5", xy=(1.25, 1.5), xytext=(1.7, 0.35),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=0.8), fontsize=8, color=PALETTE["dark"])
    ax_a.annotate("Step: 1.0", xy=(2.5, 3.0), xytext=(3.0, 1.55),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=0.8), fontsize=8, color=PALETTE["dark"])
    ax_a.annotate("Step: 2.0", xy=(5.0, 6.0), xytext=(3.8, 5.2),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=0.8), fontsize=8, color=PALETTE["dark"])
    ax_a.annotate("RTN maps to 0\n$|x|<0.25s=a/24$", xy=(0.0, 0.0), xytext=(-4.8, 2.3),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["vermillion"], lw=1.0),
                  fontsize=8.2, fontweight="bold", color=PALETTE["vermillion"],
                  bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec=PALETTE["vermillion"], lw=0.8))

    parity_1d = env["nvfp4_self_checks"]["te_parity"]["1d"]
    parity_2d = env["nvfp4_self_checks"]["te_parity"]["2d"]
    info_txt = (
        f"NVFP4: G=16, FP8 E4M3 + FP32 scale\n"
        f"MXFP4: G=32, FP8 E8M0 (pow-2)\n"
        f"SM120 TE Parity: x={parity_1d['x_dequant_exact_frac']*100:.0f}%, "
        f"w2D={parity_2d['w_dequant_exact_frac']*100:.1f}%"
    )
    ax_a.text(0.02, 0.97, info_txt, transform=ax_a.transAxes, va="top", ha="left", fontsize=7.6,
              bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#94A3B8", lw=0.8))

    ax_a.set_title("A. FP4 E2M1 Discrete Grid & $a/24$ RTN Dead Zone")
    ax_a.set_xlabel("Scaled Input $x$ (with $s = a/6$, shown for $a=6$)")
    ax_a.set_ylabel("Quantized Output $Q(x)$")
    ax_a.set_xlim(-6.4, 6.4)
    ax_a.set_ylim(-6.6, 6.6)
    ax_a.legend(loc="lower right", fontsize=7.5)

    # Panel B: 3-GEMM Training Reduction Axes & 4 Gradient Positions
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axis("off")
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 10)
    ax_b.set_title("B. Three Training GEMMs, Reduction Axes & 4 Gradient Locations", pad=8)

    gemms = [
        (0.25, 7.15, 9.5, 2.3, "#EFF6FF", PALETTE["blue"],
         "1. Fprop:  $Y = X W^\\top$   (Reduce along $d_{\\mathrm{in}}$, $G=16$)",
         "Quantizes $\\widehat{X}$ (row-wise) & $\\widehat{W}$ (1D/2D). SM120 TE requires $M\\ \\%\\ 16 = 0$."),
        (0.25, 4.45, 9.5, 2.3, "#FFF7ED", PALETTE["vermillion"],
         "2. Dgrad:  $G_X = D W$   (Reduce along $d_{\\mathrm{out}}$, $G=16$)",
         "Uses $\\widetilde{W}$ (col-wise). 1D scaling causes $\\widetilde{W}\\neq\\widehat{W}$ mismatch; 2D $16\\times 16$ eliminates it."),
        (0.25, 1.75, 9.5, 2.3, "#ECFDF5", PALETTE["green"],
         "3. Wgrad:  $G_W = D^\\top X$   (Reduce along token/batch axis $N$)",
         "Exposed to token-spike outliers! SM120 TE cuBLASLt requires $M\\ \\%\\ 32 = 0$; RHT best placed here."),
    ]
    for x0, y0, w, h, fc, ec, head, sub in gemms:
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.14", fc=fc, ec=ec, lw=1.3)
        ax_b.add_patch(box)
        ax_b.text(x0 + 0.25, y0 + h - 0.48, head, fontsize=8.8, fontweight="bold", color=ec, va="top")
        ax_b.text(x0 + 0.25, y0 + 0.42, sub, fontsize=7.6, color=PALETTE["dark"], va="bottom")

    pos_txt = (
        "4 Gradient Quantization Locations:\n"
        "[1] Upstream $D$ (Dgrad/Wgrad)   |   [2] Downstream $G_X$   |   "
        "[3] Weight Grad $G_W$ (EF / AllReduce)   |   [4] Optimizer $(m_t, v_t)$"
    )
    ax_b.text(5.0, 0.72, pos_txt, ha="center", va="center", fontsize=7.3, fontweight="bold",
              color=PALETTE["navy"], linespacing=1.35,
              bbox=dict(boxstyle="round,pad=0.28", fc="#F5F3FF", ec=PALETTE["navy"], lw=0.8))

    # Panel C: WallOssMcore MoT Architecture & Real Layer Counts/Shapes from exp1
    ax_c = fig.add_subplot(gs[1, :])
    ax_c.axis("off")
    ax_c.set_xlim(0, 16)
    ax_c.set_ylim(0, 7.2)

    groups = exp1["summary_by_group"]
    layers_by_name = {l["name"]: l for l in exp1["layers"]}
    n_total = exp1["meta"]["num_layers_probed"]
    n_adm = exp1["meta"]["num_admissible"]
    n_te = sum(1 for l in exp1["layers"] if l["te_hw_compatible_pad32"])

    ax_c.set_title(
        f"C. WallOssMcore (wall-oss-0.5-T4) MoT Dataflow & Real Layer Dimensions "
        f"({n_total} Probed Linears: {n_adm} Admissible / {n_te} TE SM120-Compatible)",
        pad=6
    )

    def shape_str(name: str) -> str:
        s = layers_by_name[name]["shape"]
        return f"{s[0]}x{s[1]}"

    nodes = [
        (0.2, 3.8, 2.3, 2.5, "#FEF2F2", PALETTE["vermillion"],
         f"ViT Stem ({groups['vit_stem']['count']})\n[Non-Admissible]",
         f"patch_w: {shape_str('visual.patch_w')}\nAdm: {groups['vit_stem']['admissible_count']}/{groups['vit_stem']['count']}\nMean vRel: {groups['vit_stem']['mean_v_rel_l2_w4a4g4']*100:.2f}%"),
        (2.9, 3.8, 2.7, 2.5, "#ECFDF5", PALETTE["green"],
         f"ViT Blocks x4 ({groups['vit_block']['count']})\n[NVFP4 Admissible]",
         f"qkv: {shape_str('visual.blocks.0.qkv')}\nfc1: {shape_str('visual.blocks.0.mlp.linear_fc1')}\nAdm: {groups['vit_block']['admissible_count']}/{groups['vit_block']['count']}, TE=True"),
        (6.0, 3.8, 2.4, 2.5, "#FEF2F2", PALETTE["vermillion"],
         f"ViT Merger ({groups['vit_merger']['count']})\n[Non-Admissible]",
         f"fc1: {shape_str('visual.merger_fc1')}\nfc2: {shape_str('visual.merger_fc2')}\nAdm: {groups['vit_merger']['admissible_count']}/{groups['vit_merger']['count']}"),
        (0.2, 0.5, 2.3, 2.4, "#FEF2F2", PALETTE["vermillion"],
         f"Token Embed ({groups['embed']['count']})\n[Non-Admissible]",
         f"embed: {shape_str('embed')}\nAdm: {groups['embed']['admissible_count']}/{groups['embed']['count']}\ne_act: {groups['embed']['mean_e_act']*100:.1f}%"),
        (3.2, 0.5, 3.5, 2.4, "#ECFDF5", PALETTE["green"],
         f"MoT Prefix Expert x4 ({groups['lm_prefix']['count']})\n[NVFP4 Admissible - TE SM120]",
         f"p_qkv: {shape_str('layers.0.p_qkv')}, p_proj: {shape_str('layers.0.p_proj')}\np_fc1: {shape_str('layers.0.p_mlp.linear_fc1')}\nAdm: {groups['lm_prefix']['admissible_count']}/{groups['lm_prefix']['count']}, Mean vRel: {groups['lm_prefix']['mean_v_rel_l2_w4a4g4']*100:.3f}%"),
        (7.3, 0.5, 3.8, 2.4, "#FFF7ED", PALETTE["orange"],
         f"MoT Action Expert x4 ({groups['lm_action']['count']})\n[Non-Admissible: Narrow Stream]",
         f"a_qkv: {shape_str('layers.0.a_qkv')}, a_proj: {shape_str('layers.0.a_proj')}\na_fc1: {shape_str('layers.0.a_mlp.linear_fc1')}\nAdm: {groups['lm_action']['admissible_count']}/{groups['lm_action']['count']}, Max vRel: {groups['lm_action']['max_v_rel_l2_w4a4g4']*100:.2f}%"),
        (11.7, 1.8, 4.0, 3.4, "#FEF2F2", PALETTE["wine"],
         f"ActionProcessor Head ({groups['action_head']['count']})\n[Strictly FP32 / BF16]",
         f"propri: {shape_str('action_preprocessor.propri_proj')}, w1: {shape_str('action_preprocessor.w1')}\nw2: {shape_str('action_preprocessor.w2')}, w3: {shape_str('action_preprocessor.w3')}\nproj_back: {shape_str('action_preprocessor.action_proj_back')}\nMax vRel: {groups['action_head']['max_v_rel_l2_w4a4g4']*100:.2f}% | Mean ODE: {groups['action_head']['mean_ode_l2_w4a4g4']:.4f}"),
    ]

    for x0, y0, w, h, fc, ec, title, body in nodes:
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.15", fc=fc, ec=ec, lw=1.4)
        ax_c.add_patch(box)
        ax_c.text(x0 + w / 2, y0 + h - 0.2, title, ha="center", va="top", fontsize=8.3, fontweight="bold", color=ec)
        ax_c.text(x0 + w / 2, y0 + 0.2, body, ha="center", va="bottom", fontsize=7.5, color=PALETTE["dark"])

    # Shared GQA Callout
    gqa_box = FancyBboxPatch((8.9, 4.3), 2.4, 1.5, boxstyle="round,pad=0.14", fc="#EFF6FF", ec=PALETTE["blue"], lw=1.1, ls="--")
    ax_c.add_patch(gqa_box)
    ax_c.text(10.1, 5.05, "Shared Packed Causal\nTEDotProductAttention\n(GQA 16Q / 2KV, hd=128)",
              ha="center", va="center", fontsize=7.7, fontweight="bold", color=PALETTE["blue"])

    # Arrows
    arrows = [
        ((2.5, 5.05), (2.9, 5.05)),
        ((5.6, 5.05), (6.0, 5.05)),
        ((7.2, 3.8), (5.2, 2.9)),
        ((2.5, 1.7), (3.2, 1.7)),
        ((6.7, 1.7), (7.3, 1.7)),
        ((11.1, 1.7), (11.7, 3.0)),
        ((6.3, 2.9), (8.9, 4.7)),
        ((9.2, 2.9), (9.9, 4.3)),
    ]
    for p1, p2 in arrows:
        ax_c.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#475569"))

    save_fig(fig, "fig01_e2m1_and_3gemm.png")


# ---------------------------------------------------------------------------
# Fig 02: Exp1 Layer & Module-Group NVFP4 Sensitivity on WallOssMcore
# ---------------------------------------------------------------------------
def plot_fig02(exp1: Dict[str, Any]) -> None:
    layers = exp1["layers"]
    thresh = exp1["meta"]["empirical_thresholds"]
    tau_v = thresh["tau_v_rel_l2"]
    tau_ode = thresh["tau_ode_l2"]
    tau_eact = thresh["tau_e_act"]

    fig = plt.figure(figsize=(15.5, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.24)

    # Panel A: All 57 layers ordered by module_group
    ax_a = fig.add_subplot(gs[0, :])
    x = np.arange(len(layers))
    eps_floor = 1e-5
    w4a4_v = np.maximum([l["single_layer_nvfp4_w4a4g4"]["v_rel_l2_vs_bf16"] for l in layers], eps_floor)
    w4a16_v = np.maximum([l["single_layer_nvfp4_w4a16"]["v_rel_l2_vs_bf16"] for l in layers], eps_floor)

    te_idx = [i for i, l in enumerate(layers) if l["te_hw_single_layer"] is not None]
    te_v = np.maximum([layers[i]["te_hw_single_layer"]["v_rel_l2_vs_bf16"] for i in te_idx], eps_floor)

    adm_mask = np.array([l["admissible"] for l in layers])
    bar_colors = [PALETTE["green"] if a else PALETTE["vermillion"] for a in adm_mask]

    ax_a.bar(x, w4a4_v, width=0.68, color=bar_colors, alpha=0.82, edgecolor="none", label="Tier B W4A4G4 (Green=Admissible, Red=Keep BF16/FP32)")
    ax_a.scatter(x, w4a16_v, color=PALETTE["blue"], marker="o", s=22, zorder=4, label="Tier B W4A16 (Weight-Only)")
    ax_a.scatter(te_idx, te_v, color=PALETTE["navy"], marker="D", s=24, facecolors="none", linewidths=1.3, zorder=5, label="Tier A Native SM120 TE NVFP4 (48 pad32 layers)")

    ax_a.axhline(tau_v, color=PALETTE["wine"], ls="--", lw=1.3, label=f"Empirical Threshold $\\tau_{{v,\\mathrm{{rel}}}} = {tau_v:.3f}$")
    ax_a.set_yscale("log")
    ax_a.set_ylim(8e-6, 0.36)

    # Group boundary shading and labels
    group_order = []
    for i, l in enumerate(layers):
        g = l["module_group"]
        if not group_order or group_order[-1][0] != g:
            group_order.append([g, i, i])
        else:
            group_order[-1][2] = i

    group_labels = {
        "vit_stem": "ViT Stem",
        "vit_block": "ViT Blocks (0-3)",
        "vit_merger": "ViT Merger",
        "embed": "Embed",
        "lm_prefix": "LM Prefix (L0-L3)",
        "lm_action": "LM Action (L0-L3)",
        "action_head": "ActionHead",
    }
    short_slice_labels = {
        "vit_stem": "Stem",
        "vit_block": "ViT Blocks (0-3)",
        "vit_merger": "Mrg",
        "embed": "Emb",
        "action_head": "ActionHead",
    }
    p_cnt, a_cnt = 0, 0
    for idx_g, (g, s_i, e_i) in enumerate(group_order):
        if idx_g % 2 == 0:
            ax_a.axvspan(s_i - 0.5, e_i + 0.5, color="#F1F5F9", alpha=0.75, zorder=0)
        if idx_g > 0:
            ax_a.axvline(s_i - 0.5, color="#94A3B8", ls=":", lw=0.9)
        mid = 0.5 * (s_i + e_i)
        if g == "lm_prefix":
            lbl_top = f"P{p_cnt}"
            p_cnt += 1
        elif g == "lm_action":
            lbl_top = f"A{a_cnt}"
            a_cnt += 1
        else:
            lbl_top = short_slice_labels.get(g, g)
        ax_a.text(mid, 0.28, lbl_top, ha="center", va="top", fontsize=7.8, fontweight="bold", color=PALETTE["dark"])

    # Annotate top spikes cleanly without overlap
    spike_specs = [
        ("action_preprocessor.w1", (48.2, 0.115)),
        ("action_preprocessor.w2", (49.2, 0.046)),
        ("action_preprocessor.action_proj_back", (54.8, 0.088)),
        ("layers.0.a_mlp.linear_fc2", (26.5, 0.060)),
    ]
    idx_by_name = {l["name"]: idx for idx, l in enumerate(layers)}
    for lname, xy_t in spike_specs:
        i = idx_by_name[lname]
        val = layers[i]["single_layer_nvfp4_w4a4g4"]["v_rel_l2_vs_bf16"]
        short = lname.replace("action_preprocessor.", "ap.").replace("layers.", "L").replace("linear_", "").replace("action_proj_back", "proj_back")
        ax_a.annotate(f"{short} ({val*100:.1f}%)", xy=(i, val), xytext=xy_t,
                      arrowprops=dict(arrowstyle="->", lw=0.8, color=PALETTE["dark"]),
                      fontsize=7.2, fontweight="bold", color=PALETTE["dark"], ha="center")

    ax_a.annotate("L3 p_proj/p_mlp = 0\n(Causal mask: only L3 KV\nfeeds Action stream)",
                  xy=(46, 1.2e-5), xytext=(41.5, 4.5e-5),
                  arrowprops=dict(arrowstyle="->", lw=0.8, color=PALETTE["green"]),
                  fontsize=7.3, color=PALETTE["green"], ha="center")

    short_ticks = [l["name"].replace("visual.blocks.", "vit").replace("layers.", "L").replace("action_preprocessor.", "ap.").replace("linear_", "") for l in layers]
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(short_ticks, rotation=75, ha="right", fontsize=6.5)
    ax_a.set_ylabel("Single-Layer Relative Velocity Error $\\|\\Delta v\\|_2 / \\|v_{\\mathrm{BF16}}\\|_2$")
    ax_a.set_title(f"A. Single-Layer NVFP4 Perturbation Across All {len(layers)} WallOssMcore Linears (W4A4G4 vs W4A16 vs Native SM120 TE)")
    ax_a.legend(loc="lower left", ncol=2, fontsize=7.8)

    # Panel B: Module-Group Summary
    ax_b = fig.add_subplot(gs[1, 0])
    grp_keys = ["lm_prefix", "vit_block", "vit_merger", "embed", "vit_stem", "lm_action", "action_head"]
    sbg = exp1["summary_by_group"]
    y_pos = np.arange(len(grp_keys))
    h = 0.27
    mean_v = [sbg[g]["mean_v_rel_l2_w4a4g4"] * 100 for g in grp_keys]
    max_v = [sbg[g]["max_v_rel_l2_w4a4g4"] * 100 for g in grp_keys]
    mean_ode = [sbg[g]["mean_ode_l2_w4a4g4"] * 100 for g in grp_keys]

    ax_b.barh(y_pos - h, mean_v, height=h, color=PALETTE["blue"], label="Mean Velocity Rel L2 (%)")
    ax_b.barh(y_pos, max_v, height=h, color=PALETTE["vermillion"], label="Max Velocity Rel L2 (%)")
    ax_b.barh(y_pos + h, mean_ode, height=h, color=PALETTE["orange"], label="Mean 10-Step ODE L2 (x100)")
    ax_b.axvline(tau_v * 100, color=PALETTE["wine"], ls="--", lw=1.1, label=f"$\\tau_v$ = {tau_v*100:.1f}%")

    ax_b.set_xscale("log")
    ax_b.set_xlim(0.02, 25.0)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([f"{group_labels[g]}\n({sbg[g]['admissible_count']}/{sbg[g]['count']} adm)" for g in grp_keys])
    for i, g in enumerate(grp_keys):
        ax_b.text(max_v[i] * 1.12, i, f"max {max_v[i]:.2f}%", va="center", fontsize=7.5, color=PALETTE["dark"])
    ax_b.set_xlabel("Error Magnitude (% / x100, log scale)")
    ax_b.set_title("B. Per-Module-Group Sensitivity & Admissibility Counts")
    ax_b.legend(loc="lower right", fontsize=7.5)

    # Panel C: Pre-quantization e_act vs 10-step ODE L2 scatter
    ax_c = fig.add_subplot(gs[1, 1])
    grp_colors = {
        "lm_prefix": PALETTE["green"],
        "vit_block": PALETTE["blue"],
        "vit_merger": PALETTE["sky"],
        "embed": PALETTE["purple"],
        "vit_stem": PALETTE["navy"],
        "lm_action": PALETTE["orange"],
        "action_head": PALETTE["vermillion"],
    }
    for g in grp_keys:
        sub = [l for l in layers if l["module_group"] == g]
        ex = [l["pre_quant_metrics"]["e_act"] for l in sub]
        ey = [max(l["single_layer_nvfp4_w4a4g4"]["ode_10step_l2_vs_bf16"], 2e-5) for l in sub]
        ax_c.scatter(ex, ey, color=grp_colors[g], s=42, alpha=0.88, edgecolors="white", linewidths=0.5, label=group_labels[g])

    ax_c.axvline(tau_eact, color=PALETTE["gray"], ls="--", lw=1.1, label=f"$\\tau_{{e_{{\\mathrm{{act}}}}}}={tau_eact:.2f}$")
    ax_c.axhline(tau_ode, color=PALETTE["wine"], ls="--", lw=1.1, label=f"$\\tau_{{\\mathrm{{ODE}}}}={tau_ode:.3f}$")
    ax_c.set_yscale("log")
    ax_c.set_ylim(1.5e-5, 0.15)
    ax_c.set_xlim(0.0, 0.27)
    scatter_offsets = {
        "action_preprocessor.w1": (8, -2),
        "action_preprocessor.w2": (-30, 18),
        "action_preprocessor.w3": (-44, 6),
        "action_preprocessor.action_proj_back": (-52, -16),
        "layers.0.a_mlp.linear_fc2": (18, 6),
        "layers.0.a_mlp.linear_fc1": (16, -12),
    }
    for l in layers:
        if l["name"] in scatter_offsets:
            dx, dy = scatter_offsets[l["name"]]
            short = l["name"].replace("action_preprocessor.", "ap.").replace("layers.", "L").replace("linear_", "").replace("action_proj_back", "proj_back")
            ax_c.annotate(short,
                          xy=(l["pre_quant_metrics"]["e_act"], l["single_layer_nvfp4_w4a4g4"]["ode_10step_l2_vs_bf16"]),
                          xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color=PALETTE["dark"],
                          arrowprops=dict(arrowstyle="-", lw=0.6, color=PALETTE["gray"]))

    ax_c.set_xlabel("Pre-Quant Activation-Weighted Error $e_{\\mathrm{act}} = \\|EC_x^{1/2}\\|_F / \\|WC_x^{1/2}\\|_F$")
    ax_c.set_ylabel("10-Step ODE Trajectory L2 vs BF16 (log)")
    ax_c.set_title("C. Decision Boundary: $e_{\\mathrm{act}}$ vs 10-Step ODE Trajectory Shift")
    ax_c.legend(loc="lower right", ncol=2, fontsize=7.0)

    save_fig(fig, "fig02_layer_sensitivity_walloss.png")


# ---------------------------------------------------------------------------
# Fig 03: Exp2 Loss Gap Compression & Flow-Matching Metrics vs CE
# ---------------------------------------------------------------------------
def plot_fig03(exp2: Dict[str, Any]) -> None:
    part_a = exp2["part_a_walloss_libero10"]["recipes"]
    part_b = exp2["part_b_dual_head_ce_vs_flow"]["recipes"]

    recipe_order = [
        "bf16_baseline",
        "te_nvfp4_naive_prefix_vit",
        "te_nvfp4_sr2d_prefix_vit",
        "te_nvfp4_all_mot_pad32",
        "te_nvfp4_mixed_optimal",
        "te_nvfp4_mixed_annealed",
    ]
    recipe_labels = {
        "bf16_baseline": "BF16 Baseline",
        "te_nvfp4_naive_prefix_vit": "TE NVFP4-Naive (Prefix+ViT)",
        "te_nvfp4_sr2d_prefix_vit": "TE NVFP4-SR+2D (Prefix+ViT)",
        "te_nvfp4_all_mot_pad32": "TE NVFP4-All MoT (pad32)",
        "te_nvfp4_mixed_optimal": "TE NVFP4-Mixed Optimal",
        "te_nvfp4_mixed_annealed": "TE NVFP4-Mixed + Anneal",
    }
    recipe_colors = {
        "bf16_baseline": PALETTE["dark"],
        "te_nvfp4_naive_prefix_vit": PALETTE["vermillion"],
        "te_nvfp4_sr2d_prefix_vit": PALETTE["blue"],
        "te_nvfp4_all_mot_pad32": PALETTE["orange"],
        "te_nvfp4_mixed_optimal": PALETTE["green"],
        "te_nvfp4_mixed_annealed": PALETTE["purple"],
    }
    recipe_ls = {
        "bf16_baseline": "-",
        "te_nvfp4_naive_prefix_vit": "--",
        "te_nvfp4_sr2d_prefix_vit": "-",
        "te_nvfp4_all_mot_pad32": "-.",
        "te_nvfp4_mixed_optimal": "-",
        "te_nvfp4_mixed_annealed": ":",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.4))
    plt.subplots_adjust(hspace=0.34, wspace=0.22)

    # Panel A: Validation flow_loss over 150 steps (zoomed from step 30..150 + inset for 0..150)
    ax_a = axes[0, 0]
    ax_a.axvspan(120, 150, color=PALETTE["purple"], alpha=0.10, label="BF16 Cool-down Phase (120-150)")
    for rk in recipe_order:
        hist = part_a[rk]["eval_history"]
        steps = [e["step"] for e in hist if e["step"] >= 30]
        vals = [e["flow_loss"] for e in hist if e["step"] >= 30]
        ax_a.plot(steps, vals, color=recipe_colors[rk], ls=recipe_ls[rk], marker="o", ms=4.5, lw=1.8, label=recipe_labels[rk])

    ax_a.set_title("A. WallOssMcore Validation Scalar flow_loss (Steps 30-150)")
    ax_a.set_xlabel("Optimizer Step (B=4 x accum=4, LIBERO-10)")
    ax_a.set_ylabel("CRN Validation flow_loss ($x_{\\mathrm{loss}}$)")
    ax_a.set_xlim(28, 153)
    ax_a.set_ylim(0.128, 0.170)
    ax_a.legend(loc="upper right", fontsize=7.4)

    # Inset showing full 0..150 drop in empty lower-left quadrant
    ins = ax_a.inset_axes([0.11, 0.12, 0.36, 0.33])
    for rk in recipe_order:
        hist = part_a[rk]["eval_history"]
        ins.plot([e["step"] for e in hist], [e["flow_loss"] for e in hist],
                 color=recipe_colors[rk], ls=recipe_ls[rk], lw=1.1)
    ins.set_title("Full 0-150 Curve", fontsize=7.5)
    ins.tick_params(labelsize=6.8)

    # Panel B: 10-step ODE Trajectory L2 vs BF16 (exposing hidden drift)
    ax_b = axes[0, 1]
    ax_b.axvspan(120, 150, color=PALETTE["purple"], alpha=0.10)
    for rk in recipe_order[1:]:
        hist = part_a[rk]["eval_history"]
        steps = [e["step"] for e in hist]
        ode = [e["ode_10step_l2_vs_bf16"] for e in hist]
        ax_b.plot(steps, ode, color=recipe_colors[rk], ls=recipe_ls[rk], marker="s", ms=4.5, lw=1.9, label=recipe_labels[rk])

    final_sr2d = part_a["te_nvfp4_sr2d_prefix_vit"]["final_eval"]["ode_10step_l2_vs_bf16"]
    final_naive = part_a["te_nvfp4_naive_prefix_vit"]["final_eval"]["ode_10step_l2_vs_bf16"]
    final_all = part_a["te_nvfp4_all_mot_pad32"]["final_eval"]["ode_10step_l2_vs_bf16"]
    ax_b.annotate(f"SR+2D cuts ODE L2\n{final_naive:.4f} -> {final_sr2d:.4f}",
                  xy=(150, final_sr2d), xytext=(95, 0.032),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.0),
                  fontsize=7.8, fontweight="bold", color=PALETTE["blue"],
                  bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=PALETTE["blue"], lw=0.8))
    ax_b.annotate(f"All-MoT step-0 jump\n({part_a['te_nvfp4_all_mot_pad32']['eval_history'][0]['ode_10step_l2_vs_bf16']:.4f} -> {final_all:.4f})",
                  xy=(0, part_a["te_nvfp4_all_mot_pad32"]["eval_history"][0]["ode_10step_l2_vs_bf16"]),
                  xytext=(24, 0.025),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["orange"], lw=1.0),
                  fontsize=7.6, color=PALETTE["orange"], fontweight="bold")

    ax_b.set_title("B. 10-Step ODE Action Trajectory L2 vs BF16 (Hidden by flow_loss)")
    ax_b.set_xlabel("Optimizer Step")
    ax_b.set_ylabel("ODE Endpoint L2 Gap $\\|\\hat{x}_1^{\\mathrm{NVFP4}} - \\hat{x}_1^{\\mathrm{BF16}}\\|_2$")
    ax_b.legend(loc="upper left", fontsize=7.4)

    # Panel C: Stratified-t Velocity MSE relative gap at step 150
    ax_c = axes[1, 0]
    buckets = ["t_0_025", "t_025_050", "t_050_075", "t_075_100"]
    b_labels = ["t in [0, 0.25)\n(High Bayes Var)", "t in [0.25, 0.50)", "t in [0.50, 0.75)", "t in [0.75, 1.0]\n(Fine Grasp Endpoint)"]
    bf16_b = part_a["bf16_baseline"]["final_eval"]["v_mse_by_t_bucket"]
    xb = np.arange(len(buckets))
    nv_recipes = recipe_order[1:]
    w = 0.15
    for idx_r, rk in enumerate(nv_recipes):
        rb = part_a[rk]["final_eval"]["v_mse_by_t_bucket"]
        rel_gaps = [(rb[b] - bf16_b[b]) / bf16_b[b] * 100.0 for b in buckets]
        offset = (idx_r - (len(nv_recipes) - 1) / 2.0) * w
        ax_c.bar(xb + offset, rel_gaps, width=w, color=recipe_colors[rk], alpha=0.88, label=recipe_labels[rk])

    ax_c.axhline(0.0, color=PALETTE["dark"], lw=0.9)
    ax_c.set_xticks(xb)
    ax_c.set_xticklabels(b_labels, fontsize=8.0)
    ax_c.set_ylabel("Velocity MSE Gap vs BF16 (%)")
    ax_c.set_title("C. Time-Stratified Velocity MSE Gap (Step 150)")
    ax_c.legend(loc="upper left", fontsize=7.1, ncol=2)

    # Panel D: Part B Dual-Head Proxy (CE Gap vs Flow-Matching Gaps)
    ax_d = axes[1, 1]
    pb_recipes = ["naive", "sr2d", "mixed_rht"]
    pb_labels = ["NVFP4-Naive", "NVFP4-SR+2D", "NVFP4-Mixed+RHT"]
    metrics_b = [
        ("rel_ce_gap", "Token CE Gap (%)", PALETTE["blue"]),
        ("rel_x_loss_gap", "Flow x_loss Gap (%)", PALETTE["vermillion"]),
        ("rel_v_mse_high_t_gap", "Vel MSE (t>=0.75) Gap (%)", PALETTE["orange"]),
        ("ode_10step_l2_vs_bf16", "ODE L2 x100", PALETTE["green"]),
    ]
    xp = np.arange(len(pb_recipes))
    wb = 0.19
    for idx_m, (mkey, mlabel, col) in enumerate(metrics_b):
        vals = [part_b[rk][mkey] * 100.0 for rk in pb_recipes]
        offset = (idx_m - 1.5) * wb
        bars = ax_d.bar(xp + offset, vals, width=wb, color=col, alpha=0.88, label=mlabel)
        for b, v in zip(bars, vals):
            ax_d.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)

    ax_d.set_xticks(xp)
    ax_d.set_xticklabels(pb_labels, fontsize=8.8, fontweight="bold")
    ax_d.set_ylabel("Relative Gap vs BF16 (%) / x100")
    ax_d.set_ylim(0, max(part_b["naive"]["rel_x_loss_gap"] * 100.0 * 1.22, 20.0))
    ax_d.set_title("D. Dual-Head Proxy (300 Steps): Discrete CE vs Continuous Flow Gaps")
    ax_d.legend(loc="upper right", fontsize=7.6)

    save_fig(fig, "fig03_loss_gap_and_flow_metrics.png")


# ---------------------------------------------------------------------------
# Fig 04: Exp3 Spectral Correlation, Synthetic Traps, EoRA rho_k & NTK
# ---------------------------------------------------------------------------
def plot_fig04(exp3: Dict[str, Any]) -> None:
    corr = exp3["predictor_correlations_vs_exp1"]
    syn = exp3["synthetic_stress_tests"]
    eora = exp3["eora_rho_k"]
    ntk = exp3["empirical_ntk"]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.6))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # Panel A: Predictor Correlation Comparison
    ax_a = axes[0, 0]
    preds = [
        ("weight_crest", "Weight Crest (W)"),
        ("spectral_entropy", "Spectral Entropy (W)"),
        ("rel_fro", "Rel Fro e_F (E)"),
        ("rel_spectral", "Rel Spectral e_2 (E)"),
        ("stable_rank", "Stable Rank (W)"),
        ("weight_kurtosis", "Weight Kurtosis (W)"),
        ("rho_32", "EoRA rho_32 (EC_x^0.5)"),
        ("e_bilateral", "Bilateral e_bilat"),
        ("kappa", "Cond Number kappa (W)"),
        ("e_act", "Act-Weighted e_act"),
        ("rho_16", "EoRA rho_16 (EC_x^0.5)"),
    ]
    preds_sorted = sorted(preds, key=lambda p: corr[p[0]]["roc_auc_non_admissible_abs"])
    y = np.arange(len(preds_sorted))
    roc_nonadm = [corr[k]["roc_auc_non_admissible_abs"] for k, _ in preds_sorted]
    roc_topq = [corr[k]["roc_auc_top_quartile_abs"] for k, _ in preds_sorted]
    abs_rho = [abs(corr[k]["spearman_rho_v_rel"]) for k, _ in preds_sorted]

    h = 0.27
    ax_a.barh(y + h, roc_nonadm, height=h, color=PALETTE["blue"], label="|ROC-AUC| Non-Admissible")
    ax_a.barh(y, roc_topq, height=h, color=PALETTE["green"], label="|ROC-AUC| Top-Quartile Sens.")
    ax_a.barh(y - h, abs_rho, height=h, color=PALETTE["orange"], label="|Spearman rho| vs v_rel_l2")
    ax_a.axvline(0.5, color=PALETTE["gray"], ls=":", lw=1.0)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([lbl for _, lbl in preds_sorted], fontsize=8.0)
    ax_a.set_xlim(0.0, 1.08)
    ax_a.set_xlabel("Magnitude of Discrimination / Rank Correlation")
    ax_a.set_title("A. Pre-Quant Predictors vs Exp1 Layer Sensitivity (n=57)")
    ax_a.legend(loc="lower right", fontsize=7.4)

    # Panel B: Synthetic Stress Tests (W1 vs W2 & sqrt(d) gap + 12 stress matrices)
    ax_b = axes[0, 1]
    gb = syn["grid_blindness_2x2"]
    ms = syn["mse_vs_spectral_sqrt_d"]
    cats = [
        "W1=I_2\n(kappa=1)",
        "W2 Rot(0.6,0.8)\n(kappa=1)",
        f"Diag E1\n(MSE={ms['e1_mse']:.1e})",
        f"Rank-1 E2\n(MSE={ms['e2_mse']:.1e})",
    ]
    vals_b = [
        gb["w1_rel_fro_err"] * 100.0,
        gb["w2_rel_fro_err"] * 100.0,
        ms["e1_spectral_norm"] * 100.0,
        ms["e2_spectral_norm"] * 100.0,
    ]
    cols_b = [PALETTE["green"], PALETTE["vermillion"], PALETTE["blue"], PALETTE["wine"]]
    bars_b = ax_b.bar(np.arange(len(cats)), vals_b, width=0.52, color=cols_b, alpha=0.88)
    for b, v in zip(bars_b, vals_b):
        ax_b.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax_b.annotate(f"Identical MSE,\n{ms['spectral_ratio']:.1f}x Spectral Norm Gap\n(Theory sqrt({ms['d']})={ms['theoretical_sqrt_d']:.0f}x)",
                  xy=(3, vals_b[3]), xytext=(1.65, vals_b[3] * 0.85),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["wine"], lw=1.0),
                  fontsize=7.8, fontweight="bold", color=PALETTE["wine"],
                  bbox=dict(boxstyle="round,pad=0.25", fc="#FFF1F2", ec=PALETTE["wine"], lw=0.8))
    ax_b.set_xticks(np.arange(len(cats)))
    ax_b.set_xticklabels(cats, fontsize=8.0)
    ax_b.set_ylim(0, max(vals_b) * 1.25)
    ax_b.set_ylabel("Error / Spectral Norm (x100)")
    ax_b.set_title("B. Spectral Blindness: $W_1$ vs $W_2$ & $\\sqrt{d}$ Operator Gap")

    # Panel C: EoRA rho_k recovery curves
    ax_c = axes[1, 0]
    layer_styles = [
        ("layers.0.p_mlp.linear_fc1", "L0 Prefix MLP fc1", PALETTE["green"]),
        ("visual.blocks.0.qkv", "ViT Blk0 QKV", PALETTE["blue"]),
        ("layers.0.a_proj", "L0 Action Proj", PALETTE["orange"]),
        ("action_preprocessor.w2", "ActionHead w2", PALETTE["vermillion"]),
    ]
    for lkey, lbl, col in layer_styles:
        ranks = sorted(int(k) for k in eora[lkey]["unweighted_E"].keys())
        unw = [eora[lkey]["unweighted_E"][str(r)] * 100.0 for r in ranks]
        act = [eora[lkey]["act_weighted_W4A16"][str(r)] * 100.0 for r in ranks]
        dyn = [eora[lkey]["dynamic_W4A4_output_err"][str(r)] * 100.0 for r in ranks]
        ax_c.plot(ranks, act, color=col, ls="-", marker="o", ms=4, lw=1.8, label=f"{lbl} (W4A16 $EC_x^{{1/2}}$)")
        ax_c.plot(ranks, dyn, color=col, ls="--", marker="^", ms=4, lw=1.3, alpha=0.85, label=f"{lbl} (W4A4 Dyn)")
        if lkey == "layers.0.p_mlp.linear_fc1":
            ax_c.plot(ranks, unw, color=PALETTE["gray"], ls=":", lw=1.5, label="Unweighted $E$ (flat >94%)")

    ax_c.axhline(50.0, color=PALETTE["wine"], ls="-.", lw=1.0, alpha=0.7)
    ax_c.text(42, 52.0, "50% Flat Residual Threshold", fontsize=7.6, color=PALETTE["wine"])
    ax_c.set_title("C. Pre-Distillation Rank-$k$ EoRA Recovery Bound $\\rho_k$")
    ax_c.set_xlabel("Adapter Rank $k$")
    ax_c.set_ylabel("Unrecovered Residual Energy $\\rho_k$ (%)")
    ax_c.set_ylim(-2, 105)
    ax_c.legend(loc="upper right", fontsize=6.7, ncol=2)

    # Panel D: Empirical NTK Convergence Curves
    ax_d = axes[1, 1]
    for lkey, lbl, col in layer_styles:
        d = ntk[lkey]["predicted_residual_ratio_by_step"]
        steps = sorted(int(s) for s in d.keys())
        vals = [d[str(s)] for s in steps]
        lam = ntk[lkey]["ntk_lambda_max"]
        erank = ntk[lkey]["ntk_eff_rank"]
        ax_d.plot(steps, vals, color=col, marker="o", ms=4.5, lw=1.9,
                  label=f"{lbl} ($\\lambda_{{\\max}}={lam:.2e}, r_{{\\mathrm{{eff}}}}={erank:.1f}$)")

    ax_d.set_xscale("symlog", linthresh=5)
    ax_d.set_yscale("log")
    ax_d.set_ylim(4e-4, 1.3)
    ax_d.set_title("D. Local NTK ($K_{\\mathrm{NTK}}=JJ^\\top$) Linearized QAD Decay")
    ax_d.set_xlabel("Linearized QAD Step $t$ (symlog)")
    ax_d.set_ylabel("Normalized Residual $\\|r_t\\|_2^2 / \\|r_0\\|_2^2$")
    ax_d.legend(loc="lower left", fontsize=7.1)

    save_fig(fig, "fig04_spectral_correlation.png")


# ---------------------------------------------------------------------------
# Fig 05: Exp4 Part A In-GEMM RHT Placement, Group-Size & Weight Mismatch
# ---------------------------------------------------------------------------
def plot_fig05(exp4: Dict[str, Any]) -> None:
    part_a = exp4["part_a_in_gemm_rht"]
    abl = part_a["ablations"]
    sc = part_a["sanity_checks"]

    fig = plt.figure(figsize=(15.4, 8.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], hspace=0.36, wspace=0.26)

    # Panel A: 3-GEMM Placement x Cadence x Group Size Heatmap/Bar Comparison
    ax_a = fig.add_subplot(gs[:, 0])
    placements = ["fprop_only", "dgrad_only", "wgrad_only", "fprop_dgrad", "all_3"]
    p_names = ["Fprop Only", "Dgrad Only", "Wgrad Only", "Fprop+Dgrad", "All 3 GEMMs"]
    configs = [
        ("random__g16", "Random RHT (G=16)", PALETTE["vermillion"]),
        ("random__g64", "Random RHT (G=64)", PALETTE["orange"]),
        ("det_hadamard__g16", "Det Hadamard (G=16)", PALETTE["green"]),
        ("det_hadamard__g64", "Det Hadamard (G=64)", PALETTE["blue"]),
    ]

    x = np.arange(len(placements))
    w = 0.19
    bf16_loss = abl["bf16_ref"]["final_val_loss"]
    none_loss = abl["nvfp4_none"]["final_val_loss"]

    for idx_c, (ckey, clabel, col) in enumerate(configs):
        vals = [abl[f"{p}__{ckey}"]["final_val_loss"] for p in placements]
        offset = (idx_c - 1.5) * w
        bars = ax_a.bar(x + offset, vals, width=w, color=col, alpha=0.88, label=clabel)
        for b, v in zip(bars, vals):
            if v < 0.024 or v > 0.052:
                ax_a.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    ax_a.axhline(bf16_loss, color=PALETTE["dark"], ls="-", lw=1.4, label=f"BF16 Ref ({bf16_loss:.4f})")
    ax_a.axhline(none_loss, color=PALETTE["wine"], ls="--", lw=1.4, label=f"NVFP4 No-RHT ({none_loss:.4f})")

    best_v = abl["wgrad_only__det_hadamard__g16"]["final_val_loss"]
    ax_a.annotate(f"Best: Wgrad Det-H G=16\n{best_v:.4f} ({abl['wgrad_only__det_hadamard__g16']['rel_gap_vs_bf16']*100:+.1f}% vs BF16)",
                  xy=(2 + 0.5 * w, best_v), xytext=(1.55, 0.007),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.2),
                  fontsize=8.0, fontweight="bold", color=PALETTE["green"],
                  bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=PALETTE["green"], lw=0.9))

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(p_names, fontsize=8.8, fontweight="bold")
    ax_a.set_ylim(0, 0.065)
    ax_a.set_ylabel("Final Validation Loss (400 Steps)")
    ax_a.set_title("A. In-GEMM Transient RHT Placement x Cadence x Group Size")
    ax_a.legend(loc="upper right", fontsize=7.6)

    # Panel B: Sanity Checks (1/d bug, G=16 vs G=64 contamination, grid-aligned penalty, W mismatch)
    ax_b = fig.add_subplot(gs[0, 1])
    check_labels = [
        "1/sqrt(d) Energy",
        "Buggy 1/d Single",
        "No Rot (Outlier G16)",
        "RHT-64 -> G=16 (Contam.)",
        "RHT-16 -> G=16 (Aligned)",
        "Grid-Aligned + RHT-16",
        "W_hat!=W_tilde (1D)",
        "W_hat!=W_tilde (2D 16x16)",
    ]
    check_vals = [
        sc["hadamard_energy_1_over_sqrt_d"],
        sc["hadamard_energy_buggy_1_over_d_single"],
        sc["group_contamination_no_rot"],
        sc["group_contamination_rht64_into_g16"],
        sc["group_aligned_rht16_into_g16"],
        sc["grid_aligned_rht16_err"],
        sc["w_hat_vs_w_tilde_mismatch_1d"],
        sc["w_hat_vs_w_tilde_mismatch_2d"],
    ]
    check_cols = [
        PALETTE["green"], PALETTE["vermillion"],
        PALETTE["blue"], PALETTE["vermillion"], PALETTE["green"],
        PALETTE["orange"], PALETTE["wine"], PALETTE["green"],
    ]
    yb = np.arange(len(check_labels))
    bars_sc = ax_b.barh(yb, check_vals, color=check_cols, alpha=0.88, height=0.62)
    for b, v in zip(bars_sc, check_vals):
        ax_b.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.6)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(check_labels, fontsize=7.8)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 1.18)
    ax_b.set_xlabel("Energy Ratio / Relative Error")
    ax_b.set_title("B. Rotation Scaling, Group Contamination & $\\widetilde{W}\\neq\\widehat{W}$")

    # Panel C: Weight Oscillation Flip Rate vs Final Val Loss
    ax_c = fig.add_subplot(gs[1, 1])
    p_cols = {
        "fprop_only": PALETTE["vermillion"],
        "dgrad_only": PALETTE["orange"],
        "wgrad_only": PALETTE["green"],
        "fprop_dgrad": PALETTE["wine"],
        "all_3": PALETTE["purple"],
    }
    for p, lbl in zip(placements, p_names):
        flips = [abl[f"{p}__{c}"]["weight_flip_rate"] * 1e4 for c, _, _ in configs]
        losses = [abl[f"{p}__{c}"]["final_val_loss"] for c, _, _ in configs]
        ax_c.scatter(flips, losses, color=p_cols[p], s=48, alpha=0.88, label=lbl)
    ax_c.scatter([abl["bf16_ref"]["weight_flip_rate"] * 1e4], [bf16_loss], color=PALETTE["dark"], marker="*", s=130, label="BF16 Ref")
    ax_c.scatter([abl["nvfp4_none"]["weight_flip_rate"] * 1e4], [none_loss], color=PALETTE["blue"], marker="X", s=85, label="NVFP4 None")
    ax_c.set_xlabel("Weight Quantization Sign/Grid Flip Rate ($\\times 10^{-4}$)")
    ax_c.set_ylabel("Final Validation Loss")
    ax_c.set_title("C. Weight Oscillation Rate vs Validation Loss")
    ax_c.legend(loc="upper right", fontsize=6.9, ncol=2)

    save_fig(fig, "fig05_hadamard_groupsize_and_3gemm.png")


# ---------------------------------------------------------------------------
# Fig 06: Exp4 Part C TurboQuant Spherical Normalization Jacobians & Training
# ---------------------------------------------------------------------------
def plot_fig06(exp4: Dict[str, Any]) -> None:
    part_c = exp4["part_c_turboquant_jacobians"]
    jac = part_c["jacobians"]
    trn = part_c["training_150step"]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8))
    plt.subplots_adjust(wspace=0.25)

    # Panel A: Jacobian diagnostics
    ax_a = axes[0]
    methods = ["hard_q_diff_r", "naive_ste_diff_r", "asymmetric_stopgrad", "symmetric_stopgrad_ste"]
    m_labels = ["Hard Q\n(diff r)", "Naive STE\n(diff r)", "Asymmetric\nstopgrad(r)", "Symmetric\nstopgrad(r)"]
    x = np.arange(len(methods))
    w = 0.25

    fro_dev = [jac[m]["fro_deviation_from_I"] for m in methods]
    rad_ratio = [jac[m]["radial_norm_ratio"] for m in methods]
    cos_i = [jac[m]["jacobian_cosine_vs_I"] for m in methods]

    b1 = ax_a.bar(x - w, fro_dev, width=w, color=PALETTE["vermillion"], label="$\\|J - I\\|_F$ (Ideal = 0)")
    b2 = ax_a.bar(x, rad_ratio, width=w, color=PALETTE["blue"], label="Radial Norm $\\|Ju\\|/\\|u\\|$ (Ideal = 1)")
    b3 = ax_a.bar(x + w, cos_i, width=w, color=PALETTE["green"], label="Cosine($J, I$) (Ideal = 1)")

    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax_a.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.3f}", ha="center", va="bottom", fontsize=7.1)

    for i, m in enumerate(methods):
        rk = jac[m]["jacobian_rank"]
        ax_a.text(i, -0.38, f"rank={rk}", ha="center", va="top", fontsize=7.6, fontweight="bold",
                  color=PALETTE["vermillion"] if rk == 1 else PALETTE["dark"])

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(m_labels, fontsize=8.3)
    ax_a.set_ylim(0, 4.35)
    ax_a.set_ylabel("Jacobian Diagnostic Value")
    ax_a.set_title("A. Autograd Jacobian $\\partial \\widehat{x}/\\partial x$ vs Identity $I_{16}$")
    ax_a.legend(loc="upper right", fontsize=7.6)

    # Panel B: 150-step Training Curves
    ax_b = axes[1]
    t_styles = [
        ("bf16_ref", "BF16 Reference", PALETTE["dark"], "-"),
        ("symmetric_stopgrad_ste", "Symmetric stopgrad(r) + STE", PALETTE["green"], "-"),
        ("naive_ste_diff_r", "Naive STE (diff r)", PALETTE["blue"], "--"),
        ("asymmetric_stopgrad", "Asymmetric stopgrad(r)", PALETTE["orange"], "-."),
        ("hard_q_diff_r", "Hard Q (Rank-1 Collapse)", PALETTE["vermillion"], ":"),
    ]
    for mkey, lbl, col, ls in t_styles:
        curve = trn[mkey]["curve"]
        steps = [c["step"] for c in curve]
        vals = [c["val_loss"] for c in curve]
        fin = trn[mkey]["final_val_loss"]
        ax_b.plot(steps, vals, color=col, ls=ls, marker="o", ms=4.2, lw=1.9, label=f"{lbl} ({fin:.4f})")

    ax_b.set_title("B. 150-Step Spherical Quantization Training Convergence")
    ax_b.set_xlabel("Training Step")
    ax_b.set_ylabel("Validation Loss")
    ax_b.legend(loc="upper right", fontsize=7.6)

    save_fig(fig, "fig06_turboquant_jacobian.png")


# ---------------------------------------------------------------------------
# Fig 07: Exp4 Part B Persistent Rotation: AdamW vs Muon vs SGD
# ---------------------------------------------------------------------------
def plot_fig07(exp4: Dict[str, Any]) -> None:
    part_b = exp4["part_b_persistent_rotation_adamw_vs_muon"]
    tc = part_b["training_comparison"]
    th = part_b["theory_checks"]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.4))
    plt.subplots_adjust(wspace=0.28)

    opts = ["sgd", "adamw", "muon"]
    opt_labels = ["SGD+Mom", "AdamW", "Muon (NS5)"]
    x = np.arange(len(opts))
    w = 0.32

    for idx_prec, (prec, ptitle) in enumerate([("bf16", "A. BF16 Persistent Rotation $W'=UWV^\\top$"), ("nvfp4", "B. NVFP4 Persistent Rotation $W'=UWV^\\top$")]):
        ax = axes[idx_prec]
        orig_v = [tc[prec][o]["orig_val_loss"] for o in opts]
        rot_v = [tc[prec][o]["rot_val_loss"] for o in opts]
        rel_d = [tc[prec][o]["rel_val_loss_diff"] * 100.0 for o in opts]
        p_diff = [tc[prec][o]["mean_rel_param_diff"] * 100.0 for o in opts]

        b1 = ax.bar(x - w / 2, orig_v, width=w, color=PALETTE["blue"], label="Original Basis $W$")
        b2 = ax.bar(x + w / 2, rot_v, width=w, color=PALETTE["vermillion"], label="Rotated Basis $W'=UWV^\\top$")
        for i in range(len(opts)):
            top = max(orig_v[i], rot_v[i])
            ax.text(x[i], top + 0.008, f"$|\\Delta L|$={rel_d[i]:.2f}%\n$\\Delta\\theta$={p_diff[i]:.1f}%",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                    color=PALETTE["vermillion"] if rel_d[i] > 10.0 else PALETTE["green"])
        ax.set_xticks(x)
        ax.set_xticklabels(opt_labels, fontsize=8.8, fontweight="bold")
        ax.set_ylim(0, max(orig_v + rot_v) * 1.30)
        ax.set_ylabel("Final Validation Loss (200 Steps)")
        ax.set_title(ptitle)
        ax.legend(loc="upper left", fontsize=7.6)

    # Panel C: Theory checks + Weak singular direction amplification trap
    ax_c = axes[2]
    t_names = [
        "Muon Exact Polar\nAmplification",
        "Muon NS5\nAmplification",
        "1 / AdamW 2D\nCosine (1/0.707)",
    ]
    # All values pulled directly from exp4 theory_checks
    amp_exact = th["muon_exact_polar_amplification"]
    amp_ns5 = th["muon_ns5_amplification"]
    adam_inv_cos = 1.0 / th["adamw_2d_sign_rot_cosine"]
    vals_c = [amp_exact, amp_ns5, adam_inv_cos]
    cols_c = [PALETTE["wine"], PALETTE["orange"], PALETTE["blue"]]
    bars_c = ax_c.bar(np.arange(len(t_names)), vals_c, width=0.5, color=cols_c, alpha=0.88)
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.8, 35000)
    for b, v in zip(bars_c, vals_c):
        ax_c.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:,.1f}x", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    info = (
        f"Theory Verification:\n"
        f"• NS5 Bilat. Err: {th['muon_ns5_fp64_equivariance_rel_err']:.2e}\n"
        f"• AdamW 2D Cos: {th['adamw_2d_sign_rot_cosine']:.4f} (45 deg)\n"
        f"• Weak-Dir Probe: diag(1, {th['muon_weak_singular_eps']:.0e})"
    )
    ax_c.text(0.97, 0.96, info, transform=ax_c.transAxes, ha="right", va="top", fontsize=7.6,
              bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=PALETTE["orange"], lw=0.8))

    ax_c.set_xticks(np.arange(len(t_names)))
    ax_c.set_xticklabels(t_names, fontsize=8.0)
    ax_c.set_ylabel("Amplification / Distortion Factor (log scale)")
    ax_c.set_title("C. Muon Weak-Singular Trap & Equivariance Checks")

    save_fig(fig, "fig07_adamw_vs_muon_rotation.png")


# ---------------------------------------------------------------------------
# Fig 08: Exp5 Part A Real WallOssMcore Gradient Telemetry & Update Collapse
# ---------------------------------------------------------------------------
def plot_fig08(exp5: Dict[str, Any]) -> None:
    tel = exp5["part_a_walloss_telemetry"]["telemetry_by_step"]
    ana = exp5["part_a_walloss_telemetry"]["analytic_deadzone"]
    steps_sorted = sorted(tel.keys(), key=int)
    step_last = steps_sorted[-1]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.4))
    plt.subplots_adjust(hspace=0.38, wspace=0.25)

    # Panel A: Real WallOssMcore p_newzero across G=16, 32, 64 at step 100
    ax_a = axes[0, 0]
    probe_items = [
        ("layers.0.a_mlp.linear_fc2", "G_W", "L0 a_mlp.fc2 G_W"),
        ("layers.0.p_qkv", "D", "L0 p_qkv D"),
        ("layers.2.p_mlp.linear_fc2", "G_W", "L2 p_mlp.fc2 G_W"),
        ("layers.0.p_qkv", "G_X", "L0 p_qkv G_X"),
        ("action_preprocessor.w2", "D", "ActionHead w2 D"),
        ("layers.0.a_qkv", "G_W", "L0 a_qkv G_W"),
        ("visual.blocks.0.mlp.linear_fc1", "D", "ViT blk0.fc1 D"),
        ("visual.blocks.3.mlp.linear_fc2", "G_W", "ViT blk3.fc2 G_W"),
    ]
    y = np.arange(len(probe_items))
    h = 0.25
    pz16 = [tel[step_last][ln][k]["p_newzero_g16"] * 100.0 for ln, k, _ in probe_items]
    pz32 = [tel[step_last][ln][k]["p_newzero_g32"] * 100.0 for ln, k, _ in probe_items]
    pz64 = [tel[step_last][ln][k]["p_newzero_g64"] * 100.0 for ln, k, _ in probe_items]

    ax_a.barh(y - h, pz16, height=h, color=PALETTE["blue"], label="NVFP4 G=16")
    ax_a.barh(y, pz32, height=h, color=PALETTE["orange"], label="MXFP4 G=32")
    ax_a.barh(y + h, pz64, height=h, color=PALETTE["vermillion"], label="Group G=64")

    ax_a.axvline(ana["g16"]["p_newzero"] * 100.0, color=PALETTE["blue"], ls=":", lw=1.1, label=f"Analytic G=16 ({ana['g16']['p_newzero']*100:.2f}%)")
    ax_a.axvline(ana["g64"]["p_newzero"] * 100.0, color=PALETTE["vermillion"], ls=":", lw=1.1, label=f"Analytic G=64 ({ana['g64']['p_newzero']*100:.2f}%)")

    for i in range(len(probe_items)):
        ax_a.text(max(pz16[i], pz64[i]) + 1.2, i, f"{pz16[i]:.1f}% / {pz64[i]:.1f}%", va="center", fontsize=7.2)

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([lbl for _, _, lbl in probe_items], fontsize=8.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 108)
    ax_a.set_xlabel("Newly-Zeroed Nonzero Fraction $p_{\\mathrm{newzero}}$ (%)")
    ax_a.set_title(f"A. Real WallOssMcore Gradient Zeroing (Step {step_last})")
    ax_a.legend(loc="lower right", fontsize=7.0)

    # Panel B: Crest Factor & Kurtosis Evolution Across Steps 1, 20, 50, 100
    ax_b = axes[0, 1]
    step_nums = [int(s) for s in steps_sorted]
    traj_items = [
        ("layers.0.p_qkv", "D", "L0 p_qkv D", PALETTE["vermillion"], "-"),
        ("layers.2.p_mlp.linear_fc2", "G_W", "L2 p_mlp.fc2 G_W", PALETTE["blue"], "-"),
        ("layers.0.p_qkv", "G_W", "L0 p_qkv G_W", PALETTE["green"], "--"),
        ("layers.0.p_mlp.linear_fc1", "D", "L0 p_mlp.fc1 D", PALETTE["orange"], "-."),
        ("layers.0.a_mlp.linear_fc2", "G_W", "L0 a_mlp.fc2 G_W", PALETTE["purple"], ":"),
    ]
    max_crest = 100.0
    for ln, k, lbl, col, ls in traj_items:
        crests = [tel[s][ln][k]["crest_factor"] for s in steps_sorted]
        max_crest = max(max_crest, max(crests))
        kurts = [max(tel[s][ln][k]["kurtosis"], 1.0) for s in steps_sorted]
        ax_b.plot(step_nums, crests, color=col, ls=ls, marker="o", ms=4.5, lw=1.8,
                  label=f"{lbl} (max kurt={max(kurts):,.0f})")
    ax_b.set_yscale("log")
    ax_b.set_ylim(1.8, max_crest * 1.8)
    ax_b.set_xticks(step_nums)
    ax_b.set_title("B. Real WallOssMcore Gradient Crest Factor Trajectory")
    ax_b.set_xlabel("Training Step")
    ax_b.set_ylabel("Crest Factor $\\|g\\|_\\infty / \\mathrm{RMS}(g)$ (log)")
    ax_b.legend(loc="lower right", fontsize=7.1)

    # Panel C: Gradient Cosine (~0.996) vs AdamW & Muon Update Cosine Collapse
    ax_c = axes[1, 0]
    collapse_items = [
        ("analytic_g16", None, "Analytic G=16 (15/16)"),
        ("layers.0.a_mlp.linear_fc2", "G_W", "L0 a_mlp.fc2 G_W (s1)"),
        ("action_preprocessor.w2", "D", "ActionHead w2 D (s50)"),
        ("layers.0.a_qkv", "G_W", "L0 a_qkv G_W (s1)"),
        ("visual.blocks.0.qkv", "G_W", "ViT blk0.qkv G_W (s1)"),
        ("layers.2.p_mlp.linear_fc2", "G_W", "L2 p_mlp.fc2 G_W (s1)"),
    ]
    step_for_item = [None, "1", "50", "1", "1", "1"]
    xc = np.arange(len(collapse_items))
    wc = 0.26
    g_cos, adm_cos, mu_cos = [], [], []
    for (ln, k, _), st in zip(collapse_items, step_for_item):
        if ln == "analytic_g16":
            g_cos.append(ana["g16"]["grad_cosine"])
            adm_cos.append(ana["g16"]["adamw_update_cosine"])
            mu_cos.append(np.nan)
        else:
            m = tel[st][ln][k]
            g_cos.append(m["grad_cosine"])
            adm_cos.append(m["adamw_update_cosine"])
            mu_cos.append(m["muon_update_cosine"])

    ax_c.bar(xc - wc, g_cos, width=wc, color=PALETTE["gray"], label="Raw Grad Cos(g, g_hat)")
    ax_c.bar(xc, adm_cos, width=wc, color=PALETTE["vermillion"], label="AdamW Update Cos")
    mu_plot = [0.0 if np.isnan(v) else v for v in mu_cos]
    ax_c.bar(xc + wc, mu_plot, width=wc, color=PALETTE["blue"], label="Muon NS5 Update Cos")

    for i in range(len(collapse_items)):
        ax_c.text(xc[i] - wc, g_cos[i] + 0.015, f"{g_cos[i]:.3f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
        ax_c.text(xc[i], adm_cos[i] + 0.015, f"{adm_cos[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["vermillion"])
        if not np.isnan(mu_cos[i]):
            ax_c.text(xc[i] + wc, mu_cos[i] + 0.015, f"{mu_cos[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["blue"])

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, _, lbl in collapse_items], rotation=22, ha="right", fontsize=7.6)
    ax_c.set_ylim(0, 1.32)
    ax_c.set_ylabel("Cosine Similarity")
    ax_c.set_title("C. Illusion of Raw Cosine (~0.996) vs Optimizer Update Collapse")
    ax_c.legend(loc="upper right", fontsize=7.3, ncol=2)

    # Panel D: All real WallOss telemetry scatter: p_newzero_g16 vs update cosines
    ax_d = axes[1, 1]
    all_pz, all_gcos, all_adam, all_muon = [], [], [], []
    for st in steps_sorted:
        for ln, d in tel[st].items():
            for k in ("G_W", "D", "G_X"):
                m = d.get(k)
                if m is None:
                    continue
                all_pz.append(m["p_newzero_g16"] * 100.0)
                all_gcos.append(m["grad_cosine"])
                all_adam.append(m["adamw_update_cosine"])
                all_muon.append(m["muon_update_cosine"])

    ax_d.scatter(all_pz, all_gcos, color=PALETTE["gray"], marker="^", s=22, alpha=0.6, label=f"Raw Grad Cosine (all {len(all_pz)} probes)")
    ax_d.scatter(all_pz, all_adam, color=PALETTE["vermillion"], marker="o", s=28, alpha=0.75, label="Stateful AdamW Update Cosine")
    ax_d.scatter(all_pz, all_muon, color=PALETTE["blue"], marker="s", s=24, alpha=0.65, label="Muon NS5 Update Cosine")
    ax_d.set_xlabel("Newly-Zeroed Nonzero Fraction $p_{\\mathrm{newzero}}$ (G=16, %)")
    ax_d.set_ylabel("Cosine Similarity vs BF16 Update")
    ax_d.set_ylim(0.1, 1.05)
    ax_d.set_title("D. All WallOssMcore Probes: Dead-Zone Zeroing vs Update Fidelity")
    ax_d.legend(loc="lower left", fontsize=7.5)

    save_fig(fig, "fig08_grad_zeroing_walloss.png")


# ---------------------------------------------------------------------------
# Fig 09: Exp5 Part B 1/K SR Sweep, 200-Step Error Feedback & Fake Rescue Trap
# ---------------------------------------------------------------------------
def plot_fig09(exp5: Dict[str, Any]) -> None:
    part_b = exp5["part_b_remedies_ef_sr"]
    sweep = part_b["sr_1_over_k_sweep"]
    ef = part_b["error_feedback_200step"]
    rem = part_b["remedies_comparison"]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.4))
    plt.subplots_adjust(wspace=0.27)

    # Panel A: 1/K SR bias-variance log-log sweep
    ax_a = axes[0]
    ks = sorted(int(k) for k in sweep["unbiased_sr"].keys())
    unb = [sweep["unbiased_sr"][str(k)] for k in ks]
    two = [sweep["two_level_nvfp4_sr"][str(k)] for k in ks]
    clip = [sweep["clipped_biased_sr"][str(k)] for k in ks]

    ax_a.loglog(ks, unb, color=PALETTE["green"], marker="o", lw=2.0,
                label=f"Unbiased SR (slope={sweep['unbiased_sr_slope']:.3f})")
    ax_a.loglog(ks, two, color=PALETTE["blue"], marker="s", lw=1.9,
                label="Two-Level NVFP4 SR (FP8 scale floor)")
    ax_a.loglog(ks, clip, color=PALETTE["vermillion"], marker="^", lw=2.0,
                label=f"Clipped Biased SR (slope={sweep['clipped_biased_sr_slope']:.3f})")
    ref_1k = [unb[0] / k for k in ks]
    ax_a.loglog(ks, ref_1k, color=PALETTE["gray"], ls="--", lw=1.0, label="Ideal $1/K$ slope (-1.0)")

    ax_a.set_title("A. $K$-Repeat Averaging Bias-Variance Test")
    ax_a.set_xlabel("Repeat Count $K$ (log)")
    ax_a.set_ylabel("Mean Squared Error $\\mathbb{E}\\|\\bar{g}_K - g\\|_2^2$ (log)")
    ax_a.legend(loc="lower left", fontsize=7.3)

    # Panel B: 200-step Error Feedback Recovery
    ax_b = axes[1]
    for key, lbl, col in [
        ("walloss_a_mlp_fc2_GW", "WallOss L0 a_mlp.fc2 G_W", PALETTE["blue"]),
        ("stress_1000_to_1", "1000:1 Outlier Stress", PALETTE["vermillion"]),
    ]:
        traj = ef[key]["trajectory"]
        st = [t["step"] for t in traj]
        naive_e = [t["weak_coord_rel_err_naive"] * 100.0 for t in traj]
        ef_e = [t["weak_coord_rel_err_ef"] * 100.0 for t in traj]
        ax_b.plot(st, naive_e, color=col, ls="--", marker="x", lw=1.5, label=f"{lbl} (Naive RTN)")
        ax_b.plot(st, ef_e, color=col, ls="-", marker="o", lw=2.0, label=f"{lbl} (+Error Feedback)")

    fin_wo = ef["walloss_a_mlp_fc2_GW"]["trajectory"][-1]["weak_coord_rel_err_ef"] * 100.0
    ax_b.annotate(f"WallOss G_W EF\nstep 200: {fin_wo:.2f}%", xy=(200, fin_wo), xytext=(110, 18.0),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.0),
                  fontsize=7.8, fontweight="bold", color=PALETTE["blue"])

    ax_b.set_title("B. 200-Step Error Feedback (Position [3] $G_W$)")
    ax_b.set_xlabel("Optimizer Step")
    ax_b.set_ylabel("Cumulative Weak-Coord Rel. Error (%)")
    ax_b.set_ylim(-2, 66)
    ax_b.legend(loc="center right", fontsize=7.1)

    # Panel C: 40:1 vs 1000:1 Rotated-Code vs Decoded-Space Fake Rescue Trap
    ax_c = axes[2]
    cats_c = [
        "40:1\nDirect RTN",
        "40:1\nRHT64+RTN",
        "1000:1\nDirect RTN",
        "1000:1\nRHT64+RTN",
        "WallOss\nfc2 G_W\nRHT64+RTN",
    ]
    decoded_pz = [
        rem["stress_40_to_1"]["direct_rtn"]["p_newzero"] * 100.0,
        rem["stress_40_to_1"]["rht64_rtn"]["p_newzero"] * 100.0,
        rem["stress_1000_to_1"]["direct_rtn"]["p_newzero"] * 100.0,
        rem["stress_1000_to_1"]["rht64_rtn"]["p_newzero"] * 100.0,
        rem["walloss_layers.0.a_mlp.linear_fc2__GW"]["rht64_rtn"]["p_newzero"] * 100.0,
    ]
    rot_code_pz = [
        np.nan,
        rem["stress_40_to_1"]["rht64_rtn"]["rotated_code_zero_rate"] * 100.0,
        np.nan,
        rem["stress_1000_to_1"]["rht64_rtn"]["rotated_code_zero_rate"] * 100.0,
        rem["walloss_layers.0.a_mlp.linear_fc2__GW"]["rht64_rtn"]["rotated_code_zero_rate"] * 100.0,
    ]
    adam_cos = [
        rem["stress_40_to_1"]["direct_rtn"]["adamw_update_cosine"] * 100.0,
        rem["stress_40_to_1"]["rht64_rtn"]["adamw_update_cosine"] * 100.0,
        rem["stress_1000_to_1"]["direct_rtn"]["adamw_update_cosine"] * 100.0,
        rem["stress_1000_to_1"]["rht64_rtn"]["adamw_update_cosine"] * 100.0,
        rem["walloss_layers.0.a_mlp.linear_fc2__GW"]["rht64_rtn"]["adamw_update_cosine"] * 100.0,
    ]

    xc = np.arange(len(cats_c))
    wc = 0.27
    ax_c.bar(xc - wc, [0.0 if np.isnan(v) else v for v in rot_code_pz], width=wc, color=PALETTE["sky"], label="Rotated-Code Zero Rate (%)")
    ax_c.bar(xc, decoded_pz, width=wc, color=PALETTE["vermillion"], label="Decoded Space $p_{\\mathrm{newzero}}$ (%)")
    ax_c.bar(xc + wc, adam_cos, width=wc, color=PALETTE["green"], label="AdamW Update Cosine (x100)")

    ax_c.annotate(f"TRAP: Code=0%\nDecoded={decoded_pz[3]:.1f}%\nAdamW={adam_cos[3]:.1f}%",
                  xy=(3, decoded_pz[3]), xytext=(0.95, 50.0),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["vermillion"], lw=1.1),
                  fontsize=7.6, fontweight="bold", color=PALETTE["vermillion"],
                  bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F0", ec=PALETTE["vermillion"], lw=0.8))

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats_c, fontsize=7.6)
    ax_c.set_ylim(0, 126)
    ax_c.set_ylabel("Percentage / Cosine x100 (%)")
    ax_c.set_title("C. Real vs Fake RHT Rescue (Code vs Decoded Space)")
    ax_c.legend(loc="upper left", fontsize=7.1)

    save_fig(fig, "fig09_sr_bias_variance_and_ef.png")


# ---------------------------------------------------------------------------
# Fig 10: Unified 5-Stage Diagnostic & Megatron-Core VLA NVFP4 Blueprint
# ---------------------------------------------------------------------------
def plot_fig10(
    env: Dict[str, Any],
    exp1: Dict[str, Any],
    exp2: Dict[str, Any],
    exp3: Dict[str, Any],
    exp4: Dict[str, Any],
    exp5: Dict[str, Any],
) -> None:
    fig, ax = plt.subplots(figsize=(16.0, 9.6))
    ax.axis("off")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10.2)

    gpu_name = env["gpu"]["name"]
    n_layers = exp1["meta"]["num_layers_probed"]
    n_adm = exp1["meta"]["num_admissible"]
    thresh = exp1["meta"]["empirical_thresholds"]

    ax.text(8.0, 9.95,
            f"Unified 5-Stage Diagnostic & Megatron-Core VLA NVFP4 Blueprint ({gpu_name})",
            ha="center", va="top", fontsize=13.0, fontweight="bold", color=PALETTE["dark"])
    ax.text(8.0, 9.55,
            "All decision gates & telemetry values extracted directly from RTX 5090 WallOssMcore + controlled GPU experiments (exp1-exp5)",
            ha="center", va="top", fontsize=8.8, color=PALETTE["gray"])

    sc4 = exp4["part_a_in_gemm_rht"]["sanity_checks"]
    abl4 = exp4["part_a_in_gemm_rht"]["ablations"]
    tc4 = exp4["part_b_persistent_rotation_adamw_vs_muon"]["training_comparison"]
    th4 = exp4["part_b_persistent_rotation_adamw_vs_muon"]["theory_checks"]
    jac4 = exp4["part_c_turboquant_jacobians"]["jacobians"]

    tel5_s100 = exp5["part_a_walloss_telemetry"]["telemetry_by_step"]["100"]
    max_pz16_s100 = max(
        m["p_newzero_g16"]
        for d in tel5_s100.values()
        for m in d.values()
        if m is not None
    )
    sr_slope = exp5["part_b_remedies_ef_sr"]["sr_1_over_k_sweep"]["unbiased_sr_slope"]
    ef_end = exp5["part_b_remedies_ef_sr"]["error_feedback_200step"]["walloss_a_mlp_fc2_GW"]["trajectory"][-1]["weak_coord_rel_err_ef"]

    rec2 = exp2["part_a_walloss_libero10"]["recipes"]
    sr2d_ode = rec2["te_nvfp4_sr2d_prefix_vit"]["final_eval"]["ode_10step_l2_vs_bf16"]
    naive_ode = rec2["te_nvfp4_naive_prefix_vit"]["final_eval"]["ode_10step_l2_vs_bf16"]
    allmot_flow = rec2["te_nvfp4_all_mot_pad32"]["final_gaps_vs_bf16"]["rel_flow_loss_gap"]
    pb2 = exp2["part_b_dual_head_ce_vs_flow"]["recipes"]

    corr3 = exp3["predictor_correlations_vs_exp1"]
    eora_fc1_w4a4_16 = exp3["eora_rho_k"]["layers.0.p_mlp.linear_fc1"]["dynamic_W4A4_output_err"]["16"]
    ntk_fc1_500 = exp3["empirical_ntk"]["layers.0.p_mlp.linear_fc1"]["predicted_residual_ratio_by_step"]["500"]
    ntk_w2_lam = exp3["empirical_ntk"]["action_preprocessor.w2"]["ntk_lambda_max"]

    stages = [
        (0.25, 6.25, 4.75, 2.85, "#EFF6FF", PALETTE["blue"],
         "STAGE 1: Hardware, Grid & Rotation Sanity",
         f"• TE SM120 Parity: x={env['nvfp4_self_checks']['te_parity']['1d']['x_dequant_exact_frac']*100:.0f}%, "
         f"w2D={env['nvfp4_self_checks']['te_parity']['2d']['w_dequant_exact_frac']*100:.1f}%\n"
         f"• Packing Rule: pad32 (M % 32 == 0) for TE wgrad_gemm\n"
         f"• Hadamard Norm: 1/sqrt(d) E={sc4['hadamard_energy_1_over_sqrt_d']:.2f} "
         f"(vs 1/d={sc4['hadamard_energy_buggy_1_over_d_single']:.4f})\n"
         f"• 2D 16x16: cuts W_hat!=W_tilde ({sc4['w_hat_vs_w_tilde_mismatch_1d']*100:.1f}% -> {sc4['w_hat_vs_w_tilde_mismatch_2d']*100:.1f}%)\n"
         f"• Alignment: RHT-16->G16 ({sc4['group_aligned_rht16_into_g16']*100:.1f}% vs G64->16 {sc4['group_contamination_rht64_into_g16']*100:.1f}%)"),

        (5.6, 6.25, 4.75, 2.85, "#ECFDF5", PALETTE["green"],
         "STAGE 2: Pre-Quant Spectral & QAD Gate",
         f"• Admission Criteria (Exp1 n={n_layers} -> {n_adm} Admissible):\n"
         f"   e_act < {thresh['tau_e_act']:.2f}, v_rel < {thresh['tau_v_rel_l2']*100:.1f}%, ODE_L2 < {thresh['tau_ode_l2']:.3f}\n"
         f"• weight_crest |AUC|={corr3['weight_crest']['roc_auc_non_admissible_abs']:.3f} "
         f"(neg. rho={corr3['weight_crest']['spearman_rho_v_rel']:.3f};\n"
         f"   wide Prefix > narrow Action bottleneck)\n"
         f"• Spectral Blindness: W1 vs W2 kappa=1 ({exp3['synthetic_stress_tests']['grid_blindness_2x2']['w2_rel_fro_err']*100:.2f}% err)\n"
         f"• EoRA W4A4 Floor: fc1={eora_fc1_w4a4_16*100:.1f}% | NTK w2 lam={ntk_w2_lam:.2f}\n"
         f"• Local NTK Decay (500 step): p_mlp.fc1 -> {ntk_fc1_500*100:.2f}% resid"),

        (10.95, 6.25, 4.75, 2.85, "#FFF7ED", PALETTE["orange"],
         "STAGE 3: Rotation, Optimizer & Autograd",
         f"• In-GEMM RHT: Wgrad Det-H G=16 = {abl4['wgrad_only__det_hadamard__g16']['rel_gap_vs_bf16']*100:+.1f}% vs BF16\n"
         f"  (Avoid Fprop+Dgrad Rand G=16: {abl4['fprop_dgrad__random__g16']['rel_gap_vs_bf16']*100:+.1f}% neg opt!)\n"
         f"• Persistent W'=UWV^T (NVFP4): AdamW {tc4['nvfp4']['adamw']['rel_val_loss_diff']*100:.1f}% div\n"
         f"  vs Muon {tc4['nvfp4']['muon']['rel_val_loss_diff']*100:.2f}% (weak-dir amp={th4['muon_ns5_amplification']:.1f}x)\n"
         f"• Spherical Norm: sym stopgrad(r) -> ||J-I||_F={jac4['symmetric_stopgrad_ste']['fro_deviation_from_I']:.1f}"),

        (0.25, 2.15, 7.4, 3.45, "#FEF2F2", PALETTE["vermillion"],
         "STAGE 4: Gradient Telemetry, Dead-Zone & Rounding Remedies",
         f"• Real WallOssMcore Step-100 Max p_newzero(G=16): {max_pz16_s100*100:.1f}%\n"
         f"  (L0 p_qkv D={tel5_s100['layers.0.p_qkv']['D']['p_newzero_g16']*100:.1f}%, kurt={tel5_s100['layers.0.p_qkv']['D']['kurtosis']:,.0f})\n"
         f"• Diagnostic Illusion: raw cos ~0.996 vs AdamW update cos\n"
         f"  ({exp5['part_a_walloss_telemetry']['analytic_deadzone']['g16']['adamw_update_cosine']:.2f} analytic, "
         f"{exp5['part_a_walloss_telemetry']['telemetry_by_step']['1']['layers.0.a_mlp.linear_fc2']['G_W']['adamw_update_cosine']:.3f} real a_mlp.fc2)\n"
         f"• Unbiased SR: 1/K slope={sr_slope:.3f} (vs biased={exp5['part_b_remedies_ef_sr']['sr_1_over_k_sweep']['clipped_biased_sr_slope']:.3f})\n"
         f"• Pos [3] G_W EF (200 steps): weak err -> {ef_end*100:.2f}%\n"
         f"• Decoded Check: 1000:1 RHT-64 code=0% -> decoded={exp5['part_b_remedies_ef_sr']['remedies_comparison']['stress_1000_to_1']['rht64_rtn']['p_newzero']*100:.1f}%"),

        (8.35, 2.15, 7.4, 3.45, "#F5F3FF", PALETTE["navy"],
         "STAGE 5: Megatron-Core VLA Mixed-Precision & Flow Eval",
         f"• Quantize (TE NVFP4 SR+2D, {n_adm}/{n_layers}): LM Prefix (16) + ViT Blks (16)\n"
         f"• Keep BF16/FP32 (25/57): ActionHead (5), a_* (16), Stem/Mrg (3), Emb (1)\n"
         f"• WallOssMcore (150 steps): SR+2D cuts ODE L2 {naive_ode:.4f} -> {sr2d_ode:.4f} (-{(1-sr2d_ode/naive_ode)*100:.0f}%)\n"
         f"• Quantizing Action Stream (All-MoT pad32): flow +{allmot_flow*100:.2f}%,\n"
         f"  ODE L2 degrades to {rec2['te_nvfp4_all_mot_pad32']['final_eval']['ode_10step_l2_vs_bf16']:.4f}\n"
         f"• Dual-Head Proxy (Mixed+RHT): CE {pb2['naive']['rel_ce_gap']*100:.2f}%->{pb2['mixed_rht']['rel_ce_gap']*100:.2f}%,\n"
         f"  Flow t>=0.75 MSE {pb2['naive']['rel_v_mse_high_t_gap']*100:.2f}%->{pb2['mixed_rht']['rel_v_mse_high_t_gap']*100:.2f}%"),
    ]

    for x0, y0, w, h, fc, ec, title, body in stages:
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.10", fc=fc, ec=ec, lw=1.5)
        ax.add_patch(box)
        ax.text(x0 + 0.16, y0 + h - 0.16, title, ha="left", va="top", fontsize=9.3, fontweight="bold", color=ec)
        ax.text(x0 + 0.16, y0 + h - 0.54, body, ha="left", va="top", fontsize=7.5, color=PALETTE["dark"], linespacing=1.34)

    # Bottom Production Rule Banner
    banner = FancyBboxPatch((0.25, 0.25), 15.5, 1.4, boxstyle="round,pad=0.10", fc="#F8FAFC", ec=PALETTE["dark"], lw=1.3)
    ax.add_patch(banner)
    ax.text(8.0, 1.40,
            "Production Verdict for Megatron-Core VLA (wall-oss-0.5) on Blackwell SM120",
            ha="center", va="top", fontsize=9.5, fontweight="bold", color=PALETTE["dark"])
    ax.text(8.0, 1.00,
            "Use TE NVFP4BlockScaling (SR + 2D 16x16 weights) ONLY on pad32-aligned Prefix MoT + ViT Blocks, add Wgrad-only block-16 Hadamard + EF where custom kernels allow,\n"
            "never trust scalar (1-t)^2 flow_loss alone — audit CRN t>=0.75 velocity MSE, v_cos, and 10-step ODE trajectory L2 (optional final 20% BF16 cool-down).",
            ha="center", va="top", fontsize=8.1, color=PALETTE["dark"], linespacing=1.32)

    # Arrows connecting Stages 1->2->3->4->5->Verdict
    flow_arrows = [
        ((5.12, 7.67), (5.48, 7.67)),
        ((10.47, 7.67), (10.83, 7.67)),
        ((13.3, 6.13), (5.2, 5.72)),
        ((7.77, 3.85), (8.23, 3.85)),
        ((12.05, 2.05), (12.05, 1.75)),
        ((3.95, 2.05), (3.95, 1.75)),
    ]
    for p1, p2 in flow_arrows:
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14, lw=1.5, color="#475569"))

    save_fig(fig, "fig10_vla_nvfp4_decision_blueprint.png")


# ---------------------------------------------------------------------------
# Fig 11: Exp6 1,200-Step Long-Horizon Convergence & Dual-Head Gap Evolution
# ---------------------------------------------------------------------------
def _rolling_mean(vals: List[float], window: int = 25) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    if len(arr) < window:
        return arr
    cs = np.cumsum(np.insert(arr, 0, 0.0))
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        out[i] = (cs[i + 1] - cs[lo]) / (i - lo + 1)
    return out


def plot_fig11(exp6: Dict[str, Any]) -> None:
    pa = exp6["part_a_walloss_libero10"]["recipes"]
    pb = exp6["part_b_dual_head_ce_vs_flow"]["recipes"]
    num_steps = exp6["meta"]["num_steps"]
    anneal_start = int(0.8 * num_steps)

    pa_order = [
        "bf16_baseline",
        "te_nvfp4_all_mot_naive_pad32",
        "te_nvfp4_naive_prefix_vit",
        "te_nvfp4_sr2d_prefix_vit",
        "te_nvfp4_sr2d_prefix_vit_annealed",
        "te_nvfp4_mixed_scope_annealed",
    ]
    pa_labels = {
        "bf16_baseline": "BF16 Baseline",
        "te_nvfp4_all_mot_naive_pad32": "Unmitigated All-MoT (48L, RTN+1D)",
        "te_nvfp4_naive_prefix_vit": "Scope-Only Naive (32L, RTN+1D)",
        "te_nvfp4_sr2d_prefix_vit": "Round-1 SR+2D (32L)",
        "te_nvfp4_sr2d_prefix_vit_annealed": "Refined SR+2D + Cool-down (Final)",
        "te_nvfp4_mixed_scope_annealed": "Refined Mixed-27 + Cool-down",
    }
    pa_colors = {
        "bf16_baseline": PALETTE["dark"],
        "te_nvfp4_all_mot_naive_pad32": PALETTE["orange"],
        "te_nvfp4_naive_prefix_vit": PALETTE["vermillion"],
        "te_nvfp4_sr2d_prefix_vit": PALETTE["blue"],
        "te_nvfp4_sr2d_prefix_vit_annealed": PALETTE["green"],
        "te_nvfp4_mixed_scope_annealed": PALETTE["purple"],
    }
    pa_ls = {
        "bf16_baseline": "-",
        "te_nvfp4_all_mot_naive_pad32": "-.",
        "te_nvfp4_naive_prefix_vit": "--",
        "te_nvfp4_sr2d_prefix_vit": "-",
        "te_nvfp4_sr2d_prefix_vit_annealed": "-",
        "te_nvfp4_mixed_scope_annealed": ":",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 9.8))
    plt.subplots_adjust(hspace=0.36, wspace=0.24)

    # Panel A: WallOssMcore 1,200-step CRN flow_loss (zoomed 200..1200 + inset 0..1200)
    ax_a = axes[0, 0]
    ax_a.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09, label="Final 20% BF16 Cool-down (961-1200)")
    for rk in pa_order:
        hist = pa[rk]["eval_history"]
        steps = [e["step"] for e in hist if e["step"] >= 200]
        vals = [e["flow_loss"] for e in hist if e["step"] >= 200]
        ax_a.plot(steps, vals, color=pa_colors[rk], ls=pa_ls[rk], marker="o", ms=3.8, lw=1.7, label=pa_labels[rk])

    ax_a.set_title("A. WallOssMcore (LIBERO-10) 1,200-Step CRN flow_loss (Steps 200-1200)")
    ax_a.set_xlabel("Optimizer Step (B=4 x accum=4)")
    ax_a.set_ylabel("CRN Validation flow_loss ($x_{\\mathrm{loss}}$)")
    ax_a.set_xlim(180, num_steps + 25)
    ax_a.set_ylim(0.045, 0.152)
    ax_a.legend(loc="upper right", fontsize=6.7, ncol=1)

    ins_a = ax_a.inset_axes([0.56, 0.34, 0.41, 0.27])
    for rk in pa_order:
        hist = pa[rk]["eval_history"]
        ins_a.plot([e["step"] for e in hist], [e["flow_loss"] for e in hist],
                   color=pa_colors[rk], ls=pa_ls[rk], lw=1.1)
    ins_a.set_title("Full 0-1200 Trajectory", fontsize=7.1)
    ins_a.set_xticks([0, 400, 800, 1200])
    ins_a.tick_params(labelsize=6.4)

    # Panel B: WallOssMcore 1,200-step ODE Trajectory L2 vs BF16 + High-t Velocity MSE inset
    ax_b = axes[0, 1]
    ax_b.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09)
    for rk in pa_order[1:]:
        hist = pa[rk]["eval_history"]
        steps = [e["step"] for e in hist]
        ode = [e["ode_10step_l2_vs_bf16"] for e in hist]
        ax_b.plot(steps, ode, color=pa_colors[rk], ls=pa_ls[rk], marker="s", ms=3.8, lw=1.8, label=pa_labels[rk])

    ode_naive = pa["te_nvfp4_naive_prefix_vit"]["final_eval"]["ode_10step_l2_vs_bf16"]
    ode_sr2d = pa["te_nvfp4_sr2d_prefix_vit"]["final_eval"]["ode_10step_l2_vs_bf16"]
    ode_ann = pa["te_nvfp4_sr2d_prefix_vit_annealed"]["final_eval"]["ode_10step_l2_vs_bf16"]
    ax_b.annotate(
        f"Scope-Only Naive: {ode_naive:.4f}\nSR+2D: {ode_sr2d:.4f} | Final: {ode_ann:.4f}",
        xy=(1200, ode_naive), xytext=(690, 0.67),
        arrowprops=dict(arrowstyle="->", color=PALETTE["vermillion"], lw=1.0),
        fontsize=7.3, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec=PALETTE["vermillion"], lw=0.8),
    )

    ax_b.set_title("B. WallOssMcore 1,200-Step 10-Step ODE Trajectory L2 & High-$t$ $v$-MSE")
    ax_b.set_xlabel("Optimizer Step")
    ax_b.set_ylabel("ODE Endpoint L2 vs BF16 $\\|\\hat{x}_1^{\\mathrm{Q}}-\\hat{x}_1^{\\mathrm{BF16}}\\|_2$")
    ax_b.set_ylim(-0.07, 0.94)
    ax_b.legend(loc="upper left", fontsize=6.9)

    ins_b = ax_b.inset_axes([0.56, 0.06, 0.41, 0.22])
    for rk in pa_order:
        hist = pa[rk]["eval_history"]
        st_hi = [e["step"] for e in hist if e["step"] >= 300]
        v_hi = [e["v_mse_by_t_bucket"]["t_075_100"] for e in hist if e["step"] >= 300]
        ins_b.plot(st_hi, v_hi, color=pa_colors[rk], ls=pa_ls[rk], lw=1.2)
    ins_b.set_title("High-$t$ ($t\\geq 0.75$) Vel MSE (300-1200)", fontsize=6.9)
    ins_b.set_xticks([300, 600, 900, 1200])
    ins_b.tick_params(labelsize=6.3)

    # Panel C: DualHeadProxyModel 1,200-step CE Loss & KL Divergence
    pb_order = ["bf16", "naive", "sr2d", "mixed_rht", "mixed_rht_annealed", "mixed_rht_ms_eden_annealed"]
    pb_labels = {
        "bf16": "BF16 Reference",
        "naive": "NVFP4-Naive",
        "sr2d": "NVFP4-SR+2D",
        "mixed_rht": "Round-1 Mixed+RHT",
        "mixed_rht_annealed": "Refined Mixed+RHT+Cool-down (Final)",
        "mixed_rht_ms_eden_annealed": "Refined Mixed+RHT+MS-EDEN+Cool-down",
    }
    pb_colors = {
        "bf16": PALETTE["dark"],
        "naive": PALETTE["vermillion"],
        "sr2d": PALETTE["orange"],
        "mixed_rht": PALETTE["blue"],
        "mixed_rht_annealed": PALETTE["green"],
        "mixed_rht_ms_eden_annealed": PALETTE["purple"],
    }
    pb_ls = {
        "bf16": "-",
        "naive": "--",
        "sr2d": "-.",
        "mixed_rht": "-",
        "mixed_rht_annealed": "-",
        "mixed_rht_ms_eden_annealed": ":",
    }

    ax_c = axes[1, 0]
    ax_c.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09)
    for rk in pb_order:
        hist = pb[rk]["eval_history"]
        steps = [e["step"] for e in hist if e["step"] >= 300]
        ce = [e["ce_loss"] for e in hist if e["step"] >= 300]
        ax_c.plot(steps, ce, color=pb_colors[rk], ls=pb_ls[rk], marker="o", ms=3.8, lw=1.7, label=pb_labels[rk])

    ax_c.set_title("C. DualHeadProxyModel 1,200-Step Active Discrete CE Loss (300-1200)")
    ax_c.set_xlabel("Optimizer Step (B=32, Cosine LR)")
    ax_c.set_ylabel("Validation Cross-Entropy Loss")
    ax_c.set_xlim(270, num_steps + 30)
    ax_c.set_ylim(1.430, 1.608)
    ax_c.legend(loc="upper right", fontsize=6.7)

    ins_c = ax_c.inset_axes([0.56, 0.37, 0.41, 0.27])
    for rk in pb_order[1:]:
        hist = pb[rk]["eval_history"]
        ins_c.plot([e["step"] for e in hist], [e["kl_div_vs_bf16"] for e in hist],
                   color=pb_colors[rk], ls=pb_ls[rk], lw=1.2)
    ins_c.set_title("KL Divergence vs BF16 (0-1200)", fontsize=6.9)
    ins_c.set_xticks([0, 400, 800, 1200])
    ins_c.tick_params(labelsize=6.3)

    # Panel D: DualHeadProxyModel 1,200-step Flow x_loss & Final Relative Gaps
    ax_d = axes[1, 1]
    ax_d.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09)
    for rk in pb_order:
        hist = pb[rk]["eval_history"]
        steps = [e["step"] for e in hist if e["step"] >= 200]
        xl = [e["flow_x_loss"] for e in hist if e["step"] >= 200]
        ax_d.semilogy(steps, xl, color=pb_colors[rk], ls=pb_ls[rk], marker="s", ms=3.8, lw=1.8, label=pb_labels[rk])

    bf_xl = pb["bf16"]["final_eval"]["flow_x_loss"]
    na_xl = pb["naive"]["final_eval"]["flow_x_loss"]
    ann_xl = pb["mixed_rht_annealed"]["final_eval"]["flow_x_loss"]
    ax_d.annotate(
        f"Naive: {na_xl:.4f} (+{pb['naive']['final_gaps_vs_bf16']['rel_x_loss_gap']*100:.1f}%)\n"
        f"Refined: {ann_xl:.4f} (+{pb['mixed_rht_annealed']['final_gaps_vs_bf16']['rel_x_loss_gap']*100:.1f}%)\n"
        f"BF16: {bf_xl:.4f}",
        xy=(1200, ann_xl), xytext=(635, 0.014),
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.0),
        fontsize=6.9, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=PALETTE["green"], lw=0.8),
    )

    ax_d.set_title("D. DualHeadProxyModel 1,200-Step Active Flow $x_{\\mathrm{loss}}$ (log) & High-$t$ Gap")
    ax_d.set_xlabel("Optimizer Step")
    ax_d.set_ylabel("Flow-Matching $x_{\\mathrm{loss}}$ (log scale)")
    ax_d.set_ylim(1.2e-3, 1.8e-1)
    ax_d.legend(loc="upper left", fontsize=6.5)

    ins_d = ax_d.inset_axes([0.57, 0.67, 0.40, 0.24])
    gap_rks = ["naive", "mixed_rht", "mixed_rht_annealed", "mixed_rht_ms_eden_annealed"]
    gap_short = ["Naive", "RHT", "RHT+Ann", "EDEN+Ann"]
    gap_vals = [pb[rk]["final_gaps_vs_bf16"]["rel_v_mse_high_t_gap"] * 100.0 for rk in gap_rks]
    bars_d = ins_d.bar(np.arange(len(gap_rks)), gap_vals,
                       color=[pb_colors[rk] for rk in gap_rks], width=0.55, alpha=0.88)
    for b, v in zip(bars_d, gap_vals):
        ins_d.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ins_d.set_xticks(np.arange(len(gap_rks)))
    ins_d.set_xticklabels(gap_short, fontsize=6.2)
    ins_d.set_ylim(0, max(gap_vals) * 1.25)
    ins_d.set_title("Final $v$-MSE ($t\\geq 0.75$) Gap (%)", fontsize=6.9)
    ins_d.tick_params(labelsize=6.1)

    save_fig(fig, "fig11_long_horizon_loss_and_dual_head.png")


# ---------------------------------------------------------------------------
# Fig 12: Exp6 Multi-Dimensional R3 Telemetry Dynamics Across 1,200 Steps
# ---------------------------------------------------------------------------
def plot_fig12(exp6: Dict[str, Any]) -> None:
    pa = exp6["part_a_walloss_libero10"]["recipes"]
    pb = exp6["part_b_dual_head_ce_vs_flow"]["recipes"]
    num_steps = exp6["meta"]["num_steps"]
    anneal_start = int(0.8 * num_steps)

    pa_show = [
        ("bf16_baseline", "BF16 Baseline", PALETTE["dark"], "-"),
        ("te_nvfp4_all_mot_naive_pad32", "All-MoT Naive (48L)", PALETTE["orange"], "-."),
        ("te_nvfp4_naive_prefix_vit", "Scope-Only Naive (32L)", PALETTE["vermillion"], "--"),
        ("te_nvfp4_sr2d_prefix_vit", "Round-1 SR+2D (32L)", PALETTE["blue"], "-"),
        ("te_nvfp4_sr2d_prefix_vit_annealed", "Refined SR+2D+Cool-down", PALETTE["green"], "-"),
    ]

    fig = plt.figure(figsize=(15.8, 10.2))
    outer = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25)

    # Panel A: Grad norm moving avg + update-to-weight ratio & clip fraction
    gs_a = outer[0, 0].subgridspec(2, 1, height_ratios=[1.2, 1.0], hspace=0.38)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])

    for rk, lbl, col, ls in pa_show:
        ps = pa[rk]["per_step"]
        steps = [r["step"] for r in ps]
        gn = _rolling_mean([r["grad_norm"] for r in ps], window=40)
        uw = _rolling_mean([r["update_to_weight_ratio"] * 1e4 for r in ps], window=40)
        ax_a1.plot(steps, gn, color=col, ls=ls, lw=1.5, label=lbl)
        ax_a2.plot(steps, uw, color=col, ls=ls, lw=1.5)

    ax_a1.axhline(1.0, color=PALETTE["wine"], ls=":", lw=1.1, label="Clip Threshold (1.0)")
    ax_a1.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.08)
    ax_a1.set_title("A. WallOssMcore Gradient Norm, Update Ratio & Clip Fraction (1,200 Steps)")
    ax_a1.set_ylabel("40-Step Avg Grad Norm")
    ax_a1.set_xlim(1, num_steps)
    ax_a1.legend(loc="upper right", fontsize=6.7, ncol=2)

    ax_a2.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.08)
    ax_a2.set_xlabel("Optimizer Step")
    ax_a2.set_ylabel("Update Ratio $\\|\\Delta\\theta\\|_2/\\|\\theta\\|_2$ ($\\times 10^{-4}$)")
    ax_a2.set_xlim(1, num_steps)
    ax_a2.set_ylim(0, 4.6)

    ins_a2 = ax_a2.inset_axes([0.54, 0.46, 0.43, 0.49])
    clip_rks = [r[0] for r in pa_show]
    clip_lbls = ["BF16", "AllMoT", "Naive", "SR2D", "Final"]
    clip_all = [pa[rk]["clip_fraction"] * 100.0 for rk in clip_rks]
    clip_late = [pa[rk]["late_clip_fraction"] * 100.0 for rk in clip_rks]
    xc = np.arange(len(clip_rks))
    ins_a2.bar(xc - 0.18, clip_all, width=0.35, color=PALETTE["sky"], label="All 1-1200")
    ins_a2.bar(xc + 0.18, clip_late, width=0.35, color=PALETTE["vermillion"], label="Late 800-1200")
    ins_a2.set_xticks(xc)
    ins_a2.set_xticklabels(clip_lbls, fontsize=6.2)
    ins_a2.set_ylabel("Clip %", fontsize=6.5)
    ins_a2.tick_params(labelsize=6.2)
    ins_a2.legend(loc="upper right", fontsize=5.8)

    # Panel B: Weight & Activation Kurtosis + Outlier Fraction Dynamics
    ax_b = fig.add_subplot(outer[0, 1])
    probes_final = pa["te_nvfp4_sr2d_prefix_vit_annealed"]["tensor_probes"]
    p_steps = [tp["step"] for tp in probes_final]
    kurt_layers = [
        ("layers.2.p_mlp.linear_fc2", "act_kurtosis", "L2 p_mlp.fc2 Act Kurtosis", PALETTE["vermillion"], "-"),
        ("layers.2.p_mlp.linear_fc2", "grad_kurtosis", "L2 p_mlp.fc2 Grad Kurtosis", PALETTE["orange"], "--"),
        ("layers.0.p_qkv", "grad_kurtosis", "L0 p_qkv Grad Kurtosis", PALETTE["blue"], "-"),
        ("layers.0.p_qkv", "act_kurtosis", "L0 p_qkv Act Kurtosis", PALETTE["sky"], "-."),
        ("visual.blocks.0.qkv", "grad_kurtosis", "ViT blk0.qkv Grad Kurtosis", PALETTE["purple"], "-"),
        ("visual.blocks.0.qkv", "act_kurtosis", "ViT blk0.qkv Act Kurtosis", PALETTE["green"], ":"),
        ("action_preprocessor.w2", "act_kurtosis", "ActionHead w2 Act Kurtosis", PALETTE["gray"], "--"),
    ]
    for ln, mkey, lbl, col, ls in kurt_layers:
        vals = [tp["layers"][ln][mkey] for tp in probes_final]
        ax_b.semilogy(p_steps, vals, color=col, ls=ls, marker="o", ms=3.5, lw=1.6, label=lbl)

    ax_b.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.08)
    ax_b.set_title("B. WallOssMcore Activation & Gradient Kurtosis Dynamics (Steps 1-1200)")
    ax_b.set_xlabel("Probe Step")
    ax_b.set_ylabel("Excess Kurtosis (log scale)")
    ax_b.set_ylim(1.55, 7.5e5)
    ax_b.legend(
        loc="lower left",
        bbox_to_anchor=(0.008, 0.06),
        fontsize=5.4,
        ncol=2,
        columnspacing=0.7,
        handlelength=1.5,
        handletextpad=0.35,
        borderpad=0.3,
        labelspacing=0.28,
    )

    ins_b = ax_b.inset_axes([0.575, 0.086, 0.395, 0.155])
    for rk, lbl, col, ls in [
        ("bf16_baseline", "BF16", PALETTE["dark"], "-"),
        ("te_nvfp4_sr2d_prefix_vit", "SR+2D", PALETTE["blue"], "--"),
        ("te_nvfp4_sr2d_prefix_vit_annealed", "Final", PALETTE["green"], "-"),
    ]:
        tps = pa[rk]["tensor_probes"]
        ins_b.plot([t["step"] for t in tps], [t["summary"]["mean_act_outlier_frac_3std"] * 100.0 for t in tps],
                   color=col, ls=ls, lw=1.3, label=lbl)
    ins_b.set_title("Mean Act >3$\\sigma$ Outlier (%)", fontsize=6.6, pad=2.0)
    ins_b.set_xticks([0, 400, 800, 1200])
    ins_b.tick_params(labelsize=5.9)
    ins_b.legend(loc="lower right", fontsize=5.5)

    # Panel C: SQNR (dB) & p_newzero_g16 across 1,200 steps
    gs_c = outer[1, 0].subgridspec(1, 2, wspace=0.28)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])

    for rk, lbl, col, ls in [
        ("bf16_baseline", "BF16 (CF Probe)", PALETTE["dark"], "--"),
        ("te_nvfp4_sr2d_prefix_vit", "SR+2D", PALETTE["blue"], "-"),
        ("te_nvfp4_sr2d_prefix_vit_annealed", "SR+2D+Cool-down", PALETTE["green"], "-"),
    ]:
        tps = pa[rk]["tensor_probes"]
        st = [t["step"] for t in tps]
        ax_c1.plot(st, [t["summary"]["mean_act_sqnr_db"] for t in tps], color=col, ls=":", lw=1.4, label=f"{lbl} Act")
        ax_c1.plot(st, [t["summary"]["mean_grad_sqnr_db"] for t in tps], color=col, ls=ls, marker="o", ms=3.2, lw=1.7, label=f"{lbl} Grad")

    ax_c1.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09)
    ax_c1.set_title("C1. Mean Act & Grad SQNR (dB)")
    ax_c1.set_xlabel("Probe Step")
    ax_c1.set_ylabel("SQNR (dB)")
    ax_c1.set_ylim(15.2, 26.2)
    ax_c1.legend(loc="lower left", fontsize=6.1, ncol=1)

    pz_layers = [
        ("layers.2.p_mlp.linear_fc2", "L2 p_mlp.fc2", PALETTE["vermillion"], "-"),
        ("layers.0.a_mlp.linear_fc2", "L0 a_mlp.fc2", PALETTE["orange"], "-"),
        ("visual.blocks.3.mlp.linear_fc2", "ViT blk3.fc2", PALETTE["purple"], "--"),
        ("visual.blocks.0.qkv", "ViT blk0.qkv", PALETTE["blue"], "-."),
        ("layers.0.p_qkv", "L0 p_qkv", PALETTE["green"], ":"),
        ("action_preprocessor.w2", "ActionHead w2", PALETTE["gray"], "-"),
    ]
    for ln, lbl, col, ls in pz_layers:
        vals = [t["layers"][ln]["p_newzero_g16"] * 100.0 for t in probes_final]
        ax_c2.plot(p_steps, vals, color=col, ls=ls, marker="s", ms=3.0, lw=1.6, label=lbl)

    ax_c2.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09)
    ax_c2.set_title("C2. Per-Layer $p_{\\mathrm{newzero}}$ (G=16, %)")
    ax_c2.set_xlabel("Probe Step")
    ax_c2.set_ylabel("$p_{\\mathrm{newzero}}$ (%)")
    ax_c2.set_ylim(0, 82)
    ax_c2.legend(loc="upper right", fontsize=6.2, ncol=1)

    # Panel D: Throughput & Peak VRAM Overhead (Part A WallOssMcore + Part B DualHeadProxy)
    gs_d = outer[1, 1].subgridspec(1, 2, wspace=0.35)
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d2 = fig.add_subplot(gs_d[1])

    pa_perf_rks = [
        ("bf16_baseline", "BF16"),
        ("te_nvfp4_all_mot_naive_pad32", "AllMoT"),
        ("te_nvfp4_naive_prefix_vit", "Naive32"),
        ("te_nvfp4_sr2d_prefix_vit", "SR+2D"),
        ("te_nvfp4_sr2d_prefix_vit_annealed", "Final"),
        ("te_nvfp4_mixed_scope_annealed", "Mix27"),
    ]
    x_pa = np.arange(len(pa_perf_rks))
    pa_sps = [pa[rk]["mean_samples_per_sec"] for rk, _ in pa_perf_rks]
    pa_step_ms = [pa[rk]["mean_step_sec"] * 1000.0 for rk, _ in pa_perf_rks]
    pa_vram_gib = [pa[rk]["peak_vram_mib"] / 1024.0 for rk, _ in pa_perf_rks]
    pa_colors_map = {
        "bf16_baseline": PALETTE["dark"],
        "te_nvfp4_all_mot_naive_pad32": PALETTE["orange"],
        "te_nvfp4_naive_prefix_vit": PALETTE["vermillion"],
        "te_nvfp4_sr2d_prefix_vit": PALETTE["blue"],
        "te_nvfp4_sr2d_prefix_vit_annealed": PALETTE["green"],
        "te_nvfp4_mixed_scope_annealed": PALETTE["purple"],
    }
    bars_d1 = ax_d1.bar(x_pa, pa_sps, width=0.58,
                        color=[pa_colors_map[rk] for rk, _ in pa_perf_rks], alpha=0.88)
    for b, sps, ms in zip(bars_d1, pa_sps, pa_step_ms):
        ax_d1.text(b.get_x() + b.get_width() / 2, sps + 0.8, f"{sps:.1f}\n({ms:.0f}ms)",
                   ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax_d1.set_xticks(x_pa)
    ax_d1.set_xticklabels([lbl for _, lbl in pa_perf_rks], rotation=22, ha="right", fontsize=7.2)
    ax_d1.set_ylim(0, max(pa_sps) * 1.28)
    ax_d1.set_ylabel("Throughput (samples/s)")
    ax_d1.set_title(f"D1. WallOssMcore Speed\n(Peak VRAM: {min(pa_vram_gib):.2f}-{max(pa_vram_gib):.2f} GiB)")

    pb_perf_rks = [
        ("bf16", "BF16"),
        ("naive", "Naive"),
        ("sr2d", "SR+2D"),
        ("mixed_rht", "RHT"),
        ("mixed_rht_annealed", "RHT+Ann"),
        ("mixed_rht_ms_eden_annealed", "EDEN+Ann"),
    ]
    pb_cols_map = {
        "bf16": PALETTE["dark"],
        "naive": PALETTE["vermillion"],
        "sr2d": PALETTE["orange"],
        "mixed_rht": PALETTE["blue"],
        "mixed_rht_annealed": PALETTE["green"],
        "mixed_rht_ms_eden_annealed": PALETTE["purple"],
    }
    x_pb = np.arange(len(pb_perf_rks))
    pb_ms = [pb[rk]["mean_step_sec"] * 1000.0 for rk, _ in pb_perf_rks]
    pb_vram = [pb[rk]["peak_vram_mib"] for rk, _ in pb_perf_rks]
    bars_d2 = ax_d2.bar(x_pb, pb_ms, width=0.52,
                        color=[pb_cols_map[rk] for rk, _ in pb_perf_rks], alpha=0.88)
    for b, ms, vr in zip(bars_d2, pb_ms, pb_vram):
        ax_d2.text(b.get_x() + b.get_width() / 2, ms + 1.2, f"{ms:.1f}ms\n{vr:.0f}M",
                   ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax_d2.set_xticks(x_pb)
    ax_d2.set_xticklabels([lbl for _, lbl in pb_perf_rks], rotation=22, ha="right", fontsize=7.2)
    ax_d2.set_ylim(0, max(pb_ms) * 1.28)
    ax_d2.set_ylabel("Mean Step Latency (ms, Sim vs BF16)")
    ax_d2.set_title("D2. DualHeadProxy Step Time & VRAM\n(Pure-PyTorch E2M1 Sim + Cool-down)")

    save_fig(fig, "fig12_long_horizon_telemetry_dynamics.png")


# ---------------------------------------------------------------------------
# Fig 13: Exp6 R2 First-Principles Diagnostics & Refinement Closed Loop
# ---------------------------------------------------------------------------
def plot_fig13(exp6: Dict[str, Any]) -> None:
    r2 = exp6["r2_diagnostics_and_refinement"]
    pa = exp6["part_a_walloss_libero10"]["recipes"]
    pb = exp6["part_b_dual_head_ce_vs_flow"]["recipes"]
    num_steps = exp6["meta"]["num_steps"]
    anneal_start = int(0.8 * num_steps)

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 9.6))
    plt.subplots_adjust(hspace=0.38, wspace=0.25)

    # Panel A: R2 Gate T1 Diagnosis on WallOssMcore (Late Spikes >2x & Late Loss Std)
    ax_a = axes[0, 0]
    pa_rks = [
        ("bf16_baseline", "BF16"),
        ("te_nvfp4_all_mot_naive_pad32", "All-MoT\nNaive"),
        ("te_nvfp4_naive_prefix_vit", "Scope\nNaive"),
        ("te_nvfp4_sr2d_prefix_vit", "Round-1\nSR+2D (T1!)"),
        ("te_nvfp4_sr2d_prefix_vit_annealed", "Refined\nSR+2D+Ann"),
        ("te_nvfp4_mixed_scope_annealed", "Refined\nMix27+Ann"),
    ]
    x_a = np.arange(len(pa_rks))
    spikes = [pa[rk]["stability_summary"]["late_spike_count_gt_2x"] for rk, _ in pa_rks]
    late_std_x100 = [pa[rk]["stability_summary"]["late_loss_std"] * 100.0 for rk, _ in pa_rks]

    w = 0.36
    b1 = ax_a.bar(x_a - w / 2, spikes, width=w, color=PALETTE["vermillion"], alpha=0.88, label="Late Spikes (>2x Roll-50 Med)")
    b2 = ax_a.bar(x_a + w / 2, late_std_x100, width=w, color=PALETTE["blue"], alpha=0.88, label="Late Loss Std (x100, Steps 800-1200)")
    for b, v in zip(b1, spikes):
        ax_a.text(b.get_x() + b.get_width() / 2, v + 0.10, f"{v:d}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["vermillion"])
    for b, v in zip(b2, late_std_x100):
        ax_a.text(b.get_x() + b.get_width() / 2, v + 0.10, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["blue"])

    t1_info = r2["trigger_gates"]["part_a_te_nvfp4_sr2d_prefix_vit"]
    ax_a.annotate(
        f"R2 Gate T1 Triggered:\n{t1_info['late_spike_count_gt_2x']} spikes > 2x, late clip {t1_info['late_clip_fraction']*100:.1f}%\n"
        f"Cool-down cuts spikes -> 0",
        xy=(3 - w / 2, spikes[3]), xytext=(3.65, max(spikes) * 0.86),
        arrowprops=dict(arrowstyle="->", color=PALETTE["vermillion"], lw=1.1),
        fontsize=7.6, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec=PALETTE["vermillion"], lw=0.8),
    )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl in pa_rks], fontsize=8.0)
    ax_a.set_ylim(0, max(spikes + late_std_x100) * 1.24)
    ax_a.set_ylabel("Spike Count / Late Loss Std (x100)")
    ax_a.set_title("A. Part A R2 Gate T1: Late-Stage Variance Floor & Spike Elimination")
    ax_a.legend(loc="upper left", fontsize=7.4)

    # Panel B: WallOssMcore Late-Stage Train Flow Loss (Steps 300..1200) Before vs After Cool-down
    ax_b = axes[0, 1]
    ax_b.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.10, label="BF16 Precision Cool-down (961-1200)")
    late_specs = [
        ("bf16_baseline", "BF16 Baseline", PALETTE["dark"], "-", 1.6),
        ("te_nvfp4_sr2d_prefix_vit", "Round-1 SR+2D (Unannealed)", PALETTE["vermillion"], "--", 1.8),
        ("te_nvfp4_sr2d_prefix_vit_annealed", "Refined SR+2D + Cool-down", PALETTE["green"], "-", 2.0),
        ("te_nvfp4_mixed_scope_annealed", "Refined Mixed-27 + Cool-down", PALETTE["purple"], ":", 1.8),
    ]
    for rk, lbl, col, ls, lw in late_specs:
        ps = pa[rk]["per_step"]
        st = [r["step"] for r in ps if r["step"] >= 300]
        raw = [r["train_flow_loss"] for r in ps]
        smooth = _rolling_mean(raw, window=25)[299:]
        ax_b.plot(st, smooth, color=col, ls=ls, lw=lw, label=lbl)

    # Highlight raw spikes > 2x rolling median for unannealed SR+2D (step >= 300)
    ps_sr2d = pa["te_nvfp4_sr2d_prefix_vit"]["per_step"]
    losses_sr2d = np.array([r["train_flow_loss"] for r in ps_sr2d])
    spike_x, spike_y = [], []
    for idx in range(299, len(losses_sr2d)):
        med = np.median(losses_sr2d[max(0, idx - 50):idx])
        if med > 0 and losses_sr2d[idx] > 2.0 * med:
            spike_x.append(ps_sr2d[idx]["step"])
            spike_y.append(losses_sr2d[idx])
    if spike_x:
        ax_b.scatter(spike_x, spike_y, color=PALETTE["vermillion"], marker="x", s=46, zorder=6,
                     label=f"SR+2D Raw Spikes >2x ({len(spike_x)} pts)")

    ax_b.set_title("B. Part A Late-Stage (300-1200) Train Flow Loss & Spike Suppression")
    ax_b.set_xlabel("Optimizer Step (25-Step Rolling Mean + Raw >2x Spikes)")
    ax_b.set_ylabel("Training flow_loss")
    ax_b.set_xlim(300, num_steps + 15)
    ax_b.set_ylim(0.055, 0.255)
    ax_b.legend(loc="upper right", fontsize=7.0)

    # Panel C: Part B R2 Gate T2 Diagnosis & Refinement (Steps 500..1200)
    ax_c = axes[1, 0]
    ax_c.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.10, label="BF16 Precision Cool-down (961-1200)")
    pb_ref_specs = [
        ("bf16", "BF16 Reference", PALETTE["dark"], "-"),
        ("mixed_rht", "Round-1 Mixed+RHT (T2 Triggered)", PALETTE["vermillion"], "--"),
        ("mixed_rht_annealed", "Refined Mixed+RHT + Cool-down", PALETTE["green"], "-"),
        ("mixed_rht_ms_eden_annealed", "Refined Mixed+RHT+MS-EDEN+Cool-down", PALETTE["blue"], "-."),
    ]
    for rk, lbl, col, ls in pb_ref_specs:
        hist = pb[rk]["eval_history"]
        st = [e["step"] for e in hist if e["step"] >= 500]
        vm = [e["v_mse_t_ge_075"] for e in hist if e["step"] >= 500]
        ax_c.plot(st, vm, color=col, ls=ls, marker="o", ms=4.2, lw=1.9, label=lbl)

    t2_info = r2["trigger_gates"]["part_b_mixed_rht"]
    fin_ann_gap = pb["mixed_rht_annealed"]["final_gaps_vs_bf16"]["rel_v_mse_high_t_gap"] * 100.0
    fin_eden_gap = pb["mixed_rht_ms_eden_annealed"]["final_gaps_vs_bf16"]["rel_v_mse_high_t_gap"] * 100.0
    ax_c.annotate(
        f"R2 Gate T2: +{t2_info['rel_v_mse_high_t_gap']*100:.2f}% ->\n"
        f"Cool-down: +{fin_ann_gap:.2f}% | MS-EDEN+Ann: +{fin_eden_gap:.2f}%",
        xy=(1200, pb["mixed_rht_ms_eden_annealed"]["final_eval"]["v_mse_t_ge_075"]),
        xytext=(515, 0.200),
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.1),
        fontsize=7.3, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=PALETTE["green"], lw=0.8),
    )

    ax_c.set_title("C. Part B R2 Gate T2: High-$t$ ($t\\geq 0.75$) Vel MSE Asymptotic Gap Closure")
    ax_c.set_xlabel("Optimizer Step (Steps 500-1200)")
    ax_c.set_ylabel("High-$t$ Velocity MSE ($t\\geq 0.75$)")
    ax_c.set_xlim(485, num_steps + 25)
    ax_c.set_ylim(0.172, 0.385)
    ax_c.legend(loc="upper right", fontsize=7.0)

    # Panel D: End-to-End 1,200-Step Closed-Loop Scorecard (Unmitigated vs Round-1 vs Final Refined)
    ax_d = axes[1, 1]
    score_labels = [
        "WallOss\nODE L2\n(x100)",
        "WallOss\n1-v_cos\n(%)",
        "WallOss\nSpikes\n(>2x)",
        "DualHead\nCE Gap\n(%)",
        "DualHead\nx_loss\nGap (%)",
        "DualHead\nHigh-t\nGap (%)",
    ]
    unmit_vals = [
        pa["te_nvfp4_all_mot_naive_pad32"]["final_eval"]["ode_10step_l2_vs_bf16"] * 100.0,
        (1.0 - pa["te_nvfp4_all_mot_naive_pad32"]["final_eval"]["v_cos_vs_bf16"]) * 100.0,
        pa["te_nvfp4_all_mot_naive_pad32"]["stability_summary"]["late_spike_count_gt_2x"],
        pb["naive"]["final_gaps_vs_bf16"]["rel_ce_gap"] * 100.0,
        pb["naive"]["final_gaps_vs_bf16"]["rel_x_loss_gap"] * 100.0,
        pb["naive"]["final_gaps_vs_bf16"]["rel_v_mse_high_t_gap"] * 100.0,
    ]
    r1_vals = [
        pa["te_nvfp4_sr2d_prefix_vit"]["final_eval"]["ode_10step_l2_vs_bf16"] * 100.0,
        (1.0 - pa["te_nvfp4_sr2d_prefix_vit"]["final_eval"]["v_cos_vs_bf16"]) * 100.0,
        pa["te_nvfp4_sr2d_prefix_vit"]["stability_summary"]["late_spike_count_gt_2x"],
        pb["mixed_rht"]["final_gaps_vs_bf16"]["rel_ce_gap"] * 100.0,
        pb["mixed_rht"]["final_gaps_vs_bf16"]["rel_x_loss_gap"] * 100.0,
        pb["mixed_rht"]["final_gaps_vs_bf16"]["rel_v_mse_high_t_gap"] * 100.0,
    ]
    final_vals = [
        pa["te_nvfp4_sr2d_prefix_vit_annealed"]["final_eval"]["ode_10step_l2_vs_bf16"] * 100.0,
        (1.0 - pa["te_nvfp4_sr2d_prefix_vit_annealed"]["final_eval"]["v_cos_vs_bf16"]) * 100.0,
        pa["te_nvfp4_sr2d_prefix_vit_annealed"]["stability_summary"]["late_spike_count_gt_2x"],
        pb["mixed_rht_annealed"]["final_gaps_vs_bf16"]["rel_ce_gap"] * 100.0,
        pb["mixed_rht_annealed"]["final_gaps_vs_bf16"]["rel_x_loss_gap"] * 100.0,
        pb["mixed_rht_annealed"]["final_gaps_vs_bf16"]["rel_v_mse_high_t_gap"] * 100.0,
    ]

    xd = np.arange(len(score_labels))
    wd = 0.25
    b_u = ax_d.bar(xd - wd, unmit_vals, width=wd, color=PALETTE["vermillion"], alpha=0.88, label="Unmitigated NVFP4")
    b_r = ax_d.bar(xd, r1_vals, width=wd, color=PALETTE["blue"], alpha=0.88, label="Round-1 Methodology")
    b_f = ax_d.bar(xd + wd, final_vals, width=wd, color=PALETTE["green"], alpha=0.88, label="R2 Refined Final Methodology")
    ax_d.axhline(0.0, color=PALETTE["dark"], lw=0.85)

    for bars, raw_arr in [(b_u, unmit_vals), (b_r, r1_vals), (b_f, final_vals)]:
        for b, raw_v in zip(bars, raw_arr):
            lbl_s = f"{raw_v:.1f}" if abs(raw_v) >= 10 else f"{raw_v:.2f}"
            if raw_v < 0:
                ax_d.text(b.get_x() + b.get_width() / 2, raw_v - 0.025, lbl_s,
                          ha="center", va="top", fontsize=6.1, fontweight="bold", rotation=90)
            else:
                h_v = max(raw_v, 0.0)
                y_pos = h_v * 1.12 + 0.04 if h_v > 0.25 else h_v + 0.04
                ax_d.text(b.get_x() + b.get_width() / 2, y_pos, lbl_s,
                          ha="center", va="bottom", fontsize=6.1, fontweight="bold", rotation=90)

    ax_d.set_yscale("symlog", linthresh=0.25)
    ax_d.set_ylim(-0.35, 3200)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(score_labels, fontsize=7.6)
    ax_d.set_ylabel("Degradation / Gap Magnitude (symlog, Lower=Better)")
    ax_d.set_title("D. Closed-Loop 1,200-Step Scorecard: Unmitigated vs Round-1 vs Final")
    ax_d.legend(loc="upper left", fontsize=7.4)

    save_fig(fig, "fig13_long_horizon_diagnostics_refinement.png")


# ---------------------------------------------------------------------------
# Fig 14: Exp7 10,000-Step Ultra-Long-Horizon Convergence & R3 Theory Closure
# ---------------------------------------------------------------------------
def plot_fig14(exp6: Dict[str, Any], exp7: Dict[str, Any]) -> None:
    pa = exp7["part_a_walloss_libero10_10k"]["recipes"]
    pb = exp7["part_b_dual_head_10k"]["recipes"]
    pa6 = exp6["part_a_walloss_libero10"]["recipes"]
    pb6 = exp6["part_b_dual_head_ce_vs_flow"]["recipes"]
    num_steps = exp7["meta"]["num_steps"]
    anneal_start = int(0.8 * num_steps)

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.0))
    plt.subplots_adjust(hspace=0.36, wspace=0.24)

    # Panel A: WallOssMcore 10,000-step CRN flow_loss (steps 500..10,000) + v_cos inset
    ax_a = axes[0, 0]
    ax_a.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09, label="Final 20% BF16 Cool-down (8001-10000)")
    pa_specs = [
        ("bf16_baseline", "BF16 Baseline (10k)", PALETTE["dark"], "-", "o"),
        ("te_nvfp4_all_mot_naive_pad32", "All-MoT Naive (48L, RTN+1D)", PALETTE["orange"], "-.", "^"),
        ("te_nvfp4_sr2d_prefix_vit", "R1: SR+2D (32L, No Cool-down)", PALETTE["blue"], "--", "s"),
        ("te_nvfp4_sr2d_prefix_vit_annealed", "R2: SR+2D + Hard Cool-down", PALETTE["purple"], "-.", "d"),
        ("te_nvfp4_r3_sgdr", "R3: Master-Preserved + Flush + Bridge + EMA", PALETTE["green"], "-", "*"),
    ]
    for rk, lbl, col, ls, mk in pa_specs:
        if rk not in pa:
            continue
        hist = pa[rk]["eval_history"]
        st = [e["step"] for e in hist if e["step"] >= 500]
        fl = [e["flow_loss"] for e in hist if e["step"] >= 500]
        msz = 5.2 if rk == "te_nvfp4_r3_sgdr" else 3.4
        lw = 2.1 if rk == "te_nvfp4_r3_sgdr" else 1.55
        ax_a.semilogy(st, fl, color=col, ls=ls, marker=mk, ms=msz, lw=lw, label=lbl, markevery=max(1, len(st) // 14))

    bf_end = pa["bf16_baseline"]["final_eval"]["flow_loss"]
    na_end = pa["te_nvfp4_all_mot_naive_pad32"]["final_eval"]["flow_loss"]
    r2_end = pa["te_nvfp4_sr2d_prefix_vit_annealed"]["final_eval"]["flow_loss"]
    r3_end = pa["te_nvfp4_r3_sgdr"]["final_eval"]["flow_loss"]
    r3_gt = pa["te_nvfp4_r3_sgdr"]["final_eval"]["ode_10step_mae_vs_gt"]
    bf_gt = pa["bf16_baseline"]["final_eval"]["ode_10step_mae_vs_gt"]
    ax_a.annotate(
        f"Step 10k WallOssMcore:\n"
        f"Naive 48L: {na_end:.5f} (+{(na_end/bf_end-1)*100:.1f}%, v_cos=0.25!)\n"
        f"R2 Same-LR Ann: {r2_end:.5f} ({(r2_end/bf_end-1)*100:+.1f}%)\n"
        f"R3 Bridge+EMA: {r3_end:.5f} (GT MAE {r3_gt:.4f}, {(r3_gt/bf_gt-1)*100:+.1f}%)",
        xy=(10000, r2_end), xytext=(1550, 0.072),
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.0, connectionstyle="arc3,rad=-0.12"),
        fontsize=6.7, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec=PALETTE["green"], lw=0.8),
    )
    ax_a.set_title("A. WallOssMcore (783.9M LIBERO-10) 10,000-Step CRN flow_loss")
    ax_a.set_xlabel("Optimizer Step (B=8 x accum=2 = 16, 160,000 Trajectories)")
    ax_a.set_ylabel("CRN Validation flow_loss (log scale)")
    ax_a.set_xlim(400, num_steps + 250)
    ax_a.set_ylim(0.0185, 0.185)
    ax_a.legend(loc="upper right", fontsize=6.3)

    ins_a = ax_a.inset_axes([0.10, 0.08, 0.38, 0.25])
    for rk, _, col, ls, _ in pa_specs[1:]:
        if rk not in pa:
            continue
        hist = pa[rk]["eval_history"]
        ins_a.plot([e["step"] for e in hist], [e["v_cos_vs_bf16"] for e in hist], color=col, ls=ls, lw=1.3)
    ins_a.set_title("Velocity Cosine $v_{\\cos}$ vs BF16", fontsize=6.8)
    ins_a.set_ylim(0.15, 1.03)
    ins_a.set_xticks([0, 5000, 10000])
    ins_a.tick_params(labelsize=6.1)

    # Panel B: WallOssMcore 10-Step Ground-Truth Action Rollout MAE (0..10,000) + Final ODE vs BF16 inset
    ax_b = axes[0, 1]
    ax_b.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09, label="Cool-down Window (8001-10000)")
    for rk, lbl, col, ls, mk in pa_specs:
        if rk not in pa:
            continue
        hist = pa[rk]["eval_history"]
        st = [e["step"] for e in hist if e["step"] >= 1000]
        gt_mae = [e["ode_10step_mae_vs_gt"] for e in hist if e["step"] >= 1000]
        lw = 2.0 if rk in ("te_nvfp4_r3_sgdr", "te_nvfp4_sr2d_prefix_vit_annealed") else 1.5
        ax_b.plot(st, gt_mae, color=col, ls=ls, marker=mk, ms=3.5, lw=lw, label=lbl, markevery=max(1, len(st) // 12))

    ax_b.annotate(
        f"R3 Full-Model EMA + Bridge:\nLowest 10-Step GT Action MAE = {r3_gt:.4f}\n({(r3_gt/bf_gt-1)*100:+.1f}% vs BF16 {bf_gt:.4f}; Spikes: 36 vs 46)",
        xy=(10000, r3_gt), xytext=(1250, 0.136),
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.0, connectionstyle="arc3,rad=0.08"),
        fontsize=6.8, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec=PALETTE["green"], lw=0.8),
    )
    ax_b.set_title("B. WallOssMcore 10,000-Step 10-Step ODE Rollout MAE vs. Ground Truth")
    ax_b.set_xlabel("Optimizer Step (1,000-10,000)")
    ax_b.set_ylabel("10-Step Euler ODE MAE vs. True Action $\\|\\hat{a}_1 - a_{\\mathrm{GT}}\\|_1$")
    ax_b.set_xlim(900, num_steps + 220)
    ax_b.set_ylim(0.128, 0.312)
    ax_b.legend(loc="upper right", fontsize=6.3)

    # Panel C: DualHeadProxyModel 10,000-Step High-t (t >= 0.75) Velocity MSE & Step-8001 Shock
    ax_c = axes[1, 0]
    ax_c.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09)
    pb_specs = [
        ("bf16", "BF16 Reference (10k)", PALETTE["dark"], "-"),
        ("naive", "NVFP4-Naive (RTN+1D)", PALETTE["vermillion"], "--"),
        ("mixed_rht", "R1: Mixed+RHT (No Cool-down)", PALETTE["blue"], "-."),
        ("mixed_rht_annealed", "R2: Hard Cool-down (Shock!)", PALETTE["purple"], "--"),
        ("mixed_rht_r3_sgdr", "R3-SGDR: Grid Snap + Decoupled Bridge", PALETTE["green"], "-"),
        ("mixed_rht_r3_opp_bridge", "R3-OPP: Full-Backbone Re-warmed Bridge", PALETTE["navy"], ":"),
    ]
    for rk, lbl, col, ls in pb_specs:
        if rk not in pb:
            continue
        hist = pb[rk]["eval_history"]
        st = [e["step"] for e in hist if e["step"] >= 1000]
        vh = [e["v_mse_t_ge_075"] for e in hist if e["step"] >= 1000]
        lw = 2.0 if "r3" in rk else 1.55
        ax_c.semilogy(st, vh, color=col, ls=ls, lw=lw, label=lbl)

    v8000_r2 = next(e["v_mse_t_ge_075"] for e in pb["mixed_rht_annealed"]["eval_history"] if e["step"] == 8000)
    v8001_r2 = next(e["v_mse_t_ge_075"] for e in pb["mixed_rht_annealed"]["eval_history"] if e["step"] == 8001)
    v8001_r3 = next(e["v_mse_t_ge_075"] for e in pb["mixed_rht_r3_sgdr"]["eval_history"] if e["step"] == 8001)
    ax_c.annotate(
        f"Step 8001 Basin Shock:\nR2: {v8000_r2:.4f} -> {v8001_r2:.4f} (+{(v8001_r2/v8000_r2-1)*100:.1f}%)\n"
        f"R3 Grid Snap: -> {v8001_r3:.4f} ({(v8001_r3/v8000_r2-1)*100:+.1f}%)",
        xy=(8001, v8001_r2), xytext=(3700, 0.145),
        arrowprops=dict(arrowstyle="->", color=PALETTE["purple"], lw=1.0),
        fontsize=7.0, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFF5F0", ec=PALETTE["vermillion"], lw=0.8),
    )
    ax_c.set_title("C. Dual-Head 10,000-Step High-$t$ ($t\\geq 0.75$) Velocity MSE & R3 Closure")
    ax_c.set_xlabel("Optimizer Step (B=32, 320,000 Samples)")
    ax_c.set_ylabel("High-$t$ Velocity MSE (log scale)")
    ax_c.set_xlim(900, num_steps + 250)
    ax_c.legend(loc="lower left", fontsize=6.3)

    # Panel D: 1,200-Step vs 10,000-Step Horizon Scaling Comparison (Why 1.2k Conclusions Needed R3)
    ax_d = axes[1, 1]
    cats = [
        "WallOss\nNaive 48L\nflow Gap (%)",
        "WallOss\nR2 Cool-down\nflow Gap (%)",
        "WallOss\nR3 Bridge+EMA\nGT MAE Gap (%)",
        "DualHead\nR1 No-Ann\nx_loss Gap (%)",
        "DualHead\nR2 Hard-Ann\nx_loss Gap (%)",
        "DualHead\nR3 Bridge\nx_loss Gap (%)",
    ]
    g_1k2 = [
        pa6["te_nvfp4_all_mot_naive_pad32"]["final_gaps_vs_bf16"]["rel_flow_loss_gap"] * 100.0,
        pa6["te_nvfp4_sr2d_prefix_vit_annealed"]["final_gaps_vs_bf16"]["rel_flow_loss_gap"] * 100.0,
        (pa6["te_nvfp4_sr2d_prefix_vit_annealed"]["final_eval"]["ode_10step_mae_vs_gt"] / pa6["bf16_baseline"]["final_eval"]["ode_10step_mae_vs_gt"] - 1.0) * 100.0,
        pb6["mixed_rht"]["final_gaps_vs_bf16"]["rel_x_loss_gap"] * 100.0,
        pb6["mixed_rht_annealed"]["final_gaps_vs_bf16"]["rel_x_loss_gap"] * 100.0,
        pb6["mixed_rht_annealed"]["final_gaps_vs_bf16"]["rel_x_loss_gap"] * 100.0,
    ]
    g_10k = [
        pa["te_nvfp4_all_mot_naive_pad32"]["final_gaps_vs_bf16"]["rel_flow_loss_gap"] * 100.0,
        pa["te_nvfp4_sr2d_prefix_vit_annealed"]["final_gaps_vs_bf16"]["rel_flow_loss_gap"] * 100.0,
        (r3_gt / bf_gt - 1.0) * 100.0,
        pb["mixed_rht"]["final_gaps_vs_bf16"]["rel_x_loss_gap"] * 100.0,
        pb["mixed_rht_annealed"]["final_gaps_vs_bf16"]["rel_x_loss_gap"] * 100.0,
        pb["mixed_rht_r3_opp_bridge"]["final_gaps_vs_bf16"]["rel_x_loss_gap"] * 100.0,
    ]
    xd = np.arange(len(cats))
    wd = 0.35
    b_1k = ax_d.bar(xd - wd / 2, g_1k2, width=wd, color=PALETTE["sky"], alpha=0.90, label="1,200-Step Horizon (Exp6)")
    b_10 = ax_d.bar(xd + wd / 2, g_10k, width=wd, color=PALETTE["green"], alpha=0.90, label="10,000-Step Horizon (Exp7)")
    ax_d.axhline(0.0, color=PALETTE["dark"], lw=0.85)
    for bars, arr in [(b_1k, g_1k2), (b_10, g_10k)]:
        for b, v in zip(bars, arr):
            s = f"{v:+.1f}%" if abs(v) >= 1.0 else f"{v:+.2f}%"
            va = "bottom" if v >= 0 else "top"
            yp = v * 1.15 + 0.08 if v > 0.5 else (v + 0.08 if v >= 0 else v * 1.18 - 0.12)
            ax_d.text(b.get_x() + b.get_width() / 2, yp, s, ha="center", va=va, fontsize=6.3, fontweight="bold", rotation=90)
    ax_d.set_yscale("symlog", linthresh=1.0)
    ax_d.set_ylim(-140, 5200)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cats, fontsize=7.2)
    ax_d.set_ylabel("Relative Loss Gap vs. BF16 (%, symlog)")
    ax_d.set_title("D. 1,200-Step vs. 10,000-Step Gap Scaling & R3 Upgrade Impact")
    ax_d.legend(loc="upper left", fontsize=7.3)

    save_fig(fig, "fig14_10k_horizon_convergence_and_r3.png")


# ---------------------------------------------------------------------------
# Fig 15: Exp7 10,000-Step Sub-Grid STE Drift, LR Budget Law & Thermal Telemetry
# ---------------------------------------------------------------------------
def plot_fig15(exp7: Dict[str, Any]) -> None:
    pa = exp7["part_a_walloss_libero10_10k"]["recipes"]
    pb = exp7["part_b_dual_head_10k"]["recipes"]
    num_steps = exp7["meta"]["num_steps"]
    anneal_start = int(0.8 * num_steps)
    r3_key_a = "te_nvfp4_r3_sgdr" if "te_nvfp4_r3_sgdr" in pa else "te_nvfp4_sr2d_prefix_vit_annealed"

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.0))
    plt.subplots_adjust(hspace=0.37, wspace=0.25)

    # Panel A: Sub-Grid STE Drift ||W - Q_2D(W)||_F / ||W||_F across 10,000 steps + Switch Shock inset
    ax_a = axes[0, 0]
    ax_a.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09)
    drift_specs = [
        (pa["te_nvfp4_sr2d_prefix_vit"]["tensor_probes"], "WallOss R1 Pure NVFP4 (12.1% Voronoi Residual)", PALETTE["blue"], "--"),
        (pa[r3_key_a]["tensor_probes"], "WallOss R3 Master-Preserved Cool-down", PALETTE["green"], "-"),
        (pb["mixed_rht_annealed"]["tensor_probes"], "DualHead R2 Hard Switch (Un-snapped 10.9% Drift)", PALETTE["purple"], "-."),
        (pb["mixed_rht_r3_sgdr"]["tensor_probes"], "DualHead R3-SGDR (Snapped W <- Q_2D(W) at 8001)", PALETTE["vermillion"], "-"),
    ]
    for tps, lbl, col, ls in drift_specs:
        st = [t["step"] for t in tps]
        dr = [t["summary"]["mean_ste_subgrid_drift_rel_fro"] * 100.0 for t in tps]
        ax_a.plot(st, dr, color=col, ls=ls, marker="o", ms=3.2, lw=1.7, label=lbl)

    ax_a.set_title("A. 10,000-Step Sub-Grid Voronoi Distance $\\|W_t - Q_{\\mathrm{2D}}(W_t)\\|_F / \\|W_t\\|_F$")
    ax_a.set_xlabel("Probe Step")
    ax_a.set_ylabel("Sub-Grid Distance (%)")
    ax_a.set_ylim(6.0, 14.8)
    ax_a.legend(loc="lower left", fontsize=6.6)

    ins_a = ax_a.inset_axes([0.55, 0.50, 0.42, 0.42])
    sw_modes = ["mixed_rht_annealed", "mixed_rht_r3_grid_snap_tail", "mixed_rht_r3_sgdr"]
    sw_lbls = ["R2 Hard", "R3 Snap", "R3-SGDR"]
    sw_vals = [pb[m]["stability_summary"]["instant_switch_loss_jump"] * 1e3 for m in sw_modes]
    sw_cols = [PALETTE["vermillion"] if v > 0 else PALETTE["green"] for v in sw_vals]
    bsw = ins_a.bar(np.arange(len(sw_modes)), sw_vals, color=sw_cols, width=0.52, alpha=0.88)
    ins_a.axhline(0.0, color=PALETTE["dark"], lw=0.8)
    for b, v in zip(bsw, sw_vals):
        ins_a.text(b.get_x() + b.get_width() / 2, v + (0.12 if v >= 0 else -0.32), f"{v:+.2f}",
                   ha="center", va="bottom" if v >= 0 else "top", fontsize=6.2, fontweight="bold")
    ins_a.set_xticks(np.arange(len(sw_modes)))
    ins_a.set_xticklabels(sw_lbls, fontsize=6.4)
    ins_a.set_ylim(min(sw_vals) * 1.55, max(sw_vals) * 1.45)
    ins_a.set_title("Step-8001 Loss Shock ($\\times 10^{-3}$)", fontsize=6.8)
    ins_a.tick_params(labelsize=6.1)

    # Panel B: Learning-Rate Schedule & Tail Integrated-LR Budget Starvation (4.69% vs R3 Bridge)
    ax_b = axes[0, 1]
    ax_b.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09)
    lr_specs = [
        (pb["mixed_rht_annealed"]["per_step"], "R2 Standard Cosine Tail (4.69% LR Budget)", PALETTE["purple"], "--"),
        (pb["mixed_rht_r3_grid_snap_tail"]["per_step"], "R3-Snap Mild Tail (0.25x Peak)", PALETTE["blue"], "-."),
        (pb["mixed_rht_r3_sgdr"]["per_step"], "R3-SGDR Backbone Bridge (0.38x Peak)", PALETTE["green"], "-"),
        (pb["mixed_rht_r3_opp_bridge"]["per_step"], "R3-OPP Re-warmed Bridge (0.65x Peak)", PALETTE["vermillion"], "-"),
    ]
    tail_shares = []
    for ps, lbl, col, ls in lr_specs:
        st = [r["step"] for r in ps[::10]]
        lrs = [r["lr"] * 1e4 for r in ps[::10]]
        tot_int = sum(r["lr"] for r in ps)
        tail_int = sum(r["lr"] for r in ps[anneal_start:])
        tail_shares.append(100.0 * tail_int / max(tot_int, 1e-12))
        ax_b.plot(st, lrs, color=col, ls=ls, lw=1.75, label=lbl)

    ax_b.set_title("B. Single-Cosine Tail LR Starvation vs. R3 Re-warmed Relaxation Bridge")
    ax_b.set_xlabel("Optimizer Step (1-10,000)")
    ax_b.set_ylabel("Learning Rate ($\\times 10^{-4}$)")
    ax_b.legend(loc="upper right", fontsize=6.5)

    ins_b = ax_b.inset_axes([0.12, 0.12, 0.42, 0.32])
    b_sh = ins_b.bar(np.arange(len(tail_shares)), tail_shares,
                     color=[PALETTE["purple"], PALETTE["blue"], PALETTE["green"], PALETTE["vermillion"]], width=0.55)
    for b, v in zip(b_sh, tail_shares):
        ins_b.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ins_b.set_xticks(np.arange(len(tail_shares)))
    ins_b.set_xticklabels(["R2 Cos", "R3-Snap", "R3-SGDR", "R3-OPP"], fontsize=6.2)
    ins_b.set_ylim(0, max(tail_shares) * 1.28)
    ins_b.set_title("Tail $[0.8T, T]$ LR Budget Share (%)", fontsize=6.8)
    ins_b.tick_params(labelsize=6.0)

    # Panel C: 10,000-Step WallOssMcore Gradient SQNR (dB) & RTN Dead-Zone Persistence
    ax_c = axes[1, 0]
    ax_c.axvspan(anneal_start, num_steps, color=PALETTE["green"], alpha=0.09, label="BF16 Cool-down (+4.1 dB Grad SQNR)")
    for rk, lbl, col, ls in [
        ("bf16_baseline", "BF16 Baseline (CF Probe)", PALETTE["dark"], ":"),
        ("te_nvfp4_sr2d_prefix_vit", "R1 Pure NVFP4 (Un-annealed)", PALETTE["blue"], "--"),
        (r3_key_a, "R3 Refined NVFP4 + Bridge Cool-down", PALETTE["green"], "-"),
    ]:
        tps = pa[rk]["tensor_probes"]
        ax_c.plot([t["step"] for t in tps], [t["summary"]["mean_grad_sqnr_db"] for t in tps],
                  color=col, ls=ls, marker="o", ms=3.2, lw=1.75, label=f"{lbl} Grad SQNR")
        ax_c.plot([t["step"] for t in tps], [t["summary"]["mean_act_sqnr_db"] for t in tps],
                  color=col, ls="-.", lw=1.1, alpha=0.75)

    ax_c.set_title("C. WallOssMcore 10,000-Step Gradient & Activation SQNR (dB)")
    ax_c.set_xlabel("Probe Step (Every 500 Steps)")
    ax_c.set_ylabel("Mean Layer SQNR (dB)")
    ax_c.set_ylim(16.5, 26.5)
    ax_c.legend(loc="lower left", fontsize=6.8)

    # Panel D: Laptop RTX 5090 10,000-Step Hardware Safety & Thermal Telemetry
    ax_d = axes[1, 1]
    therm = pa[r3_key_a].get("gpu_thermals") or pa["te_nvfp4_sr2d_prefix_vit_annealed"].get("gpu_thermals", [])
    t_steps = [r["step"] for r in therm if r.get("temp_c", 0) > 0]
    t_temps = [r["temp_c"] for r in therm if r.get("temp_c", 0) > 0]
    t_pwrs = [r["power_w"] for r in therm if r.get("temp_c", 0) > 0]
    ax_d.plot(t_steps, t_temps, color=PALETTE["vermillion"], lw=1.6, label="GPU Core Temp ($^\\circ$C)")
    ax_d.axhline(75.0, color=PALETTE["wine"], ls="--", lw=1.2, label="75$^\\circ$C Watchdog Interlock")
    ax_d.set_ylim(54, 82)
    ax_d.set_xlabel("Optimizer Step (1-10,000)")
    ax_d.set_ylabel("GPU Temperature ($^\\circ$C)", color=PALETTE["vermillion"])
    ax_d.set_title(
        f"D. Laptop RTX 5090 10,000-Step Safety Telemetry (Peak VRAM: {pa[r3_key_a]['peak_vram_mib']/1024:.2f} GiB)"
    )

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.plot(t_steps, _rolling_mean(t_pwrs, window=5), color=PALETTE["blue"], ls=":", lw=1.4, alpha=0.85, label="5-Sample Avg Power (W)")
    ax_d2.set_ylabel("Board Power Draw (W)", color=PALETTE["blue"])
    ax_d2.set_ylim(40, 210)
    lines1, labels1 = ax_d.get_legend_handles_labels()
    lines2, labels2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=7.0)

    save_fig(fig, "fig15_10k_telemetry_and_subgrid_drift.png")


# ---------------------------------------------------------------------------
# Fig 16: Exp8 RTX 5090 NVFP4 Extreme Performance, MFU & 36-Layer Scaling
# ---------------------------------------------------------------------------
def plot_fig16(exp8: Dict[str, Any]) -> None:
    l1 = exp8["level1_3gemm_operator_benchmarks"]
    l2 = exp8["level2_mixed_precision_layer_pair_benchmarks"]
    l3 = exp8["level3_end_to_end_walloss_mcore_256px"]
    l4 = exp8["level4_depth_scaling_and_36layer_projection"]
    wf = exp8["optimization_waterfall_256px_gbs16"]
    bf16_peak = exp8["meta"]["calibrated_peaks_tflops"]["bf16_gemm_peak_tflops"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2))
    plt.subplots_adjust(hspace=0.38, wspace=0.24)

    # Panel A: Level 1 3-GEMM Operator Roofline (Fwd+Dgrad+Wgrad TFLOP/s)
    ax_a = axes[0, 0]
    gemm_keys = [
        ("LM fc1 @B4x256px", "LM fc1\n256px B=4"),
        ("LM fc1 @B8x256px", "LM fc1\n256px B=8"),
        ("ViT fc1 @B4x448px", "ViT fc1\n448px B=4"),
        ("LM fc1 @B4x448px", "LM fc1\n448px B=4"),
        ("LM fc1 @B8x448px", "LM fc1\n448px B=8"),
        ("Large Square 8192", "Square\n8192^3 Peak"),
    ]
    xg = np.arange(len(gemm_keys))
    wg = 0.25
    tf_bf = [l1[k]["bf16"]["tflops"] for k, _ in gemm_keys]
    tf_f8 = [l1[k]["fp8_block"]["tflops"] for k, _ in gemm_keys]
    tf_f4 = [l1[k]["nvfp4_wcache"]["tflops"] for k, _ in gemm_keys]
    sp_f4 = [l1[k]["nvfp4_wcache"]["speedup_vs_bf16"] for k, _ in gemm_keys]

    ax_a.bar(xg - wg, tf_bf, width=wg, color=PALETTE["dark"], alpha=0.88, label="BF16 Tensor Core")
    ax_a.bar(xg, tf_f8, width=wg, color=PALETTE["sky"], alpha=0.90, label="FP8 BlockScaling (TE)")
    b_f4 = ax_a.bar(xg + wg, tf_f4, width=wg, color=PALETTE["green"], alpha=0.92, label="NVFP4 SR+2D + w-cache (TE)")
    ax_a.axhline(bf16_peak, color=PALETTE["wine"], ls=":", lw=1.1, label=f"Calibrated BF16 Peak ({bf16_peak:.1f} TF/s)")
    for b, tf, sp in zip(b_f4, tf_f4, sp_f4):
        ax_a.text(b.get_x() + b.get_width() / 2, tf + 6.0, f"{tf:.0f}\n({sp:.2f}x)",
                  ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PALETTE["green"])
    ax_a.set_xticks(xg)
    ax_a.set_xticklabels([lbl for _, lbl in gemm_keys], fontsize=7.6)
    ax_a.set_ylim(0, max(tf_f4) * 1.23)
    ax_a.set_ylabel("Achieved 3-GEMM Throughput (TFLOP/s)")
    ax_a.set_title("A. Level-1 Operator Roofline (Fwd+Dgrad+Wgrad incl. Dynamic Quant+SR)")
    ax_a.legend(loc="upper left", fontsize=7.0)

    # Panel B: Level 2 Mixed-Precision Layer Pair (MoTLayer + VitBlock) Launch-Bubble Elimination
    ax_b = axes[0, 1]
    l2_keys = [
        ("256px_B4", "256px\nB=4"),
        ("256px_B8", "256px\nB=8"),
        ("256px_B16", "256px\nB=16"),
        ("448px_B4", "448px\nB=4"),
        ("448px_B8", "448px\nB=8"),
    ]
    xl2 = np.arange(len(l2_keys))
    wl2 = 0.24
    sp_fp8 = [l2[k]["fp8_speedup_vs_bf16_eager"] for k, _ in l2_keys]
    sp_fp4_e = [l2[k]["nvfp4_eager_speedup_vs_bf16_eager"] for k, _ in l2_keys]
    sp_fp4_best = [
        l2[k]["nvfp4_graph_speedup_vs_bf16_graph"] if k != "448px_B8" else l2[k]["nvfp4_eager_speedup_vs_bf16_eager"]
        for k, _ in l2_keys
    ]
    ax_b.axhline(1.0, color=PALETTE["dark"], ls="--", lw=1.0, label="BF16 Baseline (1.00x)")
    ax_b.bar(xl2 - wl2, sp_fp8, width=wl2, color=PALETTE["sky"], alpha=0.88, label="FP8 Block + w-cache (Eager)")
    b_e = ax_b.bar(xl2, sp_fp4_e, width=wl2, color=PALETTE["blue"], alpha=0.88, label="NVFP4 SR+2D + w-cache (Eager)")
    b_g = ax_b.bar(xl2 + wl2, sp_fp4_best, width=wl2, color=PALETTE["green"], alpha=0.92, label="NVFP4 SR+2D + w-cache (+CUDA Graph)")
    for b, v in zip(b_g, sp_fp4_best):
        ax_b.text(b.get_x() + b.get_width() / 2, v + 0.035, f"{v:.2f}x", ha="center", va="bottom",
                  fontsize=7.3, fontweight="bold", color=PALETTE["green"])
    bub_b4 = l2["256px_B4"]["cuda_graph_bubble_saved_ms"]
    ax_b.annotate(
        f"CUDA Graph kills {bub_b4:.2f} ms/layer\nlaunch bubble at B=4:\n{sp_fp4_e[0]:.2f}x -> {sp_fp4_best[0]:.2f}x!",
        xy=(0 + wl2, sp_fp4_best[0]), xytext=(0.22, 2.26),
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.1),
        fontsize=7.1, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.24", fc="#ECFDF5", ec=PALETTE["green"], lw=0.8),
    )
    ax_b.set_xticks(xl2)
    ax_b.set_xticklabels([lbl for _, lbl in l2_keys], fontsize=8.0)
    ax_b.set_ylim(0, 2.68)
    ax_b.set_ylabel("Speedup over BF16 (MoTLayer + VitBlock)")
    ax_b.set_title("B. Level-2 Mixed-Precision Layer Pair Speedup (incl. BF16 Action & Attn)")
    ax_b.legend(loc="lower right", fontsize=6.9)

    # Panel C: Level 3 End-to-End WallOssMcore (783.9M, global_batch=16) Throughput Waterfall
    ax_c = axes[1, 0]
    wf_short = [
        "wall-x\nFSDP2 BF16\n(B=4x4)",
        "MCore BF16\nFullGraph\n(B=4x4)",
        "Unopt Py-pad32\nNVFP4 Eager\n(Exp6 B=4x4)",
        "NVFP4 Eager\n+wcache+pad32\n(B=8x2)",
        "NVFP4\nFullGraph\n(B=8x2, 15.4G)",
        "NVFP4\nFullGraph\n(B=16x1, 17.7G)",
    ]
    wf_sps = [r["samples_per_sec"] for r in wf]
    wf_stps = [r["steps_per_sec"] for r in wf]
    wf_ms = [r["step_ms"] for r in wf]
    wf_sp = [r["speedup_vs_mcore_bf16_b4"] for r in wf]
    wf_cols = [PALETTE["gray"], PALETTE["dark"], PALETTE["vermillion"], PALETTE["blue"], PALETTE["green"], PALETTE["navy"]]
    xw = np.arange(len(wf))
    bwf = ax_c.bar(xw, wf_sps, width=0.56, color=wf_cols, alpha=0.90)
    for b, sps, stp, ms_v, sp_v in zip(bwf, wf_sps, wf_stps, wf_ms, wf_sp):
        ax_c.text(
            b.get_x() + b.get_width() / 2, sps + 1.8,
            f"{sps:.1f} samp/s\n{stp:.2f} step/s\n({ms_v:.0f}ms, {sp_v:.2f}x)",
            ha="center", va="bottom", fontsize=6.3, fontweight="bold",
        )
    ax_c.set_xticks(xw)
    ax_c.set_xticklabels(wf_short, fontsize=7.0)
    ax_c.set_ylim(0, max(wf_sps) * 1.34)
    ax_c.set_ylabel("Training Throughput (samples/s @ global_batch=16)")
    ax_c.set_title("C. End-to-End WallOssMcore (783.9M) Optimization Waterfall & Throughput")

    # Panel D: BF16-Equivalent MFU (%) & Full 36-Layer wall-oss-0.5 (4.16B) Projection
    ax_d = axes[1, 1]
    p36_256 = l4["full_36_layer_4_16B_projection_256px"]
    mfu_entries = [
        ("wall-x\nFSDP2\n(T4 BF16)", wf[0]["bf16_eq_mfu_pct"], PALETTE["gray"]),
        ("MCore\nB=4x4\n(T4 BF16)", wf[1]["bf16_eq_mfu_pct"], PALETTE["dark"]),
        ("MCore\nB=8x2\n(T4 BF16)", l3["mcore_bf16_fullgraph_B8x2"]["bf16_equivalent_mfu_pct"], PALETTE["dark"]),
        ("MCore\nB=8x2\n(T4 NVFP4)", l3["mcore_nvfp4_fullgraph_B8x2"]["bf16_equivalent_mfu_pct"], PALETTE["blue"]),
        ("MCore\nB=16x1\n(T4 NVFP4)", l3["mcore_nvfp4_fullgraph_B16x1"]["bf16_equivalent_mfu_pct"], PALETTE["green"]),
        ("Full 36L\n4.16B\n(BF16)", p36_256["bf16_fullgraph"]["bf16_equivalent_mfu_pct"], PALETTE["dark"]),
        ("Full 36L\n4.16B\n(R3 80/20)", p36_256["nvfp4_r3_80_20_cooldown_net"]["bf16_equivalent_mfu_pct"], PALETTE["purple"]),
        ("Full 36L\n4.16B\n(Pure FP4)", p36_256["nvfp4_fullgraph_pure"]["bf16_equivalent_mfu_pct"], PALETTE["green"]),
    ]
    xm = np.arange(len(mfu_entries))
    mfu_vals = [v for _, v, _ in mfu_entries]
    bm = ax_d.bar(xm, mfu_vals, width=0.56, color=[c for _, _, c in mfu_entries], alpha=0.90)
    ax_d.axhline(100.0, color=PALETTE["wine"], ls="--", lw=1.2, label="100% BF16 Tensor Core Peak Ceiling")
    for b, v in zip(bm, mfu_vals):
        ax_d.text(
            b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86),
        )

    sp36_256_pure = p36_256["pure_speedup_vs_bf16"]
    sp36_256_net = p36_256["net_80_20_cooldown_speedup_vs_bf16"]
    sp36_448_pure = l4["full_36_layer_4_16B_projection_448px"]["pure_speedup_vs_bf16"]
    sp36_448_net = l4["full_36_layer_4_16B_projection_448px"]["net_80_20_cooldown_speedup_vs_bf16"]
    ax_d.text(
        0.03, 0.94,
        f"Full 36-Layer wall-oss-0.5 (4.16B) Speedup vs BF16:\n"
        f"• 256px: {sp36_256_pure:.2f}x pure ({p36_256['nvfp4_fullgraph_pure']['samples_per_sec']:.1f} vs {p36_256['bf16_fullgraph']['samples_per_sec']:.1f} samp/s) | {sp36_256_net:.2f}x w/ 20% R3 Cool-down\n"
        f"• 448px: {sp36_448_pure:.2f}x pure | {sp36_448_net:.2f}x w/ 20% R3 Cool-down",
        transform=ax_d.transAxes, va="top", ha="left", fontsize=7.1, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec=PALETTE["green"], lw=0.9),
    )
    ax_d.set_xticks(xm)
    ax_d.set_xticklabels([lbl for lbl, _, _ in mfu_entries], fontsize=6.8)
    ax_d.set_ylim(0, 134)
    ax_d.set_ylabel("BF16-Equivalent MFU (%)")
    ax_d.set_title("D. BF16-Equivalent MFU (%) & Full 36-Layer (4.16B) Depth Scaling")
    ax_d.legend(loc="lower right", fontsize=7.0)

    save_fig(fig, "fig16_nvfp4_performance_mfu_and_scaling.png")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    global RESULTS_DIR, FIG_DIR
    ap = argparse.ArgumentParser(description="Generate NVFP4 study figures from results/nvfp4/*.json")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=FIG_DIR)
    args = ap.parse_args()
    RESULTS_DIR = args.results_dir
    FIG_DIR = args.out
    setup_style()
    env = load_json("env_manifest.json")
    exp1 = load_json("exp1_layer_sensitivity.json")
    exp2 = load_json("exp2_loss_gap_recipes.json")
    exp3 = load_json("exp3_spectral_correlation.json")
    exp4 = load_json("exp4_rotation_adamw_vs_muon.json")
    exp5 = load_json("exp5_gradient_zeroing_outliers.json")
    exp6 = load_json("exp6_long_horizon_training.json")

    plot_fig01(env, exp1)
    plot_fig02(exp1)
    plot_fig03(exp2)
    plot_fig04(exp3)
    plot_fig05(exp4)
    plot_fig06(exp4)
    plot_fig07(exp4)
    plot_fig08(exp5)
    plot_fig09(exp5)
    plot_fig10(env, exp1, exp2, exp3, exp4, exp5)
    plot_fig11(exp6)
    plot_fig12(exp6)
    plot_fig13(exp6)

    if (RESULTS_DIR / "exp7_10k_long_horizon.json").exists():
        exp7 = load_json("exp7_10k_long_horizon.json")
        plot_fig14(exp6, exp7)
        plot_fig15(exp7)
    if (RESULTS_DIR / "exp8_nvfp4_performance_vs_bf16.json").exists():
        exp8 = load_json("exp8_nvfp4_performance_vs_bf16.json")
        plot_fig16(exp8)

    generated = sorted(FIG_DIR.glob("fig*.png"))
    print(f"Generated {len(generated)} figures in {FIG_DIR}:")
    for p in generated:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
