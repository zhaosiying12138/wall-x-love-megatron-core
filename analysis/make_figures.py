"""Aggregate results/*.json into the paper's tables (markdown + LaTeX) and figures (PDF).
usage:  python analysis/make_figures.py [--out <dir>]     (figures -> <dir>/figs, tables -> <dir>/tables)
All per-step kernel-time figures exclude torch.profiler user annotations (legacy JSONs counted them as kernels).
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "paper"))
ap.add_argument("--tagpat", default=".*")
args = ap.parse_args()
FIG = os.path.join(args.out, "figs"); TAB = os.path.join(args.out, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
IMPL = {"wx": ("wall-x (FSDP2+AdamW)", "#d62728"), "mce": ("Megatron-Core eager", "#1f77b4"),
        "mcg": ("Megatron-Core + CUDA Graph", "#2ca02c"), "mc_muon": ("mcore + Muon", "#9467bd"),
        "wx_dmuon": ("wall-x + DMuon", "#ff7f0e")}
RES = {}


def load(tag, sub=""):
    p = os.path.join(ROOT, "results", sub, f"{tag}.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    if "bench" in r and "error" not in r["bench"]:
        b = r["bench"]
        w = r.get("info", {})
        prof = b["profile"]
        steps = prof.get("steps", 1)
        # per-step kernel time: user annotations ("Optimizer.step#...") aggregate child device time -> exclude
        def is_ann(k):      # record_function annotations, never kernel names (kernels with lambdas contain '#')
            return "#" in k["name"] and ("##" in k["name"] or "Optimizer." in k["name"] or k["name"].split("#")[0].endswith("step"))
        ann = sum(k["time_ms_per_step"] for k in prof["top_kernels"] if is_ann(k))
        legacy = not any("time_us_per_step" in v for v in prof["by_category"].values())
        if legacy:   # pre-fix profiler summary counted user annotations as kernels
            prof["by_category"]["other"]["count"] -= round(sum(k["count_per_step"] for k in prof["top_kernels"] if is_ann(k)) * steps)
            prof["kernel_launches_per_step"] -= sum(k["count_per_step"] for k in prof["top_kernels"] if is_ann(k))
        kt = sum(v.get("time_us_per_step", v["time_us"] / steps) for v in prof["by_category"].values()) / 1e3 - ann
        r.update(_ms=b["phaseA_step_s"]["median"] * 1e3, _ms_min=b["phaseA_step_s"]["min"] * 1e3,
                 _msB=b["phaseB_step_s"] * 1e3, _mem=b["mem_peak_phaseB"]["peak_alloc_gib"],
                 _k=prof["kernel_launches_per_step"], _kt=kt, _launch=prof["launch_cpu_ms_per_step"],
                 _cat=prof["by_category"], _top=prof["top_kernels"], _steps=steps, _tel=b["telemetry"],
                 _ga=w.get("grad_accum", 1), _mb=w.get("micro_batch", 0))
    r["_loss0"] = r["train"][0]["loss"] if r.get("train") else None
    r["_loss"] = [x["loss"] for x in r["train"]] if r.get("train") else None
    r["_work"] = r.get("work")
    return r


def agg(pattern, sub=""):
    """All reps of a tag pattern -> dict of median-over-reps metrics."""
    tags = sorted(t for t in (os.path.basename(p)[:-5] for p in glob.glob(os.path.join(ROOT, "results", sub, "*.json")))
                  if re.fullmatch(pattern, t) and re.fullmatch(args.tagpat + ".*", t))
    rs = [x for x in (load(t, sub) for t in tags) if x and "_ms" in x]
    if not rs:
        return None
    med = lambda k: st.median(x[k] for x in rs)  # noqa: E731
    d = {"n": len(rs), "tags": tags, "ms": med("_ms"), "ms_min": min(x["_ms_min"] for x in rs), "msB": med("_msB"),
         "mem": med("_mem"), "k": med("_k"), "kt": med("_kt"), "launch": med("_launch"),
         "sps": med("_mb") * med("_ga") / med("_msB") if med("_mb") else None}
    d["spread_pct"] = 100 * (max(x["_ms"] for x in rs) - min(x["_ms"] for x in rs)) / med("_ms")
    tel = [x["_tel"] for x in rs if x["_tel"]]
    if tel:
        d["sm_mhz"] = st.median(t["sm_mhz"]["mean"] for t in tel); d["power_w"] = st.median(t["power_w"]["mean"] for t in tel)
        d["temp_max"] = max(t["temp_c"]["max"] for t in tel)
    works = [x["_work"] for x in rs if x.get("_work")]
    if works:
        d["pad"] = st.median(w["pad_fraction"] for w in works)
        d["tokens"] = st.median(w["text_tokens"] for w in works)
    d["_cat"] = rs[0]["_cat"]; d["_top"] = rs[0]["_top"]; d["_steps"] = rs[0]["_steps"]
    return d


def cat_ms(d, name):
    return sum(v.get("time_us_per_step", v["time_us"] / d["_steps"]) for k, v in d["_cat"].items() if k == name) / 1e3


def cat_n(d, name):
    return sum(v["count"] for k, v in d["_cat"].items() if k == name) / d["_steps"]


def save(fig, name, rect=None, w_pad=None):
    fig.tight_layout(rect=rect, **({"w_pad": w_pad} if w_pad else {}))
    fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png"), dpi=170)
    plt.close(fig); print("fig", name)


def table(name, lines):
    open(os.path.join(TAB, name + ".md"), "w").write("\n".join(lines)); print("\n".join(lines))


# ---------------------------------------------------------------------------------------------- E1
def e1():
    Bs = [1, 2, 4, 8]
    data = {k: {b: agg(rf"{k}_B{b}_r\d+") for b in Bs} for k in ("wx", "mce", "mcg")}
    if not any(data["wx"].values()):
        return
    rows = []
    for b in Bs:
        r = {"B": b}
        for k in ("wx", "mce", "mcg"):
            r[k] = data[k][b]
        rows.append(r)
    a4 = {k: agg(rf"{k}_B4a4_r\d+") for k in ("wx", "mce")}
    lines = ["| micro-batch | wall-x ms | mcore eager ms (x) | mcore graph ms (x) | wall-x kernels | mcore kernels | wall-x GiB | mcore GiB | wall-x W | mcore W |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        w, e, g = r["wx"], r["mce"], r["mcg"]
        if not (w and e and g):
            continue
        lines.append(f"| {r['B']} | {w['ms']:.1f} | {e['ms']:.1f} ({w['ms']/e['ms']:.2f}) | {g['ms']:.1f} ({w['ms']/g['ms']:.2f}) | "
                     f"{w['k']:.0f} | {g['k']:.0f} | {w['mem']:.2f} | {g['mem']:.2f} | {w.get('power_w',0):.0f} | {g.get('power_w',0):.0f} |")
    if a4["wx"] and a4["mce"]:
        w, e = a4["wx"], a4["mce"]
        lines.append(f"| 4 x accum 4 (recipe) | {w['ms']:.1f} | {e['ms']:.1f} ({w['ms']/e['ms']:.2f}) | - | {w['k']:.0f} | {e['k']:.0f} | {w['mem']:.2f} | {e['mem']:.2f} | {w.get('power_w',0):.0f} | {e.get('power_w',0):.0f} |")
    table("e1_throughput", lines)
    json.dump({k: {str(b): v for b, v in data[k].items()} for k in data}, open(os.path.join(TAB, "e1_throughput.json"), "w"), indent=1, default=float)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = range(len(Bs)); wd = 0.27
    for i, k in enumerate(("wx", "mce", "mcg")):
        ys = [data[k][b]["ms"] if data[k][b] else 0 for b in Bs]
        ax[0].bar([xx + (i - 1) * wd for xx in x], ys, wd, label=IMPL[k][0], color=IMPL[k][1])
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels([str(b) for b in Bs]); ax[0].set_xlabel("micro-batch (LIBERO 256px, 2 views)")
    ax[0].set_ylabel("ms / optimizer step (median, n=3)"); ax[0].legend(fontsize=7); ax[0].set_title("(a) step time", fontsize=9)
    for i, k in enumerate(("mce", "mcg")):
        xs = [b for b in Bs if data["wx"][b] and data[k][b]]
        ax[1].plot(xs, [data["wx"][b]["ms"] / data[k][b]["ms"] for b in xs], "o-", color=IMPL[k][1], label=IMPL[k][0])
    ax[1].set_xscale("log", base=2); ax[1].set_xticks(Bs); ax[1].set_xticklabels([str(b) for b in Bs])
    ax[1].set_xlabel("micro-batch"); ax[1].set_ylabel("speed-up over wall-x (x)"); ax[1].axhline(1, color="gray", lw=0.5)
    ax[1].legend(fontsize=7); ax[1].set_title("(b) speed-up", fontsize=9)
    save(fig, "e1_throughput")
    # kernel launches vs time + GPU busy (trace-based union of kernel intervals; the summary lives in results/)
    busy_p = os.path.join(ROOT, "results", "e1_busy.json")
    busy = json.load(open(busy_p)) if os.path.exists(busy_p) else {}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for k in ("wx", "mce", "mcg"):
        pts = [(data[k][b]["k"], data[k][b]["ms"]) for b in Bs if data[k][b]]
        ax[0].scatter([p[0] for p in pts], [p[1] for p in pts], color=IMPL[k][1], label=IMPL[k][0])
        for xx, yy in pts:
            ax[0].annotate(f"B{[b for b in Bs if data[k][b] and data[k][b]['k'] == xx][0]}", (xx, yy), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax[0].set_xlabel("CUDA kernel launches / step"); ax[0].set_ylabel("ms / step"); ax[0].legend(fontsize=7); ax[0].set_title("(a) launches vs. step time", fontsize=9)
    if busy:
        groups = [("B=1", ["wx_B1", "mce_B1", "mcg_B1"]), ("B=4", ["wx_B4", "mce_B4", "mcg_B4"])]
        xs = np.arange(len(groups)); wd = 0.27
        for i, k in enumerate(("wx", "mce", "mcg")):
            vals = [100 * busy[f"{k}_{g.replace('=', '')}" ]["busy_frac"] if f"{k}_{g.replace('=', '')}" in busy else 0 for g, _ in groups]
            ax[1].bar(xs + (i - 1) * wd, vals, wd, color=IMPL[k][1], label=IMPL[k][0])
            for xx, v in zip(xs + (i - 1) * wd, vals):
                if v:
                    ax[1].text(xx, v + 1, f"{v:.0f}", ha="center", fontsize=6)
        ax[1].set_xticks(xs); ax[1].set_xticklabels([g for g, _ in groups]); ax[1].set_ylim(0, 118)
        ax[1].set_ylabel("GPU busy share of step time (%)"); ax[1].set_title("(b) any-stream busy (kernel-interval union)", fontsize=9)
        h, l = ax[1].get_legend_handles_labels()
        fig.legend(h, l, fontsize=7, ncol=3, loc="lower center", frameon=False)
    else:
        for k in ("wx", "mce", "mcg"):
            xs = [b for b in Bs if data[k][b]]
            ax[1].plot(xs, [data[k][b]["launch"] for b in xs], "o-", color=IMPL[k][1], label=IMPL[k][0])
        ax[1].set_xlabel("micro-batch"); ax[1].set_ylabel("kernel-launch CPU time (ms / step)"); ax[1].set_title("(b) host launch time", fontsize=9)
    if not busy:
        ax[1].legend(fontsize=7)
    save(fig, "e1_kernels", rect=(0, 0.1, 1, 1) if busy else None, w_pad=3 if busy else None)
    # category breakdown (stacked) at B=4
    # trace-derived (true GPU kernel durations, 4 steps; the profiler summaries of these runs predate the fix that
    # excluded user annotations from the categories)
    cats = [("gemm", "GEMM"), ("other", "attention / norm / optimizer / other"), ("elementwise", "elementwise"), ("memcpy", "memcpy")]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))     # tall enough for a two-line y-label above the legend strip
    keys = [k for k in ("wx", "mce", "mcg") if f"{k}_B4" in busy]
    bottom = [0] * len(keys)
    for c, lab in cats:
        vals = [busy[f"{k}_B4"].get("categories_ms_per_step", {}).get(c, 0.0) for k in keys]
        ax.bar([IMPL[k][0].replace(" (FSDP2+AdamW)", "") for k in keys], vals, bottom=bottom, label=lab)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 2, f"{tot:.0f} ms", ha="center", fontsize=7)
    ax.set_ylabel("kernel time\n(ms / step, B=4)"); ax.set_ylim(0, max(bottom) * 1.18)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.legend(fontsize=7, ncol=2, loc="lower center", frameon=False)
    save(fig, "e1_kernel_categories", rect=(0, 0.2, 1, 1))


# ---------------------------------------------------------------------------------------------- E1F (torch 2.14 env: mcore full-iteration CUDA graph)
def e1f():
    S = "_t214"
    d = {k: {b: agg(rf"{k}_B{b}_r\d+{S}") for b in (1, 2, 4, 8)} for k in ("wx", "mce", "mcg", "mcf")}
    if not d["mcf"][4]:
        return
    a4 = {k: agg(rf"{k}_B4a4_r\d+{S}") for k in ("wx", "mce", "mcf")}
    fo = agg(rf"mfo_B4_r\d+{S}")
    lines = ["| micro-batch | wall-x ms | mcore eager ms (x) | mcore manual graph ms (x) | mcore full-iteration CUDA Graph ms (x) | wall-x kernels | full-graph kernels | wall-x GiB | full-graph GiB |",
             "|---|---|---|---|---|---|---|---|---|"]

    def row(label, w, e, g, f):
        sp = lambda x: f"{x['ms']:.1f} ({w['ms']/x['ms']:.2f})" if x else "-"
        return f"| {label} | {w['ms']:.1f} | {sp(e)} | {sp(g)} | {sp(f)} | {w['k']:.0f} | {f['k']:.0f} | {w['mem']:.2f} | {f['mem']:.2f} |" if f else ""
    for b in (1, 2, 4, 8):
        if d["wx"][b] and d["mcf"][b]:
            lines.append(row(str(b), d["wx"][b], d["mce"][b], d["mcg"][b], d["mcf"][b]))
    if all(a4.values()):
        lines.append(row("4 x accum 4 (recipe)", a4["wx"], a4["mce"], None, a4["mcf"]))
    if fo and d["wx"][4]:
        lines.append(row("4, full graph + optimizer graph", d["wx"][4], d["mce"][4], None, fo))
    table("e1f_full_t214", lines)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = range(4); wd = 0.2
    for i, (k, lab, col, ls) in enumerate((("wx", "wall-x", IMPL["wx"][1], "-"), ("mce", "mcore eager", IMPL["mce"][1], "-"),
                                           ("mcg", "mcore manual graph", IMPL["mcg"][1], "--"), ("mcf", "mcore FullCudaGraphWrapper", "#006400", "-"))):
        ys = [d[k][b]["ms"] if d[k][b] else 0 for b in (1, 2, 4, 8)]
        ax[0].bar([xx + (i - 1.5) * wd for xx in x], ys, wd, label=lab, color=col)
        xs = [b for b in (1, 2, 4, 8) if d["wx"][b] and d[k][b]]
        if k != "wx":
            ax[1].plot(xs, [d["wx"][b]["ms"] / d[k][b]["ms"] for b in xs], "o" + ls, color=col, label=lab)
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels([str(b) for b in (1, 2, 4, 8)]); ax[0].set_xlabel("micro-batch (LIBERO 256px, 2 views, torch 2.14)")
    ax[0].set_ylabel("ms / optimizer step (median, n=3)"); ax[0].legend(fontsize=6.5); ax[0].set_title("(a) step time", fontsize=9)
    ax[1].set_xscale("log", base=2); ax[1].set_xticks([1, 2, 4, 8]); ax[1].set_xticklabels(["1", "2", "4", "8"])
    ax[1].set_xlabel("micro-batch"); ax[1].set_ylabel("speed-up over wall-x (x)"); ax[1].axhline(1, color="gray", lw=0.5)
    ax[1].legend(fontsize=7); ax[1].set_title("(b) speed-up", fontsize=9)
    save(fig, "e1f_full_t214")
    # training parity in the 2.14 env: wall-x vs eager vs full graph (3 seeds)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for k, lab, col, ls in (("wx", "wall-x", IMPL["wx"][1], "-"), ("mce", "mcore eager", IMPL["mce"][1], "-"), ("mcf", "mcore full graph", "#2ca02c", "--")):
        for i, s in enumerate((10222, 7, 99)):
            r = load(f"{k}_tr_s{s}{S}")
            if r and r["_loss"]:
                tr = r["train"]; n = len(tr)
                ax.plot([x["step"] for x in tr][n // 20:], smooth([x["loss"] for x in tr])[n // 20:], color=col, ls=ls, lw=1.1, alpha=0.4 + 0.3 * (i == 0), label=lab if i == 0 else None)
    ax.set_xlabel("optimizer step (global batch 16)"); ax.set_ylabel("flow loss (moving avg)"); ax.legend(fontsize=6.5)
    save(fig, "e5f_full_t214")


# ---------------------------------------------------------------------------------------------- E2
def e2():
    pts = []
    for res in (256, 336, 448):
        for b in (1, 2, 4, 8):
            pat = (lambda k: rf"{k}_B{b}_r\d+") if res == 256 else (lambda k: rf"{k}_{res}_B{b}_r\d+")
            d = {k: agg(pat(k)) for k in ("wx", "mce")}
            g = agg(pat("mcg"))
            if d["wx"] and d["mce"]:
                pts.append({"res": res, "B": b, "wx": d["wx"], "mce": d["mce"], "mcg": g})
    if len(pts) < 3:
        return
    lines = ["| resolution | micro-batch | wall-x ms | mcore eager ms (x) | mcore graph ms (x) | wall-x GiB | mcore GiB |", "|---|---|---|---|---|---|---|"]
    for p in pts:
        if p["mcg"]:
            lines.append(f"| {p['res']} | {p['B']} | {p['wx']['ms']:.1f} | {p['mce']['ms']:.1f} ({p['wx']['ms']/p['mce']['ms']:.2f}) | "
                         f"{p['mcg']['ms']:.1f} ({p['wx']['ms']/p['mcg']['ms']:.2f}) | {p['wx']['mem']:.2f} | {p['mcg']['mem']:.2f} |")
        else:
            lines.append(f"| {p['res']} | {p['B']} | {p['wx']['ms']:.1f} | {p['mce']['ms']:.1f} ({p['wx']['ms']/p['mce']['ms']:.2f}) | - | {p['wx']['mem']:.2f} | {p['mce']['mem']:.2f} |")
    # 448px, micro-batch 8: wall-x does not fit (both repeats failed at the same allocation), mcore does
    w8 = [x for x in (load(f"wx_448_B8_r{r}") for r in (1, 2)) if x and x.get("bench", {}).get("error") == "OOM"]
    e8, g8 = agg(r"mce_448_B8_r\d+"), agg(r"mcg_448_B8_r\d+")
    if w8 and e8 and g8:
        lines.append(f"| 448 | 8 | does not fit ({len(w8)}/2 runs) | {e8['ms']:.1f} | {g8['ms']:.1f} | - | {e8['mem']:.2f} |")
    lines += ["", "| recompute / offload @448px,B=4 or B=8 | ms | GiB | vs. same batch, no recompute |", "|---|---|---|---|"]
    base = {k: agg(rf"{k}_448_B4_r\d+") for k in ("wx", "mce")}
    for nm, k, bk in (("wall-x full recompute (B=4)", agg(r"wx_448_B4_rc_r\d+"), "wx"), ("wall-x selective recompute, whole MLP (B=4)", agg(r"wx_448_B4_sel_r\d+"), "wx"),
                      ("mcore selective (core_attn+mlp) (B=4)", agg(r"mce_448_B4_sel_r\d+"), "mce"), ("mcore full, uniform (B=4)", agg(r"mce_448_B4_full_r\d+"), "mce")):
        if k and base[bk]:
            lines.append(f"| {nm} | {k['ms']:.1f} | {k['mem']:.2f} | {100*(k['ms']/base[bk]['ms']-1):+.0f}% time, {base[bk]['mem']-k['mem']:+.2f} GiB |")
    base8 = {k: agg(rf"{k}_448_B8_r\d+") for k in ("wx", "mce", "mcg")}
    for nm, k, bk in (("wall-x CPU offload (B=8)", agg(r"wx_448_B8_cpu_r\d+"), "wx"), ("mcore eager CPU offload (B=8)", agg(r"mce_448_B8_cpu_r\d+"), "mce"),
                      ("mcore graph CPU offload (B=8)", agg(r"mcg_448_B8_cpu_r\d+"), "mcg")):
        if k and base8[bk]:
            lines.append(f"| {nm} | {k['ms']:.1f} | {k['mem']:.2f} | {100*(k['ms']/base8[bk]['ms']-1):+.0f}% time, {base8[bk]['mem']-k['mem']:+.2f} GiB |")
    table("e2_visual_tokens", lines)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for res, mk in ((256, "o"), (336, "s"), (448, "^")):
        for k in ("wx", "mce", "mcg"):
            xs = [p["B"] for p in pts if p["res"] == res and p[k]]
            ys = [p[k]["ms"] for p in pts if p["res"] == res and p[k]]
            if xs:
                ax[0].plot(xs, ys, mk + "-", color=IMPL[k][1], alpha=0.4 + 0.3 * (res == 448), label=f"{IMPL[k][0]} @{res}px")
                ax[1].plot(xs, [p[k]["mem"] for p in pts if p["res"] == res and p[k]], mk + "-", color=IMPL[k][1], alpha=0.4 + 0.3 * (res == 448))
    ax[0].set_xscale("log", base=2); ax[0].set_xticks([1, 2, 4, 8]); ax[0].set_xticklabels(["1", "2", "4", "8"])
    ax[0].set_xlabel("micro-batch"); ax[0].set_ylabel("ms / step"); ax[0].set_ylim(60, 310)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, ncol=3, loc="lower center", frameon=False)
    ax[1].set_xscale("log", base=2); ax[1].set_xticks([1, 2, 4, 8]); ax[1].set_xticklabels(["1", "2", "4", "8"])
    ax[1].set_xlabel("micro-batch"); ax[1].set_ylabel("peak allocated GiB"); ax[1].set_ylim(0, 24); ax[1].axhline(24, color="k", lw=0.5, ls="--")
    save(fig, "e2_visual_tokens", rect=(0, 0.1, 1, 1))


# ---------------------------------------------------------------------------------------------- E3 (mixed-length prompts)
def e3():
    rows = []
    for mix, lab in ((None, "homogeneous (LIBERO)"), (2, "every 2nd sample 2x prompt"), (4, "every 2nd sample 4x prompt")):
        d = {k: (agg(rf"{k}_B4_r\d+") if mix is None else agg(rf"{k}_mix{mix}x_r\d+")) for k in ("wx", "mce", "mcg")}
        if not all(d.values()):
            continue
        rows.append((lab, mix, d))
    if len(rows) < 2:
        return
    lines = ["| batch composition | pad fraction | wall-x ms | mcore eager (THD, x) | mcore graph (static budget, x) |", "|---|---|---|---|---|"]
    for lab, mix, d in rows:
        pad = 100 * d["wx"].get("pad", 0)
        lines.append(f"| {lab} | {pad:.1f}% | {d['wx']['ms']:.1f} | {d['mce']['ms']:.1f} ({d['wx']['ms']/d['mce']['ms']:.2f}) | {d['mcg']['ms']:.1f} ({d['wx']['ms']/d['mcg']['ms']:.2f}) |")
    table("e3_packing", lines)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    xs = range(len(rows)); wd = 0.27
    for i, k in enumerate(("wx", "mce", "mcg")):
        ax.bar([x + (i - 1) * wd for x in xs], [r[2][k]["ms"] for r in rows], wd, color=IMPL[k][1], label=IMPL[k][0])
    ax.set_xticks(list(xs)); ax.set_xticklabels([f"{100*r[2]['wx'].get('pad', 0):.0f}%" for r in rows])
    ax.set_xlabel("padding share of the batch (micro-batch 4)"); ax.set_ylabel("ms / step")
    ax.set_ylim(0, 305); ax.legend(fontsize=6.5, loc="upper left", frameon=False)     # headroom for an in-axes legend
    save(fig, "e3_packing")


# ---------------------------------------------------------------------------------------------- E4
def e4():
    w, m = agg(r"wx_dmuon_r\d+"), agg(r"mc_muon_r\d+")
    pit = agg(r"mc_muon_embedns_r\d+", sub="pitfall")
    wa, ma = agg(r"wx_B4_r\d+"), agg(r"mce_B4_r\d+")
    if not (w and m):
        return
    lines = ["| config | ms/step | optimizer step ms | GiB | kernels/step | GEMM ms | elementwise ms |", "|---|---|---|---|---|---|---|"]
    for nm, d in (("wall-x AdamW", wa), ("wall-x + DMuon", w), ("mcore AdamW", ma), ("mcore + Muon", m),
                  ("mcore + Muon, embedding untagged (pitfall)", pit)):
        if d:
            opt = sum(k["time_ms_per_step"] for k in d["_top"] if k["name"].startswith("Optimizer.step"))
            lines.append(f"| {nm} | {d['ms']:.1f} | {opt:.0f} | {d['mem']:.2f} | {d['k']:.0f} | {cat_ms(d,'gemm'):.1f} | {cat_ms(d,'elementwise'):.1f} |")
    table("e4_optimizer", lines)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    keys = [(n, d) for n, d in (("wall-x\nAdamW", wa), ("wall-x\nDMuon", w), ("mcore\nAdamW", ma), ("mcore\nMuon", m)) if d]
    bottom = [0] * len(keys)
    for c in ("gemm", "attention", "elementwise", "other"):
        vals = [cat_ms(d, c) for _, d in keys]
        ax.bar([n for n, _ in keys], vals, bottom=bottom, label=c); bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("kernel time\n(ms / step, B=4)")
    fig.legend(fontsize=7, ncol=4, loc="lower center", frameon=False)     # below the axes: never covers the Muon bars
    save(fig, "e4_optimizer", rect=(0, 0.12, 1, 1))


# ---------------------------------------------------------------------------------------------- E5
def smooth(xs, w=9):
    return [sum(xs[max(0, i - w + 1):i + 1]) / len(xs[max(0, i - w + 1):i + 1]) for i in range(len(xs))]


def e5():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    curves = defaultdict(list)
    for seed in (10222, 7, 99):
        for k in ("wx", "mce"):
            r = load(f"{k}_tr_s{seed}")
            if r and r["_loss"]:
                curves[k].append(r["train"])
    if not curves:
        return
    for k in ("wx", "mce"):
        for i, tr in enumerate(curves[k]):
            n = len(tr)
            ax[0].plot([x["step"] for x in tr][n // 20:], smooth([x["loss"] for x in tr])[n // 20:], color=IMPL[k][1], alpha=0.35 + 0.3 * (i == 0), lw=1.2, label=IMPL[k][0] if i == 0 else None)
            ax[1].plot([x["t"] for x in tr][n // 20:], smooth([x["loss"] for x in tr])[n // 20:], color=IMPL[k][1], alpha=0.35 + 0.3 * (i == 0), lw=1.2)
    ax[0].set_xlabel("optimizer step (global batch 16)"); ax[0].set_ylabel("flow loss (moving avg)"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("wall-clock (s)"); ax[1].set_ylabel("flow loss (moving avg)")
    save(fig, "e5_training_parity")
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for k, tag, lab in (("wx", "wx_dmuon_tr", "wall-x + DMuon"), ("mce", "mc_muon_tr", "mcore + Muon")):
        r = load(tag)
        if r and r["_loss"]:
            tr = r["train"]; n = len(tr)
            ax.plot([x["step"] for x in tr][n // 20:], smooth([x["loss"] for x in tr])[n // 20:], color=IMPL[k][1], ls="--", lw=1.2, label=lab)
    for k in ("wx", "mce"):
        tr = curves[k][0]; n = len(tr)
        ax.plot([x["step"] for x in tr][n // 20:], smooth([x["loss"] for x in tr])[n // 20:], color=IMPL[k][1], lw=1.2, label=IMPL[k][0] + " (AdamW)")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("flow loss (moving avg)"); ax.legend(fontsize=6)
    save(fig, "e5_muon_training")
    lines = ["| impl | seed | loss @step100 | @200 | @400 | time to step 400 (s) |", "|---|---|---|---|---|---|"]
    for seed in (10222, 7, 99):
        for k in ("wx", "mce"):
            r = load(f"{k}_tr_s{seed}")
            if r and r["_loss"]:
                tr = r["train"]
                lines.append(f"| {IMPL[k][0]} | {seed} | {smooth(r['_loss'])[99]:.3f} | {smooth(r['_loss'])[199]:.3f} | {smooth(r['_loss'])[399]:.3f} | {tr[399]['t']:.0f} |")
    table("e5_training", lines)


# ---------------------------------------------------------------------------------------------- E7
def e7():
    pts = []
    for L, tag in ((1, "T1"), (2, "T2"), (4, "B4")):
        for k in ("wx", "mce", "mcg"):
            d = agg(rf"{k}_{tag}_r\d+")
            if d:
                pts.append((L, k, d))
    lines = ["| depth (LM & ViT layers) | wall-x ms | mcore eager ms | mcore graph ms | wall-x kernels | mcore graph kernels | wall-x GiB | mcore graph GiB |",
             "|---|---|---|---|---|---|---|---|"]
    for L in (1, 2, 4):
        row = {p[1]: p[2] for p in pts if p[0] == L}
        if len(row) == 3:
            lines.append(f"| {L} | {row['wx']['ms']:.1f} | {row['mce']['ms']:.1f} | {row['mcg']['ms']:.1f} | {row['wx']['k']:.0f} | {row['mcg']['k']:.0f} | {row['wx']['mem']:.2f} | {row['mcg']['mem']:.2f} |")
    fits = {}
    for k in ("wx", "mce", "mcg"):
        xs = [p[0] for p in pts if p[1] == k]; ys = [p[2]["ms"] for p in pts if p[1] == k]
        if len(xs) >= 2:
            n = len(xs); sx, sy = sum(xs), sum(ys); sxx = sum(x * x for x in xs); sxy = sum(x * y for x, y in zip(xs, ys))
            a = (n * sxy - sx * sy) / (n * sxx - sx * sx); c = (sy - a * sx) / n
            fits[k] = (a, c)
            lines.append(f"| fit {IMPL[k][0]} | ms = {c:.1f} + {a:.1f} x L | | | | | | |")
    table("e7_depth", lines)
    if len(pts) < 6:
        return
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for k in ("wx", "mce", "mcg"):
        xs = [p[0] for p in pts if p[1] == k]; ys = [p[2]["ms"] for p in pts if p[1] == k]
        if xs:
            ax.plot(xs, ys, "o", color=IMPL[k][1], label=IMPL[k][0])
            if k in fits:
                a, c = fits[k]; ax.plot([0, 9], [c, c + a * 9], "--", color=IMPL[k][1], lw=0.8)
    ax.set_xlabel("depth proxy L (LM L layers + ViT L blocks)\nreal model \u2248 9 \u00d7 the L=4 proxy"); ax.set_ylabel("ms / step (B=4, 256px)")
    ax.legend(fontsize=7)
    save(fig, "e7_depth")


# ---------------------------------------------------------------------------------------------- E6 (same-GPU two-process emulation, gloo)
def e6():
    rows = []
    for tag, label in (("tp1_single", "mcore TP=1, 1 process"), ("tp2_mcore", "mcore TP=2, 2 ranks on one GPU"),
                       ("tp1_mcore", "mcore DP=2, 2 ranks on one GPU"), ("tp2_wallx", "wall-x FSDP2 DP=2, 2 ranks on one GPU")):
        r = load(tag)
        if r and "_ms" in r:
            rows.append((label, r))
    if not rows:
        return
    lines = ["| config | ms/step (rank 0, collectives staged through gloo) | peak GiB per rank | kernels/step |", "|---|---|---|---|"]
    for label, r in rows:
        lines.append(f"| {label} | {r['_ms']:.0f} | {r['_mem']:.2f} | {r['_k']:.0f} |")
    table("e6_tp_emulation", lines)


# ---------------------------------------------------------------------------------------------- E8 fp8 micro
def e8():
    p = os.path.join(ROOT, "results", "e8_fp8_micro.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    lines = [f"| shape | bf16 TFLOPS | fp8 delayed-scaling TFLOPS (x) | out err | wgrad err | dgrad err | block-scaling / MXFP8 |", "|---|---|---|---|---|---|---|"]
    for name, s in d["shapes"].items():
        bf, fp = s.get("bf16", {}), s.get("fp8_delayed", {})
        if not bf.get("tflops"):
            continue
        blk = s.get("fp8_block", {}); mx = s.get("mxfp8", {})
        def st(x):
            if x.get("tflops"):
                return f"{x['tflops']:.0f}"
            if not x:
                return "-"
            e = str(x.get("error", ""))
            return "unsupported on sm_120" if "not supported" in e else ("fails (M % 16 != 0)" if "% 16" in e else "failed")
        bs, mxs = st(blk), st(mx)
        if fp.get("tflops"):
            lines.append(f"| {name} ({s['M']}x{s['K']}x{s['N']}) | {bf['tflops']:.0f} | {fp['tflops']:.0f} ({fp['tflops']/bf['tflops']:.2f}) | {fp['out_rel_err']:.1e} | {fp['wgrad_rel_err']:.1e} | {fp['dgrad_rel_err']:.1e} | {bs} / {mxs} |")
        else:
            lines.append(f"| {name} ({s['M']}x{s['K']}x{s['N']}) | {bf['tflops']:.0f} | {st(fp)} | - | - | - | {bs} / {mxs} |")
    table("e8_fp8", lines)


# ---------------------------------------------------------------------------------------------- E8F fp8 end-to-end (torch 2.10 env)
def e8f():
    rows = []
    for label, base, fp, blk, wxtag in (("256px, B=4", "mce_B4s_r\\d+", "mcf8_B4_r\\d+", None, "wx_B4_r\\d+"),
                                        ("448px, B=4", "mce_448_B4s_r\\d+", "mcf8_448_B4_r\\d+", "mcb8_448_B4_r\\d+", "wx_448_B4_r\\d+"),
                                        ("448px, B=8", "mce_448_B8s_r\\d+", "mcf8_448_B8_r\\d+", None, "wx_448_B8_r\\d+")):
        b, f, k = agg(base), agg(fp), (agg(blk) if blk else None)
        if b and f:
            rows.append((label, b, f, k, agg(wxtag)))
    if not rows:
        return
    lines = ["| config (mcore eager, static shapes) | bf16 ms | fp8 delayed-scaling ms (x vs bf16) | fp8 block-scaling ms (x) | bf16 GiB | fp8 GiB | wall-x (bf16) ms | fp8 vs wall-x (x) |",
             "|---|---|---|---|---|---|---|---|"]
    for label, b, f, k, w in rows:
        wxms = f"{w['ms']:.1f}" if w else "does not fit"
        vs = f"{w['ms']/f['ms']:.2f}" if w else "-"
        ks = f"{k['ms']:.1f} ({b['ms']/k['ms']:.2f})" if k else "-"
        lines.append(f"| {label} | {b['ms']:.1f} | {f['ms']:.1f} ({b['ms']/f['ms']:.2f}) | {ks} | {b['mem']:.2f} | {f['mem']:.2f} | {wxms} | {vs} |")
    table("e8_fp8_e2e", lines)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    xs = range(len(rows)); wd = 0.27
    for i, (idx, lab, col) in enumerate(((1, "mcore bf16", IMPL["mce"][1]), (2, "mcore fp8 (delayed scaling)", "#9a32cd"), (4, "wall-x bf16", IMPL["wx"][1]))):
        vals = [(r[idx]["ms"] if r[idx] else 0) for r in rows]
        ax.bar([x + (i - 1) * wd for x in xs], vals, wd, label=lab, color=col)
        for x, v, r in zip(xs, vals, rows):
            if v == 0:
                ax.text(x + (i - 1) * wd, 8, "OOM", ha="center", fontsize=6)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r[0] for r in rows]); ax.set_ylabel("ms / step"); ax.legend(fontsize=6.5)
    save(fig, "e8_fp8_e2e")
    # training parity under fp8 (seed 10222): recipe (256px) and the compute-bound point (448px)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for axi, pairs in ((ax[0], (("mce_tr_s10222", "bf16", IMPL["mce"][1], "-"), ("mce_tr_s10222_fp8", "fp8", "#9a32cd", "--"))),
                       (ax[1], (("mce448_tr_s10222", "bf16", IMPL["mce"][1], "-"), ("mce448_tr_s10222_fp8", "fp8 delayed", "#9a32cd", "--"),
                                ("mce448_tr_s10222_fp8b", "fp8 block", "#17becf", ":")))):
        for tag, lab, col, ls in pairs:
            r = load(tag)
            if r and r["_loss"]:
                tr = r["train"]; n = len(tr)
                axi.plot([x["step"] for x in tr][n // 20:], smooth([x["loss"] for x in tr])[n // 20:], color=col, ls=ls, lw=1.2, label=lab)
        axi.set_xlabel("optimizer step (global batch 16)"); axi.set_ylabel("flow loss (moving avg)"); axi.legend(fontsize=7)
    ax[0].set_title("256px (the recipe)", fontsize=9); ax[1].set_title("448px", fontsize=9)
    save(fig, "e8_fp8_training")


# ---------------------------------------------------------------------------------------------- telemetry / calibration
def env_table():
    lines = ["| run group | GPU SM clock (MHz) | power (W) | max temp (C) | spread across reps (%) |", "|---|---|---|---|---|"]
    for pat, label in ((r"wx_B4_r\d+", "wall-x B=4"), (r"mce_B4_r\d+", "mcore eager B=4"), (r"mcg_B4_r\d+", "mcore graph B=4"),
                       (r"wx_448_B4_r\d+", "wall-x 448 B=4"), (r"mcg_448_B4_r\d+", "mcore graph 448 B=4"), (r"wx_dmuon_r\d+", "wall-x DMuon B=4"),
                       (r"mc_muon_r\d+", "mcore Muon B=4"), (r"wx_B4a4_r\d+", "wall-x B4xA4"), (r"mce_B4a4_r\d+", "mcore B4xA4"),
                       (r"wx_B4_r\d+_t214", "torch 2.14: wall-x B=4"), (r"mce_B4_r\d+_t214", "torch 2.14: mcore eager B=4"), (r"mcf_B4_r\d+_t214", "torch 2.14: mcore full graph B=4")):
        d = agg(pat)
        if d and (not label.startswith("torch 2.14") or "_t214" in d["tags"][0]):
            lines.append(f"| {label} | {d.get('sm_mhz', 0):.0f} | {d.get('power_w', 0):.0f} | {d.get('temp_max', 0):.0f} | {d['spread_pct']:.1f} |")
    table("telemetry", lines)


import numpy as np  # noqa: E402  (used by e1)
for f in (e1, e1f, e2, e3, e4, e5, e7, e6, e8, e8f, env_table):
    try:
        f()
    except Exception as e:  # noqa: BLE001
        print(f"[{f.__name__}] skipped: {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------------------------- md tables -> booktabs LaTeX
def _tex_escape(s):
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#").replace("x accum", "$\\times$ accum")


for md in glob.glob(os.path.join(TAB, "*.md")):
    lines = open(md).read().splitlines()
    blocks, cur = [], []
    for ln in lines:
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            blocks.append(cur); cur = []
    if cur:
        blocks.append(cur)
    tex = []
    for bi, blk in enumerate(blocks):
        rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in blk if not re.fullmatch(r"\|[\s\-:|]+\|", r)]
        if len(rows) < 2:
            continue
        ncol = len(rows[0])
        spec = "l" + "r" * (ncol - 1)
        body = ["\\begin{tabular}{" + spec + "}", "\\toprule", " & ".join(_tex_escape(c) for c in rows[0]) + " \\\\", "\\midrule"]
        for i, r in enumerate(rows[1:]):
            r = (r + [""] * ncol)[:ncol]
            body.append(" & ".join(_tex_escape(c).replace("(x)", "($\\times$)").replace(" x ", " $\\times$ ") for c in r) + " \\\\")
        body += ["\\bottomrule", "\\end{tabular}"]
        tex.append("\n".join(body))
        if bi < len(blocks) - 1:
            tex.append("")
    if tex:
        open(md[:-3] + ".tex", "w").write("\n\n".join(tex) + "\n")
print("tables ->", TAB)
