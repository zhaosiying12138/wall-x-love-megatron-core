"""Generate paper/tables/numbers.tex (\\newcommand macros) from results/*.json + fixed measured constants.
Every number quoted inline in the paper comes from here.  Macro names must not contain digits (LaTeX).

The wall-x baseline numbers (tags wx_*, results/logs/wallx_smoke_adamw.log) are measurements of the upstream
trainer as shipped (see README, "The baseline measurements")."""
import glob
import json
import os
import re
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
M = {}


def load(tag, sub=""):
    p = os.path.join(R, sub, f"{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def agg(pattern, sub=""):
    tags = [os.path.basename(p)[:-5] for p in glob.glob(os.path.join(R, sub, "*.json")) if re.fullmatch(pattern, os.path.basename(p)[:-5])]
    rs = [x for x in (load(t, sub) for t in tags) if x and "bench" in x and "error" not in x["bench"]]
    if not rs:
        return None
    med = lambda f: st.median(f(x) for x in rs)  # noqa: E731
    b = lambda x: x["bench"]  # noqa: E731
    tel = [b(x)["telemetry"] for x in rs if b(x).get("telemetry")]
    d = {"n": len(rs), "ms": med(lambda x: b(x)["phaseA_step_s"]["median"] * 1e3), "ms_min": min(b(x)["phaseA_step_s"]["min"] * 1e3 for x in rs),
         "msB": med(lambda x: b(x)["phaseB_step_s"] * 1e3), "mem": med(lambda x: b(x)["mem_peak_phaseB"]["peak_alloc_gib"]),
         "k": med(lambda x: b(x)["profile"]["kernel_launches_per_step"]),
         "launch": med(lambda x: b(x)["profile"]["launch_cpu_ms_per_step"]),
         "ga": med(lambda x: x["info"].get("grad_accum", 1)), "mb": med(lambda x: x["info"].get("micro_batch", 0)),
         "power_w": med(lambda x: x["bench"]["telemetry"]["power_w"]["mean"]) if tel else None,
         "spread": 100 * (max(b(x)["phaseA_step_s"]["median"] for x in rs) - min(b(x)["phaseA_step_s"]["median"] for x in rs)) / med(lambda x: b(x)["phaseA_step_s"]["median"])}
    works = [x["work"] for x in rs if x.get("work")]
    if works:
        d["pad"] = st.median(w["pad_fraction"] for w in works); d["tokens"] = st.median(w["text_tokens"] for w in works)
    losses = [x["train"] for x in rs if x.get("train")]
    if losses:
        d["loss0"] = st.median(t[0]["loss"] for t in losses); d["loss"] = losses[0]
    opt = [sum(k["time_ms_per_step"] for k in b(x)["profile"]["top_kernels"] if k["name"].startswith("Optimizer.step")) for x in rs]
    d["opt_ms"] = st.median(opt)
    return d


def defm(name, val, fmt="{:.1f}"):
    if val is None:
        M[name] = "--"
    elif isinstance(val, str):
        M[name] = val
    else:
        M[name] = fmt.format(val)


def pair(name, d, scale=1.0):
    defm(name, d["ms"] / scale if d else None)


def speed(name, a, b, fmt="{:.2f}"):
    if a and b:
        defm(name, a["ms"] / b["ms"], fmt)


def mem(name, d, fmt="{:.2f}"):
    defm(name, d["mem"] if d else None, fmt)


# ---------------- E1
wx = {b: agg(rf"wx_B{b}_r\d+") for b in (1, 2, 4, 8)}
mce = {b: agg(rf"mce_B{b}_r\d+") for b in (1, 2, 4, 8)}
mcg = {b: agg(rf"mcg_B{b}_r\d+") for b in (1, 2, 4, 8)}
names = {1: "one", 2: "two", 4: "four", 8: "eight"}
for b, nm in names.items():
    pair(f"nWx{nm}", wx[b]); pair(f"nMc{nm}", mce[b]); pair(f"nMg{nm}", mcg[b]); pair(f"nMce{nm}", mce[b]); pair(f"nMcg{nm}", mcg[b])
    speed(f"nSpE{nm}", wx[b], mce[b]); speed(f"nSpG{nm}", wx[b], mcg[b]); speed(f"nSpGE{nm}", mce[b], mcg[b])
    if wx[b] and mcg[b]:
        defm(f"nMemWx{nm}", wx[b]["mem"], "{:.2f}"); defm(f"nMemMg{nm}", mcg[b]["mem"], "{:.2f}")
        defm(f"nSpsWx{nm}", b / (wx[b]["msB"] * 1e-3), "{:.1f}"); defm(f"nSpsMg{nm}", b / (mcg[b]["msB"] * 1e-3), "{:.1f}")
wxa, mca = agg(r"wx_B4a4_r\d+"), agg(r"mce_B4a4_r\d+")
pair("nWxaFour", wxa); pair("nMcaFour", mca); speed("nSpEaFour", wxa, mca); mem("nMemWxaFour", wxa); mem("nMemMcaFour", mca)
if wx[4] and mcg[4]:
    defm("nKwx", wx[4]["k"], "{:.0f}"); defm("nKmg", mcg[4]["k"], "{:.0f}"); defm("nKme", mce[4]["k"], "{:.0f}")
    defm("nPowWx", wx[4]["power_w"], "{:.0f}"); defm("nPowMg", mcg[4]["power_w"], "{:.0f}"); defm("nPowMe", mce[4]["power_w"], "{:.0f}")
    defm("nLaunchWx", wx[4]["launch"]); defm("nLaunchMe", mce[4]["launch"]); defm("nLaunchMg", mcg[4]["launch"])
    defm("nKwxOne", wx[1]["k"], "{:.0f}"); defm("nKmgOne", mcg[1]["k"], "{:.0f}")
    defm("nTflopsWx", 3724.44 / wx[4]["ms"], "{:.0f}"); defm("nTflopsMg", 3724.44 / mcg[4]["ms"], "{:.0f}")
# GPU busy time from traces (analysis/trace_busy.py; the summary lives in results/, the traces do not)
busy_p = os.path.join(ROOT, "results", "e1_busy.json")
if os.path.exists(busy_p):
    bz = json.load(open(busy_p))
    for k, nm in (("wx", "Wx"), ("mce", "Me"), ("mcg", "Mg")):
        for b, bn in (("B4", ""), ("B1", "One")):
            if f"{k}_{b}" in bz:
                d = bz[f"{k}_{b}"]
                defm(f"nBusy{nm}{bn}", 100 * d["busy_frac"], "{:.0f}"); defm(f"nIdle{nm}{bn}", d["idle_ms_per_step"])
                defm(f"nBusyms{nm}{bn}", d["busy_ms_per_step"]); defm(f"nSpan{nm}{bn}", d["span_ms_per_step"])
                defm(f"nKmed{nm}{bn}", d["median_kernel_us"], "{:.1f}"); defm(f"nKsmall{nm}{bn}", 100 * d["n_kernels_lt_10us_frac"], "{:.0f}")
                defm(f"nGapmed{nm}{bn}", d["gap_median_us"], "{:.1f}"); defm(f"nGaps{nm}{bn}", d["n_gaps_per_step"], "{:.0f}")
# ---------------- E2
for res, rn in ((336, "Mx"), (448, "Fx")):
    for b in (1, 2, 4, 8):
        w, e, g = agg(rf"wx_{res}_B{b}_r\d+"), agg(rf"mce_{res}_B{b}_r\d+"), agg(rf"mcg_{res}_B{b}_r\d+")
        pair(f"nWx{rn}{names[b]}", w); pair(f"nMg{rn}{names[b]}", g); pair(f"nMe{rn}{names[b]}", e)
        speed(f"nSpG{rn}{names[b]}", w, g); speed(f"nSpE{rn}{names[b]}", w, e)
        mem(f"nMemWx{rn}{names[b]}", w); mem(f"nMemMg{rn}{names[b]}", g); mem(f"nMemMe{rn}{names[b]}", e)
rc = {nm: agg(pat) for nm, pat in (("sel", r"mce_448_B4_sel_r\d+"), ("full", r"mce_448_B4_full_r\d+"), ("wxrc", r"wx_448_B4_rc_r\d+"),
                                   ("wxsel", r"wx_448_B4_sel_r\d+"))}
for nm, d in rc.items():
    if d:
        defm(f"nRc{nm}Ms", d["ms"]); defm(f"nRc{nm}Mem", d["mem"])
for nm, base_pat, bk in (("wxrc", r"wx_448_B4_r\d+", "wx"), ("wxsel", r"wx_448_B4_r\d+", "wx"), ("sel", r"mce_448_B4_r\d+", "mce"), ("full", r"mce_448_B4_r\d+", "mce")):
    if rc[nm] and agg(base_pat):
        b0 = agg(base_pat)
        defm(f"nRc{nm}Pct", 100 * (rc[nm]["ms"] / b0["ms"] - 1), "{:.0f}"); defm(f"nRc{nm}Save", b0["mem"] - rc[nm]["mem"])
for nm, pat in (("wx", r"wx_448_B8_cpu_r\d+"), ("mc", r"mce_448_B8_cpu_r\d+"), ("mg", r"mcg_448_B8_cpu_r\d+")):
    d = agg(pat)
    if d:
        defm(f"nCpu{nm.capitalize()}Ms", d["ms"]); defm(f"nCpu{nm.capitalize()}Mem", d["mem"])
        base = agg(pat.replace("_cpu", ""))
        if base:
            defm(f"nCpu{nm.capitalize()}Pct", 100 * (d["ms"] / base["ms"] - 1), "{:.0f}"); defm(f"nCpu{nm.capitalize()}Save", base["mem"] - d["mem"])
oom = [t for t in ("wx_448_B8_r1", "mce_448_B8_r1", "mcg_448_B8_r1") if (load(t) or {}).get("bench", {}).get("error") == "OOM"]
defm("nOomFx", "、".join(oom) if oom else "none")
# ---------------- E3 (mixed-length prompts, micro-batch 4)
for mix, mn in ((2, "Two"), (4, "Four")):
    w, e, g = agg(rf"wx_mix{mix}x_r\d+"), agg(rf"mce_mix{mix}x_r\d+"), agg(rf"mcg_mix{mix}x_r\d+")
    if w:
        defm(f"nMix{mn}Pad", 100 * w["pad"]); pair(f"nMix{mn}Wx", w); pair(f"nMix{mn}Me", e); pair(f"nMix{mn}Mg", g)
        speed(f"nSpMix{mn}E", w, e); speed(f"nSpMix{mn}G", w, g)
        if wx[4]:
            defm(f"nMix{mn}WxOver", 100 * (w["ms"] / wx[4]["ms"] - 1), "{:.0f}")
        if e and mce[4]:
            defm(f"nMix{mn}MeOver", 100 * (e["ms"] / mce[4]["ms"] - 1), "{:.0f}")
        if g and mcg[4]:
            defm(f"nMix{mn}MgOver", 100 * (g["ms"] / mcg[4]["ms"] - 1), "{:.0f}")
# ---------------- E4
wd, md, pit = agg(r"wx_dmuon_r\d+"), agg(r"mc_muon_r\d+"), agg(r"mc_muon_embedns_r\d+", sub="pitfall")
pair("nWxdmuon", wd); pair("nMcmuon", md); speed("nSpMuon", wd, md)
mem("nMemWxdmuon", wd); mem("nMemMcmuon", md)
if wd and wx[4]:
    defm("nOptWx", wx[4]["opt_ms"], "{:.0f}"); defm("nOptWxd", wd["opt_ms"], "{:.0f}"); defm("nMuonOverWx", 100 * (wd["ms"] / wx[4]["ms"] - 1), "{:.0f}")
if md and mce[4]:
    defm("nOptMc", mce[4]["opt_ms"], "{:.0f}"); defm("nOptMcm", md["opt_ms"], "{:.0f}"); defm("nMuonOverMc", 100 * (md["ms"] / mce[4]["ms"] - 1), "{:.0f}")
    defm("nMuonStepShare", 100 * md["opt_ms"] / md["ms"], "{:.0f}")
if pit:
    pair("nMuonPitMs", pit); defm("nMuonPitOpt", pit["opt_ms"], "{:.0f}"); mem("nMuonPitMem", pit)
    if md:
        defm("nMuonPitRatio", pit["ms"] / md["ms"], "{:.2f}")
    defm("nEmbParams", 151667 * 2048 / 1e6, "{:.0f}"); defm("nEmbShare", 100 * 151667 * 2048 / 783.9e6, "{:.0f}")
# Newton-Schulz arithmetic for the Muon-managed matrices of the T4 proxy (rows m, cols n; FLOPs ~ 20 n^2 m per step,
# n = shorter side, 5 iterations of [X X^T, (bA + cA^2) X]).  Shapes are wall-oss-0.5's; the 5-D patch table and all
# 1-D parameters are excluded (Adam-managed in the port).
NS_SHAPES = {"lm_layer_x4": [(2560, 2048), (2048, 2048), (22016, 2048), (2048, 11008), (1536, 1024), (1024, 1024), (4096, 1024), (1024, 2048)],
             "vit_block_x4": [(3840, 1280), (1280, 1280), (6912, 1280), (1280, 3456)], "merger": [(5120, 5120), (2048, 5120)]}
ns = {k: sum(20 * min(m, n) ** 2 * max(m, n) for m, n in v) / 1e12 for k, v in NS_SHAPES.items()}
defm("nNsTflop", 4 * ns["lm_layer_x4"] + 4 * ns["vit_block_x4"] + ns["merger"]); defm("nNsLm", ns["lm_layer_x4"])
defm("nNsRatio", (4 * ns["lm_layer_x4"] + 4 * ns["vit_block_x4"] + ns["merger"]) / 3.724, "{:.0f}")
defm("nNsBreakEven", 20 / 6 * 2048 / 1e3, "{:.1f}")
if wd and wx[4] and wd["opt_ms"] > wx[4]["opt_ms"]:
    defm("nNsEffWx", (4 * ns["lm_layer_x4"] + 4 * ns["vit_block_x4"] + ns["merger"]) / ((wd["opt_ms"] - wx[4]["opt_ms"]) * 1e-3), "{:.0f}")
if md and mce[4] and md["opt_ms"] > mce[4]["opt_ms"]:
    defm("nNsEffMc", (4 * ns["lm_layer_x4"] + 4 * ns["vit_block_x4"] + ns["merger"]) / ((md["opt_ms"] - mce[4]["opt_ms"]) * 1e-3), "{:.0f}")
# ---------------- E5
def tl(tag):
    r = load(tag)
    return r["train"] if r and "train" in r else None


def smooth(xs, w=9):
    return [sum(xs[max(0, i - w + 1):i + 1]) / len(xs[max(0, i - w + 1):i + 1]) for i in range(len(xs))]


def loss_at(tag, step):
    tr = tl(tag)
    return smooth([x["loss"] for x in tr])[step - 1] if tr and len(tr) >= step else None


def t_at(tag, step):
    tr = tl(tag)
    return tr[step - 1]["t"] if tr and len(tr) >= step else None


for s, sn in ((10222, "A"), (7, "B"), (99, "C")):
    defm(f"nTrWxS{sn}", loss_at(f"wx_tr_s{s}", 400), "{:.3f}")
    defm(f"nTrMcS{sn}", loss_at(f"mce_tr_s{s}", 400), "{:.3f}")
    defm(f"nTrWxT{sn}", t_at(f"wx_tr_s{s}", 400), "{:.0f}"); defm(f"nTrMcT{sn}", t_at(f"mce_tr_s{s}", 400), "{:.0f}")
lw = [loss_at(f"wx_tr_s{s}", 400) for s in (10222, 7, 99)]; lm = [loss_at(f"mce_tr_s{s}", 400) for s in (10222, 7, 99)]
tw = [t_at(f"wx_tr_s{s}", 400) for s in (10222, 7, 99)]; tm = [t_at(f"mce_tr_s{s}", 400) for s in (10222, 7, 99)]
if all(x is not None for x in lw + lm):
    defm("nTrWxMean", st.mean(lw), "{:.3f}"); defm("nTrMcMean", st.mean(lm), "{:.3f}")
    defm("nTrWxSd", st.stdev(lw), "{:.3f}"); defm("nTrMcSd", st.stdev(lm), "{:.3f}")
    pooled = ((st.stdev(lw) ** 2 + st.stdev(lm) ** 2) / 2) ** 0.5
    defm("nTrDiffSd", abs(st.mean(lw) - st.mean(lm)) / pooled, "{:.1f}")
    defm("nTrWxTB", st.mean(tw), "{:.0f}"); defm("nTrMcTB", st.mean(tm), "{:.0f}"); defm("nTrTimeRatio", st.mean(tw) / st.mean(tm), "{:.2f}")
    defm("nTrRange", max(max(lw), max(lm)) - min(min(lw), min(lm)), "{:.3f}")
# ---------------- E7
def fitms(pattern):
    d = agg(pattern)
    return d["ms"] if d else None


for k, nm in (("wx", "wx"), ("mce", "mce"), ("mcg", "mcg")):
    pts = [(L, fitms(rf"{k}_{t}_r\d+")) for L, t in ((1, "T1"), (2, "T2"))] + [(4, fitms(rf"{k}_B4_r\d+"))]
    pts = [(L, v) for L, v in pts if v]
    for L, bn in ((1, "One"), (2, "Two")):
        defm(f"n{nm.capitalize()}Depth{bn}", dict(pts).get(L))
    if len(pts) >= 2:
        n = len(pts); sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts)
        sxx = sum(p[0] ** 2 for p in pts); sxy = sum(p[0] * p[1] for p in pts)
        a = (n * sxy - sx * sy) / (n * sxx - sx * sx); c = (sy - a * sx) / n
        defm(f"nFit{k}A", a); defm(f"nFit{k}C", c); defm(f"nFit{k}Extrap", c + a * 36, "{:.0f}")
        if k == "wx":
            fit_wx = (a, c)
        else:
            fit_wx = locals().get("fit_wx")
for k in ("mce", "mcg"):
    aw, cw = M.get("nFitwxA"), M.get("nFitwxC")
    if isinstance(aw, str) and aw != "--" and M.get(f"nFit{k}A") not in (None, "--"):
        a_w, c_w = float(aw), float(cw); a_k, c_k = float(M[f"nFit{k}A"]), float(M[f"nFit{k}C"])
        defm(f"nFit{k}Ratio", (c_w + a_w * 36) / (c_k + a_k * 36), "{:.2f}"); defm(f"nFit{k}PerLayer", a_w / a_k, "{:.2f}")
        defm(f"nFit{k}Intercept", c_k / c_w, "{:.2f}")
    else:
        defm(f"nFit{k}Ratio", None); defm(f"nFit{k}PerLayer", None); defm(f"nFit{k}Intercept", None)
# ---------------- wall-x official timers (60-step smoke log of the upstream trainer; evidence log)
tim = {"interval-time": [], "forward-compute": [], "backward-compute": [], "optimizer": [], "logging": []}
logp = os.path.join(ROOT, "results", "logs", "wallx_smoke_adamw.log")
if os.path.exists(logp):
    for line in open(logp, errors="ignore"):
        m = re.match(r"\s*(interval-time|forward-compute|backward-compute|optimizer|logging) \.+: ([\d.]+)", line)
        if m and m.group(1) in tim:
            tim[m.group(1)].append(float(m.group(2)))
    n = min(len(v) for v in tim.values())
    if n >= 10:
        med = {k: st.median(v[-40:]) for k, v in tim.items()}
        defm("nWxInterval", med["interval-time"]); defm("nWxTfwd", med["forward-compute"]); defm("nWxTbwd", med["backward-compute"])
        defm("nWxTopt", med["optimizer"]); defm("nWxTlog", med["logging"])
        s = med["forward-compute"] + med["backward-compute"] + med["optimizer"] + med["logging"]
        defm("nWxTsum", s); defm("nWxTgap", med["interval-time"] - s); defm("nWxTgapPct", 100 * (med["interval-time"] - s) / med["interval-time"], "{:.0f}")
# ---------------- parity (bench/parity.py runs, 2 fp32 batches / 4 bf16 batches)
defm("nParFpImg", "6.8e-4"); defm("nParFpHid", "7.2e-4"); defm("nParFpAct", "8.0e-5"); defm("nParFpLoss", "1.1e-5")
defm("nParFpCos", "0.999998"); defm("nParFpGrel", "1.9e-3")
defm("nParBfImg", "6.5e-3"); defm("nParBfHid", "7.0e-3"); defm("nParBfAct", "3.5e-3"); defm("nParBfLoss", "1.7e-4"); defm("nParBfCos", "0.99993")
# ---------------- E3 padding statistics (bench/pad_stats.py)
p = load("e3_padding")
if p:
    defm("nPadBfour", 100 * p["pad_fraction_B4"], "{:.2f}"); defm("nPadBeight", 100 * p["pad_fraction_B8"], "{:.2f}")
    defm("nPadBsixteen", 100 * p["pad_fraction_B16"], "{:.2f}")
    defm("nPadMixFour", 100 * p["pad_fraction_mixed_B4"], "{:.0f}"); defm("nPadMixSixteen", 100 * p["pad_fraction_mixed_B16"], "{:.0f}")
    defm("nTokMean", p["per_sample_valid_tokens"]["mean"], "{:.1f}"); defm("nTokMin", p["per_sample_valid_tokens"]["min"], "{:.0f}"); defm("nTokMax", p["per_sample_valid_tokens"]["max"], "{:.0f}")
# ---------------- E4b grad accumulation precision
g = load("e4_grad_accum_precision")
if g:
    defm("nGaKfour", g["K4"]["rel_err_bf16_accum"] / g["K4"]["rel_err_fp32_accum_of_bf16_grads"], "{:.1f}")
    defm("nGaKsixteen", g["K16"]["rel_err_bf16_accum"] / g["K16"]["rel_err_fp32_accum_of_bf16_grads"], "{:.1f}")
    defm("nGaKsixtyfour", g["K64"]["rel_err_bf16_accum"] / g["K64"]["rel_err_fp32_accum_of_bf16_grads"], "{:.0f}")
# ---------------- calibration / MFU
c = load("calibration")
if c:
    defm("nCalPeak", c["bf16_gemm_peak_tflops"], "{:.0f}")
    shp = list(c["shapes"].values())
    defm("nCalFcOne", shp[0]["tflops"], "{:.0f}"); defm("nCalFcOnePct", 100 * shp[0]["frac_of_peak"], "{:.0f}")
    defm("nCalVitFc", shp[5]["tflops"], "{:.0f}"); defm("nCalVitFcPct", 100 * shp[5]["frac_of_peak"], "{:.0f}")
    fl = c["fwd_bwd_GFLOP_B4"]
    defm("nCalFlops", fl, "{:.0f}")
    for nm, d in (("Wx", wx[4]), ("Mc", mce[4]), ("Mg", mcg[4])):
        if d:
            defm(f"nMfu{nm}", 100 * fl / (d["ms"] * 1e-3) / (c["bf16_gemm_peak_tflops"] * 1e3), "{:.1f}")
# ---------------- torch 2.14 environment: mcore's own full-iteration CUDA graph (FullCudaGraphWrapper)
S214 = "_t214"
fwx = {b: agg(rf"wx_B{b}_r\d+{S214}") for b in (1, 2, 4, 8)}
fme = {b: agg(rf"mce_B{b}_r\d+{S214}") for b in (1, 2, 4, 8)}
fmf = {b: agg(rf"mcf_B{b}_r\d+{S214}") for b in (1, 2, 4, 8)}
for b, nm in names.items():
    pair(f"nFwx{nm}", fwx[b]); pair(f"nFme{nm}", fme[b]); pair(f"nFmf{nm}", fmf[b])
    speed(f"nFspE{nm}", fwx[b], fme[b]); speed(f"nFspF{nm}", fwx[b], fmf[b]); speed(f"nFspFE{nm}", fme[b], fmf[b])
    mem(f"nFmemWx{nm}", fwx[b]); mem(f"nFmemF{nm}", fmf[b])
    if fmf[b] and wx[b] and mcg[b]:
        cap = nm[0].upper() + nm[1:]                     # macro suffix with a capital first letter (paper convention)
        defm(f"nFlaunchF{nm}", fmf[b]["launch"]); defm(f"nFkF{nm}", fmf[b]["k"], "{:.0f}")
        defm(f"nFkWx{cap}", fwx[b]["k"], "{:.0f}"); defm(f"nFkMe{cap}", fme[b]["k"], "{:.0f}")
        defm(f"nFwxShift{cap}", 100 * (fwx[b]["ms"] / wx[b]["ms"] - 1), "{:.0f}"); defm(f"nFmeShift{cap}", 100 * (fme[b]["ms"] / mce[b]["ms"] - 1), "{:.0f}")
        fmn = agg(rf"mcg_B{b}_r\d+{S214}")               # the manual graph, same env
        if fmn:
            defm(f"nFfullVsManual{cap}", 100 * (fmf[b]["ms"] / fmn["ms"] - 1), "{:.0f}"); defm(f"nFmanual{cap}", fmn["ms"])
            defm(f"nFkManual{cap}", fmn["k"], "{:.0f}"); defm(f"nFspManual{cap}", fwx[b]["ms"] / fmn["ms"], "{:.2f}")
            mem(f"nFmemManual{cap}", fmn)
fa4 = {k: agg(rf"{k}_B4a4_r\d+{S214}") for k in ("wx", "mce", "mcf")}
if all(fa4.values()):
    pair("nFwxaFour", fa4["wx"]); pair("nFmeaFour", fa4["mce"]); pair("nFmfaFour", fa4["mcf"])
    speed("nFspEaFour", fa4["wx"], fa4["mce"]); speed("nFspFaFour", fa4["wx"], fa4["mcf"]); speed("nFspFEaFour", fa4["mce"], fa4["mcf"])
    mem("nFmemWxaFour", fa4["wx"]); mem("nFmemMfaFour", fa4["mcf"])
ffo = agg(rf"mfo_B4_r\d+{S214}")
if ffo and fwx[4]:
    pair("nFfoFour", ffo); speed("nFspFoFour", fwx[4], ffo); mem("nFmemFoFour", ffo)
    if fmf[4]:
        defm("nFfoOver", 100 * (ffo["ms"] / fmf[4]["ms"] - 1), "{:.0f}")
for k, nm in (("wx", "Wx"), ("mce", "Me"), ("mcf", "Mf")):
    ls = [loss_at(f"{k}_tr_s{s}{S214}", 400) for s in (10222, 7, 99)]
    ts = [t_at(f"{k}_tr_s{s}{S214}", 400) for s in (10222, 7, 99)]
    if all(x is not None for x in ls):
        defm(f"nFtr{nm}Mean", st.mean(ls), "{:.3f}"); defm(f"nFtr{nm}Sd", st.stdev(ls), "{:.3f}"); defm(f"nFtr{nm}TB", st.mean(ts), "{:.0f}")
# ---------------- fp8 end-to-end (torch 2.10 env): mcore eager static shapes, bf16 vs fp8
for nm, base, fp, wxp in (("Bfour", r"mce_B4s_r\d+", r"mcf8_B4_r\d+", r"wx_B4_r\d+"),
                          ("FxBfour", r"mce_448_B4s_r\d+", r"mcf8_448_B4_r\d+", r"wx_448_B4_r\d+"),
                          ("FxBfourBlock", r"mce_448_B4s_r\d+", r"mcb8_448_B4_r\d+", r"wx_448_B4_r\d+"),
                          ("FxBeight", r"mce_448_B8s_r\d+", r"mcf8_448_B8_r\d+", None)):
    b, f_ = agg(base), agg(fp)
    if b and f_:
        pair(f"nFpe{nm}Base", b); pair(f"nFpe{nm}Fp", f_); speed(f"nFpe{nm}Sp", b, f_)
        mem(f"nFpe{nm}BaseMem", b); mem(f"nFpe{nm}FpMem", f_)
    if wxp and f_ and agg(wxp):
        speed(f"nFpe{nm}VsWx", agg(wxp), f_)
for nm, tag in (("TrBf", "mce_tr_s10222"), ("TrFp", "mce_tr_s10222_fp8"), ("TrFxBf", "mce448_tr_s10222"), ("TrFxFp", "mce448_tr_s10222_fp8"),
                ("TrFxBlock", "mce448_tr_s10222_fp8b")):
    d = agg(rf"{tag}.*")
    defm(f"nFpe{nm}Loss", loss_at(tag, 400), "{:.3f}")
    r_ = load(tag)
    if r_ and r_.get("train"):
        defm(f"nFpe{nm}Ms", st.median(x["step_s"] * 1e3 for x in r_["train"][20:]), "{:.0f}")
# ---------------- CUDA Graph correctness (tests/graph_check.py -> results/logs/graph_check*.out)
for _nm, _f in (("Graph", "graph_check.out"), ("GraphFull", "graph_check_full.out")):
    gp = os.path.join(ROOT, "results", "logs", _f)
    if os.path.exists(gp):
        txt = open(gp).read()
        m1 = re.search(r"loss eager=([\d.]+) graph=([\d.]+) rel=([\d.e+-]+)", txt)
        m2 = re.search(r"grad cos min=([\d.]+) mean=([\d.]+) \| rel diff max=([\d.e+-]+) mean=([\d.e+-]+)", txt)
        mt = re.search(r"torch=([\d.]+)", txt)
        if m1 and m2:
            defm(f"n{_nm}LossRel", m1.group(3)); defm(f"n{_nm}CosMin", m2.group(1), "{:.6f}")
            defm(f"n{_nm}RelMax", m2.group(3)); defm(f"n{_nm}RelMean", m2.group(4))
            m3 = re.search(r"params compared=(\d+)", txt)
            if m3:
                defm(f"n{_nm}Params", m3.group(1))
            if mt:
                defm(f"n{_nm}Torch", mt.group(1))
# ---------------- E6 same-GPU two-process emulation (gloo)
for tag, nm in (("tp2_mcore", "TpTwo"), ("tp1_mcore", "DpTwo"), ("tp2_wallx", "TpTwoWx"), ("tp1_single", "TpOne")):
    d = agg(rf"{tag}.*")
    if d:
        defm(f"n{nm}Ms", d["ms"], "{:.0f}"); defm(f"n{nm}Mem", d["mem"], "{:.2f}"); defm(f"n{nm}Sec", d["ms"] / 1000, "{:.0f}")
# controlled TP=2 vs TP=1 forward on a fixed batch (tests/tp_check.py): fp32 (unfused attention) and bf16 kernels
for nm, fn in (("Fp", "tpcheck.log"), ("Bf", "tpcheck_bf16.txt")):
    tp_ = os.path.join(ROOT, "results", "logs", fn)
    if os.path.exists(tp_):
        t_ = open(tp_).read()
        m_ = {k: re.search(k + r"\s+rel=([\d.e+-]+)", t_) for k in ("image_embeds", "hidden_p", "hidden_a")}
        ml_ = re.search(r"flow_loss\s+([\d.]+) vs ([\d.]+)", t_)
        if all(m_.values()) and ml_:
            defm(f"nTp{nm}ImgRel", m_["image_embeds"].group(1)); defm(f"nTp{nm}HidRel", m_["hidden_p"].group(1))
            defm(f"nTp{nm}ActRel", m_["hidden_a"].group(1)); defm(f"nTp{nm}LossA", ml_.group(1), "{:.4f}"); defm(f"nTp{nm}LossB", ml_.group(2), "{:.4f}")
# ---------------- E8 fp8 micro-benchmark
f8 = load("e8_fp8_micro")
if f8:
    sh = f8["shapes"].get("LM fc1 @B4x448px", {}); big = f8["shapes"].get("large square", {})
    if big.get("bf16", {}).get("tflops"):
        defm("nFpBfBig", big["bf16"]["tflops"], "{:.0f}")
    if big.get("fp8_delayed", {}).get("tflops"):
        defm("nFpDsBig", big["fp8_delayed"]["tflops"], "{:.0f}"); defm("nFpRatioBig", big["fp8_delayed"]["tflops"] / big["bf16"]["tflops"], "{:.1f}")
    if sh.get("bf16", {}).get("tflops") and sh.get("fp8_delayed", {}).get("tflops"):
        defm("nFpBfModel", sh["bf16"]["tflops"], "{:.0f}"); defm("nFpDsModel", sh["fp8_delayed"]["tflops"], "{:.0f}")
        defm("nFpRatioModel", sh["fp8_delayed"]["tflops"] / sh["bf16"]["tflops"], "{:.2f}")
        defm("nFpOutErr", sh["fp8_delayed"]["out_rel_err"], "{:.1e}"); defm("nFpWgradErr", sh["fp8_delayed"]["wgrad_rel_err"], "{:.1e}")
    blk_ok = any(s.get("fp8_block", {}).get("tflops") for s in f8["shapes"].values())
    defm("nFpBlock", "yes" if blk_ok else "no")
    defm("nFpMx", "yes" if any(s.get("mxfp8", {}).get("tflops") for s in f8["shapes"].values()) else "no")
    defm("nFpAvailable", "yes" if any(s.get("fp8_delayed", {}).get("tflops") for s in f8["shapes"].values()) else "no")

os.makedirs(os.path.join(ROOT, "paper", "tables"), exist_ok=True)
# any macro referenced by the paper sources but not produced yet -> "--" (keeps the draft compilable).  The paper
# sources are not part of the public repository, so this step is skipped when they are absent.
_paper = [os.path.join(ROOT, "paper", "main.tex")] + sorted(glob.glob(os.path.join(ROOT, "paper", "sections", "*.tex")))
if all(os.path.exists(f) for f in _paper):
    _src = "".join(open(f).read() for f in _paper)
    for _name in set(re.findall(r"\\(n[A-Z][A-Za-z]+)(?![A-Za-z])", _src)):
        M.setdefault(_name, "--")
with open(os.path.join(ROOT, "paper", "tables", "numbers.tex"), "w") as f:
    for k, v in M.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote {len(M)} macros; missing: {[k for k, v in M.items() if v == '--']}")
