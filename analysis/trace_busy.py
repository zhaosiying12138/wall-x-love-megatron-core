"""GPU busy time from torch.profiler chrome traces: union of kernel / memcpy / memset intervals per step,
plus the gap structure (launch-bound diagnosis).  Reads results/traces/*.json (scripts/bench_traces.sh).
usage: python analysis/trace_busy.py  -> results/e1_busy.json (kept in the repository: the traces themselves are not)"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wall_mcore.harness import categorize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "e1_busy.json")


def analyse(path, n_steps):
    tr = json.load(open(path))
    evs = [e for e in tr["traceEvents"] if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
    evs.sort(key=lambda e: e["ts"])
    t0, t1 = evs[0]["ts"], max(e["ts"] + e["dur"] for e in evs)
    # union of intervals over all streams
    busy, cur_s, cur_e = 0.0, None, None
    gaps_within = []          # gaps between the end of one busy interval and the start of the next
    ints = []
    for e in evs:
        s, en = e["ts"], e["ts"] + e["dur"]
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                ints.append((cur_s, cur_e)); gaps_within.append(s - cur_e)
            cur_s, cur_e = s, en
        else:
            cur_e = max(cur_e, en)
    ints.append((cur_s, cur_e))
    busy = sum(b - a for a, b in ints)
    span = t1 - t0
    durs = sorted(e["dur"] for e in evs)
    n = len(evs)
    # step boundaries: use the CPU-side record of the largest per-step gap in GPU activity is unreliable; instead
    # cut the span into n_steps equal slices is wrong too -> report per-GPU-span numbers normalised by steps.
    gaps_sorted = sorted(gaps_within, reverse=True)
    cats = {}
    for e in evs:
        c = categorize(e.get("name", ""))
        cats[c] = cats.get(c, 0.0) + e["dur"]
    top = {}
    for e in evs:
        nm = e.get("name", "")[:90]
        top[nm] = top.get(nm, 0.0) + e["dur"]
    return {"categories_ms_per_step": {k: v / 1e3 / n_steps for k, v in cats.items()},
            "top_kernels_ms_per_step": sorted(top.items(), key=lambda kv: -kv[1])[:12],
            "n_gpu_events": n, "span_ms_per_step": span / 1e3 / n_steps, "busy_ms_per_step": busy / 1e3 / n_steps,
            "busy_frac": busy / span, "idle_ms_per_step": (span - busy) / 1e3 / n_steps,
            "n_gaps_per_step": len(gaps_within) / n_steps,
            "median_kernel_us": durs[n // 2], "mean_kernel_us": sum(durs) / n,
            "p90_kernel_us": durs[int(n * 0.9)], "n_kernels_lt_5us_frac": sum(1 for d in durs if d < 5) / n,
            "n_kernels_lt_10us_frac": sum(1 for d in durs if d < 10) / n,
            "gap_median_us": (gaps_sorted[len(gaps_sorted) // 2] if gaps_sorted else None),
            "gap_mean_us": (sum(gaps_within) / len(gaps_within)) if gaps_within else None,
            "gap_p99_us": gaps_sorted[int(len(gaps_sorted) * 0.01)] if gaps_sorted else None,
            "sum_kernel_ms_per_step": sum(e["dur"] for e in evs) / 1e3 / n_steps,
            "streams": len({(e.get("pid"), e.get("tid")) for e in evs})}


res = {}
for p in sorted(glob.glob(os.path.join(ROOT, "results", "traces", "*.json"))):
    tag = os.path.basename(p)[:-5]
    try:
        meta = json.load(open(os.path.join(ROOT, "results", f"trace_{tag}.json")))
    except FileNotFoundError:
        meta = None
    try:
        r = analyse(p, meta["args"]["prof_steps"] if meta else 4)
        res[tag] = r
        print(f"{tag:8s} span/step {r['span_ms_per_step']:6.1f} ms  busy {r['busy_ms_per_step']:6.1f} ({100*r['busy_frac']:.1f}%)  "
              f"idle {r['idle_ms_per_step']:5.1f}  gaps/step {r['n_gaps_per_step']:.0f} (median {r['gap_median_us']} us, mean {r['gap_mean_us']:.1f} us)  "
              f"kernels median {r['median_kernel_us']} us  <10us {100*r['n_kernels_lt_10us_frac']:.0f}%  streams {r['streams']}")
    except Exception as e:  # noqa: BLE001
        print(tag, "failed:", type(e).__name__, e)
json.dump(res, open(OUT, "w"), indent=1)
print("->", OUT)
