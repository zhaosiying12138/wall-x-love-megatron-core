"""Padding waste of batch-max padding on the real LIBERO pipeline (no GPU compute), for several micro-batch
sizes, and the padding an emulated mixed-embodiment batch would see (1-view samples and long instructions).

usage:  python bench/pad_stats.py [--out results/e3_padding.json]
"""
import argparse
import json
import os
import random
import statistics as st
import sys
import warnings

warnings.filterwarnings("ignore")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from wall_mcore.data import build_data_bundle, load_recipe  # noqa: E402

out = {}
rcp = load_recipe(os.path.join(REPO, "configs", "libero_t4.yaml"),
                  {"data.num_workers": 4, "hyperparams.batch_size_per_gpu": 16})
loader = build_data_bundle(rcp)["bundle"].train_loader
lens = []
for i, b in enumerate(loader):
    lens.extend(b["attention_mask"].sum(1).tolist())
    if i + 1 >= 150:
        break
out["per_sample_valid_tokens"] = {"n": len(lens), "min": min(lens), "max": max(lens), "mean": st.mean(lens),
                                  "median": st.median(lens), "p05": sorted(lens)[int(0.05 * len(lens))],
                                  "p95": sorted(lens)[int(0.95 * len(lens))]}


def pad_fraction(lengths, B):
    """Padding of batching `lengths` (in order) into micro-batches of B, padded to the batch max."""
    padded = [max(lengths[i:i + B]) * B for i in range(0, len(lengths) - B + 1, B)]
    return 1 - sum(lengths[:len(padded) * B]) / sum(padded)


for B in (1, 2, 4, 8, 16, 32):
    out[f"pad_fraction_B{B}"] = pad_fraction(lens, B)
# emulated multi-embodiment mix: 1-view samples (81 tokens fewer) and long VQA-style instructions
# (+30..+120 tokens), each drawn with p=0.3
rnd = random.Random(0)
mix = []
for L in lens:
    x = L
    if rnd.random() < 0.3:
        x -= 81
    if rnd.random() < 0.3:
        x += rnd.randint(30, 120)
    mix.append(x)
for B in (4, 8, 16):
    out[f"pad_fraction_mixed_B{B}"] = pad_fraction(mix, B)

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(REPO, "results", "e3_padding.json"))
path = ap.parse_args().out
os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
json.dump(out, open(path, "w"), indent=1)
print(json.dumps(out, indent=1))
print("->", path)
