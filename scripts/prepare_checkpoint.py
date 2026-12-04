"""Build depth-truncated wall-oss-0.5 checkpoints (the proxy models of the paper) from the released checkpoint.

Widths are untouched, only the depth is reduced:
  * LM   : keep layers --lm_layers (default 0,1,2,3), re-indexed to 0..L-1
  * ViT  : keep blocks --vit_layers (default 0,1,2,7), so the reduced vision tower keeps the
           "windowed blocks + one global-attention block" structure (block 7 is re-indexed and listed as a
           fullatt block)
  * embeddings, final norms, merger, patch embedding, action processor: kept in full
  * action_preprocessor.propri_proj.weight: absent from the release (the model was pretrained with the
           state-string representation), so a seeded N(0, 0.02) matrix is added (--propri-seed)

Output: <out>/model.safetensors, config.json, truncation_meta.json and copies of the tokenizer / processor
files.  Layout = the upstream (fused) checkpoint layout, sliced.

    python scripts/prepare_checkpoint.py --src /path/to/wall-oss-0.5                  # weights/wall-oss-0.5-T4
    python scripts/prepare_checkpoint.py --src /path/to/wall-oss-0.5 --variant T2     # weights/wall-oss-0.5-T2
    python scripts/prepare_checkpoint.py --src /path/to/wall-oss-0.5 --variant all
"""
import argparse
import json
import re
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[1]
VARIANTS = {"T4": ("0,1,2,3", "0,1,2,7"), "T2": ("0,1", "0,7"), "T1": ("0", "0")}      # (LM layers, ViT blocks)
GLOBAL_ATTENTION_BLOCKS = {7, 15, 23, 31}                                             # of the released 32-block vision tower
KEEP_TOP = ("action_preprocessor.action_proj_back.weight", "action_preprocessor.w1.weight",
            "action_preprocessor.w2.weight", "action_preprocessor.w3.weight")
KEEP_PREFIXES = ("visual.merger.",)
KEEP_EXACT = ("model.embed_tokens.weight", "model.norms.0.weight", "model.norms.1.weight",
              "visual.patch_embed.proj.weight")
COPY_FILES = ("config.yml", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json")


def truncate(src: Path, out: Path, lm_layers, vit_layers, propri_seed: int, attn_impl: str) -> dict:
    lm_map = {s: d for d, s in enumerate(lm_layers)}
    vit_map = {s: d for d, s in enumerate(vit_layers)}
    fullatt = sorted(vit_map[b] for b in vit_layers if b in GLOBAL_ATTENTION_BLOCKS)
    out.mkdir(parents=True, exist_ok=True)
    new_sd, report = {}, {"lm": {}, "vit": {}, "top": []}
    with safe_open(str(src / "model.safetensors"), "pt", device="cpu") as f:
        for key in f.keys():
            dst = None
            m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", key)
            v = re.fullmatch(r"visual\.blocks\.(\d+)\.(.+)", key)
            if m:
                if int(m.group(1)) in lm_map:
                    dst = f"model.layers.{lm_map[int(m.group(1))]}.{m.group(2)}"
                    report["lm"][m.group(1)] = report["lm"].get(m.group(1), 0) + 1
            elif v:
                if int(v.group(1)) in vit_map:
                    dst = f"visual.blocks.{vit_map[int(v.group(1))]}.{v.group(2)}"
                    report["vit"][v.group(1)] = report["vit"].get(v.group(1), 0) + 1
            elif key in KEEP_TOP or key in KEEP_EXACT or key.startswith(KEEP_PREFIXES):
                dst = key
                report["top"].append(key)
            if dst is not None:
                new_sd[dst] = f.get_tensor(key)
    if "action_preprocessor.propri_proj.weight" not in new_sd:
        import torch
        g = torch.Generator().manual_seed(propri_seed)
        in_dim = new_sd["action_preprocessor.w1.weight"].shape[1]                 # 2 x 26: [position, mask] per DOF
        out_dim = new_sd["action_preprocessor.w2.weight"].shape[1]                # 2048: written into the LM embedding
        new_sd["action_preprocessor.propri_proj.weight"] = torch.empty(out_dim, in_dim).normal_(0.0, 0.02, generator=g)
        report["propri_proj"] = f"seeded N(0, 0.02), seed {propri_seed}"
    save_file(new_sd, str(out / "model.safetensors"), metadata={"format": "pt"})

    cfg = json.loads((src / "config.json").read_text())
    cfg["num_hidden_layers"] = len(lm_layers)
    cfg["vision_config"]["depth"] = len(vit_layers)
    cfg["vision_config"]["fullatt_block_indexes"] = fullatt
    cfg["_attn_implementation"] = attn_impl
    cfg["vision_config"]["_attn_implementation"] = attn_impl
    cfg["vocab_size"] = int(new_sd["model.embed_tokens.weight"].shape[0])
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for fn in COPY_FILES:
        shutil.copy2(src / fn, out / fn)
    meta = {"source": str(src), "lm_layers": lm_layers, "vit_layers": vit_layers, "fullatt_block_indexes": fullatt,
            "num_tensors": len(new_sd), "num_params": sum(t.numel() for t in new_sd.values()), "report": report}
    (out / "truncation_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="the released wall-oss-0.5 checkpoint directory")
    ap.add_argument("--out", default=None, help="output directory (default weights/wall-oss-0.5-<variant> in the repository)")
    ap.add_argument("--variant", default="T4", choices=[*VARIANTS, "all"])
    ap.add_argument("--lm_layers", default=None, help="custom LM layers to keep (overrides --variant)")
    ap.add_argument("--vit_layers", default=None, help="custom ViT blocks to keep (overrides --variant)")
    ap.add_argument("--propri-seed", type=int, default=10222)
    ap.add_argument("--attn_impl", default="flash_attention_2")
    args = ap.parse_args()
    src = Path(args.src)
    jobs = list(VARIANTS) if args.variant == "all" else [args.variant]
    for v in jobs:
        lm = args.lm_layers or VARIANTS[v][0]
        vit = args.vit_layers or VARIANTS[v][1]
        out = Path(args.out) if (args.out and args.variant != "all") else REPO / "weights" / f"wall-oss-0.5-{v}"
        meta = truncate(src, out, [int(x) for x in lm.split(",")], [int(x) for x in vit.split(",")], args.propri_seed,
                        args.attn_impl)
        print(json.dumps({k: val for k, val in meta.items() if k != "report"}, indent=1))
        print(f"-> {out}  LM tensors kept per source layer: {meta['report']['lm']} | ViT: {meta['report']['vit']}")


if __name__ == "__main__":
    main()
