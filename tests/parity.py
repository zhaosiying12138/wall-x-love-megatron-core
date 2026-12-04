"""Numerical parity with the upstream reference implementation on real LIBERO batches.

The reference is the upstream model as a plain nn.Module -- built without its distributed trainer and loaded
by the loader its trainer uses (checkpoint_io.load_weights) -- under the dtype policy of this port: bf16
compute with fp32 norms and an fp32 action head (default), or fp32 everywhere.  The flow-matching noise is
drawn from the default CUDA generator inside the action processor, so the processor is re-seeded right before
it samples, on BOTH sides (everything before that call shifts the random stream).

Compared: image embeddings, final hidden states (prefix and action streams), flow loss and, with --grad, the
gradient of every parameter that has the same layout on both sides (cosine similarity and relative error).

usage:  python tests/parity.py --dtype bf16 --grad [--n 1]
                                            [--attn auto|flash|fused|unfused] [--reference-attn auto|sdpa|fa2]
"""
import argparse
import copy
import json
import sys

import torch

from common import CKPT, Checks, cosine, rel_err, take_batches, test_bundle  # noqa: E402  (same directory)
from wall_mcore.data import pack_batch, token_ids  # noqa: E402
from wall_mcore.initialize import initialize_distributed  # noqa: E402
from wall_mcore.model import McoreOpts  # noqa: E402
from wall_mcore.training import load_model  # noqa: E402

LIMITS = {  # dtype: (max relative error of image embeddings / hidden states, max relative loss error, min gradient cosine)
    "fp32": (2e-3, 1e-4, 0.99999),        # measured on the reference setup: 6.8e-4 / 2.4e-5 / 0.999999
    "bf16": (2e-2, 2e-3, 0.9995),         # measured: 6.9e-3 / 1.3e-4 / 0.99993
}
# "fp32" is fp32 tensors with TransformerEngine GEMMs, whose fp32 path is TF32-class on this GPU: that is
# where the ~1e-3-level differences of the fp32 run come from.

ap = argparse.ArgumentParser()
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
ap.add_argument("--grad", action="store_true")
ap.add_argument("--n", type=int, default=1, help="number of real batches")
ap.add_argument("--attn", default=None, choices=[None, "auto", "flash", "fused", "unfused"],
                help="attention backend of the port (default: auto for bf16, unfused for fp32)")
ap.add_argument("--no-bias-fusion", action="store_true", help="disable TE bias+activation fusion")
ap.add_argument("--mrope-fp32", action="store_true", help="do not round cos/sin to bf16")
ap.add_argument("--reference-attn", default="auto", choices=["auto", "sdpa", "fa2"],
                help="attention implementation of the reference (fp32 has no flash-attn kernels -> sdpa)")
args = ap.parse_args()
DT = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
bf16 = args.dtype == "bf16"
c = Checks(f"parity[{args.dtype}{', grad' if args.grad else ''}]")

initialize_distributed(0)
d = test_bundle()
processor, norm_a, norm_p = d["processor"], d["normalizer_action"], d["normalizer_propri"]
tok = token_ids(processor.tokenizer)
VOCAB = len(processor.tokenizer)
batches = take_batches(d, args.n)
print(f"dtype={args.dtype} vocab={VOCAB} batches={len(batches)}")

# ---------------- reference: the upstream model, no trainer ----------------
from wall_x.model.qact.qwen2_5.modeling_qwen2_5_vl_act import Qwen2_5_VLMoEForAction  # noqa: E402
from wall_x.model.qact.qwen2_5.modeling_qwen2_5_vl import Qwen2RMSNorm  # noqa: E402
from wall_x.model.core.action.processor import ActionProcessor  # noqa: E402

_CUR = {"bi": 0}
_AP_FWD = ActionProcessor.forward


def _seeded_ap_forward(self, *a, **k):
    torch.manual_seed(100 + _CUR["bi"])
    return _AP_FWD(self, *a, **k)


ActionProcessor.forward = _seeded_ap_forward

from wall_x.trainer.fsdp_trainer.checkpoint_io import load_weights as load_weights_ckpt  # noqa: E402

ref_cfg = d["model_config"]
if args.dtype == "fp32" or args.reference_attn == "sdpa":        # flash-attn has no fp32 kernels
    ref_cfg._attn_implementation = "sdpa"
    ref_cfg.vision_config._attn_implementation = "sdpa"
ref = Qwen2_5_VLMoEForAction(ref_cfg, processor, tokenizer_mixin=None, use_selective_recompute=False)
# the loader the upstream trainer actually uses (the public adapter path renames the already-fused
# o_proj_experts keys and silently leaves both output projections at random init)
load_weights_ckpt(model=ref, resume_config={"ckpt": str(CKPT / "model.safetensors")}, model_class=Qwen2_5_VLMoEForAction)
ref.set_normalizer(copy.deepcopy(norm_a), copy.deepcopy(norm_p))
ref.resize_token_embeddings(VOCAB)                               # the upstream trainer resizes to the tokenizer vocab
if args.dtype == "fp32":
    torch.backends.cudnn.allow_tf32 = False                      # the fp32 SDPA path would otherwise use TF32
ref = ref.cuda()
if bf16:                                                         # bf16 compute; norms and action head fp32
    ref = ref.to(torch.bfloat16)
    for m in ref.modules():
        if isinstance(m, Qwen2RMSNorm):
            m.float()
    ref.action_preprocessor.float()
ref.train()
store = {}
ref.visual.register_forward_hook(lambda m, i, o: store.__setitem__("img", o.detach()))
ref.model.register_forward_hook(lambda m, i, o: store.__setitem__("hid", o[0].detach()))
print("reference attention:", ref_cfg._attn_implementation, "| vision:", ref_cfg.vision_config._attn_implementation,
      "| params %.1fM" % (sum(p.numel() for p in ref.parameters()) / 1e6))


def to_dev(x, dev):
    """The collated batch is a UserDict: move its tensors (the upstream helper skips such objects)."""
    if hasattr(x, "items"):
        return {k: to_dev(v, dev) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_dev(v, dev) for v in x)
    return x.to(dev) if torch.is_tensor(x) else x


# ---------------- this port ----------------
with open(CKPT / "truncation_meta.json") as f:
    meta = json.load(f)
opts = McoreOpts(lm_layers=len(meta["lm_layers"]), vit_layers=len(meta["vit_layers"]),
                 vit_fullatt=tuple(meta["fullatt_block_indexes"]), params_dtype=DT,
                 attention_backend=args.attn or ("auto" if bf16 else "unfused"),
                 bias_activation_fusion=bf16 and not args.no_bias_fusion, mrope_bf16=not args.mrope_fp32)
mc, stats = load_model(d["model_config"], opts, VOCAB, tok, str(CKPT))
mc.train()
c.true("checkpoint fully loaded", stats["loaded"] > 0 and not stats["missing"] and not stats["uninitialised"],
       f"{stats['loaded']} tensors, uninitialised {stats['uninitialised']}")
L = opts.lm_layers
LAST_PREFIX = [(f"model.layers.{L - 1}.moe.experts.0.down_proj.weight", f"layers.{L - 1}.p_mlp.linear_fc2.weight"),
               (f"model.layers.{L - 1}.self_attn.o_proj_experts.0.weight", f"layers.{L - 1}.p_proj.weight")]
NAME_MAP = [  # (reference, port) parameters with the same layout
    ("model.embed_tokens.weight", "embed.weight"),
    ("visual.patch_embed.proj.weight", "visual.patch_w"),
    ("visual.merger.mlp.0.weight", "visual.merger_fc1.weight"),
    ("visual.merger.mlp.2.weight", "visual.merger_fc2.weight"),
    ("action_preprocessor.w1.weight", "action_preprocessor.w1.weight"),
    ("action_preprocessor.action_proj_back.weight", "action_preprocessor.action_proj_back.weight"),
] + [(f"model.layers.{i}.moe.experts.{e}.down_proj.weight", f"layers.{i}.{'p' if e == 0 else 'a'}_mlp.linear_fc2.weight")
     for i in range(L) for e in (0, 1) if (i, e) != (L - 1, 0)] + [
    (f"model.layers.{i}.self_attn.o_proj_experts.{e}.weight", f"layers.{i}.{'p' if e == 0 else 'a'}_proj.weight")
    for i in range(L) for e in (0, 1) if (i, e) != (L - 1, 0)]
# not compared: the prefix expert of the LAST layer.  Its output only feeds the optional CE term, and LIBERO
# batches carry no labels, so by construction it gets no gradient in the port (checked below).
lim_hidden, lim_loss, lim_cos = LIMITS[args.dtype]

for bi, batch in enumerate(batches):
    _CUR["bi"] = bi
    bd = to_dev(batch, torch.device("cuda"))
    torch.manual_seed(100 + bi)
    out_ref = ref(**bd, mode="train")
    if args.grad:
        out_ref.loss.backward()
    g_ref = {n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None} if args.grad else {}
    hid, img_ref, loss_ref = store["hid"], store["img"], out_ref.loss.detach()
    ref.zero_grad(set_to_none=True)

    pb = pack_batch(batch, tok)
    pb["return_hidden"] = True
    torch.manual_seed(100 + bi)
    out_mc = mc(pb)
    if args.grad:
        out_mc["loss"].backward()
    g_mc = {n: p.grad.detach().clone() for n, p in mc.named_parameters() if p.grad is not None} if args.grad else {}
    mc.zero_grad(set_to_none=True)

    hid = hid.reshape(-1, hid.shape[-1])
    r = {"image_embeds": rel_err(out_mc["image_embeds"], img_ref),
         "hidden_prefix": rel_err(out_mc["hidden_p"], hid[pb["idx_p"]]),
         "hidden_action": rel_err(out_mc["hidden_a"], hid[pb["idx_a"]][:, :1024])}
    loss_mc, l_ref = float(out_mc["flow_loss"]), float(loss_ref)
    r["loss"] = (abs(loss_mc - l_ref) / (abs(l_ref) + 1e-12), abs(loss_mc - l_ref))
    print(f"batch {bi}: loss reference={l_ref:.6f} port={loss_mc:.6f} | " +
          " | ".join(f"{k}: rel={v[0]:.2e} max={v[1]:.2e}" for k, v in r.items()))
    for k in ("image_embeds", "hidden_prefix", "hidden_action"):
        c.le(f"batch {bi} {k} rel err", r[k][0], lim_hidden)
    c.le(f"batch {bi} flow loss rel err", r["loss"][0], lim_loss)
    if args.grad:
        if batch.get("labels") is None:                               # no CE term: the last prefix layer is unused
            c.true(f"batch {bi} last prefix layer unused without labels",
                   all(b not in g_mc for _, b in LAST_PREFIX)
                   and all(float(g_ref[a].abs().max()) == 0.0 for a, _ in LAST_PREFIX if a in g_ref),
                   "no gradient in the port, zero gradient in the reference")
        rows = []
        for a, b in NAME_MAP:
            if a in g_ref and b in g_mc:
                ga, gb = g_ref[a].float().reshape(g_mc[b].shape), g_mc[b].float()      # patch table: 5-D there, 2-D here
                rows.append((a, cosine(ga, gb), float((ga - gb).norm() / (gb.norm() + 1e-12))))
        missing = [f"{a} (reference grad: {a in g_ref}, port grad: {b in g_mc})" for a, b in NAME_MAP
                   if a not in g_ref or b not in g_mc]
        c.true(f"batch {bi} gradients compared", not missing, f"{len(rows)} parameters" + (f"; missing: {missing}" if missing else ""))
        cos_min = min(x[1] for x in rows)
        c.ge(f"batch {bi} grad cosine (min over {len(rows)} parameters)", cos_min, lim_cos)
        for n, cs, rr in sorted(rows, key=lambda x: x[1])[:5]:
            print(f"   {n.replace('model.layers.', 'L'):55s} cos={cs:.5f} rel={rr:.2e}")
sys.exit(c.report())
