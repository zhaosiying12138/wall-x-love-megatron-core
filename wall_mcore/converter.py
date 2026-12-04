"""Load the upstream (fused) checkpoint layout into the Megatron-Core model.

upstream, per layer / expert e:   this model:
  input_layernorms.{e}          ->   {p,a}_qkv.layer_norm_weight
  qkv_proj_experts.{e} [q|k|v]  ->   {p,a}_qkv.weight   (re-laid out per kv-group [q(hpg), k, v])
  o_proj_experts.{e}            ->   {p,a}_proj.weight
  post_attention_layernorms.{e} ->   {p,a}_mlp.linear_fc1.layer_norm_weight
  moe.experts.{e}.gate_up_proj  ->   {p,a}_mlp.linear_fc1.weight   ([gate; up], same as mcore)
  moe.experts.{e}.down_proj     ->   {p,a}_mlp.linear_fc2.weight
ViT block: qkv [q|k|v] -> per-head [q_h, k_h, v_h]; MLP zero-padded to a multiple of 128
(exactly what the upstream Qwen2_5_VLMLP._load_from_state_dict does).
"""
from __future__ import annotations

import json
from typing import Dict

import torch
from safetensors import safe_open


def qkv_gqa_to_mcore(w: torch.Tensor, n_heads: int, n_kv: int, hd: int) -> torch.Tensor:
    """[h*hd | kv*hd | kv*hd, ...] -> per kv-group [q(hpg*hd), k(hd), v(hd)]."""
    d = w.shape[1:]  # trailing dims (d_in for weight, () for bias)
    w2 = w.reshape(-1, *d) if w.dim() > 1 else w
    hq, hkv = n_heads * hd, n_kv * hd
    q, k, v = w2[:hq], w2[hq:hq + hkv], w2[hq + hkv:]
    hpg = n_heads // n_kv
    q = q.reshape(n_kv, hpg * hd, *d)
    k = k.reshape(n_kv, hd, *d)
    v = v.reshape(n_kv, hd, *d)
    return torch.cat([torch.cat([q[g], k[g], v[g]], dim=0) for g in range(n_kv)], dim=0)


def qkv_mha_to_mcore(w: torch.Tensor, n_heads: int, hd: int) -> torch.Tensor:
    """[h*hd | h*hd | h*hd, ...] -> per head [q_h, k_h, v_h]."""
    d = w.shape[1:]
    n = n_heads * hd
    q, k, v = w[:n].reshape(n_heads, hd, *d), w[n:2 * n].reshape(n_heads, hd, *d), w[2 * n:].reshape(n_heads, hd, *d)
    return torch.stack([torch.cat([q[h], k[h], v[h]], dim=0) for h in range(n_heads)], dim=0).reshape(-1, *d)


def pad_mlp(gate_up_w, gate_up_b, down_w, down_b, ffn: int, align: int = 128):
    pad = (ffn + align - 1) // align * align - ffn
    if pad == 0:
        return gate_up_w, gate_up_b, down_w, down_b
    z = lambda t, *s: torch.zeros(*s, dtype=t.dtype)  # noqa: E731
    g, u = gate_up_w[:ffn], gate_up_w[ffn:]
    gate_up_w = torch.cat([torch.cat([g, z(g, pad, g.shape[1])], 0), torch.cat([u, z(u, pad, u.shape[1])], 0)], 0)
    if gate_up_b is not None:
        gb, ub = gate_up_b[:ffn], gate_up_b[ffn:]
        gate_up_b = torch.cat([gb, z(gb, pad), ub, z(ub, pad)])
    down_w = torch.cat([down_w, z(down_w, down_w.shape[0], pad)], dim=1)
    return gate_up_w, gate_up_b, down_w, down_b


def _shard(t: torch.Tensor, shape, tp_rank: int, tp_size: int, mode: str, stride: int = 1) -> torch.Tensor:
    """Slice a full tensor to what one TP rank holds in the mcore layer (identity when tp == 1)."""
    if mode == "rep":                                # replicated parameters (the conv patch table is stored as a 2-D matrix)
        return t
    if mode == "vocab":
        if t.ndim != 2:                              # replicated 1-D norms / biases and the conv patch table
            return t
        n = shape[0] * tp_size
        if t.shape[0] != n:                          # checkpoint table larger than the tokenizer vocab: the upstream
            t = t[:n]                                # resize_token_embeddings(len(tokenizer)) keeps the first rows
        return t[shape[0] * tp_rank: shape[0] * (tp_rank + 1)]
    if tuple(t.shape) == tuple(shape):
        return t
    if mode == "col":   # rows; with stride>1 the row dim is [stride chunks] each split across tp
        n = t.shape[0] // stride
        parts = []
        for c in range(stride):
            chunk = t[c * n:(c + 1) * n]
            parts.append(chunk[chunk.shape[0] // tp_size * tp_rank: chunk.shape[0] // tp_size * (tp_rank + 1)])
        return torch.cat(parts, dim=0)
    if mode == "row":   # columns
        return t[:, shape[1] * tp_rank: shape[1] * (tp_rank + 1)]
    raise ValueError(mode)


def load_checkpoint(model, ckpt_dir: str, tp_rank: int = 0, tp_size: int = 1, verbose: bool = True) -> Dict:
    """Copy a depth-truncated checkpoint (scripts/prepare_checkpoint.py) into `model`, sliced to what TP rank
    `tp_rank` holds.  Returns {"loaded": n, "missing": [names absent from the checkpoint], "uninitialised": [...]}."""
    with open(f"{ckpt_dir}/truncation_meta.json") as f:
        meta = json.load(f)
    n_lm, n_vit = len(meta["lm_layers"]), len(meta["vit_layers"])
    src = {}
    with safe_open(f"{ckpt_dir}/model.safetensors", "pt", device="cpu") as f:
        for k in f.keys():
            src[k] = f.get_tensor(k)
    params = dict(model.named_parameters())
    H, A = params["layers.0.p_qkv.weight"].shape[1], params["layers.0.a_qkv.weight"].shape[1]
    heads, kv, hd = 16, 2, 128                         # attention layout of this model family
    vcfg = model.visual.cfg
    vh = vcfg.hidden_size
    stats = {"loaded": 0, "missing": []}

    def put(name, tensor, mode="col", stride=1):
        p = params.get(name)
        if p is None:
            stats["missing"].append(name); return
        t = _shard(tensor, tuple(p.shape), tp_rank, tp_size, mode, stride).to(p.dtype)
        assert tuple(t.shape) == tuple(p.shape), f"{name}: {tuple(t.shape)} vs {tuple(p.shape)}"
        with torch.no_grad():
            p.copy_(t.to(p.device))
        stats["loaded"] += 1

    for e, s in ((0, "p"), (1, "a")):
        for i in range(n_lm):
            L = f"model.layers.{i}."
            put(f"layers.{i}.{s}_qkv.layer_norm_weight", src[L + f"input_layernorms.{e}.weight"], "vocab")
            put(f"layers.{i}.{s}_qkv.weight", qkv_gqa_to_mcore(src[L + f"self_attn.qkv_proj_experts.{e}.weight"], heads, kv, hd), "col")
            put(f"layers.{i}.{s}_qkv.bias", qkv_gqa_to_mcore(src[L + f"self_attn.qkv_proj_experts.{e}.bias"], heads, kv, hd), "col")
            put(f"layers.{i}.{s}_proj.weight", src[L + f"self_attn.o_proj_experts.{e}.weight"], "row")
            put(f"layers.{i}.{s}_mlp.linear_fc1.layer_norm_weight", src[L + f"post_attention_layernorms.{e}.weight"], "vocab")
            put(f"layers.{i}.{s}_mlp.linear_fc1.weight", src[L + f"moe.experts.{e}.gate_up_proj.weight"], "col", stride=2)
            put(f"layers.{i}.{s}_mlp.linear_fc2.weight", src[L + f"moe.experts.{e}.down_proj.weight"], "row")
        put("p_norm.weight" if e == 0 else "a_norm.weight", src[f"model.norms.{e}.weight"], "vocab")
    put("embed.weight", src["model.embed_tokens.weight"], "vocab")
    vocab_tok = getattr(model, "vocab", None)                  # tp>1 pads the table to a multiple of 128
    ew = params["embed.weight"]
    if vocab_tok is not None and tp_rank * ew.shape[0] + ew.shape[0] > vocab_tok:
        with torch.no_grad():                                  # padding rows are never addressed: keep them at 0
            ew[max(vocab_tok - tp_rank * ew.shape[0], 0):].zero_()
    for j in range(n_vit):
        V = f"visual.blocks.{j}."
        put(f"visual.blocks.{j}.qkv.layer_norm_weight", src[V + "norm1.weight"], "vocab")
        put(f"visual.blocks.{j}.qkv.weight", qkv_mha_to_mcore(src[V + "attn.qkv.weight"], 16, vh // 16), "col")
        put(f"visual.blocks.{j}.qkv.bias", qkv_mha_to_mcore(src[V + "attn.qkv.bias"], 16, vh // 16), "col")
        put(f"visual.blocks.{j}.proj.weight", src[V + "attn.proj.weight"], "row")
        put(f"visual.blocks.{j}.proj.bias", src[V + "attn.proj.bias"], "vocab")
        gw, gb, dw, db = pad_mlp(src[V + "mlp.gate_up_proj.weight"], src[V + "mlp.gate_up_proj.bias"],
                                 src[V + "mlp.down_proj.weight"], src[V + "mlp.down_proj.bias"],
                                 (src[V + "mlp.gate_up_proj.weight"].shape[0]) // 2)
        put(f"visual.blocks.{j}.mlp.linear_fc1.layer_norm_weight", src[V + "norm2.weight"], "vocab")
        put(f"visual.blocks.{j}.mlp.linear_fc1.weight", gw, "col", stride=2)
        put(f"visual.blocks.{j}.mlp.linear_fc1.bias", gb, "col", stride=2)
        put(f"visual.blocks.{j}.mlp.linear_fc2.weight", dw, "row")
        put(f"visual.blocks.{j}.mlp.linear_fc2.bias", db, "vocab")
    put("visual.ln_q.weight", src["visual.merger.ln_q.weight"], "vocab")
    put("visual.merger_fc1.weight", src["visual.merger.mlp.0.weight"], "col")
    put("visual.merger_fc1.bias", src["visual.merger.mlp.0.bias"], "col")
    put("visual.merger_fc2.weight", src["visual.merger.mlp.2.weight"], "col")
    put("visual.merger_fc2.bias", src["visual.merger.mlp.2.bias"], "col")
    pw = src["visual.patch_embed.proj.weight"]
    put("visual.patch_w", pw.reshape(pw.shape[0], -1), "rep")
    for n in ("w1", "w2", "w3", "action_proj_back", "propri_proj"):
        k = f"action_preprocessor.{n}.weight"
        if k in src:
            put(k, src[k], "col")
    loaded = {n for n in params if n not in stats["missing"]}
    stats["uninitialised"] = [n for n in params if n not in loaded]
    if verbose:
        print(f"[load_checkpoint] loaded {stats['loaded']} tensors; uninitialised: {stats['uninitialised']}")
    return stats
