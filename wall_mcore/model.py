"""wall-oss-0.5 (depth-truncated) on Megatron-Core primitives, plus `model_provider()`, the hook Megatron-LM's
training loop calls to build a model.

Semantics mirror the upstream implementation, wall-x @ 7b0ca33 (`wall_x/model/qact/qwen2_5/*`,
`wall_x/model/core/*`):

* ViT   – Qwen2.5-VL-style patch embedding (F.linear over flattened 3x2x14x14 patches), windowed
          bidirectional attention with 2-D RoPE, RMSNorm(eps=1e-6), gated MLP with bias whose FFN
          width is zero-padded to a multiple of 128, and the 2x2 patch merger.
* LM    – Mixture-of-Transformers: expert 0 ("VL", width 2048) owns the prefix tokens, expert 1
          ("action", width 1024) owns the trailing flow-action tokens.  Per layer there is ONE
          joint causal attention over the packed sequence; Q/K/V and output projections are
          per expert, norms are per expert.  This is exactly the upstream `JointQwen2VLFlashAttention`
          with `causal_action_attention_mask=True`, laid out as THD (`padding_causal`).
* RoPE  – M-RoPE with section [16, 24, 24] (LM) and 2-D RoPE section [0, 20, 20] (ViT), both via
          Megatron-Core's `MultimodalRotaryEmbedding`.
* Head  – flow-matching head/loss reuses the upstream `ActionProcessor` verbatim (fp32).

Every heavy op goes through Megatron-Core building blocks (TE-backed): `TELayerNormColumnParallelLinear`,
`TERowParallelLinear`, `TEDotProductAttention`, mcore `MLP`, `VocabParallelEmbedding`,
`vocab_parallel_cross_entropy`.  The forward is free of host syncs and data-dependent control flow,
so the whole step is CUDA-graph capturable.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_ckpt

from megatron.core.transformer.module import MegatronModule
from megatron.core.extensions.transformer_engine import (
    TEDotProductAttention,
    TELayerNormColumnParallelLinear,
    TERowParallelLinear,
    TENorm,
)
from megatron.core.models.common.embeddings.rotary_pos_embedding import MultimodalRotaryEmbedding
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.cross_entropy import vocab_parallel_cross_entropy
from megatron.core.tensor_parallel.layers import VocabParallelEmbedding
from megatron.core.transformer.enums import AttnBackend, AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import init_method_normal, scaled_init_method_normal

from wall_x.model.core.action.processor import ActionProcessor


# --------------------------------------------------------------------------------------
# options / configs
# --------------------------------------------------------------------------------------
@dataclass
class McoreOpts:
    """Runtime switches of the model (everything that is not a width taken from the upstream config)."""
    lm_layers: int = 4
    vit_layers: int = 4                 # depth of the truncated vision tower
    vit_fullatt: tuple = (3,)           # which (truncated) block indices use global attention
    params_dtype: torch.dtype = torch.bfloat16
    action_fp32: bool = True            # the upstream keeps action_preprocessor in fp32
    tp_size: int = 1
    sequence_parallel: bool = False
    recompute_granularity: Optional[str] = None   # None | 'selective' | 'full'
    recompute_modules: Optional[tuple] = None     # subset of {'core_attn','mlp'}
    attention_backend: str = "auto"     # auto | flash | fused | unfused
    bias_activation_fusion: bool = True
    mrope_bf16: bool = True             # the upstream rounds cos/sin to bf16 before applying RoPE
    fp8: bool = False                   # TransformerEngine fp8 GEMMs for the prefix-stream and ViT linears
    fp8_recipe: str = "delayed"         # delayed (DelayedScaling) | block (Float8BlockScaling)
    nvfp4: bool = False                 # TransformerEngine NVFP4BlockScaling (SR + 2D 16x16) for prefix & ViT linears
    hif4: bool = False                  # SM120 HiFloat4 (HiF4) native PTX Tensor Core training
    hif4_recipe: str = "all_mot_vit"    # coarse-grained HiF4 recipe preset


def _fp8_ctx(o: McoreOpts):
    """Low-precision TE autocast (NVFP4 or FP8) around TE linear layers only (attention, the action expert,
    the merger, the action head and the fp32 action preprocessor stay in their own precision).
    FP8 requires token counts that are multiples of 16; NVFP4 on SM120 requires token counts that are multiples
    of 32 (cuBLASLt wgrad_gemm rule), enforced by Trainer's static-shape Tp_bud % 32 == 0 budget."""
    if o.nvfp4:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import NVFP4BlockScaling
        recipe = NVFP4BlockScaling(
            disable_rht=True,
            disable_stochastic_rounding=False,
            disable_2d_quantization=False,
        )
        return te.autocast(enabled=True, recipe=recipe)
    if not o.fp8:
        return contextlib.nullcontext()
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import DelayedScaling, Float8BlockScaling
    recipe = Float8BlockScaling() if o.fp8_recipe == "block" else DelayedScaling()
    return te.fp8_autocast(enabled=True, fp8_recipe=recipe)


def make_cfg(hidden: int, heads: int, kv_heads: int, head_dim: int, ffn: int, n_layers: int, *,
             mlp_bias: bool, o: McoreOpts, mrope_section=None) -> TransformerConfig:
    """A TransformerConfig for one stream width.  Only Megatron-Core / TE kernels are used, so the
    GPT-specific fields are irrelevant; the precision / fusion / parallel fields are not."""
    return TransformerConfig(
        num_layers=max(n_layers, 1), hidden_size=hidden, num_attention_heads=heads,
        num_query_groups=kv_heads, kv_channels=head_dim, ffn_hidden_size=ffn,
        gated_linear_unit=True, activation_func=F.silu, add_bias_linear=mlp_bias, add_qkv_bias=True,
        normalization="RMSNorm", layernorm_epsilon=1e-6, hidden_dropout=0.0, attention_dropout=0.0,
        bf16=(o.params_dtype == torch.bfloat16), fp16=(o.params_dtype == torch.float16),
        params_dtype=o.params_dtype, pipeline_dtype=o.params_dtype,
        bias_activation_fusion=o.bias_activation_fusion, variable_seq_lengths=True,
        attention_backend=AttnBackend[o.attention_backend], transformer_impl="transformer_engine",
        sequence_parallel=o.sequence_parallel, tensor_model_parallel_size=o.tp_size,
        recompute_granularity=o.recompute_granularity,
        recompute_method="uniform" if o.recompute_granularity == "full" else None,   # mcore requires it for 'full'
        recompute_num_layers=1 if o.recompute_granularity == "full" else None,
        recompute_modules=list(o.recompute_modules) if o.recompute_modules else None,
        mrope_section=mrope_section, rotary_interleaved=False, apply_rope_fusion=False,
        masked_softmax_fusion=False, persist_layer_norm=False, gradient_accumulation_fusion=False,
        init_method=init_method_normal(0.02),
        output_layer_init_method=scaled_init_method_normal(0.02, max(n_layers, 1)),
    )


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def split_qkv_gqa(x: torch.Tensor, n_groups_local: int, heads_per_group: int, hd: int):
    """mcore fused-QKV layout: per kv-group [q(hpg heads), k, v].  x: [T, b, ng*(hpg+2)*hd]."""
    tb = x.shape[:2]
    x = x.view(*tb, n_groups_local, heads_per_group + 2, hd)
    q = x[..., :heads_per_group, :].reshape(*tb, n_groups_local * heads_per_group, hd)
    return q, x[..., heads_per_group, :], x[..., heads_per_group + 1, :]


def split_qkv_mha(x: torch.Tensor, heads_local: int, hd: int):
    """ViT fused-QKV layout: per head [q_h, k_h, v_h].  x: [T, b, heads_local*3*hd]."""
    tb = x.shape[:2]
    x = x.view(*tb, heads_local, 3, hd)
    return x[..., 0, :], x[..., 1, :], x[..., 2, :]


def _rotate_half(x):
    return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)


def apply_rope(t: torch.Tensor, emb: torch.Tensor, bf16_cos: bool) -> torch.Tensor:
    """NeoX-style rotation.  t: [T, 1, h, d]; emb: [T, 1, 1, d] angles (one row per token).
    Mirrors the upstream: cos/sin rounded to bf16, math in fp32, result cast back."""
    cos, sin = emb.cos(), emb.sin()
    if bf16_cos:
        cos, sin = cos.to(torch.bfloat16).float(), sin.to(torch.bfloat16).float()
    out = (t.float() * cos) + (_rotate_half(t.float()) * sin)
    return out.to(t.dtype)


class MRope(nn.Module):
    """RoPE angles for a packed sequence.  position_ids: [3, T] (t, h, w per token)."""

    def __init__(self, kv_channels: int, base: float, section):
        super().__init__()
        self.section = list(section)
        self.emb = MultimodalRotaryEmbedding(kv_channels=kv_channels, rotary_percent=1.0,
                                             rotary_interleaved=False, rotary_base=base)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        # [3, T] -> [T, 1, 1, kv_channels]
        return self.emb(position_ids.to(device=self.emb.inv_freq.device).unsqueeze(1), self.section)


class Rope2D(nn.Module):
    """Upstream ViT rotary (Qwen2_5_VisionRotaryEmbedding): the SAME `head_dim/4` frequencies are used
    for the h and w axes on disjoint channel halves.  mcore's MultimodalRotaryEmbedding assigns
    disjoint frequency ranges per axis instead, so it is not equivalent here -> own module.
    pos: [2, P] (h, w grid positions) -> [P, 1, 1, head_dim] angles = cat(rot, rot)."""

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        dim = head_dim // 2
        self.register_buffer("inv_freq", 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)),
                             persistent=False)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        f = pos.transpose(0, 1).to(device=self.inv_freq.device, dtype=torch.float32)[:, :, None] * self.inv_freq
        rot = f.reshape(f.shape[0], -1)                       # [P, head_dim/2] = [h-freqs | w-freqs]
        return torch.cat([rot, rot], dim=-1)[:, None, None, :]


def _ckpt(fn, *args):
    return torch_ckpt.checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)


# --------------------------------------------------------------------------------------
# LM (Mixture-of-Transformers)
# --------------------------------------------------------------------------------------
class MoTLayer(nn.Module):
    """One wall-oss decoder layer: joint attention + per-expert (norm, QKV, O, MLP)."""

    def __init__(self, cfg_p: TransformerConfig, cfg_a: TransformerConfig, heads: int, kv_heads: int,
                 head_dim: int, layer_number: int, o: McoreOpts):
        super().__init__()
        tp = o.tp_size
        assert kv_heads % tp == 0, "this port supports tp <= num_key_value_heads"
        self.n_groups_local = kv_heads // tp
        self.hpg = heads // kv_heads
        self.hd = head_dim
        self.bf16_cos = o.mrope_bf16
        qkv_out = kv_heads * (self.hpg + 2) * head_dim
        self.p_qkv = TELayerNormColumnParallelLinear(cfg_p.hidden_size, qkv_out, config=cfg_p, init_method=cfg_p.init_method,
                                                     gather_output=False, bias=True, skip_bias_add=False, is_expert=False,
                                                     tp_comm_buffer_name="qkv")
        self.a_qkv = TELayerNormColumnParallelLinear(cfg_a.hidden_size, qkv_out, config=cfg_a, init_method=cfg_a.init_method,
                                                     gather_output=False, bias=True, skip_bias_add=False, is_expert=False,
                                                     tp_comm_buffer_name="qkv")
        self.p_proj = TERowParallelLinear(heads * head_dim, cfg_p.hidden_size, config=cfg_p, init_method=cfg_p.output_layer_init_method,
                                          bias=False, input_is_parallel=True, skip_bias_add=False, is_expert=False,
                                          tp_comm_buffer_name="proj")
        self.a_proj = TERowParallelLinear(heads * head_dim, cfg_a.hidden_size, config=cfg_a, init_method=cfg_a.output_layer_init_method,
                                          bias=False, input_is_parallel=True, skip_bias_add=False, is_expert=False,
                                          tp_comm_buffer_name="proj")
        self.attn = TEDotProductAttention(config=cfg_p, layer_number=layer_number,
                                          attn_mask_type=AttnMaskType.padding_causal, attention_type="self",
                                          attention_dropout=0.0, softmax_scale=None)
        self.p_mlp = MLP(cfg_p, submodules=MLPSubmodules(linear_fc1=TELayerNormColumnParallelLinear,
                                                         linear_fc2=TERowParallelLinear))
        self.a_mlp = MLP(cfg_a, submodules=MLPSubmodules(linear_fc1=TELayerNormColumnParallelLinear,
                                                         linear_fc2=TERowParallelLinear))
        self.checkpoint_attn = (o.recompute_granularity == "selective" and bool(o.recompute_modules)
                                and "core_attn" in o.recompute_modules)
        self.fp8_p = _fp8_ctx(o)         # prefix-stream linears only (the action stream is too short for fp8)

    def _attention(self, q, k, v, psp: PackedSeqParams):
        # mcore/TE thd convention: q/k/v are 3-D [T, h, d]; output is [T, h*d]
        return self.attn(q, k, v, None, attn_mask_type=AttnMaskType.padding_causal, packed_seq_params=psp)

    def forward(self, x_p, x_a, idx_p, idx_a, T, rope_p, rope_a, psp: PackedSeqParams):
        """x_p: [T_p, 1, 2048] prefix stream; x_a: [T_a, 1, 1024] action stream."""
        with self.fp8_p:
            q_p, k_p, v_p = split_qkv_gqa(self.p_qkv(x_p)[0], self.n_groups_local, self.hpg, self.hd)
        q_a, k_a, v_a = split_qkv_gqa(self.a_qkv(x_a)[0], self.n_groups_local, self.hpg, self.hd)
        q_p, k_p = apply_rope(q_p, rope_p, self.bf16_cos), apply_rope(k_p, rope_p, self.bf16_cos)
        q_a, k_a = apply_rope(q_a, rope_a, self.bf16_cos), apply_rope(k_a, rope_a, self.bf16_cos)
        # assemble the joint packed sequence [T, h, d] / [T, kv, d]
        q = torch.zeros(T, q_p.shape[2], self.hd, dtype=q_p.dtype, device=q_p.device)
        k = torch.zeros(T, k_p.shape[2], self.hd, dtype=k_p.dtype, device=k_p.device)
        v = torch.zeros_like(k)
        q.index_copy_(0, idx_p, q_p.squeeze(1)); q.index_copy_(0, idx_a, q_a.squeeze(1))
        k.index_copy_(0, idx_p, k_p.squeeze(1)); k.index_copy_(0, idx_a, k_a.squeeze(1))
        v.index_copy_(0, idx_p, v_p.squeeze(1)); v.index_copy_(0, idx_a, v_a.squeeze(1))
        o = _ckpt(self._attention, q, k, v, psp) if self.checkpoint_attn else self._attention(q, k, v, psp)
        with self.fp8_p:
            x_p = x_p + self.p_proj(o[idx_p].unsqueeze(1))[0]
            y_p, b_p = self.p_mlp(x_p)
        x_a = x_a + self.a_proj(o[idx_a].unsqueeze(1))[0]
        y_a, b_a = self.a_mlp(x_a)
        x_p = x_p + (y_p if b_p is None else y_p + b_p)
        x_a = x_a + (y_a if b_a is None else y_a + b_a)
        return x_p, x_a


# --------------------------------------------------------------------------------------
# ViT
# --------------------------------------------------------------------------------------
class VitBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig, heads: int, hd: int, layer_number: int, o: McoreOpts):
        super().__init__()
        hidden = cfg.hidden_size
        self.heads_local = heads // o.tp_size
        self.hd = hd
        self.bf16_cos = o.mrope_bf16
        self.qkv = TELayerNormColumnParallelLinear(hidden, heads * 3 * hd, config=cfg, init_method=cfg.init_method,
                                                   gather_output=False, bias=True, skip_bias_add=False, is_expert=False,
                                                   tp_comm_buffer_name="qkv")
        self.proj = TERowParallelLinear(heads * hd, hidden, config=cfg, init_method=cfg.output_layer_init_method,
                                        bias=True, input_is_parallel=True, skip_bias_add=False, is_expert=False,
                                        tp_comm_buffer_name="proj")
        self.attn = TEDotProductAttention(config=cfg, layer_number=layer_number, attn_mask_type=AttnMaskType.padding,
                                          attention_type="self", attention_dropout=0.0, softmax_scale=None)
        self.mlp = MLP(cfg, submodules=MLPSubmodules(linear_fc1=TELayerNormColumnParallelLinear,
                                                     linear_fc2=TERowParallelLinear))
        self.checkpoint_attn = (o.recompute_granularity == "selective" and bool(o.recompute_modules)
                                and "core_attn" in o.recompute_modules)
        self.fp8 = _fp8_ctx(o)           # qkv / proj / MLP GEMMs; attention itself stays bf16

    def _attention(self, q, k, v, psp):
        out = self.attn(q.squeeze(1), k.squeeze(1), v.squeeze(1), None, attn_mask_type=AttnMaskType.padding,
                        packed_seq_params=psp)
        return out.reshape(out.shape[0], 1, -1)

    def forward(self, x, emb, psp: PackedSeqParams):
        with self.fp8:
            q, k, v = split_qkv_mha(self.qkv(x)[0], self.heads_local, self.hd)
        q, k = apply_rope(q, emb, self.bf16_cos), apply_rope(k, emb, self.bf16_cos)
        o = _ckpt(self._attention, q, k, v, psp) if self.checkpoint_attn else self._attention(q, k, v, psp)
        with self.fp8:
            x = x + self.proj(o)[0]
            y, b = self.mlp(x)
        return x + (y if b is None else y + b)


class VisionTower(nn.Module):
    """Upstream `Qwen2_5_VisionTransformerPretrainedModel` on mcore blocks (THD packed patches)."""

    def __init__(self, vcfg, o: McoreOpts, dtype: torch.dtype):
        super().__init__()
        hidden, heads = vcfg.hidden_size, vcfg.num_heads
        hd = hidden // heads
        ffn_pad = ((vcfg.intermediate_size + 127) // 128) * 128
        cfg = make_cfg(hidden, heads, heads, hd, ffn_pad, o.vit_layers, mlp_bias=True, o=o)
        self.cfg = cfg
        self.patch_w = nn.Parameter(torch.empty(hidden, 3 * vcfg.temporal_patch_size * vcfg.patch_size ** 2, dtype=dtype))
        self.patch_w.use_muon = False    # Muon is for matrices: the conv patch table is 5-D upstream and goes to AdamW there too
        self.patch_dim = 3 * vcfg.temporal_patch_size * vcfg.patch_size ** 2
        # upstream ViT: VisionRotaryEmbedding(head_dim // 2) -> head_dim/4 frequencies shared by h and w
        self.rope = Rope2D(hd)
        self.fullatt = set(o.vit_fullatt)
        self.blocks = nn.ModuleList([VitBlock(cfg, heads, hd, i + 1, o) for i in range(o.vit_layers)])
        self.ln_q = TENorm(cfg, hidden, eps=1e-6)
        m = vcfg.spatial_merge_size ** 2
        self.merger_fc1 = nn.Linear(hidden * m, hidden * m, bias=True, dtype=dtype)
        self.merger_fc2 = nn.Linear(hidden * m, vcfg.out_hidden_size, bias=True, dtype=dtype)
        self.merge = m

    def forward(self, patches, vit_pos, win_idx, win_inv, psp_win: PackedSeqParams, psp_img: PackedSeqParams):
        """patches: [P, patch_dim]; vit_pos: [3, P] (h/w grid positions, window order).
        window_index is in units of 2x2 merge groups, exactly like the upstream reshape(-1, unit, h)[window_index]."""
        hidden = self.patch_w.shape[0]
        x = F.linear(patches.to(self.patch_w.dtype), self.patch_w.view(hidden, -1))
        x = x.view(-1, self.merge, x.shape[-1])[win_idx].reshape(-1, x.shape[-1]).unsqueeze(1)   # [P, 1, hidden]
        emb = self.rope(vit_pos[1:])                           # [P, 1, 1, hd]
        for i, blk in enumerate(self.blocks):
            x = blk(x, emb, psp_img if i in self.fullatt else psp_win)
        x = self.ln_q(x).reshape(-1, self.merge * x.shape[-1])
        x = self.merger_fc2(F.gelu(self.merger_fc1(x)))
        return x[win_inv]                                    # [n_img_tokens, out_hidden]


# --------------------------------------------------------------------------------------
# full model
# --------------------------------------------------------------------------------------
class WallOssMcore(MegatronModule):
    def __init__(self, model_config, o: McoreOpts, vocab: int, token_ids: Dict[str, int]):
        H, heads, kv = model_config.hidden_size, model_config.num_attention_heads, model_config.num_key_value_heads
        hd = H // heads
        self.opts, self.token_ids, self.vocab = o, token_ids, vocab
        exp = [e if isinstance(e, dict) else vars(e) for e in model_config.experts]
        cfg_p = make_cfg(H, heads, kv, hd, exp[0]["intermediate_size"], o.lm_layers, mlp_bias=False, o=o,
                         mrope_section=[16, 24, 24])
        aH, aF = exp[1]["hidden_size"], exp[1]["intermediate_size"]
        cfg_a = make_cfg(aH, heads, kv, hd, aF, o.lm_layers, mlp_bias=False, o=o)
        super().__init__(config=cfg_p)
        from megatron.core.enums import ModelType
        self.model_type = ModelType.encoder_or_decoder      # required by mcore's pipeline schedules
        self.cfg_p, self.cfg_a = cfg_p, cfg_a
        dt = o.params_dtype
        self.visual = VisionTower(model_config.vision_config, o, dt)
        # mcore's VocabParallelEmbedding needs vocab % tp == 0; stock mcore pads the vocab to a multiple of 128
        # (Qwen2.5: 151936).  The extra rows are never addressed by the 151667-token tokenizer.
        vocab_tp = -(-vocab // 128) * 128 if o.tp_size > 1 else vocab
        self.embed = VocabParallelEmbedding(vocab_tp, H, init_method=init_method_normal(model_config.initializer_range), config=cfg_p)
        # mcore routes parameters by tag: without the tag (normally set by LanguageModel.setup_embeddings_and_output_layer)
        # Muon would Newton-Schulz the (vocab x hidden) embedding; the upstream optimizer excludes it as well.
        self.embed.weight.is_embedding_or_output_parameter = True
        self.share_embeddings_and_output_weights = True          # output head = F.linear(h, embed.weight)
        self.rope_p = MRope(hd, model_config.rope_theta, [16, 24, 24])
        self.rope_a = MRope(hd, model_config.rope_theta, [16, 24, 24])
        self.layers = nn.ModuleList([MoTLayer(cfg_p, cfg_a, heads, kv, hd, i + 1, o) for i in range(o.lm_layers)])
        self.p_norm = TENorm(cfg_p, H, eps=model_config.rms_norm_eps)
        self.a_norm = TENorm(cfg_a, aH, eps=model_config.rms_norm_eps)
        self.action_hidden = model_config.action_hidden_size
        self.ar_loss_weight = float(getattr(model_config, "ar_loss_weight", 1.0))
        # the upstream head, verbatim (kept in fp32, as the upstream trainer does)
        self.action_preprocessor = ActionProcessor(model_config)
        if o.action_fp32:
            self.action_preprocessor.float()

    def shared_embedding_or_output_weight(self):
        return self.embed.weight

    def set_input_tensor(self, input_tensor=None, *args, **kwargs):  # PP is not wired in this port (PP=1 only)
        # mcore's schedules call this with None / [None] even without pipeline parallelism.
        if input_tensor is None or (isinstance(input_tensor, (list, tuple)) and all(t is None for t in input_tensor)):
            return
        raise NotImplementedError("pipeline parallel is not wired in this port")

    def forward(self, b: dict) -> dict:
        o = self.opts
        H = self.cfg_p.hidden_size
        ids = b["input_ids"]                                   # [B, S]
        # 1) vision -> image embeddings, written into their text positions (the upstream order)
        if "psp_win" not in b:   # static (flat) layout: rebuild the vision PackedSeqParams from tensor fields
            b = dict(b)
            b["psp_win"] = PackedSeqParams(qkv_format="thd", cu_seqlens_q=b["cu_win"], cu_seqlens_kv=b["cu_win"],
                                           max_seqlen_q=b["max_win"], max_seqlen_kv=b["max_win"])
            b["psp_img"] = PackedSeqParams(qkv_format="thd", cu_seqlens_q=b["cu_img"], cu_seqlens_kv=b["cu_img"],
                                           max_seqlen_q=b["max_img"], max_seqlen_kv=b["max_img"])
        img = self.visual(b["pixel_values"], b["vit_pos"], b["win_idx"], b["win_inv"], b["psp_win"], b["psp_img"])
        emb = self.embed(ids.reshape(1, -1)).reshape(-1, H)    # [B*S, H]
        emb = emb.index_copy(0, b["image_pos"], img.to(emb.dtype))
        propri = self.action_preprocessor.proprioception_proj(
            b["proprioception"], None, b["agent_pos_mask"], use_history=b["proprioception"].shape[1] > 1)
        emb = emb.index_copy(0, b["propri_pos"], propri[:, 0, :H].to(emb.dtype))
        # 2) flow-action embeddings (fp32 inside ActionProcessor, cast to the stream dtype)
        a_emb, flow, _ = self.action_preprocessor(b["action_chunk"], b.get("dataset_names"), b["sample_time"], b["dof_mask"])
        x_p = emb[b["idx_p"]].unsqueeze(1)                     # [T_p, 1, H]
        x_a = a_emb.reshape(-1, a_emb.shape[-1])[:, : self.action_hidden].unsqueeze(1).to(x_p.dtype)   # [T_a, 1, aH]
        idx_p, idx_a, T = b["pk_p"], b["pk_a"], b["T_total"]   # rows inside the packed sequence
        rope_p, rope_a = self.rope_p(b["pos_p"]), self.rope_a(b["pos_a"])
        psp = PackedSeqParams(qkv_format="thd", cu_seqlens_q=b["cu_all"], cu_seqlens_kv=b["cu_all"],
                              max_seqlen_q=b["max_len"], max_seqlen_kv=b["max_len"])
        for layer in self.layers:
            if o.recompute_granularity == "full":
                x_p, x_a = _ckpt(layer, x_p, x_a, idx_p, idx_a, T, rope_p, rope_a, psp)
            else:
                x_p, x_a = layer(x_p, x_a, idx_p, idx_a, T, rope_p, rope_a, psp)
        h_a = self.a_norm(x_a).squeeze(1)                      # [T_a, aH]
        h_p = self.p_norm(x_p).squeeze(1)                      # [T_p, H]
        # 3) flow loss (upstream code path: x-prediction target, masked by dof_mask [/ flow_loss_mask])
        per = self.action_preprocessor.flow_loss(h_a.to(torch.float32), flow, b["action_chunk"],
                                                 b["dof_mask"], b.get("flow_loss_mask"))
        per = per.view(-1, per.shape[-1])
        dof = b["dof_mask"].reshape(-1, b["dof_mask"].shape[-1])
        valid = dof if b.get("flow_loss_mask") is None else dof * b["flow_loss_mask"].reshape(-1, 1).expand_as(dof)
        flow_loss = per.sum() / valid.sum()                   # == mean when nothing is masked
        # 4) optional CE on labelled prefix tokens (loss-token-only head, like the upstream)
        ce = None
        if b.get("ce_rows") is not None and b["ce_rows"].numel() > 0:
            logits = F.linear(h_p[b["ce_rows"]], self.embed.weight).float()   # [n, V/tp] (tp-sharded vocab)
            ce = vocab_parallel_cross_entropy(logits, b["ce_targets"]).mean()
            ce = torch.nan_to_num(ce, nan=0.0)                # the upstream drops a NaN CE term
        loss = flow_loss if ce is None else flow_loss + self.ar_loss_weight * ce
        out = {"loss": loss, "flow_loss": flow_loss.detach(), "ce_loss": None if ce is None else ce.detach()}
        if b.get("return_hidden"):                            # read by the test scripts
            out.update(hidden_p=h_p, hidden_a=h_a, image_embeds=img)
        return out


def model_provider(model_config, opts: McoreOpts, vocab: int, token_ids: Dict[str, int]) -> WallOssMcore:
    """Megatron-LM's `model_provider_func` hook: the model for this configuration (on CPU; `get_model` in
    training.py moves it to the GPU and loads the checkpoint)."""
    model = WallOssMcore(model_config, opts, vocab, token_ids)
    if opts.hif4:
        from hif4.hif4_linear import HiF4RecipeConfig, patch_walloss_hif4
        patch_walloss_hif4(model, HiF4RecipeConfig.from_name(opts.hif4_recipe))
    return model
