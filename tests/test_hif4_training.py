"""Offline & GPU integration tests for `hif4.hif4_linear` and `wall_mcore` `--hif4` hooks.

Validates:
  1. CLI argument parsing (`--hif4`, `--hif4-recipe`) and `Trainer.__init__` mutual exclusion
     among `--fp8`, `--nvfp4`, and `--hif4`.
  2. `patch_walloss_hif4` on a structural `WallOssMcore` proxy (`VisionTower` with `VitBlock` +
     `merger_fc1/fc2` + `patch_w`, `MoTLayer` with `p_*` / `a_*` + `TEDotProductAttention`-like
     attention, and `embed`) verifying exact `state_dict()` key/shape/dtype preservation,
     `(out, bias)` return tuple signatures, `is_embedding_or_output_parameter` / `use_muon` tags,
     and gradient flow across `linear_scope` (`all_mot_vit`, `all_linear`, `prefix_vit`),
     `quantize_attention`, `quantize_grad`, `rht_mode`, and `sr_mode`.
  3. `HiF4DotProductAttention` on GPU for MoT GQA (`16` Q / `2` KV, `head_dim=128`, causal THD
     `cu_seqlens`) and ViT MHA (`16` Q / `16` KV, `head_dim=80`, bidirectional THD `cu_seqlens`).
  4. 3-step finite forward/backward/AdamW smoke test on GPU.

Compatible with both `pytest` and standalone execution (`python tests/test_hif4_training.py`).
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
import types
import unittest
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

if torch.cuda.is_available():
    try:
        torch.cuda.set_per_process_memory_fraction(0.76, device=0)
    except Exception:
        pass

from hif4.hif4_linear import (
    HiF4DotProductAttention,
    HiF4PatchedLayerNormLinear,
    HiF4PatchedLinear,
    HiF4PatchedRowLinear,
    HiF4RecipeConfig,
    patch_walloss_hif4,
)
from wall_mcore.arguments import add_train_args, parse_args
from wall_mcore.training import Trainer, model_options


# ---------------------------------------------------------------------------
# Lightweight Structural Proxy Matching WallOssMcore / Megatron-Core Contracts
# ---------------------------------------------------------------------------

class _ProxyLayerNormColLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = True, te_return_bias: bool = False, dtype=torch.bfloat16):
        super().__init__()
        self.layer_norm_weight = nn.Parameter(torch.ones(in_f, dtype=dtype))
        self.weight = nn.Parameter(torch.randn(out_f, in_f, dtype=dtype) * (in_f ** -0.5))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_f, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self.te_return_bias = te_return_bias
        self.tp_size = 1

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        xf = x.float()
        xn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.layer_norm_weight.float()).to(x.dtype)
        b_fwd = None if (self.te_return_bias or self.bias is None) else self.bias
        out = F.linear(xn, self.weight, b_fwd)
        return (out, self.bias) if (self.te_return_bias and self.bias is not None) else (out, None)


class _ProxyRowLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = False, te_return_bias: bool = False, dtype=torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f, dtype=dtype) * (in_f ** -0.5))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_f, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self.te_return_bias = te_return_bias
        self.tp_size = 1

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b_fwd = None if (self.te_return_bias or self.bias is None) else self.bias
        out = F.linear(x, self.weight, b_fwd)
        return (out, self.bias) if (self.te_return_bias and self.bias is not None) else (out, None)


class _ProxyMLP(nn.Module):
    def __init__(self, hidden: int, ffn: int, bias: bool = False, dtype=torch.bfloat16):
        super().__init__()
        self.linear_fc1 = _ProxyLayerNormColLinear(hidden, 2 * ffn, bias=bias, te_return_bias=False, dtype=dtype)
        self.linear_fc2 = _ProxyRowLinear(ffn, hidden, bias=bias, te_return_bias=bias, dtype=dtype)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        gate_up, _ = self.linear_fc1(x)
        g, u = gate_up.chunk(2, dim=-1)
        return self.linear_fc2((F.silu(g.float()) * u.float()).to(x.dtype))


class _ProxyTHDAttention(nn.Module):
    def __init__(self, causal: bool = False):
        super().__init__()
        self.causal = causal

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        attn_mask_type: Any = None,
        attention_bias: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[Any] = None,
        num_splits: Optional[int] = None,
        bf16_backward: Optional[bool] = None,
    ) -> torch.Tensor:
        T, h_q, hd = q.shape
        h_kv = k.shape[1]
        if h_kv != h_q:
            k = k.repeat_interleave(h_q // h_kv, dim=1)
            v = v.repeat_interleave(h_q // h_kv, dim=1)
        cu = packed_seq_params.cu_seqlens_q.tolist()
        out = q.new_zeros((T, h_q * hd))
        scale = hd ** -0.5
        for i in range(len(cu) - 1):
            s, e = cu[i], cu[i + 1]
            if e <= s:
                continue
            qd = q[s:e].transpose(0, 1).float()
            kd = k[s:e].transpose(0, 1).float()
            vd = v[s:e].transpose(0, 1).float()
            sc = torch.matmul(qd, kd.transpose(-2, -1)) * scale
            if self.causal:
                mask = torch.triu(torch.ones((e - s, e - s), device=q.device, dtype=torch.bool), diagonal=1)
                sc = sc.masked_fill(mask.unsqueeze(0), float("-inf"))
            pr = F.softmax(sc, dim=-1)
            out[s:e] = torch.matmul(pr, vd).to(q.dtype).transpose(0, 1).reshape(e - s, h_q * hd)
        return out


class _ProxyVitBlock(nn.Module):
    def __init__(self, hidden: int = 1280, heads: int = 16, ffn: int = 256, dtype=torch.bfloat16):
        super().__init__()
        self.heads_local = heads
        self.hd = hidden // heads
        self.qkv = _ProxyLayerNormColLinear(hidden, 3 * hidden, bias=True, dtype=dtype)
        self.proj = _ProxyRowLinear(hidden, hidden, bias=True, dtype=dtype)
        self.attn = _ProxyTHDAttention(causal=False)
        self.mlp = _ProxyMLP(hidden, ffn, bias=True, dtype=dtype)
        self.checkpoint_attn = False

    def forward(self, x: torch.Tensor, emb: torch.Tensor, psp: Any) -> torch.Tensor:
        qkv_out, _ = self.qkv(x)
        qkv_v = qkv_out.view(x.shape[0], self.heads_local, 3, self.hd)
        q, k, v = qkv_v[:, :, 0, :], qkv_v[:, :, 1, :], qkv_v[:, :, 2, :]
        o = self.attn(q, k, v, None, attn_mask_type="padding", packed_seq_params=psp).unsqueeze(1)
        x = x + self.proj(o)[0]
        y, b = self.mlp(x)
        return x + (y if b is None else y + b)


class _ProxyVisualTower(nn.Module):
    def __init__(self, n_blocks: int = 2, vit_hidden: int = 1280, vit_ffn: int = 256, lm_hidden: int = 256, dtype=torch.bfloat16):
        super().__init__()
        self.patch_w = nn.Parameter(torch.randn(vit_hidden, 192, dtype=dtype) * 0.02)
        self.patch_w.use_muon = False
        self.merge = 4
        self.fullatt = {n_blocks - 1}
        self.blocks = nn.ModuleList([_ProxyVitBlock(vit_hidden, 16, vit_ffn, dtype=dtype) for _ in range(n_blocks)])
        self.ln_q = nn.LayerNorm(vit_hidden, dtype=dtype)
        self.merger_fc1 = nn.Linear(vit_hidden * self.merge, vit_hidden, bias=True, dtype=dtype)
        self.merger_fc2 = nn.Linear(vit_hidden, lm_hidden, bias=True, dtype=dtype)

    def rope(self, pos: torch.Tensor) -> torch.Tensor:
        return pos

    def forward(self, patches: torch.Tensor, vit_pos: torch.Tensor, win_idx: torch.Tensor,
                win_inv: torch.Tensor, psp_win: Any, psp_img: Any) -> torch.Tensor:
        hidden = self.patch_w.shape[0]
        x = F.linear(patches.to(self.patch_w.dtype), self.patch_w.view(hidden, -1))
        x = x.view(-1, self.merge, x.shape[-1])[win_idx].reshape(-1, x.shape[-1]).unsqueeze(1)
        emb = self.rope(vit_pos[1:])
        for i, blk in enumerate(self.blocks):
            x = blk(x, emb, psp_img if i in self.fullatt else psp_win)
        x = self.ln_q(x).reshape(-1, self.merge * x.shape[-1])
        x = self.merger_fc2(F.gelu(self.merger_fc1(x)))
        return x[win_inv]


class _ProxyMoTLayer(nn.Module):
    def __init__(self, p_h: int = 256, a_h: int = 128, heads: int = 16, kv_heads: int = 2, hd: int = 16,
                 p_ffn: int = 256, a_ffn: int = 128, dtype=torch.bfloat16):
        super().__init__()
        self.kv_heads = kv_heads
        self.hpg = heads // kv_heads
        self.hd = hd
        qkv_out = kv_heads * (self.hpg + 2) * hd
        self.p_qkv = _ProxyLayerNormColLinear(p_h, qkv_out, bias=True, dtype=dtype)
        self.a_qkv = _ProxyLayerNormColLinear(a_h, qkv_out, bias=True, dtype=dtype)
        self.p_proj = _ProxyRowLinear(heads * hd, p_h, bias=False, dtype=dtype)
        self.a_proj = _ProxyRowLinear(heads * hd, a_h, bias=False, dtype=dtype)
        self.attn = _ProxyTHDAttention(causal=True)
        self.p_mlp = _ProxyMLP(p_h, p_ffn, bias=False, dtype=dtype)
        self.a_mlp = _ProxyMLP(a_h, a_ffn, bias=False, dtype=dtype)
        self.checkpoint_attn = False

    def _split_gqa(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tb = x.shape[:2]
        x = x.view(*tb, self.kv_heads, self.hpg + 2, self.hd)
        q = x[..., :self.hpg, :].reshape(*tb, self.kv_heads * self.hpg, self.hd)
        return q, x[..., self.hpg, :], x[..., self.hpg + 1, :]

    def forward(self, x_p: torch.Tensor, x_a: torch.Tensor, psp: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        qp, kp, vp = self._split_gqa(self.p_qkv(x_p)[0])
        qa, ka, va = self._split_gqa(self.a_qkv(x_a)[0])
        q = torch.cat([qp.squeeze(1), qa.squeeze(1)], dim=0)
        k = torch.cat([kp.squeeze(1), ka.squeeze(1)], dim=0)
        v = torch.cat([vp.squeeze(1), va.squeeze(1)], dim=0)
        o = self.attn(q, k, v, None, attn_mask_type="padding_causal", packed_seq_params=psp)
        tp = x_p.shape[0]
        x_p = x_p + self.p_proj(o[:tp].unsqueeze(1))[0]
        x_a = x_a + self.a_proj(o[tp:].unsqueeze(1))[0]
        yp, bp = self.p_mlp(x_p)
        ya, ba = self.a_mlp(x_a)
        x_p = x_p + (yp if bp is None else yp + bp)
        x_a = x_a + (ya if ba is None else ya + ba)
        return x_p, x_a


class _ProxyWallOssMcore(nn.Module):
    def __init__(self, vit_hidden: int = 1280, lm_hidden: int = 256, act_hidden: int = 128, dtype=torch.bfloat16):
        super().__init__()
        self.visual = _ProxyVisualTower(n_blocks=2, vit_hidden=vit_hidden, vit_ffn=256, lm_hidden=lm_hidden, dtype=dtype)
        self.embed = nn.Embedding(256, lm_hidden, dtype=dtype)
        self.embed.weight.is_embedding_or_output_parameter = True
        self.layers = nn.ModuleList([
            _ProxyMoTLayer(p_h=lm_hidden, a_h=act_hidden, heads=16, kv_heads=2, hd=16, p_ffn=256, a_ffn=128, dtype=dtype)
            for _ in range(2)
        ])

    def forward(self, patches: torch.Tensor, tokens: torch.Tensor, x_a: torch.Tensor,
                psp_win: Any, psp_img: Any, psp_lm: Any) -> torch.Tensor:
        n_groups = patches.shape[0] // self.visual.merge
        win_idx = torch.arange(n_groups, device=patches.device, dtype=torch.long)
        win_inv = win_idx
        vit_pos = torch.zeros((3, patches.shape[0]), device=patches.device, dtype=torch.long)
        img = self.visual(patches, vit_pos, win_idx, win_inv, psp_win, psp_img)
        x_p = self.embed(tokens).unsqueeze(1)
        x_p = x_p.clone()
        x_p[: img.shape[0], 0, :] = img
        for lyr in self.layers:
            x_p, x_a = lyr(x_p, x_a, psp_lm)
        return x_p.float().pow(2).mean() + x_a.float().pow(2).mean()


def _make_psp(cu: List[int], device: torch.device) -> Any:
    return types.SimpleNamespace(cu_seqlens_q=torch.tensor(cu, dtype=torch.int32, device=device))


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA GPU not available")
    return torch.device("cuda:0")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHiF4TrainingIntegration(unittest.TestCase):
    """M3 integration tests for `--hif4` CLI, `patch_walloss_hif4`, `HiF4DotProductAttention`, and AdamW."""

    def test_cli_args_and_mutual_exclusion(self) -> None:
        presets = [
            "all_mot_vit", "all_linear", "prefix_vit", "attn",
            "grad_bf16", "rht_wgrad", "rht_all", "sr_grad", "sr_all",
        ]
        for preset in presets:
            ap = add_train_args(argparse.ArgumentParser(prog="test_hif4_cli"))
            args = parse_args(ap, ["--hif4", "--hif4-recipe", preset])
            self.assertTrue(args.hif4)
            self.assertEqual(args.hif4_recipe, preset)
            opts = model_options(args, lm_layers=4, vit_layers=4, fullatt_block_indexes=[3])
            self.assertTrue(opts.hif4)
            self.assertEqual(opts.hif4_recipe, preset)
            self.assertFalse(opts.fp8)
            self.assertFalse(opts.nvfp4)

        # Mutual exclusion in Trainer.__init__ (--fp8, --nvfp4, --hif4)
        for bad_flags in (
            ["--fp8", "--hif4"],
            ["--nvfp4", "--hif4"],
            ["--fp8", "--nvfp4", "--hif4"],
        ):
            ap = add_train_args(argparse.ArgumentParser(prog="test_hif4_mutex"))
            args = parse_args(ap, bad_flags)
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                Trainer(args, data=object(), build_optimizer=False)

    def test_patch_walloss_hif4_preserves_state_dict_tags_and_signatures(self) -> None:
        model = _ProxyWallOssMcore(dtype=torch.bfloat16)
        orig_sd_meta = {k: (tuple(v.shape), v.dtype) for k, v in model.state_dict().items()}
        orig_param_ids = {k: id(p) for k, p in model.named_parameters()}

        # Default patch: all_mot_vit
        info = patch_walloss_hif4(model, HiF4RecipeConfig.from_name("all_mot_vit"))
        self.assertEqual(info["quantized_attns_count"], 0)
        # 2 ViT blocks * 4 + 2 MoT layers * 8 = 24
        self.assertEqual(info["quantized_linears_count"], 24)

        new_sd_meta = {k: (tuple(v.shape), v.dtype) for k, v in model.state_dict().items()}
        self.assertEqual(orig_sd_meta, new_sd_meta, "state_dict keys/shapes/dtypes changed after patching")
        new_param_ids = {k: id(p) for k, p in model.named_parameters()}
        self.assertEqual(orig_param_ids, new_param_ids, "Parameter objects must be preserved in-place")

        # Parameter tags preserved
        self.assertTrue(getattr(model.embed.weight, "is_embedding_or_output_parameter", False))
        self.assertIs(getattr(model.visual.patch_w, "use_muon", None), False)

        # Return signature (out, bias) on patched MCore wrappers
        self.assertIsInstance(model.visual.blocks[0].qkv, HiF4PatchedLayerNormLinear)
        self.assertIsInstance(model.visual.blocks[0].proj, HiF4PatchedRowLinear)
        self.assertIsInstance(model.layers[0].p_qkv, HiF4PatchedLayerNormLinear)
        self.assertIsInstance(model.layers[0].p_proj, HiF4PatchedRowLinear)
        self.assertIsInstance(model.layers[0].a_qkv, HiF4PatchedLayerNormLinear)

        # Verify scope counts for prefix_vit and all_linear + attention
        m_pv = _ProxyWallOssMcore(dtype=torch.bfloat16)
        info_pv = patch_walloss_hif4(m_pv, HiF4RecipeConfig.from_name("prefix_vit"))
        # 2 ViT blocks * 4 + 2 MoT layers * 4 = 16
        self.assertEqual(info_pv["quantized_linears_count"], 16)
        self.assertNotIsInstance(m_pv.layers[0].a_qkv, HiF4PatchedLayerNormLinear)

        m_al = _ProxyWallOssMcore(dtype=torch.bfloat16)
        info_al = patch_walloss_hif4(
            m_al, HiF4RecipeConfig(linear_scope="all_linear", quantize_attention=True)
        )
        # 24 + 2 merger linears = 26; 2 ViT attn + 2 MoT attn = 4
        self.assertEqual(info_al["quantized_linears_count"], 26)
        self.assertEqual(info_al["quantized_attns_count"], 4)
        self.assertIsInstance(m_al.visual.merger_fc1, HiF4PatchedLinear)
        self.assertIsInstance(m_al.visual.blocks[0].attn, HiF4DotProductAttention)
        self.assertIsInstance(m_al.layers[0].attn, HiF4DotProductAttention)

    def test_all_recipes_gradient_flow_on_gpu(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(2026)

        # Exercise (out, bias) tuple contract on HiF4PatchedLayerNormLinear / RowLinear on GPU
        orig_col = _ProxyLayerNormColLinear(128, 256, bias=True, te_return_bias=True, dtype=torch.bfloat16).to(dev)
        patched_col = HiF4PatchedLayerNormLinear(orig_col, HiF4RecipeConfig().to_hif4_config())
        x_t = torch.randn((37, 1, 128), generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True)
        out_t, bias_t = patched_col(x_t)
        self.assertEqual(out_t.shape, (37, 1, 256))
        self.assertIsNotNone(bias_t)
        (out_t + bias_t).float().pow(2).mean().backward()
        self.assertIsNotNone(x_t.grad)
        self.assertTrue(torch.isfinite(x_t.grad).all())

        recipe_configs = [
            ("all_mot_vit", HiF4RecipeConfig.from_name("all_mot_vit")),
            ("all_linear", HiF4RecipeConfig.from_name("all_linear")),
            ("prefix_vit", HiF4RecipeConfig.from_name("prefix_vit")),
            ("attn_qkv_matmul", HiF4RecipeConfig(linear_scope="all_linear", quantize_attention=True, attention_mode="qkv_and_matmul")),
            ("attn_qkv_only", HiF4RecipeConfig(linear_scope="all_linear", quantize_attention=True, attention_mode="qkv_only")),
            ("grad_bf16", HiF4RecipeConfig.from_name("grad_bf16")),
            ("rht_wgrad", HiF4RecipeConfig.from_name("rht_wgrad")),
            ("rht_all", HiF4RecipeConfig.from_name("rht_all")),
            ("sr_grad", HiF4RecipeConfig.from_name("sr_grad")),
            ("sr_all", HiF4RecipeConfig.from_name("sr_all")),
        ]
        for rname, rcfg in recipe_configs:
            with self.subTest(recipe=rname):
                model = _ProxyWallOssMcore(dtype=torch.bfloat16).to(dev)
                patch_walloss_hif4(model, rcfg)
                patches = torch.randn((32, 192), generator=g, device=dev, dtype=torch.bfloat16)
                tokens = torch.randint(0, 256, (24,), generator=g, device=dev)
                x_a = torch.randn((16, 1, 128), generator=g, device=dev, dtype=torch.bfloat16)
                psp_win = _make_psp([0, 16, 32], dev)
                psp_img = _make_psp([0, 32], dev)
                psp_lm = _make_psp([0, 20, 40], dev)

                loss = model(patches, tokens, x_a, psp_win, psp_img, psp_lm)
                self.assertTrue(torch.isfinite(loss), f"{rname}: non-finite loss {loss}")
                loss.backward()
                for pname, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, f"{rname}: missing grad on {pname}")
                    self.assertTrue(torch.isfinite(p.grad).all(), f"{rname}: non-finite grad on {pname}")

                del model, patches, tokens, x_a, loss
                gc.collect()
                torch.cuda.empty_cache()

    def test_hif4_dot_product_attention_gqa_and_vit_hd80(self) -> None:
        dev = _require_cuda()
        g = torch.Generator(device=dev).manual_seed(909)
        cfg = HiF4RecipeConfig(quantize_attention=True, quantize_grad=True).to_hif4_config()

        # 1) MoT GQA: 16 Q heads, 2 KV heads, head_dim=128, causal THD cu_seqlens
        T_mot = 48
        q_mot = (torch.randn((T_mot, 16, 128), generator=g, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        k_mot = (torch.randn((T_mot, 2, 128), generator=g, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        v_mot = (torch.randn((T_mot, 2, 128), generator=g, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        psp_mot = _make_psp([0, 19, 48], dev)
        ref_mot = _ProxyTHDAttention(causal=True).to(dev)
        hif4_mot = HiF4DotProductAttention(ref_mot, cfg, attention_mode="qkv_and_matmul")

        out_h = hif4_mot(q_mot, k_mot, v_mot, None, attn_mask_type="padding_causal", packed_seq_params=psp_mot)
        self.assertEqual(out_h.shape, (T_mot, 16 * 128))
        self.assertTrue(torch.isfinite(out_h).all())
        do_mot = torch.randn_like(out_h) * 0.1
        dq_h, dk_h, dv_h = torch.autograd.grad(out_h, (q_mot, k_mot, v_mot), grad_outputs=do_mot)

        qr = q_mot.detach().clone().requires_grad_(True)
        kr = k_mot.detach().clone().requires_grad_(True)
        vr = v_mot.detach().clone().requires_grad_(True)
        out_r = ref_mot(qr, kr, vr, None, attn_mask_type="padding_causal", packed_seq_params=psp_mot)
        dq_r, dk_r, dv_r = torch.autograd.grad(out_r, (qr, kr, vr), grad_outputs=do_mot)

        for name, a, b, tol in (("out", out_h, out_r, 0.99), ("dQ", dq_h, dq_r, 0.98), ("dK", dk_h, dk_r, 0.98), ("dV", dv_h, dv_r, 0.98)):
            cos = float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())
            self.assertGreaterEqual(cos, tol, f"MoT GQA HiF4DotProductAttention {name} cos={cos:.5f} < {tol}")

        # Also check qkv_only fallback path
        hif4_qkv = HiF4DotProductAttention(ref_mot, cfg, attention_mode="qkv_only")
        out_qo = hif4_qkv(q_mot, k_mot, v_mot, None, attn_mask_type="padding_causal", packed_seq_params=psp_mot)
        self.assertEqual(out_qo.shape, (T_mot, 16 * 128))
        self.assertTrue(torch.isfinite(out_qo).all())

        # 2) ViT MHA: 16 Q heads, 16 KV heads, head_dim=80 (non-64-aligned!), bidirectional THD
        T_vit = 64
        q_vit = (torch.randn((T_vit, 16, 80), generator=g, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        k_vit = (torch.randn((T_vit, 16, 80), generator=g, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        v_vit = (torch.randn((T_vit, 16, 80), generator=g, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        psp_vit = _make_psp([0, 16, 49, 64], dev)
        ref_vit = _ProxyTHDAttention(causal=False).to(dev)
        hif4_vit = HiF4DotProductAttention(ref_vit, cfg, attention_mode="qkv_and_matmul")

        out_vh = hif4_vit(q_vit, k_vit, v_vit, None, attn_mask_type="padding", packed_seq_params=psp_vit)
        self.assertEqual(out_vh.shape, (T_vit, 16 * 80))
        self.assertTrue(torch.isfinite(out_vh).all())
        do_vit = torch.randn_like(out_vh) * 0.1
        dq_vh, dk_vh, dv_vh = torch.autograd.grad(out_vh, (q_vit, k_vit, v_vit), grad_outputs=do_vit)

        qvr = q_vit.detach().clone().requires_grad_(True)
        kvr = k_vit.detach().clone().requires_grad_(True)
        vvr = v_vit.detach().clone().requires_grad_(True)
        out_vr = ref_vit(qvr, kvr, vvr, None, attn_mask_type="padding", packed_seq_params=psp_vit)
        dq_vr, dk_vr, dv_vr = torch.autograd.grad(out_vr, (qvr, kvr, vvr), grad_outputs=do_vit)

        for name, a, b, tol in (("out", out_vh, out_vr, 0.99), ("dQ", dq_vh, dq_vr, 0.98), ("dK", dk_vh, dk_vr, 0.98), ("dV", dv_vh, dv_vr, 0.98)):
            cos = float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())
            self.assertGreaterEqual(cos, tol, f"ViT hd=80 HiF4DotProductAttention {name} cos={cos:.5f} < {tol}")

    def test_3step_gpu_fwd_bwd_adamw_smoke(self) -> None:
        dev = _require_cuda()
        torch.cuda.reset_peak_memory_stats()
        g = torch.Generator(device=dev).manual_seed(20261211)

        model = _ProxyWallOssMcore(dtype=torch.bfloat16).to(dev)
        patch_walloss_hif4(model, HiF4RecipeConfig.from_name("all_linear"))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=1e-4)

        before = {k: p.detach().clone() for k, p in model.named_parameters()}
        losses: List[float] = []
        for step_idx in range(3):
            opt.zero_grad(set_to_none=True)
            patches = torch.randn((32, 192), generator=g, device=dev, dtype=torch.bfloat16)
            tokens = torch.randint(0, 256, (24,), generator=g, device=dev)
            x_a = torch.randn((16, 1, 128), generator=g, device=dev, dtype=torch.bfloat16)
            psp_win = _make_psp([0, 16, 32], dev)
            psp_img = _make_psp([0, 32], dev)
            psp_lm = _make_psp([0, 20, 40], dev)

            loss = model(patches, tokens, x_a, psp_win, psp_img, psp_lm)
            self.assertTrue(torch.isfinite(loss) and float(loss.item()) > 0.0, f"step {step_idx}: invalid loss {loss}")
            loss.backward()
            for pname, p in model.named_parameters():
                self.assertIsNotNone(p.grad, f"step {step_idx}: missing grad {pname}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"step {step_idx}: non-finite grad {pname}")
            opt.step()
            losses.append(float(loss.item()))

        torch.cuda.synchronize()
        moved = sum(1 for k, p in model.named_parameters() if not torch.equal(p.detach(), before[k]))
        self.assertGreaterEqual(moved, len(before) // 2, f"Expected majority of {len(before)} parameter tensors to update, got {moved}")
        total_vram = torch.cuda.get_device_properties(0).total_memory
        self.assertLess(torch.cuda.max_memory_allocated(), 0.76 * total_vram)

        del model, opt, before
        gc.collect()
        torch.cuda.empty_cache()


class _LedgerResult(unittest.TextTestResult):
    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        print(f"[PASS] hif4_training: {test._testMethodName}: ok", flush=True)

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        print(f"[SKIP] hif4_training: {test._testMethodName}: {reason}", flush=True)

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        print(f"[FAIL] hif4_training: {test._testMethodName}: {err[1]}", flush=True)

    def addError(self, test: unittest.TestCase, err: Any) -> None:
        super().addError(test, err)
        print(f"[FAIL] hif4_training: {test._testMethodName}: {err[1]}", flush=True)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestHiF4TrainingIntegration)
    runner = unittest.TextTestRunner(resultclass=_LedgerResult, verbosity=0)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
