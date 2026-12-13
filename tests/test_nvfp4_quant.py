"""Deterministic unit tests for NVFP4 (E2M1) microscaling operators and diagnostics.

Validates:
  * E2M1 RTN codebook levels and two-level G=16 subnormal dead zone (|x| <= a/24 -> 0)
  * Orthonormal Sylvester Hadamard (1/sqrt(d)) and block RHT exact round-trip
  * 2D (16x16) forward/backward weight symmetry (W_tilde == W_hat) vs 1D mismatch
  * Unbiased stochastic rounding 1/K variance decay slope (~ -1.0)
  * 3-GEMM NVFP4SimulatedLinear forward/backward finiteness (W4A4G4, W4A16, Wgrad RHT)
  * Scale-invariant kurtosis (>= 1.0), Eckart-Young rho_k monotonicity, and FP64 Muon NS5
    bilateral orthogonal equivariance (< 1e-13)
  * THD pack_batch_pad32 M % 32 == 0 alignment and trailing isolated document masking
  * Live Blackwell SM120 TransformerEngine NVFP4BlockScaling parity (when SM120 GPU is present)
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import numpy as np
import torch

from nvfp4.nvfp4_quant import (
    E2M1_MAX,
    NVFP4GemmConfig,
    NVFP4SimulatedLinear,
    apply_block_hadamard,
    compute_error_norms,
    compute_grad_zeroing_and_adamw_muon_cosine,
    compute_rho_k,
    compute_weight_spectrum,
    hadamard_matrix,
    invert_block_hadamard,
    newton_schulz_5,
    nvfp4_linear,
    nvfp4_quantize_1d,
    nvfp4_quantize_2d,
    pack_batch_pad32,
    quantize_e2m1_rtn,
    quantize_e2m1_sr,
    run_nvfp4_self_checks,
)


class TestNVFP4QuantOperators(unittest.TestCase):
    """Unit tests for nvfp4.nvfp4_quant mathematical and hardware-calibrated invariants."""

    def test_e2m1_codebook_and_a_over_24_dead_zone(self) -> None:
        grid = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        q_grid = quantize_e2m1_rtn(grid)
        self.assertTrue(torch.equal(q_grid, grid), f"Grid points altered by RTN: {q_grid}")

        # Block of 16 with exact power-of-two absmax a = 24.0 -> block scale s = 4.0, dead zone |x| <= 1.0 (= a/24)
        block = torch.tensor(
            [[24.0, -0.99, -1.00, 0.50, 0.99, 1.00, 1.02, -1.02, 2.0, -2.0, 4.0, 6.0, 8.0, 12.0, 16.0, -24.0]],
            dtype=torch.float32,
        )
        dq = nvfp4_quantize_1d(block, block_size=16, stochastic_rounding=False)
        # Indices 1..5 have |x| <= 1.0 = a/24 (round-to-even at 0.25*s = 1.0 rounds to 0.0)
        for idx in (1, 2, 3, 4, 5):
            self.assertEqual(float(dq[0, idx].item()), 0.0, f"Expected dead-zone zero at idx={idx}, got {dq[0, idx]}")
        # Indices 6, 7 have |x| = 1.02 > a/24 -> quantized to +/- 0.5 * s = +/- 2.0
        self.assertAlmostEqual(float(dq[0, 6].item()), 2.0, places=5)
        self.assertAlmostEqual(float(dq[0, 7].item()), -2.0, places=5)

    def test_hadamard_and_block_rht_orthonormality_and_roundtrip(self) -> None:
        for n in (16, 64):
            h = hadamard_matrix(n, device="cpu", dtype=torch.float64)
            eye = torch.eye(n, dtype=torch.float64)
            err = float((h @ h.t() - eye).abs().max().item())
            self.assertLess(err, 1e-12, f"H_{n} not orthonormal: max err {err}")

        g = torch.Generator().manual_seed(20261211)
        x = torch.randn(7, 50, generator=g, dtype=torch.float32)  # non-multiple of 16
        x_rot, signs, orig_k = apply_block_hadamard(x, group_size=16, random_signs=True, generator=g)
        self.assertEqual(orig_k, 50)
        self.assertEqual(x_rot.shape, (7, 64))
        # Energy conservation (Parseval): ||x_rot||_F == ||x||_F
        self.assertAlmostEqual(float(x_rot.norm().item()), float(x.norm().item()), places=4)
        x_back = invert_block_hadamard(x_rot, signs, orig_k, group_size=16)
        self.assertEqual(x_back.shape, x.shape)
        rel = float((x_back - x).norm().item() / x.norm().item())
        self.assertLess(rel, 1e-6, f"Block RHT round-trip error too large: {rel}")

    def test_2d_weight_symmetry_vs_1d_forward_backward_mismatch(self) -> None:
        g = torch.Generator().manual_seed(20261211)
        w = torch.randn(64, 64, generator=g, dtype=torch.float32)
        w[0, :] *= 12.0   # row outlier
        w[:, 3] *= 9.0    # column outlier

        # 2D 16x16 block quantization is transpose-equivariant: Q_2D(W^T) == Q_2D(W)^T
        w_2d_fwd = nvfp4_quantize_2d(w)
        w_2d_bwd = nvfp4_quantize_2d(w.t().contiguous()).t()
        self.assertTrue(torch.equal(w_2d_fwd, w_2d_bwd), "2D 16x16 weight quantization must satisfy W_tilde == W_hat")

        # 1D row vs column scaling produces forward/backward weight mismatch (W_tilde != W_hat)
        w_1d_fwd = nvfp4_quantize_1d(w)
        w_1d_bwd = nvfp4_quantize_1d(w.t().contiguous()).t()
        mismatch = float((w_1d_fwd - w_1d_bwd).norm().item() / w.norm().item())
        self.assertGreater(mismatch, 0.01, f"Expected non-trivial 1D row/col mismatch, got {mismatch}")

    def test_unbiased_sr_1_over_k_variance_decay(self) -> None:
        g = torch.Generator().manual_seed(20261211)
        x = (torch.rand(32, 64, generator=g, dtype=torch.float32) * 2.0 - 1.0) * E2M1_MAX
        k_list = [1, 4, 16, 64, 256]
        mse_by_k = []
        for k in k_list:
            acc = torch.zeros_like(x)
            for _ in range(k):
                acc += quantize_e2m1_sr(x, generator=g)
            mse_by_k.append(float((acc / float(k) - x).pow(2).mean().item()))
        slope = float(np.polyfit(np.log(k_list), np.log(mse_by_k), 1)[0])
        self.assertGreaterEqual(slope, -1.08, f"SR 1/K slope {slope} < -1.08")
        self.assertLessEqual(slope, -0.92, f"SR 1/K slope {slope} > -0.92")

    def test_three_gemm_linear_forward_backward_and_rht(self) -> None:
        torch.manual_seed(20261211)
        for cfg in (
            NVFP4GemmConfig(quant_fprop=True, quant_dgrad=True, quant_wgrad=True, weight_2d=True, grad_sr=True),
            NVFP4GemmConfig(quant_fprop=True, quant_act=False, quant_dgrad=False, quant_wgrad=False),
            NVFP4GemmConfig(quant_fprop=True, quant_dgrad=True, quant_wgrad=True, rht_wgrad=16, random_rht=True),
        ):
            mod = NVFP4SimulatedLinear(64, 48, bias=True, cfg=cfg, dtype=torch.float32)
            x = torch.randn(32, 64, dtype=torch.float32, requires_grad=True)
            y = mod(x)
            self.assertEqual(y.shape, (32, 48))
            self.assertTrue(torch.isfinite(y).all())
            loss = y.pow(2).mean()
            loss.backward()
            self.assertIsNotNone(x.grad)
            self.assertIsNotNone(mod.weight.grad)
            self.assertIsNotNone(mod.bias.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(torch.isfinite(mod.weight.grad).all())
            self.assertTrue(torch.isfinite(mod.bias.grad).all())

    def test_spectral_kurtosis_rho_k_and_muon_ns5_equivariance(self) -> None:
        g = torch.Generator().manual_seed(20261211)
        w = torch.randn(48, 64, generator=g, dtype=torch.float32)
        spec_lo = compute_weight_spectrum(w * 1e-5)
        spec_hi = compute_weight_spectrum(w * 1e5)
        self.assertGreaterEqual(spec_lo["weight_kurtosis"], 1.0)
        self.assertAlmostEqual(spec_lo["weight_kurtosis"], spec_hi["weight_kurtosis"], places=5)
        self.assertAlmostEqual(spec_lo["kappa"], spec_hi["kappa"], places=3)

        w_hat = nvfp4_quantize_2d(w)
        x_cal = torch.randn(80, 64, generator=g, dtype=torch.float32)
        dy_cal = torch.randn(80, 48, generator=g, dtype=torch.float32)
        norms = compute_error_norms(w, w_hat, x_cal=x_cal, dy_cal=dy_cal)
        for key in ("mse", "rel_fro", "rel_spectral", "e_act", "e_bilateral"):
            self.assertIn(key, norms)
            self.assertTrue(math.isfinite(norms[key]) and norms[key] >= 0.0)

        rho = compute_rho_k(w_hat - w, x_cal=x_cal, ranks=(1, 4, 16, 32, 48))
        vals = [rho[k] for k in (1, 4, 16, 32, 48)]
        self.assertEqual(vals, sorted(vals, reverse=True), f"rho_k must decrease monotonically: {vals}")
        self.assertEqual(rho[48], 0.0)

        grad_diag = compute_grad_zeroing_and_adamw_muon_cosine(w, w_hat)
        self.assertGreaterEqual(grad_diag["kurtosis"], 1.0)
        self.assertIn("muon_update_cosine", grad_diag)

        # Bilateral orthogonal equivariance of Muon NS5 in FP64: NS5(U G V^T) == U NS5(G) V^T
        g64 = torch.randn(32, 48, generator=g, dtype=torch.float64)
        u, _ = torch.linalg.qr(torch.randn(32, 32, generator=g, dtype=torch.float64))
        v, _ = torch.linalg.qr(torch.randn(48, 48, generator=g, dtype=torch.float64))
        lhs = newton_schulz_5(u @ g64 @ v.t())
        rhs = u @ newton_schulz_5(g64) @ v.t()
        rel_err = float((lhs - rhs).norm().item() / rhs.norm().item())
        self.assertLess(rel_err, 1e-13, f"FP64 Muon NS5 equivariance error {rel_err} >= 1e-13")

    def test_pack_batch_pad32_alignment_and_isolation(self) -> None:
        from common import synthetic_batch

        tok = {"image": 151655, "video": 151656, "vision_start": 151652, "vision_end": 151653,
               "propri": 151665, "action": 151666}
        batch = synthetic_batch(tok, B=4, A=10, D=26, views=((18, 18), (18, 18)), seed=7)
        pb = pack_batch_pad32(batch, tok, device="cpu", pad_prefix=True, pad_action=True)
        self.assertEqual(pb["idx_p"].numel() % 32, 0, "Prefix token count must be multiple of 32")
        self.assertEqual(pb["pk_a"].numel() % 32, 0, "Action token count must be multiple of 32")
        self.assertEqual(pb["action_chunk"].shape[1], 16, "B=4, A=10 -> H_pad=16 so B*H_pad=64 % 32 == 0")
        self.assertIn("flow_loss_mask", pb)
        # First 10 horizon steps are active (1.0), trailing 6 dummy steps are masked (0.0)
        self.assertTrue(bool((pb["flow_loss_mask"][:, :10] == 1.0).all()))
        self.assertTrue(bool((pb["flow_loss_mask"][:, 10:] == 0.0).all()))
        # Every packed position 0..T_total-1 is covered once by pk_p union pk_a
        all_pk = torch.cat([pb["pk_p"], pb["pk_a"]]).sort().values
        self.assertTrue(torch.equal(all_pk, torch.arange(pb["T_total"], dtype=all_pk.dtype)))

    def test_te_sm120_nvfp4_hardware_parity_if_available(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 10:
            self.skipTest("Blackwell SM100/SM120 GPU not present")
        try:
            import transformer_engine.pytorch as te
            avail = te.is_nvfp4_available()
            is_ok = bool(avail[0] if isinstance(avail, tuple) else avail)
        except Exception as exc:
            self.skipTest(f"TransformerEngine NVFP4 unavailable: {exc}")
        if not is_ok:
            self.skipTest("te.is_nvfp4_available() returned False")

        checks = run_nvfp4_self_checks(seed=20261211)
        for mode in ("1d", "2d"):
            m = checks["te_parity"][mode]
            self.assertGreaterEqual(m["x_dequant_exact_frac"], 0.99)
            self.assertGreaterEqual(m["w_dequant_exact_frac"], 0.95)
            self.assertLessEqual(m["y_rel_diff"], 0.05)


class _LedgerResult(unittest.TextTestResult):
    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        print(f"[PASS] nvfp4_quant: {test._testMethodName}: ok", flush=True)

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        print(f"[SKIP] nvfp4_quant: {test._testMethodName}: {reason}", flush=True)

    def addFailure(self, test: unittest.TestCase, err) -> None:
        super().addFailure(test, err)
        print(f"[FAIL] nvfp4_quant: {test._testMethodName}: {err[1]}", flush=True)

    def addError(self, test: unittest.TestCase, err) -> None:
        super().addError(test, err)
        print(f"[FAIL] nvfp4_quant: {test._testMethodName}: {err[1]}", flush=True)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestNVFP4QuantOperators)
    runner = unittest.TextTestRunner(resultclass=_LedgerResult, verbosity=0)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
