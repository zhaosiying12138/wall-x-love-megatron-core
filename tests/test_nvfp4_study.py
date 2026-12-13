"""Independent empirical verification suite for the RTX 5090 NVFP4 VLA training study.

Validates:
  1. `results/nvfp4/env_manifest.json` (RTX 5090 Laptop GPU, versions, deterministic
     NVFP4 vs TransformerEngine parity, and 1/K SR unbiasedness slope).
  2. `results/nvfp4/exp1_layer_sensitivity.json` through `exp5_gradient_zeroing_outliers.json`
     (strict finiteness, seed=20261211, complete ablation coverage, kurtosis >= 1.0
     scale-invariance regression, and FP64/BF16 persistent-rotation equivariance).
  3. `results/nvfp4/exp6_long_horizon_training.json` (>= 1,000 optimizer steps across
     Part A WallOssMcore LIBERO-10 and Part B DualHeadProxyModel, identical data-order
     SHA256 checksums across recipes, multi-dimensional telemetry finiteness, final
     methodology superiority over unmitigated NVFP4, and R2 diagnostics & refinement contract).
  4. `analysis/plot_nvfp4.py` AST purity (reads exclusively from results/nvfp4/*.json,
     zero hardcoded float metric arrays) and end-to-end 13-figure PNG generation.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any
import unittest

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "nvfp4"
EXP6_PATH = RESULTS_DIR / "exp6_long_horizon_training.json"
PLOT_SCRIPT_PATH = REPO_ROOT / "analysis" / "plot_nvfp4.py"

EXPECTED_SEED = 20261211
EXPECTED_GPU_SUBSTR = "NVIDIA GeForce RTX 5090 Laptop GPU"
MIN_LONG_HORIZON_STEPS = 1000

EXP1_TO_5_FILES = (
    "exp1_layer_sensitivity.json",
    "exp2_loss_gap_recipes.json",
    "exp3_spectral_correlation.json",
    "exp4_rotation_adamw_vs_muon.json",
    "exp5_gradient_zeroing_outliers.json",
)

PART_A_MANDATORY_RECIPES = (
    "bf16_baseline",
    "te_nvfp4_all_mot_naive_pad32",
    "te_nvfp4_naive_prefix_vit",
    "te_nvfp4_sr2d_prefix_vit",
)
PART_B_MANDATORY_RECIPES = (
    "bf16",
    "naive",
    "sr2d",
    "mixed_rht",
)

BASE_FIGURES = [
    "fig01_e2m1_and_3gemm.png",
    "fig02_layer_sensitivity_walloss.png",
    "fig03_loss_gap_and_flow_metrics.png",
    "fig04_spectral_correlation.png",
    "fig05_hadamard_groupsize_and_3gemm.png",
    "fig06_turboquant_jacobian.png",
    "fig07_adamw_vs_muon_rotation.png",
    "fig08_grad_zeroing_walloss.png",
    "fig09_sr_bias_variance_and_ef.png",
    "fig10_vla_nvfp4_decision_blueprint.png",
    "fig11_long_horizon_loss_and_dual_head.png",
    "fig12_long_horizon_telemetry_dynamics.png",
]
FIG13_NAME = "fig13_long_horizon_diagnostics_refinement.png"


def _assert_all_finite(obj: Any, loc: str) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float {obj!r} at {loc}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_finite(item, f"{loc}[{idx}]")


def _load_json_strict(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")

    def _reject_const(val: str) -> Any:
        raise ValueError(f"Invalid JSON non-finite constant {val!r} in {path}")

    data = json.loads(text, parse_constant=_reject_const)
    _assert_all_finite(data, str(path.name))
    return data


def _extract_seed(data: dict[str, Any]) -> Any:
    if "seed" in data:
        return data["seed"]
    meta = data.get("meta", {})
    if isinstance(meta, dict):
        for key in ("seed", "random_seed"):
            if key in meta:
                return meta[key]
    return None


def _flatten_text(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False).lower()


def _get_first_dict(data: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any] | None:
    for k in keys:
        val = data.get(k)
        if isinstance(val, dict):
            return val
    return None


def _get_recipes_map(part_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = part_dict.get("recipes")
    if isinstance(raw, dict):
        return raw
    return {
        k: v
        for k, v in part_dict.items()
        if isinstance(v, dict) and ("per_step" in v or "eval_history" in v or "num_steps" in v)
    }


def _pick_first_present(d: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _r2_info(data: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    r2 = data.get("r2_diagnostics_and_refinement")
    if not isinstance(r2, dict):
        return False, {}
    return bool(r2.get("triggered", False)), r2


def _resolve_final_recipe_name(
    recipes: dict[str, dict[str, Any]],
    default_name: str,
    r2_triggered: bool,
    r2_dict: dict[str, Any],
    part_key_hints: tuple[str, ...],
    refined_candidates: tuple[str, ...],
    data: dict[str, Any] | None = None,
) -> str:
    if r2_triggered:
        meta = data.get("meta") if isinstance(data, dict) else None
        if isinstance(meta, dict):
            meta_keys: list[str] = []
            for hint in part_key_hints:
                meta_keys.append(f"final_methodology_{hint}")
                if hint.startswith("part_a"):
                    meta_keys.append("final_methodology_part_a")
                elif hint.startswith("part_b"):
                    meta_keys.append("final_methodology_part_b")
            cand = _pick_first_present(meta, tuple(dict.fromkeys(meta_keys)))
            if isinstance(cand, str) and cand in recipes:
                return cand

        ref_runs = r2_dict.get("refinement_runs")
        if isinstance(ref_runs, dict):
            for hint in part_key_hints:
                sub = ref_runs.get(hint)
                if isinstance(sub, dict):
                    cand = _pick_first_present(
                        sub,
                        ("selected_final_methodology", "final_recipe", "refined_recipe_name", "refined_recipe"),
                    )
                    if isinstance(cand, str) and cand in recipes:
                        return cand

        for hint in part_key_hints:
            sub = r2_dict.get(hint)
            if isinstance(sub, dict):
                cand = _pick_first_present(
                    sub,
                    ("selected_final_methodology", "final_recipe", "refined_recipe_name", "refined_recipe"),
                )
                if isinstance(cand, str) and cand in recipes:
                    return cand
        top_cand = _pick_first_present(
            r2_dict,
            ("selected_final_methodology", "final_recipe", "refined_recipe_name", "refined_recipe"),
        )
        if isinstance(top_cand, str) and top_cand in recipes:
            return top_cand
        for cand in refined_candidates:
            if cand in recipes:
                return cand
    return default_name


class TestNVFP4DiagnosticExperiments(unittest.TestCase):
    """Validate env_manifest.json, exp1..exp5 JSON results, and mathematical regression invariants."""

    def test_env_manifest_hardware_and_self_checks(self) -> None:
        manifest_path = RESULTS_DIR / "env_manifest.json"
        self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
        data = _load_json_strict(manifest_path)
        self.assertIsInstance(data, dict)

        serialized = json.dumps(data, ensure_ascii=False)
        self.assertIn(EXPECTED_GPU_SUBSTR, serialized)

        text_lower = serialized.lower()
        for pkg_token in ("torch", "cuda", "transformer_engine"):
            self.assertIn(pkg_token, text_lower)

        sc = data.get("nvfp4_self_checks")
        self.assertIsInstance(sc, dict)
        te_parity = sc.get("te_parity")
        self.assertIsInstance(te_parity, dict)
        for mode in ("1d", "2d"):
            with self.subTest(te_parity_mode=mode):
                m = te_parity[mode]
                self.assertGreaterEqual(m["x_dequant_exact_frac"], 0.99)
                self.assertGreaterEqual(m["w_dequant_exact_frac"], 0.95)
                self.assertLessEqual(m["y_rel_diff"], 0.05)

        sr = sc.get("sr_unbiasedness")
        self.assertIsInstance(sr, dict)
        slope = sr.get("pure_e2m1_log_log_slope")
        self.assertIsNotNone(slope)
        self.assertGreaterEqual(slope, -1.05)
        self.assertLessEqual(slope, -0.95)

    def test_exp1_to_exp5_exist_finite_and_seeded(self) -> None:
        for fname in EXP1_TO_5_FILES:
            fpath = RESULTS_DIR / fname
            with self.subTest(file=fname):
                self.assertTrue(fpath.is_file(), f"Missing {fpath}")
                data = _load_json_strict(fpath)
                self.assertEqual(_extract_seed(data), EXPECTED_SEED)

    def test_exp1_layer_sensitivity_completeness(self) -> None:
        data = _load_json_strict(RESULTS_DIR / "exp1_layer_sensitivity.json")
        self.assertIn("bf16_baseline", data)
        layers = data.get("layers")
        self.assertIsInstance(layers, list)
        self.assertGreaterEqual(len(layers), 40)

        observed_groups: set[str] = set()
        admissible_vals: set[bool] = set()
        te_hw_checked_count = 0

        for idx, layer in enumerate(layers):
            for req_key in (
                "name",
                "module_group",
                "shape",
                "te_hw_compatible_pad32",
                "pre_quant_metrics",
                "single_layer_nvfp4_w4a4g4",
                "admissible",
            ):
                self.assertIn(req_key, layer, f"Layer {idx} missing {req_key}")
            admissible_vals.add(layer["admissible"])
            pq_keys_l = {k.lower() for k in layer["pre_quant_metrics"].keys()}
            for aliases in (("e_act",), ("rel_spectral", "e_2", "e2"), ("rho_16", "rho16"), ("kappa",)):
                self.assertTrue(any(a in pq_keys_l for a in aliases))
            if layer["te_hw_compatible_pad32"]:
                self.assertTrue(bool(layer.get("te_hw_single_layer")))
                te_hw_checked_count += 1
            grp_norm = re.sub(r"[^a-z0-9]+", "_", str(layer["module_group"]).lower()).strip("_")
            observed_groups.add(grp_norm)

        self.assertGreater(te_hw_checked_count, 0)
        self.assertEqual(admissible_vals, {True, False})
        all_groups_joined = " | ".join(observed_groups)
        for req_tokens in (("vit",), ("prefix",), ("action",), ("action_head", "actionprocessor", "action_processor"), ("embed",)):
            self.assertTrue(any(tok in all_groups_joined for tok in req_tokens))

    def test_exp2_loss_gap_recipes_and_dual_head_metrics(self) -> None:
        data = _load_json_strict(RESULTS_DIR / "exp2_loss_gap_recipes.json")
        part_a = _get_first_dict(data, ("part_a_walloss_libero10", "part_a", "walloss_recipes", "recipes"))
        self.assertIsInstance(part_a, dict)
        recipes_map = part_a.get("recipes", part_a) if isinstance(part_a.get("recipes"), dict) else part_a
        for rname in (
            "bf16_baseline",
            "te_nvfp4_naive_prefix_vit",
            "te_nvfp4_sr2d_prefix_vit",
            "te_nvfp4_all_mot_pad32",
            "te_nvfp4_mixed_optimal",
            "te_nvfp4_mixed_annealed",
        ):
            self.assertIn(rname, recipes_map)
            rec_text = _flatten_text(recipes_map[rname])
            for req_metric in ("flow_loss", "v_mse_by_t_bucket", "v_cos_vs_bf16", "ode_10step_l2_vs_bf16", "ode_10step_mae_vs_gt"):
                self.assertIn(req_metric, rec_text)

        part_b = _get_first_dict(data, ("part_b_dual_head_ce_vs_flow", "part_b", "dual_head_proxy"))
        self.assertIsInstance(part_b, dict)
        pb_text = _flatten_text(part_b)
        for token in ("ce", "flow", "ode", "bf16", "naive", "sr", "mixed"):
            self.assertIn(token, pb_text)

    def test_exp3_spectral_correlation_and_distillability(self) -> None:
        data = _load_json_strict(RESULTS_DIR / "exp3_spectral_correlation.json")
        text = _flatten_text(data)
        for tok in ("spearman", "pearson", "r2", "roc_auc", "kappa", "stable_rank", "rel_fro", "rel_spectral", "e_act", "rho_16"):
            self.assertIn(tok, text)
        stress = data.get("synthetic_stress_tests", data.get("stress_tests"))
        self.assertTrue(bool(stress))
        self.assertIn("w1", _flatten_text(stress))
        self.assertIn("w2", _flatten_text(stress))
        ntk = data.get("empirical_ntk", data.get("ntk_distillability"))
        self.assertTrue(bool(ntk))

    def test_exp4_rotation_adamw_muon_and_turboquant(self) -> None:
        data = _load_json_strict(RESULTS_DIR / "exp4_rotation_adamw_vs_muon.json")
        part_a = _get_first_dict(data, ("part_a_in_gemm_rht", "part_a", "in_gemm_rht"))
        self.assertTrue(bool(part_a))
        pa_text = _flatten_text(part_a)
        for placement in ("none", "fprop_only", "dgrad_only", "wgrad_only", "fprop_dgrad", "all_3"):
            self.assertIn(placement, pa_text)

        part_b = _get_first_dict(data, ("part_b_persistent_rotation_adamw_vs_muon", "part_b", "persistent_rotation"))
        self.assertTrue(bool(part_b))
        theory = part_b.get("theory_checks", {})
        self.assertLess(theory["muon_ns5_fp64_equivariance_rel_err"], 1e-13)
        bf16_cmp = part_b["training_comparison"]["bf16"]
        for opt in ("sgd", "muon"):
            self.assertLess(abs(bf16_cmp[opt]["rel_val_loss_diff"]), 0.02)
            self.assertLess(bf16_cmp[opt]["mean_rel_param_diff"], 0.10)
        self.assertGreater(abs(bf16_cmp["adamw"]["rel_val_loss_diff"]), 0.15)
        self.assertGreater(bf16_cmp["adamw"]["mean_rel_param_diff"], 0.25)

        part_c = _get_first_dict(data, ("part_c_turboquant_jacobians", "part_c", "turboquant"))
        self.assertTrue(bool(part_c))
        pc_text = _flatten_text(part_c)
        for mode in ("hard_q_diff_r", "naive_ste_diff_r", "asymmetric_stopgrad", "symmetric_stopgrad_ste"):
            self.assertIn(mode, pc_text)

    def test_exp5_gradient_zeroing_remedies_and_kurtosis_regression(self) -> None:
        exp1 = _load_json_strict(RESULTS_DIR / "exp1_layer_sensitivity.json")
        for layer in exp1["layers"]:
            pq = layer["pre_quant_metrics"]
            self.assertGreaterEqual(pq["weight_kurtosis"], 1.0)
            if pq.get("grad_crest", 0.0) > 0.0:
                self.assertGreaterEqual(pq["grad_kurtosis"], 1.0)

        exp5 = _load_json_strict(RESULTS_DIR / "exp5_gradient_zeroing_outliers.json")
        part_a = _get_first_dict(exp5, ("part_a_walloss_telemetry", "part_a", "walloss_grad_telemetry"))
        self.assertIsNotNone(part_a)
        checked = 0
        for layers_dict in part_a.get("telemetry_by_step", {}).values():
            for grad_kinds in layers_dict.values():
                for metrics in grad_kinds.values():
                    if isinstance(metrics, dict) and "kurtosis" in metrics:
                        if metrics.get("native_zero_rate", 0.0) < 1.0 and metrics.get("crest_factor", 0.0) > 0.0:
                            checked += 1
                            self.assertGreaterEqual(metrics["kurtosis"], 1.0)
        self.assertGreater(checked, 0)

        part_b = _get_first_dict(exp5, ("part_b_remedies_ef_sr", "part_b", "remedies"))
        self.assertTrue(bool(part_b))
        pb_text = _flatten_text(part_b)
        for tok in ("rtn", "sr", "rht", "error_feedback", "256", "40", "1000"):
            self.assertIn(tok, pb_text)


class TestNVFP4LongHorizonTraining(unittest.TestCase):
    """Validate 1,200-step long-horizon training (exp6_long_horizon_training.json)."""

    @classmethod
    def setUpClass(cls) -> None:
        if not EXP6_PATH.is_file():
            raise AssertionError(f"Missing long-horizon result JSON: {EXP6_PATH}")
        cls.data = _load_json_strict(EXP6_PATH)

    def test_schema_seed_and_controlled_data_order_checksums(self) -> None:
        self.assertEqual(_extract_seed(self.data), EXPECTED_SEED)
        part_a = _get_first_dict(self.data, ("part_a_walloss_libero10", "part_a"))
        part_b = _get_first_dict(self.data, ("part_b_dual_head_ce_vs_flow", "part_b"))
        self.assertIsNotNone(part_a)
        self.assertIsNotNone(part_b)

        recipes_a = _get_recipes_map(part_a)
        recipes_b = _get_recipes_map(part_b)
        for rname in PART_A_MANDATORY_RECIPES:
            self.assertIn(rname, recipes_a)
        for rname in PART_B_MANDATORY_RECIPES:
            self.assertIn(rname, recipes_b)

        checksums = set()
        for rname, rec in recipes_a.items():
            chk = _pick_first_present(
                rec,
                ("data_order_checksum", "data_order_checksums", "batch_checksums", "data_checksum", "data_order_hash"),
            )
            self.assertTrue(bool(chk), f"{rname} missing data-order checksum")
            checksums.add(json.dumps(chk, sort_keys=True))
        self.assertEqual(len(checksums), 1, "All Part A recipes must share identical data-order checksums")

    def _validate_recipe_telemetry(self, part_name: str, rname: str, rec: dict[str, Any], is_part_a: bool) -> None:
        num_steps = rec.get("num_steps")
        self.assertIsInstance(num_steps, int)
        self.assertGreaterEqual(num_steps, MIN_LONG_HORIZON_STEPS)

        per_step = rec.get("per_step")
        self.assertIsInstance(per_step, list)
        self.assertEqual(len(per_step), num_steps)

        nonzero_updates = 0
        for idx, row in enumerate(per_step):
            self.assertEqual(row.get("step"), idx + 1)
            for req in (
                "lr",
                "train_total_loss",
                "grad_norm",
                "was_clipped",
                "param_update_norm",
                "update_to_weight_ratio",
                "step_time_sec",
                "samples_per_sec",
                "tokens_per_sec",
                "finite_ok",
            ):
                self.assertIn(req, row, f"{part_name}.{rname} step {idx + 1} missing {req}")
            if row["param_update_norm"] > 0.0:
                nonzero_updates += 1
        self.assertGreater(nonzero_updates, num_steps // 2)

        eval_hist = rec.get("eval_history")
        self.assertIsInstance(eval_hist, list)
        self.assertGreaterEqual(len(eval_hist), 11)
        self.assertEqual(eval_hist[0]["step"], 0)
        self.assertGreaterEqual(eval_hist[-1]["step"], MIN_LONG_HORIZON_STEPS)

        probes = rec.get("tensor_probes")
        self.assertIsInstance(probes, list)
        self.assertGreaterEqual(len(probes), 10)
        for p_entry in probes:
            layers_map = _pick_first_present(p_entry, ("layers", "modules", "layer_probes"))
            self.assertIsInstance(layers_map, dict)
            for lmetrics in layers_map.values():
                if lmetrics["weight_crest"] > 0.0:
                    self.assertGreaterEqual(lmetrics["weight_kurtosis"], 1.0)
                if lmetrics["act_crest"] > 0.0:
                    self.assertGreaterEqual(lmetrics["act_kurtosis"], 1.0)
                if lmetrics["grad_crest"] > 0.0:
                    self.assertGreaterEqual(lmetrics["grad_kurtosis"], 1.0)

        self.assertEqual(rec["all_finite"], all(s["finite_ok"] for s in per_step))
        self.assertGreater(rec["peak_vram_mib"], 0.0)

    def test_all_recipes_telemetry_complete_and_finite(self) -> None:
        part_a = _get_first_dict(self.data, ("part_a_walloss_libero10", "part_a"))
        part_b = _get_first_dict(self.data, ("part_b_dual_head_ce_vs_flow", "part_b"))
        for rname, rec in _get_recipes_map(part_a).items():
            with self.subTest(part="part_a", recipe=rname):
                self._validate_recipe_telemetry("part_a", rname, rec, is_part_a=True)
        for rname, rec in _get_recipes_map(part_b).items():
            with self.subTest(part="part_b", recipe=rname):
                self._validate_recipe_telemetry("part_b", rname, rec, is_part_a=False)

    def test_final_methodology_superiority_and_r2_refinement_contract(self) -> None:
        r2_triggered, r2_dict = _r2_info(self.data)
        self.assertIn("triggered", r2_dict)

        part_a = _get_first_dict(self.data, ("part_a_walloss_libero10", "part_a"))
        part_b = _get_first_dict(self.data, ("part_b_dual_head_ce_vs_flow", "part_b"))
        recipes_a = _get_recipes_map(part_a)
        recipes_b = _get_recipes_map(part_b)

        final_a_name = _resolve_final_recipe_name(
            recipes_a,
            "te_nvfp4_sr2d_prefix_vit",
            r2_triggered,
            r2_dict,
            ("part_a", "part_a_walloss_libero10"),
            ("te_nvfp4_refined", "te_nvfp4_sr2d_prefix_vit_annealed"),
            data=self.data,
        )
        final_b_name = _resolve_final_recipe_name(
            recipes_b,
            "mixed_rht",
            r2_triggered,
            r2_dict,
            ("part_b", "part_b_dual_head_ce_vs_flow"),
            ("mixed_rht_refined", "mixed_rht_annealed"),
            data=self.data,
        )

        bf16_a, naive_a, final_a = recipes_a["bf16_baseline"], recipes_a["te_nvfp4_all_mot_naive_pad32"], recipes_a[final_a_name]
        self.assertTrue(final_a["all_finite"])
        self.assertLess(final_a["final_eval"]["ode_10step_l2_vs_bf16"], naive_a["final_eval"]["ode_10step_l2_vs_bf16"])
        self.assertLess(
            abs(final_a["final_eval"]["flow_loss"] - bf16_a["final_eval"]["flow_loss"]),
            abs(naive_a["final_eval"]["flow_loss"] - bf16_a["final_eval"]["flow_loss"]),
        )

        bf16_b, naive_b, final_b = recipes_b["bf16"], recipes_b["naive"], recipes_b[final_b_name]
        self.assertTrue(final_b["all_finite"])
        self.assertLess(
            abs(final_b["final_eval"]["ce_loss"] - bf16_b["final_eval"]["ce_loss"]),
            abs(naive_b["final_eval"]["ce_loss"] - bf16_b["final_eval"]["ce_loss"]),
        )
        self.assertLess(
            abs(final_b["final_eval"]["flow_x_loss"] - bf16_b["final_eval"]["flow_x_loss"]),
            abs(naive_b["final_eval"]["flow_x_loss"] - bf16_b["final_eval"]["flow_x_loss"]),
        )
        self.assertLess(final_b["final_eval"]["ode_10step_l2_vs_bf16"], naive_b["final_eval"]["ode_10step_l2_vs_bf16"])

        if r2_triggered:
            diag = _pick_first_present(r2_dict, ("diagnostics", "root_cause_analysis", "root_cause", "diagnostic_evidence"))
            ref_cfg = _pick_first_present(r2_dict, ("refined_recipe_config", "refined_config", "refinement_levers", "levers"))
            self.assertTrue(bool(diag))
            self.assertTrue(bool(ref_cfg))
            self.assertTrue(final_a_name != "te_nvfp4_sr2d_prefix_vit" or final_b_name != "mixed_rht")


class TestNVFP4FigurePipeline(unittest.TestCase):
    """Validate analysis/plot_nvfp4.py AST purity and end-to-end 13-PNG rendering."""

    def test_plot_nvfp4_ast_purity_and_end_to_end_generation(self) -> None:
        self.assertTrue(PLOT_SCRIPT_PATH.is_file(), f"Missing {PLOT_SCRIPT_PATH}")
        src = PLOT_SCRIPT_PATH.read_text(encoding="utf-8")

        for i in range(1, 14):
            self.assertIn(f"def plot_fig{i:02d}", src, f"plot_nvfp4.py missing plot_fig{i:02d}")
        self.assertIn("exp6_long_horizon_training.json", src)

        tree = ast.parse(src, filename=str(PLOT_SCRIPT_PATH))
        allowed_hints = (
            "color", "palette", "tick", "xlim", "ylim", "figsize",
            "e2m1", "codebook", "grid", "rank", "bucket", "dash",
            "bbox", "rect", "axes",
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                target_names = " ".join(t.id.lower() for t in node.targets if isinstance(t, ast.Name))
                if any(h in target_names for h in allowed_hints):
                    continue
                if isinstance(node.value, (ast.List, ast.Tuple)) and len(node.value.elts) >= 6:
                    has_float = any(
                        isinstance(e, ast.Constant) and isinstance(e.value, float)
                        for e in node.value.elts
                    )
                    all_num = all(
                        (isinstance(e, ast.Constant) and isinstance(e.value, (int, float)))
                        or (
                            isinstance(e, ast.UnaryOp)
                            and isinstance(e.op, (ast.UAdd, ast.USub))
                            and isinstance(e.operand, ast.Constant)
                            and isinstance(e.operand.value, (int, float))
                        )
                        for e in node.value.elts
                    )
                    if all_num:
                        self.assertFalse(has_float, f"Suspicious hardcoded float array for {target_names!r}")

        exp6 = _load_json_strict(EXP6_PATH)
        r2_triggered, _ = _r2_info(exp6)
        expected_figs = list(BASE_FIGURES) + ([FIG13_NAME] if r2_triggered else [])

        png_magic = b"\x89PNG\r\n\x1a\n"
        with tempfile.TemporaryDirectory(prefix="nvfp4_figs_") as tmpdir:
            out_dir = Path(tmpdir)
            subprocess.run(
                [sys.executable, str(PLOT_SCRIPT_PATH), "--results-dir", str(RESULTS_DIR), "--out", str(out_dir)],
                cwd=str(REPO_ROOT),
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            for fig_name in expected_figs:
                fig_path = out_dir / fig_name
                self.assertTrue(fig_path.is_file(), f"Missing generated figure {fig_path}")
                raw = fig_path.read_bytes()
                self.assertGreater(len(raw), 4096)
                self.assertTrue(raw.startswith(png_magic))
                with Image.open(fig_path) as im:
                    im.verify()
                with Image.open(fig_path) as im2:
                    w, h = im2.size
                    self.assertGreaterEqual(w, 800)
                    self.assertGreaterEqual(h, 450)


class _LedgerResult(unittest.TextTestResult):
    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        print(f"[PASS] nvfp4_study: {test._testMethodName}: ok", flush=True)

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        print(f"[SKIP] nvfp4_study: {test._testMethodName}: {reason}", flush=True)

    def addFailure(self, test: unittest.TestCase, err) -> None:
        super().addFailure(test, err)
        print(f"[FAIL] nvfp4_study: {test._testMethodName}: {err[1]}", flush=True)

    def addError(self, test: unittest.TestCase, err) -> None:
        super().addError(test, err)
        print(f"[FAIL] nvfp4_study: {test._testMethodName}: {err[1]}", flush=True)


if __name__ == "__main__":
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite([
        loader.loadTestsFromTestCase(TestNVFP4DiagnosticExperiments),
        loader.loadTestsFromTestCase(TestNVFP4LongHorizonTraining),
        loader.loadTestsFromTestCase(TestNVFP4FigurePipeline),
    ])
    runner = unittest.TextTestRunner(resultclass=_LedgerResult, verbosity=0)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
