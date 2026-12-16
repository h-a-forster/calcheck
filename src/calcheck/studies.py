"""Reproducible empirical numerical-audit studies for calcheck.

Each study is seeded deterministically via :class:`numpy.random.SeedSequence` and writes
structured JSON results into ``results/`` so every number in ``REPORT.md`` is
machine-verifiable by ``tests/test_report_numbers.py``.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from calcheck.adapters import (
    audit_numpy_histogram_uniform_ece,
    audit_sklearn_brier_and_isotonic,
    audit_sklearn_calibration_curve,
    installed_library_versions,
)
from calcheck.exact import (
    adaptive_equal_mass_calibration_exact,
    murphy_brier_decomposition_exact,
)
from calcheck.fast import (
    binned_metrics_batch,
    binned_metrics_from_sorted_batch,
    clopper_pearson_ci,
    corp_isotonic_fast,
    mean_ci_t,
)
from calcheck.stat_tests import (
    corp_isotonic_test,
    debiased_l2_bootstrap_test,
    hosmer_lemeshow_test,
    parametric_null_ece_test,
    spiegelhalter_test,
)

FloatArray = NDArray[np.float64]


def _sigmoid(x: FloatArray) -> FloatArray:
    return np.asarray(1.0 / (1.0 + np.exp(-x)), dtype=np.float64)


def _logit(p: FloatArray, eps: float = 1e-12) -> FloatArray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.asarray(np.log(pc / (1.0 - pc)), dtype=np.float64)


def _sample_prob_dist(
    dist_name: str,
    shape: tuple[int, int],
    rng: np.random.Generator,
) -> FloatArray:
    if dist_name == "balanced_uniform":
        return np.asarray(rng.uniform(0.0, 1.0, size=shape), dtype=np.float64)
    if dist_name == "balanced_sharp":
        return np.asarray(rng.beta(0.3, 0.3, size=shape), dtype=np.float64)
    if dist_name == "balanced_flat":
        return np.asarray(rng.beta(5.0, 5.0, size=shape), dtype=np.float64)
    if dist_name == "rare_event":
        # Mean 0.02
        return np.asarray(rng.beta(0.5, 24.5, size=shape), dtype=np.float64)
    if dist_name == "ultra_rare":
        # Mean 0.005
        return np.asarray(rng.beta(0.5, 99.5, size=shape), dtype=np.float64)
    raise ValueError(f"Unknown distribution: {dist_name!r}")


def _ci_dict(values: FloatArray) -> dict[str, float]:
    mean, lo, hi = mean_ci_t(values)
    return {"mean": mean, "ci95_lo": lo, "ci95_hi": hi}


def _rate_ci_dict(k: int, n: int) -> dict[str, Any]:
    lo, hi = clopper_pearson_ci(k, n, alpha=0.05)
    return {
        "count": int(k),
        "n": int(n),
        "rate": float(k / n),
        "ci95_lo": lo,
        "ci95_hi": hi,
    }


def run_study_a(
    *,
    r_replicates: int = 2000,
    seed: int = 2026121601,
) -> dict[str, Any]:
    """Study A: Finite-sample upward bias of binned ECE under H0 and model-ranking flips."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    sample_sizes = [100, 500, 2000, 10000]
    distributions = [
        "balanced_uniform",
        "balanced_sharp",
        "balanced_flat",
        "rare_event",
        "ultra_rare",
    ]
    fixed_bins = [5, 10, 15, 20, 50]

    bias_rows: list[dict[str, Any]] = []
    # Process in chunks to keep peak memory small even at n=10000
    for dist_name in distributions:
        for n in sample_sizes:
            cube_root_b = math.ceil(n ** (1.0 / 3.0))
            bin_specs: list[tuple[str, int]] = [(str(b), b) for b in fixed_bins]
            bin_specs.append(("cube_root", cube_root_b))

            chunk_size = 250 if n >= 2000 else 500
            # Pre-generate (R, n) in chunks and evaluate all bin specs on the SAME draws
            acc: dict[str, dict[str, list[FloatArray]]] = {
                label: {
                    "u_ece_l1": [],
                    "u_rmsce": [],
                    "u_mce": [],
                    "u_debiased_l2_sq": [],
                    "u_debiased_rmsce": [],
                    "u_nonempty": [],
                    "u_singleton": [],
                    "q_ece_l1": [],
                    "q_debiased_l2_sq": [],
                    "q_debiased_rmsce": [],
                    "ace_l1": [],
                    "mean_p": [],
                    "null_expected_l2_sq": [],
                }
                for label, _ in bin_specs
            }

            remaining = r_replicates
            while remaining > 0:
                c = min(chunk_size, remaining)
                remaining -= c
                p_batch = _sample_prob_dist(dist_name, (c, n), rng)
                y_batch = (rng.random((c, n)) < p_batch).astype(np.float64)
                mean_p_chunk = np.mean(p_batch, axis=1)

                order = np.argsort(p_batch, axis=1, kind="mergesort")
                rows_idx = np.arange(c, dtype=np.intp)[:, None]
                p_sorted = p_batch[rows_idx, order]
                y_sorted = y_batch[rows_idx, order]
                cs_y = np.zeros((c, n + 1), dtype=np.float64)
                cs_p = np.zeros((c, n + 1), dtype=np.float64)
                cs_var_p = np.zeros((c, n + 1), dtype=np.float64)
                np.cumsum(y_sorted, axis=1, out=cs_y[:, 1:])
                np.cumsum(p_sorted, axis=1, out=cs_p[:, 1:])
                np.cumsum(p_sorted * (1.0 - p_sorted), axis=1, out=cs_var_p[:, 1:])

                for label, b_cnt in bin_specs:
                    u_m, null_l2 = binned_metrics_from_sorted_batch(
                        p_sorted, cs_y, cs_p, cs_var_p, n_bins=b_cnt, strategy="uniform"
                    )
                    q_m, _ = binned_metrics_from_sorted_batch(
                        p_sorted, cs_y, cs_p, cs_var_p, n_bins=b_cnt, strategy="quantile"
                    )
                    a_m, _ = binned_metrics_from_sorted_batch(
                        p_sorted, cs_y, cs_p, cs_var_p, n_bins=b_cnt, strategy="equal_mass"
                    )

                    slot = acc[label]
                    slot["u_ece_l1"].append(u_m.ece_l1)
                    slot["u_rmsce"].append(u_m.rmsce)
                    slot["u_mce"].append(u_m.mce)
                    slot["u_debiased_l2_sq"].append(u_m.debiased_l2_sq)
                    slot["u_debiased_rmsce"].append(u_m.debiased_rmsce)
                    slot["u_nonempty"].append(u_m.n_nonempty.astype(np.float64))
                    slot["u_singleton"].append(u_m.n_singleton.astype(np.float64))
                    slot["q_ece_l1"].append(q_m.ece_l1)
                    slot["q_debiased_l2_sq"].append(q_m.debiased_l2_sq)
                    slot["q_debiased_rmsce"].append(q_m.debiased_rmsce)
                    slot["ace_l1"].append(a_m.ece_l1)
                    slot["mean_p"].append(mean_p_chunk)
                    slot["null_expected_l2_sq"].append(null_l2)

            for label, b_cnt in bin_specs:
                slot = acc[label]
                u_ece = np.concatenate(slot["u_ece_l1"])
                u_rmsce = np.concatenate(slot["u_rmsce"])
                u_mce = np.concatenate(slot["u_mce"])
                u_deb_sq = np.concatenate(slot["u_debiased_l2_sq"])
                u_deb_rms = np.concatenate(slot["u_debiased_rmsce"])
                u_ne = np.concatenate(slot["u_nonempty"])
                u_sg = np.concatenate(slot["u_singleton"])
                q_ece = np.concatenate(slot["q_ece_l1"])
                q_deb_sq = np.concatenate(slot["q_debiased_l2_sq"])
                q_deb_rms = np.concatenate(slot["q_debiased_rmsce"])
                ace_l1 = np.concatenate(slot["ace_l1"])
                mean_p = np.concatenate(slot["mean_p"])
                null_l2 = np.concatenate(slot["null_expected_l2_sq"])
                rel_ece = u_ece / np.maximum(mean_p, 1e-12)

                bias_rows.append(
                    {
                        "distribution": dist_name,
                        "n": n,
                        "bin_label": label,
                        "n_bins": b_cnt,
                        "replicates": r_replicates,
                        "mean_base_rate": float(np.mean(mean_p)),
                        "uniform_ece_l1": _ci_dict(u_ece),
                        "uniform_relative_ece_l1": _ci_dict(rel_ece),
                        "uniform_rmsce": _ci_dict(u_rmsce),
                        "uniform_mce": _ci_dict(u_mce),
                        "uniform_debiased_l2_sq": _ci_dict(u_deb_sq),
                        "uniform_debiased_rmsce": _ci_dict(u_deb_rms),
                        "uniform_null_expected_l2_sq": float(np.mean(null_l2)),
                        "uniform_mean_nonempty_bins": float(np.mean(u_ne)),
                        "uniform_mean_singleton_bins": float(np.mean(u_sg)),
                        "quantile_ece_l1": _ci_dict(q_ece),
                        "quantile_debiased_l2_sq": _ci_dict(q_deb_sq),
                        "quantile_debiased_rmsce": _ci_dict(q_deb_rms),
                        "equal_mass_ace_l1": _ci_dict(ace_l1),
                    }
                )

    # Part A2: Model ranking flips under naive binned ECE
    ranking_flips: list[dict[str, Any]] = []

    # Flip 1: Two perfectly calibrated models — Uniform(0,1) vs Beta(5,5) (flat)
    for n in (500, 2000):
        for b_cnt in (10, 20):
            p_sharp = rng.uniform(0.0, 1.0, size=(r_replicates, n))
            y_sharp = (rng.random((r_replicates, n)) < p_sharp).astype(np.float64)
            p_flat = rng.beta(5.0, 5.0, size=(r_replicates, n))
            y_flat = (rng.random((r_replicates, n)) < p_flat).astype(np.float64)

            m_sharp = binned_metrics_batch(y_sharp, p_sharp, n_bins=b_cnt, strategy="uniform")
            m_flat = binned_metrics_batch(y_flat, p_flat, n_bins=b_cnt, strategy="uniform")
            q_sharp = binned_metrics_batch(y_sharp, p_sharp, n_bins=b_cnt, strategy="quantile")
            q_flat = binned_metrics_batch(y_flat, p_flat, n_bins=b_cnt, strategy="quantile")

            # Flip = uniform ECE says flat calibrated model beats sharper calibrated model
            u_flip = int(np.sum(m_sharp.ece_l1 > m_flat.ece_l1))
            q_flip = int(np.sum(q_sharp.ece_l1 > q_flat.ece_l1))
            brier_sharp_wins = int(np.sum(m_sharp.brier < m_flat.brier))
            ranking_flips.append(
                {
                    "scenario": "both_calibrated_uniform_vs_flat_beta5",
                    "n": n,
                    "n_bins": b_cnt,
                    "model_a": "Uniform(0,1) calibrated (CE=0, Brier~0.167)",
                    "model_b": "Beta(5,5) calibrated (CE=0, Brier~0.227)",
                    "uniform_ece_prefers_flat": _rate_ci_dict(u_flip, r_replicates),
                    "quantile_ece_prefers_flat": _rate_ci_dict(q_flip, r_replicates),
                    "brier_prefers_sharp": _rate_ci_dict(brier_sharp_wins, r_replicates),
                    "mean_uniform_ece_a": float(np.mean(m_sharp.ece_l1)),
                    "mean_uniform_ece_b": float(np.mean(m_flat.ece_l1)),
                    "mean_brier_a": float(np.mean(m_sharp.brier)),
                    "mean_brier_b": float(np.mean(m_flat.brier)),
                }
            )

    # Flip 2: Bayes-optimal continuous model (CE=0) vs miscalibrated 2-level coarse model (CE=0.015)
    for n in (500, 2000):
        for b_cnt in (10, 20):
            q_true = rng.uniform(0.0, 1.0, size=(r_replicates, n))
            y_obs = (rng.random((r_replicates, n)) < q_true).astype(np.float64)
            p_perfect = q_true
            # Conditional means are 0.25 (q < 0.5) and 0.75 (q >= 0.5); shift by 0.015 -> CE = 0.015
            p_coarse_miscal = np.where(q_true < 0.5, 0.265, 0.735)

            m_perf = binned_metrics_batch(y_obs, p_perfect, n_bins=b_cnt, strategy="uniform")
            m_misc = binned_metrics_batch(y_obs, p_coarse_miscal, n_bins=b_cnt, strategy="uniform")

            u_flip = int(np.sum(m_perf.ece_l1 > m_misc.ece_l1))
            deb_flip = int(np.sum(m_perf.debiased_l2_sq > m_misc.debiased_l2_sq))
            brier_perf_wins = int(np.sum(m_perf.brier < m_misc.brier))
            ranking_flips.append(
                {
                    "scenario": "perfect_continuous_vs_miscalibrated_coarse",
                    "n": n,
                    "n_bins": b_cnt,
                    "model_a": "Bayes-optimal p=q (CE=0.000)",
                    "model_b": "2-level coarse miscalibrated (true CE=0.015)",
                    "uniform_ece_prefers_miscalibrated": _rate_ci_dict(u_flip, r_replicates),
                    "debiased_l2_sq_prefers_miscalibrated": _rate_ci_dict(deb_flip, r_replicates),
                    "brier_prefers_perfect": _rate_ci_dict(brier_perf_wins, r_replicates),
                    "mean_uniform_ece_a": float(np.mean(m_perf.ece_l1)),
                    "mean_uniform_ece_b": float(np.mean(m_misc.ece_l1)),
                    "mean_debiased_l2_sq_a": float(np.mean(m_perf.debiased_l2_sq)),
                    "mean_debiased_l2_sq_b": float(np.mean(m_misc.debiased_l2_sq)),
                    "mean_brier_a": float(np.mean(m_perf.brier)),
                    "mean_brier_b": float(np.mean(m_misc.brier)),
                }
            )

    # Flip 3: Rounding/discretization trap — exact p=q vs rounded np.round(q, 1) under B=20, 50
    for n in (500, 2000):
        for b_cnt in (20, 50):
            q_true = rng.uniform(0.0, 1.0, size=(r_replicates, n))
            y_obs = (rng.random((r_replicates, n)) < q_true).astype(np.float64)
            p_exact = q_true
            p_rounded = np.round(q_true, 1)

            m_ex = binned_metrics_batch(y_obs, p_exact, n_bins=b_cnt, strategy="uniform")
            m_rd = binned_metrics_batch(y_obs, p_rounded, n_bins=b_cnt, strategy="uniform")

            u_flip = int(np.sum(m_ex.ece_l1 > m_rd.ece_l1))
            brier_ex_wins = int(np.sum(m_ex.brier < m_rd.brier))
            ranking_flips.append(
                {
                    "scenario": "exact_continuous_vs_rounded_1dp",
                    "n": n,
                    "n_bins": b_cnt,
                    "model_a": "Exact calibrated p=q (CE=0)",
                    "model_b": "Rounded to 0.1 grid (discretized)",
                    "uniform_ece_prefers_rounded": _rate_ci_dict(u_flip, r_replicates),
                    "brier_prefers_exact": _rate_ci_dict(brier_ex_wins, r_replicates),
                    "mean_uniform_ece_a": float(np.mean(m_ex.ece_l1)),
                    "mean_uniform_ece_b": float(np.mean(m_rd.ece_l1)),
                    "mean_nonempty_a": float(np.mean(m_ex.n_nonempty)),
                    "mean_nonempty_b": float(np.mean(m_rd.n_nonempty)),
                    "mean_brier_a": float(np.mean(m_ex.brier)),
                    "mean_brier_b": float(np.mean(m_rd.brier)),
                }
            )

    return {
        "study": "study_a_bias_and_ranking",
        "seed": seed,
        "replicates": r_replicates,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "bias_grid": bias_rows,
        "ranking_flips": ranking_flips,
    }


def run_study_b(*, seed: int = 2026121602) -> dict[str, Any]:
    """Study B: Differential library audit and bin-boundary / tie / decomposition traps."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 1. Exact agreement audit across 3 realistic datasets (honest null check for accurate APIs)
    datasets: dict[str, tuple[FloatArray, FloatArray]] = {}

    p_cont = rng.uniform(0.01, 0.99, size=400)
    y_cont = (rng.random(400) < p_cont).astype(np.float64)
    datasets["continuous_balanced_n400"] = (y_cont, p_cont)

    p_rare = rng.beta(0.5, 24.5, size=500)
    y_rare = (rng.random(500) < p_rare).astype(np.float64)
    datasets["rare_event_n500"] = (y_rare, p_rare)

    # Heavily tied dataset (simulates pruned decision tree / quantized model)
    tie_levels = np.array([0.05, 0.25, 0.50, 0.80, 0.95], dtype=np.float64)
    tie_probs = np.array([0.45, 0.20, 0.15, 0.10, 0.10], dtype=np.float64)
    p_tied = rng.choice(tie_levels, size=500, p=tie_probs)
    # Slightly miscalibrated at 0.05 and 0.95 so ECE is clearly nonzero
    q_tied = np.clip(p_tied + np.where(p_tied < 0.1, 0.02, -0.05), 0.0, 1.0)
    y_tied = (rng.random(500) < q_tied).astype(np.float64)
    datasets["tied_tree_n500"] = (y_tied, p_tied)

    library_agreement: list[dict[str, Any]] = []
    unweighted_traps: list[dict[str, Any]] = []

    for name, (y_arr, p_arr) in datasets.items():
        bi = audit_sklearn_brier_and_isotonic(y_arr, p_arr)
        sk_u = audit_sklearn_calibration_curve(y_arr, p_arr, n_bins=10, strategy="uniform")
        sk_q = audit_sklearn_calibration_curve(y_arr, p_arr, n_bins=10, strategy="quantile")

        library_agreement.append(
            {
                "dataset": name,
                "n": int(y_arr.size),
                "brier_exact": bi.brier_exact,
                "brier_sklearn": bi.brier_sklearn,
                "brier_abs_diff": bi.brier_abs_diff,
                "corp_ece_l1_exact": bi.corp_ece_l1_exact,
                "corp_ece_l1_sklearn_iso": bi.corp_ece_l1_sklearn_iso,
                "corp_ece_l1_abs_diff": bi.corp_ece_l1_abs_diff,
                "corp_mcb_exact": bi.corp_mcb_exact,
                "corp_mcb_sklearn_iso": bi.corp_mcb_sklearn_iso,
                "corp_mcb_abs_diff": bi.corp_mcb_abs_diff,
                "isotonic_max_abs_diff_probs": bi.max_abs_diff_recalibrated_probs,
                "sklearn_uniform_max_diff_prob_true": sk_u.max_abs_diff_prob_true,
                "sklearn_uniform_max_diff_prob_pred": sk_u.max_abs_diff_prob_pred,
                "sklearn_quantile_max_diff_prob_true": sk_q.max_abs_diff_prob_true,
                "sklearn_quantile_max_diff_prob_pred": sk_q.max_abs_diff_prob_pred,
            }
        )

        for res in (sk_u, sk_q):
            ratio = (
                res.sklearn_unweighted_ece_l1 / res.exact_weighted_ece_l1
                if res.exact_weighted_ece_l1 > 0
                else float("nan")
            )
            unweighted_traps.append(
                {
                    "dataset": name,
                    "strategy": res.strategy,
                    "n_bins_requested": res.n_bins_requested,
                    "n_nonempty_returned": res.n_nonempty_sklearn,
                    "exact_weighted_ece_l1": res.exact_weighted_ece_l1,
                    "sklearn_unweighted_ece_l1": res.sklearn_unweighted_ece_l1,
                    "unweighted_minus_weighted": res.unweighted_minus_weighted_ece,
                    "unweighted_to_weighted_ratio": ratio,
                }
            )

    # 2. Trap B1: np.histogram(..., bins=np.linspace(0, 1, B+1)) float64 edge rounding bug
    # Simulate 10-tree (grid k/10) and 20-tree (grid k/20) Random Forest predicted probabilities
    histogram_bug_rows: list[dict[str, Any]] = []
    for n_bins in (10, 20):
        grid = np.array([k / n_bins for k in range(n_bins + 1)], dtype=np.float64)
        p_rf = rng.choice(grid, size=1000)
        # Mild deterministic miscalibration varying across bins so bin-merging shifts ECE
        q_rf = np.clip(p_rf + 0.08 * np.sin(2.0 * np.pi * p_rf), 0.0, 1.0)
        y_rf = (rng.random(1000) < q_rf).astype(np.float64)
        h_res = audit_numpy_histogram_uniform_ece(y_rf, p_rf, n_bins=n_bins)
        histogram_bug_rows.append(
            {
                "n_bins": n_bins,
                "grid_description": f"{{k/{n_bins} : k=0..{n_bins}}} (e.g. {n_bins}-tree RF)",
                "n_samples": 1000,
                "n_misbinned_samples": h_res.n_misbinned_samples,
                "misbinned_fraction": h_res.n_misbinned_samples / 1000.0,
                "n_nonempty_exact_left_closed": h_res.n_nonempty_exact_left_closed,
                "n_nonempty_numpy_histogram": h_res.n_nonempty_numpy_histogram,
                "empty_bins_exact": list(h_res.empty_bins_exact),
                "empty_bins_numpy_histogram": list(h_res.empty_bins_numpy_histogram),
                "exact_left_closed_ece_l1": h_res.exact_left_closed_ece_l1,
                "numpy_histogram_ece_l1": h_res.numpy_histogram_ece_l1,
                "abs_ece_diff_vs_exact_left": h_res.abs_ece_diff,
                "exact_right_closed_ece_l1": h_res.exact_right_closed_ece_l1,
                "right_vs_left_closed_ece_diff": h_res.right_vs_left_closed_ece_diff,
            }
        )

    # 3. Trap B3: Equal-mass ACE tie order-dependence
    y_tied_list = y_tied.astype(int).tolist()
    p_tied_strs = [f"{v:.2f}" for v in p_tied.tolist()]
    ace_in = adaptive_equal_mass_calibration_exact(
        y_tied_list, p_tied_strs, n_bins=10, tie_policy="input_order"
    )
    ace_avg = adaptive_equal_mass_calibration_exact(
        y_tied_list, p_tied_strs, n_bins=10, tie_policy="tie_averaged"
    )
    ace_min = adaptive_equal_mass_calibration_exact(
        y_tied_list, p_tied_strs, n_bins=10, tie_policy="adversarial_min"
    )
    ace_max = adaptive_equal_mass_calibration_exact(
        y_tied_list, p_tied_strs, n_bins=10, tie_policy="adversarial_max"
    )
    # Also draw 50 random permutations of the tied dataset to observe empirical spread
    perm_aces: list[float] = []
    for _ in range(50):
        perm = rng.permutation(len(y_tied_list))
        y_p = [y_tied_list[int(i)] for i in perm]
        p_p = [p_tied_strs[int(i)] for i in perm]
        perm_aces.append(
            float(
                adaptive_equal_mass_calibration_exact(
                    y_p, p_p, n_bins=10, tie_policy="input_order"
                ).ece_l1
            )
        )
    ace_tie_audit = {
        "dataset": "tied_tree_n500",
        "n_bins": 10,
        "input_order_ace_l1": float(ace_in.ece_l1),
        "tie_averaged_ace_l1": float(ace_avg.ece_l1),
        "adversarial_min_ace_l1": float(ace_min.ece_l1),
        "adversarial_max_ace_l1": float(ace_max.ece_l1),
        "adversarial_spread": float(abs(ace_max.ece_l1 - ace_min.ece_l1)),
        "random_perm_min_ace_l1": float(min(perm_aces)),
        "random_perm_max_ace_l1": float(max(perm_aces)),
        "random_perm_spread": float(max(perm_aces) - min(perm_aces)),
    }

    # 4. Trap B4: Murphy Brier decomposition within-bin discretization residual
    murphy_rows: list[dict[str, Any]] = []
    y_c_list = y_cont.astype(int).tolist()
    p_c_list = p_cont.tolist()
    m_uniq = murphy_brier_decomposition_exact(y_c_list, p_c_list, partition="unique")
    murphy_rows.append(
        {
            "partition": "unique",
            "n_bins": m_uniq.n_groups,
            "brier": float(m_uniq.brier),
            "reliability": float(m_uniq.reliability),
            "resolution": float(m_uniq.resolution),
            "uncertainty": float(m_uniq.uncertainty),
            "within_bin_discretization": float(m_uniq.within_bin_discretization),
            "naive_murphy_residual": float(m_uniq.naive_murphy_residual),
            "exact_identity_residual": float(m_uniq.identity_residual),
        }
    )
    for b_cnt in (5, 10, 20):
        m_bin = murphy_brier_decomposition_exact(
            y_c_list, p_c_list, partition="uniform", n_bins=b_cnt
        )
        murphy_rows.append(
            {
                "partition": f"uniform_B{b_cnt}",
                "n_bins": b_cnt,
                "brier": float(m_bin.brier),
                "reliability": float(m_bin.reliability),
                "resolution": float(m_bin.resolution),
                "uncertainty": float(m_bin.uncertainty),
                "within_bin_discretization": float(m_bin.within_bin_discretization),
                "naive_murphy_residual": float(m_bin.naive_murphy_residual),
                "exact_identity_residual": float(m_bin.identity_residual),
            }
        )

    return {
        "study": "study_b_boundary_and_library_audit",
        "seed": seed,
        "library_versions": installed_library_versions(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "library_exact_agreement": library_agreement,
        "sklearn_unweighted_traps": unweighted_traps,
        "numpy_histogram_linspace_bug": histogram_bug_rows,
        "ace_tie_order_dependence": ace_tie_audit,
        "murphy_within_bin_residual": murphy_rows,
    }


def _generate_study_c_sample(
    scen_name: str,
    g: np.random.Generator,
) -> tuple[FloatArray, FloatArray]:
    if scen_name == "null_balanced_n500":
        p = np.asarray(g.uniform(0.0, 1.0, size=500), dtype=np.float64)
        return (g.random(500) < p).astype(np.float64), p
    if scen_name == "null_balanced_n2000":
        p = np.asarray(g.uniform(0.0, 1.0, size=2000), dtype=np.float64)
        return (g.random(2000) < p).astype(np.float64), p
    if scen_name == "null_rare_n500":
        p = np.asarray(g.beta(0.5, 24.5, size=500), dtype=np.float64)
        return (g.random(500) < p).astype(np.float64), p
    if scen_name == "alt_overconfident_n500":
        q = np.asarray(g.uniform(0.02, 0.98, size=500), dtype=np.float64)
        p = _sigmoid(_logit(q) / 0.65)
        return (g.random(500) < q).astype(np.float64), p
    if scen_name == "alt_logit_shift_n500":
        z = np.asarray(g.normal(0.0, 1.2, size=500), dtype=np.float64)
        p = _sigmoid(z)
        q = _sigmoid(z - 0.35)
        return (g.random(500) < q).astype(np.float64), p
    if scen_name == "alt_nonmonotone_wave_n500":
        p = np.asarray(g.uniform(0.05, 0.95, size=500), dtype=np.float64)
        q = np.clip(p + 0.08 * np.sin(2.0 * np.pi * p), 0.01, 0.99)
        return (g.random(500) < q).astype(np.float64), p
    if scen_name == "alt_rare_miscal_n500":
        q = np.asarray(g.beta(0.5, 24.5, size=500), dtype=np.float64)
        p = np.clip(1.6 * q, 0.0, 0.999)
        return (g.random(500) < q).astype(np.float64), p
    raise ValueError(f"Unknown Study C scenario: {scen_name!r}")


def _run_study_c_scenario(
    args: tuple[str, str, int, int, int, float, np.random.SeedSequence],
) -> dict[str, Any]:
    scen_name, kind, n, r_replicates, n_resamples, alpha, child_seed = args
    rng = np.random.default_rng(child_seed)
    test_names = [
        "spiegelhalter_z",
        "hosmer_lemeshow_external",
        "hosmer_lemeshow_in_sample_g_minus_2",
        "null_bootstrap_ece_uniform",
        "debiased_l2_boot_uniform",
        "corp_isotonic_mcb",
    ]
    t_s = time.perf_counter()
    reject_counts = {name: 0 for name in test_names}
    degen_counts = {name: 0 for name in test_names}

    for _ in range(r_replicates):
        y, p = _generate_study_c_sample(scen_name, rng)
        r_sp = spiegelhalter_test(y, p, alpha=alpha)
        r_hl_ext = hosmer_lemeshow_test(y, p, n_bins=10, df_mode="external", alpha=alpha)
        r_hl_in = hosmer_lemeshow_test(y, p, n_bins=10, df_mode="in_sample_g_minus_2", alpha=alpha)
        r_null_ece = parametric_null_ece_test(
            y, p, n_bins=10, strategy="uniform", n_resamples=n_resamples, alpha=alpha, rng=rng
        )
        r_deb = debiased_l2_bootstrap_test(
            y, p, n_bins=10, strategy="uniform", n_resamples=n_resamples, alpha=alpha, rng=rng
        )
        r_corp = corp_isotonic_test(
            y, p, n_resamples=n_resamples, alpha=alpha, rng=rng, early_stop=True
        )

        for res in (r_sp, r_hl_ext, r_hl_in, r_null_ece, r_deb, r_corp):
            if res.reject:
                reject_counts[res.name] += 1
            if res.degenerate:
                degen_counts[res.name] += 1

    tests_out: dict[str, Any] = {}
    for name in test_names:
        d = _rate_ci_dict(reject_counts[name], r_replicates)
        d["degenerate_count"] = degen_counts[name]
        tests_out[name] = d

    return {
        "scenario": scen_name,
        "kind": kind,
        "n": n,
        "replicates": r_replicates,
        "elapsed_seconds": round(time.perf_counter() - t_s, 3),
        "tests": tests_out,
    }


def run_study_c(
    *,
    r_replicates: int = 2000,
    n_resamples: int = 199,
    alpha: float = 0.05,
    seed: int = 2026121603,
) -> dict[str, Any]:
    """Study C: Type I error & power audit of 6 calibration hypothesis tests."""
    t0 = time.perf_counter()
    scenarios: list[tuple[str, str, int]] = [
        ("null_balanced_n500", "null", 500),
        ("null_balanced_n2000", "null", 2000),
        ("null_rare_n500", "null", 500),
        ("alt_overconfident_n500", "alternative", 500),
        ("alt_logit_shift_n500", "alternative", 500),
        ("alt_nonmonotone_wave_n500", "alternative", 500),
        ("alt_rare_miscal_n500", "alternative", 500),
    ]
    child_seeds = np.random.SeedSequence(seed).spawn(len(scenarios))
    tasks = [
        (scen_name, kind, n, r_replicates, n_resamples, alpha, cs)
        for (scen_name, kind, n), cs in zip(scenarios, child_seeds, strict=True)
    ]

    max_workers = min(len(tasks), max(1, (os.cpu_count() or 2) // 2))
    if r_replicates >= 200 and max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            scenario_results = list(pool.map(_run_study_c_scenario, tasks))
    else:
        scenario_results = [_run_study_c_scenario(task) for task in tasks]

    return {
        "study": "study_c_hypothesis_tests",
        "seed": seed,
        "replicates": r_replicates,
        "n_resamples": n_resamples,
        "alpha": alpha,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "scenarios": scenario_results,
    }


def run_study_d(
    *,
    r_replicates: int = 2000,
    r_tuning: int = 500,
    seed: int = 2026121604,
) -> dict[str, Any]:
    """Study D: Brier vs ECE paradoxes and temperature-scaling artifacts."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Part D1: Sharp calibrated vs Constant base-rate vs Sharp slightly miscalibrated
    paradox_rows: list[dict[str, Any]] = []
    for n in (500, 2000):
        q_sharp = np.asarray(rng.beta(0.3, 0.3, size=(r_replicates, n)), dtype=np.float64)
        y_obs = (rng.random((r_replicates, n)) < q_sharp).astype(np.float64)

        p_const = np.full((r_replicates, n), 0.5, dtype=np.float64)
        p_sharp_cal = q_sharp
        p_sharp_miscal = _sigmoid(_logit(q_sharp) / 0.80)

        models = [
            ("constant_base_rate", p_const),
            ("sharp_calibrated", p_sharp_cal),
            ("sharp_mild_overconfident_T080", p_sharp_miscal),
        ]

        # Compute CORP MCB & DSC on first 200 replicates (fast & tight CI) and binned on all R
        n_corp = min(400, r_replicates)
        for m_name, p_mat in models:
            m10 = binned_metrics_batch(y_obs, p_mat, n_bins=10, strategy="uniform")
            m20 = binned_metrics_batch(y_obs, p_mat, n_bins=20, strategy="uniform")
            corp_mcb = np.empty(n_corp, dtype=np.float64)
            corp_dsc = np.empty(n_corp, dtype=np.float64)
            corp_ece = np.empty(n_corp, dtype=np.float64)
            for r in range(n_corp):
                c_res = corp_isotonic_fast(y_obs[r], p_mat[r])
                corp_mcb[r] = c_res.mcb
                corp_dsc[r] = c_res.dsc
                corp_ece[r] = c_res.ece_l1

            paradox_rows.append(
                {
                    "n": n,
                    "model": m_name,
                    "replicates": r_replicates,
                    "brier": _ci_dict(m10.brier),
                    "uniform_ece_l1_b10": _ci_dict(m10.ece_l1),
                    "uniform_ece_l1_b20": _ci_dict(m20.ece_l1),
                    "uniform_debiased_l2_sq_b10": _ci_dict(m10.debiased_l2_sq),
                    "corp_mcb": _ci_dict(corp_mcb),
                    "corp_dsc": _ci_dict(corp_dsc),
                    "corp_ece_l1": _ci_dict(corp_ece),
                }
            )

        # Head-to-head: how often constant base-rate beats sharp_calibrated on ECE
        m_const_10 = binned_metrics_batch(y_obs, p_const, n_bins=10, strategy="uniform")
        m_sharp_10 = binned_metrics_batch(y_obs, p_sharp_cal, n_bins=10, strategy="uniform")
        m_const_20 = binned_metrics_batch(y_obs, p_const, n_bins=20, strategy="uniform")
        m_sharp_20 = binned_metrics_batch(y_obs, p_sharp_cal, n_bins=20, strategy="uniform")
        paradox_rows.append(
            {
                "n": n,
                "model": "head_to_head_constant_vs_sharp_calibrated",
                "replicates": r_replicates,
                "ece_b10_constant_beats_sharp": _rate_ci_dict(
                    int(np.sum(m_const_10.ece_l1 < m_sharp_10.ece_l1)), r_replicates
                ),
                "ece_b20_constant_beats_sharp": _rate_ci_dict(
                    int(np.sum(m_const_20.ece_l1 < m_sharp_20.ece_l1)), r_replicates
                ),
                "brier_sharp_beats_constant": _rate_ci_dict(
                    int(np.sum(m_sharp_10.brier < m_const_10.brier)), r_replicates
                ),
            }
        )

    # Part D2: Temperature scaling sweep (overconfident vs intercept-shifted)
    temps = [0.5, 0.65, 0.8, 1.0, 1.25, 1.54, 2.0, 3.0]
    n_sweep = 20000
    z_base = np.asarray(rng.normal(0.0, 1.6, size=n_sweep), dtype=np.float64)

    # Regime 1: Pure overconfidence (true temperature = 1/0.65 ~ 1.5385)
    q_over = _sigmoid(z_base)
    logits_over = z_base / 0.65
    y_over = (rng.random(n_sweep) < q_over).astype(np.float64)

    # Regime 2: Pure intercept shift (logits shifted by +0.8, temperature = 1.0)
    q_shift = _sigmoid(z_base)
    logits_shift = z_base + 0.8
    y_shift = (rng.random(n_sweep) < q_shift).astype(np.float64)

    temp_sweep: list[dict[str, Any]] = []
    for regime_name, logits_raw, y_vec in (
        ("pure_overconfidence_true_T_1.54", logits_over, y_over),
        ("intercept_shift_plus_0.8", logits_shift, y_shift),
    ):
        for temp in temps:
            p_t = _sigmoid(logits_raw / temp)
            m15 = binned_metrics_batch(y_vec[None, :], p_t[None, :], n_bins=15, strategy="uniform")
            c_res = corp_isotonic_fast(y_vec, p_t)
            nll = float(
                -np.mean(
                    y_vec * np.log(np.clip(p_t, 1e-12, 1.0))
                    + (1.0 - y_vec) * np.log(np.clip(1.0 - p_t, 1e-12, 1.0))
                )
            )
            temp_sweep.append(
                {
                    "regime": regime_name,
                    "temperature": temp,
                    "n": n_sweep,
                    "brier": float(m15.brier[0]),
                    "nll": nll,
                    "uniform_ece_l1_b15": float(m15.ece_l1[0]),
                    "corp_mcb": c_res.mcb,
                    "corp_dsc": c_res.dsc,
                    "corp_ece_l1": c_res.ece_l1,
                    "n_nonempty_bins_b15": int(m15.n_nonempty[0]),
                }
            )

    # Part D3: Tuning temperature T on validation NLL/Brier vs validation binned ECE (B=15)
    # True data: overconfident logits with true optimal T* = 1.5
    t_grid = np.linspace(0.5, 3.0, 251)
    n_val = 400
    n_test = 2000
    t_hat_nll = np.empty(r_tuning, dtype=np.float64)
    t_hat_brier = np.empty(r_tuning, dtype=np.float64)
    t_hat_ece = np.empty(r_tuning, dtype=np.float64)
    test_brier_nll = np.empty(r_tuning, dtype=np.float64)
    test_brier_brier = np.empty(r_tuning, dtype=np.float64)
    test_brier_ece = np.empty(r_tuning, dtype=np.float64)
    test_mcb_nll = np.empty(r_tuning, dtype=np.float64)
    test_mcb_brier = np.empty(r_tuning, dtype=np.float64)
    test_mcb_ece = np.empty(r_tuning, dtype=np.float64)

    for r in range(r_tuning):
        z_v = np.asarray(rng.normal(0.0, 1.5, size=n_val), dtype=np.float64)
        q_v = _sigmoid(z_v)
        l_v = 1.5 * z_v
        y_v = (rng.random(n_val) < q_v).astype(np.float64)

        z_te = np.asarray(rng.normal(0.0, 1.5, size=n_test), dtype=np.float64)
        q_te = _sigmoid(z_te)
        l_te = 1.5 * z_te
        y_te = (rng.random(n_test) < q_te).astype(np.float64)

        def _nll_obj(t_val: float, lv: FloatArray = l_v, yv: FloatArray = y_v) -> float:
            pt = np.clip(_sigmoid(lv / t_val), 1e-12, 1.0 - 1e-12)
            return float(-np.mean(yv * np.log(pt) + (1.0 - yv) * np.log(1.0 - pt)))

        def _brier_obj(t_val: float, lv: FloatArray = l_v, yv: FloatArray = y_v) -> float:
            pt = _sigmoid(lv / t_val)
            return float(np.mean((pt - yv) ** 2))

        res_nll = minimize_scalar(_nll_obj, bounds=(0.5, 3.0), method="bounded")
        res_br = minimize_scalar(_brier_obj, bounds=(0.5, 3.0), method="bounded")

        # Grid search for discontinuous binned ECE (B=15)
        p_grid = _sigmoid(l_v[None, :] / t_grid[:, None])
        y_rep = np.broadcast_to(y_v[None, :], p_grid.shape)
        ece_vals = binned_metrics_batch(y_rep, p_grid, n_bins=15, strategy="uniform").ece_l1
        best_t_ece = float(t_grid[int(np.argmin(ece_vals))])

        t_n = float(res_nll.x)
        t_b = float(res_br.x)
        t_hat_nll[r] = t_n
        t_hat_brier[r] = t_b
        t_hat_ece[r] = best_t_ece

        for t_chosen, br_arr, mcb_arr in (
            (t_n, test_brier_nll, test_mcb_nll),
            (t_b, test_brier_brier, test_mcb_brier),
            (best_t_ece, test_brier_ece, test_mcb_ece),
        ):
            p_te = _sigmoid(l_te / t_chosen)
            c_te = corp_isotonic_fast(y_te, p_te)
            br_arr[r] = c_te.brier
            mcb_arr[r] = c_te.mcb

    tuning_summary = {
        "true_temperature": 1.5,
        "n_val": n_val,
        "n_test": n_test,
        "replicates": r_tuning,
        "nll_tuned": {
            "t_hat_mean": float(np.mean(t_hat_nll)),
            "t_hat_sd": float(np.std(t_hat_nll, ddof=1)),
            "t_hat_rmse": float(np.sqrt(np.mean((t_hat_nll - 1.5) ** 2))),
            "test_brier": _ci_dict(test_brier_nll),
            "test_corp_mcb": _ci_dict(test_mcb_nll),
        },
        "brier_tuned": {
            "t_hat_mean": float(np.mean(t_hat_brier)),
            "t_hat_sd": float(np.std(t_hat_brier, ddof=1)),
            "t_hat_rmse": float(np.sqrt(np.mean((t_hat_brier - 1.5) ** 2))),
            "test_brier": _ci_dict(test_brier_brier),
            "test_corp_mcb": _ci_dict(test_mcb_brier),
        },
        "ece_b15_tuned": {
            "t_hat_mean": float(np.mean(t_hat_ece)),
            "t_hat_sd": float(np.std(t_hat_ece, ddof=1)),
            "t_hat_rmse": float(np.sqrt(np.mean((t_hat_ece - 1.5) ** 2))),
            "test_brier": _ci_dict(test_brier_ece),
            "test_corp_mcb": _ci_dict(test_mcb_ece),
        },
        "nll_beats_ece_on_test_mcb": _rate_ci_dict(
            int(np.sum(test_mcb_nll < test_mcb_ece)), r_tuning
        ),
        "nll_beats_ece_on_test_brier": _rate_ci_dict(
            int(np.sum(test_brier_nll < test_brier_ece)), r_tuning
        ),
    }

    return {
        "study": "study_d_brier_paradoxes",
        "seed": seed,
        "replicates": r_replicates,
        "r_tuning": r_tuning,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "sharp_vs_constant_paradox": paradox_rows,
        "temperature_scaling_sweep": temp_sweep,
        "temperature_tuning_overfit": tuning_summary,
    }


def run_all_studies(
    results_dir: Path,
    *,
    r_replicates: int = 2000,
    n_resamples: int = 199,
    r_tuning: int = 500,
) -> dict[str, Any]:
    """Run Studies A-D and write deterministic JSON artifacts to ``results_dir``."""
    results_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    study_a = run_study_a(r_replicates=r_replicates)
    (results_dir / "study_a_bias_and_ranking.json").write_text(
        json.dumps(study_a, indent=2) + "\n", encoding="utf-8"
    )

    study_b = run_study_b()
    (results_dir / "study_b_boundary_and_library_audit.json").write_text(
        json.dumps(study_b, indent=2) + "\n", encoding="utf-8"
    )

    study_c = run_study_c(r_replicates=r_replicates, n_resamples=n_resamples)
    (results_dir / "study_c_hypothesis_tests.json").write_text(
        json.dumps(study_c, indent=2) + "\n", encoding="utf-8"
    )

    study_d = run_study_d(r_replicates=r_replicates, r_tuning=r_tuning)
    (results_dir / "study_d_brier_paradoxes.json").write_text(
        json.dumps(study_d, indent=2) + "\n", encoding="utf-8"
    )

    metadata: dict[str, Any] = {
        "python_version": platform.python_version(),
        "library_versions": installed_library_versions(),
        "replicates": r_replicates,
        "n_resamples": n_resamples,
        "r_tuning": r_tuning,
        "total_elapsed_seconds": round(time.perf_counter() - t_total, 3),
        "studies": {
            "study_a": study_a["elapsed_seconds"],
            "study_b": study_b["elapsed_seconds"],
            "study_c": study_c["elapsed_seconds"],
            "study_d": study_d["elapsed_seconds"],
        },
    }
    (results_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata
