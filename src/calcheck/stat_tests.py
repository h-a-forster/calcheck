"""Statistical calibration hypothesis tests for Type I error and power audits.

Implements:
- Spiegelhalter (1986) Z-test (analytical normal approximation)
- Hosmer-Lemeshow goodness-of-fit chi-squared test (both external df=G and in-sample df=G-2)
- Parametric null consistency-resampling test for binned ECE (L1)
- Nonparametric bootstrap CI test for Kumar et al. (2019) debiased squared L2 calibration error
- Isotonic PAV / CORP consistency-resampling calibration test (Dimitriadis et al. 2021)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import isotonic_regression as scipy_isotonic_regression
from scipy.stats import chi2, norm

from calcheck.fast import Strategy, binned_metrics_batch

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CalibrationTestResult:
    """Outcome of a single calibration hypothesis test."""

    name: str
    statistic: float
    p_value: float
    reject: bool
    alpha: float
    degenerate: bool = False


def spiegelhalter_test(
    y_true: FloatArray,
    y_prob: FloatArray,
    *,
    alpha: float = 0.05,
) -> CalibrationTestResult:
    """Two-sided Spiegelhalter (1986) Z-test for probabilistic calibration."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    num = float(np.sum((y - p) * (1.0 - 2.0 * p)))
    var = float(np.sum(((1.0 - 2.0 * p) ** 2) * p * (1.0 - p)))
    if var <= 0.0:
        return CalibrationTestResult(
            name="spiegelhalter_z",
            statistic=0.0,
            p_value=1.0,
            reject=False,
            alpha=alpha,
            degenerate=True,
        )
    z = num / float(np.sqrt(var))
    p_val = float(2.0 * norm.sf(abs(z)))
    return CalibrationTestResult(
        name="spiegelhalter_z",
        statistic=z,
        p_value=p_val,
        reject=bool(p_val < alpha),
        alpha=alpha,
        degenerate=False,
    )


def hosmer_lemeshow_test(
    y_true: FloatArray,
    y_prob: FloatArray,
    *,
    n_bins: int = 10,
    df_mode: Literal["external", "in_sample_g_minus_2"] = "external",
    alpha: float = 0.05,
) -> CalibrationTestResult:
    """Hosmer-Lemeshow goodness-of-fit chi-squared test on equal-mass deciles.

    Parameters
    ----------
    df_mode:
        ``"external"`` uses ``df = G_active`` (the correct asymptotic null distribution for
        a fixed/held-out model whose parameters were not fit on this sample).
        ``"in_sample_g_minus_2"`` uses ``df = max(1, G_active - 2)`` (the classic in-sample
        logistic regression formula, which inflates Type I error when misapplied to held-out
        predictions).
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    n = y.size
    order = np.argsort(p, kind="mergesort")
    y_s = y[order]
    p_s = p[order]

    base, rem = divmod(n, n_bins)
    stat = 0.0
    g_active = 0
    pos = 0
    for b in range(n_bins):
        size = base + (1 if b < rem else 0)
        if size == 0:
            continue
        ys_b = y_s[pos : pos + size]
        ps_b = p_s[pos : pos + size]
        pos += size
        obs_1 = float(np.sum(ys_b))
        exp_1 = float(np.sum(ps_b))
        pbar = exp_1 / float(size)
        denom = float(size) * pbar * (1.0 - pbar)
        if denom <= 0.0:
            continue
        g_active += 1
        stat += ((obs_1 - exp_1) ** 2) / denom

    if g_active == 0:
        return CalibrationTestResult(
            name=f"hosmer_lemeshow_{df_mode}",
            statistic=0.0,
            p_value=1.0,
            reject=False,
            alpha=alpha,
            degenerate=True,
        )

    df = g_active if df_mode == "external" else max(1, g_active - 2)
    p_val = float(chi2.sf(stat, df=df))
    return CalibrationTestResult(
        name=f"hosmer_lemeshow_{df_mode}",
        statistic=stat,
        p_value=p_val,
        reject=bool(p_val < alpha),
        alpha=alpha,
        degenerate=False,
    )


def parametric_null_ece_test(
    y_true: FloatArray,
    y_prob: FloatArray,
    *,
    n_bins: int = 10,
    strategy: Strategy = "uniform",
    n_resamples: int = 199,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> CalibrationTestResult:
    """Exact consistency-resampling test for binned ECE under H0: Y ~ Bernoulli(p)."""
    gen = rng if rng is not None else np.random.default_rng(0)
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    n = y.size

    obs = float(
        binned_metrics_batch(y[None, :], p[None, :], n_bins=n_bins, strategy=strategy).ece_l1[0]
    )

    if strategy == "uniform":
        interior = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        binids_1d = np.searchsorted(interior, p, side="left")
    elif strategy == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        interior = np.quantile(p, qs)
        binids_1d = np.searchsorted(interior, p, side="left")
    elif strategy == "equal_mass":
        order = np.argsort(p, kind="mergesort")
        binids_1d = np.empty(n, dtype=np.intp)
        base, rem = divmod(n, n_bins)
        pos = 0
        for b in range(n_bins):
            size = base + (1 if b < rem else 0)
            binids_1d[order[pos : pos + size]] = b
            pos += size
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    # Sort by bin once and aggregate each non-empty bin slice via np.add.reduceat (no BLAS overhead)
    order_b = np.argsort(binids_1d, kind="mergesort")
    bins_sorted = binids_1d[order_b]
    p_by_bin = p[order_b]
    _, starts, counts_ne = np.unique(bins_sorted, return_index=True, return_counts=True)
    counts_ne_f = counts_ne.astype(np.float64)
    mean_p_ne = np.add.reduceat(p_by_bin, starts) / counts_ne_f
    weights_ne = counts_ne_f / float(n)

    y_null = (gen.random((n_resamples, n)) < p_by_bin[None, :]).astype(np.int64)
    sum_y_ne = np.add.reduceat(y_null, starts, axis=1).astype(np.float64)
    mean_y_ne = sum_y_ne / counts_ne_f[None, :]
    null_stats = np.sum(weights_ne[None, :] * np.abs(mean_y_ne - mean_p_ne[None, :]), axis=1)

    # Plus-one Phipson-Smyth Monte Carlo p-value guarantees exact validity
    exceed = int(np.sum(null_stats >= obs - 1e-15))
    p_val = float((1 + exceed) / (n_resamples + 1))
    return CalibrationTestResult(
        name=f"null_bootstrap_ece_{strategy}",
        statistic=obs,
        p_value=p_val,
        reject=bool(p_val <= alpha),
        alpha=alpha,
        degenerate=False,
    )


def debiased_l2_bootstrap_test(
    y_true: FloatArray,
    y_prob: FloatArray,
    *,
    n_bins: int = 10,
    strategy: Strategy = "uniform",
    n_resamples: int = 199,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> CalibrationTestResult:
    """One-sided nonparametric case-bootstrap test for Kumar et al. debiased L2^2 > 0.

    Resamples pairs ``(y_i, p_i)`` with replacement and checks whether the lower
    ``alpha`` percentile of ``debiased_l2_sq`` exceeds 0 (i.e. fraction of bootstrap
    replicates with ``debiased_l2_sq <= 0`` is ``< alpha``).
    """
    gen = rng if rng is not None else np.random.default_rng(0)
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    n = y.size

    obs = float(
        binned_metrics_batch(
            y[None, :], p[None, :], n_bins=n_bins, strategy=strategy
        ).debiased_l2_sq[0]
    )
    idx = gen.integers(0, n, size=(n_resamples, n))
    if strategy == "uniform":
        from calcheck.fast import _aggregate_bin_ids_batch

        interior = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        binids_1d = np.searchsorted(interior, p, side="left")
        boot_vals = _aggregate_bin_ids_batch(y[idx], p[idx], binids_1d[idx], n_bins).debiased_l2_sq
    else:
        boot_vals = binned_metrics_batch(
            y[idx], p[idx], n_bins=n_bins, strategy=strategy
        ).debiased_l2_sq

    # One-sided bootstrap p-value: proportion of resamples <= 0
    p_val = float((1 + int(np.sum(boot_vals <= 0.0))) / (n_resamples + 1))
    reject = bool(float(np.quantile(boot_vals, alpha)) > 0.0)
    return CalibrationTestResult(
        name=f"debiased_l2_boot_{strategy}",
        statistic=obs,
        p_value=p_val,
        reject=reject,
        alpha=alpha,
        degenerate=False,
    )


def corp_isotonic_test(
    y_true: FloatArray,
    y_prob: FloatArray,
    *,
    n_resamples: int = 199,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
    early_stop: bool = False,
) -> CalibrationTestResult:
    """Dimitriadis et al. (2021) isotonic CORP MCB consistency-resampling test.

    Tests H0: Y ~ Bernoulli(p) using the exact Brier miscalibration component
    ``MCB = BS(p, y) - BS(PAV(y | p), y)`` with zero binning hyperparameters.
    """
    gen = rng if rng is not None else np.random.default_rng(0)
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    n = y.size

    uniq_p, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    n_uniq = uniq_p.size
    no_ties = n_uniq == n

    if no_ties:
        order_p = np.argsort(p, kind="mergesort")
        p_sorted = p[order_p]
        p_sorted_sq = p_sorted * p_sorted
        y_sorted = y[order_p]

        def _mcb_from_sorted(y_s: FloatArray) -> float:
            iso = np.asarray(
                scipy_isotonic_regression(y_s, increasing=True).x,
                dtype=np.float64,
            )
            diff_sq = float(np.sum(p_sorted_sq - iso * iso - 2.0 * y_s * (p_sorted - iso))) / float(
                n
            )
            return max(0.0, diff_sq)

        obs_mcb = _mcb_from_sorted(y_sorted)
        max_exceed_reject = int(np.floor(alpha * (n_resamples + 1) + 1e-12)) - 1
        exceed = 0
        ran = 0
        for m in range(n_resamples):
            y_null_s = (gen.random(n) < p_sorted).astype(np.float64)
            ran = m + 1
            if _mcb_from_sorted(y_null_s) >= obs_mcb - 1e-15:
                exceed += 1
                if early_stop and exceed > max_exceed_reject:
                    break
            elif early_stop and exceed + (n_resamples - ran) <= max_exceed_reject:
                break
    else:
        weights = counts.astype(np.float64)
        uniq_p_sq = uniq_p * uniq_p

        def _mcb_from_y(y_vec: FloatArray) -> float:
            sum_y = np.bincount(inv, weights=y_vec, minlength=n_uniq)
            mean_y = sum_y / weights
            iso = np.asarray(
                scipy_isotonic_regression(mean_y, weights=weights, increasing=True).x,
                dtype=np.float64,
            )
            diff_sq = float(
                np.sum(weights * (uniq_p_sq - iso * iso) - 2.0 * sum_y * (uniq_p - iso))
            ) / float(n)
            return max(0.0, diff_sq)

        obs_mcb = _mcb_from_y(y)
        max_exceed_reject = int(np.floor(alpha * (n_resamples + 1) + 1e-12)) - 1
        exceed = 0
        ran = 0
        for m in range(n_resamples):
            y_null = (gen.random(n) < p).astype(np.float64)
            ran = m + 1
            if _mcb_from_y(y_null) >= obs_mcb - 1e-15:
                exceed += 1
                if early_stop and exceed > max_exceed_reject:
                    break
            elif early_stop and exceed + (n_resamples - ran) <= max_exceed_reject:
                break

    p_val = (
        float((1 + exceed) / (ran + 1))
        if not early_stop
        else (0.0 if exceed <= max_exceed_reject else 1.0)
    )
    return CalibrationTestResult(
        name="corp_isotonic_mcb",
        statistic=obs_mcb,
        p_value=p_val,
        reject=bool(exceed <= max_exceed_reject),
        alpha=alpha,
        degenerate=False,
    )
