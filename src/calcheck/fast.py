"""Vectorized NumPy/SciPy calibration estimators and statistical interval helpers.

Designed for fast, deterministic Monte Carlo studies (R >= 2000 replicates) while
cross-validating numerically against :mod:`calcheck.exact`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import isotonic_regression as scipy_isotonic_regression
from scipy.stats import beta as beta_dist
from scipy.stats import t as t_dist

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Strategy = Literal["uniform", "quantile", "equal_mass"]
BoundaryMode = Literal["right_closed", "left_closed"]


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson two-sided confidence interval for a binomial proportion."""
    if n <= 0:
        raise ValueError(f"n must be positive; got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must lie in [0, n]; got k={k}, n={n}")
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def mean_ci_t(values: FloatArray, alpha: float = 0.05) -> tuple[float, float, float]:
    """Sample mean and two-sided Student-t confidence interval (mean, lo, hi)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        raise ValueError("values must be non-empty")
    mean = float(np.mean(arr))
    if n == 1:
        return mean, mean, mean
    sd = float(np.std(arr, ddof=1))
    se = sd / np.sqrt(n)
    crit = float(t_dist.ppf(1.0 - alpha / 2.0, df=n - 1))
    half = crit * se
    return mean, mean - half, mean + half


@dataclass(frozen=True)
class BatchBinnedMetrics:
    """Vectorized binned calibration metrics across R Monte Carlo replicates."""

    ece_l1: FloatArray
    ece_l2_sq: FloatArray
    rmsce: FloatArray
    mce: FloatArray
    debiased_l2_sq: FloatArray
    debiased_rmsce: FloatArray
    brier: FloatArray
    n_nonempty: IntArray
    n_singleton: IntArray


def _aggregate_bin_ids_batch(
    y_batch: FloatArray,
    p_batch: FloatArray,
    binids: NDArray[np.intp],
    n_bins: int,
) -> BatchBinnedMetrics:
    r_count, n = y_batch.shape
    row_offsets = (np.arange(r_count, dtype=np.intp) * n_bins)[:, None]
    flat_idx = (binids + row_offsets).ravel()
    total_bins = r_count * n_bins

    counts = np.bincount(flat_idx, minlength=total_bins).reshape(r_count, n_bins)
    sum_y = np.bincount(flat_idx, weights=y_batch.ravel(), minlength=total_bins).reshape(
        r_count, n_bins
    )
    sum_p = np.bincount(flat_idx, weights=p_batch.ravel(), minlength=total_bins).reshape(
        r_count, n_bins
    )

    nonempty = counts > 0
    safe_counts = np.where(nonempty, counts, 1)
    mean_y = np.where(nonempty, sum_y / safe_counts, 0.0)
    mean_p = np.where(nonempty, sum_p / safe_counts, 0.0)

    diff = mean_y - mean_p
    abs_gap = np.abs(diff)
    sq_gap = diff * diff
    weights = counts.astype(np.float64) / float(n)

    ece_l1 = np.sum(weights * abs_gap, axis=1)
    ece_l2_sq = np.sum(weights * sq_gap, axis=1)
    rmsce = np.sqrt(np.maximum(ece_l2_sq, 0.0))
    mce = np.max(np.where(nonempty, abs_gap, 0.0), axis=1)

    ge2 = counts >= 2
    denom_ge2 = np.where(ge2, counts - 1, 1)
    var_corr = np.where(ge2, mean_y * (1.0 - mean_y) / denom_ge2, 0.0)
    debiased_l2_sq = np.sum(weights * (sq_gap - var_corr), axis=1)
    debiased_rmsce = np.sqrt(np.maximum(debiased_l2_sq, 0.0))

    brier = np.mean((y_batch - p_batch) ** 2, axis=1)
    n_nonempty = np.sum(nonempty, axis=1).astype(np.int64)
    n_singleton = np.sum(counts == 1, axis=1).astype(np.int64)

    return BatchBinnedMetrics(
        ece_l1=ece_l1,
        ece_l2_sq=ece_l2_sq,
        rmsce=rmsce,
        mce=mce,
        debiased_l2_sq=debiased_l2_sq,
        debiased_rmsce=debiased_rmsce,
        brier=brier,
        n_nonempty=n_nonempty,
        n_singleton=n_singleton,
    )


def binned_metrics_batch(
    y_true_batch: FloatArray,
    y_prob_batch: FloatArray,
    *,
    n_bins: int = 10,
    strategy: Strategy = "uniform",
    boundary_mode: BoundaryMode = "right_closed",
) -> BatchBinnedMetrics:
    """Compute binned calibration metrics over a batch of shape ``(R, n)``."""
    y_arr = np.asarray(y_true_batch, dtype=np.float64)
    p_arr = np.asarray(y_prob_batch, dtype=np.float64)
    if y_arr.ndim != 2 or p_arr.ndim != 2 or y_arr.shape != p_arr.shape:
        raise ValueError(f"Expected matching 2D arrays; got {y_arr.shape} and {p_arr.shape}")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1; got {n_bins}")

    r_count, n = y_arr.shape
    side: Literal["left", "right"] = "left" if boundary_mode == "right_closed" else "right"

    if strategy == "uniform":
        interior = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        binids = np.searchsorted(interior, p_arr, side=side)
        return _aggregate_bin_ids_batch(y_arr, p_arr, binids, n_bins)

    if strategy == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        all_interior = np.quantile(p_arr, qs, axis=1)  # shape (n_bins - 1, R)
        binids = np.empty((r_count, n), dtype=np.intp)
        for r in range(r_count):
            binids[r] = np.searchsorted(all_interior[:, r], p_arr[r], side=side)
        return _aggregate_bin_ids_batch(y_arr, p_arr, binids, n_bins)

    if strategy == "equal_mass":
        order = np.argsort(p_arr, axis=1, kind="mergesort")
        rows = np.arange(r_count)[:, None]
        p_sorted = p_arr[rows, order]
        y_sorted = y_arr[rows, order]
        base, rem = divmod(n, n_bins)
        bin_labels = np.empty(n, dtype=np.intp)
        pos = 0
        for b in range(n_bins):
            size = base + (1 if b < rem else 0)
            bin_labels[pos : pos + size] = b
            pos += size
        binids = np.broadcast_to(bin_labels[None, :], (r_count, n))
        return _aggregate_bin_ids_batch(y_sorted, p_sorted, binids, n_bins)

    raise ValueError(f"Unknown strategy: {strategy!r}")


def _metrics_from_cuts(
    cs_y: FloatArray,
    cs_p: FloatArray,
    cs_var_p: FloatArray,
    cuts: NDArray[np.intp],
) -> tuple[BatchBinnedMetrics, FloatArray]:
    """Compute binned calibration metrics and exact null E[ECE_L2^2 | p] from cumsums and cuts.

    ``cs_y``, ``cs_p``, ``cs_var_p`` have shape ``(R, n + 1)`` with leading zero column.
    ``cuts`` has shape ``(R, B + 1)`` with ``cuts[:, 0] == 0`` and ``cuts[:, -1] == n``.
    """
    r_count, n_plus_1 = cs_y.shape
    n = n_plus_1 - 1
    rows = np.arange(r_count, dtype=np.intp)[:, None]

    c_lo = cuts[:, :-1]
    c_hi = cuts[:, 1:]
    counts = c_hi - c_lo
    sum_y = cs_y[rows, c_hi] - cs_y[rows, c_lo]
    sum_p = cs_p[rows, c_hi] - cs_p[rows, c_lo]
    sum_var = cs_var_p[rows, c_hi] - cs_var_p[rows, c_lo]

    nonempty = counts > 0
    safe_counts = np.where(nonempty, counts, 1)
    mean_y = np.where(nonempty, sum_y / safe_counts, 0.0)
    mean_p = np.where(nonempty, sum_p / safe_counts, 0.0)

    diff = mean_y - mean_p
    abs_gap = np.abs(diff)
    sq_gap = diff * diff
    weights = counts.astype(np.float64) / float(n)

    ece_l1 = np.sum(weights * abs_gap, axis=1)
    ece_l2_sq = np.sum(weights * sq_gap, axis=1)
    rmsce = np.sqrt(np.maximum(ece_l2_sq, 0.0))
    mce = np.max(np.where(nonempty, abs_gap, 0.0), axis=1)

    ge2 = counts >= 2
    denom_ge2 = np.where(ge2, counts - 1, 1)
    var_corr = np.where(ge2, mean_y * (1.0 - mean_y) / denom_ge2, 0.0)
    debiased_l2_sq = np.sum(weights * (sq_gap - var_corr), axis=1)
    debiased_rmsce = np.sqrt(np.maximum(debiased_l2_sq, 0.0))

    # Brier computed from raw arrays is filled as zeros here if caller computes once per chunk
    brier = np.zeros(r_count, dtype=np.float64)
    n_nonempty = np.sum(nonempty, axis=1).astype(np.int64)
    n_singleton = np.sum(counts == 1, axis=1).astype(np.int64)
    null_expected_l2_sq = np.sum(
        np.where(nonempty, sum_var / (float(n) * safe_counts), 0.0), axis=1
    )

    return (
        BatchBinnedMetrics(
            ece_l1=ece_l1,
            ece_l2_sq=ece_l2_sq,
            rmsce=rmsce,
            mce=mce,
            debiased_l2_sq=debiased_l2_sq,
            debiased_rmsce=debiased_rmsce,
            brier=brier,
            n_nonempty=n_nonempty,
            n_singleton=n_singleton,
        ),
        null_expected_l2_sq,
    )


def binned_metrics_from_sorted_batch(
    p_sorted: FloatArray,
    cs_y: FloatArray,
    cs_p: FloatArray,
    cs_var_p: FloatArray,
    *,
    n_bins: int,
    strategy: Strategy,
) -> tuple[BatchBinnedMetrics, FloatArray]:
    """O(R * B * log n) exact right-closed binned metrics from pre-sorted ``p_sorted`` & cumsums."""
    r_count, n = p_sorted.shape
    cuts = np.empty((r_count, n_bins + 1), dtype=np.intp)
    cuts[:, 0] = 0
    cuts[:, -1] = n

    if strategy == "equal_mass":
        base, rem = divmod(n, n_bins)
        pos = 0
        for b in range(n_bins):
            pos += base + (1 if b < rem else 0)
            cuts[:, b + 1] = pos
        return _metrics_from_cuts(cs_y, cs_p, cs_var_p, cuts)

    if strategy == "uniform":
        interior = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        for r in range(r_count):
            cuts[r, 1:-1] = np.searchsorted(p_sorted[r], interior, side="right")
        return _metrics_from_cuts(cs_y, cs_p, cs_var_p, cuts)

    if strategy == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        pos_f = qs * float(n - 1)
        lo = np.floor(pos_f).astype(np.intp)
        hi = np.ceil(pos_f).astype(np.intp)
        frac = (pos_f - lo)[None, :]
        edges = p_sorted[:, lo] + frac * (p_sorted[:, hi] - p_sorted[:, lo])
        for r in range(r_count):
            cuts[r, 1:-1] = np.searchsorted(p_sorted[r], edges[r], side="right")
        return _metrics_from_cuts(cs_y, cs_p, cs_var_p, cuts)

    raise ValueError(f"Unknown strategy: {strategy!r}")


@dataclass(frozen=True)
class CorpFastResult:
    """Fast float64 CORP isotonic PAV calibration summary."""

    n: int
    n_unique_probs: int
    n_blocks: int
    brier: float
    brier_recalibrated: float
    mcb: float
    dsc: float
    unc: float
    ece_l1: float
    ece_l2_sq: float
    rmsce: float
    mce: float
    recalibrated_probs: FloatArray


def corp_isotonic_fast(y_true: FloatArray, y_prob: FloatArray) -> CorpFastResult:
    """Fast tie-aggregated PAV / CORP calibration using ``scipy.optimize.isotonic_regression``."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    n = y_arr.size
    if n == 0 or y_arr.shape != p_arr.shape:
        raise ValueError("y_true and y_prob must be non-empty 1D arrays of equal length")

    uniq_p, inv, counts = np.unique(p_arr, return_inverse=True, return_counts=True)
    sum_y = np.bincount(inv, weights=y_arr, minlength=uniq_p.size)
    mean_y = sum_y / counts.astype(np.float64)

    iso_res = scipy_isotonic_regression(mean_y, weights=counts.astype(np.float64), increasing=True)
    iso_vals = np.asarray(iso_res.x, dtype=np.float64)
    recal = iso_vals[inv]
    n_blocks = (
        int(len(iso_res.blocks) - 1)
        if hasattr(iso_res, "blocks")
        else int(np.unique(iso_vals).size)
    )

    brier = float(np.mean((p_arr - y_arr) ** 2))
    brier_recal = float(np.mean((recal - y_arr) ** 2))
    ybar = float(np.mean(y_arr))
    unc = ybar * (1.0 - ybar)
    mcb = max(0.0, brier - brier_recal)
    dsc = max(0.0, unc - brier_recal)
    diff = p_arr - recal
    ece_l1 = float(np.mean(np.abs(diff)))
    ece_l2_sq = float(np.mean(diff * diff))
    rmsce = float(np.sqrt(max(0.0, ece_l2_sq)))
    mce = float(np.max(np.abs(diff)))

    return CorpFastResult(
        n=n,
        n_unique_probs=int(uniq_p.size),
        n_blocks=n_blocks,
        brier=brier,
        brier_recalibrated=brier_recal,
        mcb=mcb,
        dsc=dsc,
        unc=unc,
        ece_l1=ece_l1,
        ece_l2_sq=ece_l2_sq,
        rmsce=rmsce,
        mce=mce,
        recalibrated_probs=recal,
    )
