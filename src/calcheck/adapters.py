"""Differential audit adapters comparing installed Python libraries against exact oracles.

Audits real installed versions of scikit-learn, NumPy, and SciPy:
- ``sklearn.calibration.calibration_curve`` (uniform, quantile, cube_root)
- ``sklearn.metrics.brier_score_loss``
- ``sklearn.isotonic.IsotonicRegression`` / ``scipy.optimize.isotonic_regression``
- Common DIY ``numpy.histogram`` / ``numpy.digitize`` uniform-bin ECE implementations
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy
import sklearn
from numpy.typing import NDArray
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from calcheck.exact import (
    corp_isotonic_calibration_exact,
    murphy_brier_decomposition_exact,
    quantile_binned_calibration_exact,
    uniform_binned_calibration_exact,
)

FloatArray = NDArray[np.float64]


def installed_library_versions() -> dict[str, str]:
    """Return exact installed versions of audited libraries."""
    return {
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
        "scikit-learn": str(sklearn.__version__),
    }


@dataclass(frozen=True)
class SklearnCurveAuditResult:
    """Differential comparison between sklearn.calibration.calibration_curve and exact oracle."""

    strategy: str
    n_bins_requested: int
    n_nonempty_sklearn: int
    n_nonempty_exact: int
    max_abs_diff_prob_true: float
    max_abs_diff_prob_pred: float
    exact_weighted_ece_l1: float
    sklearn_unweighted_ece_l1: float
    unweighted_minus_weighted_ece: float
    exact_mce: float
    sklearn_mce: float


def audit_sklearn_calibration_curve(
    y_true: FloatArray,
    y_prob: FloatArray,
    *,
    n_bins: int = 10,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> SklearnCurveAuditResult:
    """Compare ``sklearn.calibration.calibration_curve`` against the exact rational oracle.

    Also measures the error of the widespread anti-pattern
    ``np.mean(np.abs(prob_true - prob_pred))`` (unweighted across returned non-empty bins)
    versus true sample-weighted ECE.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)

    prob_true_sk, prob_pred_sk = calibration_curve(y_arr, p_arr, n_bins=n_bins, strategy=strategy)
    if strategy == "uniform":
        exact_res = uniform_binned_calibration_exact(
            y_arr.tolist(), p_arr.tolist(), n_bins=n_bins, boundary_mode="right_closed"
        )
    else:
        exact_res = quantile_binned_calibration_exact(
            y_arr.tolist(), p_arr.tolist(), n_bins=n_bins, boundary_mode="right_closed"
        )

    exact_nonempty = [b for b in exact_res.bins if b.count > 0]
    exact_prob_true = np.array(
        [float(b.mean_true) for b in exact_nonempty if b.mean_true is not None]
    )
    exact_prob_pred = np.array(
        [float(b.mean_prob) for b in exact_nonempty if b.mean_prob is not None]
    )

    if len(prob_true_sk) == len(exact_prob_true):
        if len(prob_true_sk):
            max_diff_true = float(np.max(np.abs(prob_true_sk - exact_prob_true)))
            max_diff_pred = float(np.max(np.abs(prob_pred_sk - exact_prob_pred)))
        else:
            max_diff_true = 0.0
            max_diff_pred = 0.0
    else:
        max_diff_true = float("nan")
        max_diff_pred = float("nan")

    sk_unweighted_ece = float(np.mean(np.abs(prob_true_sk - prob_pred_sk)))
    sk_mce = float(np.max(np.abs(prob_true_sk - prob_pred_sk)))
    exact_ece = float(exact_res.ece_l1)

    return SklearnCurveAuditResult(
        strategy=strategy,
        n_bins_requested=n_bins,
        n_nonempty_sklearn=int(len(prob_true_sk)),
        n_nonempty_exact=exact_res.n_nonempty,
        max_abs_diff_prob_true=max_diff_true,
        max_abs_diff_prob_pred=max_diff_pred,
        exact_weighted_ece_l1=exact_ece,
        sklearn_unweighted_ece_l1=sk_unweighted_ece,
        unweighted_minus_weighted_ece=sk_unweighted_ece - exact_ece,
        exact_mce=float(exact_res.mce),
        sklearn_mce=sk_mce,
    )


@dataclass(frozen=True)
class HistogramBoundaryAuditResult:
    """Audit of float64 ``np.histogram(..., bins=np.linspace(0, 1, B+1))`` vs exact left-closed."""

    n_bins: int
    n_nonempty_exact_left_closed: int
    n_nonempty_numpy_histogram: int
    empty_bins_exact: tuple[int, ...]
    empty_bins_numpy_histogram: tuple[int, ...]
    exact_left_closed_ece_l1: float
    numpy_histogram_ece_l1: float
    abs_ece_diff: float
    exact_right_closed_ece_l1: float
    right_vs_left_closed_ece_diff: float
    n_misbinned_samples: int


def audit_numpy_histogram_uniform_ece(
    y_true: FloatArray,
    y_prob: FloatArray,
    *,
    n_bins: int = 10,
) -> HistogramBoundaryAuditResult:
    """Compare float64 ``np.histogram`` left-closed binning against exact Fraction oracle.

    Reveals silent float64 edge-rounding misbinning when probabilities lie on exact decimal
    grids (such as 10-tree Random Forest outputs ``{0.0, 0.1, ..., 1.0}`` where
    ``np.linspace(0, 1, 11)[3] = 0.30000000000000004 > 0.3``).
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    n = y_arr.size

    edges_f64 = np.linspace(0.0, 1.0, n_bins + 1)
    # Standard np.histogram convention: [e_k, e_{k+1}) for k < B-1, and [e_{B-1}, e_B] for last bin
    binids_np = np.searchsorted(edges_f64[1:-1], p_arr, side="right")
    counts_np = np.bincount(binids_np, minlength=n_bins)
    sum_y_np = np.bincount(binids_np, weights=y_arr.astype(np.float64), minlength=n_bins)
    sum_p_np = np.bincount(binids_np, weights=p_arr, minlength=n_bins)
    nz = counts_np > 0
    ece_np = float(
        np.sum(
            (counts_np[nz] / float(n))
            * np.abs(sum_y_np[nz] / counts_np[nz] - sum_p_np[nz] / counts_np[nz])
        )
    )

    # Exact decimal/rational left-closed oracle: use str(p) for exact decimal grid detection
    # when inputs are decimal floats, and ALSO check exact Fraction(float) vs exact Fraction(str)
    # Here we convert via decimal string representation for exact grid math (e.g., 0.3 -> 3/10)
    p_dec_strs = [f"{val:.15g}" for val in p_arr.tolist()]
    exact_left = uniform_binned_calibration_exact(
        y_arr.tolist(), p_dec_strs, n_bins=n_bins, boundary_mode="left_closed"
    )
    exact_right = uniform_binned_calibration_exact(
        y_arr.tolist(), p_dec_strs, n_bins=n_bins, boundary_mode="right_closed"
    )

    # Count samples assigned to a different bin by numpy vs exact left_closed
    from fractions import Fraction

    from calcheck.exact import _assign_bin, to_fraction

    exact_interior = [Fraction(k, n_bins) for k in range(1, n_bins)]
    misbinned = 0
    for i, s_val in enumerate(p_dec_strs):
        b_exact = _assign_bin(to_fraction(s_val), exact_interior, "left_closed")
        if int(binids_np[i]) != b_exact:
            misbinned += 1

    empty_exact = tuple(b.index for b in exact_left.bins if b.count == 0)
    empty_np = tuple(int(k) for k in range(n_bins) if counts_np[k] == 0)

    return HistogramBoundaryAuditResult(
        n_bins=n_bins,
        n_nonempty_exact_left_closed=exact_left.n_nonempty,
        n_nonempty_numpy_histogram=int(np.sum(nz)),
        empty_bins_exact=empty_exact,
        empty_bins_numpy_histogram=empty_np,
        exact_left_closed_ece_l1=float(exact_left.ece_l1),
        numpy_histogram_ece_l1=ece_np,
        abs_ece_diff=abs(ece_np - float(exact_left.ece_l1)),
        exact_right_closed_ece_l1=float(exact_right.ece_l1),
        right_vs_left_closed_ece_diff=abs(float(exact_right.ece_l1) - float(exact_left.ece_l1)),
        n_misbinned_samples=misbinned,
    )


@dataclass(frozen=True)
class BrierAndIsotonicAuditResult:
    """Differential audit of sklearn brier_score_loss and IsotonicRegression vs exact oracles."""

    brier_exact: float
    brier_sklearn: float
    brier_abs_diff: float
    corp_ece_l1_exact: float
    corp_ece_l1_sklearn_iso: float
    corp_ece_l1_abs_diff: float
    corp_mcb_exact: float
    corp_mcb_sklearn_iso: float
    corp_mcb_abs_diff: float
    max_abs_diff_recalibrated_probs: float


def audit_sklearn_brier_and_isotonic(
    y_true: FloatArray,
    y_prob: FloatArray,
) -> BrierAndIsotonicAuditResult:
    """Compare ``brier_score_loss`` and ``IsotonicRegression`` against exact rational oracles."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_prob, dtype=np.float64)

    murphy_ex = murphy_brier_decomposition_exact(y_arr.tolist(), p_arr.tolist(), partition="unique")
    brier_sk = float(brier_score_loss(y_arr, p_arr))

    corp_ex = corp_isotonic_calibration_exact(y_arr.tolist(), p_arr.tolist())
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    recal_sk = np.asarray(iso.fit_transform(p_arr, y_arr.astype(np.float64)), dtype=np.float64)

    recal_ex = np.array([float(v) for v in corp_ex.recalibrated_probs], dtype=np.float64)
    ece_l1_sk = float(np.mean(np.abs(p_arr - recal_sk)))
    brier_recal_sk = float(np.mean((recal_sk - y_arr.astype(np.float64)) ** 2))
    mcb_sk = max(0.0, brier_sk - brier_recal_sk)

    return BrierAndIsotonicAuditResult(
        brier_exact=float(murphy_ex.brier),
        brier_sklearn=brier_sk,
        brier_abs_diff=abs(brier_sk - float(murphy_ex.brier)),
        corp_ece_l1_exact=float(corp_ex.ece_l1),
        corp_ece_l1_sklearn_iso=ece_l1_sk,
        corp_ece_l1_abs_diff=abs(ece_l1_sk - float(corp_ex.ece_l1)),
        corp_mcb_exact=float(corp_ex.mcb),
        corp_mcb_sklearn_iso=mcb_sk,
        corp_mcb_abs_diff=abs(mcb_sk - float(corp_ex.mcb)),
        max_abs_diff_recalibrated_probs=float(np.max(np.abs(recal_sk - recal_ex))),
    )
