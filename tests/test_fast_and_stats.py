"""Cross-validation tests for vectorized fast estimators and statistical calibration tests."""

from __future__ import annotations

import numpy as np
import pytest

from calcheck.exact import (
    adaptive_equal_mass_calibration_exact,
    corp_isotonic_calibration_exact,
    quantile_binned_calibration_exact,
    spiegelhalter_exact,
    uniform_binned_calibration_exact,
)
from calcheck.fast import (
    Strategy,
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


@pytest.mark.parametrize("strategy", ["uniform", "quantile", "equal_mass"])
def test_fast_binned_matches_exact_oracle(strategy: Strategy) -> None:
    rng = np.random.default_rng(123)
    p = rng.uniform(0.02, 0.98, size=120)
    y = (rng.random(120) < p).astype(np.float64)

    fast = binned_metrics_batch(y[None, :], p[None, :], n_bins=8, strategy=strategy)

    # Also verify pre-sorted O(R * B * log n) fast path matches exact oracle identically
    order = np.argsort(p, kind="mergesort")
    p_s = p[order][None, :]
    y_s = y[order][None, :]
    cs_y = np.zeros((1, p.size + 1), dtype=np.float64)
    cs_p = np.zeros((1, p.size + 1), dtype=np.float64)
    cs_v = np.zeros((1, p.size + 1), dtype=np.float64)
    np.cumsum(y_s, axis=1, out=cs_y[:, 1:])
    np.cumsum(p_s, axis=1, out=cs_p[:, 1:])
    np.cumsum(p_s * (1.0 - p_s), axis=1, out=cs_v[:, 1:])
    fast_sorted, null_l2 = binned_metrics_from_sorted_batch(
        p_s, cs_y, cs_p, cs_v, n_bins=8, strategy=strategy
    )

    y_list = y.astype(int).tolist()
    p_list = p.tolist()
    if strategy == "uniform":
        ex = uniform_binned_calibration_exact(
            y_list, p_list, n_bins=8, boundary_mode="right_closed"
        )
    elif strategy == "quantile":
        ex = quantile_binned_calibration_exact(
            y_list, p_list, n_bins=8, boundary_mode="right_closed"
        )
    else:
        ex = adaptive_equal_mass_calibration_exact(
            y_list, p_list, n_bins=8, tie_policy="input_order"
        )

    for res in (fast, fast_sorted):
        assert res.ece_l1[0] == pytest.approx(float(ex.ece_l1), abs=1e-13)
        assert res.ece_l2_sq[0] == pytest.approx(float(ex.ece_l2_sq), abs=1e-13)
        assert res.rmsce[0] == pytest.approx(ex.rmsce, abs=1e-13)
        assert res.mce[0] == pytest.approx(float(ex.mce), abs=1e-13)
        assert res.debiased_l2_sq[0] == pytest.approx(float(ex.debiased_l2_sq), abs=1e-13)
        assert res.debiased_rmsce[0] == pytest.approx(ex.debiased_rmsce, abs=1e-13)
        assert int(res.n_nonempty[0]) == ex.n_nonempty
        assert int(res.n_singleton[0]) == ex.n_singleton
    assert null_l2[0] == pytest.approx(float(ex.null_expected_l2_sq), abs=1e-13)


def test_corp_fast_matches_exact_with_ties() -> None:
    rng = np.random.default_rng(99)
    p = np.asarray(rng.choice([0.1, 0.25, 0.5, 0.75, 0.9], size=150), dtype=np.float64)
    y = (rng.random(150) < np.clip(p - 0.1, 0.0, 1.0)).astype(np.float64)

    fast = corp_isotonic_fast(y, p)
    ex = corp_isotonic_calibration_exact(y.astype(int).tolist(), p.tolist())

    assert fast.n_unique_probs == ex.n_unique_probs
    assert fast.n_blocks == ex.n_blocks
    assert fast.brier == pytest.approx(float(ex.brier), abs=1e-14)
    assert fast.mcb == pytest.approx(float(ex.mcb), abs=1e-14)
    assert fast.dsc == pytest.approx(float(ex.dsc), abs=1e-14)
    assert fast.unc == pytest.approx(float(ex.unc), abs=1e-14)
    assert fast.ece_l1 == pytest.approx(float(ex.ece_l1), abs=1e-14)
    assert fast.ece_l2_sq == pytest.approx(float(ex.ece_l2_sq), abs=1e-14)
    assert fast.rmsce == pytest.approx(ex.rmsce, abs=1e-14)


def test_intervals_and_spiegelhalter_match_exact() -> None:
    lo0, hi0 = clopper_pearson_ci(0, 100)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.05
    lo1, hi1 = clopper_pearson_ci(100, 100)
    assert hi1 == 1.0 and 0.95 < lo1 < 1.0
    lo_mid, hi_mid = clopper_pearson_ci(50, 100)
    assert lo_mid == pytest.approx(1.0 - hi_mid, abs=1e-12)

    m, m_lo, m_hi = mean_ci_t(np.array([1.0, 2.0, 3.0, 4.0]))
    assert m == pytest.approx(2.5) and m_lo < m < m_hi

    rng = np.random.default_rng(314)
    p = rng.uniform(0.05, 0.95, size=200)
    y = (rng.random(200) < p).astype(np.float64)
    ex = spiegelhalter_exact(y.astype(int).tolist(), p.tolist())
    fast = spiegelhalter_test(y, p)
    assert ex.z_stat is not None
    assert fast.statistic == pytest.approx(ex.z_stat, abs=1e-12)


def test_corp_early_stop_matches_full_resampling_bit_for_bit() -> None:
    """Prove exact early-stopping rejection decisions match full resampling 100%."""
    rng_data = np.random.default_rng(77)
    for idx in range(30):
        p = rng_data.uniform(0.05, 0.95, size=100)
        q = np.clip(p + (0.12 if idx % 2 == 0 else 0.0), 0.0, 1.0)
        y = (rng_data.random(100) < q).astype(np.float64)

        r_full = corp_isotonic_test(
            y,
            p,
            n_resamples=99,
            alpha=0.05,
            rng=np.random.default_rng(1000 + idx),
            early_stop=False,
        )
        r_fast = corp_isotonic_test(
            y, p, n_resamples=99, alpha=0.05, rng=np.random.default_rng(1000 + idx), early_stop=True
        )
        assert r_fast.reject == r_full.reject
        assert r_fast.statistic == pytest.approx(r_full.statistic, abs=1e-15)


def test_stat_tests_detect_strong_miscalibration() -> None:
    rng = np.random.default_rng(2026)
    p = rng.uniform(0.1, 0.9, size=500)
    # Strongly miscalibrated: flip slope/overconfidence
    q = np.clip(0.5 + 0.3 * (p - 0.5), 0.05, 0.95)
    y = (rng.random(500) < q).astype(np.float64)

    assert spiegelhalter_test(y, p).reject is True
    hl_ext = hosmer_lemeshow_test(y, p, df_mode="external")
    hl_in = hosmer_lemeshow_test(y, p, df_mode="in_sample_g_minus_2")
    assert hl_ext.reject is True
    assert hl_in.p_value < hl_ext.p_value
    assert parametric_null_ece_test(y, p, n_resamples=99, rng=rng).reject is True
    assert debiased_l2_bootstrap_test(y, p, n_resamples=99, rng=rng).reject is True
    assert corp_isotonic_test(y, p, n_resamples=99, rng=rng).reject is True
