"""Tests for exact rational calibration reference oracles in calcheck.exact."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from calcheck.exact import (
    adaptive_equal_mass_calibration_exact,
    corp_isotonic_calibration_exact,
    murphy_brier_decomposition_exact,
    quantile_binned_calibration_exact,
    spiegelhalter_exact,
    sqrt_float,
    to_fraction,
    uniform_binned_calibration_exact,
)


def test_uniform_exact_hand_worked_boundary_modes() -> None:
    """Exact hand-worked example contrasting right_closed vs left_closed at p = 0.5."""
    y = [0, 1, 1, 0]
    p = ["0.0", "0.5", "0.5", "1.0"]

    # B = 2 -> interior edge is 1/2
    # right_closed: bin 0 = [0, 1/2] gets (0.0, 0.5, 0.5) [y: 0,1,1];
    # bin 1 = (1/2, 1] gets (1.0) [y: 0]
    rc = uniform_binned_calibration_exact(y, p, n_bins=2, boundary_mode="right_closed")
    assert rc.bins[0].count == 3
    assert rc.bins[1].count == 1
    assert rc.bins[0].mean_prob == Fraction(1, 3)
    assert rc.bins[0].mean_true == Fraction(2, 3)
    assert rc.bins[1].mean_prob == Fraction(1)
    assert rc.bins[1].mean_true == Fraction(0)
    # ECE_L1 = (3/4)*|2/3 - 1/3| + (1/4)*|0 - 1| = 1/4 + 1/4 = 1/2
    assert rc.ece_l1 == Fraction(1, 2)
    assert rc.mce == Fraction(1)

    # left_closed: bin 0 = [0, 1/2) gets (0.0) [y: 0];
    # bin 1 = [1/2, 1] gets (0.5, 0.5, 1.0) [y: 1,1,0]
    lc = uniform_binned_calibration_exact(y, p, n_bins=2, boundary_mode="left_closed")
    assert lc.bins[0].count == 1
    assert lc.bins[1].count == 3
    assert lc.bins[0].mean_prob == Fraction(0)
    assert lc.bins[0].mean_true == Fraction(0)
    assert lc.bins[1].mean_prob == Fraction(2, 3)
    assert lc.bins[1].mean_true == Fraction(2, 3)
    assert lc.ece_l1 == Fraction(0)
    assert lc.ece_l2_sq == Fraction(0)
    assert lc.mce == Fraction(0)


def test_exact_bernoulli_enumeration_proves_null_l2_and_kumar_unbiasedness() -> None:
    """Exact 2^n enumeration over all binary outcomes proves closed-form null expectations.

    For constant-in-bin predictions under Y_i ~ Bernoulli(p_i):
    1. E[ECE_L2^2] == null_expected_l2_sq EXACTLY in Fraction arithmetic.
    2. E[debiased_l2_sq] == Fraction(0) EXACTLY in Fraction arithmetic.
    """
    # 2 bins of size 3 each, constant p within each bin -> n = 6 -> 2^6 = 64 exact outcomes
    p_exact = [
        Fraction(1, 5),
        Fraction(1, 5),
        Fraction(1, 5),
        Fraction(4, 5),
        Fraction(4, 5),
        Fraction(4, 5),
    ]
    exp_l2_sq = Fraction(0)
    exp_debiased = Fraction(0)
    null_formula: Fraction | None = None

    for y_tuple in product((0, 1), repeat=len(p_exact)):
        prob = Fraction(1)
        for yi, pi in zip(y_tuple, p_exact, strict=True):
            prob *= pi if yi == 1 else (Fraction(1) - pi)
        res = uniform_binned_calibration_exact(y_tuple, p_exact, n_bins=2)
        exp_l2_sq += prob * res.ece_l2_sq
        exp_debiased += prob * res.debiased_l2_sq
        null_formula = res.null_expected_l2_sq

    assert null_formula is not None
    assert exp_l2_sq == null_formula
    assert exp_debiased == Fraction(0)


def test_kumar_within_bin_variance_excess_exact() -> None:
    """Exact enumeration when p varies within a bin proves the exact Var_b(p)/(n_b - 1) excess."""
    # Single bin of size 3 with varying p_i: E[debiased_l2_sq] == -Var(p) / (n - 1)
    p_exact = [Fraction(1, 10), Fraction(3, 10), Fraction(5, 10)]
    n = len(p_exact)
    pbar = sum(p_exact, Fraction(0)) / n
    var_p = sum(((pi - pbar) ** 2 for pi in p_exact), Fraction(0)) / n

    exp_debiased = Fraction(0)
    exp_l2_sq = Fraction(0)
    null_formula: Fraction | None = None
    for y_tuple in product((0, 1), repeat=n):
        prob = Fraction(1)
        for yi, pi in zip(y_tuple, p_exact, strict=True):
            prob *= pi if yi == 1 else (Fraction(1) - pi)
        res = uniform_binned_calibration_exact(y_tuple, p_exact, n_bins=1)
        exp_l2_sq += prob * res.ece_l2_sq
        exp_debiased += prob * res.debiased_l2_sq
        null_formula = res.null_expected_l2_sq

    assert null_formula is not None
    assert exp_l2_sq == null_formula
    assert exp_debiased == -var_p / (n - 1)


def test_singleton_policies_in_kumar_debiased() -> None:
    y = [1, 0, 1]
    p = ["0.1", "0.8", "0.9"]  # B=2: bin 0 has 1 sample, bin 1 has 2 samples
    r_zero = uniform_binned_calibration_exact(y, p, n_bins=2, singleton_policy="zero_correction")
    r_omit = uniform_binned_calibration_exact(y, p, n_bins=2, singleton_policy="omit_singleton")
    assert r_zero.n_singleton == 1
    assert r_zero.debiased_l2_sq > r_omit.debiased_l2_sq
    with pytest.raises(ValueError, match="count 1"):
        uniform_binned_calibration_exact(y, p, n_bins=2, singleton_policy="strict")


def test_adaptive_equal_mass_tie_averaging_is_permutation_invariant() -> None:
    y = [0, 1, 0, 1, 1, 0, 1, 0]
    p = ["0.2", "0.2", "0.2", "0.2", "0.8", "0.8", "0.8", "0.8"]

    base = adaptive_equal_mass_calibration_exact(y, p, n_bins=4, tie_policy="tie_averaged")
    rng = np.random.default_rng(7)
    for _ in range(15):
        perm = rng.permutation(len(y))
        y_p = [y[int(i)] for i in perm]
        p_p = [p[int(i)] for i in perm]
        res = adaptive_equal_mass_calibration_exact(y_p, p_p, n_bins=4, tie_policy="tie_averaged")
        assert res.ece_l1 == base.ece_l1
        assert res.ece_l2_sq == base.ece_l2_sq

    # Adversarial orderings expose order-dependence when ties are not averaged
    a_min = adaptive_equal_mass_calibration_exact(y, p, n_bins=4, tie_policy="adversarial_min")
    a_max = adaptive_equal_mass_calibration_exact(y, p, n_bins=4, tie_policy="adversarial_max")
    assert a_min.ece_l1 != base.ece_l1 or a_max.ece_l1 != base.ece_l1


def test_murphy_exact_identities() -> None:
    rng = np.random.default_rng(11)
    p = [f"{v:.4f}" for v in rng.uniform(0.05, 0.95, size=60)]
    y = rng.integers(0, 2, size=60).tolist()

    m_uniq = murphy_brier_decomposition_exact(y, p, partition="unique")
    assert m_uniq.identity_residual == Fraction(0)
    assert m_uniq.naive_murphy_residual == Fraction(0)
    assert m_uniq.within_bin_discretization == Fraction(0)

    for part in ("uniform", "quantile", "equal_mass"):
        m_bin = murphy_brier_decomposition_exact(y, p, partition=part, n_bins=5)
        assert m_bin.identity_residual == Fraction(0)
        assert m_bin.naive_murphy_residual == m_bin.within_bin_discretization
        assert m_bin.within_bin_variance >= Fraction(0)


def test_corp_isotonic_exact_identities_and_monotonicity() -> None:
    # Includes ties and strong non-monotone violations
    p = ["0.1", "0.2", "0.2", "0.4", "0.6", "0.6", "0.8", "0.9"]
    y = [1, 1, 0, 0, 1, 0, 0, 1]
    res = corp_isotonic_calibration_exact(y, p)

    assert res.identity_residual == Fraction(0)
    assert res.mcb >= res.ece_l2_sq >= Fraction(0)
    assert res.cone_excess == res.mcb - res.ece_l2_sq
    assert res.cone_excess >= Fraction(0)
    assert res.dsc >= Fraction(0)

    # Recalibrated values must be non-decreasing in p and equal on tied p
    order = sorted(range(len(p)), key=lambda i: to_fraction(p[i]))
    for a, b in zip(order[:-1], order[1:], strict=True):
        assert res.recalibrated_probs[a] <= res.recalibrated_probs[b]
        if to_fraction(p[a]) == to_fraction(p[b]):
            assert res.recalibrated_probs[a] == res.recalibrated_probs[b]


def test_quantile_and_spiegelhalter_exact_and_validation() -> None:
    q = quantile_binned_calibration_exact(
        [0, 1, 0, 1, 1], ["0.1", "0.2", "0.5", "0.7", "0.9"], n_bins=2
    )
    assert q.n == 5
    assert q.ece_l1 >= Fraction(0)

    sp = spiegelhalter_exact([0, 1, 1, 0], ["0.1", "0.3", "0.8", "0.9"])
    assert sp.numerator == sp.n * (sp.brier - sp.expected_brier_null)
    assert sp.z_stat is not None

    sp_deg = spiegelhalter_exact([0, 1, 0, 1], ["0.5", "0.5", "0.5", "0.5"])
    assert sp_deg.variance_null == Fraction(0)
    assert sp_deg.z_stat is None

    assert sqrt_float(Fraction(9, 16)) == pytest.approx(0.75, abs=1e-15)

    with pytest.raises(ValueError, match="equal length"):
        uniform_binned_calibration_exact([0, 1], ["0.5"])
    with pytest.raises(ValueError, match="non-empty"):
        uniform_binned_calibration_exact([], [])
    with pytest.raises(ValueError, match="binary"):
        uniform_binned_calibration_exact([2], ["0.5"])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        uniform_binned_calibration_exact([1], ["1.2"])
