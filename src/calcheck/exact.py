"""Exact rational (fractions.Fraction) reference oracles for probabilistic calibration.

Every rational calibration quantity is computed without floating-point rounding error
using :class:`fractions.Fraction`. Irrational quantities (square roots such as RMSCE,
debiased RMSCE, and Spiegelhalter Z) are derived from exact rational numerators and
denominators via high-precision :class:`decimal.Decimal` arithmetic (50 decimal digits)
before final conversion to IEEE-754 float64.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from math import floor
from typing import Literal

NumberLike = int | float | str | Decimal | Fraction
BoundaryMode = Literal["right_closed", "left_closed"]
TiePolicy = Literal["input_order", "tie_averaged", "adversarial_max", "adversarial_min"]
SingletonPolicy = Literal["zero_correction", "omit_singleton", "strict"]


def to_fraction(value: NumberLike) -> Fraction:
    """Convert a numeric input to an exact :class:`fractions.Fraction`.

    For ``float`` inputs, ``Fraction(value)`` preserves the exact IEEE-754 binary64
    rational value (not its decimal print string), so comparisons against float64
    library outputs audit the exact numbers received by those libraries. Pass ``str``,
    ``Decimal``, or ``Fraction`` for exact decimal rationals such as ``"0.3"``.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, (int, str, Decimal, float)):
        return Fraction(value)
    raise TypeError(f"Unsupported numeric type for exact conversion: {type(value)!r}")


def sqrt_decimal(value: Fraction, precision: int = 50) -> Decimal:
    """Compute a high-precision Decimal square root of a non-negative Fraction."""
    if value < 0:
        raise ValueError(f"Cannot take square root of negative Fraction: {value}")
    if value == 0:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = precision
        return (Decimal(value.numerator) / Decimal(value.denominator)).sqrt()


def sqrt_float(value: Fraction, precision: int = 50) -> float:
    """Compute a correctly rounded float64 square root of a non-negative Fraction."""
    return float(sqrt_decimal(value, precision=precision))


def _validate_inputs(
    y_true: Sequence[int | bool],
    y_prob: Sequence[NumberLike],
) -> tuple[list[int], list[Fraction]]:
    if len(y_true) != len(y_prob):
        raise ValueError(
            f"y_true and y_prob must have equal length; got {len(y_true)} and {len(y_prob)}"
        )
    if len(y_true) == 0:
        raise ValueError("Inputs must be non-empty")

    ys: list[int] = []
    for y in y_true:
        yi = int(y)
        if yi not in (0, 1):
            raise ValueError(f"y_true must contain binary 0/1 labels; got {y!r}")
        ys.append(yi)

    ps: list[Fraction] = []
    zero = Fraction(0)
    one = Fraction(1)
    for p in y_prob:
        pf = to_fraction(p)
        if pf < zero or pf > one:
            raise ValueError(f"y_prob must lie in [0, 1]; got {p!r}")
        ps.append(pf)

    return ys, ps


@dataclass(frozen=True)
class BinStats:
    """Exact statistics for a single calibration bin."""

    index: int
    lower: Fraction
    upper: Fraction
    count: int
    mean_prob: Fraction | None
    mean_true: Fraction | None
    abs_gap: Fraction | None
    sq_gap: Fraction | None


@dataclass(frozen=True)
class BinnedCalibrationExact:
    """Exact rational summary of a binned calibration audit."""

    n: int
    n_bins: int
    n_nonempty: int
    n_singleton: int
    strategy: str
    boundary_mode: str
    edges: tuple[Fraction, ...]
    ece_l1: Fraction
    ece_l2_sq: Fraction
    rmsce: float
    mce: Fraction
    debiased_l2_sq: Fraction
    debiased_rmsce: float
    debiased_singleton_policy: SingletonPolicy
    null_expected_l2_sq: Fraction
    bins: tuple[BinStats, ...]


def _assign_bin(
    p: Fraction,
    interior_edges: Sequence[Fraction],
    boundary_mode: BoundaryMode,
) -> int:
    """Binary search matching right-closed (side='left') or left-closed (side='right')."""
    lo = 0
    hi = len(interior_edges)
    if boundary_mode == "right_closed":
        # First index where p <= edge: bins are [e0, e1], (e1, e2], ..., (e_{B-1}, e_B]
        while lo < hi:
            mid = (lo + hi) // 2
            if interior_edges[mid] < p:
                lo = mid + 1
            else:
                hi = mid
        return lo
    if boundary_mode == "left_closed":
        # First index where p < edge: bins are [e0, e1), [e1, e2), ..., [e_{B-1}, e_B]
        while lo < hi:
            mid = (lo + hi) // 2
            if interior_edges[mid] <= p:
                lo = mid + 1
            else:
                hi = mid
        return lo
    raise ValueError(f"Unknown boundary_mode: {boundary_mode!r}")


def _summarize_bins(
    ys: Sequence[int],
    ps: Sequence[Fraction],
    bin_indices: Sequence[int],
    edges: Sequence[Fraction],
    strategy: str,
    boundary_mode: str,
    singleton_policy: SingletonPolicy = "zero_correction",
) -> BinnedCalibrationExact:
    n_bins = len(edges) - 1
    buckets: list[list[int]] = [[] for _ in range(n_bins)]
    for i, b in enumerate(bin_indices):
        buckets[b].append(i)

    return _summarize_buckets(
        ys=ys,
        ps=ps,
        buckets=buckets,
        edges=edges,
        strategy=strategy,
        boundary_mode=boundary_mode,
        singleton_policy=singleton_policy,
    )


def _summarize_buckets(
    ys: Sequence[int | Fraction],
    ps: Sequence[Fraction],
    buckets: Sequence[Sequence[int]],
    edges: Sequence[Fraction],
    strategy: str,
    boundary_mode: str,
    singleton_policy: SingletonPolicy = "zero_correction",
) -> BinnedCalibrationExact:
    n = len(ys)
    n_bins = len(buckets)
    zero = Fraction(0)
    one = Fraction(1)

    bin_stats: list[BinStats] = []
    ece_l1 = zero
    ece_l2_sq = zero
    mce = zero
    debiased_l2_sq = zero
    null_expected_l2_sq = zero
    n_nonempty = 0
    n_singleton = 0

    for b_idx, idxs in enumerate(buckets):
        cnt = len(idxs)
        lo_edge = edges[b_idx]
        hi_edge = edges[b_idx + 1]
        if cnt == 0:
            bin_stats.append(
                BinStats(
                    index=b_idx,
                    lower=lo_edge,
                    upper=hi_edge,
                    count=0,
                    mean_prob=None,
                    mean_true=None,
                    abs_gap=None,
                    sq_gap=None,
                )
            )
            continue

        n_nonempty += 1
        sum_p = sum((ps[i] for i in idxs), zero)
        sum_y = sum((Fraction(ys[i]) for i in idxs), zero)
        mean_p = sum_p / cnt
        mean_y = sum_y / cnt
        abs_gap = abs(mean_y - mean_p)
        sq_gap = (mean_y - mean_p) ** 2
        weight = Fraction(cnt, n)

        ece_l1 += weight * abs_gap
        ece_l2_sq += weight * sq_gap
        if abs_gap > mce:
            mce = abs_gap

        # Exact E[ECE_L2^2 | Y_i ~ Bernoulli(p_i)] contribution:
        # (n_b / n) * (1 / n_b^2) * sum_{i in b} p_i * (1 - p_i)
        sum_var_p = sum((ps[i] * (one - ps[i]) for i in idxs), zero)
        null_expected_l2_sq += sum_var_p / (n * cnt)

        # Kumar et al. (2019) debiased squared L2 calibration error:
        # subtract (n_b / n) * ybar_b * (1 - ybar_b) / (n_b - 1)
        if cnt == 1:
            n_singleton += 1
            if singleton_policy == "strict":
                raise ValueError(
                    f"Bin {b_idx} has count 1; Kumar et al. (2019) variance correction "
                    "requires n_b >= 2."
                )
            if singleton_policy == "zero_correction":
                debiased_l2_sq += weight * sq_gap
            elif singleton_policy == "omit_singleton":
                pass
            else:
                raise ValueError(f"Unknown singleton_policy: {singleton_policy!r}")
        else:
            var_corr = mean_y * (one - mean_y) / (cnt - 1)
            debiased_l2_sq += weight * (sq_gap - var_corr)

        bin_stats.append(
            BinStats(
                index=b_idx,
                lower=lo_edge,
                upper=hi_edge,
                count=cnt,
                mean_prob=mean_p,
                mean_true=mean_y,
                abs_gap=abs_gap,
                sq_gap=sq_gap,
            )
        )

    debiased_clamped = debiased_l2_sq if debiased_l2_sq > zero else zero
    return BinnedCalibrationExact(
        n=n,
        n_bins=n_bins,
        n_nonempty=n_nonempty,
        n_singleton=n_singleton,
        strategy=strategy,
        boundary_mode=boundary_mode,
        edges=tuple(edges),
        ece_l1=ece_l1,
        ece_l2_sq=ece_l2_sq,
        rmsce=sqrt_float(ece_l2_sq),
        mce=mce,
        debiased_l2_sq=debiased_l2_sq,
        debiased_rmsce=sqrt_float(debiased_clamped),
        debiased_singleton_policy=singleton_policy,
        null_expected_l2_sq=null_expected_l2_sq,
        bins=tuple(bin_stats),
    )


def uniform_binned_calibration_exact(
    y_true: Sequence[int | bool],
    y_prob: Sequence[NumberLike],
    *,
    n_bins: int = 10,
    boundary_mode: BoundaryMode = "right_closed",
    custom_edges: Sequence[NumberLike] | None = None,
    singleton_policy: SingletonPolicy = "zero_correction",
) -> BinnedCalibrationExact:
    """Exact rational uniform-bin ECE (L1 & L2), MCE, and Kumar debiased L2 error.

    Parameters
    ----------
    y_true:
        Binary outcomes in ``{0, 1}``.
    y_prob:
        Predicted probabilities in ``[0, 1]``.
    n_bins:
        Number of equal-width bins ``[k/B, (k+1)/B]``. Ignored if ``custom_edges`` is given.
    boundary_mode:
        ``"right_closed"`` matches ``sklearn.calibration.calibration_curve`` (``[0, e1],
        (e1, e2], ..., (e_{B-1}, 1]``). ``"left_closed"`` matches exact mathematical
        ``numpy.histogram`` (``[0, e1), [e1, e2), ..., [e_{B-1}, 1]``).
    custom_edges:
        Optional explicit bin edges (length ``B + 1``) to audit float64 edges such as
        ``np.linspace(0.0, 1.0, n_bins + 1)`` exactly.
    singleton_policy:
        How Kumar's debiased L2 estimator treats bins with ``n_b == 1``:
        ``"zero_correction"`` (keep raw squared gap, 0 variance correction),
        ``"omit_singleton"`` (exclude singleton bins), or ``"strict"`` (raise).
    """
    ys, ps = _validate_inputs(y_true, y_prob)
    if custom_edges is not None:
        if len(custom_edges) < 2:
            raise ValueError("custom_edges must have at least 2 values")
        edges = [to_fraction(e) for e in custom_edges]
    else:
        if n_bins < 1:
            raise ValueError(f"n_bins must be >= 1; got {n_bins}")
        edges = [Fraction(k, n_bins) for k in range(n_bins + 1)]

    interior = edges[1:-1]
    bin_indices = [_assign_bin(p, interior, boundary_mode) for p in ps]
    return _summarize_bins(
        ys=ys,
        ps=ps,
        bin_indices=bin_indices,
        edges=edges,
        strategy="uniform",
        boundary_mode=boundary_mode,
        singleton_policy=singleton_policy,
    )


def exact_linear_quantile(sorted_vals: Sequence[Fraction], q: Fraction) -> Fraction:
    """Exact Hyndman-Fan Type 7 linear interpolation quantile (exact np.percentile)."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("sorted_vals must be non-empty")
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = floor(pos)
    hi = lo + 1 if pos > lo else lo
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def quantile_binned_calibration_exact(
    y_true: Sequence[int | bool],
    y_prob: Sequence[NumberLike],
    *,
    n_bins: int = 10,
    boundary_mode: BoundaryMode = "right_closed",
    singleton_policy: SingletonPolicy = "zero_correction",
) -> BinnedCalibrationExact:
    """Exact rational quantile-bin ECE (L1 & L2), MCE, and Kumar debiased L2 error.

    Uses exact Hyndman-Fan Type 7 linear-interpolation quantiles (matching
    ``sklearn.calibration.calibration_curve(..., strategy='quantile')`` when
    ``boundary_mode='right_closed'``).
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1; got {n_bins}")
    ys, ps = _validate_inputs(y_true, y_prob)
    sorted_ps = sorted(ps)
    edges = [exact_linear_quantile(sorted_ps, Fraction(k, n_bins)) for k in range(n_bins + 1)]
    interior = edges[1:-1]
    bin_indices = [_assign_bin(p, interior, boundary_mode) for p in ps]
    return _summarize_bins(
        ys=ys,
        ps=ps,
        bin_indices=bin_indices,
        edges=edges,
        strategy="quantile",
        boundary_mode=boundary_mode,
        singleton_policy=singleton_policy,
    )


def adaptive_equal_mass_calibration_exact(
    y_true: Sequence[int | bool],
    y_prob: Sequence[NumberLike],
    *,
    n_bins: int = 10,
    tie_policy: TiePolicy = "input_order",
    singleton_policy: SingletonPolicy = "zero_correction",
) -> BinnedCalibrationExact:
    """Exact rational Adaptive / Equal-Mass Calibration Error (ACE, Nixon et al. 2019).

    Sorts observations by ``y_prob`` and splits them into ``n_bins`` contiguous blocks of
    size ``n // B + 1`` (first ``n % B`` bins) and ``n // B`` (remaining bins), matching
    ``numpy.array_split``.

    Parameters
    ----------
    tie_policy:
        Controls behavior when identical ``y_prob`` values straddle a bin boundary:
        - ``"input_order"``: stable sort preserving input order (exposes order dependence).
        - ``"tie_averaged"``: replaces ``y_i`` within each tied-probability group by the
          exact group mean before splitting (permutation-invariant).
        - ``"adversarial_max"``: sorts ``y=1`` before ``y=0`` within ties.
        - ``"adversarial_min"``: sorts ``y=0`` before ``y=1`` within ties.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1; got {n_bins}")
    ys_int, ps = _validate_inputs(y_true, y_prob)
    n = len(ys_int)

    ys_eff: list[int | Fraction]
    if tie_policy == "input_order":
        order = sorted(range(n), key=lambda i: (ps[i], i))
        ys_eff = list(ys_int)
    elif tie_policy == "adversarial_max":
        order = sorted(range(n), key=lambda i: (ps[i], -ys_int[i], i))
        ys_eff = list(ys_int)
    elif tie_policy == "adversarial_min":
        order = sorted(range(n), key=lambda i: (ps[i], ys_int[i], i))
        ys_eff = list(ys_int)
    elif tie_policy == "tie_averaged":
        order = sorted(range(n), key=lambda i: (ps[i], i))
        ys_eff = [Fraction(y) for y in ys_int]
        start = 0
        while start < n:
            end = start + 1
            while end < n and ps[order[end]] == ps[order[start]]:
                end += 1
            if end - start > 1:
                mean_tie = Fraction(sum(ys_int[order[k]] for k in range(start, end)), end - start)
                for k in range(start, end):
                    ys_eff[order[k]] = mean_tie
            start = end
    else:
        raise ValueError(f"Unknown tie_policy: {tie_policy!r}")

    base, rem = divmod(n, n_bins)
    buckets: list[list[int]] = []
    edges: list[Fraction] = [ps[order[0]]]
    pos = 0
    for b in range(n_bins):
        size = base + (1 if b < rem else 0)
        chunk = order[pos : pos + size]
        pos += size
        buckets.append(chunk)
        if chunk:
            edges.append(ps[chunk[-1]])
        else:
            edges.append(edges[-1])

    return _summarize_buckets(
        ys=ys_eff,
        ps=ps,
        buckets=buckets,
        edges=edges,
        strategy="equal_mass",
        boundary_mode=tie_policy,
        singleton_policy=singleton_policy,
    )


@dataclass(frozen=True)
class MurphyDecompositionExact:
    """Exact rational Murphy (1973) / Bröcker (2012) Brier score decomposition.

    Exact identity (always ``identity_residual == Fraction(0)``):
        ``brier == reliability - resolution + uncertainty + within_bin_discretization``
    where ``within_bin_discretization == within_bin_variance + within_bin_covariance_term``.
    For unique-forecast partitions (``partition='unique'``), ``within_bin_discretization == 0``
    and ``brier == reliability - resolution + uncertainty`` holds exactly.
    """

    n: int
    n_groups: int
    partition: str
    brier: Fraction
    reliability: Fraction
    resolution: Fraction
    uncertainty: Fraction
    within_bin_variance: Fraction
    within_bin_covariance_term: Fraction
    within_bin_discretization: Fraction
    naive_murphy_residual: Fraction
    identity_residual: Fraction


def murphy_brier_decomposition_exact(
    y_true: Sequence[int | bool],
    y_prob: Sequence[NumberLike],
    *,
    partition: Literal["unique", "uniform", "quantile", "equal_mass"] = "unique",
    n_bins: int = 10,
    boundary_mode: BoundaryMode = "right_closed",
) -> MurphyDecompositionExact:
    """Compute exact rational Murphy Brier decomposition (with exact within-bin term)."""
    ys, ps = _validate_inputs(y_true, y_prob)
    n = len(ys)
    zero = Fraction(0)
    one = Fraction(1)

    brier = sum(((ps[i] - ys[i]) ** 2 for i in range(n)), zero) / n
    ybar = Fraction(sum(ys), n)
    uncertainty = ybar * (one - ybar)

    buckets: list[list[int]]
    if partition == "unique":
        by_val: dict[Fraction, list[int]] = {}
        for i, p in enumerate(ps):
            by_val.setdefault(p, []).append(i)
        buckets = [by_val[k] for k in sorted(by_val)]
    elif partition == "uniform":
        if n_bins < 1:
            raise ValueError(f"n_bins must be >= 1; got {n_bins}")
        edges = [Fraction(k, n_bins) for k in range(n_bins + 1)]
        interior = edges[1:-1]
        buckets = [[] for _ in range(n_bins)]
        for i, p in enumerate(ps):
            buckets[_assign_bin(p, interior, boundary_mode)].append(i)
    elif partition == "quantile":
        if n_bins < 1:
            raise ValueError(f"n_bins must be >= 1; got {n_bins}")
        sorted_ps = sorted(ps)
        edges = [exact_linear_quantile(sorted_ps, Fraction(k, n_bins)) for k in range(n_bins + 1)]
        interior = edges[1:-1]
        buckets = [[] for _ in range(n_bins)]
        for i, p in enumerate(ps):
            buckets[_assign_bin(p, interior, boundary_mode)].append(i)
    elif partition == "equal_mass":
        if n_bins < 1:
            raise ValueError(f"n_bins must be >= 1; got {n_bins}")
        order = sorted(range(n), key=lambda i: (ps[i], i))
        base, rem = divmod(n, n_bins)
        buckets = []
        pos = 0
        for b in range(n_bins):
            size = base + (1 if b < rem else 0)
            buckets.append(order[pos : pos + size])
            pos += size
    else:
        raise ValueError(f"Unknown partition: {partition!r}")

    reliability = zero
    resolution = zero
    wb_var = zero
    wb_cov = zero
    nonempty = 0

    for idxs in buckets:
        cnt = len(idxs)
        if cnt == 0:
            continue
        nonempty += 1
        mean_p = sum((ps[i] for i in idxs), zero) / cnt
        mean_y = Fraction(sum(ys[i] for i in idxs), cnt)
        weight = Fraction(cnt, n)

        reliability += weight * (mean_p - mean_y) ** 2
        resolution += weight * (mean_y - ybar) ** 2

        for i in idxs:
            dp = ps[i] - mean_p
            dy = Fraction(ys[i]) - mean_y
            wb_var += dp * dp
            wb_cov -= 2 * dp * dy

    wb_var /= n
    wb_cov /= n
    wbd = wb_var + wb_cov
    naive_res = brier - (reliability - resolution + uncertainty)
    identity_res = brier - (reliability - resolution + uncertainty + wbd)

    return MurphyDecompositionExact(
        n=n,
        n_groups=nonempty,
        partition=partition,
        brier=brier,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        within_bin_variance=wb_var,
        within_bin_covariance_term=wb_cov,
        within_bin_discretization=wbd,
        naive_murphy_residual=naive_res,
        identity_residual=identity_res,
    )


@dataclass(frozen=True)
class CorpCalibrationExact:
    """Exact rational Pool Adjacent Violators (PAV) / CORP calibration audit.

    Follows Dimitriadis, Gneiting & Jordan (2021, PNAS):
        ``brier == mcb - dsc + unc`` (exact rational identity, ``identity_residual == 0``),
        ``mcb >= ece_l2_sq >= 0`` with ``cone_excess = mcb - ece_l2_sq >= 0``.
    """

    n: int
    n_unique_probs: int
    n_blocks: int
    brier: Fraction
    brier_recalibrated: Fraction
    mcb: Fraction
    dsc: Fraction
    unc: Fraction
    identity_residual: Fraction
    ece_l1: Fraction
    ece_l2_sq: Fraction
    rmsce: float
    mce: Fraction
    cone_excess: Fraction
    recalibrated_probs: tuple[Fraction, ...]


def corp_isotonic_calibration_exact(
    y_true: Sequence[int | bool],
    y_prob: Sequence[NumberLike],
) -> CorpCalibrationExact:
    """Exact rational isotonic PAV (CORP) reliability diagram and calibration error.

    Ties in ``y_prob`` are aggregated into a single block before running Pool Adjacent
    Violators, giving the unique exact L2 projection of ``y_true`` onto the cone of
    non-decreasing functions of ``y_prob``.
    """
    ys, ps = _validate_inputs(y_true, y_prob)
    n = len(ys)
    zero = Fraction(0)
    one = Fraction(1)

    # Aggregate identical y_prob values (primary tie-averaging approach)
    groups: dict[Fraction, list[int]] = {}
    for i, p in enumerate(ps):
        groups.setdefault(p, []).append(i)
    sorted_keys = sorted(groups)

    # Exact stack-based PAV: each block stores [sum_y, count, list_of_group_indices]
    stack_sum: list[int] = []
    stack_cnt: list[int] = []
    stack_groups: list[list[int]] = []

    for g_idx, key in enumerate(sorted_keys):
        idxs = groups[key]
        s_y = sum(ys[i] for i in idxs)
        cnt = len(idxs)
        stack_sum.append(s_y)
        stack_cnt.append(cnt)
        stack_groups.append([g_idx])

        while len(stack_sum) >= 2:
            # Violation iff prev_mean > curr_mean <=> prev_sum * curr_cnt > curr_sum * prev_cnt
            if stack_sum[-2] * stack_cnt[-1] > stack_sum[-1] * stack_cnt[-2]:
                s2 = stack_sum.pop()
                c2 = stack_cnt.pop()
                g2 = stack_groups.pop()
                stack_sum[-1] += s2
                stack_cnt[-1] += c2
                stack_groups[-1].extend(g2)
            else:
                break

    recal = [zero] * n
    for blk_sum, blk_cnt, g_list in zip(stack_sum, stack_cnt, stack_groups, strict=True):
        val = Fraction(blk_sum, blk_cnt)
        for g_idx in g_list:
            for obs_idx in groups[sorted_keys[g_idx]]:
                recal[obs_idx] = val

    brier = sum(((ps[i] - ys[i]) ** 2 for i in range(n)), zero) / n
    brier_recal = sum(((recal[i] - ys[i]) ** 2 for i in range(n)), zero) / n
    ybar = Fraction(sum(ys), n)
    unc = ybar * (one - ybar)
    mcb = brier - brier_recal
    dsc = unc - brier_recal
    identity_res = brier - (mcb - dsc + unc)

    ece_l1 = sum((abs(ps[i] - recal[i]) for i in range(n)), zero) / n
    ece_l2_sq = sum(((ps[i] - recal[i]) ** 2 for i in range(n)), zero) / n
    mce = max(abs(ps[i] - recal[i]) for i in range(n))
    cone_excess = mcb - ece_l2_sq

    return CorpCalibrationExact(
        n=n,
        n_unique_probs=len(sorted_keys),
        n_blocks=len(stack_sum),
        brier=brier,
        brier_recalibrated=brier_recal,
        mcb=mcb,
        dsc=dsc,
        unc=unc,
        identity_residual=identity_res,
        ece_l1=ece_l1,
        ece_l2_sq=ece_l2_sq,
        rmsce=sqrt_float(ece_l2_sq),
        mce=mce,
        cone_excess=cone_excess,
        recalibrated_probs=tuple(recal),
    )


@dataclass(frozen=True)
class SpiegelhalterExact:
    """Exact rational Spiegelhalter (1986) Z-test components."""

    n: int
    brier: Fraction
    expected_brier_null: Fraction
    numerator: Fraction
    variance_null: Fraction
    z_stat: float | None


def spiegelhalter_exact(
    y_true: Sequence[int | bool],
    y_prob: Sequence[NumberLike],
) -> SpiegelhalterExact:
    """Compute exact rational components of Spiegelhalter's (1986) calibration Z-test."""
    ys, ps = _validate_inputs(y_true, y_prob)
    n = len(ys)
    zero = Fraction(0)
    one = Fraction(1)

    brier = sum(((ys[i] - ps[i]) ** 2 for i in range(n)), zero) / n
    exp_brier = sum((ps[i] * (one - ps[i]) for i in range(n)), zero) / n
    # Exact identity: sum (y_i - p_i)(1 - 2 p_i) == n * (brier - exp_brier)
    num = sum(((Fraction(ys[i]) - ps[i]) * (one - 2 * ps[i]) for i in range(n)), zero)
    var = sum((((one - 2 * ps[i]) ** 2) * ps[i] * (one - ps[i]) for i in range(n)), zero)

    if var == zero:
        z_stat: float | None = None
    else:
        with localcontext() as ctx:
            ctx.prec = 50
            num_d = Decimal(num.numerator) / Decimal(num.denominator)
            sd_d = sqrt_decimal(var, precision=50)
            z_stat = float(num_d / sd_d)

    return SpiegelhalterExact(
        n=n,
        brier=brier,
        expected_brier_null=exp_brier,
        numerator=num,
        variance_null=var,
        z_stat=z_stat,
    )
