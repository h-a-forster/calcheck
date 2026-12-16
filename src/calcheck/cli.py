"""Command-line interface for calcheck: verify, study, and report."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np

from calcheck.adapters import (
    audit_numpy_histogram_uniform_ece,
    audit_sklearn_brier_and_isotonic,
    audit_sklearn_calibration_curve,
    installed_library_versions,
)
from calcheck.exact import (
    adaptive_equal_mass_calibration_exact,
    corp_isotonic_calibration_exact,
    murphy_brier_decomposition_exact,
    quantile_binned_calibration_exact,
    spiegelhalter_exact,
    uniform_binned_calibration_exact,
)
from calcheck.reporting import render_report
from calcheck.studies import run_all_studies


def _cmd_verify() -> int:
    """Run exact rational oracle invariant self-checks and differential library checks."""
    rng = np.random.default_rng(42)
    p = rng.uniform(0.05, 0.95, size=200)
    y = (rng.random(200) < p).astype(np.int64)

    u_ex = uniform_binned_calibration_exact(y.tolist(), p.tolist(), n_bins=10)
    q_ex = quantile_binned_calibration_exact(y.tolist(), p.tolist(), n_bins=10)
    a_ex = adaptive_equal_mass_calibration_exact(
        y.tolist(), p.tolist(), n_bins=10, tie_policy="tie_averaged"
    )
    m_uniq = murphy_brier_decomposition_exact(y.tolist(), p.tolist(), partition="unique")
    m_bin = murphy_brier_decomposition_exact(y.tolist(), p.tolist(), partition="uniform", n_bins=10)
    corp = corp_isotonic_calibration_exact(y.tolist(), p.tolist())
    sp = spiegelhalter_exact(y.tolist(), p.tolist())

    assert m_uniq.identity_residual == Fraction(0)
    assert m_uniq.naive_murphy_residual == Fraction(0)
    assert m_bin.identity_residual == Fraction(0)
    assert corp.identity_residual == Fraction(0)
    assert corp.mcb >= corp.ece_l2_sq >= Fraction(0)
    assert corp.dsc >= Fraction(0)
    assert u_ex.ece_l1 >= Fraction(0) and q_ex.ece_l1 >= Fraction(0) and a_ex.ece_l1 >= Fraction(0)
    assert sp.numerator == sp.n * (sp.brier - sp.expected_brier_null)

    bi = audit_sklearn_brier_and_isotonic(y.astype(np.float64), p)
    sk_u = audit_sklearn_calibration_curve(y.astype(np.float64), p, n_bins=10, strategy="uniform")
    sk_q = audit_sklearn_calibration_curve(y.astype(np.float64), p, n_bins=10, strategy="quantile")

    grid = np.array([k / 10 for k in range(11)], dtype=np.float64)
    p_grid = np.tile(grid, 10)
    y_grid = (rng.random(p_grid.size) < p_grid).astype(np.float64)
    hist = audit_numpy_histogram_uniform_ece(y_grid, p_grid, n_bins=10)

    summary = {
        "status": "ok",
        "libraries": installed_library_versions(),
        "exact_murphy_unique_residual": str(m_uniq.identity_residual),
        "exact_murphy_binned_residual": str(m_bin.identity_residual),
        "exact_corp_identity_residual": str(corp.identity_residual),
        "exact_corp_cone_excess_nonneg": corp.cone_excess >= 0,
        "sklearn_brier_abs_diff": bi.brier_abs_diff,
        "sklearn_isotonic_max_prob_diff": bi.max_abs_diff_recalibrated_probs,
        "sklearn_curve_uniform_max_diff": max(
            sk_u.max_abs_diff_prob_true, sk_u.max_abs_diff_prob_pred
        ),
        "sklearn_curve_quantile_max_diff": max(
            sk_q.max_abs_diff_prob_true, sk_q.max_abs_diff_prob_pred
        ),
        "numpy_histogram_grid_misbinned": hist.n_misbinned_samples,
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_study(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    meta = run_all_studies(
        results_dir,
        r_replicates=args.replicates,
        n_resamples=args.resamples,
        r_tuning=args.tuning_replicates,
    )
    print(json.dumps(meta, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    output_path = Path(args.output)
    text = render_report(results_dir)
    output_path.write_text(text, encoding="utf-8")
    print(f"Wrote {output_path} ({len(text.splitlines())} lines)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the calcheck CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="calcheck",
        description="Exact rational reference oracles and numerical audits for calibration.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify", help="Verify exact rational oracles and library agreement.")

    p_study = sub.add_parser("study", help="Run deterministic empirical audit studies A-D.")
    p_study.add_argument("--results-dir", default="results", help="Output directory for JSON files")
    p_study.add_argument("--replicates", type=int, default=2000, help="MC replicates per cell")
    p_study.add_argument("--resamples", type=int, default=199, help="Resamples per MC test")
    p_study.add_argument(
        "--tuning-replicates", type=int, default=500, help="Splits for temperature tuning study"
    )

    p_rep = sub.add_parser(
        "report", help="Generate REPORT.md deterministically from results/*.json"
    )
    p_rep.add_argument("--results-dir", default="results", help="Directory with study JSON files")
    p_rep.add_argument("--output", default="REPORT.md", help="Output markdown report path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "verify":
        return _cmd_verify()
    if args.command == "study":
        return _cmd_study(args)
    if args.command == "report":
        return _cmd_report(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
