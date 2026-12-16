"""Tests for real-library differential audit adapters and the calcheck CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from calcheck.adapters import (
    audit_numpy_histogram_uniform_ece,
    audit_sklearn_brier_and_isotonic,
    audit_sklearn_calibration_curve,
)
from calcheck.cli import main


def test_sklearn_brier_isotonic_and_curve_match_exact() -> None:
    rng = np.random.default_rng(55)
    p = rng.uniform(0.05, 0.95, size=200)
    y = (rng.random(200) < p).astype(np.float64)

    bi = audit_sklearn_brier_and_isotonic(y, p)
    assert bi.brier_abs_diff < 1e-14
    assert bi.max_abs_diff_recalibrated_probs < 1e-14
    assert bi.corp_mcb_abs_diff < 1e-14

    sk_u = audit_sklearn_calibration_curve(y, p, n_bins=10, strategy="uniform")
    sk_q = audit_sklearn_calibration_curve(y, p, n_bins=10, strategy="quantile")
    assert sk_u.max_abs_diff_prob_true < 1e-14
    assert sk_u.max_abs_diff_prob_pred < 1e-14
    assert sk_q.max_abs_diff_prob_true < 1e-14
    assert sk_q.max_abs_diff_prob_pred < 1e-14


def test_numpy_histogram_linspace_bug_reproduces_on_grid() -> None:
    """Reproduce the exact float64 linspace(0, 1, 11) misbinning bug on {0.0, 0.1, ..., 1.0}."""
    grid = np.array([k / 10 for k in range(11)], dtype=np.float64)
    p = np.tile(grid, 10)
    y = np.tile(np.array([0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1], dtype=np.float64), 10)

    res = audit_numpy_histogram_uniform_ece(y, p, n_bins=10)
    # 0.3, 0.6, 0.7 each appear 10 times -> 30 samples misbinned into lower bins!
    assert res.n_misbinned_samples == 30
    assert res.empty_bins_exact == ()
    assert res.empty_bins_numpy_histogram == (3, 7)
    assert res.abs_ece_diff > 0.0


def test_cli_verify_and_small_study_and_report(tmp_path: Path, capsys: object) -> None:
    assert main(["verify"]) == 0

    res_dir = tmp_path / "results"
    rep_path = tmp_path / "REPORT.md"
    assert (
        main(
            [
                "study",
                "--results-dir",
                str(res_dir),
                "--replicates",
                "20",
                "--resamples",
                "19",
                "--tuning-replicates",
                "10",
            ]
        )
        == 0
    )
    assert (res_dir / "metadata.json").exists()
    meta = json.loads((res_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["replicates"] == 20

    assert main(["report", "--results-dir", str(res_dir), "--output", str(rep_path)]) == 0
    assert rep_path.exists()
    assert "## Executive Summary" in rep_path.read_text(encoding="utf-8")
