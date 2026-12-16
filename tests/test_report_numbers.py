"""Verification tests ensuring every number in REPORT.md matches results/*.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

from calcheck.reporting import render_report

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
REPORT_PATH = REPO_ROOT / "REPORT.md"


def test_report_matches_rendered_json_byte_for_byte() -> None:
    """REPORT.md must be reproducibly generated from results/*.json with zero hand-edits."""
    assert REPORT_PATH.exists(), "REPORT.md missing; run `calcheck report`"
    for fname in (
        "metadata.json",
        "study_a_bias_and_ranking.json",
        "study_b_boundary_and_library_audit.json",
        "study_c_hypothesis_tests.json",
        "study_d_brier_paradoxes.json",
    ):
        assert (RESULTS_DIR / fname).exists(), f"Missing {fname}; run `calcheck study`"

    actual = REPORT_PATH.read_text(encoding="utf-8")
    expected = render_report(RESULTS_DIR)
    assert actual == expected


def test_report_contains_all_verified_study_numbers() -> None:
    """Independently cross-check key JSON figures from Studies A-D inside REPORT.md."""
    report = REPORT_PATH.read_text(encoding="utf-8")
    meta = json.loads((RESULTS_DIR / "metadata.json").read_text(encoding="utf-8"))
    sa = json.loads((RESULTS_DIR / "study_a_bias_and_ranking.json").read_text(encoding="utf-8"))
    sb = json.loads(
        (RESULTS_DIR / "study_b_boundary_and_library_audit.json").read_text(encoding="utf-8")
    )
    sc = json.loads((RESULTS_DIR / "study_c_hypothesis_tests.json").read_text(encoding="utf-8"))
    sd = json.loads((RESULTS_DIR / "study_d_brier_paradoxes.json").read_text(encoding="utf-8"))

    # Minimum MC replicate requirement (R >= 2000)
    assert meta["replicates"] >= 2000
    assert sa["replicates"] >= 2000
    assert sc["replicates"] >= 2000
    assert sd["replicates"] >= 2000

    # Metadata versions appear verbatim
    for ver in meta["library_versions"].values():
        assert ver in report

    # Study A: ranking flip Clopper-Pearson intervals appear verbatim
    for row in sa["ranking_flips"]:
        for key in (
            "uniform_ece_prefers_flat",
            "uniform_ece_prefers_miscalibrated",
            "uniform_ece_prefers_rounded",
        ):
            if key in row:
                d = row[key]
                expected_str = (
                    f"{d['rate'] * 100:.2f}% [{d['ci95_lo'] * 100:.2f}%, {d['ci95_hi'] * 100:.2f}%]"
                )
                assert expected_str in report

    # Study B: numpy histogram misbinned sample counts & exact Murphy zero residuals
    for h in sb["numpy_histogram_linspace_bug"]:
        assert f"{h['n_misbinned_samples']}/{h['n_samples']}" in report
        assert f"{h['exact_left_closed_ece_l1']:.5f}" in report
        assert f"{h['numpy_histogram_ece_l1']:.5f}" in report

    for m in sb["murphy_within_bin_residual"]:
        assert m["exact_identity_residual"] == 0.0
        assert f"{m['brier']:.6f}" in report

    # Study C: every scenario x test Clopper-Pearson CI appears verbatim
    for scen in sc["scenarios"]:
        assert f"`{scen['scenario']}`" in report
        for d in scen["tests"].values():
            expected_str = (
                f"{d['rate'] * 100:.2f}% [{d['ci95_lo'] * 100:.2f}%, {d['ci95_hi'] * 100:.2f}%]"
            )
            assert expected_str in report

    # Study D: sharp vs constant Brier & temperature tuning stats appear verbatim
    tuning = sd["temperature_tuning_overfit"]
    for key in ("nll_tuned", "brier_tuned", "ece_b15_tuned"):
        d = tuning[key]
        assert f"{d['t_hat_mean']:.3f}" in report
        assert f"{d['t_hat_sd']:.3f}" in report
        assert f"{d['t_hat_rmse']:.3f}" in report


def test_no_nan_or_personal_paths_in_report_or_results() -> None:
    """Guard against accidental NaN output or local paths/attribution in artifacts."""
    report = REPORT_PATH.read_text(encoding="utf-8")
    assert "nan" not in report.lower().split()
    assert not re.search(r"[A-Za-z]:\\Users\\|/Users/|/home/", report)
    assert "co-authored-by" not in report.lower()
