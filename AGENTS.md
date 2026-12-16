# AGENTS.md

## Purpose
`calcheck` provides exact rational (`fractions.Fraction`) reference oracles and deterministic empirical numerical audits for probabilistic calibration metrics and statistical calibration tests.

## Commands & Verification
- Environment setup (prebuilt wheels only): `uv sync --no-build --python 3.12.10`
- Exact oracle & library self-check: `uv run calcheck verify`
- Run deterministic Studies A–D (`R = 2000` MC): `uv run calcheck study --results-dir results`
- Regenerate `REPORT.md` from `results/*.json`: `uv run calcheck report --results-dir results --output REPORT.md`
- Full test suite (including `REPORT.md` number verification): `uv run pytest`
- Lint, format, and strict typecheck:
  - `uv run ruff check src tests`
  - `uv run ruff format --check src tests`
  - `uv run mypy src tests`

## Mathematical & Code Invariants
1. **Zero hand-typed report numbers:** Every figure in `REPORT.md` is generated deterministically by `src/calcheck/reporting.py` from `results/*.json` and verified byte-for-byte by `tests/test_report_numbers.py`. Never hand-edit numbers in `REPORT.md`.
2. **Exact rational arithmetic in `src/calcheck/exact.py`:**
   - All rational quantities (`ece_l1`, `ece_l2_sq`, `mce`, `debiased_l2_sq`, `null_expected_l2_sq`, Murphy components, CORP `mcb`/`dsc`/`unc`) use exact `fractions.Fraction`.
   - `MurphyDecompositionExact.identity_residual == Fraction(0)` holds identically for all partitions (`brier == reliability - resolution + uncertainty + within_bin_discretization`); `naive_murphy_residual == Fraction(0)` holds for `partition="unique"`.
   - `CorpCalibrationExact.identity_residual == Fraction(0)` holds identically (`brier == mcb - dsc + unc`) with `mcb >= ece_l2_sq >= 0` (`cone_excess >= 0`).
   - Square roots (`rmsce`, `debiased_rmsce`, Spiegelhalter `z_stat`) use 50-digit `decimal.Decimal` before final float64 rounding.
3. **Explicit bin boundary & tie semantics:**
   - `boundary_mode="right_closed"` (`[0, e1], (e1, e2], ..., (e_{B-1}, 1]`) matches `sklearn.calibration.calibration_curve` (`np.searchsorted(bins[1:-1], y_prob, side='left')`).
   - `boundary_mode="left_closed"` (`[0, e1), ..., [e_{B-1}, 1]`) matches exact mathematical `numpy.histogram`.
   - Equal-mass ACE tie handling must be explicit (`tie_policy="tie_averaged"` is permutation-invariant; `"input_order"` exposes order-dependence).
4. **Honest reporting:** Report accurate library behavior (null findings where libraries match exact `Fraction` to float64 precision) alongside genuine numerical/statistical traps.
5. **Repository hygiene:** No personal paths, machine names, or attribution metadata in committed files.

## Known Traps
- `np.linspace(0.0, 1.0, 11)` rounds edges `[3, 6, 7]` slightly above `0.3, 0.6, 0.7`, causing left-closed `np.histogram` / `np.digitize(..., right=False)` to misbin decimal-grid probabilities (e.g. 10-tree Random Forests).
- `sklearn.calibration.calibration_curve` drops empty bins and omits bin counts; taking unweighted `np.mean(np.abs(prob_true - prob_pred))` diverges sharply from sample-weighted ECE on rare events and tied quantile bins.
- `hosmer_lemeshow_test(..., df_mode="in_sample_g_minus_2")` inflates Type I error on held-out predictions; use `df_mode="external"` (`df = G`) for fixed/held-out predictors.
- `corp_isotonic_test(..., early_stop=True)` matches `early_stop=False` rejection decisions bit-for-bit identically when given the same RNG stream; keep `early_stop=False` when exact p-values are needed.
