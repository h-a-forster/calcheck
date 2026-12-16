# calcheck

**Exact rational (`fractions.Fraction`) reference oracles and deterministic empirical numerical audits for probabilistic calibration metrics and statistical calibration tests.**

Numbers reported by AI systems and statistical software are rarely checked against an exact or independent reference. `calcheck` builds exact rational references, audits real installed Python libraries (`numpy`, `scipy`, `scikit-learn`) against them, measures finite-sample bias and test behavior with exact confidence intervals, and reports accurate library behavior (null findings) plainly alongside genuine numerical and statistical traps.

## What Is Included

- **Exact rational oracles (`src/calcheck/exact.py`)** using `fractions.Fraction` (and 50-digit `decimal.Decimal` square roots):
  - Uniform-bin & quantile-bin ECE (`L1`, `L2^2`, `RMSCE`) and `MCE` with explicit boundary semantics (`right_closed` matching `scikit-learn` vs `left_closed` matching exact `numpy.histogram`).
  - Adaptive / equal-mass ACE (Nixon et al., 2019) with explicit tie policies (`tie_averaged`, `input_order`, `adversarial_min`, `adversarial_max`).
  - Exact Murphy (1973) / Bröcker (2012) Brier score decomposition (`Brier = Reliability - Resolution + Uncertainty + WithinBinDiscretization`, identity residual `== 0`).
  - Kumar et al. (2019) debiased squared L2 calibration error + exact closed-form finite-sample null expectation `E[ECE_L2^2 | Y ~ Bernoulli(p)]`.
  - Exact Pool Adjacent Violators (PAV) / Dimitriadis et al. (2021) CORP reliability diagram decomposition (`Brier = MCB - DSC + UNC`, identity residual `== 0`, `MCB >= ECE_CORP_L2^2 >= 0`).
  - Exact Spiegelhalter (1986) Z-test numerator and null variance.
- **Vectorized estimators, statistical calibration tests, and library adapters** (`src/calcheck/fast.py`, `src/calcheck/stat_tests.py`, `src/calcheck/adapters.py`).
- **Four deterministic empirical studies (`src/calcheck/studies.py`)** writing `results/*.json` and generating [`REPORT.md`](REPORT.md) with zero hand-typed numbers (verified byte-for-byte by `tests/test_report_numbers.py`).

## Headline Audited Findings

Full tables, exact Clopper-Pearson / Student-t 95% intervals, and library versions are in [`REPORT.md`](REPORT.md).

1. **Accurate library behavior (null findings):** `sklearn.metrics.brier_score_loss` (max `|diff| = 2.78e-17`), `sklearn.isotonic.IsotonicRegression` (max prob `|diff| = 0.00e+00`), and `sklearn.calibration.calibration_curve` (`uniform` & `quantile`, max `|diff| = 6.66e-16`) match exact rational oracles to IEEE-754 float64 precision under their respective mathematical conventions.
2. **Finite-sample ECE bias & ranking flips (`R = 2000`):** A perfectly calibrated `Uniform(0, 1)` predictor (`CE = 0`) at `n = 500` has mean uniform `ECE_L1 = 0.0630` (`B = 20`) and `0.0986` (`B = 50`). Naive uniform `ECE_L1` (`B = 20`) ranks a genuinely miscalibrated 2-level coarse model (true `CE = 0.015`, strictly worse Brier) ahead of the Bayes-optimal predictor (`CE = 0`) in `99.60% [99.21%, 99.83%]` of trials, and rewards 1-decimal rounding in `99.50% [99.08%, 99.76%]` of trials.
3. **Float64 `np.histogram(..., bins=np.linspace(0, 1, B+1))` boundary bug:** On decimal grid predictions (`{k/10}` / `{k/20}`, e.g. 10- or 20-tree Random Forests), upward rounding of `np.linspace` edges (`0.3, 0.6, 0.7`, ...) silently misbins `27.6%` (`B = 10`) and `34.8%` (`B = 20`) of samples and leaves bins `[3, 7]` (`B = 10`) spuriously empty.
4. **API & tie traps:** Taking unweighted `mean(|prob_true - prob_pred|)` from `sklearn.calibration.calibration_curve` inflates `ECE_L1` by `1.44x` on rare events (`uniform`) and `1.37x` on tied tree outputs (`quantile`, collapsing 10 requested bins to 5). Equal-mass ACE on tied predictions varies by `0.0372` from row ordering alone unless tie-averaged.
5. **Calibration hypothesis test traps & blind spots (`alpha = 0.05`, `R = 2000`):**
   - Misapplying in-sample Hosmer-Lemeshow (`df = G - 2`) to held-out data inflates Type I error to `12.10% [10.70%, 13.61%]` (`n = 500`); even external `df = G` inflates to `11.20% [9.85%, 12.66%]` on rare events (`mean p = 0.02`).
   - Nonparametric case-bootstrapping Kumar's debiased `L2^2` explodes to `25.45% [23.55%, 27.42%]` Type I error at `n = 500` (`24.25%` at `n = 2000`) due to boundary degeneracy at `CE = 0`.
   - Spiegelhalter Z holds nominal Type I error across balanced and rare nulls and hits `99.60%` power on overconfidence, but is blind (`4.90%`) to symmetric logit intercept shifts.
   - Bin-free isotonic CORP MCB consistency resampling holds exact finite-sample Type I error (`5.05%` balanced, `4.45%` rare), but suffers variance-inflation masking (`0.60%` power) on rare-event over-prediction (`p = 1.6 q`).
6. **Brier vs ECE & temperature tuning:** At `n = 500`, a useless constant `p = 0.5` predictor beats a sharp perfectly calibrated `Beta(0.3, 0.3)` model on uniform `ECE_L1` (`B = 10`) in `87.75% [86.23%, 89.16%]` of trials. Tuning temperature scaling on validation NLL beats discontinuous validation `ECE_L1` (`B = 15`) on held-out test CORP MCB in `69.80% [65.57%, 73.80%]` of splits.

## Quickstart & Reproduction

```bash
# Install dependencies (prebuilt wheels only)
uv sync --locked --no-build --python 3.12

# Verify exact rational invariants and library agreement
uv run calcheck verify

# Reproduce all deterministic studies (Studies A-D, R=2000, ~2-3 min)
uv run calcheck study --results-dir results

# Regenerate REPORT.md from results/*.json
uv run calcheck report --results-dir results --output REPORT.md

# Run full test suite (including REPORT.md byte-for-byte verification), lint, format, and strict mypy
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src tests
```

## Scope & Limitations

- **Binary probabilistic predictions only:** Exact oracles, differential audits, and Studies A–D currently cover binary classification (`p in [0, 1]`, `y in {0, 1}`). Multiclass calibration (top-label vs. classwise ECE, Dirichlet calibration, multiclass CORP) is out of scope in `v0.1.0`.
- **Synthetic controlled data-generating processes:** Studies A–D use deterministic synthetic distributions with known ground-truth calibration error (`CE = 0` nulls and controlled miscalibration alternatives) so exact finite-sample bias, Type I error, and power can be measured without unknown model misspecification.
- **Library version sensitivity:** Differential audit numbers in [`REPORT.md`](REPORT.md) reflect the exact package versions recorded in `results/metadata.json` (`numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.10.0`). Re-running `calcheck study` on different versions will update `results/*.json` accordingly.
- **Exact oracle runtime:** `src/calcheck/exact.py` uses arbitrary-precision `fractions.Fraction` and 50-digit `decimal.Decimal` arithmetic for verification and reference checks; use the vectorized estimators in `src/calcheck/fast.py` for large-scale Monte Carlo loops.

## License

MIT — see [`LICENSE`](LICENSE).
