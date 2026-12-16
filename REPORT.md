# calcheck: Exact Rational Oracles & Empirical Audit of Calibration Metrics

Numbers reported by statistical and machine learning software are rarely audited against exact rational references or finite-sample null distributions. This report documents deterministic audits across exact `fractions.Fraction` reference oracles and installed Python libraries (`Python 3.12.10`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.10.0`), reporting both verified library accuracies (null findings) and reproducible traps.

## Executive Summary

- **Honest library agreement (null findings):** Across continuous, rare-event, and heavily tied datasets, `sklearn.metrics.brier_score_loss` matches the exact rational oracle to max `|diff| = 2.78e-17`, `sklearn.isotonic.IsotonicRegression` matches exact rational PAV (CORP) recalibrated probabilities to max `|diff| = 0.00e+00`, and `sklearn.calibration.calibration_curve` (`uniform` and `quantile`) matches exact right-closed bin means to max `|diff| = 6.66e-16`.
- **Binned ECE fabricates miscalibration on perfectly calibrated models (`CE = 0`):** At `n = 500`, a perfectly calibrated `Uniform(0, 1)` predictor has mean uniform `ECE_L1` of `0.0630` at `B = 20` and `0.0986` at `B = 50`. On rare events (`mean p = 0.02`, `n = 500`, `B = 10`), absolute `ECE_L1` looks tiny (`0.0067`), hiding a relative error of `33.3%` of base rate.
- **Binned ECE flips model rankings in favor of worse models:** At `n = 500`, `B = 20`, naive uniform `ECE_L1` prefers a genuinely miscalibrated 2-level coarse model (true `CE = 0.015`, worse Brier) over the Bayes-optimal predictor (`CE = 0`) in `99.60% [99.21%, 99.83%]` of 2000 trials; rounding exact probabilities to 1 decimal place lowers uniform `ECE_L1` in `99.50% [99.08%, 99.76%]` of trials while strictly degrading Brier score.
- **Float64 `np.histogram(..., bins=np.linspace(0, 1, B+1))` silently misbins grid probabilities:** On 10-tree (`{k/10}`) and 20-tree (`{k/20}`) Random Forest grids (`n = 1000`), float64 `np.linspace` rounds edges such as `0.3, 0.6, 0.7` upward, misbinning `276/1000` (`27.6%`) samples at `B = 10` (leaving bins `[3, 7]` spuriously empty) and `348/1000` (`34.8%`) samples at `B = 20` (5 empty bins, shifting `ECE_L1` by `0.00080`).
- **Silent API & tie traps:** Computing unweighted `mean(|prob_true - prob_pred|)` from `sklearn.calibration.calibration_curve` inflates `ECE_L1` by `1.44x` on rare events (`uniform`) and by `1.37x` on tied tree outputs (`quantile`, where duplicate percentile edges collapse 10 requested bins to `5`). Equal-mass ACE on tied outputs varies by `0.0372` purely from row ordering unless tie-averaged.
- **Hypothesis test traps & blind spots (`alpha = 0.05`, `R = 2000`):** Misapplying in-sample Hosmer-Lemeshow (`df = G - 2`) to held-out data inflates Type I error to `12.10% [10.70%, 13.61%]` (vs `4.70% [3.81%, 5.72%]` for `df = G`), while even `df = G` inflates to `11.20% [9.85%, 12.66%]` on rare events (`n = 500`). Nonparametric case-bootstrapping Kumar's debiased `L2^2` explodes to `25.45% [23.55%, 27.42%]` Type I error at `n = 500` (`24.25% [22.39%, 26.19%]` at `n = 2000`) due to boundary degeneracy. Spiegelhalter Z holds nominal Type I error across all nulls and hits `99.60% [99.21%, 99.83%]` power on overconfidence, but has `4.90% [4.00%, 5.94%]` power (blind) on symmetric logit shift. Consistency resampling (`corp_isotonic_mcb`) holds exact Type I error (`5.05% [4.13%, 6.10%]` balanced, `4.45% [3.59%, 5.45%]` rare), but loses power (`0.60% [0.31%, 1.05%]`) on rare-event over-prediction (`p = 1.6 q`) due to null variance-inflation masking.
- **Brier vs ECE & temperature-tuning instability:** At `n = 500`, a useless constant predictor (`p = 0.5`, Brier `0.2500`) beats a sharp perfectly calibrated predictor (`Beta(0.3, 0.3)`, Brier `0.0937`) on uniform `ECE_L1` (`B = 10`) in `87.75% [86.23%, 89.16%]` of trials. Tuning temperature scaling on discontinuous validation `ECE_L1` (`B = 15`) yields `T_hat` SD of `0.294` vs `0.167` for NLL, with NLL beating ECE-tuning on held-out test CORP MCB in `69.80% [65.57%, 73.80%]` of splits.

## 1. Audited Environment & Reproducibility Metadata

| Component | Value |
| --- | --- |
| Python | `3.12.10` |
| NumPy | `2.5.5` |
| SciPy | `1.18.1` |
| scikit-learn | `1.10.0` |
| MC replicates (`R`) | `2000` |
| Resamples per test (`M`) | `199` |
| Total study runtime | `130.80 s` |

## 2. Study A: Finite-Sample Upward Bias of Binned ECE & Ranking Flips

All predictors in Table 2.1 are **perfectly calibrated** (`Y_i ~ Bernoulli(p_i)`, true population calibration error `CE = 0` identically). Any nonzero ECE is pure finite-sample upward bias. Reported intervals are 95% Student-t CIs over `R = 2000` replicates.

### Table 2.1: Finite-Sample Upward Bias Under Perfect Calibration (`CE = 0`)

| Distribution | `n` | Bins | Uniform `ECE_L1` (95% CI) | Rel. `ECE_L1 / mean(p)` | Kumar `debiased L2^2` | Kumar `debiased RMSCE` | Quantile `ECE_L1` | Non-empty bins |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `balanced_uniform` | 100 | 10 | 0.0990 [0.0979, 0.1000] | 19.8% | -0.00044 | 0.0330 | 0.1008 | 10.00 |
| `balanced_uniform` | 100 | 20 | 0.1385 [0.1375, 0.1396] | 27.8% | +0.00065 | 0.0483 | 0.1418 | 19.88 |
| `balanced_uniform` | 500 | 5 | 0.0320 [0.0315, 0.0325] | 6.4% | -0.00002 | 0.0118 | 0.0319 | 5.00 |
| `balanced_uniform` | 500 | 10 | 0.0447 [0.0443, 0.0452] | 9.0% | -0.00001 | 0.0150 | 0.0448 | 10.00 |
| `balanced_uniform` | 500 | 20 | 0.0630 [0.0625, 0.0634] | 12.6% | -0.00002 | 0.0183 | 0.0631 | 20.00 |
| `balanced_uniform` | 500 | 50 | 0.0986 [0.0981, 0.0991] | 19.7% | -0.00009 | 0.0239 | 0.0997 | 50.00 |
| `balanced_uniform` | 500 | cube_root (8) | 0.0401 [0.0396, 0.0405] | 8.0% | -0.00004 | 0.0132 | 0.0400 | 8.00 |
| `balanced_uniform` | 2000 | 10 | 0.0223 [0.0221, 0.0226] | 4.5% | -0.00000 | 0.0074 | 0.0224 | 10.00 |
| `balanced_uniform` | 2000 | 20 | 0.0313 [0.0311, 0.0316] | 6.3% | -0.00000 | 0.0092 | 0.0315 | 20.00 |
| `balanced_uniform` | 2000 | cube_root (13) | 0.0253 [0.0251, 0.0255] | 5.1% | -0.00001 | 0.0081 | 0.0253 | 13.00 |
| `balanced_uniform` | 10000 | 10 | 0.0100 [0.0099, 0.0101] | 2.0% | +0.00000 | 0.0034 | 0.0100 | 10.00 |
| `balanced_uniform` | 10000 | 50 | 0.0223 [0.0221, 0.0224] | 4.5% | +0.00001 | 0.0057 | 0.0223 | 50.00 |
| `balanced_sharp` | 500 | 10 | 0.0342 [0.0338, 0.0346] | 6.8% | -0.00003 | 0.0145 | 0.0287 | 10.00 |
| `balanced_sharp` | 500 | 20 | 0.0484 [0.0481, 0.0488] | 9.7% | -0.00000 | 0.0189 | 0.0399 | 20.00 |
| `balanced_flat` | 500 | 10 | 0.0434 [0.0428, 0.0439] | 8.7% | +0.00002 | 0.0155 | 0.0534 | 8.73 |
| `balanced_flat` | 500 | 20 | 0.0607 [0.0602, 0.0613] | 12.1% | +0.00016 | 0.0200 | 0.0757 | 16.54 |
| `rare_event` | 500 | 10 | 0.0067 [0.0065, 0.0068] | 33.3% | +0.00010 | 0.0088 | 0.0123 | 2.41 |
| `rare_event` | 500 | 20 | 0.0092 [0.0090, 0.0093] | 45.7% | +0.00019 | 0.0124 | 0.0169 | 4.30 |
| `rare_event` | 2000 | 10 | 0.0033 [0.0033, 0.0034] | 16.8% | +0.00003 | 0.0053 | 0.0063 | 2.91 |
| `ultra_rare` | 500 | 10 | 0.0026 [0.0025, 0.0027] | 52.0% | +0.00000 | 0.0013 | 0.0057 | 1.00 |
| `ultra_rare` | 2000 | 10 | 0.0013 [0.0012, 0.0013] | 25.3% | +0.00000 | 0.0006 | 0.0031 | 1.01 |

**Key observations:** (1) Kumar et al.'s unclamped `debiased L2^2` removes the quadratic bias almost completely (mean within `~1e-4` of 0, slightly negative on wide bins due to the exact within-bin variance excess `Var_b(p) / (n_b - 1)`), **but** taking `sqrt(max(0, debiased_L2^2))` reintroduces positive bias because negative fluctuations are clamped to zero. (2) Scikit-learn 1.10's `n_bins='cube_root'` (`ceil(n^(1/3))`) keeps uniform `ECE_L1` bias substantially smaller than fixed `B = 20` or `B = 50` at `n = 500` (`B = 8`), though it does not eliminate upward bias. (3) On `rare_event` (`mean p = 0.02`) and `ultra_rare` (`mean p = 0.005`), uniform binning collapses almost all probability mass into 1-2 low bins while quantile binning spreads mass across all `B` bins — increasing `quantile_ece_l1` bias relative to `uniform_ece_l1` under `H0`.

### Table 2.2: Model-Ranking Flips Caused by Binned ECE Finite-Sample Bias

| Scenario | `n` | `B` | Mean `ECE_A` | Mean `ECE_B` | Naive ECE Flips (95% CP CI) | Brier Correct (95% CP CI) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `both_calibrated_uniform_vs_flat_beta5` | 500 | 10 | 0.0448 | 0.0443 | 52.20% [49.98%, 54.41%] | 100.00% [99.82%, 100.00%] |
| `both_calibrated_uniform_vs_flat_beta5` | 500 | 20 | 0.0627 | 0.0615 | 54.45% [52.24%, 56.65%] | 100.00% [99.82%, 100.00%] |
| `both_calibrated_uniform_vs_flat_beta5` | 2000 | 10 | 0.0222 | 0.0220 | 52.10% [49.88%, 54.31%] | 100.00% [99.82%, 100.00%] |
| `both_calibrated_uniform_vs_flat_beta5` | 2000 | 20 | 0.0314 | 0.0307 | 53.35% [51.14%, 55.56%] | 100.00% [99.82%, 100.00%] |
| `perfect_continuous_vs_miscalibrated_coarse` | 500 | 10 | 0.0446 | 0.0251 | 91.50% [90.19%, 92.69%] | 100.00% [99.82%, 100.00%] |
| `perfect_continuous_vs_miscalibrated_coarse` | 500 | 20 | 0.0627 | 0.0249 | 99.60% [99.21%, 99.83%] | 100.00% [99.82%, 100.00%] |
| `perfect_continuous_vs_miscalibrated_coarse` | 2000 | 10 | 0.0222 | 0.0169 | 72.60% [70.59%, 74.55%] | 100.00% [99.82%, 100.00%] |
| `perfect_continuous_vs_miscalibrated_coarse` | 2000 | 20 | 0.0314 | 0.0169 | 94.00% [92.87%, 95.00%] | 100.00% [99.82%, 100.00%] |
| `exact_continuous_vs_rounded_1dp` | 500 | 20 | 0.0627 | 0.0453 | 99.50% [99.08%, 99.76%] | 79.00% [77.15%, 80.77%] |
| `exact_continuous_vs_rounded_1dp` | 500 | 50 | 0.0984 | 0.0455 | 100.00% [99.82%, 100.00%] | 78.40% [76.53%, 80.19%] |
| `exact_continuous_vs_rounded_1dp` | 2000 | 20 | 0.0313 | 0.0240 | 96.60% [95.71%, 97.35%] | 94.80% [93.73%, 95.73%] |
| `exact_continuous_vs_rounded_1dp` | 2000 | 50 | 0.0495 | 0.0242 | 100.00% [99.82%, 100.00%] | 94.55% [93.46%, 95.50%] |

## 3. Study B: Differential Library Audit & Bin-Boundary / Tie Traps

### Table 3.1: Honest Agreement Audit Against Exact `Fraction` Oracles

| Dataset | `brier_score_loss` `|diff|` | `IsotonicRegression` max prob `|diff|` | CORP `MCB` `|diff|` | `calibration_curve` uniform max `|diff|` | `calibration_curve` quantile max `|diff|` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `continuous_balanced_n400` | `2.78e-17` | `0.00e+00` | `2.43e-17` | `2.22e-16` | `2.22e-16` |
| `rare_event_n500` | `0.00e+00` | `0.00e+00` | `2.39e-18` | `0.00e+00` | `2.08e-17` |
| `tied_tree_n500` | `1.39e-17` | `0.00e+00` | `1.73e-17` | `6.66e-16` | `6.66e-16` |

All four scikit-learn APIs agree with exact rational arithmetic to IEEE-754 float64 rounding precision (`<= 1e-15`) **when evaluated under their exact mathematical conventions** (right-closed `searchsorted(..., side='left')` for `calibration_curve`, tie-averaged primary PAV for `IsotonicRegression`).

### Table 3.2: Float64 `np.histogram(..., bins=np.linspace(0, 1, B+1))` Boundary Bug

DIY Python ECE implementations frequently compute left-closed bins via `np.histogram` / `np.digitize(..., right=False)` with `np.linspace(0, 1, B + 1)`. Because float64 `np.linspace` rounds edges such as `3/10 -> 0.30000000000000004 > 0.3` upward, exact decimal grid probabilities (e.g. 10-tree or 20-tree Random Forests) fall into the wrong bin and create spurious empty bins. Note that when merged adjacent bins share the same gap sign (as in `{k/10}` below), `ECE_L1` can accidentally remain unchanged even while reliability diagram bins and counts are corrupted; whenever merged bins have opposite-sign errors (as in `{k/20}`), `ECE_L1` itself is silently biased.

| Grid | Misbinned Samples | Empty Bins (Exact Left) | Empty Bins (`np.histogram`) | Exact Left `ECE_L1` | `np.histogram` `ECE_L1` | `|diff|` | Exact Right (`sklearn`) `ECE_L1` |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `{k/10 : k=0..10} (e.g. 10-tree RF)` | 276/1000 (27.6%) | `[]` | `[3, 7]` | 0.05030 | 0.05030 | 0.00000 | 0.05030 |
| `{k/20 : k=0..20} (e.g. 20-tree RF)` | 348/1000 (34.8%) | `[]` | `[3, 7, 12, 14, 17]` | 0.05800 | 0.05720 | 0.00080 | 0.05800 |

### Table 3.3: `sklearn.calibration.calibration_curve` Unweighted-ECE Anti-Pattern

Because `calibration_curve` drops empty bins and does not return bin counts, computing `np.mean(np.abs(prob_true - prob_pred))` yields unweighted bin averages. Even under `strategy='quantile'`, ties produce duplicate percentile edges that silently drop bins and break equal bin weights.

| Dataset | Strategy | Returned / Req. Bins | Exact Weighted `ECE_L1` | Unweighted `calibration_curve` | Error (`Unw - W`) | Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `continuous_balanced_n400` | `uniform` | 10/10 | 0.04851 | 0.05052 | +0.00201 | 1.04x |
| `continuous_balanced_n400` | `quantile` | 10/10 | 0.04488 | 0.04488 | +0.00000 | 1.00x |
| `rare_event_n500` | `uniform` | 2/10 | 0.00895 | 0.01289 | +0.00394 | 1.44x |
| `rare_event_n500` | `quantile` | 10/10 | 0.01192 | 0.01192 | +0.00000 | 1.00x |
| `tied_tree_n500` | `uniform` | 5/10 | 0.03120 | 0.04284 | +0.01164 | 1.37x |
| `tied_tree_n500` | `quantile` | 5/10 | 0.03120 | 0.04284 | +0.01164 | 1.37x |

### Table 3.4: Adaptive Equal-Mass ACE Order-Dependence & Exact Murphy Residual

On `tied_tree_n500` (`B = 10`), exact `Fraction` equal-mass ACE is `0.03120` when tie-averaged (permutation-invariant), but varies from `0.08000` to `0.11720` (adversarial spread `0.03720`) and across 50 random row shuffles spans `[0.03520, 0.05400]` (spread `0.01880`).

| Partition (`continuous_balanced_n400`) | Brier | Reliability | Resolution | Uncertainty | Within-Bin Discretization | Naive Residual | Exact Identity Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unique` | 0.166110 | 0.166110 | 0.249694 | 0.249694 | +0.000000 | +0.000000 | `0.00e+00` |
| `uniform_B5` | 0.166110 | 0.001393 | 0.078946 | 0.249694 | -0.006031 | -0.006031 | `0.00e+00` |
| `uniform_B10` | 0.166110 | 0.003575 | 0.084899 | 0.249694 | -0.002261 | -0.002261 | `0.00e+00` |
| `uniform_B20` | 0.166110 | 0.005669 | 0.088404 | 0.249694 | -0.000849 | -0.000849 | `0.00e+00` |

## 4. Study C: Calibration Hypothesis Tests (Type I Error & Power)

Six tests evaluated at nominal `alpha = 0.05` across `R = 2000` MC replicates per scenario (`M = 199` resamples for consistency/bootstrap tests). All intervals are exact Clopper-Pearson 95% CIs.

### Table 4.1: Rejection Rates Across Null (`H0`) and Miscalibrated (`H1`) Scenarios

| Scenario | Kind | Spiegelhalter Z | HL External (`df=G`) | HL In-Sample (`df=G-2`) | Null-Boot ECE (`B=10`) | Debiased L2 Boot | Isotonic CORP MCB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `null_balanced_n500` | null | 4.70% [3.81%, 5.72%] | 4.70% [3.81%, 5.72%] | 12.10% [10.70%, 13.61%] | 4.65% [3.77%, 5.67%] | 25.45% [23.55%, 27.42%] | 5.05% [4.13%, 6.10%] |
| `null_balanced_n2000` | null | 4.90% [4.00%, 5.94%] | 4.50% [3.63%, 5.50%] | 10.30% [9.00%, 11.72%] | 5.15% [4.22%, 6.21%] | 24.25% [22.39%, 26.19%] | 5.00% [4.09%, 6.05%] |
| `null_rare_n500` | null | 4.75% [3.86%, 5.78%] | 11.20% [9.85%, 12.66%] | 14.45% [12.94%, 16.07%] | 4.85% [3.95%, 5.88%] | 22.85% [21.03%, 24.75%] | 4.45% [3.59%, 5.45%] |
| `alt_overconfident_n500` | alternative | 99.60% [99.21%, 99.83%] | 96.70% [95.82%, 97.44%] | 98.60% [97.98%, 99.07%] | 89.50% [88.07%, 90.81%] | 93.30% [92.11%, 94.36%] | 84.35% [82.68%, 85.92%] |
| `alt_logit_shift_n500` | alternative | 4.90% [4.00%, 5.94%] | 59.80% [57.61%, 61.96%] | 74.15% [72.17%, 76.06%] | 66.45% [64.33%, 68.52%] | 88.90% [87.44%, 90.24%] | 69.05% [66.97%, 71.07%] |
| `alt_nonmonotone_wave_n500` | alternative | 86.90% [85.34%, 88.35%] | 61.45% [59.28%, 63.59%] | 73.90% [71.92%, 75.81%] | 56.10% [53.89%, 58.29%] | 80.85% [79.06%, 82.55%] | 57.85% [55.65%, 60.03%] |
| `alt_rare_miscal_n500` | alternative | 31.25% [29.22%, 33.33%] | 5.35% [4.40%, 6.43%] | 7.80% [6.66%, 9.06%] | 18.65% [16.96%, 20.43%] | 46.85% [44.64%, 49.07%] | 0.60% [0.31%, 1.05%] |

**Key findings:** (1) Misapplying in-sample Hosmer-Lemeshow (`df = G - 2`) to held-out predictions more than doubles Type I error (`10.30%–14.45%`), and even external `df = G` inflates to `11.20% [9.85%, 12.66%]` on rare events (`n = 500`) where expected cell counts fall below 5. (2) Nonparametric case-bootstrapping Kumar's debiased `L2^2` is **severely anti-conservative** (`25.45% [23.55%, 27.42%]` at `n = 500`, `24.25% [22.39%, 26.19%]` at `n = 2000`): under `H0`, true `CE_2^2 = 0` is a degenerate boundary point, and resampling around nonzero empirical bin gaps pushes the 5th bootstrap percentile above 0 roughly a quarter of the time. (3) Spiegelhalter Z controls Type I error across all three nulls (including rare events) and leads power on overconfidence, non-monotone waves, and rare-event over-prediction, **but is blind** (`4.90%`) to symmetric intercept shifts where `E[1 - 2p] = 0`. (4) Both consistency-resampling tests (`null_bootstrap_ece_uniform` and bin-free `corp_isotonic_mcb`) achieve exact finite-sample Type I error across balanced and rare nulls; however, `corp_isotonic_mcb` suffers **variance-inflation masking** (`0.60% [0.31%, 1.05%]` power) on rare-event over-prediction (`p = 1.6 q << 0.5`) because null draws `Y* ~ Bernoulli(p)` have `~1.6x` higher variance than true `Y ~ Bernoulli(q)`, inflating the null PAV overfitting noise above the observed MCB.

## 5. Study D: Brier Score vs ECE Paradoxes & Temperature Scaling Artifacts

### Table 5.1: Sharp Calibrated vs Constant Base-Rate Predictor (`R = 2000`)

| `n` | Model | Brier (95% CI) | Uniform `ECE_L1` (`B=10`) | Uniform `ECE_L1` (`B=20`) | CORP `MCB` | CORP `DSC` |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 500 | `constant_base_rate` | 0.2500 [0.2500, 0.2500] | 0.0173 | 0.0173 | 0.00044 | 0.0000 |
| 500 | `sharp_calibrated` | 0.0937 [0.0934, 0.0941] | 0.0342 | 0.0484 | 0.00681 | 0.1629 |
| 500 | `sharp_mild_overconfident_T080` | 0.0946 [0.0942, 0.0950] | 0.0405 | 0.0526 | 0.00761 | 0.1629 |
| 2000 | `constant_base_rate` | 0.2500 [0.2500, 0.2500] | 0.0088 | 0.0088 | 0.00012 | 0.0000 |
| 2000 | `sharp_calibrated` | 0.0939 [0.0937, 0.0940] | 0.0171 | 0.0243 | 0.00284 | 0.1583 |
| 2000 | `sharp_mild_overconfident_T080` | 0.0947 [0.0945, 0.0949] | 0.0283 | 0.0329 | 0.00375 | 0.1583 |

Head-to-head against the sharp perfectly calibrated predictor (`Beta(0.3, 0.3)`), the uninformative constant `p = 0.5` predictor achieves lower uniform `ECE_L1` (`B = 10`) in `87.75% [86.23%, 89.16%]` of trials at `n = 500` (`96.95% [96.10%, 97.66%]` at `B = 20`) and `85.85% [84.24%, 87.35%]` at `n = 2000` (`96.55% [95.65%, 97.31%]` at `B = 20`), whereas Brier score prefers the sharp calibrated model in `100.00% [99.82%, 100.00%]` of trials.

### Table 5.2: Temperature Scaling Sweep (`n = 20000`)

| Regime | `T` | Brier | NLL | Uniform `ECE_L1` (`B=15`) | CORP `MCB` | CORP `DSC` | Active Bins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_overconfidence_true_T_1.54` | 0.50 | 0.19971 | 0.74023 | 0.15334 | 0.028806 | 0.07909 | 15 |
| `pure_overconfidence_true_T_1.54` | 0.65 | 0.18989 | 0.63332 | 0.12479 | 0.018987 | 0.07909 | 15 |
| `pure_overconfidence_true_T_1.54` | 0.80 | 0.18288 | 0.57676 | 0.09921 | 0.011975 | 0.07909 | 15 |
| `pure_overconfidence_true_T_1.54` | 1.00 | 0.17682 | 0.53852 | 0.06826 | 0.005912 | 0.07909 | 15 |
| `pure_overconfidence_true_T_1.54` | 1.25 | 0.17294 | 0.51912 | 0.03572 | 0.002032 | 0.07909 | 15 |
| `pure_overconfidence_true_T_1.54` | 1.54 | 0.17170 | 0.51420 | 0.00908 | 0.000791 | 0.07909 | 15 |
| `pure_overconfidence_true_T_1.54` | 2.00 | 0.17355 | 0.52095 | 0.03814 | 0.002639 | 0.07909 | 15 |
| `pure_overconfidence_true_T_1.54` | 3.00 | 0.18270 | 0.54755 | 0.09298 | 0.011793 | 0.07909 | 15 |
| `intercept_shift_plus_0.8` | 0.50 | 0.21537 | 0.71843 | 0.18077 | 0.047242 | 0.08185 | 15 |
| `intercept_shift_plus_0.8` | 0.65 | 0.20441 | 0.63326 | 0.16399 | 0.036276 | 0.08185 | 15 |
| `intercept_shift_plus_0.8` | 0.80 | 0.19714 | 0.59111 | 0.15272 | 0.029014 | 0.08185 | 15 |
| `intercept_shift_plus_0.8` | 1.00 | 0.19151 | 0.56540 | 0.13897 | 0.023380 | 0.08185 | 15 |
| `intercept_shift_plus_0.8` | 1.25 | 0.18862 | 0.55519 | 0.12451 | 0.020491 | 0.08185 | 15 |
| `intercept_shift_plus_0.8` | 1.54 | 0.18851 | 0.55574 | 0.11543 | 0.020380 | 0.08185 | 15 |
| `intercept_shift_plus_0.8` | 2.00 | 0.19151 | 0.56534 | 0.12712 | 0.023380 | 0.08185 | 15 |
| `intercept_shift_plus_0.8` | 3.00 | 0.20079 | 0.58946 | 0.15669 | 0.032657 | 0.08185 | 13 |

On `pure_overconfidence_true_T_1.54`, temperature scaling at `T = 1.54` drives Brier, NLL, ECE, and CORP `MCB` to their simultaneous minimum while preserving discrimination (`DSC`). On `intercept_shift_plus_0.8`, scaling logits by any `T` cannot remove the base-rate shift around `p = 0.5`: CORP `MCB` remains elevated across all `T`, while over-tempering (`T = 3.0`) shrinks active uniform bins from 15 to 13 without fixing miscalibration.

### Table 5.3: Tuning Temperature `T` on Validation Proper Rules vs Binned ECE

Across `R = 500` splits (`n_val = 400`, `n_test = 2000`, true `T* = 1.5`):

| Validation Objective | `T_hat` Mean | `T_hat` SD | `T_hat` RMSE | Held-out Test Brier (95% CI) | Held-out Test CORP `MCB` (95% CI) |
| --- | ---: | ---: | ---: | --- | --- |
| Validation NLL (proper) | 1.498 | 0.167 | 0.166 | 0.17715 [0.17676, 0.17754] | 0.00390 [0.00383, 0.00396] |
| Validation Brier (proper) | 1.504 | 0.183 | 0.183 | 0.17721 [0.17682, 0.17760] | 0.00396 [0.00389, 0.00403] |
| Validation Uniform `ECE_L1` (`B=15`) | 1.571 | 0.294 | 0.302 | 0.17772 [0.17733, 0.17812] | 0.00447 [0.00434, 0.00460] |

Validation NLL beats validation `ECE_L1` tuning on held-out test CORP `MCB` in `69.80% [65.57%, 73.80%]` of splits and on held-out test Brier score in `69.80% [65.57%, 73.80%]` of splits.

## 6. Practical Recommendations & Reproducing This Report

1. **Never report binned ECE alone or rank models by naive binned ECE.** Always pair a strictly proper scoring rule (Brier or log loss) with its CORP (`MCB`, `DSC`, `UNC`) or exact Murphy decomposition, and report a calibration hypothesis test p-value.
2. **Do not compute ECE from unweighted `sklearn.calibration.calibration_curve` outputs**, and avoid `np.histogram(..., bins=np.linspace(0, 1, B+1))` on discretized or grid probabilities.
3. **Match the calibration test to the regime:** Use consistency resampling (`corp_isotonic_mcb` or `null_bootstrap_ece`) for exact finite-sample Type I control, paired with signed Spiegelhalter Z (or calibration-in-the-large intercept check) to catch rare-event over-prediction where variance-inflation masks CORP/HL power. Never use `df = G - 2` Hosmer-Lemeshow on held-out predictions or naive case-bootstrap CIs on Kumar's debiased `L2^2`.
4. **Tune post-hoc calibrators (like temperature scaling) with smooth proper rules (NLL or Brier), never discontinuous binned ECE.**

### Reproduce End-to-End

```bash
uv run calcheck verify
uv run calcheck study --results-dir results
uv run calcheck report --results-dir results --output REPORT.md
uv run pytest
```
