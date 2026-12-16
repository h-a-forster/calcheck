"""calcheck: Exact rational reference oracles and empirical audits for probabilistic calibration."""

from calcheck.exact import (
    BinnedCalibrationExact,
    CorpCalibrationExact,
    MurphyDecompositionExact,
    SpiegelhalterExact,
    adaptive_equal_mass_calibration_exact,
    corp_isotonic_calibration_exact,
    murphy_brier_decomposition_exact,
    quantile_binned_calibration_exact,
    spiegelhalter_exact,
    uniform_binned_calibration_exact,
)

__version__ = "0.1.0"

__all__ = [
    "BinnedCalibrationExact",
    "CorpCalibrationExact",
    "MurphyDecompositionExact",
    "SpiegelhalterExact",
    "__version__",
    "adaptive_equal_mass_calibration_exact",
    "corp_isotonic_calibration_exact",
    "murphy_brier_decomposition_exact",
    "quantile_binned_calibration_exact",
    "spiegelhalter_exact",
    "uniform_binned_calibration_exact",
]
