"""Diagnostics for transferring the 2014 model to a user instrument program."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from solmap_reference.paper2014 import evaluate_calibration


PUBLISHED_PROGRAM_RANGES = {
    "alpha_1": (0.227, 0.237),
    "alpha_2": (-0.17, 0.0),
    "alpha_3_s": (0.51, 0.81),
    "rmse_u1": (0.12, 0.13),
    "r_squared_u1": (0.987, 0.990),
    "rmse_u2": (0.085, 0.091),
    "r_squared_u2": (0.89, 0.89),
}

PUBLISHED_ALKANE_COUNT_RANGE = (29, 32)


def _outside(values: pd.Series, lower: float, upper: float) -> int:
    numeric = values.to_numpy(float)
    return int(((numeric < lower) | (numeric > upper)).sum())


def instrument_calibration_diagnostics(
    alkanes: pd.DataFrame,
    calibration_analytes: pd.DataFrame,
    analytes: pd.DataFrame,
    *,
    beta_orth: float,
) -> dict[str, Any]:
    """Fit equations 6 and 7 and return JSON-ready quality information."""

    alkane_matrix = alkanes[
        ["carbon_number", "t1", "t2"]
    ].to_numpy(float)
    calibration_matrix = calibration_analytes[
        ["t1", "t2", "A", "B", "S", "E", "V", "L"]
    ].to_numpy(float)
    fit = evaluate_calibration(
        alkane_matrix,
        calibration_matrix,
        float(beta_orth),
    )
    alpha = fit.calibration

    alkane_t1_min = float(alkanes["t1"].min())
    alkane_t1_max = float(alkanes["t1"].max())
    calibration_t1_min = float(calibration_analytes["t1"].min())
    calibration_t1_max = float(calibration_analytes["t1"].max())
    calibration_t2_min = float(calibration_analytes["t2"].min())
    calibration_t2_max = float(calibration_analytes["t2"].max())

    outside_alkane_t1 = _outside(
        analytes["t1"],
        alkane_t1_min,
        alkane_t1_max,
    )
    outside_calibration_t1 = _outside(
        analytes["t1"],
        calibration_t1_min,
        calibration_t1_max,
    )
    outside_calibration_t2 = _outside(
        analytes["t2"],
        calibration_t2_min,
        calibration_t2_max,
    )

    warnings: list[str] = []
    if len(calibration_analytes) < 50:
        warnings.append(
            f"The calibration uses {len(calibration_analytes)} chemicals; "
            "Nabi et al. (2014) used 50. The paper does not define a universal "
            "minimum, so a smaller fit should be treated as exploratory."
        )
    if len(alkanes) < PUBLISHED_ALKANE_COUNT_RANGE[0]:
        warnings.append(
            f"The homologous series contains {len(alkanes)} n-alkanes. "
            "The published Programs A-C used 29-32 n-alkanes. This is a "
            "comparison benchmark rather than a universal minimum; a smaller "
            "series gives sparser interpolation and should still span the "
            "complete analyte elution window."
        )
    if outside_alkane_t1:
        warnings.append(
            f"{outside_alkane_t1} analyte(s) fall outside the n-alkane "
            "first-dimension range and require extrapolation."
        )
    if outside_calibration_t1 or outside_calibration_t2:
        warnings.append(
            f"{outside_calibration_t1} analyte(s) are outside the calibration "
            "t1 range and "
            f"{outside_calibration_t2} are outside the calibration t2 range. "
            "The 2014 method requires the calibration set to span the region "
            "of interest in both dimensions."
        )

    return {
        "method": "Nabi et al. (2014), equations 6 and 7",
        "fitted_parameters": {
            "alpha_1": float(alpha.alpha_1),
            "alpha_2": float(alpha.alpha_2),
            "alpha_3_s": float(alpha.alpha_3),
            "beta_orth_fixed": float(alpha.beta_so),
        },
        "fit_statistics": {
            "rmse_u1": float(fit.rmse_u1),
            "r_squared_u1": float(fit.r2_u1),
            "rmse_u2": float(fit.rmse_u2),
            "r_squared_u2": float(fit.r2_u2),
        },
        "published_program_ranges": {
            key: {"minimum": bounds[0], "maximum": bounds[1]}
            for key, bounds in PUBLISHED_PROGRAM_RANGES.items()
        },
        "calibration_size": {
            "n_alkanes": int(len(alkanes)),
            "n_calibration_chemicals": int(len(calibration_analytes)),
            "n_analytes": int(len(analytes)),
            "paper_reference_calibration_chemicals": 50,
            "published_program_alkane_count_range": list(
                PUBLISHED_ALKANE_COUNT_RANGE
            ),
        },
        "coverage": {
            "alkane_t1_range": [alkane_t1_min, alkane_t1_max],
            "calibration_t1_range": [
                calibration_t1_min,
                calibration_t1_max,
            ],
            "calibration_t2_range": [
                calibration_t2_min,
                calibration_t2_max,
            ],
            "analytes_outside_alkane_t1": outside_alkane_t1,
            "analytes_outside_calibration_t1": outside_calibration_t1,
            "analytes_outside_calibration_t2": outside_calibration_t2,
        },
        "interpretation": (
            "Published Program A-C ranges are comparison benchmarks, not "
            "automatic acceptance limits. Independent standards or holdout "
            "chemicals are still needed for method validation."
        ),
        "warnings": warnings,
    }


__all__ = [
    "PUBLISHED_ALKANE_COUNT_RANGE",
    "PUBLISHED_PROGRAM_RANGES",
    "instrument_calibration_diagnostics",
]