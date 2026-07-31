"""Reproduction helpers for Nabi et al. (Environmental Science & Technology, 2014)."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .io import load_numeric_matrix
from .model import (
    OV17,
    SE30,
    ORIGINAL_PROPERTY_ROWS,
    Calibration,
    Nabi2014ReferenceData,
    _linear_interpolate_extrapolate,
    _log_l2_from_retention,
    _training_basis,
    fit_instrument_calibration,
)


FloatArray = NDArray[np.float64]

PROPERTY_NAMES = (
    "log pL (Pa)",
    "delta Hvap (kJ/mol)",
    "log Kh-a",
    "log Ko-a",
    "log KOC-a",
    "log Ka-w",
    "log SwL (mol/m3)",
    "log Ko-w",
    "log KOC-w",
    "log KDOC-w",
    "log BCF",
)

# Values as printed in the paper. Uncertainties are symmetric summaries of the
# 95% bootstrap intervals reported with 1,000 resamplings.
PUBLISHED_TABLE1 = np.array(
    [
        [-1.87, 0.0, 6.31, 0.06, 0.0, 0.17, 0.30, 0.986],
        [16.0, 0.0, 14.3, 0.5, 0.0, 1.2, 3.0, 0.98],
        [1.926, -0.869, 0.241, 0.001, 0.007, 0.004, 0.0043, 0.999997],
        [1.77, 0.0, 0.51, 0.07, 0.0, 0.14, 0.24, 0.989],
        [1.77, 1.65, 0.19, 0.04, 0.32, 0.12, 0.23, 0.992],
        [-0.20, -7.04, -0.51, 0.12, 0.69, 0.33, 0.51, 0.87],
        [-1.61, 6.88, 3.36, 0.11, 0.75, 0.32, 0.50, 0.93],
        [1.38, -6.40, 0.34, 0.08, 0.61, 0.19, 0.37, 0.95],
        [1.30, -4.15, -0.21, 0.06, 0.45, 0.14, 0.32, 0.96],
        [1.49, -4.62, -0.31, 0.07, 0.50, 0.19, 0.39, 0.95],
        [1.36, -4.53, 0.66, 0.06, 0.52, 0.17, 0.35, 0.95],
    ],
    dtype=float,
)

PUBLISHED_TABLE2 = {
    "A": np.array([0.237, -0.17, 0.12, 0.990, 0.81, 0.085, 0.89]),
    "B": np.array([0.229, 0.0, 0.13, 0.988, 0.61, 0.091, 0.89]),
    "C": np.array([0.227, 0.0, 0.13, 0.987, 0.51, 0.087, 0.89]),
}

PUBLISHED_TABLE3 = np.array(
    [
        [43, 0.19, 0.992, 0.20, 0.991, 0.20, 0.991, 0.41, 0.97],
        [36, 4.9, 0.95, 4.8, 0.96, 5.0, 0.95, 4.0, 0.97],
        [50, 0.26, 0.986, 0.30, 0.98, 0.30, 0.98, np.nan, np.nan],
        [27, 0.38, 0.97, 0.40, 0.96, 0.41, 0.96, 0.40, 0.96],
        [20, 0.28, 0.96, 0.27, 0.96, 0.26, 0.97, 0.33, 0.96],
        [41, 0.47, 0.92, 0.42, 0.96, 0.41, 0.96, 0.64, 0.93],
        [36, 0.44, 0.92, 0.43, 0.92, 0.37, 0.94, 0.46, 0.93],
        [44, 0.33, 0.93, 0.36, 0.93, 0.30, 0.95, 0.27, 0.96],
        [27, 0.34, 0.92, 0.32, 0.93, 0.30, 0.94, 0.45, 0.87],
        [21, 0.36, 0.94, 0.48, 0.88, 0.41, 0.92, 0.32, 0.95],
        [24, 0.31, 0.94, 0.34, 0.95, 0.30, 0.96, 0.24, 0.97],
    ],
    dtype=float,
)


@dataclass(frozen=True)
class Eq5Fit:
    coefficients: FloatArray
    uncertainty: FloatArray
    targets: FloatArray
    predictions: FloatArray
    rmse: FloatArray
    r2: FloatArray
    retained_u2: NDArray[np.bool_]
    beta_so: float


@dataclass(frozen=True)
class CalibrationFit:
    calibration: Calibration
    rmse_u1: float
    r2_u1: float
    rmse_u2: float
    r2_u2: float


@dataclass(frozen=True)
class SiTrainingData:
    names: tuple[str, ...]
    descriptors: FloatArray
    properties: FloatArray


@dataclass(frozen=True)
class SiTestSet1:
    names: tuple[str, ...]
    retention: dict[str, FloatArray]
    descriptors: FloatArray


@dataclass(frozen=True)
class PredictionStatistic:
    n: int
    rmse: float
    r2: float


def _quality(observed: FloatArray, predicted: FloatArray) -> tuple[float, float]:
    rmse = float(np.sqrt(np.mean((predicted - observed) ** 2)))
    r2 = float(np.corrcoef(observed, predicted)[0, 1] ** 2)
    return rmse, r2


def _bootstrap_half_width(
    design: FloatArray,
    target: FloatArray,
    n_boot: int,
    rng: np.random.Generator,
) -> FloatArray:
    n = len(target)
    coefficients = np.empty((n_boot, design.shape[1]), dtype=float)
    for bootstrap_index in range(n_boot):
        sampled = rng.integers(0, n, size=n)
        coefficients[bootstrap_index] = np.linalg.lstsq(
            design[sampled], target[sampled], rcond=None
        )[0]
    lower, upper = np.quantile(coefficients, [0.025, 0.975], axis=0)
    return (upper - lower) / 2.0


def fit_eq5_reproduction(
    training_parameters: FloatArray,
    abraham_coefficients: FloatArray,
    experimental_properties: FloatArray,
    *,
    n_boot: int = 1000,
    seed: int = 2014,
) -> Eq5Fit:
    """Refit paper equation 5, including its bootstrap term-removal rule."""

    y_matrix, p1, p2, beta_so = _training_basis(
        training_parameters, abraham_coefficients
    )
    u1 = p1
    u2 = p2 - beta_so * p1
    full_design = np.column_stack([u1, u2, np.ones(len(u1))])
    reduced_design = np.column_stack([u1, np.ones(len(u1))])

    targets = np.empty((len(u1), len(ORIGINAL_PROPERTY_ROWS)), dtype=float)
    predictions = np.empty_like(targets)
    coefficients = np.empty((len(ORIGINAL_PROPERTY_ROWS), 3), dtype=float)
    uncertainty = np.empty_like(coefficients)
    retained_u2 = np.ones(len(ORIGINAL_PROPERTY_ROWS), dtype=bool)
    rng = np.random.default_rng(seed)

    for property_column, coefficient_row in enumerate(ORIGINAL_PROPERTY_ROWS):
        target = y_matrix @ abraham_coefficients[coefficient_row]
        measured = experimental_properties[:, property_column]
        measured_mask = np.isfinite(measured)
        target[measured_mask] = measured[measured_mask]
        targets[:, property_column] = target

        full_coefficients = np.linalg.lstsq(full_design, target, rcond=None)[0]
        full_uncertainty = _bootstrap_half_width(
            full_design, target, n_boot, rng
        )
        if full_uncertainty[1] > abs(full_coefficients[1]):
            retained_u2[property_column] = False
            reduced_coefficients = np.linalg.lstsq(
                reduced_design, target, rcond=None
            )[0]
            reduced_uncertainty = _bootstrap_half_width(
                reduced_design, target, n_boot, rng
            )
            coefficients[property_column] = [
                reduced_coefficients[0],
                0.0,
                reduced_coefficients[1],
            ]
            uncertainty[property_column] = [
                reduced_uncertainty[0],
                0.0,
                reduced_uncertainty[1],
            ]
        else:
            coefficients[property_column] = full_coefficients
            uncertainty[property_column] = full_uncertainty
        predictions[:, property_column] = (
            full_design @ coefficients[property_column]
        )

    rmse = np.empty(len(PROPERTY_NAMES), dtype=float)
    r2 = np.empty_like(rmse)
    for property_column in range(len(PROPERTY_NAMES)):
        rmse[property_column], r2[property_column] = _quality(
            targets[:, property_column], predictions[:, property_column]
        )

    return Eq5Fit(
        coefficients=coefficients,
        uncertainty=uncertainty,
        targets=targets,
        predictions=predictions,
        rmse=rmse,
        r2=r2,
        retained_u2=retained_u2,
        beta_so=beta_so,
    )


def evaluate_calibration(
    alkanes: FloatArray,
    calibration_analytes: FloatArray,
    beta_so: float,
) -> CalibrationFit:
    """Calculate the central equation 6/7 values and paper fit statistics."""

    calibration = fit_instrument_calibration(
        alkanes, calibration_analytes, beta_so
    )
    retention = calibration_analytes[:, :2]
    descriptor_matrix = np.column_stack(
        [calibration_analytes[:, 2:8], np.ones(len(calibration_analytes))]
    )
    observed_log_l1 = descriptor_matrix @ SE30
    observed_log_l2 = descriptor_matrix @ OV17
    carbon_reference = _linear_interpolate_extrapolate(
        alkanes[:, 1], alkanes[:, 0], retention[:, 0]
    )
    predicted_log_l1 = np.polyval(calibration.alpha_12, carbon_reference)
    predicted_log_l2 = _log_l2_from_retention(
        calibration.alpha_3, retention, alkanes
    )
    observed_u2 = observed_log_l2 - beta_so * observed_log_l1
    predicted_u2 = predicted_log_l2 - beta_so * predicted_log_l1
    rmse_u1, r2_u1 = _quality(observed_log_l1, predicted_log_l1)
    rmse_u2, r2_u2 = _quality(observed_u2, predicted_u2)
    return CalibrationFit(
        calibration=calibration,
        rmse_u1=rmse_u1,
        r2_u1=r2_u1,
        rmse_u2=rmse_u2,
        r2_u2=r2_u2,
    )


def _csv_rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def _number(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def load_si_training_data(si_directory: Path) -> SiTrainingData:
    rows = _csv_rows(si_directory / "05-S4.csv")
    records = []
    for row in rows[3:]:
        if not row or not row[0].strip() or row[0].strip() == "a":
            break
        records.append(row)
    return SiTrainingData(
        names=tuple(row[0] for row in records),
        descriptors=np.asarray(
            [[_number(value) for value in row[1:7]] for row in records],
            dtype=float,
        ),
        properties=np.asarray(
            [[_number(value) for value in row[7:18]] for row in records],
            dtype=float,
        ),
    )


def load_si_test_set1(si_directory: Path) -> SiTestSet1:
    rows = _csv_rows(si_directory / "02-S1.csv")
    records = rows[3:53]
    return SiTestSet1(
        names=tuple(row[1] for row in records),
        retention={
            "A": np.asarray(
                [[_number(row[2]), _number(row[3])] for row in records]
            ),
            "B": np.asarray(
                [[_number(row[4]), _number(row[5])] for row in records]
            ),
            "C": np.asarray(
                [[_number(row[6]), _number(row[7])] for row in records]
            ),
        },
        descriptors=np.asarray(
            [[_number(value) for value in row[8:14]] for row in records],
            dtype=float,
        ),
    )


def load_si_alkanes(si_directory: Path) -> dict[str, FloatArray]:
    rows = _csv_rows(si_directory / "04-S3.csv")
    records = [row for row in rows[3:] if row and row[0].strip()]
    carbon_numbers = np.arange(9, 9 + len(records), dtype=float)
    return {
        program: np.column_stack(
            [
                carbon_numbers,
                np.asarray(
                    [
                        [_number(row[first_col]), _number(row[first_col + 1])]
                        for row in records
                    ]
                ),
            ]
        )
        for program, first_col in (("A", 1), ("B", 3), ("C", 5))
    }


_TABLE3_SPECS = (
    ("08-S7.csv", 2, 10, 11, 12),
    ("09-S8.csv", 1, 2, 3, 4),
    ("10-S9.csv", 1, 1, 2, 3),
    ("11-S10.csv", 1, 3, 4, 5),
    ("12-S11.csv", 1, 2, 3, 4),
    ("13-S12.csv", 1, 4, 5, 6),
    ("14-S13.csv", 2, 8, 9, 10),
    ("16-S15.csv", 1, 1, 2, 3),
    ("17-S16.csv", 1, 3, 4, 5),
    ("18-S17.csv", 1, 2, 3, 4),
    ("19-S18.csv", 1, 3, 4, 5),
)


def _name_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def reproduce_table3(
    reference: Nabi2014ReferenceData,
    si_directory: Path,
) -> list[dict[str, PredictionStatistic | None]]:
    """Combine SI experimental selections with programs A/B/C predictions."""

    test_set = load_si_test_set1(si_directory)
    name_lookup = {
        _name_key(name): index for index, name in enumerate(test_set.names)
    }
    name_lookup.update(
        {
            _name_key(
                "1,3-cyclopentadiene, 1,2,3,4,5,5-hexachloro-"
            ): 9,
            _name_key(
                "1,3-butadiene, 1,1,2,3,4,4-hexachloro-"
            ): 10,
            _name_key("naphthalene, 2-chloro-"): 47,
        }
    )
    predictions = {
        program: load_numeric_matrix(
            reference.output_dir
            / f"predicted_properties_test_prog{program}.dat"
        )[:50]
        for program in ("A", "B", "C")
    }

    results: list[dict[str, PredictionStatistic | None]] = []
    for property_index, spec in enumerate(_TABLE3_SPECS):
        filename, header_row, experimental_col, a_pred_col, asm_col = spec
        rows = _csv_rows(si_directory / filename)
        records: list[tuple[int, float, float]] = []
        for row in rows[header_row + 1 :]:
            if not row or not row[0].strip():
                break
            experimental = _number(row[experimental_col])
            if not np.isfinite(experimental):
                continue
            published_a = _number(row[a_pred_col])
            index = name_lookup.get(_name_key(row[0]))
            if index is None and np.isfinite(published_a):
                candidate = int(
                    np.nanargmin(
                        np.abs(
                            predictions["A"][:, property_index] - published_a
                        )
                    )
                )
                if (
                    abs(
                        predictions["A"][candidate, property_index]
                        - published_a
                    )
                    < 5e-4
                ):
                    index = candidate
            if index is None:
                raise ValueError(f"Unmatched compound {row[0]!r} in {filename}")
            records.append((index, experimental, _number(row[asm_col])))

        observed = np.asarray([record[1] for record in records])
        property_result: dict[str, PredictionStatistic | None] = {}
        for program in ("A", "B", "C"):
            predicted = np.asarray(
                [
                    predictions[program][record[0], property_index]
                    for record in records
                ]
            )
            rmse, r2 = _quality(observed, predicted)
            property_result[program] = PredictionStatistic(
                n=len(records), rmse=rmse, r2=r2
            )

        # Kh-a values in the SI are the ASM source values, so the paper
        # correctly labels the ASM comparison as not applicable.
        if property_index == 2:
            property_result["ASM"] = None
        else:
            asm = np.asarray([record[2] for record in records])
            mask = np.isfinite(asm)
            rmse, r2 = _quality(observed[mask], asm[mask])
            property_result["ASM"] = PredictionStatistic(
                n=int(mask.sum()), rmse=rmse, r2=r2
            )
        results.append(property_result)
    return results
