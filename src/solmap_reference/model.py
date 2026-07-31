"""Python implementation of the 11-property model in Nabi et al. (2014).

Scientific source:
Nabi et al., Environmental Science & Technology 48 (2014), 6814-6826,
https://doi.org/10.1021/es501674p.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .io import load_experimental_properties, load_numeric_matrix


FloatArray = NDArray[np.float64]

SE30 = np.array([0.125, 0.0, 0.190, 0.024, 0.0, 0.498, -0.194])
OV17 = np.array([0.263, 0.0, 0.653, 0.071, 0.0, 0.518, -0.372])
ORIGINAL_PROPERTY_ROWS = np.arange(2, 13)  # Published parameter rows 3:13


@dataclass(frozen=True)
class Calibration:
    """Instrument-specific transformation fitted from calibration analytes."""

    alpha_1: float
    alpha_2: float
    alpha_3: float
    beta_so: float

    @property
    def alpha_12(self) -> FloatArray:
        return np.array([self.alpha_1, self.alpha_2], dtype=float)


@dataclass(frozen=True)
class Nabi2014ReferenceData:
    """Paths and frozen data for the published Nabi et al. (2014) model."""

    root: Path

    @property
    def parameters_dir(self) -> Path:
        return self.root / "model_parameters"

    @property
    def input_dir(self) -> Path:
        return self.root / "users" / "input"

    @property
    def output_dir(self) -> Path:
        return self.root / "users" / "output"

    def training_parameters(self) -> FloatArray:
        return load_numeric_matrix(
            self.parameters_dir / "Abraham_parms_training_set.dat"
        )

    def abraham_coefficients(self) -> FloatArray:
        return load_numeric_matrix(self.parameters_dir / "Abraham_coeffs.dat")

    def experimental_properties(self) -> tuple[list[str], FloatArray]:
        return load_experimental_properties(
            self.parameters_dir / "expt_properties_training_set.dat"
        )

    def frozen_property_coefficients(self) -> FloatArray:
        """Read the 11 fitted lambda rows distributed with the 2014 model."""

        statistics = load_numeric_matrix(
            self.output_dir / "eq5_training_set_fit_statistics.dat"
        )
        if statistics.shape != (11, 8):
            raise ValueError(
                "Expected the original fit-statistics matrix to have shape (11, 8), "
                f"found {statistics.shape}"
            )
        return statistics[:, :3]

    def program_inputs(self, program: str) -> tuple[FloatArray, FloatArray, FloatArray]:
        program = program.upper()
        alkanes = load_numeric_matrix(
            self.input_dir / f"retention_times_alkanes_prog{program}.dat"
        )
        calibration = load_numeric_matrix(
            self.input_dir / f"retention_times_calibration_prog{program}.dat"
        )
        test = load_numeric_matrix(
            self.input_dir / f"retention_times_test_prog{program}.dat"
        )
        return alkanes, calibration, test


def _linear_interpolate_extrapolate(
    x: FloatArray, y: FloatArray, query: FloatArray
) -> FloatArray:
    """Apply linear interpolation with endpoint extrapolation."""

    order = np.argsort(x)
    x_sorted = np.asarray(x[order], dtype=float)
    y_sorted = np.asarray(y[order], dtype=float)
    query_array = np.asarray(query, dtype=float)

    if len(x_sorted) < 2 or np.any(np.diff(x_sorted) == 0):
        raise ValueError("Interpolation reference must contain distinct x values")

    result = np.interp(query_array, x_sorted, y_sorted)
    below = query_array < x_sorted[0]
    above = query_array > x_sorted[-1]

    lower_slope = (y_sorted[1] - y_sorted[0]) / (x_sorted[1] - x_sorted[0])
    upper_slope = (y_sorted[-1] - y_sorted[-2]) / (
        x_sorted[-1] - x_sorted[-2]
    )
    result[below] = y_sorted[0] + lower_slope * (
        query_array[below] - x_sorted[0]
    )
    result[above] = y_sorted[-1] + upper_slope * (
        query_array[above] - x_sorted[-1]
    )
    return result


def _training_basis(
    training_parameters: FloatArray,
    abraham_coefficients: FloatArray,
    group_flag: int = 0,
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    group = training_parameters[:, 6]
    if group_flag == 0:
        selected = np.ones(len(group), dtype=bool)
    else:
        selected = group == group_flag

    selected_parameters = training_parameters[selected, :6]
    interaction = selected_parameters[:, 0] * selected_parameters[:, 1]
    y_matrix = np.column_stack(
        [selected_parameters, np.ones(len(selected_parameters)), interaction]
    )

    p1 = y_matrix @ abraham_coefficients[0]
    p2 = y_matrix @ abraham_coefficients[1]
    beta_so = float(np.dot(p1, p2) / np.dot(p1, p1))
    basis = np.column_stack([p1, p2 - beta_so * p1, np.ones(len(p1))])
    return y_matrix, p1, p2, beta_so


def calculate_training_coordinates(
    training_parameters: FloatArray,
    abraham_coefficients: FloatArray,
) -> tuple[FloatArray, FloatArray, float]:
    """Return the logL and orthogonal coordinates defined in the 2014 paper."""

    _, p1, p2, beta_so = _training_basis(
        training_parameters, abraham_coefficients
    )
    log_l12 = np.column_stack([p1, p2])
    u12 = np.column_stack([p1, p2 - beta_so * p1])
    return log_l12, u12, beta_so


def calculate_unreduced_property_coefficients(
    training_parameters: FloatArray,
    abraham_coefficients: FloatArray,
    experimental_properties: FloatArray,
) -> FloatArray:
    """Fit central three-term coefficients before bootstrap-based term removal.

    This implements the deterministic centre of equation 5 in Nabi et al. (2014).
    Uncertainty and term selection are reproduced
    in a separately seeded calibration workflow.
    """

    y_matrix, _, _, _ = _training_basis(
        training_parameters, abraham_coefficients
    )
    _, _, _, beta_so = _training_basis(
        training_parameters, abraham_coefficients
    )
    p1 = y_matrix @ abraham_coefficients[0]
    p2 = y_matrix @ abraham_coefficients[1]
    basis = np.column_stack([p1, p2 - beta_so * p1, np.ones(len(p1))])

    coefficients: list[FloatArray] = []
    for property_column, coefficient_row in enumerate(ORIGINAL_PROPERTY_ROWS):
        target = y_matrix @ abraham_coefficients[coefficient_row]
        measured = experimental_properties[:, property_column]
        mask = np.isfinite(measured)
        target[mask] = measured[mask]
        coefficients.append(np.linalg.lstsq(basis, target, rcond=None)[0])

    return np.asarray(coefficients)


def _log_l2_from_retention(
    alpha_3: float,
    retention_times: FloatArray,
    alkanes: FloatArray,
) -> FloatArray:
    t1 = retention_times[:, 0]
    t2 = retention_times[:, 1]
    carbon_number = alkanes[:, 0]
    alkane_t1 = alkanes[:, 1]
    alkane_t2 = alkanes[:, 2]

    t2_reference = _linear_interpolate_extrapolate(alkane_t1, alkane_t2, t1)
    carbon_reference = _linear_interpolate_extrapolate(
        alkane_t1, carbon_number, t1
    )
    log_l2_reference = 0.2613 * carbon_reference - 0.5566
    ratio = (t2 - alpha_3) / (t2_reference - alpha_3)

    if np.any(ratio <= 0):
        raise ValueError(
            "The equation-7 log10 retention-time ratio is non-positive for this alpha_3"
        )

    return log_l2_reference + np.log10(ratio)


def fit_instrument_calibration(
    alkanes: FloatArray,
    calibration_analytes: FloatArray,
    beta_so: float,
) -> Calibration:
    """Fit equations 6 and 7 of Nabi et al. (2014)."""

    retention = calibration_analytes[:, :2]
    carbon_reference = _linear_interpolate_extrapolate(
        alkanes[:, 1], alkanes[:, 0], retention[:, 0]
    )

    absevlc = np.column_stack(
        [calibration_analytes[:, 2:8], np.ones(len(calibration_analytes))]
    )
    log_l1 = absevlc @ SE30
    log_l2 = absevlc @ OV17

    full_design = np.column_stack(
        [carbon_reference, np.ones(len(carbon_reference))]
    )
    alpha_12 = np.linalg.lstsq(full_design, log_l1, rcond=None)[0]

    # Nabi et al. (2014) use a 1,000-sample bootstrap confidence interval to decide
    # whether alpha_2 is statistically equivalent to zero. The published
    # reference outputs show that A retains the intercept while B and C
    # refit through zero. This deterministic standard-error check reproduces
    # those reference decisions without inheriting an unseeded bootstrap.
    full_residual = log_l1 - full_design @ alpha_12
    residual_variance = float(
        np.dot(full_residual, full_residual) / (len(log_l1) - 2)
    )
    coefficient_covariance = residual_variance * np.linalg.inv(
        full_design.T @ full_design
    )
    intercept_standard_error = float(
        np.sqrt(coefficient_covariance[1, 1])
    )
    if abs(float(alpha_12[1])) < intercept_standard_error:
        slope_through_zero = float(
            np.dot(carbon_reference, log_l1)
            / np.dot(carbon_reference, carbon_reference)
        )
        alpha_12 = np.array([slope_through_zero, 0.0])
    predicted_log_l1 = np.polyval(alpha_12, carbon_reference)
    delta_log_l12 = log_l2 - beta_so * log_l1

    initial_alpha_3 = float(
        min(np.min(retention[:, 1]), np.min(alkanes[:, 1])) / 4.0
    )

    def residual(alpha_3: float) -> FloatArray:
        predicted_log_l2 = _log_l2_from_retention(alpha_3, retention, alkanes)
        return predicted_log_l2 - beta_so * predicted_log_l1 - delta_log_l12

    # One-parameter Gauss-Newton iteration, matching the least-squares purpose
    # defined by equation 7 without requiring a general optimization package.
    t2_reference = _linear_interpolate_extrapolate(
        alkanes[:, 1], alkanes[:, 2], retention[:, 0]
    )
    upper_limit = float(
        min(np.min(retention[:, 1]), np.min(t2_reference)) - 1e-10
    )
    alpha_3 = min(initial_alpha_3, upper_limit)

    for _ in range(100):
        current_residual = residual(alpha_3)
        jacobian = (
            1.0 / (t2_reference - alpha_3)
            - 1.0 / (retention[:, 1] - alpha_3)
        ) / np.log(10.0)
        denominator = float(np.dot(jacobian, jacobian))
        if denominator == 0:
            raise RuntimeError("alpha_3 fit has a zero numerical derivative")
        step = -float(np.dot(jacobian, current_residual)) / denominator
        if abs(step) < 1e-13 * max(1.0, abs(alpha_3)):
            break

        current_objective = float(np.dot(current_residual, current_residual))
        accepted = False
        scale = 1.0
        for _ in range(30):
            candidate = min(alpha_3 + scale * step, upper_limit)
            candidate_residual = residual(candidate)
            candidate_objective = float(
                np.dot(candidate_residual, candidate_residual)
            )
            if candidate_objective < current_objective:
                alpha_3 = candidate
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break

    return Calibration(
        alpha_1=float(alpha_12[0]),
        alpha_2=float(alpha_12[1]),
        alpha_3=alpha_3,
        beta_so=beta_so,
    )


def predict_from_retention_times(
    retention_times: FloatArray,
    alkanes: FloatArray,
    calibration: Calibration,
    property_coefficients: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Predict logL coordinates, orthogonal coordinates, and 11 properties."""

    retention_times = np.atleast_2d(retention_times).astype(float)
    carbon_reference = _linear_interpolate_extrapolate(
        alkanes[:, 1], alkanes[:, 0], retention_times[:, 0]
    )
    log_l1 = np.polyval(calibration.alpha_12, carbon_reference)
    log_l2 = _log_l2_from_retention(
        calibration.alpha_3, retention_times, alkanes
    )
    log_l12 = np.column_stack([log_l1, log_l2])
    u12 = np.column_stack(
        [log_l1, log_l2 - calibration.beta_so * log_l1]
    )
    basis = np.column_stack([u12, np.ones(len(u12))])
    predictions = basis @ property_coefficients.T
    return log_l12, u12, predictions
