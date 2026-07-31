"""Validation and 37-property grid calculations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from workbench.calculations.base import (
    BEHAVIOR_REGIONS,
    CALIBRATION_ALIASES,
    ValidationReport,
    _canonical_columns,
    _numeric_report,
    dataframe_csv,
    example_analytes,
    extent_for_analysis,
    prepare_alkanes,
    prepare_analytes,
    prepare_intensity,
    read_table,
    template_csv as v1_template_csv,
)
from solmap_reference.nabi2017 import (
    COMBINED_PROPERTY_KEYS,
    PropertyEstimatorThrough2017,
)


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class GridPrediction:
    """All 37 predictions evaluated on a regular retention-time grid."""

    t1: FloatArray
    t2: FloatArray
    properties: FloatArray
    extrapolated_first_dimension: BoolArray


def prepare_calibration(data: pd.DataFrame) -> ValidationReport:
    """Validate calibration columns in the scientific A, B, S, E, V, L order."""

    normalized, errors = _canonical_columns(data, CALIBRATION_ALIASES)
    columns = ("t1", "t2", "A", "B", "S", "E", "V", "L")
    normalized, numeric_errors = _numeric_report(
        normalized,
        columns,
        table_label="Calibration table",
    )
    errors.extend(numeric_errors)
    if len(normalized) < 3:
        errors.append("At least three calibration chemicals are required.")
    if not errors and (normalized.loc[:, ["t1", "t2"]] <= 0).any().any():
        errors.append("Calibration retention times must be greater than zero.")
    return ValidationReport(
        data=normalized.loc[:, list(columns)]
        if all(column in normalized for column in columns)
        else normalized,
        errors=tuple(errors),
    )


def calculate_grid(
    estimator: PropertyEstimatorThrough2017,
    extent: tuple[float, float, float, float],
    *,
    resolution: int = 75,
) -> GridPrediction:
    """Evaluate all 37 properties over a regular plotting grid."""

    if resolution < 10 or resolution > 250:
        raise ValueError("Grid resolution must be between 10 and 250.")
    x_min, x_max, y_min, y_max = map(float, extent)
    if x_min >= x_max or y_min >= y_max:
        raise ValueError("Plot extent must increase in both dimensions.")
    y_min = max(y_min, estimator.calibration.alpha_3 + 1e-6)
    t1 = np.linspace(x_min, x_max, resolution)
    t2 = np.linspace(y_min, y_max, resolution)
    mesh_t1, mesh_t2 = np.meshgrid(t1, t2)
    retention = np.column_stack([mesh_t1.ravel(), mesh_t2.ravel()])
    prediction = estimator.predict(retention)
    return GridPrediction(
        t1=t1,
        t2=t2,
        properties=prediction.properties.reshape(
            resolution, resolution, len(COMBINED_PROPERTY_KEYS)
        ),
        extrapolated_first_dimension=(
            prediction.extrapolated_first_dimension.reshape(
                resolution, resolution
            )
        ),
    )


def behavior_mask(grid: GridPrediction, region: str) -> BoolArray:
    """Apply the environmental-behaviour definitions from the 2014 model."""

    normalized = region.upper()
    if normalized not in BEHAVIOR_REGIONS:
        allowed = ", ".join(BEHAVIOR_REGIONS)
        raise ValueError(f"Unknown behavior region {region!r}; choose {allowed}")
    kaw = grid.properties[:, :, COMBINED_PROPERTY_KEYS.index("log_k_a_w")]
    koa = grid.properties[:, :, COMBINED_PROPERTY_KEYS.index("log_k_o_a")]
    kow = grid.properties[:, :, COMBINED_PROPERTY_KEYS.index("log_k_o_w")]
    if normalized == "LRTP":
        return (kaw > -5) & (kaw < -1)
    if normalized == "ACP":
        return (
            ((kaw > -0.5) & (kaw < 4) & (koa < 9))
            | ((kaw > -3) & (koa >= 6.5) & (koa <= 10))
        )
    if normalized == "ABP":
        return (kow > 5) & (kow < 7) & (kaw > -4) & (kaw < -1)
    return (kow > 2) & (kow < 5) & (koa > 6)


def template_csv(kind: str) -> bytes:
    """Return input templates with the corrected descriptor order."""

    if kind != "calibration":
        return v1_template_csv(kind)
    return (
        "t1,t2,A,B,S,E,V,L\n"
        "150.0,2.10,0.00,0.10,0.30,0.50,1.20,5.00\n"
        "170.0,2.50,0.00,0.20,0.40,0.70,1.40,6.00\n"
        "190.0,2.90,0.00,0.30,0.50,0.90,1.60,7.00\n"
    ).encode("utf-8")


__all__ = [
    "BEHAVIOR_REGIONS",
    "GridPrediction",
    "ValidationReport",
    "behavior_mask",
    "calculate_grid",
    "dataframe_csv",
    "example_analytes",
    "extent_for_analysis",
    "prepare_alkanes",
    "prepare_analytes",
    "prepare_calibration",
    "prepare_intensity",
    "read_table",
    "template_csv",
]
