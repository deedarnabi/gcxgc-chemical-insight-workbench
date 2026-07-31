"""Shared 48-property grid calculations including sensory and neuroactivity endpoints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from workbench.calculations.properties import (
    BEHAVIOR_REGIONS,
    ValidationReport,
    dataframe_csv,
    example_analytes,
    extent_for_analysis,
    prepare_alkanes,
    prepare_analytes,
    prepare_calibration,
    prepare_intensity,
    read_table,
    template_csv,
)
from workbench.calculations.air_blood import GridPredictionThrough2023
from solmap_reference.aakash_nabi2022_sit import (
    COMBINED_PROPERTY_KEYS_THROUGH_SIT_2022,
    PropertyEstimatorThroughSIT2022,
)


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class GridPredictionThroughSIT2022:
    """All 48 predictions on a regular retention-time grid."""

    t1: FloatArray
    t2: FloatArray
    properties: FloatArray
    extrapolated_first_dimension: BoolArray

    def through_2023(self) -> GridPredictionThrough2023:
        return GridPredictionThrough2023(
            t1=self.t1,
            t2=self.t2,
            properties=self.properties[:, :, :39],
            extrapolated_first_dimension=self.extrapolated_first_dimension,
        )

    def through_2021(self):
        return self.through_2023().through_2021()

    def through_2017(self):
        return self.through_2023().through_2017()


def calculate_grid_through_sit_2022(
    estimator: PropertyEstimatorThroughSIT2022,
    extent: tuple[float, float, float, float],
    *,
    resolution: int = 75,
) -> GridPredictionThroughSIT2022:
    """Evaluate all 48 core properties over a regular plotting grid."""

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
    return GridPredictionThroughSIT2022(
        t1=t1,
        t2=t2,
        properties=prediction.properties.reshape(
            resolution,
            resolution,
            len(COMBINED_PROPERTY_KEYS_THROUGH_SIT_2022),
        ),
        extrapolated_first_dimension=(
            prediction.extrapolated_first_dimension.reshape(
                resolution,
                resolution,
            )
        ),
    )


__all__ = [
    "BEHAVIOR_REGIONS",
    "GridPredictionThroughSIT2022",
    "ValidationReport",
    "calculate_grid_through_sit_2022",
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
