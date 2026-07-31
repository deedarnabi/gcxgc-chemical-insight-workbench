"""Shared 39-property grid calculations including air–blood partitioning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from workbench.calculations.properties import (  # re-export proven input helpers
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
from workbench.calculations.skin import GridPredictionThrough2021
from solmap_reference.aakash2023 import (
    COMBINED_PROPERTY_KEYS_THROUGH_2023,
    PropertyEstimatorThrough2023,
)


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class GridPredictionThrough2023:
    """All 39 predictions on a regular retention-time grid."""

    t1: FloatArray
    t2: FloatArray
    properties: FloatArray
    extrapolated_first_dimension: BoolArray

    def through_2021(self) -> GridPredictionThrough2021:
        """Return the compatible 38-property view used by the skin plots."""

        return GridPredictionThrough2021(
            t1=self.t1,
            t2=self.t2,
            properties=self.properties[:, :, :38],
            extrapolated_first_dimension=self.extrapolated_first_dimension,
        )

    def through_2017(self):
        """Return the compatible 37-property view used by older plots."""

        return self.through_2021().through_2017()


def calculate_grid_through_2023(
    estimator: PropertyEstimatorThrough2023,
    extent: tuple[float, float, float, float],
    *,
    resolution: int = 75,
) -> GridPredictionThrough2023:
    """Evaluate all 39 properties over a regular plotting grid."""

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
    return GridPredictionThrough2023(
        t1=t1,
        t2=t2,
        properties=prediction.properties.reshape(
            resolution,
            resolution,
            len(COMBINED_PROPERTY_KEYS_THROUGH_2023),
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
    "GridPredictionThrough2023",
    "ValidationReport",
    "calculate_grid_through_2023",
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
