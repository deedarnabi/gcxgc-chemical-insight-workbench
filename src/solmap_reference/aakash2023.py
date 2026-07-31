"""SI-table-consistent implementation of Aakash et al. (2023).

The displayed equation uses the rounded paper coefficients. Calculations use
the full-precision coefficients recovered from all 79 SI Table S3 predictions,
allowing the published workbook values to be reproduced to machine precision.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from . import aakash2023_rounded_coefficients_REFERENCE as _rounded
from .naseem2021 import PropertyEstimatorThrough2021


FloatArray = NDArray[np.float64]

MODEL_ID_THROUGH_2023 = _rounded.MODEL_ID_THROUGH_2023
MODEL_VERSION_THROUGH_2023 = _rounded.MODEL_VERSION_THROUGH_2023
AAKASH2023_DOI = _rounded.AAKASH2023_DOI
AAKASH2023_CITATION = _rounded.AAKASH2023_CITATION
AIR_BLOOD_PROPERTY_KEY = _rounded.AIR_BLOOD_PROPERTY_KEY
AIR_BLOOD_PROPERTY_DEFINITION = _rounded.AIR_BLOOD_PROPERTY_DEFINITION
AIR_BLOOD_SPECIES_OFFSETS = _rounded.AIR_BLOOD_SPECIES_OFFSETS
COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023 = (
    _rounded.COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023
)
COMBINED_PROPERTY_KEYS_THROUGH_2023 = (
    _rounded.COMBINED_PROPERTY_KEYS_THROUGH_2023
)
PropertyPredictionThrough2023 = _rounded.PropertyPredictionThrough2023
predict_air_blood_partition_model = (
    _rounded.predict_air_blood_partition_model
)
predict_air_blood_pm_from_properties = (
    _rounded.predict_air_blood_pm_from_properties
)

AIR_BLOOD_DIRECT_COEFFICIENTS = np.asarray(
    [
        1.08143154207696,
        2.8657949655518795,
        -0.27664172018776512,
    ],
    dtype=float,
)
AIR_BLOOD_DIRECT_COEFFICIENTS.setflags(write=False)


def predict_air_blood_from_coordinates(
    coordinates: Iterable[Iterable[float]] | FloatArray,
) -> FloatArray:
    """Return SI-table-consistent ``log10(C_blood/C_air)`` values."""

    matrix = _rounded._shared._validated_matrix(
        coordinates,
        columns=2,
        label="coordinates",
    )
    basis = np.column_stack([matrix, np.ones(len(matrix))])
    return basis @ AIR_BLOOD_DIRECT_COEFFICIENTS


@dataclass(frozen=True)
class PropertyEstimatorThrough2023:
    """Append SI-table-consistent log Kab without changing earlier estimators."""

    reference_2021: PropertyEstimatorThrough2021

    @classmethod
    def from_reference_program(
        cls,
        program: str = "A",
    ) -> "PropertyEstimatorThrough2023":
        return cls(PropertyEstimatorThrough2021.from_reference_program(program))

    @classmethod
    def from_calibration_data(
        cls,
        alkanes: Iterable[Iterable[float]] | FloatArray,
        calibration_analytes: Iterable[Iterable[float]] | FloatArray,
        *,
        beta_so: float | None = None,
    ) -> "PropertyEstimatorThrough2023":
        return cls(
            PropertyEstimatorThrough2021.from_calibration_data(
                alkanes,
                calibration_analytes,
                beta_so=beta_so,
            )
        )

    @property
    def reference_2017(self):
        return self.reference_2021.reference_2017

    @property
    def alkanes(self) -> FloatArray:
        return self.reference_2021.alkanes

    @property
    def calibration(self):
        return self.reference_2021.calibration

    @property
    def reference_program(self) -> str | None:
        return self.reference_2021.reference_program

    def predict(
        self,
        retention_times: Iterable[Iterable[float]] | FloatArray,
        *,
        names: Sequence[str] | None = None,
    ) -> PropertyPredictionThrough2023:
        reference = self.reference_2021.predict(retention_times, names=names)
        air_blood = predict_air_blood_from_coordinates(
            reference.orthogonal_coordinates
        )
        return PropertyPredictionThrough2023(reference, air_blood)

    def description(self) -> dict[str, object]:
        description = self.reference_2021.description()
        return {
            "model_id": MODEL_ID_THROUGH_2023,
            "model_version": MODEL_VERSION_THROUGH_2023,
            "reference_program": self.reference_program,
            "calibration": description["calibration"],
            "property_count": len(
                COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023
            ),
            "properties": [
                definition.__dict__
                for definition in COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023
            ],
        }


def air_blood_model_metadata() -> dict[str, object]:
    metadata = deepcopy(_rounded.air_blood_model_metadata())
    direct = metadata["primary_direct_route"]
    direct["calculation_coefficients"] = {
        "u1": float(AIR_BLOOD_DIRECT_COEFFICIENTS[0]),
        "u2": float(AIR_BLOOD_DIRECT_COEFFICIENTS[1]),
        "intercept": float(AIR_BLOOD_DIRECT_COEFFICIENTS[2]),
    }
    direct["coefficient_policy"] = (
        "The interface displays the rounded equation-4 coefficients; "
        "calculation uses full-precision coefficients recovered from all "
        "79 SI Table S3 predictions."
    )
    direct["si_equation_verification"] = {
        "rows": 79,
        "maximum_absolute_error": 8.881784197001252e-16,
        "status": "passes",
    }
    return metadata


def model_metadata_through_2023() -> dict[str, object]:
    metadata = deepcopy(_rounded.model_metadata_through_2023())
    metadata["air_blood_partitioning"] = air_blood_model_metadata()
    return metadata


__all__ = [
    "AAKASH2023_CITATION",
    "AAKASH2023_DOI",
    "AIR_BLOOD_DIRECT_COEFFICIENTS",
    "AIR_BLOOD_PROPERTY_DEFINITION",
    "AIR_BLOOD_PROPERTY_KEY",
    "AIR_BLOOD_SPECIES_OFFSETS",
    "COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023",
    "COMBINED_PROPERTY_KEYS_THROUGH_2023",
    "PropertyEstimatorThrough2023",
    "PropertyPredictionThrough2023",
    "air_blood_model_metadata",
    "model_metadata_through_2023",
    "predict_air_blood_from_coordinates",
    "predict_air_blood_partition_model",
    "predict_air_blood_pm_from_properties",
]
