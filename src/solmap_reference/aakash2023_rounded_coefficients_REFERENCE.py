"""SI-verified Aakash et al. (2023) air–blood extension.

The direct equation uses the negative intercept confirmed by all 79 rows of
SI Table S3. Earlier 2014, 2017, and 2021 calculations remain unchanged.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from . import aakash2023_shared_reference as _shared
from .naseem2021 import (
    PropertyEstimatorThrough2021,
    PropertyPredictionThrough2021,
    model_metadata_through_2021,
)


FloatArray = NDArray[np.float64]

MODEL_ID_THROUGH_2023 = _shared.MODEL_ID_THROUGH_2023
MODEL_VERSION_THROUGH_2023 = _shared.MODEL_VERSION_THROUGH_2023
AAKASH2023_DOI = _shared.AAKASH2023_DOI
AAKASH2023_CITATION = _shared.AAKASH2023_CITATION
AIR_BLOOD_PROPERTY_KEY = _shared.AIR_BLOOD_PROPERTY_KEY
AIR_BLOOD_PROPERTY_DEFINITION = _shared.AIR_BLOOD_PROPERTY_DEFINITION
AIR_BLOOD_SPECIES_OFFSETS = _shared.AIR_BLOOD_SPECIES_OFFSETS
AIR_BLOOD_PM_COEFFICIENTS = _shared.AIR_BLOOD_PM_COEFFICIENTS
COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023 = (
    _shared.COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023
)
COMBINED_PROPERTY_KEYS_THROUGH_2023 = (
    _shared.COMBINED_PROPERTY_KEYS_THROUGH_2023
)

AIR_BLOOD_DIRECT_COEFFICIENTS = np.asarray(
    [1.081, 2.866, -0.277],
    dtype=float,
)
AIR_BLOOD_DIRECT_COEFFICIENTS.setflags(write=False)


def predict_air_blood_from_coordinates(
    coordinates: Iterable[Iterable[float]] | FloatArray,
) -> FloatArray:
    """Return equation-4 ``log10(C_blood/C_air)`` values."""

    matrix = _shared._validated_matrix(
        coordinates,
        columns=2,
        label="coordinates",
    )
    basis = np.column_stack([matrix, np.ones(len(matrix))])
    return basis @ AIR_BLOOD_DIRECT_COEFFICIENTS


predict_air_blood_partition_model = (
    _shared.predict_air_blood_partition_model
)
predict_air_blood_pm_from_properties = (
    _shared.predict_air_blood_pm_from_properties
)


@dataclass(frozen=True)
class PropertyPredictionThrough2023:
    """The prior 38 outputs plus SI-verified direct log Kab."""

    reference_2021: PropertyPredictionThrough2021
    air_blood_partition: FloatArray
    model_id: str = MODEL_ID_THROUGH_2023
    model_version: str = MODEL_VERSION_THROUGH_2023

    def __post_init__(self) -> None:
        values = np.asarray(self.air_blood_partition, dtype=float).reshape(-1)
        expected = (len(self.reference_2021.names),)
        if values.shape != expected:
            raise ValueError(
                "air_blood_partition has shape "
                f"{values.shape}; expected {expected}"
            )
        values = np.array(values, copy=True)
        values.setflags(write=False)
        object.__setattr__(self, "air_blood_partition", values)

    @property
    def names(self) -> tuple[str, ...]:
        return self.reference_2021.names

    @property
    def retention_times(self) -> FloatArray:
        return self.reference_2021.retention_times

    @property
    def log_l(self) -> FloatArray:
        return self.reference_2021.log_l

    @property
    def orthogonal_coordinates(self) -> FloatArray:
        return self.reference_2021.orthogonal_coordinates

    @property
    def extrapolated_first_dimension(self) -> NDArray[np.bool_]:
        return self.reference_2021.extrapolated_first_dimension

    @property
    def properties(self) -> FloatArray:
        return np.column_stack(
            [self.reference_2021.properties, self.air_blood_partition]
        )

    def records(self) -> list[dict[str, str | float | bool]]:
        records = self.reference_2021.records()
        for index, record in enumerate(records):
            record[AIR_BLOOD_PROPERTY_KEY] = float(
                self.air_blood_partition[index]
            )
        return records

    def long_records(self) -> list[dict[str, str | float | int | None]]:
        rows = self.reference_2021.long_records()
        definition = AIR_BLOOD_PROPERTY_DEFINITION
        for name, value in zip(
            self.names,
            self.air_blood_partition,
            strict=True,
        ):
            rows.append(
                {
                    "name": name,
                    "publication": "Aakash 2023",
                    "family": definition.family,
                    "property": definition.paper_label,
                    "estimate": float(value),
                    "unit": definition.unit,
                    "evidence": definition.evidence_level,
                    "rmse": definition.rmse,
                    "r_squared": definition.r_squared,
                    "sample_size": definition.sample_size,
                }
            )
        return rows


@dataclass(frozen=True)
class PropertyEstimatorThrough2023:
    """Append log Kab without changing any earlier estimator."""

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
        return {
            "model_id": MODEL_ID_THROUGH_2023,
            "model_version": MODEL_VERSION_THROUGH_2023,
            "reference_program": self.reference_program,
            "calibration": self.reference_2021.description()["calibration"],
            "property_count": len(
                COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023
            ),
            "properties": [
                asdict(definition)
                for definition in COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023
            ],
        }


def air_blood_model_metadata() -> dict[str, object]:
    metadata = deepcopy(_shared.air_blood_model_metadata())
    direct = metadata["primary_direct_route"]
    direct["formula"] = (
        "log10(Kab) = -0.277 + 1.081*u1 + 2.866*u2"
    )
    direct["coefficients"]["intercept"] = -0.277
    direct["si_equation_verification"] = {
        "recovered_coefficients_from_all_79_rows": {
            "u1": 1.08143154,
            "u2": 2.86579497,
            "intercept": -0.27664172,
        },
        "status": "passes rounded equation-4 anchors",
    }
    return metadata


def model_metadata_through_2023() -> dict[str, object]:
    prior = model_metadata_through_2021()
    air_blood = air_blood_model_metadata()
    papers = list(prior["papers"])
    papers.append(
        {
            "year": 2023,
            "doi": AAKASH2023_DOI,
            "citation": AAKASH2023_CITATION,
            "property_count": 1,
        }
    )
    return {
        "model_id": MODEL_ID_THROUGH_2023,
        "model_version": MODEL_VERSION_THROUGH_2023,
        "property_count": len(
            COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023
        ),
        "papers": papers,
        "properties": [
            asdict(definition)
            for definition in COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023
        ],
        "skin_permeability": prior["skin_permeability"],
        "air_blood_partitioning": air_blood,
        "applicability_domain": list(prior["applicability_domain"])
        + air_blood["applicability_domain"],
        "scientific_cautions": list(prior["scientific_cautions"])
        + [
            (
                "The direct and partition-model air–blood routes are shown "
                "separately and must not be averaged."
            ),
            (
                "The main-text cross-validation R-squared range does not "
                "match the exact SI Table S7 values."
            ),
        ],
    }


__all__ = [
    "AAKASH2023_CITATION",
    "AAKASH2023_DOI",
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
