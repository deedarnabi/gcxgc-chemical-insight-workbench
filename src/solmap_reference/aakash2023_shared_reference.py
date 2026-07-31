"""Internal shared definitions for the SI-verified Aakash et al. air–blood implementation.\n\nThe public calculation route imports this module through the rounded/full-precision\nreference wrappers; users should call ``aakash2023.py`` rather than this module.\n"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from .nabi2017 import UnifiedPropertyDefinition
from .naseem2021 import (
    COMBINED_PROPERTY_DEFINITIONS_THROUGH_2021 as DEFINITIONS_THROUGH_2021,
    COMBINED_PROPERTY_KEYS_THROUGH_2021 as KEYS_THROUGH_2021,
    PropertyEstimatorThrough2021,
    PropertyPredictionThrough2021,
    model_metadata_through_2021,
)


FloatArray = NDArray[np.float64]

MODEL_ID_THROUGH_2023 = "nabi-gcxgc-39-property-through-2023"
MODEL_VERSION_THROUGH_2023 = "2023-air-blood-extension.1"
AAKASH2023_DOI = "10.1021/acs.jcim.3c01288"
AAKASH2023_CITATION = (
    "Aakash, A.; Kulsoom, R.; Khan, S.; Siddiqui, M. S.; Nabi, D. "
    "Novel Models for Accurate Estimation of Air–Blood Partitioning: "
    "Applications to Individual Compounds and Complex Mixtures of Neutral "
    "Organic Compounds. J. Chem. Inf. Model. 2023, 63 (22), 7056–7066. "
    "https://doi.org/10.1021/acs.jcim.3c01288"
)

AIR_BLOOD_PROPERTY_KEY = "log_k_air_blood"
AIR_BLOOD_DIRECT_COEFFICIENTS = np.asarray(
    [1.081, 2.866, 0.277],
    dtype=float,
)
AIR_BLOOD_DIRECT_COEFFICIENTS.setflags(write=False)
AIR_BLOOD_PM_COEFFICIENTS = np.asarray(
    [0.478, -0.894, -0.494],
    dtype=float,
)
AIR_BLOOD_PM_COEFFICIENTS.setflags(write=False)
AIR_BLOOD_SPECIES_OFFSETS = {
    "human": 0.0,
    "rat": 0.161,
    "pig": -0.333,
    "mouse": 0.291,
}

AIR_BLOOD_PROPERTY_DEFINITION = UnifiedPropertyDefinition(
    key=AIR_BLOOD_PROPERTY_KEY,
    paper_label="log Kab",
    quantity="blood-to-air equilibrium partition coefficient",
    unit="log10(dimensionless)",
    family="Biological partitioning",
    publication_year=2023,
    evidence_level="primary; mixed experimental/ASM target",
    calibration_basis="Aakash et al. (2023), equation 4",
    rmse=0.313,
    r_squared=0.970,
    sample_size=79,
    interpretation=(
        "Kab is the equilibrium blood/air concentration ratio. The direct "
        "model has a mixed-mammal, mixed experimental/Abraham-model target "
        "and is validated for neutral, nonpolar chemicals."
    ),
)

COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023 = (
    DEFINITIONS_THROUGH_2021 + (AIR_BLOOD_PROPERTY_DEFINITION,)
)
COMBINED_PROPERTY_KEYS_THROUGH_2023 = tuple(
    definition.key
    for definition in COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023
)


def _validated_matrix(
    values: Iterable[Iterable[float]] | FloatArray,
    *,
    columns: int,
    label: str,
) -> FloatArray:
    matrix = np.asarray(values, dtype=float)
    matrix = np.atleast_2d(matrix)
    if matrix.ndim != 2 or matrix.shape[1] != columns:
        raise ValueError(
            f"{label} must have shape (n, {columns}); found {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} must contain only finite numeric values")
    return matrix


def predict_air_blood_from_coordinates(
    coordinates: Iterable[Iterable[float]] | FloatArray,
) -> FloatArray:
    """Evaluate Aakash et al. (2023), equation 4.

    Returns one-dimensional ``log10(Kab)`` values, where ``Kab`` is the
    dimensionless equilibrium blood-to-air concentration ratio.
    """

    matrix = _validated_matrix(
        coordinates,
        columns=2,
        label="coordinates",
    )
    basis = np.column_stack([matrix, np.ones(len(matrix))])
    return basis @ AIR_BLOOD_DIRECT_COEFFICIENTS


def predict_air_blood_partition_model(
    log_kow: Iterable[float] | FloatArray,
    log_kaw: Iterable[float] | FloatArray,
    *,
    species: str = "human",
) -> FloatArray:
    """Evaluate the paper's preferred equation-6 comparison route."""

    species_key = str(species).strip().lower()
    if species_key not in AIR_BLOOD_SPECIES_OFFSETS:
        supported = ", ".join(AIR_BLOOD_SPECIES_OFFSETS)
        raise ValueError(f"species must be one of: {supported}")
    kow = np.asarray(log_kow, dtype=float).reshape(-1)
    kaw = np.asarray(log_kaw, dtype=float).reshape(-1)
    if kow.shape != kaw.shape:
        raise ValueError("log_kow and log_kaw must have the same shape")
    if not (np.all(np.isfinite(kow)) and np.all(np.isfinite(kaw))):
        raise ValueError("log_kow and log_kaw must contain finite values")
    basis = np.column_stack([kow, kaw, np.ones(len(kow))])
    return (
        basis @ AIR_BLOOD_PM_COEFFICIENTS
        + AIR_BLOOD_SPECIES_OFFSETS[species_key]
    )


def predict_air_blood_pm_from_properties(
    properties: Iterable[Iterable[float]] | FloatArray,
    *,
    species: str = "human",
) -> FloatArray:
    """Evaluate equation 6 from a through-2021 property matrix."""

    matrix = np.asarray(properties, dtype=float)
    matrix = np.atleast_2d(matrix)
    required = len(KEYS_THROUGH_2021)
    if matrix.ndim != 2 or matrix.shape[1] < required:
        raise ValueError(
            "properties must contain at least the 38 through-2021 outputs"
        )
    kow_index = KEYS_THROUGH_2021.index("log_k_o_w")
    kaw_index = KEYS_THROUGH_2021.index("log_k_a_w")
    return predict_air_blood_partition_model(
        matrix[:, kow_index],
        matrix[:, kaw_index],
        species=species,
    )


@dataclass(frozen=True)
class PropertyPredictionThrough2023:
    """A prediction batch retaining the prior 38 outputs plus log Kab."""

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
        """Return one wide record per analyte with all 39 properties."""

        records = self.reference_2021.records()
        for index, record in enumerate(records):
            record[AIR_BLOOD_PROPERTY_KEY] = float(
                self.air_blood_partition[index]
            )
        return records

    def long_records(self) -> list[dict[str, str | float | int | None]]:
        """Return one row per analyte and property."""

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
    """Combined estimator appending log Kab without altering earlier models."""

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
        """Expose the proven 2017 estimator for retained plots."""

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
    """Return JSON-ready metadata for both published 2023 routes."""

    return {
        "paper": {
            "citation": AAKASH2023_CITATION,
            "doi": AAKASH2023_DOI,
            "license": "CC BY 4.0",
        },
        "quantity": {
            "symbol": "Kab",
            "definition": "C_blood / C_air at equilibrium",
            "reported_as": "log10(Kab)",
            "unit": "dimensionless",
        },
        "primary_direct_route": {
            "equation": 4,
            "formula": "log10(Kab) = 0.277 + 1.081*u1 + 2.866*u2",
            "coefficients": {
                "u1": 1.081,
                "u2": 2.866,
                "intercept": 0.277,
            },
            "coefficient_standard_errors": {
                "u1": 0.031,
                "u2": 0.259,
                "intercept": 0.094,
            },
            "n": 79,
            "r_squared": 0.970,
            "adjusted_r_squared": 0.969,
            "rmse": 0.313,
            "f_statistic": 1215,
            "target_basis": {
                "experimental": 21,
                "abraham_model_estimated": 58,
                "species": "mixed mammalian; duplicate experiments averaged",
            },
            "independent_validation": {
                "n": 52,
                "rmse": 0.46820569681088575,
            },
            "column_system": {
                "first_dimension": "DB-1 (pure PDMS) or calibrated equivalent",
                "second_dimension": (
                    "Rtx-50 (50% diphenylsiloxane) or calibrated equivalent"
                ),
            },
        },
        "partition_model_comparison_route": {
            "equation": 6,
            "formula": (
                "log10(Kab) = -0.494 + 0.478*logKow - 0.894*logKaw "
                "+ 0.161*Irat - 0.333*Ipig + 0.291*Imouse"
            ),
            "coefficients": {
                "log_kow": 0.478,
                "log_kaw": -0.894,
                "intercept": -0.494,
                "rat_offset": 0.161,
                "pig_offset": -0.333,
                "mouse_offset": 0.291,
            },
            "n": 344,
            "r_squared": 0.933,
            "adjusted_r_squared": 0.932,
            "rmse": 0.338,
            "f_statistic": 946,
            "dashboard_inputs": (
                "GCxGC-estimated log Kow and log Kaw from the earlier layer"
            ),
        },
        "cross_validation_note": {
            "si_table_s7_r_squared_range": [0.9265442, 0.9608814],
            "main_text_reported_range": [0.962, 0.980],
            "status": (
                "The main-text R-squared range does not match SI Table S7; "
                "both are retained transparently."
            ),
        },
        "applicability_domain": [
            "Neutral, nonpolar organic chemicals.",
            (
                "Not validated for ionic, substantially polar, or strongly "
                "hydrogen-bonding chemicals."
            ),
            (
                "Greater uncertainty is expected for multiple functional "
                "groups, logKow above 6, extremely low volatility, or very "
                "low aqueous solubility."
            ),
            (
                "The direct target combines mammalian experimental values "
                "and Abraham-model estimates; it is not human-specific."
            ),
            (
                "Kab is an equilibrium blood/air concentration ratio, not "
                "dose, uptake rate, toxicity, or a PBPK simulation."
            ),
        ],
    }


def model_metadata_through_2023() -> dict[str, object]:
    """Return metadata for the 39-property suite and its provenance."""

    metadata = model_metadata_through_2021()
    papers = list(metadata["papers"])
    papers.append(
        {
            "year": 2023,
            "doi": AAKASH2023_DOI,
            "citation": AAKASH2023_CITATION,
            "property_count": 1,
        }
    )
    air_blood = air_blood_model_metadata()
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
        "skin_permeability": metadata["skin_permeability"],
        "air_blood_partitioning": air_blood,
        "applicability_domain": list(metadata["applicability_domain"])
        + air_blood["applicability_domain"],
        "scientific_cautions": list(metadata["scientific_cautions"])
        + [
            (
                "The direct and partition-model air–blood routes are "
                "displayed separately and must not be averaged."
            ),
            (
                "The 2023 paper's main-text cross-validation R-squared range "
                "does not match the exact values in SI Table S7."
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
