"""Naseem et al. (2021) human-skin permeability extension.

This opt-in module leaves the verified 2014 and 2017 estimators unchanged. It
adds the paper's preferred direct GCxGC equation as a 38th core estimate and
exposes the two-parameter partitioning model as a comparison route.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from .nabi2017 import (
    COMBINED_PROPERTY_DEFINITIONS as DEFINITIONS_THROUGH_2017,
    COMBINED_PROPERTY_KEYS as KEYS_THROUGH_2017,
    PropertyEstimatorThrough2017,
    PropertyPredictionThrough2017,
    UnifiedPropertyDefinition,
    model_metadata_through_2017,
)


FloatArray = NDArray[np.float64]

MODEL_ID_THROUGH_2021 = "nabi-gcxgc-38-property-through-2021"
MODEL_VERSION_THROUGH_2021 = "2021-skin-extension.1"
NASEEM2021_DOI = "10.1186/s13321-021-00503-5"
NASEEM2021_CITATION = (
    "Naseem, S.; Zushi, Y.; Nabi, D. Development and Evaluation of "
    "Two-Parameter Linear Free Energy Models for the Prediction of Human "
    "Skin Permeability Coefficient of Neutral Organic Chemicals. "
    "J. Cheminform. 2021, 13 (1), Article 25. "
    "https://doi.org/10.1186/s13321-021-00503-5"
)

SKIN_PROPERTY_KEY = "log_kp_skin"
SKIN_DIRECT_COEFFICIENTS = np.asarray([0.58, -3.51, -5.35], dtype=float)
SKIN_DIRECT_COEFFICIENTS.setflags(write=False)
SKIN_PPM_COEFFICIENTS = np.asarray([0.46, 0.14, -5.41], dtype=float)
SKIN_PPM_COEFFICIENTS.setflags(write=False)

SKIN_PROPERTY_DEFINITION = UnifiedPropertyDefinition(
    key=SKIN_PROPERTY_KEY,
    paper_label="log Kp,skin",
    quantity="human skin permeability coefficient",
    unit="log10(cm/s)",
    family="Biological permeability",
    publication_year=2021,
    evidence_level="primary; model-derived target",
    calibration_basis="Naseem et al. (2021), equation 7",
    rmse=0.23,
    r_squared=0.90,
    sample_size=79,
    interpretation=(
        "Neutral, nonpolar chemicals only. The direct GCxGC equation was "
        "calibrated mainly against model-derived Kp values reported in Naseem et al. (2021), with a limited experimental comparison."
    ),
)

COMBINED_PROPERTY_DEFINITIONS_THROUGH_2021 = (
    DEFINITIONS_THROUGH_2017 + (SKIN_PROPERTY_DEFINITION,)
)
COMBINED_PROPERTY_KEYS_THROUGH_2021 = tuple(
    definition.key
    for definition in COMBINED_PROPERTY_DEFINITIONS_THROUGH_2021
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


def predict_skin_permeability_from_coordinates(
    coordinates: Iterable[Iterable[float]] | FloatArray,
) -> FloatArray:
    """Evaluate Naseem et al. (2021), equation 7.

    Returns one-dimensional ``log10(Kp in cm/s)`` values.
    """

    matrix = _validated_matrix(
        coordinates,
        columns=2,
        label="coordinates",
    )
    basis = np.column_stack([matrix, np.ones(len(matrix))])
    return basis @ SKIN_DIRECT_COEFFICIENTS


def predict_skin_permeability_ppm(
    log_kow: Iterable[float] | FloatArray,
    log_kaw: Iterable[float] | FloatArray,
) -> FloatArray:
    """Evaluate the paper's equation-5 partitioning-model comparison."""

    kow = np.asarray(log_kow, dtype=float).reshape(-1)
    kaw = np.asarray(log_kaw, dtype=float).reshape(-1)
    if kow.shape != kaw.shape:
        raise ValueError("log_kow and log_kaw must have the same shape")
    if not (np.all(np.isfinite(kow)) and np.all(np.isfinite(kaw))):
        raise ValueError("log_kow and log_kaw must contain finite values")
    basis = np.column_stack([kow, kaw, np.ones(len(kow))])
    return basis @ SKIN_PPM_COEFFICIENTS


def predict_skin_permeability_ppm_from_properties(
    properties: Iterable[Iterable[float]] | FloatArray,
) -> FloatArray:
    """Evaluate equation 5 from a through-2017 property matrix."""

    matrix = np.asarray(properties, dtype=float)
    matrix = np.atleast_2d(matrix)
    required = len(KEYS_THROUGH_2017)
    if matrix.ndim != 2 or matrix.shape[1] < required:
        raise ValueError(
            "properties must contain at least the 37 through-2017 outputs"
        )
    kow_index = KEYS_THROUGH_2017.index("log_k_o_w")
    kaw_index = KEYS_THROUGH_2017.index("log_k_a_w")
    return predict_skin_permeability_ppm(
        matrix[:, kow_index],
        matrix[:, kaw_index],
    )


@dataclass(frozen=True)
class PropertyPredictionThrough2021:
    """A prediction batch retaining the 37 prior outputs plus skin Kp."""

    reference_2017: PropertyPredictionThrough2017
    skin_permeability: FloatArray
    model_id: str = MODEL_ID_THROUGH_2021
    model_version: str = MODEL_VERSION_THROUGH_2021

    def __post_init__(self) -> None:
        values = np.asarray(self.skin_permeability, dtype=float).reshape(-1)
        expected = (len(self.reference_2017.names),)
        if values.shape != expected:
            raise ValueError(
                f"skin_permeability has shape {values.shape}; expected {expected}"
            )
        values = np.array(values, copy=True)
        values.setflags(write=False)
        object.__setattr__(self, "skin_permeability", values)

    @property
    def names(self) -> tuple[str, ...]:
        return self.reference_2017.names

    @property
    def retention_times(self) -> FloatArray:
        return self.reference_2017.retention_times

    @property
    def log_l(self) -> FloatArray:
        return self.reference_2017.log_l

    @property
    def orthogonal_coordinates(self) -> FloatArray:
        return self.reference_2017.orthogonal_coordinates

    @property
    def extrapolated_first_dimension(self) -> NDArray[np.bool_]:
        return self.reference_2017.extrapolated_first_dimension

    @property
    def properties(self) -> FloatArray:
        return np.column_stack(
            [self.reference_2017.properties, self.skin_permeability]
        )

    def records(self) -> list[dict[str, str | float | bool]]:
        """Return one wide record per analyte with all 38 properties."""

        records = self.reference_2017.records()
        for index, record in enumerate(records):
            record[SKIN_PROPERTY_KEY] = float(self.skin_permeability[index])
        return records

    def long_records(self) -> list[dict[str, str | float | int | None]]:
        """Return one row per analyte and property."""

        rows = self.reference_2017.long_records()
        definition = SKIN_PROPERTY_DEFINITION
        for name, value in zip(
            self.names,
            self.skin_permeability,
            strict=True,
        ):
            rows.append(
                {
                    "name": name,
                    "publication": "Naseem 2021",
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
class PropertyEstimatorThrough2021:
    """Combined estimator adding skin Kp without changing earlier models."""

    reference_2017: PropertyEstimatorThrough2017

    @classmethod
    def from_reference_program(
        cls, program: str = "A"
    ) -> "PropertyEstimatorThrough2021":
        return cls(PropertyEstimatorThrough2017.from_reference_program(program))

    @classmethod
    def from_calibration_data(
        cls,
        alkanes: Iterable[Iterable[float]] | FloatArray,
        calibration_analytes: Iterable[Iterable[float]] | FloatArray,
        *,
        beta_so: float | None = None,
    ) -> "PropertyEstimatorThrough2021":
        return cls(
            PropertyEstimatorThrough2017.from_calibration_data(
                alkanes,
                calibration_analytes,
                beta_so=beta_so,
            )
        )

    @property
    def alkanes(self) -> FloatArray:
        return self.reference_2017.alkanes

    @property
    def calibration(self):
        return self.reference_2017.calibration

    @property
    def reference_program(self) -> str | None:
        return self.reference_2017.reference_program

    def predict(
        self,
        retention_times: Iterable[Iterable[float]] | FloatArray,
        *,
        names: Sequence[str] | None = None,
    ) -> PropertyPredictionThrough2021:
        reference = self.reference_2017.predict(retention_times, names=names)
        skin = predict_skin_permeability_from_coordinates(
            reference.orthogonal_coordinates
        )
        return PropertyPredictionThrough2021(reference, skin)

    def description(self) -> dict[str, object]:
        return {
            "model_id": MODEL_ID_THROUGH_2021,
            "model_version": MODEL_VERSION_THROUGH_2021,
            "reference_program": self.reference_program,
            "calibration": self.reference_2017.description()["calibration"],
            "property_count": len(
                COMBINED_PROPERTY_DEFINITIONS_THROUGH_2021
            ),
            "properties": [
                asdict(definition)
                for definition in COMBINED_PROPERTY_DEFINITIONS_THROUGH_2021
            ],
        }


def skin_model_metadata() -> dict[str, object]:
    """Return JSON-ready metadata for both 2021 skin-model routes."""

    return {
        "paper": {
            "citation": NASEEM2021_CITATION,
            "doi": NASEEM2021_DOI,
            "license": "CC BY 4.0",
        },
        "primary_direct_route": {
            "equation": 7,
            "formula": "log10(Kp [cm/s]) = -5.35 + 0.58*u1 - 3.51*u2",
            "coefficients": {
                "u1": 0.58,
                "u2": -3.51,
                "intercept": -5.35,
            },
            "n": 79,
            "r_squared": 0.90,
            "adjusted_r_squared": 0.89,
            "q_squared": 0.89,
            "rmse": 0.23,
            "press_rmse": 0.24,
            "target_basis": "Model-derived Kp values reported in Naseem et al. (2021)",
            "experimental_comparison": {
                "n": 7,
                "rmse": 0.48,
            },
        },
        "partition_model_comparison_route": {
            "equation": 5,
            "formula": (
                "log10(Kp [cm/s]) = -5.41 + 0.46*logKow + 0.14*logKaw"
            ),
            "coefficients": {
                "log_kow": 0.46,
                "log_kaw": 0.14,
                "intercept": -5.41,
            },
            "n": 175,
            "r_squared": 0.82,
            "adjusted_r_squared": 0.82,
            "q_squared": 0.81,
            "rmse": 0.47,
            "press_rmse": 0.48,
            "dashboard_inputs": (
                "GCxGC-estimated log Kow and log Kaw from the 2014 layer"
            ),
        },
        "applicability_domain": [
            "Neutral, nonpolar organic chemicals.",
            "Not validated for ionised or substantially hydrogen-bonding chemicals.",
            (
                "The direct model was trained mainly on model-derived Kp "
                "rather than experimental Kp."
            ),
            (
                "Kp is a permeability coefficient, not a dose, flux, "
                "concentration, toxicity threshold or clinical risk estimate."
            ),
        ],
    }


def model_metadata_through_2021() -> dict[str, object]:
    """Return metadata for the 38-property model and its provenance."""

    metadata = model_metadata_through_2017()
    papers = list(metadata["papers"])
    papers.append(
        {
            "year": 2021,
            "doi": NASEEM2021_DOI,
            "citation": NASEEM2021_CITATION,
            "property_count": 1,
        }
    )
    return {
        "model_id": MODEL_ID_THROUGH_2021,
        "model_version": MODEL_VERSION_THROUGH_2021,
        "property_count": len(
            COMBINED_PROPERTY_DEFINITIONS_THROUGH_2021
        ),
        "papers": papers,
        "properties": [
            asdict(definition)
            for definition in COMBINED_PROPERTY_DEFINITIONS_THROUGH_2021
        ],
        "skin_permeability": skin_model_metadata(),
        "applicability_domain": list(metadata["applicability_domain"])
        + skin_model_metadata()["applicability_domain"],
        "scientific_cautions": list(metadata["scientific_cautions"])
        + [
            (
                "The direct and partition-model skin routes are displayed "
                "separately and must not be averaged."
            )
        ],
    }
