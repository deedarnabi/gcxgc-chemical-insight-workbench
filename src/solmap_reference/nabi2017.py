"""Nabi and Arey (2017) extension of the verified GCxGC reference model.

The 2017 paper uses the same instrument-specific ``u1`` and ``u2`` coordinates
as Nabi et al. (2014). It adds 26 linear relationships for partitioning,
diffusion, baseline toxicity, and exchange kinetics. This module leaves the
2014 API unchanged and exposes an opt-in combined estimator with 37 outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from .api import PropertyEstimator2014, PropertyPrediction
from .metadata import PROPERTY_DEFINITIONS as NABI2014_PROPERTY_DEFINITIONS


FloatArray = NDArray[np.float64]

MODEL_ID_THROUGH_2017 = "nabi-gcxgc-37-property-through-2017"
MODEL_VERSION_THROUGH_2017 = "2017-extension.1"
NABI2017_DOI = "10.1021/acs.est.6b05071"
NABI2017_CITATION = (
    "Nabi, D.; Arey, J. S. Predicting Partitioning and Diffusion Properties "
    "of Nonpolar Chemicals in Biotic Media and Passive Sampler Phases by "
    "GC×GC. Environ. Sci. Technol. 2017, 51 (5), 3001–3011. "
    "https://doi.org/10.1021/acs.est.6b05071"
)


@dataclass(frozen=True)
class Nabi2017PropertyDefinition:
    """Published identity, coefficients, and validation metadata."""

    key: str
    paper_label: str
    quantity: str
    unit: str
    family: str
    coefficients: tuple[float, float, float]
    calibration_basis: str
    evidence_level: str
    rmse: float
    r_squared: float
    sample_size: int
    interpretation: str = ""


NABI2017_PROPERTY_DEFINITIONS = (
    Nabi2017PropertyDefinition(
        "log_k_pdms_w",
        "log KPDMS-w",
        "PDMS-water partition coefficient",
        "log10((mol/L)/(mol/L))",
        "Passive samplers",
        (1.40, -6.60, 0.00),
        "Primary model training set",
        "primary",
        0.48,
        0.91,
        79,
    ),
    Nabi2017PropertyDefinition(
        "log_k_pdms_a",
        "log KPDMS-a",
        "PDMS-air partition coefficient",
        "log10((mol/L)/(mol/L))",
        "Passive samplers",
        (1.58, 0.59, 0.49),
        "Primary model training set",
        "primary",
        0.16,
        0.995,
        79,
    ),
    Nabi2017PropertyDefinition(
        "log_k_pom_w",
        "log KPOM-w",
        "polyoxymethylene-water partition coefficient",
        "log10((mol/kg)/(mol/L))",
        "Passive samplers",
        (1.27, -3.01, 0.00),
        "Primary model training set",
        "primary",
        0.37,
        0.94,
        79,
    ),
    Nabi2017PropertyDefinition(
        "log_k_pa_w",
        "log KPA-w (37 C)",
        "polyacrylate-water partition coefficient at 37 C",
        "log10((mol/kg)/(mol/L))",
        "Passive samplers",
        (1.31, -3.89, 0.31),
        "Primary model training set",
        "primary",
        0.37,
        0.94,
        79,
    ),
    Nabi2017PropertyDefinition(
        "log_k_puf_a",
        "log KPUF-a (15 C)",
        "polyurethane-foam-air partition coefficient at 15 C",
        "log10((mol/g)/(mol/mL))",
        "Passive samplers",
        (1.77, 2.28, 0.81),
        "Primary model training set",
        "primary",
        0.12,
        0.998,
        79,
    ),
    Nabi2017PropertyDefinition(
        "log_k_spmd_w",
        "log KSPMD-w",
        "semipermeable-membrane-device-water partition coefficient",
        "log10((mol/L)/(mol/L))",
        "Passive samplers",
        (1.07, -3.46, 0.91),
        "Primary model training set",
        "primary",
        0.30,
        0.94,
        79,
    ),
    Nabi2017PropertyDefinition(
        "setschenow_k_s",
        "Setschenow constant Ks",
        "salting-out coefficient",
        "L/mol",
        "Aqueous media",
        (0.05, -0.28, 0.13),
        "Primary model training set",
        "primary",
        0.03,
        0.79,
        79,
    ),
    Nabi2017PropertyDefinition(
        "log_k_ph_w",
        "log Kph-w",
        "phospholipid-water partition coefficient",
        "log10((mol/L)/(mol/L))",
        "Biotic media",
        (1.34, -4.30, 0.56),
        "Primary model training set",
        "primary",
        0.34,
        0.95,
        79,
    ),
    Nabi2017PropertyDefinition(
        "log_k_storage_lipid_w",
        "log Ks.lipid-w",
        "storage-lipid-water partition coefficient",
        "log10((mol/L)/(mol/L))",
        "Biotic media",
        (1.59, -7.07, 0.00),
        "Primary model training set",
        "primary",
        0.50,
        0.92,
        79,
    ),
    Nabi2017PropertyDefinition(
        "log_k_storage_lipid_a",
        "log Klipid-a (37 C)",
        "storage-lipid-air partition coefficient at 37 C",
        "log10((mol/kg)/(mol/L))",
        "Biotic media",
        (1.73, 0.43, 0.39),
        "Primary model training set",
        "primary",
        0.17,
        0.995,
        79,
    ),
    Nabi2017PropertyDefinition(
        "log_k_blood_protein_w",
        "log Kblood.protein-w (37 C)",
        "blood-protein-water partition coefficient at 37 C",
        "log10((mol/kg)/(mol/L))",
        "Biotic media",
        (1.09, -3.64, 0.43),
        "Primary model training set",
        "primary",
        0.39,
        0.91,
        79,
    ),
    Nabi2017PropertyDefinition(
        "log_k_muscle_protein_w",
        "log Kmuscle.protein-w (37 C)",
        "muscle-protein-water partition coefficient at 37 C",
        "log10((mol/kg)/(mol/L))",
        "Biotic media",
        (1.23, -4.14, -0.69),
        "Primary model training set",
        "primary",
        0.33,
        0.95,
        79,
    ),
    Nabi2017PropertyDefinition(
        "neg_log_lc50_fathead_minnow",
        "-log LC50 (fathead minnow)",
        "96-hour aquatic baseline toxicity to fathead minnow",
        "-log10(mol/L)",
        "Baseline toxicity",
        (1.32, -4.16, 1.42),
        "Primary model training set",
        "primary",
        0.37,
        0.94,
        79,
        "Baseline narcosis only; specific modes of toxic action are not modeled.",
    ),
    Nabi2017PropertyDefinition(
        "log_d_water_scaled",
        "log Dwater (x10^-5 cm2/s)",
        "diffusion coefficient in water",
        "log10(D/(10^-5 cm2/s))",
        "Diffusion",
        (-0.13, 0.46, 0.23),
        "Primary model training set",
        "primary",
        0.04,
        0.94,
        79,
        "Subtract 9 to convert this value to log10(D in m2/s).",
    ),
    Nabi2017PropertyDefinition(
        "log_d_ethanol_scaled",
        "log Dethanol (x10^-5 cm2/s)",
        "diffusion coefficient in ethanol",
        "log10(D/(10^-5 cm2/s))",
        "Diffusion",
        (-0.038, 0.10, 0.24),
        "Primary model training set",
        "primary",
        0.02,
        0.78,
        79,
        "Subtract 9 to convert this value to log10(D in m2/s).",
    ),
    Nabi2017PropertyDefinition(
        "log_k_spmd_a",
        "log KSPMD-a",
        "semipermeable-membrane-device-air partition coefficient",
        "log10((mol/L)/(mol/L))",
        "Passive samplers",
        (0.75, 0.00, 3.94),
        "Direct fit to contaminant set I",
        "tentative",
        0.26,
        0.89,
        10,
    ),
    Nabi2017PropertyDefinition(
        "log_k_pe_w",
        "log KPE-w",
        "polyethylene-water partition coefficient",
        "log10((mol/kg)/(mol/L))",
        "Passive samplers",
        (1.54, -4.62, -0.70),
        "Direct fit to contaminant set I",
        "tentative",
        0.25,
        0.96,
        23,
    ),
    Nabi2017PropertyDefinition(
        "log_k_pe_a",
        "log KPE-a",
        "polyethylene-air partition coefficient",
        "log10((mol/kg)/(mol/L))",
        "Passive samplers",
        (1.45, 1.31, 1.00),
        "Direct fit to contaminant set I",
        "tentative",
        0.20,
        0.98,
        22,
    ),
    Nabi2017PropertyDefinition(
        "log_k_lipid_pdms",
        "log Klipid-PDMS",
        "lipid-PDMS partition coefficient",
        "log10((mol/L)/(mol/L))",
        "Passive samplers",
        (0.26, 0.80, 0.00),
        "Direct fit to contaminant set I",
        "tentative",
        0.10,
        0.86,
        21,
    ),
    Nabi2017PropertyDefinition(
        "log_k_carbohydrate_w",
        "log KCH-w",
        "carbohydrate-water partition coefficient",
        "log10((mol/L)/(mol/L))",
        "Biotic media",
        (0.52, 4.11, 0.00),
        "Direct fit to contaminant set I",
        "tentative",
        0.19,
        0.96,
        12,
    ),
    Nabi2017PropertyDefinition(
        "log_baf_mussel",
        "log BAF (bivalve mussel)",
        "bioaccumulation factor in bivalve mussels",
        "log10((mol/L)/(mol/L))",
        "Biotic media",
        (1.27, -4.22, 0.00),
        "Direct fit to contaminant set I",
        "tentative",
        0.33,
        0.83,
        16,
    ),
    Nabi2017PropertyDefinition(
        "log_k_algae_w",
        "log Kalgae-w",
        "lipid-normalized algae-water partition coefficient",
        "log10((mol/kg)/(mol/L))",
        "Biotic media",
        (1.49, -4.47, 0.00),
        "Direct fit to contaminant set I",
        "tentative",
        0.30,
        0.91,
        15,
    ),
    Nabi2017PropertyDefinition(
        "log_d_pdms",
        "log DPDMS",
        "diffusion coefficient in PDMS",
        "log10(m2/s)",
        "Diffusion",
        (-0.27, 0.00, -9.16),
        "Direct fit to contaminant set I",
        "tentative",
        0.06,
        0.93,
        21,
    ),
    Nabi2017PropertyDefinition(
        "log_d_pe",
        "log DPE",
        "diffusion coefficient in polyethylene",
        "log10(m2/s)",
        "Diffusion",
        (-0.51, 0.00, -10.58),
        "Direct fit to contaminant set I",
        "tentative",
        0.12,
        0.94,
        22,
    ),
    Nabi2017PropertyDefinition(
        "log_tau95_pdms_water",
        "log tau95 (PDMS-water; days)",
        "time to reach 95% equilibrium in the calibrated PDMS-water setup",
        "log10(days)",
        "Passive samplers",
        (1.45, -7.73, -1.88),
        "Direct fit to contaminant set I",
        "conditional",
        0.24,
        0.97,
        20,
        "Depends on sampler geometry and hydrodynamic conditions.",
    ),
    Nabi2017PropertyDefinition(
        "log_k_depuration_mussel",
        "log kdepuration (mussels; day^-1)",
        "depuration rate coefficient in mussels",
        "log10(day^-1)",
        "Biotic media",
        (-0.15, 0.00, -0.22),
        "Direct fit to contaminant set I",
        "conditional",
        0.07,
        0.83,
        25,
        "Depends on mussel species, size, physiology, and exposure conditions.",
    ),
)

NABI2017_PROPERTY_KEYS = tuple(
    definition.key for definition in NABI2017_PROPERTY_DEFINITIONS
)
NABI2017_COEFFICIENTS = np.asarray(
    [definition.coefficients for definition in NABI2017_PROPERTY_DEFINITIONS],
    dtype=float,
)
NABI2017_COEFFICIENTS.setflags(write=False)


@dataclass(frozen=True)
class UnifiedPropertyDefinition:
    """Common display metadata for the combined 2014 and 2017 outputs."""

    key: str
    paper_label: str
    quantity: str
    unit: str
    family: str
    publication_year: int
    evidence_level: str
    calibration_basis: str
    rmse: float | None = None
    r_squared: float | None = None
    sample_size: int | None = None
    interpretation: str = ""


def _family_for_2014(key: str) -> str:
    if key in {"log_p_l", "delta_h_vap"}:
        return "Physical properties"
    if key == "log_bcf":
        return "Bioaccumulation"
    return "Environmental partitioning"


NABI2014_UNIFIED_DEFINITIONS = tuple(
    UnifiedPropertyDefinition(
        key=definition.key,
        paper_label=definition.paper_label,
        quantity=definition.quantity,
        unit=definition.unit,
        family=_family_for_2014(definition.key),
        publication_year=2014,
        evidence_level="verified 2014 reference",
        calibration_basis="Nabi et al. (2014)",
    )
    for definition in NABI2014_PROPERTY_DEFINITIONS
)
NABI2017_UNIFIED_DEFINITIONS = tuple(
    UnifiedPropertyDefinition(
        key=definition.key,
        paper_label=definition.paper_label,
        quantity=definition.quantity,
        unit=definition.unit,
        family=definition.family,
        publication_year=2017,
        evidence_level=definition.evidence_level,
        calibration_basis=definition.calibration_basis,
        rmse=definition.rmse,
        r_squared=definition.r_squared,
        sample_size=definition.sample_size,
        interpretation=definition.interpretation,
    )
    for definition in NABI2017_PROPERTY_DEFINITIONS
)
COMBINED_PROPERTY_DEFINITIONS = (
    NABI2014_UNIFIED_DEFINITIONS + NABI2017_UNIFIED_DEFINITIONS
)
COMBINED_PROPERTY_KEYS = tuple(
    definition.key for definition in COMBINED_PROPERTY_DEFINITIONS
)


def predict_nabi2017_from_coordinates(coordinates: FloatArray) -> FloatArray:
    """Evaluate the 26 published 2017 relationships from ``u1`` and ``u2``."""

    values = np.asarray(coordinates, dtype=float)
    values = np.atleast_2d(values)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(
            f"coordinates must have shape (n, 2); found {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("coordinates must contain only finite numeric values")
    basis = np.column_stack([values, np.ones(len(values))])
    return basis @ NABI2017_COEFFICIENTS.T


@dataclass(frozen=True)
class PropertyPredictionThrough2017:
    """A prediction batch retaining the original 2014 result and 26 additions."""

    reference_2014: PropertyPrediction
    properties_2017: FloatArray
    model_id: str = MODEL_ID_THROUGH_2017
    model_version: str = MODEL_VERSION_THROUGH_2017

    def __post_init__(self) -> None:
        values = np.asarray(self.properties_2017, dtype=float)
        expected = (len(self.reference_2014.names), len(NABI2017_PROPERTY_KEYS))
        if values.shape != expected:
            raise ValueError(
                f"properties_2017 has shape {values.shape}; expected {expected}"
            )
        values = np.array(values, copy=True)
        values.setflags(write=False)
        object.__setattr__(self, "properties_2017", values)

    @property
    def names(self) -> tuple[str, ...]:
        return self.reference_2014.names

    @property
    def retention_times(self) -> FloatArray:
        return self.reference_2014.retention_times

    @property
    def log_l(self) -> FloatArray:
        return self.reference_2014.log_l

    @property
    def orthogonal_coordinates(self) -> FloatArray:
        return self.reference_2014.orthogonal_coordinates

    @property
    def extrapolated_first_dimension(self) -> NDArray[np.bool_]:
        return self.reference_2014.extrapolated_first_dimension

    @property
    def properties(self) -> FloatArray:
        return np.column_stack(
            [self.reference_2014.properties, self.properties_2017]
        )

    def records(self) -> list[dict[str, str | float | bool]]:
        """Return one wide record per analyte with all 37 properties."""

        records = self.reference_2014.records()
        for index, record in enumerate(records):
            record.update(
                {
                    key: float(value)
                    for key, value in zip(
                        NABI2017_PROPERTY_KEYS,
                        self.properties_2017[index],
                        strict=True,
                    )
                }
            )
        return records

    def long_records(self) -> list[dict[str, str | float | int | None]]:
        """Return one row per analyte and property for filtered table views."""

        rows: list[dict[str, str | float | int | None]] = []
        all_values = self.properties
        for analyte_index, name in enumerate(self.names):
            for definition, value in zip(
                COMBINED_PROPERTY_DEFINITIONS,
                all_values[analyte_index],
                strict=True,
            ):
                rows.append(
                    {
                        "name": name,
                        "publication": f"Nabi {definition.publication_year}",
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
class PropertyEstimatorThrough2017:
    """Combined estimator retaining the 2014 model and adding 2017 outputs."""

    reference_2014: PropertyEstimator2014

    @classmethod
    def from_reference_program(
        cls, program: str = "A"
    ) -> "PropertyEstimatorThrough2017":
        return cls(PropertyEstimator2014.from_reference_program(program))

    @classmethod
    def from_calibration_data(
        cls,
        alkanes: Iterable[Iterable[float]] | FloatArray,
        calibration_analytes: Iterable[Iterable[float]] | FloatArray,
        *,
        beta_so: float | None = None,
    ) -> "PropertyEstimatorThrough2017":
        """Fit a user instrument.

        Calibration analyte columns must be ``t1, t2, A, B, S, E, V, L``.
        """

        return cls(
            PropertyEstimator2014.from_calibration_data(
                alkanes,
                calibration_analytes,
                beta_so=beta_so,
            )
        )

    @property
    def alkanes(self) -> FloatArray:
        return self.reference_2014.alkanes

    @property
    def calibration(self):
        return self.reference_2014.calibration

    @property
    def reference_program(self) -> str | None:
        return self.reference_2014.reference_program

    def predict(
        self,
        retention_times: Iterable[Iterable[float]] | FloatArray,
        *,
        names: Sequence[str] | None = None,
    ) -> PropertyPredictionThrough2017:
        reference = self.reference_2014.predict(retention_times, names=names)
        additions = predict_nabi2017_from_coordinates(
            reference.orthogonal_coordinates
        )
        return PropertyPredictionThrough2017(reference, additions)

    def description(self) -> dict[str, object]:
        return {
            "model_id": MODEL_ID_THROUGH_2017,
            "model_version": MODEL_VERSION_THROUGH_2017,
            "reference_program": self.reference_program,
            "calibration": self.reference_2014.description()["calibration"],
            "property_count": len(COMBINED_PROPERTY_DEFINITIONS),
            "properties": [
                asdict(definition)
                for definition in COMBINED_PROPERTY_DEFINITIONS
            ],
        }


def model_metadata_through_2017() -> dict[str, object]:
    """Return JSON-ready metadata for the combined 37-property model."""

    return {
        "model_id": MODEL_ID_THROUGH_2017,
        "model_version": MODEL_VERSION_THROUGH_2017,
        "property_count": len(COMBINED_PROPERTY_DEFINITIONS),
        "papers": [
            {
                "year": 2014,
                "doi": "10.1021/es501674p",
                "property_count": len(NABI2014_UNIFIED_DEFINITIONS),
            },
            {
                "year": 2017,
                "doi": NABI2017_DOI,
                "citation": NABI2017_CITATION,
                "property_count": len(NABI2017_UNIFIED_DEFINITIONS),
            },
        ],
        "properties": [
            asdict(definition)
            for definition in COMBINED_PROPERTY_DEFINITIONS
        ],
        "applicability_domain": [
            "Validated for the nonpolar chemical domain described in the papers.",
            "Not validated for ionizing or substantially hydrogen-bonding chemicals.",
            "First-dimension extrapolations require additional scrutiny.",
        ],
        "scientific_cautions": [
            (
                "Eleven 2017 relationships are direct fits with small training "
                "sets and are marked tentative or conditional."
            ),
            (
                "Equilibration time and mussel depuration depend on the "
                "experimental geometry, organism, and transport conditions."
            ),
            (
                "Baseline toxicity represents narcosis and does not model "
                "specific modes of toxic action."
            ),
        ],
        "licensing_status": (
            "Software code is distributed under the MIT License. Primary "
            "publications retain their respective publication rights."
        ),
    }
