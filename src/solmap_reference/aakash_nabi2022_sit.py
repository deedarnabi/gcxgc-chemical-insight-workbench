"""Nine GCxGC sensory/biological endpoint models from Aakash & Nabi.

The Chemosphere article was available online in 2022 and assigned to the
2023 volume.  The direct equations were trained against Abraham-solvation-
model (ASM) predictions for 79 nonpolar chemicals.  This module appends the
nine outputs without altering any earlier estimator.

The calculation coefficients below were recovered by least-squares
regression from all 79 rows of SI Table S5.  This reproduces the SI table and also
preserves a documented discrepancy: the main paper prints the ODT intercept
as -3.744, while the SI values reproduce -3.773575494600693.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from .aakash2023 import (
    COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023,
    PropertyEstimatorThrough2023,
    PropertyPredictionThrough2023,
    model_metadata_through_2023,
)
from .nabi2017 import UnifiedPropertyDefinition


FloatArray = NDArray[np.float64]

MODEL_ID_THROUGH_SIT_2022 = "nabi-gcxgc-48-property-through-sit-2022"
MODEL_VERSION_THROUGH_SIT_2022 = "2022-sit-extension.1"
AAKASH_NABI_SIT_DOI = "10.1016/j.chemosphere.2022.137339"
AAKASH_NABI_SIT_CITATION = (
    "Aakash, A.; Nabi, D. Reliable Prediction of Sensory Irritation "
    "Threshold Values of Organic Compounds Using New Models Based on "
    "Linear Free Energy Relationships and GC×GC Retention Parameters. "
    "Chemosphere 2023, 313, Article 137339. "
    "https://doi.org/10.1016/j.chemosphere.2022.137339"
)

SIT_PROPERTY_KEYS = (
    "log_inverse_eit",
    "log_draize_ratio",
    "log_inverse_npt",
    "log_inverse_odt",
    "log_inverse_mac_rat",
    "log_inverse_rd50_mouse",
    "log_inverse_vol_mouse",
    "log_inverse_c_tadpole",
    "log_inverse_con_rat",
)

# Columns are u1, u2, intercept; values recovered from all 79 SI Table S5 rows.
SIT_DIRECT_COEFFICIENTS = np.asarray(
    [
        [1.5898002179293804, 0.0, -6.673053093974299],
        [1.7355391035491792, 3.0003855387516514, -6.30757951247492],
        [1.8582470097524886, 3.0395488558445694, -6.910930304620827],
        [1.627131989391524, 3.7303642930086145, -3.773575494600693],
        [1.5667336556928533, 2.746817663903317, 0.12728878217678666],
        [-1.6426873649033744, -2.813074138410035, 6.0395055630613275],
        [1.5324476265536373, 0.438321415898168, -1.7848750043682275],
        [1.6958842445193234, 2.844047800409456, 1.0929368427805655],
        [1.6685017018732367, 1.9058701531976798, 0.34002200589997367],
    ],
    dtype=float,
)
SIT_DIRECT_COEFFICIENTS.setflags(write=False)

# Rounded coefficients exactly as displayed in main-text Table 3.
SIT_PAPER_COEFFICIENTS = np.asarray(
    [
        [1.590, 0.000, -6.673],
        [1.736, 3.000, -6.308],
        [1.858, 3.040, -6.911],
        [1.627, 3.730, -3.744],
        [1.567, 2.747, 0.127],
        [-1.643, -2.813, 6.040],
        [1.532, 0.438, -1.785],
        [1.696, 2.844, 1.093],
        [1.669, 1.906, 0.340],
    ],
    dtype=float,
)
SIT_PAPER_COEFFICIENTS.setflags(write=False)

_CALIBRATION_RMSE = (
    0.20087438627761406,
    0.20107202484704287,
    0.19700010619780423,
    0.1952537781591384,
    0.19861085341572035,
    0.51723108862897,
    0.1397352891810654,
    0.2383796652136247,
    0.3547183599222155,
)
_CALIBRATION_R2 = (
    0.9913151800136337,
    0.9942971670298292,
    0.995157258268072,
    0.9943541833736964,
    0.9932034625656636,
    0.9592671952289576,
    0.9956811808955998,
    0.9915666982290785,
    0.9794540361341175,
)


def _definition(
    key: str,
    label: str,
    quantity: str,
    unit: str,
    family: str,
    index: int,
    interpretation: str,
) -> UnifiedPropertyDefinition:
    return UnifiedPropertyDefinition(
        key=key,
        paper_label=label,
        quantity=quantity,
        unit=unit,
        family=family,
        publication_year=2023,
        evidence_level="primary direct GCxGC; ASM-derived target",
        calibration_basis=(
            "Aakash & Nabi (online 2022; Chemosphere 2023), Table 3; "
            "full precision recovered from SI Table S5"
        ),
        rmse=_CALIBRATION_RMSE[index],
        r_squared=_CALIBRATION_R2[index],
        sample_size=79,
        interpretation=interpretation,
    )


SIT_PROPERTY_DEFINITIONS = (
    _definition(
        "log_inverse_eit",
        "log10(1/EIT)",
        "inverse human eye-irritation threshold",
        "log10(1/ppm)",
        "Human sensory thresholds",
        0,
        "Higher values imply a lower modeled eye-irritation threshold.",
    ),
    _definition(
        "log_draize_ratio",
        "log10(D/P0)",
        "normalized Draize rabbit-eye response",
        "log10(ratio); source associates ppm",
        "Animal eye assay",
        1,
        (
            "Report on the modeled log-ratio scale. The paper and SI use "
            "inconsistent D/P0 versus P0/DES notation, so no threshold "
            "back-transformation is applied."
        ),
    ),
    _definition(
        "log_inverse_npt",
        "log10(1/NPT)",
        "inverse human nasal-pungency threshold",
        "log10(1/ppm)",
        "Human sensory thresholds",
        2,
        "Higher values imply a lower modeled nasal-pungency threshold.",
    ),
    _definition(
        "log_inverse_odt",
        "log10(1/ODT)",
        "inverse human odor-detection threshold",
        "log10(1/ppm)",
        "Human sensory thresholds",
        3,
        (
            "Higher values imply a lower modeled odor threshold. Calculation "
            "uses the SI-table intercept; the main-text intercept differs."
        ),
    ),
    _definition(
        "log_inverse_mac_rat",
        "log10(1/MAC), rat",
        "inverse minimum alveolar anesthetic concentration in rats",
        "log10(1/atm)",
        "Animal neuroactivity assays",
        4,
        "A modeled animal anesthetic endpoint, not a human exposure limit.",
    ),
    _definition(
        "log_inverse_rd50_mouse",
        "log10(1/RD50), mouse",
        "inverse 50% respiratory-rate-depression concentration in mice",
        "log10(1/ppm)",
        "Animal respiratory assays",
        5,
        (
            "A modeled mouse upper-respiratory irritation endpoint. The "
            "specific/reactive-mechanism outliers were excluded."
        ),
    ),
    _definition(
        "log_inverse_vol_mouse",
        "log10(1/VOL), mouse",
        "inverse inhalation-anesthesia concentration in mice",
        "log10(1/vol%)",
        "Animal neuroactivity assays",
        6,
        "A modeled mouse anesthetic endpoint, not a human exposure limit.",
    ),
    _definition(
        "log_inverse_c_tadpole",
        "log10(1/C), tadpole",
        "inverse gaseous-anesthesia concentration in tadpoles",
        "log10(1/(mol/L))",
        "Animal neuroactivity assays",
        7,
        (
            "The main paper gives mol/L; SI Table T2 gives v%. The workbench follows "
            "the main regression table and flags the SI unit inconsistency."
        ),
    ),
    _definition(
        "log_inverse_con_rat",
        "log10(1/CON), rat",
        "inverse convulsant vapor threshold in rats",
        "log10(1/atm)",
        "Animal neuroactivity assays",
        8,
        (
            "A modeled rat convulsant-vapor endpoint. SI validation Table "
            "S23 labels the species as mouse; the model dataset is rat."
        ),
    ),
)

COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022 = (
    COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023 + SIT_PROPERTY_DEFINITIONS
)
COMBINED_PROPERTY_KEYS_THROUGH_SIT_2022 = tuple(
    definition.key
    for definition in COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022
)


def predict_sit_from_coordinates(
    coordinates: Iterable[Iterable[float]] | FloatArray,
) -> FloatArray:
    """Evaluate the nine SI-table-consistent direct GCxGC endpoint models."""

    matrix = np.asarray(coordinates, dtype=float)
    matrix = np.atleast_2d(matrix)
    if matrix.ndim != 2 or matrix.shape[1] != 2:
        raise ValueError(
            f"coordinates must have shape (n, 2); found {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("coordinates must contain only finite numeric values")
    basis = np.column_stack([matrix, np.ones(len(matrix))])
    return basis @ SIT_DIRECT_COEFFICIENTS.T


def inverse_threshold_values(
    endpoint_key: str,
    log_values: Iterable[float] | FloatArray,
) -> FloatArray:
    """Back-transform an inverse-threshold endpoint to its native unit.

    The Draize endpoint is intentionally excluded because the sources use
    conflicting D/P0 and P0/DES notation.
    """

    if endpoint_key == "log_draize_ratio":
        raise ValueError(
            "The Draize response is retained on its log-ratio scale because "
            "the paper and SI use inconsistent ratio notation."
        )
    if endpoint_key not in SIT_PROPERTY_KEYS:
        raise ValueError(f"Unknown SIT endpoint key {endpoint_key!r}")
    values = np.asarray(log_values, dtype=float).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("log_values must contain only finite numbers")
    return np.power(10.0, -values)


@dataclass(frozen=True)
class PropertyPredictionThroughSIT2022:
    """The prior 39 outputs plus nine sensory/biological endpoints."""

    reference_2023: PropertyPredictionThrough2023
    sit_endpoints: FloatArray
    model_id: str = MODEL_ID_THROUGH_SIT_2022
    model_version: str = MODEL_VERSION_THROUGH_SIT_2022

    def __post_init__(self) -> None:
        values = np.asarray(self.sit_endpoints, dtype=float)
        expected = (len(self.reference_2023.names), len(SIT_PROPERTY_KEYS))
        if values.shape != expected:
            raise ValueError(
                f"sit_endpoints has shape {values.shape}; expected {expected}"
            )
        values = np.array(values, copy=True)
        values.setflags(write=False)
        object.__setattr__(self, "sit_endpoints", values)

    @property
    def names(self) -> tuple[str, ...]:
        return self.reference_2023.names

    @property
    def retention_times(self) -> FloatArray:
        return self.reference_2023.retention_times

    @property
    def log_l(self) -> FloatArray:
        return self.reference_2023.log_l

    @property
    def orthogonal_coordinates(self) -> FloatArray:
        return self.reference_2023.orthogonal_coordinates

    @property
    def extrapolated_first_dimension(self) -> NDArray[np.bool_]:
        return self.reference_2023.extrapolated_first_dimension

    @property
    def properties(self) -> FloatArray:
        return np.column_stack(
            [self.reference_2023.properties, self.sit_endpoints]
        )

    def records(self) -> list[dict[str, str | float | bool]]:
        records = self.reference_2023.records()
        for index, record in enumerate(records):
            record.update(
                {
                    key: float(value)
                    for key, value in zip(
                        SIT_PROPERTY_KEYS,
                        self.sit_endpoints[index],
                        strict=True,
                    )
                }
            )
        return records

    def long_records(self) -> list[dict[str, str | float | int | None]]:
        rows = self.reference_2023.long_records()
        for analyte_index, name in enumerate(self.names):
            for definition, value in zip(
                SIT_PROPERTY_DEFINITIONS,
                self.sit_endpoints[analyte_index],
                strict=True,
            ):
                rows.append(
                    {
                        "name": name,
                        "publication": "Aakash & Nabi 2022/2023",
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
class PropertyEstimatorThroughSIT2022:
    """Append the nine SIT models without changing the earlier estimators."""

    reference_2023: PropertyEstimatorThrough2023

    @classmethod
    def from_reference_program(
        cls,
        program: str = "A",
    ) -> "PropertyEstimatorThroughSIT2022":
        return cls(PropertyEstimatorThrough2023.from_reference_program(program))

    @classmethod
    def from_calibration_data(
        cls,
        alkanes: Iterable[Iterable[float]] | FloatArray,
        calibration_analytes: Iterable[Iterable[float]] | FloatArray,
        *,
        beta_so: float | None = None,
    ) -> "PropertyEstimatorThroughSIT2022":
        return cls(
            PropertyEstimatorThrough2023.from_calibration_data(
                alkanes,
                calibration_analytes,
                beta_so=beta_so,
            )
        )

    @property
    def alkanes(self) -> FloatArray:
        return self.reference_2023.alkanes

    @property
    def calibration(self):
        return self.reference_2023.calibration

    @property
    def reference_program(self) -> str | None:
        return self.reference_2023.reference_program

    def predict(
        self,
        retention_times: Iterable[Iterable[float]] | FloatArray,
        *,
        names: Sequence[str] | None = None,
    ) -> PropertyPredictionThroughSIT2022:
        reference = self.reference_2023.predict(retention_times, names=names)
        endpoints = predict_sit_from_coordinates(
            reference.orthogonal_coordinates
        )
        return PropertyPredictionThroughSIT2022(reference, endpoints)

    def description(self) -> dict[str, object]:
        return {
            "model_id": MODEL_ID_THROUGH_SIT_2022,
            "model_version": MODEL_VERSION_THROUGH_SIT_2022,
            "reference_program": self.reference_program,
            "calibration": self.reference_2023.description()["calibration"],
            "property_count": len(
                COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022
            ),
            "properties": [
                asdict(definition)
                for definition in COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022
            ],
        }


def sit_model_metadata() -> dict[str, object]:
    """Return JSON-ready provenance, validation, and caution metadata."""

    endpoint_names = (
        "EIT",
        "Draize",
        "NPT",
        "ODT",
        "MAC rat",
        "RD50 mouse",
        "VOL mouse",
        "C tadpole",
        "CON rat",
    )
    external_rmse = (
        0.4768538060693023,
        0.5591450936852127,
        0.607845196593903,
        0.6029639113636398,
        0.5047901644931179,
        0.5504238704796354,
        0.3591067974626069,
        0.545623232053359,
        0.6634018333084445,
    )
    loo_rmse = (
        0.2067552,
        0.1437533,
        0.2067552,
        0.198719,
        0.2027748,
        0.5227152,
        0.1437533,
        0.2430523,
        0.3613388,
    )
    endpoint_metadata = []
    for index, (name, definition) in enumerate(
        zip(endpoint_names, SIT_PROPERTY_DEFINITIONS, strict=True)
    ):
        endpoint_metadata.append(
            {
                "short_name": name,
                "key": definition.key,
                "label": definition.paper_label,
                "family": definition.family,
                "unit": definition.unit,
                "calibration_n": 79,
                "calibration_rmse": definition.rmse,
                "calibration_r_squared": definition.r_squared,
                "leave_one_out_rmse_si_s16": loo_rmse[index],
                "external_validation_n": 70,
                "external_validation_rmse_vs_asm": external_rmse[index],
                "calculation_coefficients": {
                    "u1": float(SIT_DIRECT_COEFFICIENTS[index, 0]),
                    "u2": float(SIT_DIRECT_COEFFICIENTS[index, 1]),
                    "intercept": float(SIT_DIRECT_COEFFICIENTS[index, 2]),
                },
                "paper_rounded_coefficients": {
                    "u1": float(SIT_PAPER_COEFFICIENTS[index, 0]),
                    "u2": float(SIT_PAPER_COEFFICIENTS[index, 1]),
                    "intercept": float(SIT_PAPER_COEFFICIENTS[index, 2]),
                },
            }
        )
    return {
        "paper": {
            "citation": AAKASH_NABI_SIT_CITATION,
            "doi": AAKASH_NABI_SIT_DOI,
            "publication_timing": (
                "Available online in 2022; Chemosphere volume dated 2023."
            ),
            "copyright_notice": (
                "Copyright 2022 Elsevier Ltd. All rights reserved."
            ),
            "implementation_policy": (
                "The workbench independently implements numerical equations and creates "
                "new visualizations; it does not reproduce source figures or "
                "redistribute the supplied paper/SI."
            ),
        },
        "primary_direct_route": {
            "input": "instrument-calibrated GCxGC u1 and u2",
            "training_n": 79,
            "target_basis": (
                "Preferred SABL Abraham-solvation-model predictions, not "
                "direct experimental thresholds for these 79 analytes."
            ),
            "endpoints": endpoint_metadata,
            "si_table_reproduction": {
                "calculation_coefficients": (
                    "Recovered by refitting all 79 SI Table S5 ASM targets."
                ),
                "external_prediction_columns": (
                    "Eight endpoints reproduce SI Tables S18-S25 to a "
                    "maximum absolute error of 2.49e-14."
                ),
                "eit_exception": (
                    "SI Table S17 uses the earlier unreduced EIT model "
                    "(-6.64771467 + 1.58201877*u1 + 0.12010290*u2), while "
                    "main Table 3 sets u2 to zero. The workbench follows the published "
                    "reduced model. Its recalculated external RMSE is "
                    "0.47685 rather than the S17 value 0.46952."
                ),
                "status": "passes with documented EIT source exception",
            },
        },
        "applicability_domain": [
            "Neutral, nonpolar organic analytes.",
            (
                "Use the same or an equivalent nonpolar x mid-polar GCxGC "
                "column system, calibrated with at least 15 nonpolar analytes "
                "plus an n-alkane series as described in the SI."
            ),
            (
                "The article recommends particular care for analytes retained "
                "beyond approximately n-C25 and for log Kow above about 6."
            ),
            (
                "Not validated for ionized, strongly hydrogen-bonding, polar, "
                "reactive, or specific-mechanism chemicals."
            ),
        ],
        "scientific_cautions": [
            (
                "These are screening estimates of endpoint thresholds or "
                "normalized assay responses; they are not exposure estimates, "
                "safe limits, diagnoses, or regulatory limits."
            ),
            (
                "Higher log10(1/threshold) means a lower modeled threshold, "
                "but values should not be compared across different endpoints "
                "as if they shared one biological scale."
            ),
            (
                "The individual endpoint equations are used. The combined "
                "indicator-variable model is excluded because its endpoint-"
                "specific errors are generally worse."
            ),
            (
                "The paper prints ODT intercept -3.744; SI Table S5 reproduces "
                "-3.773575494600693. The workbench calculates with the SI-table value."
            ),            (
                "SI Table S17 retains a small EIT u2 term, whereas main Table "
                "3 explicitly removes it as statistically insignificant. The workbench "
                "uses the published reduced EIT equation and recalculates its "
                "external RMSE as 0.47685."
            ),
            (
                "Draize notation alternates between D/P0 and P0/DES in the "
                "sources, so The workbench retains the log-ratio and does not claim a "
                "native-unit threshold."
            ),
            (
                "The main paper gives the tadpole C unit as mol/L while SI "
                "Table T2 gives volume percent; The workbench follows the main regression "
                "table and flags the discrepancy."
            ),
            (
                "Several SI cross-validation rows appear duplicated between "
                "endpoints, so The workbench reports them as source metadata but does not "
                "use them to rank endpoint reliability."
            ),
            (
                "SI external-validation Table S23 says mouse for CON, while "
                "the endpoint dataset and main article specify rats."
            ),
            (
                "The SI maximum external-validation RMSE is 0.6634, slightly "
                "above the article abstract's rounded upper bound of 0.660."
            ),
        ],
    }


def model_metadata_through_sit_2022() -> dict[str, object]:
    prior = deepcopy(model_metadata_through_2023())
    sit = sit_model_metadata()
    papers = list(prior["papers"])
    papers.append(
        {
            "year": 2023,
            "online_year": 2022,
            "doi": AAKASH_NABI_SIT_DOI,
            "citation": AAKASH_NABI_SIT_CITATION,
            "property_count": 9,
        }
    )
    return {
        "model_id": MODEL_ID_THROUGH_SIT_2022,
        "model_version": MODEL_VERSION_THROUGH_SIT_2022,
        "property_count": len(
            COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022
        ),
        "papers": papers,
        "properties": [
            asdict(definition)
            for definition in COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022
        ],
        "skin_permeability": prior["skin_permeability"],
        "air_blood_partitioning": prior["air_blood_partitioning"],
        "sensory_and_biological_endpoints": sit,
        "applicability_domain": list(prior["applicability_domain"])
        + sit["applicability_domain"],
        "scientific_cautions": list(prior["scientific_cautions"])
        + sit["scientific_cautions"],
        "licensing_status": (
            "Software code is distributed under the MIT License. Primary "
            "publications retain their respective publication rights."
        ),
    }


__all__ = [
    "AAKASH_NABI_SIT_CITATION",
    "AAKASH_NABI_SIT_DOI",
    "COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022",
    "COMBINED_PROPERTY_KEYS_THROUGH_SIT_2022",
    "MODEL_ID_THROUGH_SIT_2022",
    "MODEL_VERSION_THROUGH_SIT_2022",
    "PropertyEstimatorThroughSIT2022",
    "PropertyPredictionThroughSIT2022",
    "SIT_DIRECT_COEFFICIENTS",
    "SIT_PAPER_COEFFICIENTS",
    "SIT_PROPERTY_DEFINITIONS",
    "SIT_PROPERTY_KEYS",
    "inverse_threshold_values",
    "model_metadata_through_sit_2022",
    "predict_sit_from_coordinates",
    "sit_model_metadata",
]
