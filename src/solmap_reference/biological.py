"""Derived biological-system predictions for the GC×GC workbench.

The calculations in this module deliberately sit above the 37-property core.
They combine component-phase partition coefficients on the linear K scale
using the liver and blood compositions reported in Nabi and Arey (2017),
Supporting Information equations S12-S14.

Two distinct routes are exposed and are never averaged:

``direct_2017``
    Uses the four relevant GCxGC relationships from Nabi and Arey (2017).

``protein_2p_lfer``
    Uses GCxGC-estimated log Kow and log Kaw as inputs to the 2p-LFER
    coefficients reported by Khawar et al. (2024). This is a chained
    model-on-model route and is labelled accordingly in the interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .nabi2017 import COMBINED_PROPERTY_KEYS


FloatArray = NDArray[np.float64]

DIRECT_2017 = "direct_2017"
PROTEIN_2P_LFER = "protein_2p_lfer"
BIOLOGICAL_ROUTES = (DIRECT_2017, PROTEIN_2P_LFER)

ROUTE_LABELS = {
    DIRECT_2017: "Direct Nabi 2017 GCxGC component models",
    PROTEIN_2P_LFER: "Khawar 2024 2p-LFER chained from GCxGC",
}

PROTEIN_PAPER_DOI = "10.1021/acs.jcim.4c01289"
PROTEIN_PAPER_CITATION = (
    "Khawar, M. I.; Arshad, M.; Achterberg, E. P.; Nabi, D. "
    "Streamlining Linear Free Energy Relationships of Proteins through "
    "Dimensionality Analysis and Linear Modeling. J. Chem. Inf. Model. "
    "2024, 64 (24), 9327–9340. "
    "https://doi.org/10.1021/acs.jcim.4c01289"
)

PHASE_KEYS = (
    "water",
    "storage_lipid",
    "phospholipid",
    "albumin",
    "structural_protein",
)
PHASE_LABELS = {
    "water": "Water",
    "storage_lipid": "Storage lipid",
    "phospholipid": "Phospholipid",
    "albumin": "Albumin / blood protein",
    "structural_protein": "Structural / muscle protein",
}

# Fractions printed in Nabi and Arey (2017) SI equations S12 and S14.
# They are preserved exactly and are not silently normalized.
TISSUE_COMPOSITIONS = {
    "Liver": {
        "water": 0.73,
        "storage_lipid": 0.019,
        "phospholipid": 0.046,
        "albumin": 0.0019,
        "structural_protein": 0.17,
    },
    "Blood": {
        "water": 0.81,
        "storage_lipid": 0.013,
        "phospholipid": 0.0022,
        "albumin": 0.016,
        "structural_protein": 0.16,
    },
}

SYSTEM_KEYS = ("log_k_liver_w", "log_k_blood_w", "log_k_liver_blood")
SYSTEM_LABELS = {
    "log_k_liver_w": "log Kliver-water",
    "log_k_blood_w": "log Kblood-water",
    "log_k_liver_blood": "log Kliver-blood",
}

# Table 1 in Khawar et al. (2024): lambda1, lambda2, lambda3 for
# log Kphase-water = lambda1 log Kow + lambda2 log Kaw + lambda3.
TWO_PARAMETER_COEFFICIENTS = {
    "storage_lipid": (1.102, 0.069, -0.236),
    "phospholipid": (1.070, -0.056, -0.247),
    "albumin": (0.788, -0.053, 0.000),
    "structural_protein": (0.851, -0.092, -1.080),
}

DIRECT_PROPERTY_KEYS = {
    "storage_lipid": "log_k_storage_lipid_w",
    "phospholipid": "log_k_ph_w",
    "albumin": "log_k_blood_protein_w",
    "structural_protein": "log_k_muscle_protein_w",
}


@dataclass(frozen=True)
class BiologicalPrediction:
    """Component phases and three derived biological-system outputs."""

    route: str
    component_log_k: FloatArray
    system_log_k: FloatArray
    phase_contributions: FloatArray

    def __post_init__(self) -> None:
        if self.route not in BIOLOGICAL_ROUTES:
            raise ValueError(f"Unknown biological route {self.route!r}")
        component = np.asarray(self.component_log_k, dtype=float)
        system = np.asarray(self.system_log_k, dtype=float)
        contributions = np.asarray(self.phase_contributions, dtype=float)
        count = component.shape[0]
        if component.shape != (count, len(PHASE_KEYS)):
            raise ValueError("component_log_k must have shape (n, 5)")
        if system.shape != (count, len(SYSTEM_KEYS)):
            raise ValueError("system_log_k must have shape (n, 3)")
        if contributions.shape != (
            count,
            len(TISSUE_COMPOSITIONS),
            len(PHASE_KEYS),
        ):
            raise ValueError("phase_contributions must have shape (n, 2, 5)")
        if not (
            np.all(np.isfinite(component))
            and np.all(np.isfinite(system))
            and np.all(np.isfinite(contributions))
        ):
            raise ValueError("Biological predictions must be finite")
        component = np.array(component, copy=True)
        system = np.array(system, copy=True)
        contributions = np.array(contributions, copy=True)
        component.setflags(write=False)
        system.setflags(write=False)
        contributions.setflags(write=False)
        object.__setattr__(self, "component_log_k", component)
        object.__setattr__(self, "system_log_k", system)
        object.__setattr__(self, "phase_contributions", contributions)


def _property_column(properties: FloatArray, key: str) -> FloatArray:
    return properties[:, COMBINED_PROPERTY_KEYS.index(key)]


def component_log_k(
    properties: FloatArray,
    route: str = DIRECT_2017,
) -> FloatArray:
    """Calculate log K for water plus four biological component phases."""

    values = np.asarray(properties, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(COMBINED_PROPERTY_KEYS):
        raise ValueError(
            f"properties must have shape (n, {len(COMBINED_PROPERTY_KEYS)})"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("properties must contain only finite values")
    if route not in BIOLOGICAL_ROUTES:
        raise ValueError(f"Unknown biological route {route!r}")

    columns: list[FloatArray] = [np.zeros(len(values), dtype=float)]
    if route == DIRECT_2017:
        columns.extend(
            _property_column(values, DIRECT_PROPERTY_KEYS[phase])
            for phase in PHASE_KEYS[1:]
        )
    else:
        log_kow = _property_column(values, "log_k_o_w")
        log_kaw = _property_column(values, "log_k_a_w")
        for phase in PHASE_KEYS[1:]:
            lambda_1, lambda_2, lambda_3 = TWO_PARAMETER_COEFFICIENTS[
                phase
            ]
            columns.append(
                lambda_1 * log_kow + lambda_2 * log_kaw + lambda_3
            )
    return np.column_stack(columns)


def predict_biological_systems(
    properties: FloatArray,
    route: str = DIRECT_2017,
) -> BiologicalPrediction:
    """Combine component phases into liver, blood, and liver/blood outputs."""

    component_logs = component_log_k(properties, route)
    component_k = np.power(10.0, component_logs)
    tissue_values: list[FloatArray] = []
    tissue_contributions: list[FloatArray] = []

    for fractions in TISSUE_COMPOSITIONS.values():
        weights = np.asarray(
            [fractions[phase] for phase in PHASE_KEYS],
            dtype=float,
        )
        weighted = component_k * weights
        total = weighted.sum(axis=1)
        tissue_values.append(total)
        tissue_contributions.append(weighted / total[:, None])

    liver_k, blood_k = tissue_values
    systems = np.column_stack(
        [
            np.log10(liver_k),
            np.log10(blood_k),
            np.log10(liver_k / blood_k),
        ]
    )
    contributions = np.stack(tissue_contributions, axis=1)
    return BiologicalPrediction(
        route=route,
        component_log_k=component_logs,
        system_log_k=systems,
        phase_contributions=contributions,
    )


def biological_records(
    names: tuple[str, ...] | list[str],
    prediction: BiologicalPrediction,
) -> list[dict[str, str | float]]:
    """Return one export-ready row per analyte and biological route."""

    if len(names) != len(prediction.system_log_k):
        raise ValueError("names must match the number of predictions")
    rows: list[dict[str, str | float]] = []
    for index, name in enumerate(names):
        row: dict[str, str | float] = {
            "name": str(name),
            "route": prediction.route,
            "route_label": ROUTE_LABELS[prediction.route],
        }
        row.update(
            {
                f"log_k_{phase}_water": float(
                    prediction.component_log_k[index, phase_index]
                )
                for phase_index, phase in enumerate(PHASE_KEYS[1:], start=1)
            }
        )
        row.update(
            {
                key: float(prediction.system_log_k[index, system_index])
                for system_index, key in enumerate(SYSTEM_KEYS)
            }
        )
        rows.append(row)
    return rows


def biological_metadata() -> dict[str, object]:
    """Return transparent provenance and interpretation metadata."""

    return {
        "routes": {
            DIRECT_2017: {
                "label": ROUTE_LABELS[DIRECT_2017],
                "component_property_keys": DIRECT_PROPERTY_KEYS,
                "tissue_validation": {
                    "rmse_log_units": 0.38,
                    "n": 30,
                    "meaning": (
                        "Overall validation RMSE reported for mammalian "
                        "in vivo and in vitro comparisons; not a confidence "
                        "interval for an individual prediction."
                    ),
                },
            },
            PROTEIN_2P_LFER: {
                "label": ROUTE_LABELS[PROTEIN_2P_LFER],
                "doi": PROTEIN_PAPER_DOI,
                "citation": PROTEIN_PAPER_CITATION,
                "coefficients": TWO_PARAMETER_COEFFICIENTS,
                "tissue_validation": {
                    "rmse_log_units": 0.44,
                    "n": 137,
                    "meaning": (
                        "Overall multiphase validation RMSE; not a confidence "
                        "interval for an individual prediction."
                    ),
                },
            },
        },
        "tissue_compositions": TISSUE_COMPOSITIONS,
        "composition_source": (
            "Nabi and Arey (2017), Supporting Information equations S12-S14"
        ),
        "calculation_rule": (
            "Component log K values are converted to linear K before applying "
            "phase fractions; the summed result is then converted back to log K."
        ),
        "limitations": [
            "Equilibrium partitioning only; no metabolism or active transport.",
            "Direct 2017 route uses blood-protein and muscle-protein proxies.",
            "The 2p-LFER route is chained from GCxGC-estimated log Kow/log Kaw.",
            "Neutral/nonpolar GCxGC applicability domain remains controlling.",
        ],
    }


__all__ = [
    "BIOLOGICAL_ROUTES",
    "DIRECT_2017",
    "PHASE_KEYS",
    "PHASE_LABELS",
    "PROTEIN_2P_LFER",
    "PROTEIN_PAPER_CITATION",
    "PROTEIN_PAPER_DOI",
    "ROUTE_LABELS",
    "SYSTEM_KEYS",
    "SYSTEM_LABELS",
    "TISSUE_COMPOSITIONS",
    "TWO_PARAMETER_COEFFICIENTS",
    "BiologicalPrediction",
    "biological_metadata",
    "biological_records",
    "component_log_k",
    "predict_biological_systems",
]
