"""Audited research models for air-to-tissue partitioning.

The three GCxGC equations were independently refitted to the 79 rounded
teacher-model targets printed in Dataset VI of Khawar's thesis.  They are
included as research models because the targets came from Abraham solvation
models rather than from an independent experimental validation set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.typing import NDArray

from workbench.plots.base import _layout, _peak_trace, _shade_extrapolation


FloatArray = NDArray[np.float64]

MODEL_ID = "khawar-thesis-air-tissue-research"
MODEL_VERSION = "thesis-dataset-vi-refit.1"
PUBLICATION_LABEL = "Khawar Ph.D. thesis (2026)"
THESIS_CITATION = (
    "Khawar, M. I. Development of New Linear Free Energy Relationships for "
    "Estimation of Environmental Properties of Organic Chemicals. Ph.D. "
    "Thesis, National University of Sciences & Technology, Islamabad, "
    "Pakistan, 2026."
)
EVIDENCE_STATUS = "ASM-target calibrated; experimental validation pending"


@dataclass(frozen=True)
class AirTissueDefinition:
    """Scientific identity and audit metadata for one research equation."""

    key: str
    short_label: str
    paper_label: str
    quantity: str
    endpoint_definition: str
    unit: str
    coefficients: tuple[float, float, float]
    source_model: str
    source_model_sd: float
    experimental_anchor_n: int
    rmse: float
    r_squared: float
    thesis_reported_r_squared: float
    thesis_reported_rmse: float
    sample_size: int = 79
    family: str = "Research: air-tissue partitioning"
    publication_year: int = 2026
    calibration_basis: str = (
        "79 Abraham-solvation-model target values printed in thesis Dataset VI"
    )
    evidence_level: str = EVIDENCE_STATUS
    interpretation: str = (
        "Screening estimate only. This GCxGC equation has not yet been "
        "validated against an independent experimental dataset."
    )

    @property
    def equation(self) -> str:
        u1, u2, intercept = self.coefficients
        return (
            f"{self.paper_label} = {intercept:.6f} "
            f"+ {u1:.6f}Â·u1 + {u2:.6f}Â·u2"
        )


AIR_TISSUE_DEFINITIONS = (
    AirTissueDefinition(
        key="log_k_sc_air_research",
        short_label="Air â†’ stratum corneum",
        paper_label="log KSC-air",
        quantity=(
            "water-saturated human stratum-corneum/air partition coefficient"
        ),
        endpoint_definition=(
            "equilibrium concentration in water-saturated human stratum "
            "corneum divided by concentration in the gas/air phase"
        ),
        unit="log10(tissue/air concentration ratio)",
        coefficients=(1.0120930359, 5.4827524082, 0.8987937627),
        source_model="Abraham et al. (2014), equation 12",
        source_model_sd=0.201,
        experimental_anchor_n=0,
        rmse=0.2745689008,
        r_squared=0.9809052784,
        thesis_reported_r_squared=0.981,
        thesis_reported_rmse=0.280,
    ),
    AirTissueDefinition(
        key="log_k_fat_air_research",
        short_label="Air â†’ fat",
        paper_label="log Kfat-air",
        quantity="isolated mammalian fat/air partition coefficient",
        endpoint_definition=(
            "equilibrium concentration in isolated human or rat fat divided "
            "by concentration in the gas/air phase; in vitro endpoint"
        ),
        unit="log10(tissue/air concentration ratio)",
        coefficients=(1.5371351044, 0.9888009963, 0.5120953452),
        source_model="Abraham & Ibrahim (2006), equation 11",
        source_model_sd=0.194,
        experimental_anchor_n=10,
        rmse=0.1499108158,
        r_squared=0.9951060306,
        thesis_reported_r_squared=0.995,
        thesis_reported_rmse=0.153,
    ),
    AirTissueDefinition(
        key="log_k_lung_air_research",
        short_label="Air â†’ lung",
        paper_label="log Klung-air",
        quantity="isolated mammalian lung/air partition coefficient",
        endpoint_definition=(
            "equilibrium concentration in isolated human or rat lung divided "
            "by concentration in the gas/air phase; in vitro endpoint"
        ),
        unit="log10(tissue/air concentration ratio)",
        coefficients=(1.2438861693, 3.8727448853, -0.3645419138),
        source_model="Abraham et al. (2008), equation 5",
        source_model_sd=0.250,
        experimental_anchor_n=5,
        rmse=0.3323240612,
        r_squared=0.9746275978,
        thesis_reported_r_squared=0.975,
        thesis_reported_rmse=0.338,
    ),
)
AIR_TISSUE_KEYS = tuple(definition.key for definition in AIR_TISSUE_DEFINITIONS)


def definition_by_key(key: str) -> AirTissueDefinition:
    """Return one definition by its stable result key."""

    for definition in AIR_TISSUE_DEFINITIONS:
        if definition.key == key:
            return definition
    raise ValueError(f"Unknown air-tissue property key {key!r}")


def predict_air_tissue_from_coordinates(
    coordinates: Iterable[Iterable[float]] | FloatArray,
) -> FloatArray:
    """Evaluate all three audited research equations from GCxGC u1/u2."""

    matrix = np.asarray(coordinates, dtype=float)
    matrix = np.atleast_2d(matrix)
    if matrix.ndim != 2 or matrix.shape[1] != 2:
        raise ValueError(
            f"coordinates must have shape (n, 2); found {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("coordinates must contain only finite numeric values")
    basis = np.column_stack([matrix, np.ones(len(matrix))])
    coefficients = np.asarray(
        [definition.coefficients for definition in AIR_TISSUE_DEFINITIONS],
        dtype=float,
    )
    return basis @ coefficients.T


def append_air_tissue_results(
    wide_results: pd.DataFrame,
    long_results: pd.DataFrame,
    names: Iterable[str],
    coordinates: Iterable[Iterable[float]] | FloatArray,
) -> tuple[pd.DataFrame, pd.DataFrame, FloatArray]:
    """Append air-to-tissue research estimates to wide and readable tables."""

    name_values = tuple(str(name) for name in names)
    values = predict_air_tissue_from_coordinates(coordinates)
    if len(wide_results) != len(name_values):
        raise ValueError("wide_results and names must contain the same rows")
    wide = wide_results.copy()
    for index, definition in enumerate(AIR_TISSUE_DEFINITIONS):
        wide[definition.key] = values[:, index]

    additions: list[dict[str, str | float | int]] = []
    for analyte_index, name in enumerate(name_values):
        for endpoint_index, definition in enumerate(AIR_TISSUE_DEFINITIONS):
            additions.append(
                {
                    "name": name,
                    "publication": PUBLICATION_LABEL,
                    "family": definition.family,
                    "property": definition.paper_label,
                    "estimate": float(values[analyte_index, endpoint_index]),
                    "unit": definition.unit,
                    "evidence": definition.evidence_level,
                    "rmse": definition.rmse,
                    "r_squared": definition.r_squared,
                    "sample_size": definition.sample_size,
                }
            )
    long = pd.concat(
        [long_results, pd.DataFrame(additions)],
        ignore_index=True,
        sort=False,
    )
    return wide, long, values


def air_tissue_metadata() -> dict[str, object]:
    """Return JSON-ready provenance and scientific cautions."""

    return {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "publication": THESIS_CITATION,
        "coefficient_provenance": (
            "Full-precision coefficients were independently recalculated from "
            "the rounded 79-target Dataset VI table in Khawar's thesis. "
            "They are identified as independent refits rather than verbatim thesis coefficients."
        ),
        "source_location": "Khawar Ph.D. thesis, Section 4.4.1 and Dataset VI.",
        "evidence_status": EVIDENCE_STATUS,
        "target_basis": (
            "All 79 training targets were calculated with published Abraham "
            "solvation models; they were not 79 direct tissue measurements."
        ),
        "temperature_status": (
            "A single harmonized temperature is not assigned in this research implementation. "
            "Consult the source experiment/model definition before comparison."
        ),
        "properties": [
            {
                **asdict(definition),
                "equation": definition.equation,
            }
            for definition in AIR_TISSUE_DEFINITIONS
        ],
        "phase1_audit": {
            "all_79_teacher_targets_reproduced_within_log_units": 0.005,
            "direct_experimental_overlap": {
                "air_to_stratum_corneum": 0,
                "air_to_fat": 10,
                "air_to_lung": 5,
            },
            "overlap_interpretation": (
                "Anchor checks only, not external validation, because the "
                "measurements contributed to the upstream teacher models."
            ),
        },
        "scientific_cautions": [
            (
                "Air-skin is specifically water-saturated human stratum "
                "corneum. It is not whole-skin distribution and it is not "
                "the skin permeability coefficient."
            ),
            (
                "Air-fat and air-lung refer to isolated mammalian tissue "
                "equilibria measured in vitro; they are not whole-body in vivo "
                "distribution ratios."
            ),
            (
                "The three equations are screening relationships for the "
                "neutral, mainly nonpolar calibration domain."
            ),
            (
                "Do not combine these direct estimates with a future "
                "composition-model route by averaging; compare the routes "
                "side by side."
            ),
        ],
    }


def air_tissue_contour_figure(
    grid,
    estimator,
    analytes: pd.DataFrame,
    definition: AirTissueDefinition,
) -> go.Figure:
    """Render an audited research-model contour over retention space."""

    mesh_t1, mesh_t2 = np.meshgrid(grid.t1, grid.t2)
    retention = np.column_stack([mesh_t1.ravel(), mesh_t2.ravel()])
    coordinates = estimator.predict(retention).orthogonal_coordinates
    index = AIR_TISSUE_KEYS.index(definition.key)
    z = predict_air_tissue_from_coordinates(coordinates)[:, index].reshape(
        len(grid.t2),
        len(grid.t1),
    )
    figure = go.Figure(
        go.Contour(
            x=grid.t1,
            y=grid.t2,
            z=z,
            colorscale="Viridis",
            contours={
                "coloring": "heatmap",
                "showlabels": True,
                "labelfont": {"size": 10, "color": "white"},
            },
            colorbar={"title": definition.paper_label},
            hovertemplate=(
                "t1: %{x:.5g}<br>t2: %{y:.5g}"
                f"<br>{definition.paper_label}: %{{z:.4g}}<extra></extra>"
            ),
        )
    )
    figure.add_trace(_peak_trace(analytes, marker_color="#E11D48"))
    _shade_extrapolation(figure, estimator, grid)
    return _layout(
        figure,
        title=f"{definition.short_label}: research-model contour",
    )


def air_tissue_rank_figure(
    names: Iterable[str],
    values: Iterable[float] | FloatArray,
    definition: AirTissueDefinition,
) -> go.Figure:
    """Rank analytes within one air-to-tissue endpoint."""

    labels = np.asarray(tuple(str(name) for name in names), dtype=object)
    array = np.asarray(values, dtype=float).reshape(-1)
    if len(labels) != len(array):
        raise ValueError("names and values must contain the same rows")
    order = np.argsort(array)
    figure = go.Figure(
        go.Bar(
            x=array[order],
            y=labels[order],
            orientation="h",
            marker={
                "color": array[order],
                "colorscale": "Viridis",
                "showscale": True,
                "colorbar": {"title": definition.paper_label},
            },
            customdata=np.power(10.0, array[order]),
            hovertemplate=(
                "%{y}<br>log10 ratio: %{x:.4f}"
                "<br>Linear tissue/air ratio: %{customdata:.4g}"
                "<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=f"Within-endpoint ranking: {definition.short_label}",
        xaxis_title=definition.unit,
        yaxis_title="Analyte",
        height=max(420, min(900, 300 + 35 * len(labels))),
        margin={"l": 150, "r": 50, "t": 80, "b": 70},
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return figure


__all__ = [
    "AIR_TISSUE_DEFINITIONS",
    "AIR_TISSUE_KEYS",
    "EVIDENCE_STATUS",
    "MODEL_ID",
    "MODEL_VERSION",
    "PUBLICATION_LABEL",
    "THESIS_CITATION",
    "AirTissueDefinition",
    "air_tissue_contour_figure",
    "air_tissue_metadata",
    "air_tissue_rank_figure",
    "append_air_tissue_results",
    "definition_by_key",
    "predict_air_tissue_from_coordinates",
]
