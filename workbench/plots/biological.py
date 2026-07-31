"""Interactive plots for biological-system properties."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from workbench.plots.base import _layout, _peak_trace, _shade_extrapolation
from workbench.calculations.properties import GridPrediction
from solmap_reference.biological import (
    PHASE_KEYS,
    PHASE_LABELS,
    ROUTE_LABELS,
    SYSTEM_KEYS,
    SYSTEM_LABELS,
    TISSUE_COMPOSITIONS,
    BiologicalPrediction,
    predict_biological_systems,
)
from solmap_reference.nabi2017 import PropertyEstimatorThrough2017


PHASE_COLORS = {
    "water": "#4C78A8",
    "storage_lipid": "#B279A2",
    "phospholipid": "#F2CF5B",
    "albumin": "#59A14F",
    "structural_protein": "#F28E2B",
}


def distribution_heatmap(
    names: tuple[str, ...] | list[str],
    prediction: BiologicalPrediction,
) -> go.Figure:
    """Show analytes by biological system on a common log K scale."""

    values = prediction.system_log_k
    maximum = max(0.5, float(np.nanmax(np.abs(values))))
    text_values = np.vectorize(lambda value: f"{value:.2f}")(values)
    figure = go.Figure(
        go.Heatmap(
            x=[SYSTEM_LABELS[key] for key in SYSTEM_KEYS],
            y=list(names),
            z=values,
            zmid=0,
            zmin=-maximum,
            zmax=maximum,
            colorscale="RdBu_r",
            text=text_values,
            texttemplate="%{text}",
            colorbar={"title": "log K"},
            hovertemplate=(
                "Analyte: %{y}<br>System: %{x}<br>"
                "Estimate: %{z:.4f} log units<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=f"Biological-system distribution - {ROUTE_LABELS[prediction.route]}",
        xaxis_title="Biological system",
        yaxis_title="Analyte",
        height=max(430, 42 * len(names) + 220),
    )
    return figure


def phase_contribution_figure(
    prediction: BiologicalPrediction,
    analyte_index: int,
    analyte_name: str,
) -> go.Figure:
    """Show the modeled phase share in liver and blood for one analyte."""

    if analyte_index < 0 or analyte_index >= len(
        prediction.phase_contributions
    ):
        raise IndexError("analyte_index is outside the prediction batch")
    tissues = list(TISSUE_COMPOSITIONS)
    figure = go.Figure()
    for phase_index, phase in enumerate(PHASE_KEYS):
        percentages = (
            prediction.phase_contributions[
                analyte_index, :, phase_index
            ]
            * 100.0
        )
        figure.add_trace(
            go.Bar(
                name=PHASE_LABELS[phase],
                y=tissues,
                x=percentages,
                orientation="h",
                marker_color=PHASE_COLORS[phase],
                text=[f"{value:.1f}%" if value >= 4 else "" for value in percentages],
                textposition="inside",
                hovertemplate=(
                    f"{PHASE_LABELS[phase]}<br>"
                    "Modeled contribution: %{x:.2f}%<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        title=f"Modeled phase contribution for {analyte_name}",
        barmode="stack",
        xaxis={
            "title": "Share of total equilibrium partition capacity (%)",
            "range": [0, 100],
        },
        yaxis={"title": ""},
        legend_title="Component phase",
        height=430,
    )
    return figure


def route_comparison_figure(
    direct: BiologicalPrediction,
    two_parameter: BiologicalPrediction,
    analyte_index: int,
    analyte_name: str,
) -> go.Figure:
    """Compare the two routes without combining or averaging them."""

    component_labels = [PHASE_LABELS[key] for key in PHASE_KEYS[1:]]
    system_labels = [SYSTEM_LABELS[key] for key in SYSTEM_KEYS]
    categories = component_labels + system_labels
    direct_values = np.concatenate(
        [
            direct.component_log_k[analyte_index, 1:],
            direct.system_log_k[analyte_index],
        ]
    )
    two_parameter_values = np.concatenate(
        [
            two_parameter.component_log_k[analyte_index, 1:],
            two_parameter.system_log_k[analyte_index],
        ]
    )
    figure = go.Figure(
        [
            go.Bar(
                name="Direct Nabi 2017",
                x=categories,
                y=direct_values,
                marker_color="#0F766E",
                hovertemplate="%{x}<br>%{y:.4f} log units<extra></extra>",
            ),
            go.Bar(
                name="Khawar 2024 2p-LFER chain",
                x=categories,
                y=two_parameter_values,
                marker_color="#D97706",
                hovertemplate="%{x}<br>%{y:.4f} log units<extra></extra>",
            ),
        ]
    )
    figure.update_layout(
        title=f"Independent model-route comparison for {analyte_name}",
        barmode="group",
        yaxis_title="Predicted log K",
        xaxis_title="Component or derived system",
        height=510,
        legend_title="Model route",
    )
    return figure


def biological_contour_figure(
    grid: GridPrediction,
    route: str,
    system_key: str,
    analytes: pd.DataFrame,
    estimator: PropertyEstimatorThrough2017,
) -> go.Figure:
    """Map a derived biological-system value over GCxGC retention space."""

    if system_key not in SYSTEM_KEYS:
        raise ValueError(f"Unknown biological system key {system_key!r}")
    resolution_y, resolution_x, property_count = grid.properties.shape
    flattened = grid.properties.reshape(
        resolution_y * resolution_x,
        property_count,
    )
    biological = predict_biological_systems(flattened, route)
    index = SYSTEM_KEYS.index(system_key)
    z = biological.system_log_k[:, index].reshape(
        resolution_y,
        resolution_x,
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
            colorbar={"title": SYSTEM_LABELS[system_key]},
            hovertemplate=(
                "t1: %{x:.5g}<br>t2: %{y:.5g}<br>"
                f"{SYSTEM_LABELS[system_key]}: %{{z:.4g}}"
                "<extra></extra>"
            ),
        )
    )
    figure.add_trace(_peak_trace(analytes, marker_color="#E11D48"))
    _shade_extrapolation(figure, estimator, grid)
    return _layout(
        figure,
        title=(
            f"{SYSTEM_LABELS[system_key]} contour - "
            f"{ROUTE_LABELS[route]}"
        ),
    )


__all__ = [
    "biological_contour_figure",
    "distribution_heatmap",
    "phase_contribution_figure",
    "route_comparison_figure",
]
