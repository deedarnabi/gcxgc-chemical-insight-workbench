"""Plots for the 39-property model and air–blood routes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from workbench.plots.base import _layout, _peak_trace, _shade_extrapolation
from solmap_reference.aakash2023 import (
    COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023,
    COMBINED_PROPERTY_KEYS_THROUGH_2023,
    PropertyEstimatorThrough2023,
)

from workbench.calculations.air_blood import GridPredictionThrough2023


def air_blood_property_contour_figure(
    grid: GridPredictionThrough2023,
    property_key: str,
    analytes: pd.DataFrame,
    estimator: PropertyEstimatorThrough2023,
) -> go.Figure:
    """Render a contour for any of the 39 core properties."""

    if property_key not in COMBINED_PROPERTY_KEYS_THROUGH_2023:
        raise ValueError(f"Unknown property key {property_key!r}")
    index = COMBINED_PROPERTY_KEYS_THROUGH_2023.index(property_key)
    definition = COMBINED_PROPERTY_DEFINITIONS_THROUGH_2023[index]
    figure = go.Figure(
        go.Contour(
            x=grid.t1,
            y=grid.t2,
            z=grid.properties[:, :, index],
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
        title=(
            f"{definition.quantity.capitalize()} contour "
            f"({definition.publication_year})"
        ),
    )


def air_blood_route_comparison_figure(
    names: list[str] | tuple[str, ...],
    direct: np.ndarray,
    partition_model: np.ndarray,
    species: str,
) -> go.Figure:
    """Compare direct and partition-model results without combining them."""

    difference = np.asarray(direct) - np.asarray(partition_model)
    figure = go.Figure(
        [
            go.Bar(
                name="Direct GC×GC (Eq. 4)",
                x=list(names),
                y=direct,
                marker_color="#1D4ED8",
                hovertemplate=(
                    "%{x}<br>direct log Kab: %{y:.4f}<extra></extra>"
                ),
            ),
            go.Bar(
                name=f"Partition model, {species} (Eq. 6)",
                x=list(names),
                y=partition_model,
                marker_color="#C2410C",
                hovertemplate=(
                    "%{x}<br>comparison log Kab: %{y:.4f}<extra></extra>"
                ),
            ),
        ]
    )
    figure.update_layout(
        title="Air–blood model-route comparison",
        barmode="group",
        xaxis_title="Analyte",
        yaxis_title="log10(Kab), dimensionless",
        legend_title="Published route",
        height=max(470, min(700, 390 + 6 * len(names))),
    )
    figure.add_annotation(
        x=1,
        y=1.12,
        xref="paper",
        yref="paper",
        xanchor="right",
        text=(
            f"Mean direct − comparison: {np.mean(difference):+.2f} log units"
        ),
        showarrow=False,
        font={"size": 12, "color": "#475569"},
    )
    return figure


def air_blood_difference_figure(
    names: list[str] | tuple[str, ...],
    direct: np.ndarray,
    partition_model: np.ndarray,
) -> go.Figure:
    """Show disagreement between the independent published routes."""

    difference = np.asarray(direct) - np.asarray(partition_model)
    colors = np.where(np.abs(difference) <= 0.5, "#0F766E", "#BE123C")
    figure = go.Figure(
        go.Bar(
            x=list(names),
            y=difference,
            marker_color=colors,
            customdata=np.abs(difference),
            hovertemplate=(
                "%{x}<br>Direct − comparison: %{y:+.4f} log units"
                "<br>Absolute difference: %{customdata:.4f}<extra></extra>"
            ),
        )
    )
    figure.add_hline(y=0, line_color="#334155", line_width=1)
    figure.add_hline(
        y=0.5,
        line_color="#94A3B8",
        line_dash="dash",
        annotation_text="+0.5 log",
    )
    figure.add_hline(
        y=-0.5,
        line_color="#94A3B8",
        line_dash="dash",
        annotation_text="-0.5 log",
    )
    figure.update_layout(
        title="Where the air–blood routes disagree",
        xaxis_title="Analyte",
        yaxis_title="Direct Eq. 4 minus comparison Eq. 6 (log units)",
        height=430,
    )
    return figure


__all__ = [
    "air_blood_difference_figure",
    "air_blood_route_comparison_figure",
    "air_blood_property_contour_figure",
]
