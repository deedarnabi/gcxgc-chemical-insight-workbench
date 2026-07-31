"""Plots for the 38-property model and skin-permeability routes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from workbench.plots.base import _layout, _peak_trace, _shade_extrapolation
from solmap_reference.naseem2021 import (
    COMBINED_PROPERTY_DEFINITIONS_THROUGH_2021,
    COMBINED_PROPERTY_KEYS_THROUGH_2021,
    PropertyEstimatorThrough2021,
)

from workbench.calculations.skin import GridPredictionThrough2021


def skin_property_contour_figure(
    grid: GridPredictionThrough2021,
    property_key: str,
    analytes: pd.DataFrame,
    estimator: PropertyEstimatorThrough2021,
) -> go.Figure:
    """Render a contour for any of the 38 core properties."""

    if property_key not in COMBINED_PROPERTY_KEYS_THROUGH_2021:
        raise ValueError(f"Unknown property key {property_key!r}")
    index = COMBINED_PROPERTY_KEYS_THROUGH_2021.index(property_key)
    definition = COMBINED_PROPERTY_DEFINITIONS_THROUGH_2021[index]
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


def skin_route_comparison_figure(
    names: list[str] | tuple[str, ...],
    direct: np.ndarray,
    partition_model: np.ndarray,
) -> go.Figure:
    """Compare the two published routes without combining them."""

    difference = np.asarray(direct) - np.asarray(partition_model)
    figure = go.Figure(
        [
            go.Bar(
                name="Direct GC×GC (Eq. 7)",
                x=list(names),
                y=direct,
                marker_color="#0F766E",
                hovertemplate=(
                    "%{x}<br>log Kp: %{y:.4f} (cm/s)<extra></extra>"
                ),
            ),
            go.Bar(
                name="Partition model chain (Eq. 5)",
                x=list(names),
                y=partition_model,
                marker_color="#D97706",
                hovertemplate=(
                    "%{x}<br>log Kp: %{y:.4f} (cm/s)<extra></extra>"
                ),
            ),
        ]
    )
    figure.update_layout(
        title="Skin-permeability model-route comparison",
        barmode="group",
        xaxis_title="Analyte",
        yaxis_title="log10(Kp in cm/s)",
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


def skin_difference_figure(
    names: list[str] | tuple[str, ...],
    direct: np.ndarray,
    partition_model: np.ndarray,
) -> go.Figure:
    """Show route disagreement in log units for scientific interpretation."""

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
        title="Where the two routes disagree",
        xaxis_title="Analyte",
        yaxis_title="Direct Eq. 7 minus comparison Eq. 5 (log units)",
        height=430,
    )
    return figure


__all__ = [
    "skin_property_contour_figure",
    "skin_difference_figure",
    "skin_route_comparison_figure",
]
