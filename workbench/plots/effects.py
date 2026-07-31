"""Plots for the 48-property model and nine sensory or neuroactivity endpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from workbench.plots.base import _layout, _peak_trace, _shade_extrapolation
from solmap_reference.aakash_nabi2022_sit import (
    COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022,
    COMBINED_PROPERTY_KEYS_THROUGH_SIT_2022,
    PropertyEstimatorThroughSIT2022,
    SIT_PROPERTY_DEFINITIONS,
)

from workbench.calculations.effects import GridPredictionThroughSIT2022


def property_contour_figure(
    grid: GridPredictionThroughSIT2022,
    property_key: str,
    analytes: pd.DataFrame,
    estimator: PropertyEstimatorThroughSIT2022,
) -> go.Figure:
    """Render a contour for any of the 48 core properties."""

    if property_key not in COMBINED_PROPERTY_KEYS_THROUGH_SIT_2022:
        raise ValueError(f"Unknown property key {property_key!r}")
    index = COMBINED_PROPERTY_KEYS_THROUGH_SIT_2022.index(property_key)
    definition = COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022[index]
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


def sit_heatmap_figure(
    names: list[str] | tuple[str, ...],
    endpoint_values: np.ndarray,
) -> go.Figure:
    """Show analytes by endpoint while preserving endpoint-specific scales."""

    values = np.asarray(endpoint_values, dtype=float)
    if values.shape != (len(names), len(SIT_PROPERTY_DEFINITIONS)):
        raise ValueError("endpoint_values must have shape (analytes, 9)")
    labels = [definition.paper_label for definition in SIT_PROPERTY_DEFINITIONS]
    means = np.mean(values, axis=0, keepdims=True)
    standard_deviations = np.std(values, axis=0, keepdims=True)
    safe_standard_deviations = np.where(
        standard_deviations > 0,
        standard_deviations,
        1.0,
    )
    standardized = (values - means) / safe_standard_deviations
    figure = go.Figure(
        go.Heatmap(
            x=labels,
            y=list(names),
            z=standardized,
            customdata=values,
            zmid=0,
            colorscale=[
                [0.0, "#0B3C5D"],
                [0.5, "#F4EBD0"],
                [1.0, "#D1495B"],
            ],
            colorbar={"title": "Within-endpoint z-score"},
            hovertemplate=(
                "Analyte: %{y}<br>Endpoint: %{x}<br>"
                "Modeled log value: %{customdata:.4f}<br>"
                "Within-endpoint z-score: %{z:.2f}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="Nine endpoint estimates across the analyzed peaks",
        xaxis_title="Biological endpoint",
        yaxis_title="Analyte",
        height=max(470, min(900, 330 + 32 * len(names))),
        margin={"l": 120, "r": 40, "t": 80, "b": 130},
    )
    figure.update_xaxes(tickangle=-35)
    return figure


def sit_selected_endpoint_figure(
    names: list[str] | tuple[str, ...],
    values: np.ndarray,
    endpoint_label: str,
) -> go.Figure:
    """Rank analytes for one endpoint without comparing unlike endpoints."""

    array = np.asarray(values, dtype=float).reshape(-1)
    order = np.argsort(array)
    sorted_names = np.asarray(names, dtype=object)[order]
    sorted_values = array[order]
    figure = go.Figure(
        go.Bar(
            x=sorted_values,
            y=sorted_names,
            orientation="h",
            marker={
                "color": sorted_values,
                "colorscale": "RdYlBu_r",
                "showscale": True,
                "colorbar": {"title": endpoint_label},
            },
            hovertemplate=(
                "%{y}<br>Modeled value: %{x:.4f}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=f"Within-endpoint ranking: {endpoint_label}",
        xaxis_title=(
            "Modeled log value (higher inverse-threshold values mean "
            "a lower threshold)"
        ),
        yaxis_title="Analyte",
        height=max(430, min(900, 300 + 34 * len(names))),
        margin={"l": 150, "r": 50, "t": 80, "b": 70},
    )
    return figure


__all__ = [
    "property_contour_figure",
    "sit_heatmap_figure",
    "sit_selected_endpoint_figure",
]
