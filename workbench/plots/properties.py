"""Plotly figures for the combined 2014 and 2017 property model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from workbench.calculations.base import BEHAVIOR_REGIONS
from workbench.plots.base import (
    NAVY,
    _layout,
    _peak_trace,
    _shade_extrapolation,
    chromatogram_figure,
    diagnostic_figure,
)
from solmap_reference.nabi2017 import (
    COMBINED_PROPERTY_DEFINITIONS,
    COMBINED_PROPERTY_KEYS,
    PropertyEstimatorThrough2017,
)

from workbench.calculations.properties import GridPrediction, behavior_mask


def property_contour_figure(
    grid: GridPrediction,
    property_key: str,
    analytes: pd.DataFrame,
    estimator: PropertyEstimatorThrough2017,
) -> go.Figure:
    """Render a contour for any of the 37 combined properties."""

    if property_key not in COMBINED_PROPERTY_KEYS:
        raise ValueError(f"Unknown property key {property_key!r}")
    index = COMBINED_PROPERTY_KEYS.index(property_key)
    definition = COMBINED_PROPERTY_DEFINITIONS[index]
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
            f"(Nabi {definition.publication_year})"
        ),
    )


def behavior_figure(
    grid: GridPrediction,
    region: str,
    analytes: pd.DataFrame,
    estimator: PropertyEstimatorThrough2017,
) -> go.Figure:
    """Render the four retained 2014 environmental-behaviour regions."""

    normalized = region.upper()
    mask = behavior_mask(grid, normalized)
    z = np.where(mask, 1.0, np.nan)
    figure = go.Figure(
        go.Heatmap(
            x=grid.t1,
            y=grid.t2,
            z=z,
            colorscale=[[0, "#FBBF24"], [1, "#F59E0B"]],
            showscale=False,
            hovertemplate=(
                f"{BEHAVIOR_REGIONS[normalized]}"
                "<br>t1: %{x:.5g}<br>t2: %{y:.5g}<extra></extra>"
            ),
        )
    )
    figure.add_trace(_peak_trace(analytes, marker_color=NAVY))
    _shade_extrapolation(figure, estimator, grid)
    return _layout(
        figure,
        title=f"{normalized}: {BEHAVIOR_REGIONS[normalized]}",
    )


__all__ = [
    "behavior_figure",
    "chromatogram_figure",
    "diagnostic_figure",
    "property_contour_figure",
]
