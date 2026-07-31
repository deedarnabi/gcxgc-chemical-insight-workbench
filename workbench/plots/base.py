"""Plotly figures for chromatograms, property contours, and diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from solmap_reference import PROPERTY_DEFINITIONS, PROPERTY_KEYS, PropertyEstimator2014

from workbench.calculations.base import BEHAVIOR_REGIONS, GridPrediction, behavior_mask


NAVY = "#102A43"
TEAL = "#0F766E"
AMBER = "#D97706"
SKY = "#3B82F6"
MUTED = "#64748B"
GRID = "#DCE5ED"


def _layout(
    figure: go.Figure,
    *,
    title: str,
    colorbar_title: str | None = None,
) -> go.Figure:
    figure.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        font={"family": "Arial, sans-serif", "color": NAVY},
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin={"l": 65, "r": 35, "t": 70, "b": 60},
        hoverlabel={"bgcolor": "white", "font_color": NAVY},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    figure.update_xaxes(
        title="First-dimension retention time (t1)",
        showgrid=True,
        gridcolor=GRID,
        zeroline=False,
    )
    figure.update_yaxes(
        title="Second-dimension retention time (t2)",
        showgrid=True,
        gridcolor=GRID,
        zeroline=False,
    )
    if colorbar_title and figure.data:
        figure.data[0].colorbar = {"title": colorbar_title}
    return figure


def _peak_trace(
    analytes: pd.DataFrame,
    *,
    marker_color: str = TEAL,
    name: str = "Analytes",
) -> go.Scatter:
    sizes: np.ndarray | float = 10.0
    marker: dict[str, object] = {
        "size": sizes,
        "color": marker_color,
        "line": {"color": "white", "width": 1.2},
        "opacity": 0.9,
    }
    hover_extra = ""
    if "intensity" in analytes.columns:
        intensity = analytes["intensity"].to_numpy(float)
        finite = intensity[np.isfinite(intensity)]
        if len(finite) and np.max(finite) > np.min(finite):
            scaled = (intensity - np.min(finite)) / (
                np.max(finite) - np.min(finite)
            )
            marker["size"] = 9 + 15 * np.sqrt(np.clip(scaled, 0, 1))
        hover_extra = "<br>Intensity: %{customdata[0]:.5g}"
        customdata = np.column_stack([intensity])
    else:
        customdata = None
    return go.Scatter(
        x=analytes["t1"],
        y=analytes["t2"],
        mode="markers",
        name=name,
        text=analytes["name"],
        customdata=customdata,
        marker=marker,
        hovertemplate=(
            "<b>%{text}</b><br>t1: %{x:.5g}<br>t2: %{y:.5g}"
            f"{hover_extra}<extra></extra>"
        ),
    )


def _intensity_matrix(
    intensity: pd.DataFrame,
    *,
    maximum_cells: int = 120_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_t1 = intensity["t1"].nunique()
    unique_t2 = intensity["t2"].nunique()
    working = intensity
    if unique_t1 * unique_t2 > maximum_cells:
        bins = int(np.sqrt(maximum_cells))
        x_edges = np.linspace(
            float(intensity["t1"].min()),
            float(intensity["t1"].max()),
            bins + 1,
        )
        y_edges = np.linspace(
            float(intensity["t2"].min()),
            float(intensity["t2"].max()),
            bins + 1,
        )
        working = intensity.assign(
            _x=pd.cut(intensity["t1"], x_edges, labels=False, include_lowest=True),
            _y=pd.cut(intensity["t2"], y_edges, labels=False, include_lowest=True),
        )
        working = (
            working.groupby(["_y", "_x"], observed=True)["intensity"]
            .mean()
            .reset_index()
        )
        working["t1"] = x_edges[working["_x"].astype(int)] + np.diff(x_edges)[
            working["_x"].astype(int)
        ] / 2
        working["t2"] = y_edges[working["_y"].astype(int)] + np.diff(y_edges)[
            working["_y"].astype(int)
        ] / 2
    pivot = working.pivot_table(
        index="t2",
        columns="t1",
        values="intensity",
        aggfunc="mean",
    ).sort_index().sort_index(axis=1)
    return (
        pivot.columns.to_numpy(float),
        pivot.index.to_numpy(float),
        pivot.to_numpy(float),
    )


def chromatogram_figure(
    analytes: pd.DataFrame,
    intensity: pd.DataFrame | None = None,
) -> go.Figure:
    figure = go.Figure()
    if intensity is not None:
        x, y, z = _intensity_matrix(intensity)
        figure.add_trace(
            go.Heatmap(
                x=x,
                y=y,
                z=z,
                colorscale="Cividis",
                colorbar={"title": "Detector intensity"},
                hovertemplate=(
                    "t1: %{x:.5g}<br>t2: %{y:.5g}"
                    "<br>Intensity: %{z:.5g}<extra></extra>"
                ),
            )
        )
        title = "GC×GC detector-intensity chromatogram"
    else:
        title = "GC×GC peak chromatogram"
    figure.add_trace(_peak_trace(analytes))
    return _layout(figure, title=title)


def _shade_extrapolation(
    figure: go.Figure,
    estimator: PropertyEstimator2014,
    grid: GridPrediction,
) -> None:
    minimum = float(np.min(estimator.alkanes[:, 1]))
    maximum = float(np.max(estimator.alkanes[:, 1]))
    if grid.t1[0] < minimum:
        figure.add_vrect(
            x0=float(grid.t1[0]),
            x1=minimum,
            fillcolor=MUTED,
            opacity=0.16,
            line_width=0,
            annotation_text="Extrapolation",
            annotation_position="top left",
        )
    if grid.t1[-1] > maximum:
        figure.add_vrect(
            x0=maximum,
            x1=float(grid.t1[-1]),
            fillcolor=MUTED,
            opacity=0.16,
            line_width=0,
            annotation_text="Extrapolation",
            annotation_position="top right",
        )


def property_contour_figure(
    grid: GridPrediction,
    property_key: str,
    analytes: pd.DataFrame,
    estimator: PropertyEstimator2014,
) -> go.Figure:
    if property_key not in PROPERTY_KEYS:
        raise ValueError(f"Unknown property key {property_key!r}")
    index = PROPERTY_KEYS.index(property_key)
    definition = PROPERTY_DEFINITIONS[index]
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
        title=f"{definition.quantity.capitalize()} contour map",
    )


def behavior_figure(
    grid: GridPrediction,
    region: str,
    analytes: pd.DataFrame,
    estimator: PropertyEstimator2014,
) -> go.Figure:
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


def diagnostic_figure(
    estimator: PropertyEstimator2014,
    analytes: pd.DataFrame,
    calibration: pd.DataFrame,
) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=estimator.alkanes[:, 1],
            y=estimator.alkanes[:, 2],
            mode="markers+lines",
            name="n-Alkanes",
            marker={"symbol": "diamond", "size": 9, "color": AMBER},
            line={"color": AMBER, "width": 1},
            hovertemplate="Alkane reference<br>t1: %{x:.5g}<br>t2: %{y:.5g}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=calibration["t1"],
            y=calibration["t2"],
            mode="markers",
            name="Calibration chemicals",
            marker={
                "symbol": "circle-open",
                "size": 10,
                "color": SKY,
                "line": {"width": 2},
            },
            hovertemplate="Calibration<br>t1: %{x:.5g}<br>t2: %{y:.5g}<extra></extra>",
        )
    )
    figure.add_trace(_peak_trace(analytes, marker_color=TEAL))
    return _layout(figure, title="Calibration coverage and analyte locations")
