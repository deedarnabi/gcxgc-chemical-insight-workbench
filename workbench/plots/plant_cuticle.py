"""Calibrated cuticle property maps and per-peak values."""

import numpy as np
import plotly.graph_objects as go

from workbench.models.plant_cuticle import (
    CUTICLE_KEYS,
    cuticle_context,
    predict_cuticle_from_coordinates,
)
from workbench.plots.base import _layout, _peak_trace, _shade_extrapolation


def cuticle_grid(grid, analysis):
    estimator, _ = cuticle_context(analysis)
    x, y = np.meshgrid(grid.t1, grid.t2)
    rt = np.column_stack([x.ravel(), y.ravel()])
    valid = (
        (rt[:, 0] >= estimator.alkanes[:, 1].min())
        & (rt[:, 0] <= estimator.alkanes[:, 1].max())
        & (rt[:, 1] > estimator.calibration.alpha_3)
    )
    z = np.full((len(rt), len(CUTICLE_KEYS)), np.nan)
    if valid.any():
        coordinates = estimator.predict(rt[valid]).orthogonal_coordinates
        z[valid] = predict_cuticle_from_coordinates(coordinates)
    return z.reshape(*x.shape, len(CUTICLE_KEYS))


def cuticle_contour_figure(grid, analysis, wide, definition):
    estimator, label = cuticle_context(analysis)
    index = CUTICLE_KEYS.index(definition.key)
    figure = go.Figure(go.Contour(
        x=grid.t1, y=grid.t2, z=cuticle_grid(grid, analysis)[:, :, index],
        colorscale="Viridis", connectgaps=False,
        contours={"coloring": "heatmap", "showlabels": True, "labelfont": {"size": 10}},
        colorbar={"title": definition.paper_label},
        hovertemplate="t1: %{x:.5g}<br>t2: %{y:.5g}<br>" + definition.paper_label
        + ": %{z:.4f}<extra></extra>",
    ))
    trace = _peak_trace(analysis["analytes"], marker_color="#E11D48")
    trace.customdata = [
        [f"{value:.4f}" if np.isfinite(value) else "Withheld", status]
        for value, status in zip(wide[definition.key], wide.cuticle_status, strict=True)
    ]
    trace.hovertemplate = (
        "<b>%{text}</b><br>t1: %{x:.5g}<br>t2: %{y:.5g}<br>"
        + definition.paper_label + ": %{customdata[0]}<br>%{customdata[1]}<extra></extra>"
    )
    figure.add_trace(trace)
    _shade_extrapolation(figure, estimator, grid)
    # The cuticle surface masks extrapolation. Explain the shaded margins in
    # the caption and leave the narrow regions clear of text over data.
    figure.layout.annotations = ()
    _layout(figure, title=definition.quantity)
    if analysis.get("cuticle_study"):
        figure.update_xaxes(title_text="First-dimension retention time (min)")
        figure.update_yaxes(title_text="Second-dimension retention time (s)")
    figure.update_layout(meta={"calibration": label}, showlegend=False)
    return figure
