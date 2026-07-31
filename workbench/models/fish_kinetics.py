"""Audited fish-depuration research workspace for the public dashboard.

The primary public equation is a direct refit of the 27 experimental
depuration observations reported in Appendix III of Nabi's EPFL thesis to the
instrument-calibrated Nabi 2014 ``u1``/``u2`` coordinates.  The original
Equation 4.8 route is retained as a coordinate-conversion comparison.  The two
routes are never averaged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.typing import NDArray

from workbench.plots.base import _layout, _peak_trace, _shade_extrapolation


FloatArray = NDArray[np.float64]

MODEL_ID = "nabi-thesis-ch4-fish-depuration"
MODEL_VERSION = "direct-experimental-u-refit.1"
PUBLICATION_LABEL = "Nabi 2014 EPFL thesis, Chapter 4 and Appendix III"
THESIS_DOI = "10.5075/epfl-thesis-6013"
EVIDENCE_STATUS = "Direct experimental-target calibration; internal validation only"

# Coefficient order: u1, u2, log10(fish mass in kg), intercept.
U_BASIS_COEFFICIENTS = np.asarray(
    [-1.048798576173466, 6.59298049353523, -0.0954402534397758, 2.1411741273991853],
    dtype=float,
)

# Original thesis Equation 4.8 coefficient order:
# I1, delta-I, log10(fish mass), intercept.
THESIS_EQ48_COEFFICIENTS = np.asarray([-0.00290, 0.0118, -0.110, 0.0])
THESIS_REPORTED_STATISTICS = {
    "sample_size": 27,
    "r_squared": 0.73,
    "rmse_log_units": 0.55,
    "press_rmse_log_units": 0.69,
}

# Audited affine bridge for the 27 compounds.  Thesis Program C is the same
# slow temperature program called Program A in Nabi et al. (2014).
U1_FROM_I1_SLOPE = 0.0023605806134637426
U1_FROM_I1_INTERCEPT = -0.1612797866056653
U2_FROM_I1_COEFFICIENT = -0.00006854836882829148
U2_FROM_DELTA_I_COEFFICIENT = 0.0018121574526156993
U2_FROM_INDICES_INTERCEPT = -0.3491830254780338

TRAINING_ROWS = (
    ("hexachlorbutadiene", 2.6571913770303275, -0.21976410471788688, -2.3, -1.0, 1194.12, 120.71),
    ("naphthalene", 2.5391533977778207, 0.0373451220565002, -2.22, -0.07, 1144.01, 245.68),
    ("acenaphthene", 3.214457516951458, 0.15396182925921975, -3.3, 0.0, 1429.82, 327.88),
    ("fluorene", 3.4427242516107035, 0.15101398797924048, -0.63, -0.33, 1526.53, 333.64),
    ("phenanthrene", 3.871338280207746, 0.24220005965091307, -0.46, -0.27, 1708.18, 397.96),
    ("anthracene", 3.895294119092511, 0.23607900926226488, -0.63, -0.63, 1717.91, 394.52),
    ("fluoranthene", 4.503611360301064, 0.276795551224172, -0.15, -1.0, 1976.25, 424.4),
    ("pyrene", 4.60844499645691, 0.31527667797511505, -0.63, -0.15, 2020.71, 446.2),
    ("benz[a]anthracene", 5.369476369795144, 0.3135912752756953, -0.15, -0.15, 2342.99, 445.79),
    ("chrysene", 5.382832849603271, 0.33948712850676444, -0.15, -0.15, 2348.65, 459.52),
    ("benzene, 1,4-dichloro-", 2.153118452863177, -0.09346935319497218, -4.0, 0.0, 981.42, 164.36),
    ("benzene, hexachloro-", 3.746310798205779, 0.05635060720799956, -0.78, -1.65, 1654.36, 298.47),
    ("PCB 28", 4.115538535641959, 0.09807667436205848, -2.52, -1.8, 1811.94, 323.48),
    ("PCB 52", 4.283536607590805, 0.08690645365751504, -0.74, -1.97, 1883.07, 319.71),
    ("PCB 101", 4.692212445333874, 0.0776149927638059, -2.52, -2.3, 2055.96, 318.99),
    ("PCB 105", 5.102711246288389, 0.05201483916480143, -2.52, -1.85, 2229.81, 305.7),
    ("PCB 118", 4.975052168594678, 0.08399187092956684, -2.52, -2.15, 2175.87, 318.89),
    ("PCB 128", 5.333859090306864, 0.1736165292808174, -0.05, -3.15, 2327.87, 372.34),
    ("PCB 138", 5.216498942220391, 0.11959239979781432, -0.05, -3.15, 2278.18, 341.97),
    ("PCB 153", 5.081639450745408, 0.14640358332836545, -0.52, -2.31, 2221.02, 354.66),
    ("PCB 156", 5.46742388838796, 0.1263835242234892, -0.05, -3.15, 2384.8, 349.24),
    ("PCN-2", 2.9696277417745325, 0.10883132100967652, -4.0, -0.52, 1326.12, 297.93),
    ("p,p'-DDE", 4.827074431788869, 0.08267023740573887, -1.52, -2.7, 2113.32, 320.88),
    ("heptachlor", 4.190601503959533, 0.02646281329015032, -1.4, -1.7, 1843.49, 285.75),
    ("gamma-chlordane (trans)", 4.61987881403105, 0.08305138528061562, -0.76, -1.92, 2025.48, 323.99),
    ("mirex", 5.675668993842058, 0.1411971516586279, -4.0, -2.3, 2472.97, 358.68),
    ("Parlar 32", 5.073212045469679, 0.24481644954977, -2.52, -1.8, 2217.52, 405.64),
)

TRAINING_DATA = pd.DataFrame(
    TRAINING_ROWS,
    columns=["name", "u1", "u2", "log_weight_kg", "observed_log_kd", "I1", "delta_I"],
)


@dataclass(frozen=True)
class FishDepurationDefinition:
    key: str = "log_kd_fish"
    paper_label: str = "log kd"
    quantity: str = "fish depuration rate constant"
    unit: str = "log10(d-1)"
    sample_size: int = 27
    r_squared: float = 0.7502519537147264
    rmse: float = 0.5236000662854724
    loo_rmse: float = 0.6404958136675959
    family: str = "Fish bioconcentration kinetics"
    evidence_level: str = EVIDENCE_STATUS

    @property
    def equation(self) -> str:
        u1, u2, weight, intercept = U_BASIS_COEFFICIENTS
        return (
            f"log10(kd [d-1]) = {intercept:.6f} {u1:+.6f}*u1 "
            f"{u2:+.6f}*u2 {weight:+.6f}*log10(Wkg)"
        )


DEFINITION = FishDepurationDefinition()


def _coordinate_matrix(
    coordinates: Iterable[Iterable[float]] | FloatArray,
) -> FloatArray:
    matrix = np.atleast_2d(np.asarray(coordinates, dtype=float))
    if matrix.ndim != 2 or matrix.shape[1] != 2:
        raise ValueError(f"coordinates must have shape (n, 2); found {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("coordinates must contain finite numeric values")
    return matrix


def validate_fish_mass_kg(fish_mass_kg: float) -> float:
    mass = float(fish_mass_kg)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("fish mass must be a finite value greater than zero")
    return mass


def predict_log_kd_u_basis(
    coordinates: Iterable[Iterable[float]] | FloatArray,
    fish_mass_kg: float,
) -> FloatArray:
    """Predict log10 depuration rate using the direct experimental u-basis fit."""

    matrix = _coordinate_matrix(coordinates)
    log_weight = np.log10(validate_fish_mass_kg(fish_mass_kg))
    basis = np.column_stack(
        [matrix, np.full(len(matrix), log_weight), np.ones(len(matrix))]
    )
    return basis @ U_BASIS_COEFFICIENTS


def coordinates_to_thesis_indices(
    coordinates: Iterable[Iterable[float]] | FloatArray,
) -> FloatArray:
    """Convert calibrated u1/u2 to the audited thesis I1/delta-I representation."""

    matrix = _coordinate_matrix(coordinates)
    i1 = (matrix[:, 0] - U1_FROM_I1_INTERCEPT) / U1_FROM_I1_SLOPE
    delta_i = (
        matrix[:, 1]
        - U2_FROM_I1_COEFFICIENT * i1
        - U2_FROM_INDICES_INTERCEPT
    ) / U2_FROM_DELTA_I_COEFFICIENT
    return np.column_stack([i1, delta_i])


def predict_log_kd_thesis_route(
    coordinates: Iterable[Iterable[float]] | FloatArray,
    fish_mass_kg: float,
) -> FloatArray:
    """Evaluate thesis Equation 4.8 through the audited coordinate bridge."""

    indices = coordinates_to_thesis_indices(coordinates)
    log_weight = np.log10(validate_fish_mass_kg(fish_mass_kg))
    basis = np.column_stack(
        [indices, np.full(len(indices), log_weight), np.ones(len(indices))]
    )
    return basis @ THESIS_EQ48_COEFFICIENTS


def training_limits() -> dict[str, tuple[float, float]]:
    return {
        column: (
            float(TRAINING_DATA[column].min()),
            float(TRAINING_DATA[column].max()),
        )
        for column in ("u1", "u2", "log_weight_kg", "I1", "delta_I")
    }


def applicability_flags(
    coordinates: Iterable[Iterable[float]] | FloatArray,
    fish_mass_kg: float,
) -> NDArray[np.bool_]:
    matrix = _coordinate_matrix(coordinates)
    limits = training_limits()
    log_weight = np.log10(validate_fish_mass_kg(fish_mass_kg))
    return (
        (matrix[:, 0] >= limits["u1"][0])
        & (matrix[:, 0] <= limits["u1"][1])
        & (matrix[:, 1] >= limits["u2"][0])
        & (matrix[:, 1] <= limits["u2"][1])
        & (log_weight >= limits["log_weight_kg"][0])
        & (log_weight <= limits["log_weight_kg"][1])
    )


def fish_results_frame(
    names: Iterable[str],
    coordinates: Iterable[Iterable[float]] | FloatArray,
    fish_mass_kg: float,
    t1_extrapolation: Iterable[bool] | None = None,
) -> pd.DataFrame:
    name_values = tuple(str(name) for name in names)
    matrix = _coordinate_matrix(coordinates)
    if len(name_values) != len(matrix):
        raise ValueError("names and coordinates must contain the same rows")
    log_kd = predict_log_kd_u_basis(matrix, fish_mass_kg)
    thesis_log_kd = predict_log_kd_thesis_route(matrix, fish_mass_kg)
    kd = np.power(10.0, log_kd)
    indices = coordinates_to_thesis_indices(matrix)
    frame = pd.DataFrame(
        {
            "name": name_values,
            "fish_mass_kg": float(fish_mass_kg),
            "u1": matrix[:, 0],
            "u2": matrix[:, 1],
            "I1_reconstructed": indices[:, 0],
            "delta_I_reconstructed": indices[:, 1],
            "log_kd_d-1": log_kd,
            "kd_d-1": kd,
            "depuration_half_life_d": np.log(2.0) / kd,
            "time_to_95pct_depuration_d": -np.log(0.05) / kd,
            "thesis_eq4_8_log_kd_d-1": thesis_log_kd,
            "u_refit_minus_thesis_log_units": log_kd - thesis_log_kd,
            "inside_rectangular_training_domain": applicability_flags(
                matrix, fish_mass_kg
            ),
        }
    )
    if t1_extrapolation is not None:
        flags = np.asarray(tuple(t1_extrapolation), dtype=bool)
        if len(flags) != len(frame):
            raise ValueError("t1_extrapolation must contain one value per analyte")
        frame["t1_extrapolation"] = flags
    return frame


def fish_metadata() -> dict[str, object]:
    return {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "publication": PUBLICATION_LABEL,
        "thesis_doi": THESIS_DOI,
        "endpoint": "first-order fish depuration/elimination rate constant",
        "primary_equation": DEFINITION.equation,
        "primary_route": (
            "Direct refit of the 27 experimental observations to the calibrated "
            "Nabi 2014 u1/u2 coordinates plus log10 fish mass."
        ),
        "source_equation_4_8": (
            "log10(kd [d-1]) = -0.00290 I1 + 0.0118 delta-I "
            "- 0.110 log10(W)"
        ),
        "coordinate_bridge": {
            "program_alignment": (
                "Thesis Program C (slow) equals Nabi 2014 Program A (slow)."
            ),
            "u1_from_I1": (
                U1_FROM_I1_SLOPE,
                U1_FROM_I1_INTERCEPT,
            ),
            "u2_from_I1_delta_I": (
                U2_FROM_I1_COEFFICIENT,
                U2_FROM_DELTA_I_COEFFICIENT,
                U2_FROM_INDICES_INTERCEPT,
            ),
            "u1_mapping_rmse": 0.0007580450114388325,
            "u2_mapping_rmse": 0.012251816709315957,
        },
        "validation": {
            "published_thesis_equation_4_8": THESIS_REPORTED_STATISTICS,
            "direct_u_basis_refit": {
                "sample_size": DEFINITION.sample_size,
                "r_squared": DEFINITION.r_squared,
                "rmse_log_units": DEFINITION.rmse,
                "leave_one_out_rmse_log_units": DEFINITION.loo_rmse,
            },
            "n": DEFINITION.sample_size,
            "internal_r_squared": DEFINITION.r_squared,
            "internal_rmse_log_units": DEFINITION.rmse,
            "leave_one_out_rmse_log_units": DEFINITION.loo_rmse,
            "external_validation": False,
            "interpretation": (
                "Published thesis Equation 4.8 statistics and the dashboard's "
                "direct u-basis refit statistics are separate routes and are "
                "not averaged."
            ),
        },
        "fish_mass_convention": (
            "The dashboard accepts fish mass in kilograms. The Appendix III "
            "log-weight magnitudes are consistent with kilograms; this "
            "convention is stated explicitly in the interface."
        ),        "training_limits": training_limits(),
        "scientific_cautions": [
            (
                "This is a screening estimate from 27 geometrically averaged "
                "experimental observations; no independent external test set "
                "was reported."
            ),
            (
                "kd is a first-order depuration/elimination rate constant. It "
                "is not a BCF, BAF, equilibrium partition coefficient, exposure "
                "limit, or metabolic-clearance constant."
            ),
            (
                "Species, temperature, lipid content, growth dilution, "
                "biotransformation and experimental design can change an "
                "observed depuration rate."
            ),
            (
                "The u-basis refit and thesis Equation 4.8 coordinate-conversion route are "
                "shown side by side and must not be averaged."
            ),
        ],
    }


def fish_contour_figure(
    grid,
    estimator,
    analytes: pd.DataFrame,
    fish_mass_kg: float,
    *,
    metric: str = "log_kd",
) -> go.Figure:
    """Plot the fish scenario over the actual GCxGC retention-time grid."""

    mesh_t1, mesh_t2 = np.meshgrid(grid.t1, grid.t2)
    retention = np.column_stack([mesh_t1.ravel(), mesh_t2.ravel()])
    prediction = estimator.predict(retention)
    log_kd = predict_log_kd_u_basis(
        prediction.orthogonal_coordinates,
        fish_mass_kg,
    ).reshape(mesh_t1.shape)
    if metric == "log_kd":
        z = log_kd
        label = "log kd [d-1]"
        title = "Fish depuration-rate surface"
        hover = "log kd: %{z:.3f}"
    elif metric == "half_life":
        z = np.log(2.0) / np.power(10.0, log_kd)
        label = "Half-life [d]"
        title = "Modeled depuration half-life"
        hover = "Half-life: %{z:.2f} d"
    else:
        raise ValueError("metric must be 'log_kd' or 'half_life'")
    figure = go.Figure(
        go.Contour(
            x=grid.t1,
            y=grid.t2,
            z=z,
            colorscale="Cividis" if metric == "log_kd" else "Viridis_r",
            contours={
                "coloring": "heatmap",
                "showlabels": True,
                "labelfont": {"size": 10, "color": "white"},
            },
            colorbar={"title": label},
            hovertemplate=(
                "t1: %{x:.5g}<br>t2: %{y:.5g}<br>"
                f"{hover}<extra></extra>"
            ),
        )
    )
    figure.add_trace(_peak_trace(analytes, marker_color="#F97316"))
    _shade_extrapolation(figure, estimator, grid)
    return _layout(
        figure,
        title=f"{title} at fish mass {fish_mass_kg:g} kg",
    )


def fish_rank_figure(results: pd.DataFrame) -> go.Figure:
    ordered = results.sort_values("log_kd_d-1")
    figure = go.Figure(
        go.Bar(
            x=ordered["log_kd_d-1"],
            y=ordered["name"],
            orientation="h",
            marker={
                "color": ordered["log_kd_d-1"],
                "colorscale": "Cividis",
                "showscale": True,
                "colorbar": {"title": "log kd"},
            },
            customdata=np.column_stack(
                [
                    ordered["kd_d-1"],
                    ordered["depuration_half_life_d"],
                ]
            ),
            hovertemplate=(
                "%{y}<br>log kd: %{x:.3f}<br>kd: %{customdata[0]:.4g} d-1"
                "<br>Half-life: %{customdata[1]:.2f} d<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title="Within-scenario analyte ranking",
        xaxis_title="Modeled log10(kd [d-1])",
        yaxis_title="Analyte",
        height=max(430, min(900, 300 + 35 * len(results))),
        margin={"l": 150, "r": 60, "t": 75, "b": 70},
    )
    return figure


def depuration_curve_figure(name: str, log_kd: float) -> go.Figure:
    kd = float(10.0 ** float(log_kd))
    t95 = -np.log(0.05) / kd
    time = np.linspace(0.0, t95 * 1.05, 180)
    fraction = np.exp(-kd * time)
    figure = go.Figure(
        go.Scatter(
            x=time,
            y=fraction,
            mode="lines",
            line={"color": "#0F766E", "width": 4},
            hovertemplate=(
                "Time: %{x:.2f} d<br>Fraction remaining: %{y:.3f}"
                "<extra></extra>"
            ),
        )
    )
    figure.add_hline(y=0.5, line_dash="dot", line_color="#64748B")
    figure.add_hline(y=0.05, line_dash="dot", line_color="#DC2626")
    figure.update_layout(
        title=f"First-order depuration curve: {name}",
        xaxis_title="Time [days]",
        yaxis_title="Modeled fraction remaining, C(t)/C(0)",
        yaxis_range=[0, 1.02],
        height=470,
    )
    return figure


def weight_sensitivity_figure(
    name: str,
    coordinate: Iterable[float] | FloatArray,
    selected_mass_kg: float,
) -> go.Figure:
    limits = training_limits()["log_weight_kg"]
    masses = np.logspace(limits[0], limits[1], 160)
    matrix = np.repeat(_coordinate_matrix([coordinate]), len(masses), axis=0)
    basis = np.column_stack(
        [matrix, np.log10(masses), np.ones(len(masses))]
    )
    values = basis @ U_BASIS_COEFFICIENTS
    selected = float(
        predict_log_kd_u_basis([coordinate], selected_mass_kg)[0]
    )
    figure = go.Figure(
        go.Scatter(
            x=masses,
            y=values,
            mode="lines",
            line={"color": "#2563EB", "width": 4},
            hovertemplate=(
                "Fish mass: %{x:.4g} kg<br>log kd: %{y:.3f}<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[selected_mass_kg],
            y=[selected],
            mode="markers",
            marker={"size": 13, "color": "#F97316", "line": {"width": 2, "color": "white"}},
            name="Selected mass",
            hovertemplate=(
                f"{name}<br>Fish mass: %{{x:.4g}} kg"
                "<br>log kd: %{y:.3f}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=f"Fish-mass sensitivity: {name}",
        xaxis_title="Fish mass [kg] (log scale)",
        yaxis_title="Modeled log10(kd [d-1])",
        xaxis_type="log",
        height=470,
    )
    return figure


def validation_figure() -> go.Figure:
    coordinates = TRAINING_DATA[["u1", "u2"]].to_numpy(float)
    masses = np.power(10.0, TRAINING_DATA["log_weight_kg"].to_numpy(float))
    basis = np.column_stack(
        [coordinates, np.log10(masses), np.ones(len(masses))]
    )
    predicted = basis @ U_BASIS_COEFFICIENTS
    observed = TRAINING_DATA["observed_log_kd"].to_numpy(float)
    lower = float(min(observed.min(), predicted.min()) - 0.2)
    upper = float(max(observed.max(), predicted.max()) + 0.2)
    figure = go.Figure(
        go.Scatter(
            x=observed,
            y=predicted,
            mode="markers",
            text=TRAINING_DATA["name"],
            marker={
                "size": 10,
                "color": TRAINING_DATA["u2"],
                "colorscale": "RdBu_r",
                "showscale": True,
                "colorbar": {"title": "u2"},
                "line": {"width": 1, "color": "white"},
            },
            hovertemplate=(
                "%{text}<br>Observed log kd: %{x:.3f}"
                "<br>Predicted log kd: %{y:.3f}<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[lower, upper],
            y=[lower, upper],
            mode="lines",
            line={"dash": "dash", "color": "#475569"},
            name="1:1",
            hoverinfo="skip",
        )
    )
    figure.update_layout(
        title="Internal fit for the 27 experimental training observations",
        xaxis_title="Observed log10(kd [d-1])",
        yaxis_title="Predicted log10(kd [d-1])",
        xaxis_range=[lower, upper],
        yaxis_range=[lower, upper],
        height=500,
    )
    return figure


def coordinate_domain_figure(
    names: Iterable[str],
    coordinates: Iterable[Iterable[float]] | FloatArray,
) -> go.Figure:
    matrix = _coordinate_matrix(coordinates)
    limits = training_limits()
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=TRAINING_DATA["u1"],
            y=TRAINING_DATA["u2"],
            mode="markers",
            text=TRAINING_DATA["name"],
            marker={
                "size": 9,
                "color": TRAINING_DATA["observed_log_kd"],
                "colorscale": "Cividis",
                "showscale": True,
                "colorbar": {"title": "Observed log kd"},
                "opacity": 0.75,
            },
            name="27 training chemicals",
            hovertemplate=(
                "%{text}<br>u1: %{x:.3f}<br>u2: %{y:.3f}<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=matrix[:, 0],
            y=matrix[:, 1],
            mode="markers+text",
            text=list(names),
            textposition="top center",
            marker={
                "size": 13,
                "symbol": "diamond",
                "color": "#F97316",
                "line": {"width": 2, "color": "white"},
            },
            name="Current analytes",
            hovertemplate=(
                "%{text}<br>u1: %{x:.3f}<br>u2: %{y:.3f}<extra></extra>"
            ),
        )
    )
    figure.add_shape(
        type="rect",
        x0=limits["u1"][0],
        x1=limits["u1"][1],
        y0=limits["u2"][0],
        y1=limits["u2"][1],
        line={"color": "#64748B", "dash": "dash"},
        fillcolor="rgba(100,116,139,0.05)",
        layer="below",
    )
    figure.update_layout(
        title="Chemical-coordinate coverage",
        xaxis_title="u1 (Nabi 2014 first coordinate)",
        yaxis_title="u2 (orthogonal second coordinate)",
        height=520,
    )
    return figure
