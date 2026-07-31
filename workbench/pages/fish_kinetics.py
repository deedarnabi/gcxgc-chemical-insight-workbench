"""Streamlit presentation layer for the public fish-kinetics workspace."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from workbench.calculations.effects import (
    calculate_grid_through_sit_2022,
    dataframe_csv,
    extent_for_analysis,
)
from workbench.models.fish_kinetics import (
    DEFINITION,
    EVIDENCE_STATUS,
    TRAINING_DATA,
    THESIS_REPORTED_STATISTICS,
    coordinate_domain_figure,
    depuration_curve_figure,
    fish_contour_figure,
    fish_metadata,
    fish_rank_figure,
    fish_results_frame,
    training_limits,
    validation_figure,
    weight_sensitivity_figure,
)


PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "gcxgc_fish_kinetics",
        "scale": 2,
    },
}


def _mass_control() -> float:
    unit = st.segmented_control(
        "Fish-mass unit",
        options=["g", "kg"],
        default="g",
        key="fish_mass_unit",
        width="stretch",
    )
    if unit == "kg":
        value = st.number_input(
            "Fish mass",
            min_value=0.000001,
            max_value=1000.0,
            value=0.1,
            step=0.01,
            format="%.6f",
            key="fish_mass_kg",
            help="The model calculation uses kilograms.",
        )
        return float(value)
    value = st.number_input(
        "Fish mass",
        min_value=0.001,
        max_value=1_000_000.0,
        value=100.0,
        step=10.0,
        format="%.3f",
        key="fish_mass_g",
        help="This value is converted to kilograms before calculation.",
    )
    return float(value) / 1000.0


def _overview(
    results: pd.DataFrame,
    prediction,
    fish_mass_kg: float,
) -> None:
    st.markdown("### Scenario summary")
    cards = st.columns(3)
    with cards[0]:
        st.markdown(
            """
            <div class="fish-scenario-card">
              <span>Model input</span>
              <strong>GCxGC coordinates</strong>
              <p>The same calibrated u1 and u2 values already calculated by
              the property dashboard are reused automatically.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cards[1]:
        st.markdown(
            """
            <div class="fish-scenario-card">
              <span>Biological input</span>
              <strong>Fish mass</strong>
              <p>Mass makes this a scenario calculation. The result is not a
              fixed chemical-only property.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cards[2]:
        st.markdown(
            """
            <div class="fish-scenario-card">
              <span>Model output</span>
              <strong>Depuration kinetics</strong>
              <p>View log kd, kd in d-1, half-life and the modeled time for
              95% depuration.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.plotly_chart(
        fish_rank_figure(results),
        width="stretch",
        config=PLOT_CONFIG,
    )
    table_columns = [
        "name",
        "log_kd_d-1",
        "kd_d-1",
        "depuration_half_life_d",
        "time_to_95pct_depuration_d",
        "inside_rectangular_training_domain",
    ]
    st.dataframe(
        results[table_columns],
        hide_index=True,
        width="stretch",
    )
    first, second = st.columns(2)
    with first:
        st.download_button(
            "Download fish-scenario results",
            data=dataframe_csv(results),
            file_name=f"gcxgc_fish_depuration_{fish_mass_kg:g}kg.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    with second:
        st.download_button(
            "Download fish-model metadata",
            data=json.dumps(fish_metadata(), indent=2).encode("utf-8"),
            file_name="gcxgc_fish_depuration_metadata.json",
            mime="application/json",
            icon=":material/download:",
            width="stretch",
        )


def _kinetics(
    results: pd.DataFrame,
    prediction,
    fish_mass_kg: float,
) -> None:
    selected_name = st.selectbox(
        "Analyte for the kinetic plots",
        options=list(results["name"]),
        key="fish_selected_analyte",
    )
    index = list(results["name"]).index(selected_name)
    selected = results.iloc[index]
    metrics = st.columns(4)
    metrics[0].metric("log kd", f"{selected['log_kd_d-1']:.3f}")
    metrics[1].metric("kd", f"{selected['kd_d-1']:.4g} d-1")
    metrics[2].metric(
        "Half-life",
        f"{selected['depuration_half_life_d']:.2f} d",
    )
    metrics[3].metric(
        "95% depuration",
        f"{selected['time_to_95pct_depuration_d']:.2f} d",
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.plotly_chart(
            depuration_curve_figure(
                selected_name,
                selected["log_kd_d-1"],
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
    with right:
        st.plotly_chart(
            weight_sensitivity_figure(
                selected_name,
                prediction.orthogonal_coordinates[index],
                fish_mass_kg,
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
    st.caption(
        "The depuration curve assumes a constant first-order rate and begins "
        "at C(0)/C(0) = 1. It is a model visualization, not a measured time series."
    )


def _coordinate_bridge(results: pd.DataFrame, prediction) -> None:
    st.markdown(
        """
        <div class="coordinate-bridge-note">
          <strong>One chromatogram, two coordinate descriptions.</strong>
          I1/delta-I and u1/u2 contain the same two-dimensional retention
          information after calibration. Thesis Program C is the slow program
          called Program A in Nabi et al. (2014).
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        coordinate_domain_figure(
            prediction.names,
            prediction.orthogonal_coordinates,
        ),
        width="stretch",
        config=PLOT_CONFIG,
    )
    comparison_columns = [
        "name",
        "u1",
        "u2",
        "I1_reconstructed",
        "delta_I_reconstructed",
        "log_kd_d-1",
        "thesis_eq4_8_log_kd_d-1",
        "u_refit_minus_thesis_log_units",
    ]
    st.dataframe(
        results[comparison_columns],
        hide_index=True,
        width="stretch",
    )
    with st.expander("Show the two equations and bridge quality"):
        st.code(DEFINITION.equation)
        st.code(
            "Thesis Eq. 4.8: log10(kd [d-1]) = "
            "-0.00290*I1 + 0.0118*delta-I - 0.110*log10(W)"
        )
        metadata = fish_metadata()["coordinate_bridge"]
        st.write(
            "Coordinate-audit RMSE:",
            {
                "u1": metadata["u1_mapping_rmse"],
                "u2": metadata["u2_mapping_rmse"],
            },
        )
        st.warning(
            "The primary displayed result is the direct u-basis refit. The "
            "thesis Equation 4.8 route is retained for coordinate-conversion comparison. "
            "The two routes are not averaged."
        )


def _validation_and_limits(
    results: pd.DataFrame,
    fish_mass_kg: float,
) -> None:
    st.markdown("#### Published thesis Equation 4.8")
    published = st.columns(4)
    published[0].metric("Experimental observations", THESIS_REPORTED_STATISTICS["sample_size"])
    published[1].metric("Reported R-squared", f'{THESIS_REPORTED_STATISTICS["r_squared"]:.2f}')
    published[2].metric("Reported RMSE", f'{THESIS_REPORTED_STATISTICS["rmse_log_units"]:.2f} log')
    published[3].metric("Reported PRESS RMSE", f'{THESIS_REPORTED_STATISTICS["press_rmse_log_units"]:.2f} log')

    st.markdown("#### Direct u-basis refit used by this dashboard")
    refit = st.columns(4)
    refit[0].metric("Experimental observations", DEFINITION.sample_size)
    refit[1].metric("Refit R-squared", f"{DEFINITION.r_squared:.3f}")
    refit[2].metric("Refit RMSE", f"{DEFINITION.rmse:.3f} log")
    refit[3].metric("Leave-one-out RMSE", f"{DEFINITION.loo_rmse:.3f} log")
    st.caption(
        "The published Equation 4.8 route and the direct u-basis refit are "
        "reported separately; their statistics are not combined or averaged."
    )
    st.plotly_chart(
        validation_figure(),
        width="stretch",
        config=PLOT_CONFIG,
    )
    limits = training_limits()
    mass_min = 10.0 ** limits["log_weight_kg"][0]
    mass_max = 10.0 ** limits["log_weight_kg"][1]
    st.info(
        f"The training fish-mass range is approximately {mass_min:g} to "
        f"{mass_max:.3g} kg. Current scenario: {fish_mass_kg:g} kg."
    )
    outside = results.loc[
        ~results["inside_rectangular_training_domain"],
        "name",
    ].tolist()
    if outside:
        st.warning(
            f"{len(outside)} current analyte(s) or the selected mass fall "
            "outside the rectangular training ranges: "
            + ", ".join(outside)
        )
    metadata = fish_metadata()
    for caution in metadata["scientific_cautions"]:
        st.warning(caution)
    with st.expander("Show the 27 training observations"):
        st.dataframe(
            TRAINING_DATA,
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download the audited training table",
            data=dataframe_csv(TRAINING_DATA),
            file_name="gcxgc_fish_depuration_training_n27.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )


def render_fish_kinetics_page(
    analysis: dict[str, object],
    *,
    session_key: str,
) -> None:
    """Render the complete scenario workspace for an existing analysis."""

    estimator = analysis["estimator"]
    prediction = analysis["prediction"]
    analytes = analysis["analytes"]
    calibration = analysis["calibration"]

    st.markdown(
        """
        <section class="fish-kinetics-hero">
          <div class="eyebrow">Public release research scenario</div>
          <h2>Fish bioconcentration kinetics</h2>
          <p>Combine the current analytes' calibrated GCxGC coordinates with
          fish mass to estimate the first-order depuration constant, its
          half-life and a simple depuration curve.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    controls, context = st.columns([0.32, 0.68], gap="large")
    with controls:
        st.markdown("### Scenario input")
        fish_mass_kg = _mass_control()
        st.caption(f"Calculation mass: {fish_mass_kg:g} kg")
        st.markdown(
            f'<span class="evidence-chip">{EVIDENCE_STATUS}</span>',
            unsafe_allow_html=True,
        )
    with context:
        st.markdown("### What the result means")
        st.write(
            "A larger kd means faster modeled elimination from fish. A smaller "
            "kd means a longer depuration half-life. This endpoint is kinetic; "
            "it is not an equilibrium BCF or BAF."
        )
        st.code(DEFINITION.equation)
        st.caption(
            "Primary route: direct refit of the 27 experimental observations "
            "to the Nabi 2014 u1/u2 coordinates plus fish mass."
        )

    results = fish_results_frame(
        prediction.names,
        prediction.orthogonal_coordinates,
        fish_mass_kg,
        prediction.extrapolated_first_dimension,
    )

    summary = st.columns(4)
    summary[0].metric("Analytes", len(results))
    summary[1].metric("Fish mass", f"{fish_mass_kg:g} kg")
    summary[2].metric(
        "Inside training ranges",
        f"{int(results['inside_rectangular_training_domain'].sum())}/{len(results)}",
    )
    summary[3].metric("External validation", "Not yet")

    if not results["inside_rectangular_training_domain"].all():
        st.warning(
            "At least one estimate is outside the rectangular ranges of the "
            "27 training observations. Inspect Validation & limitations."
        )
    if results.get("t1_extrapolation", pd.Series(False)).any():
        st.warning(
            "At least one analyte also requires first-dimension retention "
            "extrapolation in the core GCxGC calibration."
        )

    if analysis.get("grid") is None:
        extent = extent_for_analysis(
            estimator.reference_2023.reference_2021.reference_2017,
            analytes,
            calibration,
        )
        with st.spinner("Preparing the fish-kinetics contour..."):
            analysis["grid"] = calculate_grid_through_sit_2022(
                estimator,
                extent,
            )
            st.session_state[session_key] = analysis
    grid = analysis["grid"]

    overview_tab, contour_tab, kinetics_tab, bridge_tab, evidence_tab = st.tabs(
        [
            "Overview & results",
            "GCxGC contour",
            "Depuration curves",
            "Coordinate bridge",
            "Validation & limitations",
        ]
    )
    with overview_tab:
        _overview(results, prediction, fish_mass_kg)
    with contour_tab:
        metric = st.radio(
            "Surface shown",
            options=["log kd", "Half-life"],
            horizontal=True,
            key="fish_contour_metric",
        )
        st.plotly_chart(
            fish_contour_figure(
                grid,
                estimator,
                analytes,
                fish_mass_kg,
                metric="log_kd" if metric == "log kd" else "half_life",
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
        st.caption(
            "Orange markers are the current analytes. The background is the "
            "modeled fish scenario across the GCxGC retention-time space."
        )
    with kinetics_tab:
        _kinetics(results, prediction, fish_mass_kg)
    with bridge_tab:
        _coordinate_bridge(results, prediction)
    with evidence_tab:
        _validation_and_limits(results, fish_mass_kg)
