"""Consolidated calculation runtime for the GC×GC Chemical Insight Workbench."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
SOURCE_ROOT = PROJECT_ROOT / "src"
DATA_ROOT = PACKAGE_ROOT / "data"
STYLE_ROOT = PACKAGE_ROOT / "styles"
for search_path in (PROJECT_ROOT, SOURCE_ROOT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from workbench.plots.properties import (  # noqa: E402
    behavior_figure,
    chromatogram_figure,
    diagnostic_figure,
)
from workbench.plots.biological import (  # noqa: E402
    biological_contour_figure,
    distribution_heatmap,
    phase_contribution_figure,
    route_comparison_figure,
)
from workbench.plots.skin import (  # noqa: E402
    skin_difference_figure,
    skin_route_comparison_figure,
)
from workbench.calculations.effects import (  # noqa: E402
    BEHAVIOR_REGIONS,
    ValidationReport,
    calculate_grid_through_sit_2022,
    dataframe_csv,
    example_analytes,
    extent_for_analysis,
    prepare_alkanes,
    prepare_analytes,
    prepare_calibration,
    prepare_intensity,
    read_table,
    template_csv,
)
from workbench.calculations.calibration import (  # noqa: E402
    instrument_calibration_diagnostics,
)
from workbench.plots.air_blood import (  # noqa: E402
    air_blood_difference_figure,
    air_blood_route_comparison_figure,
)
from workbench.plots.effects import (  # noqa: E402
    property_contour_figure,
    sit_heatmap_figure,
    sit_selected_endpoint_figure,
)
from solmap_reference import (  # noqa: E402
    APPLICABILITY_DOMAIN,
    CITATION as NABI2014_CITATION,
    DOI as NABI2014_DOI,
    load_frozen_program,
)
from solmap_reference.aakash2023 import (  # noqa: E402
    AAKASH2023_CITATION,
    AAKASH2023_DOI,
    AIR_BLOOD_SPECIES_OFFSETS,
    air_blood_model_metadata,
    predict_air_blood_pm_from_properties,
)
from solmap_reference.aakash_nabi2022_sit import (  # noqa: E402
    AAKASH_NABI_SIT_CITATION,
    AAKASH_NABI_SIT_DOI,
    COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022,
    PropertyEstimatorThroughSIT2022,
    SIT_PROPERTY_DEFINITIONS,
    SIT_PROPERTY_KEYS,
    inverse_threshold_values,
    model_metadata_through_sit_2022,
    sit_model_metadata,
)
from solmap_reference.biological import (  # noqa: E402
    DIRECT_2017,
    PHASE_LABELS,
    PROTEIN_2P_LFER,
    PROTEIN_PAPER_CITATION,
    PROTEIN_PAPER_DOI,
    ROUTE_LABELS,
    SYSTEM_KEYS,
    SYSTEM_LABELS,
    TISSUE_COMPOSITIONS,
    biological_metadata,
    biological_records,
    predict_biological_systems,
)
from solmap_reference.nabi2017 import (  # noqa: E402
    NABI2017_CITATION,
    NABI2017_DOI,
)
from solmap_reference.naseem2021 import (  # noqa: E402
    NASEEM2021_CITATION,
    NASEEM2021_DOI,
    predict_skin_permeability_ppm_from_properties,
    skin_model_metadata,
)

from workbench.models.air_tissue import (  # noqa: E402
    AIR_TISSUE_DEFINITIONS,
    AIR_TISSUE_KEYS,
    THESIS_CITATION as AIR_TISSUE_CITATION,
    EVIDENCE_STATUS as AIR_TISSUE_EVIDENCE_STATUS,
    air_tissue_contour_figure,
    air_tissue_metadata,
    air_tissue_rank_figure,
    append_air_tissue_results,
    predict_air_tissue_from_coordinates,
)

from workbench.pages.fish_kinetics import (  # noqa: E402
    render_fish_kinetics_page,
)
from workbench.models.fish_kinetics import (  # noqa: E402
    fish_metadata,
)
from workbench.models.plant_cuticle import (  # noqa: E402
    CUTICLE_COLUMNS,
    CUTICLE_DEFINITIONS,
    CUTICLE_KEYS,
    SCOPE as CUTICLE_SCOPE,
    STUDY_LABEL,
    append_cuticle_results,
    cuticle_metadata,
)
from workbench.plots.plant_cuticle import cuticle_contour_figure  # noqa: E402

DIRECT_DEFINITIONS = (
    *COMBINED_PROPERTY_DEFINITIONS_THROUGH_SIT_2022,
    *AIR_TISSUE_DEFINITIONS,
    *CUTICLE_DEFINITIONS,
)
PROPERTY_COUNT = len(DIRECT_DEFINITIONS)
WORKBENCH_VERSION = "1.3.0"


from workbench.property_catalog import (  # noqa: E402
    CATEGORIES,
    CATEGORY_BY_KEY,
    category_property_labels,
    definitions_by_category,
    search_definitions,
)


st.set_page_config(
    page_title="GC×GC Chemical Insight Workbench",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

for style_name in (
    "base.css",
    "layout.css",
    "skin.css",
    "air_blood.css",
    "validation.css",
    "workspace.css",
    "biological.css",
    "air_tissue.css",
    "fish_kinetics.css",
):
    style_path = STYLE_ROOT / style_name
    st.markdown(
        f"<style>{style_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )

PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "gcxgc_chemical_insight_plot",
        "scale": 2,
    },
}
PROGRAM_LABELS = {
    "A": "A - 383-minute method",
    "B": "B - 194-minute method",
    "C": "C - 99-minute method",
}
PUBLIC_PROGRAMS = ("A", "B", "C")
SESSION_KEY = "completed_analysis"


def _reference_frames(
    program: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frozen = load_frozen_program(program)
    alkanes = pd.DataFrame(
        frozen.alkanes,
        columns=["carbon_number", "t1", "t2"],
    )
    calibration = pd.DataFrame(
        frozen.calibration_analytes,
        columns=["t1", "t2", "A", "B", "S", "E", "V", "L"],
    )
    return alkanes, calibration


def _reference_demo(program: str) -> pd.DataFrame:
    """Return named Nabi 2014 SI analytes for public Programs A, B, and C."""

    if program == "A":
        example = pd.read_csv(
            DATA_ROOT / "paper_examples_program_a.csv"
        )
        example = example[example["domain_group"].eq("Nonpolar Test Set I")]
    elif program in PUBLIC_PROGRAMS:
        example = pd.read_csv(
            DATA_ROOT / "paper_examples_program_abc.csv"
        )
        example = example[example["program"].eq(program)]
    else:
        raise ValueError(
            "Named built-in SI examples are available for Programs A, B, and C."
        )
    return example[["name", "t1", "t2"]].reset_index(drop=True)


def _template_panel() -> None:
    with st.expander("Download simple input templates"):
        columns = st.columns(4)
        templates = (
            ("Analytes", "analytes", "analyte_template.csv"),
            ("n-Alkanes", "alkanes", "alkane_template.csv"),
            ("Calibration", "calibration", "calibration_template.csv"),
            ("Full intensity", "intensity", "intensity_template.csv"),
        )
        for column, (label, kind, filename) in zip(
            columns,
            templates,
            strict=True,
        ):
            with column:
                st.download_button(
                    label,
                    data=template_csv(kind),
                    file_name=filename,
                    mime="text/csv",
                    width="stretch",
                )
        st.caption(
            "Calibration descriptors use the scientific order A, B, S, E, V, L."
        )


def _read_and_prepare(upload, prepare, label: str) -> ValidationReport:
    try:
        return prepare(read_table(upload))
    except Exception as error:
        return ValidationReport(
            data=pd.DataFrame(),
            errors=(f"{label} could not be read: {error}",),
        )


def _messages(errors: list[str], warnings: list[str]) -> None:
    for message in errors:
        st.error(message)
    for message in warnings:
        st.warning(message)


def _run_submitted_analysis(
    *,
    mode: str,
    program: str,
    use_example: bool,
    analyte_upload,
    alkane_upload,
    calibration_upload,
    intensity_upload,
    method_metadata: dict[str, object] | None = None,
    cuticle_study: bool = False,
) -> None:
    errors: list[str] = []
    warnings: list[str] = []

    if cuticle_study and not (
        mode == "Published demonstration" and program == "A" and use_example
    ):
        st.error("Choose the built-in Program A example to reproduce the cuticle study.")
        return

    if use_example:
        analyte_report = prepare_analytes(_reference_demo(program))
    elif analyte_upload is None:
        analyte_report = ValidationReport(
            data=pd.DataFrame(),
            errors=("Please upload the analyte retention-time table.",),
        )
    else:
        analyte_report = _read_and_prepare(
            analyte_upload,
            prepare_analytes,
            "Analyte table",
        )
    errors.extend(analyte_report.errors)
    warnings.extend(analyte_report.warnings)

    if mode == "Published demonstration":
        estimator = PropertyEstimatorThroughSIT2022.from_reference_program(program)
        alkane_data, calibration_data = _reference_frames(program)
        calibration_label = PROGRAM_LABELS[program]
        warnings.append(
            f"{PROGRAM_LABELS[program]} is a published reference calibration. "
            "It is for reproduction and demonstration, not a universal "
            "calibration for another instrument."
        )
    else:
        estimator = None
        calibration_label = "Custom instrument calibration (alpha1, alpha2, alpha3 fitted)"
        if alkane_upload is None:
            alkane_report = ValidationReport(
                data=pd.DataFrame(),
                errors=("Please upload the n-alkane table.",),
            )
        else:
            alkane_report = _read_and_prepare(
                alkane_upload,
                prepare_alkanes,
                "Alkane table",
            )
        if calibration_upload is None:
            calibration_report = ValidationReport(
                data=pd.DataFrame(),
                errors=("Please upload the calibration-chemical table.",),
            )
        else:
            calibration_report = _read_and_prepare(
                calibration_upload,
                prepare_calibration,
                "Calibration table",
            )
        errors.extend(alkane_report.errors)
        warnings.extend(alkane_report.warnings)
        errors.extend(calibration_report.errors)
        warnings.extend(calibration_report.warnings)
        alkane_data = alkane_report.data
        calibration_data = calibration_report.data
        if not errors:
            try:
                estimator = PropertyEstimatorThroughSIT2022.from_calibration_data(
                    alkane_data[
                        ["carbon_number", "t1", "t2"]
                    ].to_numpy(float),
                    calibration_data[
                        ["t1", "t2", "A", "B", "S", "E", "V", "L"]
                    ].to_numpy(float),
                )
            except Exception as error:
                errors.append(
                    f"The instrument calibration could not be fitted: {error}"
                )

    intensity_data = None
    if intensity_upload is not None:
        intensity_report = _read_and_prepare(
            intensity_upload,
            prepare_intensity,
            "Chromatogram intensity table",
        )
        errors.extend(intensity_report.errors)
        warnings.extend(intensity_report.warnings)
        if intensity_report.ok:
            intensity_data = intensity_report.data

    calibration_diagnostics: dict[str, object] = {}
    if not errors and estimator is not None:
        try:
            base_estimator = (
                estimator.reference_2023.reference_2021.reference_2017
            )
            calibration_diagnostics = instrument_calibration_diagnostics(
                alkane_data,
                calibration_data,
                analyte_report.data,
                beta_orth=base_estimator.calibration.beta_so,
            )
            if mode == "Custom instrument calibration":
                warnings.extend(calibration_diagnostics["warnings"])
        except Exception as error:
            errors.append(
                f"Calibration diagnostics could not be calculated: {error}"
            )

    if errors or estimator is None:
        _messages(errors, warnings)
        return

    try:
        prediction = estimator.predict(
            analyte_report.data[["t1", "t2"]].to_numpy(float),
            names=analyte_report.data["name"].tolist(),
        )
    except Exception as error:
        st.error(f"Properties could not be calculated: {error}")
        _messages([], warnings)
        return

    st.session_state[SESSION_KEY] = {
        "mode": mode,
        "use_example": use_example,
        "cuticle_study": cuticle_study,
        "program": program if mode == "Published demonstration" else None,
        "calibration_label": calibration_label,
        "estimator": estimator,
        "alkanes": alkane_data,
        "calibration": calibration_data,
        "analytes": analyte_report.data,
        "intensity": intensity_data,
        "prediction": prediction,
        "warnings": warnings,
        "instrument_method": method_metadata or {},
        "calibration_diagnostics": calibration_diagnostics,
        "grid": None,
    }
    for key in ("scientific_category", "property_search", "property_selector",
                "property_comparison", "primary_task", "biological_module"):
        st.session_state.pop(key, None)
    st.success(
        "Calculation complete. Opening the scientific results workspace."
    )


def _core_result_downloads(
    analysis: dict[str, object],
    wide_results: pd.DataFrame,
    long_results: pd.DataFrame,
) -> None:
    prediction = analysis["prediction"]
    estimator = analysis["estimator"]
    export = wide_results.copy()
    export.insert(1, "model_id", prediction.model_id)
    export.insert(2, "model_version", prediction.model_version)
    export.insert(3, "calibration_mode", analysis["calibration_label"])
    export.insert(4, "workbench_version", WORKBENCH_VERSION)
    metadata = {
        "workbench_version": WORKBENCH_VERSION,
        "direct_property_count": PROPERTY_COUNT,
        "core_model": model_metadata_through_sit_2022(),
        "plant_cuticle": cuticle_metadata(analysis),
        "biological_layer": biological_metadata(),
        "air_tissue_research_layer": air_tissue_metadata(),
        "fish_kinetics_layer": fish_metadata(),
        "calibration": estimator.description(),
        "analysis_mode": analysis["mode"],
        "reference_program": analysis["program"],
        "instrument_method": analysis.get("instrument_method", {}),
        "instrument_calibration_diagnostics": analysis.get(
            "calibration_diagnostics",
            {},
        ),
        "warnings": analysis["warnings"],
    }
    first, second, third = st.columns(3)
    with first:
        st.download_button(
            "Download wide results",
            data=dataframe_csv(export),
            file_name=f"gcxgc_{PROPERTY_COUNT}_property_estimates_wide.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    with second:
        st.download_button(
            "Download readable results",
            data=dataframe_csv(long_results),
            file_name=f"gcxgc_{PROPERTY_COUNT}_property_estimates_long.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    with third:
        st.download_button(
            "Download complete metadata",
            data=json.dumps(metadata, indent=2).encode("utf-8"),
            file_name="gcxgc_model_metadata.json",
            mime="application/json",
            icon=":material/download:",
            width="stretch",
        )


def _filtered_long_results(long_results: pd.DataFrame) -> pd.DataFrame:
    first, second = st.columns([1.6, 1])
    with first:
        publication = st.radio(
            "Publication set",
            options=[
                f"All {PROPERTY_COUNT}",
                "Plant cuticle (2)",
                "Nabi 2014 (11)",
                "Nabi 2017 (26)",
                "Naseem 2021 skin (1)",
                "Aakash 2023 air–blood (1)",
                "Aakash & Nabi 2022/2023 sensory (9)",
                "Khawar thesis (3)",
            ],
            horizontal=True,
            key="publication_filter",
        )
    publication_map = {
        "Plant cuticle (2)": "[9] Aakash et al., manuscript",
        "Nabi 2014 (11)": "Nabi 2014",
        "Nabi 2017 (26)": "Nabi 2017",
        "Naseem 2021 skin (1)": "Naseem 2021",
        "Aakash 2023 air–blood (1)": "Aakash 2023",
        "Aakash & Nabi 2022/2023 sensory (9)": "Aakash & Nabi 2022/2023",
        "Khawar thesis (3)": "Khawar Ph.D. thesis (2026)",
    }
    filtered = long_results
    if publication in publication_map:
        filtered = filtered[
            filtered["publication"].eq(publication_map[publication])
        ]
    families = sorted(filtered["family"].unique())
    with second:
        family = st.selectbox(
            "Property family",
            options=["All families", *families],
            key="family_filter",
        )
    if family != "All families":
        filtered = filtered[filtered["family"].eq(family)]
    return filtered.reset_index(drop=True)


def _skin_results_frame(prediction) -> pd.DataFrame:
    direct = prediction.reference_2023.reference_2021.skin_permeability
    prior = prediction.reference_2023.reference_2021.reference_2017.properties
    comparison = predict_skin_permeability_ppm_from_properties(prior)
    kp_cm_s = np.power(10.0, direct)
    return pd.DataFrame(
        {
            "name": prediction.names,
            "direct_log_Kp_cm_s": direct,
            "direct_Kp_cm_s": kp_cm_s,
            "partition_route_log_Kp_cm_s": comparison,
            "direct_minus_partition_log_units": direct - comparison,
            "t1_extrapolation": prediction.extrapolated_first_dimension,
        }
    )


def _skin_permeability_view(analysis, grid) -> None:
    prediction = analysis["prediction"]
    skin = _skin_results_frame(prediction)
    st.markdown("### Human-skin permeability coefficient")
    st.info(
        "Primary route: log Kp = −5.35 + 0.58·u1 − 3.51·u2, with Kp in cm/s."
    )
    metrics = st.columns(4)
    metrics[0].metric("Direct model", "Equation 7")
    metrics[1].metric("Training chemicals", "79")
    metrics[2].metric("Model-fit R²", "0.90")
    metrics[3].metric("Model-fit RMSE", "0.23 log")
    st.dataframe(skin, hide_index=True, width="stretch")
    st.plotly_chart(
        skin_route_comparison_figure(
            list(prediction.names),
            skin["direct_log_Kp_cm_s"].to_numpy(float),
            skin["partition_route_log_Kp_cm_s"].to_numpy(float),
        ),
        width="stretch",
        config=PLOT_CONFIG,
    )
    st.plotly_chart(
        skin_difference_figure(
            list(prediction.names),
            skin["direct_log_Kp_cm_s"].to_numpy(float),
            skin["partition_route_log_Kp_cm_s"].to_numpy(float),
        ),
        width="stretch",
        config=PLOT_CONFIG,
    )
    st.plotly_chart(
        property_contour_figure(
            grid,
            "log_kp_skin",
            analysis["analytes"],
            analysis["estimator"],
        ),
        width="stretch",
        config=PLOT_CONFIG,
    )
    st.warning(
        "The direct model was fitted mainly against model-derived Kp. "
        "The two routes are alternatives and are never averaged."
    )
    st.download_button(
        "Download skin-permeability results",
        data=dataframe_csv(skin),
        file_name="gcxgc_skin_permeability.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )


def _biological_system_view(analysis, grid) -> None:
    prediction = analysis["prediction"]
    prior = prediction.reference_2023.reference_2021.reference_2017.properties
    names = list(prediction.names)
    direct = predict_biological_systems(prior, DIRECT_2017)
    comparison = predict_biological_systems(prior, PROTEIN_2P_LFER)
    st.markdown("### Biological-system distribution")
    st.info(
        "These are equilibrium partition-capacity estimates, not measured "
        "organ concentrations, dose, metabolism or active transport."
    )
    route = st.radio(
        "Model route shown",
        options=[DIRECT_2017, PROTEIN_2P_LFER],
        format_func=lambda value: ROUTE_LABELS[value],
        horizontal=True,
        key="biological_route",
    )
    selected = direct if route == DIRECT_2017 else comparison
    st.plotly_chart(
        distribution_heatmap(names, selected),
        width="stretch",
        config=PLOT_CONFIG,
    )
    selected_name = st.selectbox(
        "Analyte explained below",
        options=names,
        key="biological_analyte",
    )
    index = names.index(selected_name)
    st.plotly_chart(
        phase_contribution_figure(selected, index, selected_name),
        width="stretch",
        config=PLOT_CONFIG,
    )
    with st.expander("Compare the two independent biological routes"):
        st.plotly_chart(
            route_comparison_figure(
                direct,
                comparison,
                index,
                selected_name,
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
        st.warning("The two routes are alternatives and must not be averaged.")
    system_key = st.selectbox(
        "Biological system mapped on GC×GC space",
        options=list(SYSTEM_KEYS),
        format_func=lambda value: SYSTEM_LABELS[value],
        key="biological_contour",
    )
    st.plotly_chart(
        biological_contour_figure(
            grid.through_2017(),
            route,
            system_key,
            analysis["analytes"],
            analysis["estimator"].reference_2023.reference_2021.reference_2017,
        ),
        width="stretch",
        config=PLOT_CONFIG,
    )
    export = pd.DataFrame(
        biological_records(names, direct)
        + biological_records(names, comparison)
    )
    st.download_button(
        "Download biological predictions",
        data=dataframe_csv(export),
        file_name="gcxgc_biological_system_predictions.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )


def _air_blood_results_frame(prediction, species: str) -> pd.DataFrame:
    direct = prediction.reference_2023.air_blood_partition
    comparison = predict_air_blood_pm_from_properties(
        prediction.reference_2023.reference_2021.properties,
        species=species,
    )
    return pd.DataFrame(
        {
            "name": prediction.names,
            "direct_log_Kab": direct,
            "direct_Kab_blood_over_air": np.power(10.0, direct),
            f"partition_model_log_Kab_{species}": comparison,
            f"partition_model_Kab_{species}": np.power(10.0, comparison),
            "direct_minus_partition_log_units": direct - comparison,
            "t1_extrapolation": prediction.extrapolated_first_dimension,
        }
    )


def _air_blood_view(analysis, grid) -> None:
    prediction = analysis["prediction"]
    st.markdown("### Air–blood equilibrium partition coefficient")
    st.markdown(
        """
        <div class="air-definition">
          <strong>Direction: Kab = Cblood / Cair</strong>
          The dashboard reports log10(Kab). Kab itself is dimensionless.
          The blue direct result is the new 39th core property.
        </div>
        """,
        unsafe_allow_html=True,
    )
    metrics = st.columns(4)
    metrics[0].metric("Direct model", "Equation 4")
    metrics[1].metric("Training chemicals", "79")
    metrics[2].metric("Model-fit R²", "0.970")
    metrics[3].metric("Independent RMSE", "0.47 log")

    species = st.selectbox(
        "Species used only for the partition-model comparison",
        options=list(AIR_BLOOD_SPECIES_OFFSETS),
        format_func=str.title,
        key="air_blood_species",
        help=(
            "The direct GC×GC result is mixed-mammal and does not change. "
            "This selector changes only equation 6."
        ),
    )
    air = _air_blood_results_frame(prediction, species)
    st.dataframe(
        air,
        hide_index=True,
        width="stretch",
        column_config={
            "direct_log_Kab": st.column_config.NumberColumn(
                "Direct log10(Kab)",
                format="%.4f",
            ),
            "direct_Kab_blood_over_air": st.column_config.NumberColumn(
                "Direct Kab = Cblood/Cair",
                format="%.3e",
            ),
            "direct_minus_partition_log_units": (
                st.column_config.NumberColumn(
                    "Direct − comparison (log units)",
                    format="%+.4f",
                )
            ),
        },
    )
    comparison_key = f"partition_model_log_Kab_{species}"
    st.plotly_chart(
        air_blood_route_comparison_figure(
            list(prediction.names),
            air["direct_log_Kab"].to_numpy(float),
            air[comparison_key].to_numpy(float),
            species.title(),
        ),
        width="stretch",
        config=PLOT_CONFIG,
    )
    st.plotly_chart(
        air_blood_difference_figure(
            list(prediction.names),
            air["direct_log_Kab"].to_numpy(float),
            air[comparison_key].to_numpy(float),
        ),
        width="stretch",
        config=PLOT_CONFIG,
    )
    st.warning(
        "The orange partition-model route is chained: GC×GC first estimates "
        "log Kow and log Kaw, then equation 6 estimates log Kab. It is a "
        "sensitivity comparison, not a second measurement. Never average the "
        "two routes."
    )
    st.markdown("### Air–blood contour over GC×GC space")
    st.plotly_chart(
        property_contour_figure(
            grid,
            "log_k_air_blood",
            analysis["analytes"],
            analysis["estimator"],
        ),
        width="stretch",
        config=PLOT_CONFIG,
    )
    st.caption(
        "Red points are analyzed peaks. Grey shading marks first-dimension "
        "retention-time extrapolation."
    )
    st.markdown("### Scientific interpretation")
    st.warning(
        "Validated direct-model scope: neutral, non-polar chemicals. Ionic, "
        "substantially polar and strongly hydrogen-bonding chemicals are "
        "outside the demonstrated domain."
    )
    st.warning(
        "The direct training target combines 21 experimental values and 58 "
        "Abraham-model estimates, with available mammalian experiments "
        "averaged. It is not specifically a human model."
    )
    st.warning(
        "Kab describes equilibrium partitioning only. It does not provide "
        "absorbed dose, exposure time, metabolism, toxicity or clinical risk."
    )
    st.info(
        "Provenance note: the exact cross-validation R² values in SI Table S7 "
        "(0.927–0.961) do not match the main text's stated 0.962–0.980 range."
    )
    first, second = st.columns(2)
    with first:
        st.download_button(
            "Download air–blood results",
            data=dataframe_csv(air),
            file_name="gcxgc_air_blood_partitioning.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    with second:
        st.download_button(
            "Download air–blood metadata",
            data=json.dumps(
                air_blood_model_metadata(),
                indent=2,
            ).encode("utf-8"),
            file_name="gcxgc_air_blood_metadata.json",
            mime="application/json",
            icon=":material/download:",
            width="stretch",
        )



def _sit_endpoint_results_frame(prediction, endpoint_index: int) -> pd.DataFrame:
    definition = SIT_PROPERTY_DEFINITIONS[endpoint_index]
    values = prediction.sit_endpoints[:, endpoint_index]
    result = pd.DataFrame(
        {
            "name": prediction.names,
            "modeled_log_value": values,
            "t1_extrapolation": prediction.extrapolated_first_dimension,
        }
    )
    if definition.key != "log_draize_ratio":
        result["back_transformed_threshold"] = inverse_threshold_values(
            definition.key,
            values,
        )
    return result


def _sit_endpoint_view(analysis, grid) -> None:
    prediction = analysis["prediction"]
    analytes = analysis["analytes"]
    metadata = sit_model_metadata()
    st.markdown("### Sensory, respiratory and neuroactivity endpoints")
    st.markdown(
        """
        <div class="sensory-definition">
          <strong>Nine endpoints—not one universal toxicity score</strong>
          Human EIT, NPT and ODT are shown separately from the rabbit Draize
          assay and the rat, mouse and tadpole endpoints. For inverse
          thresholds, a higher log value means a lower modeled threshold.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning(
        "Do not compare unlike endpoints as if they shared one biological "
        "scale. Use the selected-endpoint ranking to compare analytes within "
        "one endpoint."
    )

    labels = [definition.paper_label for definition in SIT_PROPERTY_DEFINITIONS]
    selected_label = st.selectbox(
        "Endpoint to inspect",
        options=labels,
        key="sit_endpoint_selector",
    )
    endpoint_index = labels.index(selected_label)
    definition = SIT_PROPERTY_DEFINITIONS[endpoint_index]
    endpoint_metadata = metadata["primary_direct_route"]["endpoints"][
        endpoint_index
    ]
    metrics = st.columns(4)
    metrics[0].metric("Calibration chemicals", "79")
    metrics[1].metric(
        "Calibration R²",
        f"{endpoint_metadata['calibration_r_squared']:.3f}",
    )
    metrics[2].metric(
        "Calibration RMSE",
        f"{endpoint_metadata['calibration_rmse']:.3f}",
    )
    metrics[3].metric(
        "External RMSE vs ASM",
        f"{endpoint_metadata['external_validation_rmse_vs_asm']:.3f}",
    )

    endpoint_table = _sit_endpoint_results_frame(prediction, endpoint_index)
    st.dataframe(
        endpoint_table,
        hide_index=True,
        width="stretch",
        column_config={
            "modeled_log_value": st.column_config.NumberColumn(
                definition.paper_label,
                format="%.4f",
            ),
            "back_transformed_threshold": st.column_config.NumberColumn(
                f"Back-transformed ({definition.unit})",
                format="%.3e",
            ),
        },
    )
    if definition.key == "log_draize_ratio":
        st.warning(
            "No native-scale Draize conversion is shown because the paper "
            "and SI alternate between D/P0 and P0/DES notation."
        )
    elif definition.key == "log_inverse_c_tadpole":
        st.warning(
            "The main paper gives mol/L for C; SI Table T2 gives volume %. "
            "The dashboard follows the main regression table and preserves "
            "this source discrepancy."
        )

    left, right = st.columns([1.25, 1])
    with left:
        st.plotly_chart(
            sit_heatmap_figure(
                list(prediction.names),
                prediction.sit_endpoints,
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
        st.caption(
            "Colours are standardized within each endpoint; hover shows the "
            "raw modeled log value. Cross-endpoint biological comparisons "
            "are not valid."
        )
    with right:
        st.plotly_chart(
            sit_selected_endpoint_figure(
                list(prediction.names),
                prediction.sit_endpoints[:, endpoint_index],
                definition.paper_label,
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )

    st.markdown("### Selected endpoint over GC×GC retention space")
    st.plotly_chart(
        property_contour_figure(
            grid,
            definition.key,
            analytes,
            analysis["estimator"],
        ),
        width="stretch",
        config=PLOT_CONFIG,
    )
    st.caption(f"{definition.quantity.capitalize()}; {definition.unit}.")
    if definition.interpretation:
        st.info(definition.interpretation)

    st.markdown("### Scientific scope")
    for statement in metadata["applicability_domain"]:
        st.warning(statement)
    with st.expander("Documented source inconsistencies"):
        for statement in metadata["scientific_cautions"][3:]:
            st.warning(statement)

    full_results = pd.DataFrame(prediction.sit_endpoints, columns=SIT_PROPERTY_KEYS)
    full_results.insert(0, "name", prediction.names)
    first, second = st.columns(2)
    with first:
        st.download_button(
            "Download all nine endpoint results",
            data=dataframe_csv(full_results),
            file_name="gcxgc_sensory_endpoints.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    with second:
        st.download_button(
            "Download endpoint metadata",
            data=json.dumps(metadata, indent=2).encode("utf-8"),
            file_name="gcxgc_sensory_endpoint_metadata.json",
            mime="application/json",
            icon=":material/download:",
            width="stretch",
        )


def _page_header(
    eyebrow: str,
    title: str,
    description: str,
    kicker: str,
) -> None:
    st.markdown(
        f"""
        <section class="workbench-page-header">
          <div>
            <div class="eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{description}</p>
            <div class="story-ribbon" aria-label="Scientific workflow">
              <span>Sampling</span>
              <span>Analytics</span>
              <span>Modeling</span>
              <span>Effects</span>
            </div>
          </div>
          <span class="workbench-kicker">{kicker}</span>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _air_tissue_research_view(analysis, grid) -> None:
    """Show the three audited but not externally validated tissue models."""

    prediction = analysis["prediction"]
    values = predict_air_tissue_from_coordinates(
        prediction.orthogonal_coordinates
    )
    st.markdown(
        """
        <div class="research-model-banner">
          <strong>Research models · experimental validation pending</strong>
          These three GC×GC equations were calibrated to Abraham-model
          predictions for 79 chemicals. They are useful screening estimates,
          but they are not yet independently validated tissue measurements.
        </div>
        """,
        unsafe_allow_html=True,
    )

    cards = st.columns(3)
    for card, definition in zip(
        cards,
        AIR_TISSUE_DEFINITIONS,
        strict=True,
    ):
        with card:
            st.markdown(
                f"""
                <div class="research-endpoint-card">
                  <span>{definition.paper_label}</span>
                  <strong>{definition.short_label}</strong>
                  <p>{definition.endpoint_definition}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    labels = [definition.short_label for definition in AIR_TISSUE_DEFINITIONS]
    selected_label = st.pills(
        "Choose a tissue endpoint",
        options=labels,
        default=labels[0],
        key="air_tissue_endpoint",
    )
    selected_index = labels.index(selected_label)
    definition = AIR_TISSUE_DEFINITIONS[selected_index]
    selected_values = values[:, selected_index]

    metrics = st.columns(4)
    metrics[0].metric("Training targets", definition.sample_size)
    metrics[1].metric("Internal model R²", f"{definition.r_squared:.3f}")
    metrics[2].metric("Internal RMSE", f"{definition.rmse:.3f} log")
    anchor_label = (
        str(definition.experimental_anchor_n)
        if definition.experimental_anchor_n
        else "None exact"
    )
    metrics[3].metric("Direct-data overlaps", anchor_label)

    st.code(definition.equation)
    st.caption(
        "The equation uses the same instrument-calibrated u1 and u2 "
        "coordinates as the existing GC×GC suite."
    )

    contour_tab, ranking_tab, values_tab, evidence_tab = st.tabs(
        [
            "Contour map",
            "Analyte ranking",
            "Values & download",
            "Evidence & limitations",
        ]
    )
    with contour_tab:
        st.plotly_chart(
            air_tissue_contour_figure(
                grid,
                analysis["estimator"],
                analysis["analytes"],
                definition,
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
        st.warning(AIR_TISSUE_EVIDENCE_STATUS)
    with ranking_tab:
        st.plotly_chart(
            air_tissue_rank_figure(
                prediction.names,
                selected_values,
                definition,
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
        st.caption(
            "Compare analytes only within this selected endpoint. A higher "
            "log value means a larger modeled tissue/air concentration ratio."
        )
    with values_tab:
        table = pd.DataFrame(
            {
                "name": prediction.names,
                definition.key: selected_values,
                "linear_tissue_air_ratio": np.power(10.0, selected_values),
                "t1_extrapolation": prediction.extrapolated_first_dimension,
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
        all_values = pd.DataFrame({"name": prediction.names})
        for index, endpoint in enumerate(AIR_TISSUE_DEFINITIONS):
            all_values[endpoint.key] = values[:, index]
            all_values[f"{endpoint.key}_linear"] = np.power(
                10.0,
                values[:, index],
            )
        first, second = st.columns(2)
        with first:
            st.download_button(
                "Download all three tissue estimates",
                data=dataframe_csv(all_values),
                file_name="gcxgc_air_tissue_research.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        with second:
            st.download_button(
                "Download tissue-model metadata",
                data=json.dumps(air_tissue_metadata(), indent=2).encode("utf-8"),
                file_name="gcxgc_air_tissue_research_metadata.json",
                mime="application/json",
                icon=":material/download:",
                width="stretch",
            )
    with evidence_tab:
        st.markdown("#### Exact endpoint")
        st.write(definition.endpoint_definition)
        evidence_rows = pd.DataFrame(
            [
                {
                    "Evidence item": "Teacher model",
                    "Value": definition.source_model,
                },
                {
                    "Evidence item": "Teacher-model SD",
                    "Value": f"{definition.source_model_sd:.3f} log units",
                },
                {
                    "Evidence item": "GC×GC calibration basis",
                    "Value": definition.calibration_basis,
                },
                {
                    "Evidence item": "Evidence status",
                    "Value": definition.evidence_level,
                },
                {
                    "Evidence item": "Temperature",
                    "Value": "Not harmonized in the Phase 1 audit",
                },
            ]
        )
        st.dataframe(evidence_rows, hide_index=True, width="stretch")
        for caution in air_tissue_metadata()["scientific_cautions"]:
            st.warning(caution)



def fish_kinetics_page() -> None:
    _page_header(
        "Bioconcentration kinetics",
        "Fish kinetics",
        (
            "Combine the current GC×GC analytes with fish mass to explore "
            "depuration rate, half-life, coordinate conversion and validation evidence."
        ),
        "Nabi Ph.D. thesis (2014)",
    )
    analysis = st.session_state.get(SESSION_KEY)
    if analysis is None:
        st.markdown(
            """
            <div class="empty-workbench">
              <h3>No completed chemical analysis yet</h3>
              <p>Fish kinetics reuses the calibrated u1/u2 coordinates from a
              completed analysis. Run the built-in demonstration first.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.page_link(
            ANALYSIS_PAGE,
            label="Run the built-in GCxGC demonstration",
            icon=":material/biotech:",
            width="stretch",
        )
        return
    render_fish_kinetics_page(analysis, session_key=SESSION_KEY)


def _quality_workspace(analysis, estimator, analytes, calibration, grid) -> None:
    if analysis.get("cuticle_study"):
        st.info(
            "Only the two cuticle properties use the study fit. The diagnostics below "
            "describe the original Program A calibration for the remaining properties."
        )
        with st.expander("Cuticle study calibration and model details"):
            st.json(cuticle_metadata(analysis), expanded=2)
    quality_view = st.pills(
        "Quality workspace",
        options=[
            "Calibration diagnostics",
            "Environmental behaviour",
            "Warnings & evidence",
        ],
        default="Calibration diagnostics",
        key="quality_workspace",
    )
    if quality_view == "Calibration diagnostics":
        st.plotly_chart(
            diagnostic_figure(
                estimator.reference_2023.reference_2021.reference_2017,
                analytes,
                calibration,
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
        alpha = estimator.calibration
        st.dataframe(
            pd.DataFrame(
                {
                    "Calibration parameter": [
                        "alpha_1",
                        "alpha_2",
                        "alpha_3",
                        "beta_orth",
                    ],
                    "Value": [
                        alpha.alpha_1,
                        alpha.alpha_2,
                        alpha.alpha_3,
                        alpha.beta_so,
                    ],
                    "Role": [
                        "Equation-6 slope",
                        "Equation-6 intercept",
                        "Equation-7 effective hold-up time (s)",
                        "Fixed orthogonalization coefficient",
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )

        diagnostics = analysis.get("calibration_diagnostics", {})
        fit_statistics = diagnostics.get("fit_statistics", {})
        if fit_statistics:
            st.markdown("#### Fit to calibration-chemical reference values")
            fit_columns = st.columns(4)
            fit_columns[0].metric(
                "u1 RMSE",
                f"{fit_statistics['rmse_u1']:.4f}",
            )
            fit_columns[1].metric(
                "u1 R²",
                f"{fit_statistics['r_squared_u1']:.4f}",
            )
            fit_columns[2].metric(
                "u2 RMSE",
                f"{fit_statistics['rmse_u2']:.4f}",
            )
            fit_columns[3].metric(
                "u2 R²",
                f"{fit_statistics['r_squared_u2']:.4f}",
            )

            published_ranges = diagnostics["published_program_ranges"]
            comparison_rows = []
            for key, label in (
                ("rmse_u1", "u1 RMSE"),
                ("r_squared_u1", "u1 R²"),
                ("rmse_u2", "u2 RMSE"),
                ("r_squared_u2", "u2 R²"),
            ):
                bounds = published_ranges[key]
                comparison_rows.append(
                    {
                        "Diagnostic": label,
                        "Current fit": fit_statistics[key],
                        "Published Programs A-C": (
                            f"{bounds['minimum']:.3f} to "
                            f"{bounds['maximum']:.3f}"
                        ),
                    }
                )
            st.dataframe(
                pd.DataFrame(comparison_rows),
                hide_index=True,
                width="stretch",
            )
            st.caption(diagnostics["interpretation"])

            coverage = diagnostics["coverage"]
            size = diagnostics["calibration_size"]
            st.markdown("#### Calibration coverage")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Item": "n-Alkane standards",
                            "Value": size["n_alkanes"],
                        },
                        {
                            "Item": "Calibration chemicals",
                            "Value": size["n_calibration_chemicals"],
                        },
                        {
                            "Item": "Analytes outside alkane t1 range",
                            "Value": coverage["analytes_outside_alkane_t1"],
                        },
                        {
                            "Item": "Analytes outside calibration t1 range",
                            "Value": coverage[
                                "analytes_outside_calibration_t1"
                            ],
                        },
                        {
                            "Item": "Analytes outside calibration t2 range",
                            "Value": coverage[
                                "analytes_outside_calibration_t2"
                            ],
                        },
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
    elif quality_view == "Environmental behaviour":
        region = st.selectbox(
            "Environmental-behaviour region",
            options=list(BEHAVIOR_REGIONS),
            format_func=lambda value: f"{value} — {BEHAVIOR_REGIONS[value]}",
            key="behavior_region_workbench",
        )
        st.plotly_chart(
            behavior_figure(
                grid.through_2017(),
                region,
                analytes,
                estimator.reference_2023.reference_2021.reference_2017,
            ),
            width="stretch",
            config=PLOT_CONFIG,
        )
        st.caption(
            "These are retained 2014 screening classifications, not "
            "regulatory determinations."
        )
    else:
        st.info(
            "Air–blood direct model: n = 79, R² = 0.970 and independent "
            "test RMSE = 0.47 log units."
        )
        st.success(
            "Eight sensory/neuroactivity SI validation columns reproduce to "
            "floating-point precision. EIT is the documented equation exception."
        )
        st.warning(
            "The ODT main-text intercept differs from the value reproduced "
            "by all 79 SI targets; the workbench retains the audited SI-table value."
        )
        st.warning(
            "Air-to-stratum-corneum, air-to-fat and air-to-lung are separate "
            "research models calibrated to ASM targets; independent "
            "experimental validation is pending."
        )
        for warning in analysis["warnings"]:
            st.warning(warning)
        with st.expander("All sensory source notes and limitations"):
            for statement in sit_model_metadata()["scientific_cautions"]:
                st.warning(statement)
