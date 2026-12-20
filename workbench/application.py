"""Public interface for the GC×GC Chemical Insight Workbench."""

from __future__ import annotations

from pathlib import Path


# Reuse the audited calculation and specialist-view definitions from the
# consolidated runtime module. Application-specific pages below override the
# shared defaults where necessary.
from workbench import runtime as _runtime

for _runtime_name, _runtime_value in vars(_runtime).items():
    if not _runtime_name.startswith("__"):
        globals()[_runtime_name] = _runtime_value
from workbench.public_sources import (  # noqa: E402
    SENSORY_DATASET_NOTE,
    paper_analyte_examples,
)
from workbench.references import (  # noqa: E402
    REFERENCE_BY_KEY,
    REFERENCES,
    reference_for_property,
)


PUBLIC_RELEASE = WORKBENCH_VERSION
SESSION_KEY = "completed_analysis"
for _public_style_name in ("public.css", "theme.css"):
    _public_css = STYLE_ROOT / _public_style_name
    st.markdown(
        f"<style>{_public_css.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _public_registry() -> dict[str, object]:
    return json.loads(
        (PROJECT_ROOT / "property_registry.json").read_text(
            encoding="utf-8"
        )
    )


def _registry_row(property_key: str) -> dict[str, object]:
    for row in _public_registry()["properties"]:
        if row["key"] == property_key:
            return row
    raise KeyError(f"Property registry has no entry for {property_key!r}")


@st.cache_data(show_spinner=False)
def _program_a_paper_analytes() -> pd.DataFrame:
    """Return the 50 nonpolar plus 25 polar Program A SI analytes."""

    return pd.read_csv(
        DATA_ROOT / "paper_examples_program_a.csv"
    )


@st.cache_data(show_spinner=False)
def _program_abc_paper_analytes() -> pd.DataFrame:
    """Return all named nonpolar SI analytes for Programs A, B, and C."""

    return pd.read_csv(
        DATA_ROOT / "paper_examples_program_abc.csv"
    )


def _reference_demo(program: str) -> pd.DataFrame:
    """Return named paper analytes; no synthetic peak identities are used."""

    if program == "A":
        example = _program_a_paper_analytes().copy()
        scope = st.session_state.get(
            "paper_example_scope",
            "Nonpolar Test Set I — 50 named analytes",
        )
        if str(scope).startswith("Nonpolar"):
            example = example[
                example["domain_group"].eq("Nonpolar Test Set I")
            ]
        return example[["name", "t1", "t2"]].reset_index(drop=True)
    if program in {"B", "C"}:
        example = _program_abc_paper_analytes()
        example = example[example["program"].eq(program)]
        return example[["name", "t1", "t2"]].reset_index(drop=True)
    raise ValueError(
        "The public built-in paper datasets are Programs A, B, and C."
    )

def _all_property_definitions_public():
    return list(DIRECT_DEFINITIONS)


def _source_for_definition(definition) -> dict[str, str]:
    reference = reference_for_property(
        definition.key,
        getattr(definition, "publication_year", None),
    )
    return {
        "short": reference.label,
        "citation": reference.full_citation,
        "url": reference.url,
        "source_type": reference.source_type,
        "model_location": reference.model_location,
        "note": definition.evidence_level,
    }

def _category_cards_public(grouped) -> None:
    cards = []
    for category in CATEGORIES:
        cards.append(
            f'<article class="public-question-card {category.accent}">'
            f'<span>{len(grouped[category.key])} properties</span>'
            f'<strong>{category.label}</strong>'
            f'<p>{category.question}</p>'
            "</article>"
        )
    st.markdown(
        '<div class="public-question-grid">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


def home_page() -> None:
    definitions = _all_property_definitions_public()
    grouped = definitions_by_category(definitions)
    st.markdown(
        f"""
        <section class="public-hero">
          <div class="public-hero-copy">
            <div class="eyebrow">Version {PUBLIC_RELEASE}</div>
            <h1>GC×GC Chemical Insight Workbench</h1>
            <p class="public-hero-lead">A source-traced platform for translating
            comprehensive two-dimensional gas-chromatography retention data
            into screening estimates of chemical properties and biological
            behaviour.</p>
            <div class="public-hero-facts">
              <div><strong>{PROPERTY_COUNT}</strong><span>property models</span></div>
              <div><strong>{len(REFERENCES)}</strong><span>primary sources</span></div>
              <div><strong>3</strong><span>published reference programs</span></div>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    primary, secondary = st.columns([0.62, 0.38], gap="large")
    with primary:
        if st.session_state.get(SESSION_KEY) is None:
            st.page_link(
                ANALYSIS_PAGE,
                label="Run a reference analysis",
                icon=":material/science:",
                width="stretch",
            )
        else:
            st.page_link(
                RESULTS_PAGE,
                label="Continue to the property explorer",
                icon=":material/explore:",
                width="stretch",
            )
    with secondary:
        st.page_link(
            EVIDENCE_PAGE,
            label="Review methods and references",
            icon=":material/menu_book:",
            width="stretch",
        )

    st.info(
        "**Plant cuticle partitioning** · In New analysis, choose **Cuticle study · "
        "Program A** to reproduce log Kcw and log Kca for 50 nonpolar analytes. "
        "For other data, use a matching reference or calibrate your instrument."
    )
    st.markdown("## What the workbench does")
    st.markdown(
        """
        <div class="public-workflow">
          <article><span>01</span><strong>Analyse retention data</strong>
          <p>Use a named paper dataset or upload analyte retention times for
          one of the three published reference programs.</p></article>
          <article><span>02</span><strong>Explore scientific properties</strong>
          <p>Move from a scientific domain to one property, its contour map,
          calculated analyte values, and model statistics.</p></article>
          <article><span>03</span><strong>Trace the evidence</strong>
          <p>See the numbered primary reference, model location, calibration
          basis, applicability limits, and downloadable outputs.</p></article>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## Explore by scientific domain")
    st.caption(
        f"Each of the {PROPERTY_COUNT} direct properties appears once. Fish kinetics remains "
        "a separate scenario because fish mass is an additional model input."
    )
    _category_cards_public(grouped)

    st.markdown(
        """
        <div class="public-home-note">
          <strong>Scope.</strong> The direct models are intended primarily for
          neutral, nonpolar chemicals within the retention and calibration
          domains documented by their sources. The workbench supports research
          screening and does not replace endpoint-specific experiments.
        </div>
        """,
        unsafe_allow_html=True,
    )


def analysis_page() -> None:
    _page_header(
        "Guided workflow",
        "New analysis",
        (
            "Use a published reference program or transfer the method to a "
            "compatible GC×GC instrument program by fitting alpha1, alpha2, "
            "and alpha3."
        ),
        "Reference or custom calibration",
    )

    mode_choice = st.radio(
        "Instrument calibration route",
        options=[
            "Published reference program",
            STUDY_LABEL,
            "Advanced: calibrate my instrument",
        ],
        horizontal=True,
        key="instrument_calibration_mode",
    )
    cuticle_study = mode_choice == STUDY_LABEL
    is_reference = cuticle_study or mode_choice == "Published reference program"
    if cuticle_study:
        st.info(
            "Reproduce the two cuticle models [9] for the 50 nonpolar Program A "
            "analytes [1]. Only log Kcw and log Kca use the study calibration. "
            "All other properties retain the original Program A calibration."
        )
    elif is_reference:
        st.info(
            "Programs A, B, and C reproduce the published calibrations in [1]. "
            "Choose the program matching the reference method."
        )
    else:
        st.info(
            "A different temperature program, flow rate, or related method "
            "setting is handled through newly measured retention times. The "
            "workbench fits alpha1, alpha2, and alpha3; the method settings "
            "themselves are recorded as metadata and are not direct equation inputs."
        )
        st.warning(
            "This transfer route assumes the same stationary-phase classes as "
            "the 2014 model: a 100% methylpolysiloxane first dimension and a "
            "50% phenyl methylpolysiloxane second dimension, or scientifically "
            "demonstrated equivalents."
        )

    program = "A"
    alkane_upload = None
    calibration_upload = None
    method_metadata: dict[str, object] = {}
    phase_confirmed = True

    with st.form("gcxgc_analysis_form"):
        if cuticle_study:
            st.markdown("### Cuticle study · 50 nonpolar analytes")
            st.caption("First dimension in minutes and second dimension in seconds. "
                       "The n-alkane ladder spans C9–C40.")
        elif is_reference:
            st.markdown("### 1 · Choose a published reference program")
            program = st.selectbox(
                "Reference program",
                options=list(PUBLIC_PROGRAMS),
                format_func=lambda value: PROGRAM_LABELS[value],
            )
        else:
            st.markdown("### 1 · Confirm the column chemistry")
            phase_confirmed = st.checkbox(
                "I confirm that the stationary-phase classes match the "
                "2014 method or have been demonstrated to be equivalent.",
                key="compatible_phase_confirmation",
            )
            first_phase, second_phase = st.columns(2)
            with first_phase:
                phase_1 = st.text_input(
                    "First-dimension stationary phase",
                    value="100% methylpolysiloxane or equivalent",
                )
            with second_phase:
                phase_2 = st.text_input(
                    "Second-dimension stationary phase",
                    value="50% phenyl methylpolysiloxane or equivalent",
                )

            st.markdown("### 2 · Describe and calibrate the instrument method")
            label_col, temperature_col, flow_col = st.columns(3)
            with label_col:
                instrument_label = st.text_input(
                    "Instrument or method label",
                    placeholder="Example: Laboratory method 1",
                )
            with temperature_col:
                temperature_program = st.text_input(
                    "Temperature program",
                    placeholder="Example: 40-300 °C at 3 °C/min",
                )
            with flow_col:
                carrier_flow = st.text_input(
                    "Carrier gas and flow",
                    placeholder="Example: He, 1.2 mL/min",
                )
            alkane_upload = st.file_uploader(
                "n-Alkane table (carbon_number, t1, t2)",
                type=["csv", "xlsx"],
                key="custom_alkane_upload",
            )
            calibration_upload = st.file_uploader(
                "Calibration chemicals (t1, t2, A, B, S, E, V, L)",
                type=["csv", "xlsx"],
                key="custom_calibration_upload",
            )
            st.caption(
                "The calibration chemicals must span the chromatographic region "
                "of interest in both dimensions. The 2014 study used 50 chemicals."
            )
            method_metadata = {
                "instrument_or_method_label": instrument_label,
                "first_dimension_stationary_phase": phase_1,
                "second_dimension_stationary_phase": phase_2,
                "temperature_program": temperature_program,
                "carrier_gas_and_flow": carrier_flow,
                "compatible_phase_confirmation": phase_confirmed,
                "parameterization": (
                    "alpha1 and alpha2 from equation 6; alpha3 from equation 7"
                ),
            }

        step_number = 2 if is_reference else 3
        if not cuticle_study:
            st.markdown(f"### {step_number} · Supply analyte retention times")
        if cuticle_study:
            use_example = True
        elif is_reference:
            source = st.radio(
                "Analyte source",
                options=[
                    "Use named paper analytes",
                    "Upload my analyte table",
                ],
                horizontal=True,
            )
            use_example = source == "Use named paper analytes"
        else:
            use_example = False
        analyte_upload = None
        if not cuticle_study:
            analyte_upload = st.file_uploader(
                "Analyte table (name, t1, t2)",
                type=["csv", "xlsx"],
                key="analyte_upload",
            )
            st.caption(
                "For cuticle screening, use resolved neutral nonpolar peaks. An optional "
                "peak_status column accepts resolved, unresolved, coeluting, polar, "
                "ionized or unknown. Excluded peaks and coincident times are flagged. "
                "Reference analyses use the upload only when Upload my analyte table is selected."
            )
        if use_example and not cuticle_study:
            st.caption(
                "The built-in dataset uses actual compound names and retention "
                "times reported for the selected program in [1]."
            )

        intensity_step = "" if cuticle_study else ("3 · " if is_reference else "4 · ")
        st.markdown(
            f"### {intensity_step}Optionally add detector intensity"
        )
        intensity_upload = st.file_uploader(
            "Full chromatogram table (t1, t2, intensity)",
            type=["csv", "xlsx"],
            key="intensity_upload",
        )
        st.caption(
            "Without an intensity table, the chromatogram is shown as a "
            "peak map of the supplied analytes."
        )
        button_label = (
            f"Calculate {PROPERTY_COUNT} properties"
            if is_reference
            else f"Fit alpha parameters and calculate {PROPERTY_COUNT} properties"
        )
        submitted = st.form_submit_button(
            button_label,
            type="primary",
            icon=":material/biotech:",
            width="stretch",
        )

    if cuticle_study:
        with st.expander("Study calibration and scope"):
            st.write(CUTICLE_SCOPE)
            st.caption(
                "The study example has its own instrument fit. For new samples, "
                "calibrate a compatible phase combination with reference solutes "
                "and bracketing n-alkanes. The computational phase screen supplies "
                "candidates for further study."
            )
    elif is_reference:
        with st.expander("Download input templates"):
            analyte_col, intensity_col = st.columns(2)
            with analyte_col:
                st.download_button(
                    "Analyte template",
                    data=template_csv("analytes"),
                    file_name="analyte_template.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with intensity_col:
                st.download_button(
                    "Chromatogram template",
                    data=template_csv("intensity"),
                    file_name="chromatogram_intensity_template.csv",
                    mime="text/csv",
                    width="stretch",
                )
    else:
        _template_panel()
        with st.expander("Download Program A formatting examples"):
            reference_alkanes, reference_calibration = _reference_frames("A")
            alkane_col, calibration_col = st.columns(2)
            with alkane_col:
                st.download_button(
                    "Program A n-alkanes",
                    data=dataframe_csv(reference_alkanes),
                    file_name="program_A_alkanes_format_example.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with calibration_col:
                st.download_button(
                    "Program A calibration chemicals",
                    data=dataframe_csv(reference_calibration),
                    file_name="program_A_calibration_format_example.csv",
                    mime="text/csv",
                    width="stretch",
                )

        with st.expander("What the three fitted parameters mean"):
            st.markdown(
                """
                - **alpha1** is the slope converting the interpolated n-alkane
                  carbon number into first-dimension log L1 at 120 °C.
                - **alpha2** is the equation-6 intercept; it may be refitted to
                  zero when it is not distinguishable from zero.
                - **alpha3** is the fitted effective second-dimension hold-up
                  time used in equation 7.
                - **beta_orth = 1.1353** remains fixed because it defines the
                  orthogonal chemical coordinates used by the property models.
                """
            )
            st.caption(
                "Changing the stationary-phase chemistry requires a broader "
                "scientific rederivation and is outside this calibration route."
            )

    if submitted:
        if not is_reference and not phase_confirmed:
            st.error(
                "Confirm compatible stationary-phase chemistry before fitting "
                "a custom instrument calibration."
            )
        else:
            _run_submitted_analysis(
                mode=(
                    "Published demonstration"
                    if is_reference
                    else "Custom instrument calibration"
                ),
                program=program,
                use_example=use_example,
                analyte_upload=analyte_upload,
                alkane_upload=alkane_upload,
                calibration_upload=calibration_upload,
                intensity_upload=intensity_upload,
                method_metadata=method_metadata,
                cuticle_study=cuticle_study,
            )

    analysis = st.session_state.get(SESSION_KEY)
    if analysis is not None:
        if analysis["mode"] == "Custom instrument calibration":
            diagnostics = analysis.get("calibration_diagnostics", {})
            parameters = diagnostics.get("fitted_parameters", {})
            if parameters:
                st.markdown("### Custom calibration fitted")
                metric_columns = st.columns(4)
                metric_columns[0].metric(
                    "alpha1",
                    f"{parameters['alpha_1']:.5f}",
                )
                metric_columns[1].metric(
                    "alpha2",
                    f"{parameters['alpha_2']:.5f}",
                )
                metric_columns[2].metric(
                    "alpha3",
                    f"{parameters['alpha_3_s']:.5f} s",
                )
                metric_columns[3].metric(
                    "Calibration chemicals",
                    diagnostics["calibration_size"][
                        "n_calibration_chemicals"
                    ],
                )
        completed_label = STUDY_LABEL if analysis.get("cuticle_study") else analysis["calibration_label"]
        st.success(f"Last completed analysis · {completed_label}")
        st.page_link(
            RESULTS_PAGE,
            label="Open the property explorer",
            icon=":material/explore:",
            width="stretch",
        )

def _property_explorer_public(
    analysis,
    estimator,
    analytes,
    wide_results,
    long_results,
    grid,
) -> None:
    definitions = _all_property_definitions_public()
    grouped = definitions_by_category(definitions)

    st.markdown("## 1. Choose a scientific question")
    category_key = st.pills(
        "Scientific question",
        options=[category.key for category in CATEGORIES],
        default="biological" if analysis.get("cuticle_study") else CATEGORIES[0].key,
        format_func=lambda key: (
            f"{CATEGORY_BY_KEY[key].short_label} · {len(grouped[key])}"
        ),
        key="scientific_category",
        width="stretch",
    )
    if not category_key:
        st.info("Select a category to explore its properties.")
        return
    category = CATEGORY_BY_KEY[category_key]
    st.markdown(
        (
            '<div class="public-question-banner">'
            f"<strong>{category.question}</strong>"
            f"<span>{category.description}</span></div>"
        ),
        unsafe_allow_html=True,
    )

    st.markdown("## 2. Choose a property")
    search_col, select_col = st.columns([0.34, 0.66], gap="large")
    with search_col:
        search = st.text_input(
            "Search this category",
            placeholder="cuticle, water, blood, diffusion…",
            key="property_search",
        )
    available = search_definitions(grouped[category_key], search)
    if not available:
        st.warning("No properties match this search. Try a broader term.")
        return
    with select_col:
        default_index = next(
            (
                index
                for index, definition in enumerate(available)
                if (category_key == "effects" and definition.key == "log_inverse_vol_mouse")
                or (analysis.get("cuticle_study") and definition.key == CUTICLE_KEYS[0])
            ),
            0,
        )
        selected = st.selectbox(
            "Property",
            options=available,
            index=default_index,
            format_func=lambda definition: (
                f"{definition.paper_label} — {definition.quantity}"
            ),
            key="property_selector",
        )

    source = _source_for_definition(selected)
    registry = _registry_row(selected.key)
    is_cuticle = selected.key in CUTICLE_KEYS
    if is_cuticle:
        _cuticle_calibration_note(analysis, wide_results)
    st.markdown(
        (
            '<div class="public-property-heading">'
            f"<div><span>Selected property</span><strong>{selected.paper_label}</strong>"
            f"<p>{selected.quantity}</p></div>"
            f"<div><span>Primary source</span><strong>{source['short']}</strong>"
            f"<p>{registry['basis_verification']}</p></div></div>"
        ),
        unsafe_allow_html=True,
    )

    details, visual = st.columns([0.29, 0.71], gap="large")
    with details:
        st.markdown("### Property guide")
        st.markdown(
            (
                '<div class="public-property-card">'
                f"<span>Reported quantity</span><strong>{selected.paper_label}</strong>"
                f"<p>{selected.quantity}</p>"
                f"<span>Unit</span><strong>{selected.unit}</strong>"
                f"<span>Model family</span><strong>{selected.family}</strong>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        if selected.interpretation:
            st.warning(selected.interpretation)
    with visual:
        st.markdown("### 3. Explore the GC×GC property map")
        st.markdown(
            (
                '<div class="public-contour-meta">'
                f"<div><span>Implemented equation</span><strong>{registry['equation']}</strong></div>"
                f"<div><span>Coordinate use</span><strong>{registry['model_dimensionality']}</strong></div>"
                f"<div><span>{'Study example range' if is_cuticle else 'Paper-example range'}</span><strong>"
                f"{registry['audit_output_min']:.3f} to "
                f"{registry['audit_output_max']:.3f}</strong></div>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        if registry["model_dimensionality"] == "u1-only":
            st.info(
                "This published equation has a zero u2 coefficient. Its "
                "contours are therefore expected to have the same orientation "
                "as other u1-only properties, while the values and units differ."
            )
        if is_cuticle:
            st.plotly_chart(
                cuticle_contour_figure(grid, analysis, wide_results, selected),
                width="stretch",
                config=PLOT_CONFIG,
            )
            st.caption("Contours use full-precision coefficients. Blank margins lie outside the n-alkane ladder.")
        elif selected.key in AIR_TISSUE_KEYS:
            st.plotly_chart(
                air_tissue_contour_figure(grid, estimator, analytes, selected),
                width="stretch",
                config=PLOT_CONFIG,
            )
            st.warning(AIR_TISSUE_EVIDENCE_STATUS)
        else:
            st.plotly_chart(
                property_contour_figure(
                    grid,
                    selected.key,
                    analytes,
                    estimator,
                ),
                width="stretch",
                config=PLOT_CONFIG,
            )

    values_tab, compare_tab, model_tab = st.tabs(
        ["Analytes & paper examples", "Compare properties", "Model evidence"]
    )
    with values_tab:
        paper_examples = paper_analyte_examples(
            selected.key,
            selected.paper_label,
        )
        table_mode = "Current analysis"
        if not paper_examples.empty:
            table_mode = st.segmented_control(
                "Values to display",
                options=["Paper examples", "Current analysis"],
                default="Paper examples",
                key="value_table_mode",
                width="stretch",
            )
        if table_mode == "Paper examples":
            st.info(
                "These are five named compounds from the paper/SI analyte set. "
                "The displayed endpoint values are predictions from the current "
                "GC×GC equation, not experimental animal or human responses."
            )
            st.dataframe(
                paper_examples.style.format(
                    {
                        "First-dimension retention time": "{:.3f}",
                        "Second-dimension retention time": "{:.3f}",
                        selected.paper_label: "{:.4f}",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(SENSORY_DATASET_NOTE)
        else:
            columns = [
                column
                for column in (
                    "name",
                    "retention_time_1",
                    "retention_time_2",
                    selected.key,
                )
                if column in wide_results.columns
            ]
            values = wide_results[columns].copy()
            if is_cuticle:
                values = wide_results[columns + CUTICLE_COLUMNS].copy()
            if selected.key in values.columns:
                values = values.rename(
                    columns={selected.key: selected.paper_label}
                )
            st.dataframe(values, hide_index=True, width="stretch")
            st.download_button(
                "Download calculated values for this property",
                data=dataframe_csv(values),
                file_name=f"{selected.key}_results.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

    with compare_tab:
        comparison = st.multiselect(
            "Choose up to four properties from this category",
            options=grouped[category_key],
            default=list(CUTICLE_DEFINITIONS) if is_cuticle else grouped[category_key][:3],
            max_selections=4,
            format_func=lambda definition: definition.paper_label,
            key="property_comparison",
        )
        columns = ["name"] + [
            definition.key
            for definition in comparison
            if definition.key in wide_results.columns
        ]
        rename_map = {
            definition.key: definition.paper_label
            for definition in comparison
        }
        st.dataframe(
            wide_results[columns].rename(columns=rename_map),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Different properties can have different units. Compare patterns, "
            "not raw numerical magnitudes, unless the scales are compatible."
        )

    with model_tab:
        metrics = st.columns(3)
        metrics[0].metric("Model target n", int(registry["training_n"]))
        metrics[1].metric("R²", f"{registry['r_squared']:.3f}")
        metrics[2].metric("RMSE", f"{registry['rmse']:.3f}")
        if is_cuticle:
            st.info(selected.target_note)
            st.caption("The equation is displayed to six decimals. Downloads include the full coefficients.")
        geometry_label = registry["contour_geometry_group"] or "unique"
        model_rows = pd.DataFrame(
            [
                {"Field": "Property", "Value": selected.paper_label},
                {"Field": "Definition", "Value": selected.quantity},
                {"Field": "Unit", "Value": selected.unit},
                {
                    "Field": "Endpoint reference basis",
                    "Value": registry["endpoint_reference_basis"],
                },
                {
                    "Field": "Endpoint reference note",
                    "Value": registry["endpoint_reference_note"],
                },
                {
                    "Field": "Instrument calibration",
                    "Value": registry["instrument_calibration_basis"],
                },
                {
                    "Field": "Contour interpretation",
                    "Value": (
                        f"{registry['model_dimensionality']}; geometry group "
                        f"{geometry_label}"
                    ),
                },
                {"Field": "Primary reference", "Value": source["short"]},
                {"Field": "Source type", "Value": source["source_type"]},
                {"Field": "Model location", "Value": source["model_location"]},
                {"Field": "Full citation", "Value": source["citation"]},
            ]
        )
        st.dataframe(model_rows, hide_index=True, width="stretch")
        st.code(registry["equation"])
        if source["url"]:
            st.link_button(
                "Open the primary source",
                source["url"],
                icon=":material/open_in_new:",
            )


def _chromatogram_workspace_public(analysis, analytes) -> None:
    st.markdown("## GC×GC chromatogram")
    st.caption(
        "Inspect all named analyte peaks or add a detector-intensity table "
        "during New analysis for a continuous chromatographic background."
    )
    st.plotly_chart(
        chromatogram_figure(analytes, analysis["intensity"]),
        width="stretch",
        config=PLOT_CONFIG,
    )
    if analysis["intensity"] is None:
        st.info(
            "This is a peak-based chromatogram for the supplied analytes. "
            "Hover over a peak to inspect its name and retention coordinates."
        )

    columns = [column for column in ("name", "t1", "t2") if column in analytes]
    if columns:
        st.markdown("### Named analytes and retention coordinates")
        search = st.text_input(
            "Find an analyte",
            placeholder="Type a compound name...",
            key="chromatogram_analyte_search",
        )
        coordinates = analytes[columns].copy()
        if search.strip():
            coordinates = coordinates[
                coordinates["name"].astype(str).str.contains(
                    search.strip(),
                    case=False,
                    regex=False,
                    na=False,
                )
            ]
        coordinates = coordinates.rename(
            columns={
                "name": "Analyte",
                "t1": "First-dimension retention time",
                "t2": "Second-dimension retention time",
            }
        )
        st.caption(
            f"Showing {len(coordinates)} of {len(analytes)} named analytes."
        )
        st.dataframe(
            coordinates,
            hide_index=True,
            width="stretch",
            height=min(620, 38 * (len(coordinates) + 1)),
        )

def _cuticle_calibration_note(analysis, wide):
    label = wide["cuticle_calibration"].iloc[0]
    if analysis.get("cuticle_study"):
        st.info(
            f"**{label}** · The peaks and contours use the study calibration. "
            "Exports identify its coordinates as cuticle_u1 and cuticle_u2."
        )
    else:
        st.info(
            f"**Cuticle calibration** · {label}. To reproduce the manuscript, "
            "choose Cuticle study · Program A in New analysis."
        )
    n = int(wide[CUTICLE_KEYS[0]].isna().sum())
    if n:
        st.warning(f"Cuticle estimates withheld for {n} peak(s). See cuticle_status in the table.")
    if not analysis.get("use_example"):
        st.caption("Check peak resolution and chemical domain independently. Retention alone cannot establish either.")


def _biological_workspace_public(analysis, grid, wide_results) -> None:
    st.markdown("## Biological systems and effects")
    module = st.pills(
        "Biological module",
        options=[
            "System distribution",
            "Plant cuticle",
            "Skin permeability",
            "Air–blood",
            "Air–tissue",
            "Sensory & neuroactivity",
        ],
        default="System distribution",
        key="biological_module",
        width="stretch",
    )
    if module == "System distribution":
        st.info(
            "This composite view is limited to liver–water, blood–water, and "
            "liver–blood because those tissue compositions are explicitly "
            "implemented from the Supporting Information of [2]. Explore individual "
            "biological properties under Guided properties."
        )
        _biological_system_view(analysis, grid)
    elif module == "Plant cuticle":
        st.markdown("### Plant cuticle partitioning")
        _cuticle_calibration_note(analysis, wide_results)
        st.write(CUTICLE_SCOPE)
        st.caption("The numerator is the cuticle concentration in both ratios. "
                   "The denominator is the concentration in water (Kcw) or air (Kca).")
        rows = wide_results[["name", "retention_time_1", "retention_time_2", *CUTICLE_KEYS, *CUTICLE_COLUMNS]]
        paper_example = analysis.get("cuticle_study")
        fields = {
            "name": st.column_config.TextColumn("Peak", width="medium"),
            "retention_time_1": st.column_config.NumberColumn("t₁ (min)" if paper_example else "t₁", format="%.4f"),
            "retention_time_2": st.column_config.NumberColumn("t₂ (s)" if paper_example else "t₂", format="%.4f"),
            CUTICLE_KEYS[0]: st.column_config.NumberColumn("log Kcw", format="%.4f"),
            CUTICLE_KEYS[1]: st.column_config.NumberColumn("log Kca", format="%.4f"),
            "cuticle_u1": st.column_config.NumberColumn("u₁", format="%.4f"),
            "cuticle_u2": st.column_config.NumberColumn("u₂", format="%.4f"),
            "cuticle_status": "Peak status",
            "cuticle_calibration": "Calibration",
        }
        st.dataframe(
            rows, hide_index=True, width="stretch", column_config=fields,
            column_order=["name", *CUTICLE_KEYS, "cuticle_status", "retention_time_1",
                          "retention_time_2", "cuticle_u1", "cuticle_u2", "cuticle_calibration"],
        )
        st.download_button("Download both cuticle properties", data=dataframe_csv(rows),
                           file_name="gcxgc_plant_cuticle.csv", mime="text/csv", on_click="ignore")
        st.caption("Choose Biological in Guided properties to inspect either contour map and the model evidence [9].")
    elif module == "Skin permeability":
        _skin_permeability_view(analysis, grid)
    elif module == "Air–blood":
        _air_blood_view(analysis, grid)
    elif module == "Air–tissue":
        _air_tissue_research_view(analysis, grid)
        reference = REFERENCE_BY_KEY["khawar_thesis_2026"]
        st.info(
            "The displayed coefficients are independent full-precision refits "
            "to the 79 rounded, model-derived targets in Dataset VI of [8]. "
            "Independent experimental validation remains pending."
        )
        st.caption(f"{reference.label}: {reference.full_citation}")
    else:
        _sit_endpoint_view(analysis, grid)

def _table_quality_workspace_public(
    analysis,
    estimator,
    analytes,
    calibration,
    wide_results,
    long_results,
    grid,
) -> None:
    table_tab, quality_tab, download_tab = st.tabs(
        ["All calculated results", "Quality & applicability", "Downloads"]
    )
    with table_tab:
        st.dataframe(
            long_results[
                [
                    "name",
                    "publication",
                    "family",
                    "property",
                    "estimate",
                    "unit",
                    "evidence",
                ]
            ],
            hide_index=True,
            width="stretch",
            height=560,
        )
    with quality_tab:
        _quality_workspace(
            analysis,
            estimator,
            analytes,
            calibration,
            grid,
        )
    with download_tab:
        _core_result_downloads(analysis, wide_results, long_results)


def results_page() -> None:
    analysis = st.session_state.get(SESSION_KEY)
    _page_header(
        "Scientific property analysis",
        "Property explorer",
        (
            "Choose a scientific category and property, then inspect its map, "
            "named paper examples, calculated values and evidence."
        ),
        f"{PROPERTY_COUNT} source-traced models",
    )
    if analysis is None:
        st.info(
            "Run the built-in demonstration or upload a calibrated dataset "
            "before opening the property explorer."
        )
        st.page_link(
            ANALYSIS_PAGE,
            label="Start a guided analysis",
            icon=":material/science:",
            width="stretch",
        )
        return

    estimator = analysis["estimator"]
    prediction = analysis["prediction"]
    analytes = analysis["analytes"]
    calibration = analysis["calibration"]
    wide_results = pd.DataFrame(prediction.records())
    long_results = pd.DataFrame(prediction.long_records())
    wide_results, long_results, _ = append_air_tissue_results(
        wide_results,
        long_results,
        prediction.names,
        prediction.orthogonal_coordinates,
    )
    wide_results, long_results = append_cuticle_results(wide_results, long_results, analysis)
    analysis_label = analysis["calibration_label"]
    if analysis.get("cuticle_study"):
        analysis_label = f"{STUDY_LABEL} · Other properties use standard Program A"
    st.markdown(
        (
            '<div class="public-analysis-status">'
            f"<strong>{analysis_label}</strong>"
            f"<span>{len(analytes)} {'analyte' if len(analytes) == 1 else 'analytes'} · {PROPERTY_COUNT} properties</span></div>"
        ),
        unsafe_allow_html=True,
    )

    extent = extent_for_analysis(
        estimator.reference_2023.reference_2021.reference_2017,
        analytes,
        calibration,
    )
    if analysis["grid"] is None:
        with st.spinner("Preparing the property maps..."):
            analysis["grid"] = calculate_grid_through_sit_2022(
                estimator,
                extent,
            )
            st.session_state[SESSION_KEY] = analysis
    grid = analysis["grid"]

    task = st.pills(
        "Workspace",
        options=[
            "Guided properties",
            "Chromatogram",
            "Biological systems",
            "Tables & quality",
        ],
        default="Guided properties",
        key="primary_task",
        width="stretch",
    )
    if task == "Guided properties":
        _property_explorer_public(
            analysis,
            estimator,
            analytes,
            wide_results,
            long_results,
            grid,
        )
    elif task == "Chromatogram":
        _chromatogram_workspace_public(analysis, analytes)
    elif task == "Biological systems":
        _biological_workspace_public(analysis, grid, wide_results)
    else:
        _table_quality_workspace_public(
            analysis,
            estimator,
            analytes,
            calibration,
            wide_results,
            long_results,
            grid,
        )


def paper_validation_page() -> None:
    st.markdown("## Published sensory-model evidence")
    st.write(
        "This view separates the 79-compound GC×GC calibration from the "
        "70-analyte paper comparison. The 70-analyte comparison uses preferred "
        "Abraham-solvation-model (ASM) endpoint estimates as the comparator; "
        "it is not an experimental human or animal response dataset."
    )
    metrics = st.columns(4)
    metrics[0].metric("Endpoint models", "9")
    metrics[1].metric("Calibration compounds", "79")
    metrics[2].metric("Independent paper analytes", "70")
    metrics[3].metric("Comparator", "ASM estimates")

    endpoint_metadata = sit_model_metadata()["primary_direct_route"]["endpoints"]
    metadata_by_key = {item["key"]: item for item in endpoint_metadata}
    summary = pd.DataFrame(
        [
            {
                "Endpoint": definition.paper_label,
                "Meaning": definition.quantity,
                "Calibration n": metadata_by_key[definition.key]["calibration_n"],
                "Calibration R²": metadata_by_key[definition.key]["calibration_r_squared"],
                "Calibration RMSE": metadata_by_key[definition.key]["calibration_rmse"],
                "LOO RMSE": metadata_by_key[definition.key]["leave_one_out_rmse_si_s16"],
                "External n": metadata_by_key[definition.key]["external_validation_n"],
                "External RMSE vs ASM": metadata_by_key[definition.key]["external_validation_rmse_vs_asm"],
                "Evidence": definition.evidence_level,
            }
            for definition in SIT_PROPERTY_DEFINITIONS
        ]
    )
    st.dataframe(
        summary.style.format(
            {
                "Calibration R²": "{:.3f}",
                "Calibration RMSE": "{:.3f}",
                "LOO RMSE": "{:.3f}",
                "External RMSE vs ASM": "{:.3f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    label_by_key = {
        definition.key: definition.paper_label
        for definition in SIT_PROPERTY_DEFINITIONS
    }
    endpoint_key = st.selectbox(
        "Representative paper-analyte endpoint",
        options=list(SIT_PROPERTY_KEYS),
        format_func=lambda key: label_by_key[key],
        index=list(SIT_PROPERTY_KEYS).index("log_inverse_vol_mouse"),
        key="public_evidence_endpoint",
    )
    definition = next(
        item for item in SIT_PROPERTY_DEFINITIONS if item.key == endpoint_key
    )
    examples = paper_analyte_examples(endpoint_key, definition.paper_label)
    st.dataframe(
        examples.style.format(
            {
                "First-dimension retention time": "{:.3f}",
                "Second-dimension retention time": "{:.3f}",
                definition.paper_label: "{:.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.info(SENSORY_DATASET_NOTE)
    st.write(REFERENCE_BY_KEY["aakash_nabi_2023_sensory"].full_citation)
    st.link_button(
        "Open the sensory-model paper",
        f"https://doi.org/{AAKASH_NABI_SIT_DOI}",
        icon=":material/open_in_new:",
    )

def sources_page() -> None:
    st.markdown("## Primary references")
    st.write(
        "The workbench uses one numbered reference system. Supporting "
        "information inherits the number of its parent publication. A model's "
        "reference number is repeated in the property explorer and downloads."
    )

    cross_reference = pd.DataFrame(
        [
            {
                "Reference": "[1]",
                "Dashboard coverage": "Properties 1–11; Programs A–C; named analytes",
                "Model role": "Direct GC×GC property models and instrument coordinates",
            },
            {
                "Reference": "[2]",
                "Dashboard coverage": "Properties 12–37; biological-system composition",
                "Model role": "Direct partitioning, sampling, diffusion, uptake, and toxicity models",
            },
            {
                "Reference": "[3]",
                "Dashboard coverage": "Property 38",
                "Model role": "Human skin permeability",
            },
            {
                "Reference": "[4]",
                "Dashboard coverage": "Property 39",
                "Model role": "Blood-to-air partitioning",
            },
            {
                "Reference": "[5]",
                "Dashboard coverage": "Properties 40–48",
                "Model role": "Sensory, irritation, respiratory, and neuroactivity endpoints",
            },
            {
                "Reference": "[6]",
                "Dashboard coverage": "Biological-system comparison",
                "Model role": "Optional protein-based chained route; not an additional direct property",
            },
            {
                "Reference": "[7]",
                "Dashboard coverage": "Fish kinetics scenario",
                "Model role": "Fish depuration kinetics with fish mass as an additional input",
            },
            {
                "Reference": "[8]",
                "Dashboard coverage": "Properties 49–51",
                "Model role": "Air–skin, air–fat, and air–lung research models",
            },
            {
                "Reference": "[9]",
                "Dashboard coverage": "Properties 52–53",
                "Model role": "Plant cuticle–water and cuticle–air partitioning",
            },
        ]
    )
    st.dataframe(cross_reference, hide_index=True, width="stretch")

    st.markdown("### Full citations")
    for reference in REFERENCES:
        with st.expander(reference.label):
            st.write(reference.full_citation)
            metadata = pd.DataFrame(
                [
                    {"Field": "Source type", "Value": reference.source_type},
                    {"Field": "Model location", "Value": reference.model_location},
                ]
            )
            st.dataframe(metadata, hide_index=True, width="stretch")
            if reference.status_note:
                st.warning(reference.status_note)
            if reference.url:
                st.link_button(
                    "Open source",
                    reference.url,
                    icon=":material/open_in_new:",
                )


def method_page() -> None:
    st.markdown("## Use, evidence and limitations")
    st.warning(
        "This is a research-screening tool. It is not a regulatory decision "
        "system, clinical tool, or substitute for endpoint-specific experiments."
    )

    st.markdown("### Intended chemical domain")
    st.write(
        "The direct equations primarily target neutral, nonpolar chemicals "
        "within the retention and calibration domains documented in their "
        "primary sources."
    )
    for statement in APPLICABILITY_DOMAIN:
        st.warning(statement)

    st.markdown("### Evidence basis")
    evidence = pd.DataFrame(
        [
            {
                "Model group": "Properties 1–37",
                "Target basis": "Primarily experimental; established solvation-model values used where experimental data were unavailable",
                "Primary references": "[1], [2]",
            },
            {
                "Model group": "Skin permeability",
                "Target basis": "Model-derived values reported in the primary paper, with a limited experimental comparison",
                "Primary references": "[3]",
            },
            {
                "Model group": "Air–blood",
                "Target basis": "Mixed experimental and solvation-model values",
                "Primary references": "[4]",
            },
            {
                "Model group": "Sensory and neuroactivity",
                "Target basis": "Solvation-model endpoint estimates based on experimental endpoint datasets",
                "Primary references": "[5]",
            },
            {
                "Model group": "Air–tissue",
                "Target basis": "Model-derived targets; independent experimental validation pending",
                "Primary references": "[8]",
            },
            {
                "Model group": "Plant cuticle",
                "Target basis": "79 targets per equation. Water uses 19 literature values and 60 Abraham estimates. Air uses 16 and 63.",
                "Primary references": "[9]",
            },
            {
                "Model group": "Fish kinetics",
                "Target basis": "Experimental depuration observations; internal validation only",
                "Primary references": "[7]",
            },
        ]
    )
    st.dataframe(evidence, hide_index=True, width="stretch")

    st.markdown("### Instrument-program scope")
    st.info(
        "Programs A–C are published reference calibrations from [1]. Applying "
        "the equations to a different instrument program requires a separate, "
        "validated calibration; the public release does not treat a minimally "
        "fitted custom program as publication-ready."
    )

    st.markdown("### Public data handling")
    st.info(
        "The named demonstration analytes are cited factual examples from the "
        "source material. Source PDFs, complete supporting-information files, "
        "and raw detector archives are not redistributed with this release."
    )
    st.caption(
        "When hosted, uploaded files are processed by the hosting service for "
        "the current session. Users should not upload confidential or personal data."
    )


def evidence_hub_page() -> None:
    _page_header(
        "Scientific transparency",
        "Methods & references",
        (
            "Review model performance, primary references, target basis, "
            "applicability limits, and public-use guidance."
        ),
        f"{len(REFERENCES)} primary sources",
    )
    view = st.pills(
        "Documentation view",
        options=["Model evidence", "Primary references", "Use & limitations"],
        default="Primary references",
        key="evidence_hub",
        width="stretch",
    )
    if view == "Model evidence":
        paper_validation_page()
    elif view == "Primary references":
        sources_page()
    else:
        method_page()

HOME_PAGE = st.Page(
    home_page,
    title="Home",
    icon=":material/home:",
    default=True,
)
ANALYSIS_PAGE = st.Page(
    analysis_page,
    title="New analysis",
    icon=":material/science:",
)
RESULTS_PAGE = st.Page(
    results_page,
    title="Property explorer",
    icon=":material/explore:",
)
FISH_PAGE = st.Page(
    fish_kinetics_page,
    title="Fish kinetics",
    icon=":material/set_meal:",
)
EVIDENCE_PAGE = st.Page(
    evidence_hub_page,
    title="Methods & references",
    icon=":material/menu_book:",
)

st.sidebar.markdown(
    f"""
    <div class="public-sidebar-brand">
      <strong>GC×GC Chemical Insight Workbench</strong>
      <span>Version {PUBLIC_RELEASE}</span>
    </div>
    """,
    unsafe_allow_html=True,
)
navigation = st.navigation(
    {
        "Start": [HOME_PAGE, ANALYSIS_PAGE],
        "Explore": [RESULTS_PAGE, FISH_PAGE],
        "Documentation": [EVIDENCE_PAGE],
    },
    position="sidebar",
)
st.sidebar.markdown(
    '<div class="public-sidebar-note">Research screening · Source-traceable</div>',
    unsafe_allow_html=True,
)
navigation.run()

st.markdown(
    """
    <footer class="public-footer">
      <span>GC×GC Chemical Insight Workbench</span>
      <span>Research screening only · Cite the numbered primary sources</span>
    </footer>
    """,
    unsafe_allow_html=True,
)
