"""Run with python -m unittest discover -s tests -v from the package root."""

from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from solmap_reference.aakash_nabi2022_sit import PropertyEstimatorThroughSIT2022
from solmap_reference import load_frozen_program
from workbench.calculations.base import dataframe_csv, prepare_analytes
from workbench.models.air_tissue import append_air_tissue_results
from workbench.models.plant_cuticle import (
    CUTICLE_DEFINITIONS, CUTICLE_KEYS, STUDY_LABEL, append_cuticle_results,
    cuticle_context, cuticle_metadata, cuticle_peaks, predict_cuticle_from_coordinates,
)
from workbench.plots.plant_cuticle import cuticle_grid, cuticle_contour_figure
from workbench.property_catalog import category_key_for_definition
from workbench.references import REFERENCES, reference_for_property


def example(program="A", study=False, custom=False):
    df = pd.read_csv(ROOT / "workbench/data/paper_examples_program_abc.csv")
    df = df.loc[df.program == program].reset_index(drop=True)
    if custom:
        frozen = load_frozen_program(program)
        estimator = PropertyEstimatorThroughSIT2022.from_calibration_data(
            frozen.alkanes, frozen.calibration_analytes
        )
    else:
        estimator = PropertyEstimatorThroughSIT2022.from_reference_program(program)
    p = estimator.predict(df[["t1", "t2"]].to_numpy(), names=df.name)
    return dict(program=None if custom else program, use_example=not custom,
                cuticle_study=study, analytes=df, prediction=p, estimator=estimator,
                calibration_label="Custom" if custom else f"Program {program}")


class TestCuticle(unittest.TestCase):
    def test_equations_and_invalid_coordinates(self):
        ans = predict_cuticle_from_coordinates([[0, 0], [1, 0], [0, 1]])
        np.testing.assert_allclose(ans[0], [.266494283624989, .403995148996437], rtol=0, atol=1e-14)
        np.testing.assert_allclose(ans[1] - ans[0], [1.23941597166442, 1.7591992809896])
        np.testing.assert_allclose(ans[2] - ans[0], [-.974203693515348, 2.6050518339055])
        for bad in ([1], [1, 2, 3], [np.nan, 2], [1, np.inf], []):
            with self.assertRaises(ValueError):
                predict_cuticle_from_coordinates(bad)

    def test_study_scope_and_legacy_results(self):
        analysis = example(study=True)
        p = analysis["prediction"]
        x, y, _ = append_air_tissue_results(
            pd.DataFrame(p.records()), pd.DataFrame(p.long_records()), p.names, p.orthogonal_coordinates
        )
        wide, long = append_cuticle_results(x, y, analysis)
        pd.testing.assert_frame_equal(wide[x.columns], x)
        pd.testing.assert_frame_equal(long.iloc[:len(y)][y.columns], y, check_dtype=False)
        self.assertEqual(len(long), 50 * 53)
        self.assertEqual(set(wide.cuticle_calibration), {STUDY_LABEL})
        self.assertEqual(wide[list(CUTICLE_KEYS)].isna().sum().sum(), 0)
        np.testing.assert_allclose(
            wide.loc[wide.name == "naphthalene", list(CUTICLE_KEYS)].iloc[0].to_numpy(float),
            [3.39909831366679, 4.949230487831943], rtol=0, atol=1e-8,
        )
        self.assertFalse(np.allclose(wide.u1, wide.cuticle_u1))
        meta = json.loads(json.dumps(cuticle_metadata(analysis), allow_nan=False))
        self.assertEqual(meta["parameters"]["alpha_3"], .787520290012882)
        self.assertEqual(len(meta["n_alkanes_carbon_number_t1_t2"]), 32)
        for df in (wide, long):
            loaded = pd.read_csv(BytesIO(dataframe_csv(df)))
            self.assertEqual(len(loaded), len(df))
            self.assertEqual(set(loaded.cuticle_calibration.dropna()), {STUDY_LABEL})
        with self.assertRaises(ValueError):
            cuticle_context(dict(analysis, program="B"))
        with self.assertRaises(ValueError):
            cuticle_context(dict(analysis, use_example=False))

    def test_program_and_custom_contours(self):
        for params in [dict(program=x) for x in "ABC"] + [dict(custom=True), dict(study=True)]:
            with self.subTest(params=params):
                a = example(**params)
                frame = cuticle_peaks(a)
                if not a["cuticle_study"]:
                    np.testing.assert_array_equal(
                        frame[["cuticle_u1", "cuticle_u2"]].to_numpy(),
                        a["prediction"].orthogonal_coordinates,
                    )
                grid = SimpleNamespace(t1=a["analytes"].t1.to_numpy(), t2=a["analytes"].t2.to_numpy())
                z = cuticle_grid(grid, a)
                for j, d in enumerate(CUTICLE_DEFINITIONS):
                    np.testing.assert_allclose(np.diag(z[:, :, j]), frame[d.key], rtol=0, atol=1e-12)
                    fig = cuticle_contour_figure(grid, a, frame, d)
                    self.assertEqual(fig.layout.meta["calibration"], frame.cuticle_calibration.iloc[0])
                    np.testing.assert_allclose(fig.data[0].z, z[:, :, j], equal_nan=True)
                    self.assertEqual(len(fig.data[1].x), 50)

    def test_explicit_and_unverified_status(self):
        a = example(custom=True)
        df = pd.DataFrame(dict(
            t1=[77, 90, 90, 101, 125, 140, 23, 150],
            t2=[2.5] * 8,
            peak_status=["resolved", "", "", "polar", "coeluting", "unresolved", "", ""],
        ))
        a["analytes"] = prepare_analytes(df).data
        a["prediction"] = a["estimator"].predict(df[["t1", "t2"]].to_numpy())
        f = cuticle_peaks(a)
        for k in CUTICLE_KEYS:
            self.assertEqual(f[k].isna().tolist(), [False, True, True, True, True, True, True, False])
        self.assertIn("extrapolation", f.cuticle_status[6])
        self.assertIn("Confirm", f.cuticle_status[7])
        self.assertFalse(prepare_analytes(pd.DataFrame({"t1": [2]})).ok)
        grid = SimpleNamespace(t1=[23, 98, 420], t2=[2.5])
        self.assertTrue(np.isnan(cuticle_grid(grid, a)[0, [0, 2]]).all())

    def test_registry(self):
        registry = json.loads((ROOT / "property_registry.json").read_text(encoding="utf-8"))
        self.assertEqual(registry["summary"]["property_count"], 53)
        self.assertEqual(len({r["key"] for r in registry["properties"]}), 53)
        wb = openpyxl.load_workbook(ROOT / "outputs/property_registry/PROPERTY_REGISTRY.xlsx", read_only=True)
        for j, d in enumerate(CUTICLE_DEFINITIONS):
            self.assertEqual(category_key_for_definition(d), "biological")
            self.assertEqual(reference_for_property(d.key, None), REFERENCES[-1])
            row = registry["properties"][51 + j]
            self.assertEqual(row["key"], d.key)
            self.assertEqual(row["equation"], d.equation)
            self.assertEqual(row["r_squared"], d.r_squared)
            self.assertEqual(row["rmse"], d.rmse)
            for col, value in enumerate(d.coefficients, 4):
                self.assertAlmostEqual(wb["Contour Audit"].cell(56 + j, col).value, value, places=14)
            self.assertAlmostEqual(wb["Property Registry"].cell(56 + j, 11).value, d.r_squared)
            self.assertAlmostEqual(wb["Property Registry"].cell(56 + j, 12).value, d.rmse)
            self.assertEqual(wb["Property Registry"].cell(56 + j, 3).value, d.key)
            self.assertEqual(wb["Contour Audit"].cell(56 + j, 4).value, d.coefficients[0])
        self.assertEqual(wb["Source Map"]["A13"].value, REFERENCES[-1].label)
        wb.close()
        wb = openpyxl.load_workbook(
            ROOT / "outputs/property_registry/PROPERTY_REGISTRY.xlsx", read_only=True, data_only=True
        )
        for lo, hi, span in wb["Contour Audit"].iter_rows(
            min_row=5, min_col=8, max_col=10, values_only=True
        ):
            self.assertAlmostEqual(span, hi - lo)
        wb.close()


class TestInterface(unittest.TestCase):
    def test_study_route(self):
        from streamlit.testing.v1 import AppTest
        from streamlit.util import calc_hash
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        self.assertFalse(app.exception)
        # st.Page uses callable names here. AppTest.switch_page resolves files only.
        app._page_hash = calc_hash("analysis_page")
        app.run()
        app.radio[0].set_value(STUDY_LABEL).run()
        app.button[0].click().run()
        self.assertFalse(app.error)
        app._page_hash = calc_hash("results_page")
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value.key, CUTICLE_KEYS[0])
        self.assertEqual(app.dataframe[0].value.shape[0], 50)
        self.assertEqual(len(app.get("plotly_chart")), 1)
        idx = next(i for i, t in enumerate(app.selectbox[0].options) if t.startswith("log Kca "))
        app.selectbox[0].select_index(idx).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value.key, CUTICLE_KEYS[1])
        self.assertEqual(len(app.get("plotly_chart")), 1)
        app.get("button_group")[0].set_value("Biological systems").run()
        app.get("button_group")[1].set_value("Plant cuticle").run()
        self.assertFalse(app.exception)
        self.assertTrue(set(CUTICLE_KEYS).issubset(app.dataframe[0].value.columns))
        app.get("button_group")[0].set_value("Tables & quality").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 2650)
        self.assertEqual(len(app.get("download_button")), 3)
