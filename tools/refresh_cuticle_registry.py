"""Refresh cuticle entries in the bundled JSON and Excel registry templates."""

from copy import copy
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import openpyxl
from openpyxl.utils import get_column_letter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from workbench.models.plant_cuticle import (
    CUTICLE_DEFINITIONS, CUTICLE_KEYS, SOURCE, STUDY_CALIBRATION,
    predict_cuticle_from_coordinates, study_estimator,
)
from workbench.property_catalog import CATEGORY_BY_KEY, category_key_for_definition
from workbench.references import REFERENCES


def registry_rows(first_no):
    demo = pd.read_csv(ROOT / "workbench/data/paper_examples_program_a.csv")
    rt = demo.loc[demo.domain_group == "Nonpolar Test Set I", ["t1", "t2"]]
    if len(rt) != 50:
        raise ValueError("Check the 50-compound study example.")
    u = study_estimator().predict(rt.to_numpy()).orthogonal_coordinates
    values = predict_cuticle_from_coordinates(u)
    for i, d in enumerate(CUTICLE_DEFINITIONS):
        category = category_key_for_definition(d)
        yield {
            "property_number": first_no + i, "key": d.key, "paper_label": d.paper_label,
            "quantity": d.quantity, "unit": d.unit, "family": d.family,
            "category_key": category, "category": CATEGORY_BY_KEY[category].label,
            "publication": SOURCE.label, "publication_year": None,
            "citation": SOURCE.full_citation, "source_url": SOURCE.url,
            "endpoint_reference_basis": "Literature and Abraham solvation model targets",
            "endpoint_reference_note": d.target_note,
            "basis_verification": "Unpublished study · coefficient and example checks",
            "instrument_calibration_basis": (
                "Calibrated u1 and u2 from a compatible program. Only the study example "
                "uses the cuticle-specific Program A parameters."
            ),
            "training_n": d.sample_size, "r_squared": d.r_squared, "rmse": d.rmse,
            "reported_evidence_label": d.evidence_level,
            "reported_calibration_label": d.target_note, "interpretation": d.interpretation,
            "coefficient_u1": d.coefficients[0], "coefficient_u2": d.coefficients[1],
            "intercept": d.coefficients[2], "equation": d.equation,
            "model_dimensionality": "u1 + u2",
            "coefficient_source": "Cuticle study eq_gcxgc.csv and fixed_model.csv, full precision",
            "validation_comparator": "", "external_validation_n": None,
            "external_validation_rmse": None, "thesis_reported_r_squared": None,
            "thesis_reported_rmse": None,
            "fit_statistic_scope": "In-sample fit to 79 mixed targets. The example checks software reproducibility.",
            "audit_domain": "50 nonpolar analytes [1] with Program A calibration from [9]",
            "audit_u1_min": float(u[:, 0].min()), "audit_u1_max": float(u[:, 0].max()),
            "audit_u2_min": float(u[:, 1].min()), "audit_u2_max": float(u[:, 1].max()),
            "audit_output_min": float(values[:, i].min()),
            "audit_output_max": float(values[:, i].max()),
            "contour_geometry_group": "", "same_geometry_property_count": 1,
        }


def write_table_row(sheet, row, data, height):
    for col, value in enumerate(data, 1):
        cell = sheet.cell(row, col)
        cell._style = copy(sheet.cell(row - 1, col)._style)
        cell.value = value
    sheet.row_dimensions[row].height = height
    table = next(iter(sheet.tables.values()))
    table.ref = f"A4:{get_column_letter(len(data))}{row}"
    if table.autoFilter:
        table.autoFilter.ref = table.ref


def save_registry_workbook(book, path):
    """Keep the live I−H formulas and their values for noncalculating readers."""
    data = BytesIO()
    book.save(data)
    sheet = book["Contour Audit"]
    output = BytesIO()
    with ZipFile(data) as src, ZipFile(output, "w") as out:
        for item in src.infolist():
            contents = src.read(item)
            if item.filename == "xl/worksheets/sheet3.xml":
                # openpyxl intentionally clears formula caches on save.
                for row in range(5, sheet.max_row + 1):
                    formula = f"<f>I{row}-H{row}</f>".encode()
                    span = sheet[f"I{row}"].value - sheet[f"H{row}"].value
                    contents, count = re.subn(
                        re.escape(formula) + rb"(?:<v></v>|<v\s*/>)",
                        formula + f"<v>{span}</v>".encode(), contents,
                    )
                    if count != 1:
                        raise ValueError(f"Check the contour span formula in J{row}.")
            out.writestr(item, contents)
    path.write_bytes(output.getvalue())


def main():
    path = ROOT / "property_registry.json"
    registry = json.loads(path.read_text(encoding="utf-8"))
    models = [r for r in registry["properties"] if r["key"] not in CUTICLE_KEYS]
    additions = list(registry_rows(len(models) + 1))
    registry["properties"] = models + additions
    registry["release"] = "1.3.1"
    registry["generated_from"]["cuticle_example_calibration"] = asdict(STUDY_CALIBRATION)
    registry["sources"] = [
        s for s in registry["sources"]
        if not s["publication"].startswith(f"[{SOURCE.number}] ")
    ]
    registry["sources"].append({
        "publication": SOURCE.label, "citation": SOURCE.full_citation, "source_url": SOURCE.url,
        "endpoint_reference_basis": additions[0]["endpoint_reference_basis"],
        "basis_note": "Cuticle study [9]. Water uses 19 literature values and 60 Abraham estimates. Air uses 16 and 63.",
    })
    summary = registry["summary"]
    rows = registry["properties"]
    summary["property_count"] = len(rows)
    summary["two_coordinate_count"] = sum(bool(r["coefficient_u2"]) for r in rows)
    summary["u1_only_count"] = len(rows) - summary["two_coordinate_count"]
    workbook = ROOT / "outputs/property_registry/PROPERTY_REGISTRY.xlsx"
    book = openpyxl.load_workbook(workbook)
    info, properties, contours, analytes, refs = book.worksheets
    info["A1"] = "GC×GC Property Registry · " + registry["release"]
    info["B5"], info["B6"] = len(rows), len(REFERENCES)
    info["B11"], info["B12"] = summary["two_coordinate_count"], registry["release"]
    info["B16"] = "Only properties 52 and 53 can use the separate cuticle-study calibration in the Program A example."
    refs["A2"] = "Primary sources for the direct properties, biological comparison and fish kinetics."
    contours["A2"] = "The 50 nonpolar Program A examples use the calibration from [9] for cuticle properties and [1] for all others."
    fields = (
        "property_number category key paper_label quantity unit publication endpoint_reference_basis "
        "endpoint_reference_note training_n r_squared rmse equation model_dimensionality basis_verification "
        "interpretation source_url validation_comparator external_validation_n external_validation_rmse "
        "fit_statistic_scope thesis_reported_r_squared thesis_reported_rmse"
    ).split()
    audit = (
        "property_number key paper_label coefficient_u1 coefficient_u2 intercept model_dimensionality "
        "audit_output_min audit_output_max span contour_geometry_group same_geometry_property_count "
        "audit_domain audit_u1_min audit_u1_max audit_u2_min audit_u2_max"
    ).split()
    for r in additions:
        row = 4 + r["property_number"]
        write_table_row(properties, row, [r[k] for k in fields], 124)
        write_table_row(contours, row, [
            f"=I{row}-H{row}" if k == "span" else r[k] for k in audit
        ], 56)
    write_table_row(refs, 4 + SOURCE.number, [
        SOURCE.label, SOURCE.full_citation, SOURCE.url, SOURCE.source_type, SOURCE.model_location,
    ], 88)
    for sheet in (properties, contours, analytes, refs):
        sheet.freeze_panes = "B5"
    save_registry_workbook(book, workbook)
    path.write_text(json.dumps(registry, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
