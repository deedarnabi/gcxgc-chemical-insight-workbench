"""Data validation and grid calculations shared by the local dashboard."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from solmap_reference import PROPERTY_KEYS, PropertyEstimator2014


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

ANALYTE_ALIASES = {
    "name": ("name", "chemical", "compound", "analyte", "chemical_name"),
    "t1": (
        "t1",
        "rt1",
        "retention_time_1",
        "retentiontime1",
        "first_dimension_retention_time",
    ),
    "t2": (
        "t2",
        "rt2",
        "retention_time_2",
        "retentiontime2",
        "second_dimension_retention_time",
    ),
    "intensity": ("intensity", "abundance", "signal", "area", "peak_area"),
    "peak_status": ("peak_status", "peak status"),
}
ALKANE_ALIASES = {
    "carbon_number": (
        "carbon_number",
        "carbonnumber",
        "carbon",
        "n",
        "alkane_number",
    ),
    "t1": ANALYTE_ALIASES["t1"],
    "t2": ANALYTE_ALIASES["t2"],
}
CALIBRATION_ALIASES = {
    "t1": ANALYTE_ALIASES["t1"],
    "t2": ANALYTE_ALIASES["t2"],
    "E": ("e", "excess_molar_refraction"),
    "S": ("s", "dipolarity_polarizability"),
    "A": ("a", "hydrogen_bond_acidity"),
    "B": ("b", "hydrogen_bond_basicity"),
    "V": ("v", "mcv", "molecular_volume"),
    "L": ("l", "log_l16", "gas_hexadecane"),
}
INTENSITY_ALIASES = {
    "t1": ANALYTE_ALIASES["t1"],
    "t2": ANALYTE_ALIASES["t2"],
    "intensity": ANALYTE_ALIASES["intensity"],
}

BEHAVIOR_REGIONS = {
    "LRTP": "Long-range transport potential",
    "ACP": "Arctic contamination potential",
    "ABP": "Air-breathing organism bioaccumulation potential",
    "TBP": "Terrestrial bioaccumulation potential",
}


@dataclass(frozen=True)
class ValidationReport:
    """A normalized table plus plain-language problems and cautions."""

    data: pd.DataFrame
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class GridPrediction:
    """Predictions on a regular retention-time grid for contour plotting."""

    t1: FloatArray
    t2: FloatArray
    properties: FloatArray
    extrapolated_first_dimension: BoolArray


def _column_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().casefold()).strip("_")


def _canonical_columns(
    data: pd.DataFrame,
    aliases: dict[str, Iterable[str]],
) -> tuple[pd.DataFrame, list[str]]:
    alias_lookup = {
        _column_key(alias): canonical
        for canonical, choices in aliases.items()
        for alias in choices
    }
    rename: dict[object, str] = {}
    seen: set[str] = set()
    errors: list[str] = []
    for original in data.columns:
        canonical = alias_lookup.get(_column_key(original))
        if canonical is None:
            continue
        if canonical in seen:
            errors.append(
                f"More than one column appears to represent {canonical!r}."
            )
        else:
            rename[original] = canonical
            seen.add(canonical)
    return data.rename(columns=rename).copy(), errors


def read_table(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Read a CSV or Excel table from a path or uploaded file."""

    name = str(getattr(source, "name", source)).casefold()
    if hasattr(source, "seek"):
        source.seek(0)
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(source)
    if name.endswith((".csv", ".txt")):
        return pd.read_csv(source)
    raise ValueError("Please provide a CSV or Excel (.xlsx) file.")


def _numeric_report(
    data: pd.DataFrame,
    required: tuple[str, ...],
    *,
    table_label: str,
) -> tuple[pd.DataFrame, list[str]]:
    errors: list[str] = []
    missing = [column for column in required if column not in data.columns]
    if missing:
        readable = ", ".join(missing)
        return data, [f"{table_label} is missing required columns: {readable}."]
    for column in required:
        original = data[column]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid_rows = np.flatnonzero(numeric.isna().to_numpy()) + 2
        if len(invalid_rows):
            preview = ", ".join(str(value) for value in invalid_rows[:6])
            suffix = "…" if len(invalid_rows) > 6 else ""
            errors.append(
                f"{table_label}: {column!r} is missing or nonnumeric in "
                f"spreadsheet row(s) {preview}{suffix}."
            )
        data[column] = numeric
    return data, errors


def prepare_analytes(data: pd.DataFrame) -> ValidationReport:
    normalized, errors = _canonical_columns(data, ANALYTE_ALIASES)
    normalized, numeric_errors = _numeric_report(
        normalized,
        ("t1", "t2"),
        table_label="Analyte table",
    )
    errors.extend(numeric_errors)
    if "name" not in normalized.columns:
        normalized.insert(
            0,
            "name",
            [f"analyte_{index + 1}" for index in range(len(normalized))],
        )
    else:
        normalized["name"] = normalized["name"].fillna("").astype(str).str.strip()
        blank = normalized["name"].eq("")
        normalized.loc[blank, "name"] = [
            f"analyte_{index + 1}" for index in np.flatnonzero(blank) + 1
        ]
    if "intensity" in normalized.columns:
        normalized, intensity_errors = _numeric_report(
            normalized,
            ("intensity",),
            table_label="Analyte table",
        )
        errors.extend(intensity_errors)

    warnings: list[str] = []
    if normalized["name"].duplicated().any():
        warnings.append(
            "Some chemical names occur more than once. They are retained as "
            "separate chromatographic peaks."
        )
    if not errors and (
        (normalized["t1"] <= 0).any() or (normalized["t2"] <= 0).any()
    ):
        errors.append("Retention times must be greater than zero.")
    if len(normalized) == 0:
        errors.append("The analyte table contains no rows.")
    keep = ["name", "t1", "t2"]
    if "peak_status" in normalized.columns:
        keep.append("peak_status")
    if "intensity" in normalized.columns:
        keep.append("intensity")
    return ValidationReport(
        data=normalized.loc[:, [column for column in keep if column in normalized]],
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def prepare_alkanes(data: pd.DataFrame) -> ValidationReport:
    normalized, errors = _canonical_columns(data, ALKANE_ALIASES)
    normalized, numeric_errors = _numeric_report(
        normalized,
        ("carbon_number", "t1", "t2"),
        table_label="Alkane table",
    )
    errors.extend(numeric_errors)
    if len(normalized) < 2:
        errors.append("At least two alkane standards are required.")
    if not errors and normalized["t1"].duplicated().any():
        errors.append("Alkane first-dimension retention times must be distinct.")
    if not errors and (
        (normalized[["carbon_number", "t1", "t2"]] <= 0).any().any()
    ):
        errors.append("Alkane carbon numbers and retention times must be positive.")
    warnings: list[str] = []
    if not errors:
        normalized = normalized.sort_values("t1").reset_index(drop=True)
        if not normalized["carbon_number"].is_monotonic_increasing:
            warnings.append(
                "Carbon numbers do not increase with first-dimension retention "
                "time. Please check the alkane table."
            )
    return ValidationReport(
        data=normalized.loc[:, ["carbon_number", "t1", "t2"]]
        if all(
            column in normalized
            for column in ("carbon_number", "t1", "t2")
        )
        else normalized,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def prepare_calibration(data: pd.DataFrame) -> ValidationReport:
    normalized, errors = _canonical_columns(data, CALIBRATION_ALIASES)
    columns = ("t1", "t2", "E", "S", "A", "B", "V", "L")
    normalized, numeric_errors = _numeric_report(
        normalized,
        columns,
        table_label="Calibration table",
    )
    errors.extend(numeric_errors)
    if len(normalized) < 3:
        errors.append("At least three calibration chemicals are required.")
    if not errors and (normalized.loc[:, ["t1", "t2"]] <= 0).any().any():
        errors.append("Calibration retention times must be greater than zero.")
    return ValidationReport(
        data=normalized.loc[:, list(columns)]
        if all(column in normalized for column in columns)
        else normalized,
        errors=tuple(errors),
    )


def prepare_intensity(data: pd.DataFrame) -> ValidationReport:
    normalized, errors = _canonical_columns(data, INTENSITY_ALIASES)
    columns = ("t1", "t2", "intensity")
    normalized, numeric_errors = _numeric_report(
        normalized,
        columns,
        table_label="Chromatogram intensity table",
    )
    errors.extend(numeric_errors)
    if len(normalized) == 0:
        errors.append("The chromatogram intensity table contains no rows.")
    return ValidationReport(
        data=normalized.loc[:, list(columns)]
        if all(column in normalized for column in columns)
        else normalized,
        errors=tuple(errors),
    )


def example_analytes() -> pd.DataFrame:
    """Small program-A example supplied with the reference harness."""

    return pd.DataFrame(
        {
            "name": ("example_1", "example_2", "example_3"),
            "t1": (167.20, 167.92, 168.82),
            "t2": (2.90, 2.86, 2.83),
            "intensity": (12500.0, 9200.0, 15100.0),
        }
    )


def extent_for_analysis(
    estimator: PropertyEstimator2014,
    analytes: pd.DataFrame,
    calibration: pd.DataFrame | None = None,
) -> tuple[float, float, float, float]:
    x_values = [estimator.alkanes[:, 1], analytes["t1"].to_numpy(float)]
    y_values = [estimator.alkanes[:, 2], analytes["t2"].to_numpy(float)]
    if calibration is not None and {"t1", "t2"}.issubset(calibration.columns):
        x_values.append(calibration["t1"].to_numpy(float))
        y_values.append(calibration["t2"].to_numpy(float))
    all_x = np.concatenate(x_values)
    all_y = np.concatenate(y_values)
    x_min, x_max = float(np.min(all_x)), float(np.max(all_x))
    y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
    x_pad = max((x_max - x_min) * 0.04, 0.5)
    y_pad = max((y_max - y_min) * 0.07, 0.05)
    safe_y_min = max(y_min - y_pad, estimator.calibration.alpha_3 + 1e-6)
    return x_min - x_pad, x_max + x_pad, safe_y_min, y_max + y_pad


def calculate_grid(
    estimator: PropertyEstimator2014,
    extent: tuple[float, float, float, float],
    *,
    resolution: int = 75,
) -> GridPrediction:
    """Evaluate all 11 properties over a regular plotting grid."""

    if resolution < 10 or resolution > 250:
        raise ValueError("Grid resolution must be between 10 and 250.")
    x_min, x_max, y_min, y_max = map(float, extent)
    if x_min >= x_max or y_min >= y_max:
        raise ValueError("Plot extent must increase in both dimensions.")
    y_min = max(y_min, estimator.calibration.alpha_3 + 1e-6)
    t1 = np.linspace(x_min, x_max, resolution)
    t2 = np.linspace(y_min, y_max, resolution)
    mesh_t1, mesh_t2 = np.meshgrid(t1, t2)
    retention = np.column_stack([mesh_t1.ravel(), mesh_t2.ravel()])
    prediction = estimator.predict(retention)
    return GridPrediction(
        t1=t1,
        t2=t2,
        properties=prediction.properties.reshape(
            resolution, resolution, len(PROPERTY_KEYS)
        ),
        extrapolated_first_dimension=(
            prediction.extrapolated_first_dimension.reshape(
                resolution, resolution
            )
        ),
    )


def behavior_mask(grid: GridPrediction, region: str) -> BoolArray:
    """Apply the Figure 1 environmental-behavior definitions."""

    normalized = region.upper()
    if normalized not in BEHAVIOR_REGIONS:
        allowed = ", ".join(BEHAVIOR_REGIONS)
        raise ValueError(f"Unknown behavior region {region!r}; choose {allowed}")
    kaw = grid.properties[:, :, PROPERTY_KEYS.index("log_k_a_w")]
    koa = grid.properties[:, :, PROPERTY_KEYS.index("log_k_o_a")]
    kow = grid.properties[:, :, PROPERTY_KEYS.index("log_k_o_w")]
    if normalized == "LRTP":
        return (kaw > -5) & (kaw < -1)
    if normalized == "ACP":
        return (
            ((kaw > -0.5) & (kaw < 4) & (koa < 9))
            | ((kaw > -3) & (koa >= 6.5) & (koa <= 10))
        )
    if normalized == "ABP":
        return (kow > 5) & (kow < 7) & (kaw > -4) & (kaw < -1)
    return (kow > 2) & (kow < 5) & (koa > 6)


def dataframe_csv(data: pd.DataFrame) -> bytes:
    return data.to_csv(index=False, lineterminator="\n").encode("utf-8")


def template_csv(kind: str) -> bytes:
    templates = {
        "analytes": (
            "name,t1,t2,intensity\n"
            "chemical_1,167.20,2.90,12500\n"
            "chemical_2,167.92,2.86,9200\n"
        ),
        "alkanes": (
            "carbon_number,t1,t2\n"
            "9,100.0,1.20\n"
            "10,120.0,1.30\n"
        ),
        "calibration": (
            "t1,t2,E,S,A,B,V,L\n"
            "150.0,2.10,0.50,0.30,0.00,0.10,1.20,5.00\n"
            "170.0,2.50,0.70,0.40,0.00,0.20,1.40,6.00\n"
            "190.0,2.90,0.90,0.50,0.00,0.30,1.60,7.00\n"
        ),
        "intensity": (
            "t1,t2,intensity\n"
            "167.20,2.89,12100\n"
            "167.20,2.90,12500\n"
            "167.20,2.91,11900\n"
        ),
    }
    try:
        return templates[kind].encode("utf-8")
    except KeyError as error:
        raise ValueError(f"Unknown template kind {kind!r}") from error


def uploaded_bytes(data: bytes, name: str = "upload.csv") -> io.BytesIO:
    """Create a named in-memory upload for examples and tests."""

    class NamedBytesIO(io.BytesIO):
        pass

    stream = NamedBytesIO(data)
    stream.name = name
    return stream
