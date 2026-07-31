"""Load the self-contained, frozen Nabi 2014 numerical snapshot."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from importlib import resources
from io import StringIO
from typing import Any

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
REFERENCE_PROGRAMS = ("A", "B", "C")


@dataclass(frozen=True)
class FrozenProgram:
    """Reference alkane and calibration data for one published GC×GC program."""

    name: str
    alkanes: FloatArray
    calibration_analytes: FloatArray


def _resource_text(filename: str) -> str:
    resource = resources.files("solmap_reference").joinpath("_data", filename)
    return resource.read_text(encoding="utf-8")


def _load_numeric_csv(filename: str, expected_columns: int) -> FloatArray:
    text = _resource_text(filename)
    rows = list(csv.reader(StringIO(text)))
    if not rows:
        raise ValueError(f"Packaged reference file {filename!r} is empty")
    matrix = np.asarray([[float(value) for value in row] for row in rows[1:]])
    matrix = np.atleast_2d(matrix).astype(float)
    if matrix.shape[1] != expected_columns:
        raise ValueError(
            f"Packaged reference file {filename!r} has {matrix.shape[1]} "
            f"columns; expected {expected_columns}"
        )
    matrix.setflags(write=False)
    return matrix


def load_snapshot_manifest() -> dict[str, Any]:
    """Return the provenance manifest bundled with the numerical snapshot."""

    return json.loads(_resource_text("nabi2014_manifest.json"))


def load_frozen_property_coefficients() -> FloatArray:
    """Return the 11×3 equation-5 coefficient matrix."""

    return _load_numeric_csv("property_coefficients.csv", 3)


def load_frozen_program(program: str) -> FrozenProgram:
    """Load one of the self-contained reference instrument programs."""

    normalized = program.upper()
    if normalized not in REFERENCE_PROGRAMS:
        allowed = ", ".join(REFERENCE_PROGRAMS)
        raise ValueError(f"Unknown reference program {program!r}; choose {allowed}")
    return FrozenProgram(
        name=normalized,
        alkanes=_load_numeric_csv(f"program_{normalized}_alkanes.csv", 3),
        calibration_analytes=_load_numeric_csv(
            f"program_{normalized}_calibration.csv", 8
        ),
    )
