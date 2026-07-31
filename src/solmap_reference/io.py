"""Read-only loaders for the published model's numeric reference tables."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def load_numeric_matrix(path: Path) -> FloatArray:
    """Load comma-, tab-, or whitespace-separated numeric reference data.

    The published reference tables use inconsistent separators. Comment lines
    begin with ``%``.
    """

    lines: list[str] = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        content = raw_line.split("%", maxsplit=1)[0].strip()
        if content:
            lines.append(content.replace(",", " "))

    if not lines:
        return np.empty((0, 0), dtype=float)

    matrix = np.loadtxt(StringIO("\n".join(lines)), ndmin=2)
    return np.asarray(matrix, dtype=float)


def load_experimental_properties(path: Path) -> tuple[list[str], FloatArray]:
    """Load the tab-separated table whose empty cells represent missing data."""

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        raw_header = handle.readline().rstrip("\r\n").lstrip("%").strip()
        header = (
            raw_header.split("\t")
            if "\t" in raw_header
            else raw_header.split()
        )

    matrix = np.genfromtxt(
        path,
        delimiter="\t",
        comments=None,
        skip_header=1,
        filling_values=np.nan,
        dtype=float,
        autostrip=True,
    )
    matrix = np.atleast_2d(matrix).astype(float)

    if matrix.shape[1] != len(header):
        raise ValueError(
            f"{path} has {len(header)} headers but {matrix.shape[1]} data columns"
        )

    return header, matrix
