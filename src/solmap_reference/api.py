"""Public, dashboard-ready API for the verified 2014 model."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from .metadata import (
    MODEL_ID,
    MODEL_VERSION,
    PROPERTY_DEFINITIONS,
    PROPERTY_KEYS,
)
from .model import Calibration, fit_instrument_calibration, predict_from_retention_times
from .snapshot import (
    load_frozen_program,
    load_frozen_property_coefficients,
    load_snapshot_manifest,
)


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def _matrix(
    values: Iterable[Iterable[float]] | FloatArray,
    *,
    columns: int,
    label: str,
    minimum_rows: int = 1,
) -> FloatArray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1 and array.shape == (columns,):
        array = array.reshape(1, columns)
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f"{label} must have shape (n, {columns}); found {array.shape}")
    if len(array) < minimum_rows:
        raise ValueError(f"{label} must contain at least {minimum_rows} rows")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain only finite numeric values")
    return np.array(array, dtype=float, copy=True)


def _read_only_copy(array: FloatArray | BoolArray) -> FloatArray | BoolArray:
    result = np.array(array, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PropertyPrediction:
    """One prediction batch with both model coordinates and 11 properties."""

    names: tuple[str, ...]
    retention_times: FloatArray
    log_l: FloatArray
    orthogonal_coordinates: FloatArray
    properties: FloatArray
    extrapolated_first_dimension: BoolArray
    model_id: str = MODEL_ID
    model_version: str = MODEL_VERSION

    def __post_init__(self) -> None:
        count = len(self.names)
        expected = {
            "retention_times": (count, 2),
            "log_l": (count, 2),
            "orthogonal_coordinates": (count, 2),
            "properties": (count, len(PROPERTY_KEYS)),
            "extrapolated_first_dimension": (count,),
        }
        for field_name, shape in expected.items():
            value = np.asarray(getattr(self, field_name))
            if value.shape != shape:
                raise ValueError(
                    f"{field_name} has shape {value.shape}; expected {shape}"
                )
            object.__setattr__(self, field_name, _read_only_copy(value))

    def records(self) -> list[dict[str, str | float | bool]]:
        """Return JSON-ready records, one per analyte."""

        output: list[dict[str, str | float | bool]] = []
        for index, name in enumerate(self.names):
            record: dict[str, str | float | bool] = {
                "name": name,
                "retention_time_1": float(self.retention_times[index, 0]),
                "retention_time_2": float(self.retention_times[index, 1]),
                "log_l1": float(self.log_l[index, 0]),
                "log_l2": float(self.log_l[index, 1]),
                "u1": float(self.orthogonal_coordinates[index, 0]),
                "u2": float(self.orthogonal_coordinates[index, 1]),
                "extrapolated_first_dimension": bool(
                    self.extrapolated_first_dimension[index]
                ),
            }
            record.update(
                {
                    key: float(value)
                    for key, value in zip(
                        PROPERTY_KEYS, self.properties[index], strict=True
                    )
                }
            )
            output.append(record)
        return output

    def write_csv(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write predictions without silently replacing an existing file."""

        destination = Path(path)
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"{destination} already exists; pass overwrite=True to replace it"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        records = self.records()
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        return destination


@dataclass(frozen=True)
class PropertyEstimator2014:
    """Calibrated estimator implementing equations 5–7 of Nabi et al. (2014)."""

    alkanes: FloatArray
    calibration: Calibration
    property_coefficients: FloatArray
    reference_program: str | None = None

    def __post_init__(self) -> None:
        alkanes = _matrix(
            self.alkanes,
            columns=3,
            label="alkanes",
            minimum_rows=2,
        )
        coefficients = _matrix(
            self.property_coefficients,
            columns=3,
            label="property_coefficients",
            minimum_rows=len(PROPERTY_KEYS),
        )
        if coefficients.shape != (len(PROPERTY_KEYS), 3):
            raise ValueError(
                "property_coefficients must have shape "
                f"({len(PROPERTY_KEYS)}, 3); found {coefficients.shape}"
            )
        alkanes.setflags(write=False)
        coefficients.setflags(write=False)
        object.__setattr__(self, "alkanes", alkanes)
        object.__setattr__(self, "property_coefficients", coefficients)

    @classmethod
    def from_calibration_data(
        cls,
        alkanes: Iterable[Iterable[float]] | FloatArray,
        calibration_analytes: Iterable[Iterable[float]] | FloatArray,
        *,
        property_coefficients: Iterable[Iterable[float]] | FloatArray | None = None,
        beta_so: float | None = None,
    ) -> "PropertyEstimator2014":
        """Fit an instrument calibration from alkane and descriptor standards.

        ``alkanes`` columns are carbon number, first-dimension retention time,
        and second-dimension retention time. ``calibration_analytes`` columns
        are the two retention times followed by the six Abraham descriptors.
        """

        alkane_matrix = _matrix(
            alkanes, columns=3, label="alkanes", minimum_rows=2
        )
        analyte_matrix = _matrix(
            calibration_analytes,
            columns=8,
            label="calibration_analytes",
            minimum_rows=3,
        )
        if beta_so is None:
            beta_so = float(load_snapshot_manifest()["beta_so"])
        if not np.isfinite(beta_so):
            raise ValueError("beta_so must be finite")
        coefficients = (
            load_frozen_property_coefficients()
            if property_coefficients is None
            else _matrix(
                property_coefficients,
                columns=3,
                label="property_coefficients",
                minimum_rows=len(PROPERTY_KEYS),
            )
        )
        calibration = fit_instrument_calibration(
            alkane_matrix, analyte_matrix, float(beta_so)
        )
        return cls(
            alkanes=alkane_matrix,
            calibration=calibration,
            property_coefficients=coefficients,
        )

    @classmethod
    def from_reference_program(cls, program: str = "A") -> "PropertyEstimator2014":
        """Construct a self-contained estimator for published Program A, B, or C."""

        frozen = load_frozen_program(program)
        estimator = cls.from_calibration_data(
            frozen.alkanes,
            frozen.calibration_analytes,
        )
        return cls(
            alkanes=estimator.alkanes,
            calibration=estimator.calibration,
            property_coefficients=estimator.property_coefficients,
            reference_program=frozen.name,
        )

    def predict(
        self,
        retention_times: Iterable[Iterable[float]] | FloatArray,
        *,
        names: Sequence[str] | None = None,
    ) -> PropertyPrediction:
        """Estimate all 11 properties for one or more retention-time pairs."""

        retention = _matrix(
            retention_times,
            columns=2,
            label="retention_times",
        )
        if names is None:
            analyte_names = tuple(
                f"analyte_{index + 1}" for index in range(len(retention))
            )
        else:
            analyte_names = tuple(str(name) for name in names)
            if len(analyte_names) != len(retention):
                raise ValueError(
                    f"names has {len(analyte_names)} entries but retention_times "
                    f"has {len(retention)} rows"
                )
            if any(not name.strip() for name in analyte_names):
                raise ValueError("names must not contain blank values")

        log_l, orthogonal, properties = predict_from_retention_times(
            retention,
            self.alkanes,
            self.calibration,
            self.property_coefficients,
        )
        t1_min = float(np.min(self.alkanes[:, 1]))
        t1_max = float(np.max(self.alkanes[:, 1]))
        extrapolated = (retention[:, 0] < t1_min) | (retention[:, 0] > t1_max)
        return PropertyPrediction(
            names=analyte_names,
            retention_times=retention,
            log_l=log_l,
            orthogonal_coordinates=orthogonal,
            properties=properties,
            extrapolated_first_dimension=extrapolated,
        )

    def description(self) -> dict[str, object]:
        """Return JSON-ready model and calibration information."""

        return {
            "model_id": MODEL_ID,
            "model_version": MODEL_VERSION,
            "reference_program": self.reference_program,
            "calibration": {
                "alpha_1": self.calibration.alpha_1,
                "alpha_2": self.calibration.alpha_2,
                "alpha_3": self.calibration.alpha_3,
                "beta_so": self.calibration.beta_so,
            },
            "properties": [
                {
                    "key": item.key,
                    "paper_label": item.paper_label,
                    "quantity": item.quantity,
                    "unit": item.unit,
                }
                for item in PROPERTY_DEFINITIONS
            ],
        }


def estimate_reference_program(
    retention_times: Iterable[Iterable[float]] | FloatArray,
    *,
    program: str = "A",
    names: Sequence[str] | None = None,
) -> PropertyPrediction:
    """Convenience one-shot prediction using a frozen reference program."""

    return PropertyEstimator2014.from_reference_program(program).predict(
        retention_times, names=names
    )
