"""Command-line interface for the Nabi 2014 reference estimator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence, TextIO

import numpy as np

from .api import PropertyEstimator2014
from .metadata import model_metadata
from .snapshot import REFERENCE_PROGRAMS, load_snapshot_manifest


def _read_retention_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("Input CSV has no header")
        normalized = {name.strip().casefold(): name for name in reader.fieldnames}
        t1_key = normalized.get("retention_time_1") or normalized.get("t1")
        t2_key = normalized.get("retention_time_2") or normalized.get("t2")
        name_key = normalized.get("name")
        if t1_key is None or t2_key is None:
            raise ValueError(
                "Input CSV must contain t1/t2 or "
                "retention_time_1/retention_time_2 columns"
            )
        names: list[str] = []
        retention: list[list[float]] = []
        for index, row in enumerate(reader, start=1):
            names.append(
                row[name_key].strip()
                if name_key is not None and row[name_key].strip()
                else f"analyte_{index}"
            )
            retention.append([float(row[t1_key]), float(row[t2_key])])
    if not retention:
        raise ValueError("Input CSV contains no analytes")
    return names, np.asarray(retention, dtype=float)


def _write_records(records: list[dict[str, object]], handle: TextIO) -> None:
    writer = csv.DictWriter(handle, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="solmap2014",
        description="Verified reference implementation of Nabi et al. (2014).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    describe = subparsers.add_parser(
        "describe", help="Print model and frozen-snapshot metadata as JSON"
    )
    describe.add_argument(
        "--program",
        choices=REFERENCE_PROGRAMS,
        help="Also include the fitted calibration for a reference program",
    )

    predict = subparsers.add_parser(
        "predict", help="Estimate 11 properties from retention-time pairs"
    )
    predict.add_argument("--program", choices=REFERENCE_PROGRAMS, default="A")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument(
        "--output",
        type=Path,
        help="Output CSV; stdout is used when this option is omitted",
    )
    predict.add_argument(
        "--force",
        action="store_true",
        help="Allow replacement of an existing output file",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "describe":
            description = model_metadata()
            description["snapshot"] = load_snapshot_manifest()
            if args.program:
                description["estimator"] = (
                    PropertyEstimator2014.from_reference_program(
                        args.program
                    ).description()
                )
            json.dump(description, sys.stdout, indent=2)
            sys.stdout.write("\n")
            return 0

        names, retention = _read_retention_csv(args.input)
        prediction = PropertyEstimator2014.from_reference_program(
            args.program
        ).predict(retention, names=names)
        if args.output is None:
            _write_records(prediction.records(), sys.stdout)
        else:
            prediction.write_csv(args.output, overwrite=args.force)
        return 0
    except (FileExistsError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
