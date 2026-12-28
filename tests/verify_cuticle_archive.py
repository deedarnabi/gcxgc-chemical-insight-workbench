"""Reproduce the two property estimates for all 50 study peaks in Program A."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from workbench.models.plant_cuticle import CUTICLE_KEYS, cuticle_peaks, study_estimator


def verify(archive: Path) -> None:
    data = pd.read_csv(ROOT / "workbench/data/paper_examples_program_abc.csv", float_precision="round_trip")
    data = data.loc[data.program == "A"].reset_index(drop=True)
    assert len(data) == 50 and data.cas_rn.is_unique
    analysis = dict(program="A", use_example=True, cuticle_study=True, analytes=data,
                    estimator=study_estimator(), calibration_label="Program A")
    peaks = cuticle_peaks(analysis)
    expected = pd.read_csv(
        archive / "06_figures_and_examples/study_equations/Program_A_peaks.csv",
        float_precision="round_trip",
    ).set_index("cas_rn")
    assert expected.index.is_unique and set(expected.index) == set(data.cas_rn)
    expected = expected.loc[data.cas_rn]
    for label in ["cuticle_u1", "cuticle_u2", *CUTICLE_KEYS]:
        actual = peaks[label].to_numpy()
        target = expected[label].to_numpy()
        np.testing.assert_allclose(actual, target, rtol=0, atol=1e-12)
        print(f"{label}  n={len(actual)}  max absolute difference={np.max(np.abs(actual - target)):.3g}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Supply the extracted study archive as the only argument.")
    verify(Path(sys.argv[1]).resolve())
