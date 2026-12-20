"""Plant cuticle partitioning, two direct GC×GC models for resolved nonpolar peaks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from solmap_reference import PropertyEstimator2014
from solmap_reference.model import Calibration
from workbench.references import REFERENCE_BY_KEY


SOURCE = REFERENCE_BY_KEY["cuticle_study"]
STUDY_LABEL = "Cuticle study · Program A"
SCOPE = (
    "Use only for resolved, neutral, nonpolar constituents. Each estimate describes "
    "equilibrium partitioning for an individual peak. Plant materials and measurement "
    "bases vary. These estimates do not describe uptake rates or whole mixtures."
)
STUDY_CALIBRATION = Calibration(
    alpha_1=0.233437855252883,
    alpha_2=-0.124084243484292,
    alpha_3=0.787520290012882,
    beta_so=1.1353380096469,
)


@dataclass(frozen=True)
class CuticleDefinition:
    key: str
    paper_label: str
    phase: str
    coefficients: tuple[float, float, float]  # u1, u2, intercept
    r_squared: float
    rmse: float
    literature_n: int
    sample_size: int = 79
    family: str = "Plant cuticle partitioning"
    evidence_level: str = "Research preview · literature and Abraham model targets"
    interpretation: str = SCOPE

    @property
    def quantity(self):
        return f"Plant cuticle–{self.phase} partition coefficient"

    @property
    def unit(self):
        return f"log10(cuticle/{self.phase} concentration ratio)"

    @property
    def target_note(self):
        return (
            f"{self.literature_n} literature values and "
            f"{self.sample_size - self.literature_n} Abraham model estimates. "
            "R² and RMSE describe the fit to all 79 targets."
        )

    @property
    def equation(self):
        b1, b2, intercept = self.coefficients
        return f"{self.paper_label} = {intercept:.6f} {b1:+.6f}·u1 {b2:+.6f}·u2"


# Coefficient order and fit statistics follow eq_gcxgc.csv. The constants for
# the paper's instrument fit are independent of these two property equations.
CUTICLE_DEFINITIONS = (
    CuticleDefinition(
        "log_Kcw_GCxGC", "log Kcw", "water",
        (1.23941597166442, -0.974203693515348, 0.266494283624989),
        0.951299453359093, 0.354927938489467, 19,
    ),
    CuticleDefinition(
        "log_Kca_GCxGC", "log Kca", "air",
        (1.76270697442556, 2.59023725618975, 0.389429692411003),
        0.988965062044486, 0.273685109389268, 16,
    ),
)
CUTICLE_KEYS = tuple(d.key for d in CUTICLE_DEFINITIONS)
CUTICLE_COLUMNS = ["cuticle_u1", "cuticle_u2", "cuticle_calibration", "cuticle_status"]


def study_estimator():
    """Use the verified, identical C9–C40 ladder with the cuticle study fit."""
    return replace(
        PropertyEstimator2014.from_reference_program("A"),
        calibration=STUDY_CALIBRATION,
        reference_program=None,
    )


def predict_cuticle_from_coordinates(coordinates):
    """Return n × 2 base-10 estimates in water, air order for rows or map cells."""
    u = np.atleast_2d(np.asarray(coordinates, dtype=float))
    if u.ndim != 2 or u.shape[1] != 2 or not len(u) or not np.isfinite(u).all():
        raise ValueError("Supply finite pairs of calibrated u1 and u2.")
    slopes = np.array([d.coefficients for d in CUTICLE_DEFINITIONS])
    return np.column_stack((u, np.ones(len(u)))) @ slopes.T


def cuticle_context(analysis):
    """Keep the original 51 models on the original analysis calibration."""
    if analysis.get("cuticle_study"):
        if analysis["program"] != "A" or not analysis.get("use_example"):
            raise ValueError("The study calibration is restricted to the built-in Program A example.")
        return study_estimator(), STUDY_LABEL
    return analysis["estimator"], analysis["calibration_label"]


def cuticle_metadata(analysis):
    estimator, label = cuticle_context(analysis)
    return {
        "source": SOURCE.full_citation,
        "scope": SCOPE,
        "calibration": label,
        "study_example": bool(analysis.get("cuticle_study")),
        "parameters": asdict(estimator.calibration),
        "n_alkanes_carbon_number_t1_t2": estimator.alkanes.tolist(),
        "coordinate_columns": ["cuticle_u1", "cuticle_u2"],
        "coefficient_order": ["u1", "u2", "intercept"],
        "model_input": "Calibrated GC×GC retention coordinates for each peak",
        "properties": [
            dict(asdict(d), unit=d.unit, target_note=d.target_note, equation=d.equation)
            for d in CUTICLE_DEFINITIONS
        ],
        "status": "Unpublished research preview. Both equations predict their own response directly.",
    }


def cuticle_peaks(analysis):
    estimator, label = cuticle_context(analysis)
    peaks = analysis["analytes"].reset_index(drop=True)
    prediction = (
        estimator.predict(peaks[["t1", "t2"]].to_numpy(float))
        if analysis.get("cuticle_study") else analysis["prediction"]
    )
    u = prediction.orthogonal_coordinates
    values = predict_cuticle_from_coordinates(u)
    status = np.full(len(peaks), "Confirm resolution and neutral, nonpolar character", dtype=object)
    if analysis.get("use_example"):
        status[:] = "Nonpolar example"
    # Retention alone cannot determine peak purity or chemical class. Preserve
    # explicit user designations and flag identical retention pairs separately.
    held = np.zeros(len(peaks), dtype=bool)
    if "peak_status" in peaks:
        tags = peaks["peak_status"].fillna("").astype(str).str.strip().str.lower()
        status[tags.eq("resolved").to_numpy()] = "Resolved · confirm neutral, nonpolar character"
        held = ~tags.isin(["", "unknown", "resolved"]).to_numpy()
        status[held] = "Withheld · check peak status"
        for tag in ("polar", "coeluting", "co-eluting", "unresolved", "ionized"):
            status[tags.eq(tag).to_numpy()] = f"Withheld · {tag}"
    duplicate = peaks.duplicated(["t1", "t2"], keep=False).to_numpy()
    status[duplicate] = "Withheld · coincident retention times"
    outside = np.asarray(prediction.extrapolated_first_dimension, dtype=bool)
    status[outside] = "Withheld · extrapolation beyond n-alkane ladder"
    values[held | duplicate | outside] = np.nan
    frame = pd.DataFrame(values, columns=CUTICLE_KEYS)
    frame["cuticle_u1"], frame["cuticle_u2"] = u.T
    frame["cuticle_calibration"] = label
    frame["cuticle_status"] = status
    return frame


def append_cuticle_results(wide, long, analysis):
    """Include the actual cuticle coordinates and calibration in both exports."""
    results = cuticle_peaks(analysis)
    if len(wide) != len(results):
        raise ValueError("The analyte and result tables differ in length.")
    additions = []
    for definition in CUTICLE_DEFINITIONS:
        frame = results[CUTICLE_COLUMNS].copy()
        frame["name"] = wide["name"].to_numpy()
        frame["publication"] = SOURCE.label
        frame["family"] = definition.family
        frame["property"] = definition.paper_label
        frame["estimate"] = results[definition.key]
        frame["unit"] = definition.unit
        frame["evidence"] = definition.evidence_level
        frame["rmse"] = definition.rmse
        frame["r_squared"] = definition.r_squared
        frame["sample_size"] = definition.sample_size
        additions.append(frame)
    return (
        pd.concat([wide.reset_index(drop=True), results], axis=1),
        pd.concat([long, *additions], ignore_index=True, sort=False),
    )
