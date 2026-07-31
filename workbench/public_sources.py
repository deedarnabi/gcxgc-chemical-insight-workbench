"""Public source notes and a small cited paper-analyte example.

The complete 70-row paper-analyte audit table is intentionally not redistributed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from solmap_reference.aakash_nabi2022_sit import (
    SIT_PROPERTY_KEYS,
    predict_sit_from_coordinates,
)


SENSORY_DATASET_NOTE = (
    "The model-calibration set contains 79 compounds. The paper's GC×GC analyte "
    "comparison set contains 70 compounds. Endpoint-specific experimental "
    "datasets are separate; for mouse VOL, the experimental endpoint dataset "
    "contains 45 observations."
)

# Five representative compounds from the paper/SI analyte set. These factual
# values make the public demonstration concrete without bundling the local
# 70-row paper-analyte audit table used for scientific verification.
_PAPER_ANALYTES = (
    ("Nonane", "111-84-2", 31.4442062270036, 2.3238591107241, 1.9784905, -0.45115543),
    ("Decane", "124-18-5", 48.2331036159214, 2.41248085647206, 2.211297, -0.45416957),
    ("Undecane", "1120-21-4", 66.8272587885939, 2.05799387348024, 2.4441036, -0.45718371),
    ("Dodecane", "112-40-3", 85.6019397396417, 1.92013782453898, 2.6769102, -0.46019785),
    ("Naphthalene", "91-20-3", 75.131444593865, 4.4704747299523, 2.5470495, 0.021035694),
)


def paper_analyte_examples(endpoint_key: str, paper_label: str) -> pd.DataFrame:
    """Return five named SI analytes and current equation predictions."""

    if endpoint_key not in SIT_PROPERTY_KEYS:
        return pd.DataFrame()
    coordinates = np.asarray([[row[4], row[5]] for row in _PAPER_ANALYTES])
    predictions = predict_sit_from_coordinates(coordinates)
    endpoint_index = SIT_PROPERTY_KEYS.index(endpoint_key)
    return pd.DataFrame(
        {
            "Analyte": [row[0] for row in _PAPER_ANALYTES],
            "CAS RN": [row[1] for row in _PAPER_ANALYTES],
            "First-dimension retention time": [row[2] for row in _PAPER_ANALYTES],
            "Second-dimension retention time": [row[3] for row in _PAPER_ANALYTES],
            paper_label: predictions[:, endpoint_index],
        }
    )
