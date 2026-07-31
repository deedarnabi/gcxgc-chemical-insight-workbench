"""Public launcher for the GCxGC Chemical Insight Workbench."""

from __future__ import annotations

from itertools import count
import runpy

import streamlit as st


_key_counter = count()
_original_plotly_chart = st.plotly_chart


def _plotly_chart_with_unique_key(*args, **kwargs):
    kwargs.setdefault("key", f"workbench_plotly_{next(_key_counter)}")
    return _original_plotly_chart(*args, **kwargs)


st.plotly_chart = _plotly_chart_with_unique_key

runpy.run_module("workbench.application", run_name="__main__")
