"""UI helpers for rendering Streamlit inputs."""

from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st


def _numeric_bounds(series: pd.Series):
    if pd.api.types.is_integer_dtype(series):
        minv = int(series.min())
        maxv = int(series.max())
        default = int(series.median())
    else:
        minv = float(series.min())
        maxv = float(series.max())
        default = float(series.median())
    return minv, maxv, default


def render_input_form(sample: pd.DataFrame, excluded_cols: List[str]) -> Tuple[bool, Dict[str, object]]:
    with st.form("input_form"):
        tenure = st.slider(
            "Tenure (months)",
            min_value=int(sample["tenure"].min()),
            max_value=int(sample["tenure"].max()),
            value=12,
        )

        user_input: Dict[str, object] = {"tenure": tenure}
        cols_to_ask = [c for c in sample.columns if c not in excluded_cols]

        for col in cols_to_ask:
            if sample[col].dtype == "object" or sample[col].dtype.name == "category":
                opts = sorted(sample[col].dropna().unique().tolist())
                user_input[col] = st.selectbox(col, opts)
            else:
                minv, maxv, default = _numeric_bounds(sample[col])
                user_input[col] = st.number_input(col, value=default, min_value=minv, max_value=maxv)

        submitted = st.form_submit_button("Predict")

    return submitted, user_input

