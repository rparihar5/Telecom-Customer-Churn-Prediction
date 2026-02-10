"""Preprocessing logic for training-template and inference inputs."""

from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler


@st.cache_resource
def build_preprocessor(
    df: pd.DataFrame, tenure_bins: List[int], tenure_labels: List[str]
) -> Dict[str, object]:
    telco = df.copy()
    telco["TotalCharges"] = pd.to_numeric(telco["TotalCharges"], errors="coerce")
    telco.dropna(how="any", inplace=True)

    telco["tenure_bin"] = pd.cut(
        telco["tenure"],
        bins=tenure_bins,
        labels=tenure_labels,
        include_lowest=True,
    )

    x_template = telco.drop(columns=["customerID", "Churn", "tenure"])
    x_template = pd.get_dummies(x_template, drop_first=True)

    scaler = StandardScaler()
    scaler.fit(x_template)

    return {
        "template_columns": list(x_template.columns),
        "scaler": scaler,
        "tenure_bins": (tenure_bins, tenure_labels),
        "sample_df": telco,
    }


def preprocess_input(user_input: Dict[str, object], prep: Dict[str, object]):
    df_in = pd.DataFrame([user_input])

    bins, labels = prep["tenure_bins"]
    df_in["tenure_bin"] = pd.cut(
        df_in["tenure"], bins=bins, labels=labels, include_lowest=True
    )

    df_in = df_in.drop(columns=["tenure"])
    df_in_enc = pd.get_dummies(df_in, drop_first=True)
    df_in_enc = df_in_enc.reindex(columns=prep["template_columns"], fill_value=0)

    scaler = prep["scaler"]
    x_scaled = scaler.transform(df_in_enc)
    return x_scaled


def debug_frames(
    user_input: Dict[str, object], prep: Dict[str, object]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bins, labels = prep["tenure_bins"]
    df_in = pd.DataFrame([user_input])
    df_in["tenure_bin"] = pd.cut(df_in["tenure"], bins=bins, labels=labels, include_lowest=True)
    df_drop = df_in.drop(columns=["tenure"])
    df_in_enc = pd.get_dummies(df_drop, drop_first=True)
    df_reindexed = df_in_enc.reindex(columns=prep["template_columns"], fill_value=0)
    return df_in, df_in_enc, df_reindexed


def nonzero_features(df_reindexed: pd.DataFrame):
    return [
        (col, int(val))
        for col, val in zip(df_reindexed.columns, df_reindexed.iloc[0])
        if val != 0
    ]

