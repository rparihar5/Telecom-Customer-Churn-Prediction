"""Data loading helpers."""

from pathlib import Path
import logging

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)


@st.cache_data
def load_data(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")

    logger.info("Loading dataset from %s", file_path)
    return pd.read_csv(file_path)
