"""Model loading and inference helpers."""

from pathlib import Path
from typing import Any, Tuple
import logging

import joblib
import numpy as np
import streamlit as st

logger = logging.getLogger(__name__)


@st.cache_resource
def load_model(path: str | Path) -> Any:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Model file not found at: {file_path}")

    logger.info("Loading model from %s", file_path)
    return joblib.load(file_path)


def predict(model: Any, features: np.ndarray) -> Tuple[int, float]:
    pred_class = int(model.predict(features)[0])
    pred_proba = float(model.predict_proba(features)[0][1])
    return pred_class, pred_proba
