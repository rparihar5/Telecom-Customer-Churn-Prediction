"""Configuration values for the churn app."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
APP_DIR = ROOT_DIR / "app"
SRC_DIR = ROOT_DIR / "src"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

DATA_PATH = DATA_DIR / "Customer-Churn.csv"
MODEL_PATH = MODELS_DIR / "ada_boost_churn_model.pkl"

TENURE_BINS = [0, 12, 24, 36, 48, 60, 72]
TENURE_LABELS = ["1-12", "13-24", "25-36", "37-48", "49-60", "61-72"]

EXCLUDED_INPUT_COLUMNS = ["customerID", "Churn", "tenure", "tenure_bin"]
