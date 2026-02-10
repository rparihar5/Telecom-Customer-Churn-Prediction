# Telecom Customer Churn Prediction

A production-structured Streamlit application for predicting telecom customer churn using a trained AdaBoost classifier.

## Project Overview

This repository provides:
- A Streamlit UI for interactive churn prediction
- Reusable application logic under a `src/` package layout
- Production artifacts separated from notebooks (`data/` and `models/`)
- Packaging via `pyproject.toml` for clean installs (`pip install -e .`)

## Project Structure

```text
project_root/
  app/
    streamlit_app.py
  src/
    churn_app/
      __init__.py
      config.py
      data.py
      model.py
      preprocessing.py
      ui.py
  data/
    Customer-Churn.csv
  models/
    ada_boost_churn_model.pkl
  notebooks/
    Churn Analysis - EDA.ipynb
    ML_Model_Building.ipynb
    artifacts/                # ignored experimental outputs
  pyproject.toml
  requirements.txt
  README.md
```

## Local Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` installs the local package in editable mode (`-e .`), which makes `churn_app` imports available without modifying `sys.path`.

## Run Locally

```bash
streamlit run app/streamlit_app.py
```

The app expects these files:
- `data/Customer-Churn.csv`
- `models/ada_boost_churn_model.pkl`

If either file is missing, the UI shows a friendly error.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. In Streamlit Community Cloud, create a new app from the repo.
3. Use these settings:
- Main file path: `app/streamlit_app.py`
- Python version: 3.10+ recommended
4. Ensure `requirements.txt` is present at repo root (it is).

Streamlit Cloud will install dependencies from `requirements.txt`, including the local package (`-e .`).

## Notes on Secrets

This app currently requires no secrets.
If secrets are added later, store them in `.streamlit/secrets.toml` locally and never commit them.
