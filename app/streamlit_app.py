"""Streamlit entrypoint for telecom customer churn prediction."""

import logging

import streamlit as st

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    st.set_page_config(page_title="Churn Prediction", layout="centered")
    st.title("Telecom Customer Churn Prediction")
    st.markdown("### Provide customer details to get churn prediction")

    try:
        from churn_app.config import (
            DATA_PATH,
            EXCLUDED_INPUT_COLUMNS,
            MODEL_PATH,
            TENURE_BINS,
            TENURE_LABELS,
        )
        from churn_app.data import load_data
        from churn_app.model import load_model, predict
        from churn_app.preprocessing import (
            build_preprocessor,
            debug_frames,
            nonzero_features,
            preprocess_input,
        )
        from churn_app.ui import render_input_form
    except ModuleNotFoundError as exc:
        st.error(
            "App dependencies are not installed. Run `pip install -e .` from the project root, then rerun Streamlit."
        )
        logger.exception("Package import failed")
        st.stop()

    try:
        df = load_data(DATA_PATH)
        prep = build_preprocessor(df, TENURE_BINS, TENURE_LABELS)
        model = load_model(MODEL_PATH)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Verify that `data/Customer-Churn.csv` and `models/ada_boost_churn_model.pkl` exist.")
        logger.exception("Required artifact missing")
        st.stop()
    except Exception as exc:  # noqa: BLE001
        st.error("Failed to initialize app resources.")
        logger.exception("Initialization failure: %s", exc)
        st.stop()

    sample = prep["sample_df"]
    submitted, user_input = render_input_form(sample, EXCLUDED_INPUT_COLUMNS)

    if submitted:
        try:
            x_in = preprocess_input(user_input, prep)
            pred_class, pred_proba = predict(model, x_in)
        except Exception as exc:  # noqa: BLE001
            st.error("Prediction failed. Please check input values and model artifacts.")
            logger.exception("Prediction failure: %s", exc)
            st.stop()

        st.write("### Prediction Result")
        st.write(f"**Churn:** {'Yes' if pred_class == 1 else 'No'}")
        st.write(f"**Churn probability:** {pred_proba:.2f}")

        if st.checkbox("Show debug info"):
            df_in, df_in_enc, df_reindexed = debug_frames(user_input, prep)
            st.write("**Raw input**", user_input)
            st.write("**After adding tenure_bin (raw)**")
            st.write(df_in)
            st.write("**One-hot encoded (before reindex)**")
            st.write(df_in_enc)
            st.write("**Reindexed (matches model features)**")
            st.write(df_reindexed)
            st.write("**Scaled features (first 20)**")
            st.write(x_in.flatten()[:20].tolist())
            st.write("**Non-zero feature dummies**", nonzero_features(df_reindexed))

        st.success("Prediction complete")

    st.markdown("---")
    st.markdown(
        "**Notes:** This app uses the same preprocessing pipeline as the original version: "
        "tenure is binned, categorical variables are one-hot encoded with `drop_first=True`, "
        "and features are scaled with `StandardScaler`."
    )


if __name__ == "__main__":
    main()
