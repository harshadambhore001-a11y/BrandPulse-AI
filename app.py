
from pathlib import Path
import json

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# Import custom cleaning function before loading model
from text_cleaner import clean_text  # noqa: F401


# ---------------------------------
# 1. Project paths
# ---------------------------------

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "twitter_training.csv"
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"


# ---------------------------------
# 2. Streamlit page
# ---------------------------------

st.set_page_config(
    page_title="BrandPulse AI",
    page_icon="📊",
    layout="wide"
)

st.title("📊 BrandPulse AI")
st.caption(
    "NLP-based sentiment analysis: Positive • Negative • Neutral"
)


# ---------------------------------
# 3. Load dataset
# ---------------------------------

if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.info("Please place twitter_training.csv inside the data folder.")
    st.stop()

try:
    data = pd.read_csv(
        DATA_PATH,
        header=None,
        names=["id", "topic", "sentiment", "text"],
        encoding="utf-8",
        on_bad_lines="skip"
    )

    data = data.dropna(subset=["sentiment", "text"])

except Exception as exc:
    st.error("Unable to load the dataset.")
    st.exception(exc)
    st.stop()


# ---------------------------------
# 4. Load trained model
# ---------------------------------

if not MODEL_PATH.exists():
    st.error("Trained model not found.")
    st.warning(
        "Run python train_model.py from your BrandPulse_AI folder."
    )
    st.stop()

try:
    model = joblib.load(MODEL_PATH)

except Exception as exc:
    st.error("Unable to load the trained model.")
    st.exception(exc)
    st.stop()


# ---------------------------------
# 5. Dashboard layout
# ---------------------------------

a, b = st.columns(2)

with a:
    st.subheader("Analyze a customer message")

    message = st.text_area(
        "Enter your message:",
        "The service was amazing and delivery was fast!"
    )

    if st.button("Analyze Sentiment", type="primary"):

        if message.strip():

            label = model.predict([message])[0]

            st.success(f"Predicted sentiment: {label}")

            probabilities = model.predict_proba([message])[0]

            chart = px.bar(
                x=model.classes_,
                y=probabilities,
                labels={
                    "x": "Sentiment",
                    "y": "Probability"
                },
                title="Prediction Probabilities"
            )

            st.plotly_chart(
                chart,
                use_container_width=True
            )

        else:
            st.warning("Please enter a message.")


with b:
    st.subheader("Dataset Overview")

    counts = (
        data["sentiment"]
        .value_counts()
        .rename_axis("Sentiment")
        .reset_index(name="Messages")
    )

    chart = px.pie(
        counts,
        names="Sentiment",
        values="Messages",
        hole=0.4,
        title="Sentiment Distribution"
    )

    st.plotly_chart(
        chart,
        use_container_width=True
    )


# ---------------------------------
# 6. Display sample dataset
# ---------------------------------

st.subheader("Included Sample Messages")

st.dataframe(
    data.head(100),
    use_container_width=True,
    hide_index=True
)


# ---------------------------------
# 7. Model evaluation
# ---------------------------------

if METRICS_PATH.exists():

    try:
        metrics = json.loads(
            METRICS_PATH.read_text(encoding="utf-8")
        )

        st.subheader("Model Evaluation")

        cols = st.columns(4)

        metric_keys = [
            "accuracy",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted"
        ]

        for col, key in zip(cols, metric_keys):
            if key in metrics:
                col.metric(
                    key.replace("_", " ").title(),
                    f"{metrics[key]:.3f}"
                )

    except Exception as exc:
        st.warning(f"Could not load model metrics: {exc}")


# ---------------------------------
# 8. Project information
# ---------------------------------

st.info(
    "Demo limitation: This project uses a sample Twitter "
    "sentiment dataset. It does not access live Twitter/X data. "
    "The implemented algorithm is TF-IDF + Logistic Regression."
)
