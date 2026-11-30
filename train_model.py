
import re
import json
from pathlib import Path

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from pathlib import Path

ROOT = Path(__file__).resolve().parent

TRAIN_PATH = ROOT / "data" / "twitter_training.csv"
VALIDATION_PATH = ROOT / "data" / "twitter_validation.csv"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)





def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_dataset(path):

    df = pd.read_csv(
        path,
        header=None,
        names=["id", "entity", "sentiment", "text"]
    )

    df = df.dropna(subset=["sentiment", "text"])

    df["sentiment"] = df["sentiment"].astype(str).str.strip()
    df["text"] = df["text"].astype(str)

    # Keep only three sentiment categories
    df = df[df["sentiment"].isin(
        ["Positive", "Negative", "Neutral"]
    )]

    df = df[df["text"].str.strip() != ""]

    return df


def main():

    print("Loading training dataset...")

    train_df = load_dataset(TRAIN_PATH)
    validation_df = load_dataset(VALIDATION_PATH)

    print("Training records:", len(train_df))
    print("Validation records:", len(validation_df))

    X_train = train_df["text"]
    y_train = train_df["sentiment"]

    X_test = validation_df["text"]
    y_test = validation_df["sentiment"]

    print("\nTraining sentiment model...")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=clean_text,
                ngram_range=(1, 2),
                max_features=50000,
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ])

    model.fit(X_train, y_train)

    print("Model training completed!")

    print("\nEvaluating validation dataset...")

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision_weighted": float(
            precision_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )
        ),

        "recall_weighted": float(
            recall_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )
        ),

        "f1_weighted": float(
            f1_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            )
        ),

        "classification_report": classification_report(
            y_test,
            predictions,
            zero_division=0,
            output_dict=True
        ),

        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=["Negative", "Neutral", "Positive"]
        ).tolist(),

        "labels": ["Negative", "Neutral", "Positive"]
    }

    (ROOT / "models").mkdir(exist_ok=True)

    joblib.dump(
        model,
        ROOT / "models/sentiment_model.joblib"
    )

    (ROOT / "models/metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    print("\n========== MODEL RESULTS ==========")

    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision_weighted"], 4))
    print("Recall:", round(metrics["recall_weighted"], 4))
    print("F1 Score:", round(metrics["f1_weighted"], 4))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nModel saved successfully!")
    print("Location: models/sentiment_model.joblib")


if __name__ == "__main__":
    main()

