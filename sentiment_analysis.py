"""Train and use a three-class sentiment classifier with scikit-learn."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from tat sit sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DEFAULT_DATA = Path(__file__).with_name("sample_reviews.csv")
DEFAULT_MODEL = Path(__file__).with_name("sentiment_model.joblib")
LABELS = {"positive", "negative", "neutral"}


def load_data(path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            text = (row.get("text") or "").strip()
            label = (row.get("sentiment") or "").strip().lower()
            if text and label in LABELS:
                texts.append(text)
                labels.append(label)
    if len(set(labels)) != 3:
        raise ValueError("Dataset needs examples for positive, negative, and neutral.")
    return texts, labels


def make_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def train(data_path: Path, model_path: Path) -> None:
    texts, labels = load_data(data_path)
    counts = {label: labels.count(label) for label in LABELS}
    if min(counts.values()) < 2:
        raise ValueError("Need at least two examples per class for a train/test split.")
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = make_model()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print(f"Holdout accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions, labels=sorted(LABELS), zero_division=0))
    model.fit(texts, labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Saved model to {model_path}")


def predict(model_path: Path, text: str) -> None:
    model = joblib.load(model_path)
    predicted = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    print(f"Sentiment: {predicted}")
    print("Class scores:")
    for label, score in sorted(zip(model.classes_, probabilities), key=lambda item: item[1], reverse=True):
        print(f"  {label}: {score:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train and save the classifier")
    training.add_argument("--data", type=Path, default=DEFAULT_DATA)
    training.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    inference = commands.add_parser("predict", help="classify one text string")
    inference.add_argument("text")
    inference.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.command == "train":
        train(args.data, args.model)
    else:
        if not args.model.exists():
            raise SystemExit(f"Model not found at {args.model}. Run the train command first.")
        predict(args.model, args.text)


if __name__ == "__main__":
    main()
