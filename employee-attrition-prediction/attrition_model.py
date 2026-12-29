"""Compare Logistic Regression and Random Forest on an attrition demo dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "employee_attrition.csv"
DEFAULT_MODEL = HERE / "best_attrition_model.joblib"
TARGET = "Attrition"


def make_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    numeric = frame.select_dtypes(include="number").columns.tolist()
    categorical = frame.select_dtypes(exclude="number").columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])


def train(data_path: Path, model_path: Path) -> None:
    data = pd.read_csv(data_path)
    if TARGET not in data.columns:
        raise ValueError(f"CSV must include a '{TARGET}' column.")
    data = data.dropna(subset=[TARGET])
    x = data.drop(columns=[TARGET])
    y = data[TARGET].astype(str).str.strip().str.title()
    if set(y.unique()) != {"Yes", "No"}:
        raise ValueError("Attrition labels must be Yes or No, with both classes present.")
    if y.value_counts().min() < 2:
        raise ValueError("Need at least two rows for each target class.")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=42
        ),
    }
    results: list[tuple[float, str, Pipeline]] = []
    for name, classifier in candidates.items():
        model = Pipeline([
            ("preprocess", make_preprocessor(x_train)),
            ("classifier", classifier),
        ])
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        attrition_f1 = f1_score(y_test, prediction, pos_label="Yes", zero_division=0)
        results.append((attrition_f1, name, model))
        print(f"\n{name}")
        print(f"Accuracy: {accuracy_score(y_test, prediction):.3f}")
        print(f"Attrition precision: {precision_score(y_test, prediction, pos_label='Yes', zero_division=0):.3f}")
        print(f"Attrition recall: {recall_score(y_test, prediction, pos_label='Yes', zero_division=0):.3f}")
        print(f"Attrition F1: {attrition_f1:.3f}")
        print("Confusion matrix (rows=true No, Yes; columns=predicted No, Yes):")
        print(confusion_matrix(y_test, prediction, labels=["No", "Yes"]))
        print(classification_report(y_test, prediction, labels=["No", "Yes"], zero_division=0))

    _, best_name, best_model = max(results, key=lambda result: result[0])
    # Refit the selected pipeline on all available rows for later demonstration predictions.
    best_model.fit(x, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    print(f"Selected by holdout attrition F1: {best_name}")
    print(f"Saved model to {model_path}")


def predict(model_path: Path, input_path: Path, output_path: Path) -> None:
    model = joblib.load(model_path)
    rows = pd.read_csv(input_path)
    predictions = model.predict(rows)
    scores = model.predict_proba(rows)
    result = rows.copy()
    result["PredictedAttrition"] = predictions
    yes_index = list(model.classes_).index("Yes")
    result["DemoAttritionScore"] = scores[:, yes_index]
    result.to_csv(output_path, index=False)
    print(f"Wrote demo predictions to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="compare classifiers and save the selected pipeline")
    training.add_argument("--data", type=Path, default=DEFAULT_DATA)
    training.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    inference = commands.add_parser("predict", help="score rows from a CSV file")
    inference.add_argument("--input", type=Path, required=True, help="CSV with the same feature columns as training")
    inference.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    inference.add_argument("--output", type=Path, default=HERE / "demo_predictions.csv")
    args = parser.parse_args()
    if args.command == "train":
        train(args.data, args.model)
    else:
        if not args.model.exists():
            raise SystemExit("Model file not found. Run the train command first.")
        predict(args.model, args.input, args.output)


if __name__ == "__main__":
    main()
