# Employee Attrition Prediction (Educational Demo)

This project compares Logistic Regression and Random Forest classifiers on a small **synthetic** employee attrition dataset. It demonstrates tabular preprocessing, one-hot encoding, scaling, stratified holdout evaluation, and batch prediction with scikit-learn.

## Setup

Use Python 3.11 if available. In PowerShell, from this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Train and compare

```powershell
.\.venv\Scripts\python.exe .\attrition_model.py train
```

The script prints accuracy, attrition precision/recall/F1, confusion matrices, and classification reports for both models. It selects the model with the higher holdout F1 for the `Yes` class and saves it as `best_attrition_model.joblib`.

## Predict from a CSV

Create a CSV with the same feature columns as the training file and without the `Attrition` target column. Then run:

```powershell
.\.venv\Scripts\python.exe .\attrition_model.py predict --input new_employees.csv
```

The output is written to `demo_predictions.csv` and includes a predicted label and model score.

## Data and limits

The included rows are synthetic and intentionally small. Their metrics are only a code demonstration and do not measure real-world performance. Do not use this demo, its scores, or a model trained from it to make or influence employment decisions. Any real workforce analysis requires an appropriate, representative dataset, careful validation, privacy safeguards, and expert review for bias and legal compliance.

## Resume bullets

- Built a tabular classification workflow comparing Logistic Regression and Random Forest for a three-step attrition prediction demo.
- Applied median/mode imputation, numerical scaling, and one-hot encoding through scikit-learn pipelines.
- Compared models with holdout accuracy, attrition precision, recall, F1, and confusion matrices.
