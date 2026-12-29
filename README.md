# Sentiment Analysis on Text Data

A small three-class NLP project that labels text as **positive**, **negative**, or **neutral**. It uses scikit-learn's `TfidfVectorizer` to lowercase, tokenize, and weight words and two-word phrases, then trains a logistic regression classifier.

## Setup

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Train

```bash
python sentiment_analysis.py train
```

This prints holdout accuracy and a per-class precision/recall/F1 report, then fits on all rows and saves `sentiment_model.joblib` next to the script. You can provide another labeled CSV with columns named `text,sentiment`:

```bash
python sentiment_analysis.py train --data my_reviews.csv --model models/sentiment.joblib
```

## Predict

```bash
python sentiment_analysis.py predict "The delivery was quick and the product is excellent."
```

## Dataset and limitations

`sample_reviews.csv` is a tiny illustrative dataset so the project runs immediately. It is not suitable for claiming meaningful model accuracy or for production use. Replace it with a larger, representative, correctly labeled dataset; keep class balance and language/domain coverage in mind. The holdout score will vary with the data and does not establish generalization. TF-IDF is a sparse word-feature method; it is useful for a baseline but does not create semantic embeddings.

## Project bullets

- Built a three-class sentiment classifier using scikit-learn logistic regression.
- Used TF-IDF over unigrams and bigrams to convert tokenized text into weighted features.
- Evaluated with a stratified holdout split and per-class precision, recall, and F1; saved a reusable model pipeline for inference.
