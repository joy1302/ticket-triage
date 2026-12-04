"""TF-IDF + logistic-regression baseline on BANKING77.

Trained on the same stratified split as DistilBERT will use, evaluated with
the shared script in src/evaluate.py. CPU only, runs in minutes.

Run:  python -m src.data && python -m src.baseline   (from the repo root)
Writes: results/baseline_metrics.json, baseline_classification_report.txt,
        baseline_confusion_matrix.png
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluate import evaluate

SEED = 42
ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    labels = sorted(train["label"].unique())

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
        ("clf", LogisticRegression(max_iter=1000, C=10, random_state=SEED)),
    ])
    model.fit(train["text"], train["label"])
    pred = model.predict(test["text"])

    metrics = evaluate(test["label"], pred, labels, ROOT / "results", "baseline")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
