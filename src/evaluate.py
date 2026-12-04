"""Shared evaluation for the baseline and DistilBERT.

Same metrics, same test split, so the comparison in the spec is direct:
accuracy, macro-F1, per-class F1, confusion matrix, most-confused pairs.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)


def evaluate(y_true, y_pred, labels, out_dir: Path, name: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "n_test": int(len(y_true)),
    }
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=[str(l) for l in labels],
        zero_division=0,
    )
    (out_dir / f"{name}_classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    # Most-confused pairs (off-diagonal, largest first)
    pairs = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), str(labels[i]), str(labels[j])))
    pairs.sort(reverse=True)
    metrics["most_confused_pairs"] = [
        {"count": c, "true": t, "predicted": p} for c, t, p in pairs[:10]
    ]
    (out_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Confusion matrix — {name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)
    return metrics
