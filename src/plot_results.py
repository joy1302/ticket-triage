"""Regenerate the TF-IDF vs DistilBERT comparison chart from results/*.json.

The chart in the Nov 21 Progress Report (comparison chart, p.3) was made
from the numbers by hand; this script makes it reproducible from the
metric files for the Dec 8 final submission:

    python -m src.plot_results

Reads results/baseline_metrics.json and results/distilbert_metrics.json
and writes results/comparison_chart.png (macro-F1 bars, n=1,308).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}_metrics.json").read_text())


def main() -> Path:
    baseline = load("baseline")
    distilbert = load("distilbert")
    labels = ["TF-IDF + logistic\nregression (baseline)", "DistilBERT\nfine-tuned, 3 epochs"]
    values = [baseline["macro_f1"], distilbert["macro_f1"]]
    accuracies = [baseline["accuracy"], distilbert["accuracy"]]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, values, color=["#4a7ebb", "#c26a3d"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Macro-F1 (test, n=1,308)")
    ax.set_title("Ticket Triage — macro-F1: baseline vs DistilBERT")
    for bar, f1, acc in zip(bars, values, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{f1:.4f}\n(acc {acc:.4f})", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    out = RESULTS / "comparison_chart.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out} — baseline {values[0]:.4f}, DistilBERT {values[1]:.4f}")
    return out


if __name__ == "__main__":
    main()
