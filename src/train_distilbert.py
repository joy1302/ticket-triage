"""Fine-tune DistilBERT on BANKING77 — Week 2, prepared, NOT yet run.

Run on free Colab GPU (or any CUDA machine), NOT on CPU here:
  pip install -r requirements.txt   # with torch + transformers uncommented
  python -m src.train_distilbert

Uses the same stratified 80/10/10 split in data/ and the shared evaluator
in src/evaluate.py, so the numbers compare directly with the TF-IDF
baseline (test macro-F1 0.8983, accuracy 0.8983, n=1,308 — run Nov 10).

Spec settings: distilbert-base-uncased, cross-entropy loss, AdamW,
lr 2e-5, 3 epochs, batch 16, dropout, early stopping on validation loss,
checkpointing, fixed seed 42. Saves model to results/distilbert/ and
metrics via src/evaluate.py.

Heads-up from the baseline result: the spec's success bar is macro-F1
>= 0.90 AND >= 5 points above the baseline. With the baseline at 0.8983,
that second bar means DistilBERT needs ~0.948 macro-F1. That is ambitious
— published BERT-family results on BANKING77 are typically in the low-mid
0.90s. If fine-tuning lands at, say, 0.93, that still clears 0.90 but not
the +5-point gap; report both numbers honestly in the Progress Report
(Nov 24) and discuss it, rather than tuning the baseline down.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

from src.evaluate import evaluate

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "distilbert-base-uncased"


def to_hf_dataset(df: pd.DataFrame, le: LabelEncoder, tokenizer):
    ds = Dataset.from_dict(
        {"text": list(df["text"]), "label": le.transform(df["label"]).tolist()}
    )
    return ds.map(
        lambda b: tokenizer(b["text"], truncation=True, padding="max_length",
                            max_length=128),
        batched=True,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, pred),
        "macro_f1": f1_score(labels, pred, average="macro"),
    }


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "train.csv")
    val = pd.read_csv(ROOT / "data" / "val.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")

    le = LabelEncoder().fit(train["label"])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "label_encoder.json").write_text(
        json.dumps(list(le.classes_), indent=2)
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(le.classes_)
    )

    train_ds = to_hf_dataset(train, le, tokenizer)
    val_ds = to_hf_dataset(val, le, tokenizer)
    test_ds = to_hf_dataset(test, le, tokenizer)

    args = TrainingArguments(
        output_dir=str(ROOT / "results" / "distilbert"),
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=SEED,
        logging_steps=50,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tokenizer, compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    trainer.save_model(str(ROOT / "results" / "distilbert" / "final"))

    pred = trainer.predict(test_ds)
    y_pred = le.inverse_transform(np.argmax(pred.predictions, axis=-1))
    metrics = evaluate(test["label"], y_pred, list(le.classes_),
                       ROOT / "results", "distilbert")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
