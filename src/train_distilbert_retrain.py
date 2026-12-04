"""Fine-tune DistilBERT on BANKING77 — RETRAIN v2, prepared, NOT yet run.

Retrain of the Nov 21 run (3 epochs, plain cross-entropy: test accuracy
0.8861, macro-F1 0.8748, n=1,308 — below the TF-IDF baseline 0.8983).
Only two changes vs src/train_distilbert.py:

- 5 epochs instead of 3 (v1 was likely undertrained)
- Inverse-frequency class-weighted cross-entropy, so the rare
  virtual-card intents count more. Train counts run 60-181 per intent;
  weights run 0.75-2.26: virtual_card_not_working (65 train examples,
  v1 F1 0.00) gets 2.09, get_disposable_virtual_card (110) gets 1.23,
  disposable_card_limits (129) gets 1.05.

Everything else is identical — same stratified 80/10/10 split in data/,
same seed 42, lr 2e-5, batch 16, weight decay 0.01, same evaluator in
src/evaluate.py — so v2 compares directly with v1 and the baseline.
Early-stopping patience is 3 (v1: 2) so a 5-epoch run is not cut short
after two flat epochs; load_best_model_at_end still keeps the best
checkpoint. Saves model to results/distilbert_retrain/ and metrics as
distilbert_retrain_metrics.json / distilbert_retrain_classification_
report.txt, so the v1 files are not overwritten.

Run on free Colab GPU (or any CUDA machine), NOT on CPU here — or use
the matching notebook notebooks/train_distilbert_retrain_colab.ipynb,
which mirrors this file exactly:
  pip install -r requirements.txt   # with torch + transformers uncommented
  python -m src.train_distilbert_retrain
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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


class WeightedTrainer(Trainer):
    """Trainer with inverse-frequency class-weighted cross-entropy."""

    def __init__(self, *args, class_weights: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, model.config.num_labels),
                        labels.view(-1))
        return (loss, outputs) if return_outputs else loss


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

    # Inverse-frequency weights, in LabelEncoder order.
    counts = train["label"].value_counts()
    class_weights = torch.tensor(
        [len(train) / (len(le.classes_) * counts[label])
         for label in le.classes_],
        dtype=torch.float,
    )
    print(f"class-weight range: {float(class_weights.min()):.3f} - "
          f"{float(class_weights.max()):.3f}")

    train_ds = to_hf_dataset(train, le, tokenizer)
    val_ds = to_hf_dataset(val, le, tokenizer)
    test_ds = to_hf_dataset(test, le, tokenizer)

    args = TrainingArguments(
        output_dir=str(ROOT / "results" / "distilbert_retrain"),
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=5,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=SEED,
        logging_steps=50,
    )
    trainer = WeightedTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tokenizer, compute_metrics=compute_metrics,
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train()
    trainer.save_model(str(ROOT / "results" / "distilbert_retrain" / "final"))

    pred = trainer.predict(test_ds)
    y_pred = le.inverse_transform(np.argmax(pred.predictions, axis=-1))
    metrics = evaluate(test["label"], y_pred, list(le.classes_),
                       ROOT / "results", "distilbert_retrain")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
