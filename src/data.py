"""Load BANKING77, clean it, and write a stratified 80/10/10 split.

Source: Hugging Face Datasets, `banking77` (~13,000 queries, 77 intents).
Cleaning (per the submitted spec): lowercase, strip extra whitespace,
de-duplicate. Split is stratified so every intent appears in each split.

Run:  python -m src.data        (from the repo root)
Writes: data/train.csv, data/val.csv, data/test.csv, data/split_summary.json
"""
import json
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parent.parent


def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _load_via_datasets():
    # Canonical name in current `datasets` versions; the bare "banking77"
    # script-based loader was removed. Same data: ~13,000 queries, 77 intents.
    ds = load_dataset("PolyAI/banking77")
    label_names = ds["train"].features["label"].names
    # PolyAI/banking77 ships train (10,003) + test (3,080); combine, then
    # re-split stratified 80/10/10 so the split in the spec is reproducible.
    df = pd.concat(
        [ds["train"].to_pandas(), ds["test"].to_pandas()], ignore_index=True
    )
    df["label"] = df["label"].map(lambda i: label_names[int(i)])
    return df


def _load_via_parquet():
    """Fallback: original PolyAI CSVs on GitHub, with intent names as
    strings. Needed where the HF xet endpoint is blocked (403 on
    xet-read-token). Same 10,003 + 3,080 rows as PolyAI/banking77."""
    import urllib.request

    base = ("https://raw.githubusercontent.com/PolyAI-LDN/"
            "task-specific-datasets/master/banking_data")
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    frames = []
    for split in ("train", "test"):
        path = raw / f"{split}.csv"
        if not path.exists():
            urllib.request.urlretrieve(f"{base}/{split}.csv", path)
        f = pd.read_csv(path).rename(columns={"category": "label"})
        frames.append(f[["text", "label"]])
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    try:
        df = _load_via_datasets()
    except Exception as exc:  # noqa: BLE001 - HF xet / network fallback
        print(f"load_dataset failed ({exc}); falling back to GitHub CSVs")
        df = _load_via_parquet()
    n_raw = len(df)
    df["text"] = df["text"].astype(str).map(clean)
    df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    n_clean = len(df)
    n_dupes = n_raw - n_clean

    train, temp = train_test_split(
        df, test_size=0.20, random_state=SEED, stratify=df["label"]
    )
    val, test = train_test_split(
        temp, test_size=0.50, random_state=SEED, stratify=temp["label"]
    )

    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    for name, split in [("train", train), ("val", val), ("test", test)]:
        split.to_csv(out / f"{name}.csv", index=False)

    summary = {
        "dataset": "PolyAI/banking77",
        "n_raw": int(n_raw),
        "n_after_dedup": int(n_clean),
        "n_duplicates_removed": int(n_dupes),
        "n_intents": int(df["label"].nunique()),
        "seed": SEED,
        "splits": {n: len(s) for n, s in
                   [("train", train), ("val", val), ("test", test)]},
        "label_counts_train_min": int(train["label"].value_counts().min()),
        "label_counts_train_max": int(train["label"].value_counts().max()),
    }
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
