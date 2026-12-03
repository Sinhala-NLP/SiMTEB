#!/usr/bin/env python3

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split

from simteb.prepare_utils import push_dataset_dict

SOURCE_CSV_URL = (
    "https://raw.githubusercontent.com/LIRNEasia/"
    "MisinformationCorpusSinhala/main/Corpus.csv"
)
TARGET_REPO = "sinhala-nlp/SiMTEB-Misinformation"
LABEL_MAP = {
    "CREDIBLE": 0,
    "FALSE": 1,
    "PARTIAL": 2,
    "UNCERTAIN": 3,
}


def choose_column(columns, exact=(), contains=()):
    lowered = {str(c).strip().lower(): c for c in columns}
    for name in exact:
        if name.lower() in lowered:
            return lowered[name.lower()]
    for col in columns:
        low = str(col).strip().lower()
        if any(token in low for token in contains):
            return col
    raise KeyError(f"Could not identify a required column from: {list(columns)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source = args.input if args.input is not None else SOURCE_CSV_URL
    print(f"Loading: {source}")
    frame = pd.read_csv(source)
    print("Columns:", list(frame.columns))

    text_col = choose_column(
        frame.columns,
        exact=("content", "text", "article", "body"),
        contains=("content", "article", "text", "body"),
    )
    label_col = choose_column(
        frame.columns,
        exact=("classification", "label", "class", "verdict"),
        contains=("class", "label", "verdict"),
    )

    rows = []
    for _, row in frame.iterrows():
        text = "" if pd.isna(row[text_col]) else str(row[text_col]).strip()
        raw_label = "" if pd.isna(row[label_col]) else str(row[label_col]).strip().upper()
        raw_label = raw_label.replace("UN-CERTAIN", "UNCERTAIN").replace("UN CERTAIN", "UNCERTAIN")
        if not text or raw_label not in LABEL_MAP:
            continue
        rows.append({"text": text, "label": LABEL_MAP[raw_label]})

    if not rows:
        raise RuntimeError("No usable rows were parsed from the source corpus.")

    # Remove exact text duplicates. If the same text has conflicting labels, fail.
    by_text = {}
    for row in rows:
        old = by_text.get(row["text"])
        if old is not None and old != row["label"]:
            raise ValueError("Conflicting labels found for an identical document.")
        by_text[row["text"]] = row["label"]
    rows = [{"text": text, "label": label} for text, label in by_text.items()]

    labels = [row["label"] for row in rows]
    train_rows, test_rows = train_test_split(
        rows,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=labels,
    )

    dataset = DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "test": Dataset.from_list(test_rows),
        }
    )

    for split_name, split in dataset.items():
        counts = Counter(split["label"])
        print(f"{split_name}: {len(split):,} examples | {dict(sorted(counts.items()))}")

    overlap = set(dataset["train"]["text"]) & set(dataset["test"]["text"])
    print("Exact train/test text overlap:", len(overlap))
    print("Example:", ascii(dataset["train"][0]))

    if args.dry_run:
        return
    push_dataset_dict(dataset, args.repo_id)


if __name__ == "__main__":
    main()
