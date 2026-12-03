#!/usr/bin/env python3

import argparse
from collections import Counter

from datasets import DatasetDict, load_dataset

from simteb.prepare_utils import push_dataset_dict

SOURCE_REPO = "sinhala-nlp/sinhala-sentiment-analysis"
TARGET_REPO = "sinhala-nlp/SiMTEB-Sentiment"

LABEL_MAP = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}


def convert(example):
    article = str(example["body"]).strip()
    comment = str(example["comment_phrase"]).strip()
    raw_label = str(example["comment_sentiment"]).strip().upper()
    if not article or not comment:
        raise ValueError("Empty article/comment encountered.")
    if raw_label not in LABEL_MAP:
        raise ValueError(f"Unexpected sentiment label: {raw_label!r}")
    return {"sentence1": article, "sentence2": comment, "label": LABEL_MAP[raw_label]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = load_dataset(SOURCE_REPO)
    print("Source splits:", list(raw))
    for split in raw:
        print(split, raw[split].column_names, len(raw[split]))

    prepared = DatasetDict()
    for split in raw:
        prepared[split] = raw[split].map(
            convert,
            remove_columns=raw[split].column_names,
            desc=f"Preparing {split}",
        )
        counts = Counter(prepared[split]["label"])
        print(f"{split}: n={len(prepared[split])}, labels={dict(counts)}")

    if "train" in prepared and "test" in prepared:
        train_pairs = set(zip(prepared["train"]["sentence1"], prepared["train"]["sentence2"]))
        test_pairs = set(zip(prepared["test"]["sentence1"], prepared["test"]["sentence2"]))
        print("Exact train/test pair overlap:", len(train_pairs & test_pairs))
        print(
            "Article overlap:",
            len(set(prepared["train"]["sentence1"]) & set(prepared["test"]["sentence1"])),
        )

    print("Example:", ascii(prepared["train"][0]))
    if args.dry_run:
        return
    push_dataset_dict(prepared, args.repo_id)


if __name__ == "__main__":
    main()
