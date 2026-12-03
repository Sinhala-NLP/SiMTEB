#!/usr/bin/env python3

import argparse
from collections import Counter

from datasets import DatasetDict, load_dataset

from simteb.prepare_utils import first_existing, push_dataset_dict

SOURCE_REPO = "sinhala-nlp/NSINA-Categories"
TARGET_REPO = "sinhala-nlp/SiMTEB-NSina-Clustering"

TEXT_CANDIDATES = ["news_content", "content", "body", "article", "text", "news"]
LABEL_CANDIDATES = ["category", "label", "news_category", "class"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = load_dataset(SOURCE_REPO)
    first_split = next(iter(raw.values()))
    text_col = first_existing(first_split.column_names, TEXT_CANDIDATES)
    label_col = first_existing(first_split.column_names, LABEL_CANDIDATES)
    print("Using columns:", text_col, label_col)

    def convert(example):
        text = str(example[text_col]).strip()
        label = example[label_col]
        if not text:
            raise ValueError("Empty article found.")
        return {"sentences": text, "labels": str(label)}

    prepared = DatasetDict()
    for split in raw:
        prepared[split] = raw[split].map(
            convert,
            remove_columns=raw[split].column_names,
            desc=f"Preparing {split}",
        )
        print(split, len(prepared[split]), Counter(prepared[split]["labels"]))

    print("Example:", ascii(prepared[next(iter(prepared))][0]))
    if args.dry_run:
        return
    push_dataset_dict(prepared, args.repo_id)


if __name__ == "__main__":
    main()
