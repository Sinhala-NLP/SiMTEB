#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter

from datasets import DatasetDict, load_dataset

from simteb.prepare_utils import (
    first_existing,
    push_dataset_dict,
)


SOURCE_REPO = "sinhala-nlp/NSINA-Categories"

TARGET_REPO = "sinhala-nlp/SiMTEB-NSina-Clustering"


# These are deliberately written in canonical/simple forms.
# first_existing() now handles case, spaces, underscores, etc.
TEXT_CANDIDATES = [
    "news_content",
    "content",
    "body",
    "article",
    "text",
    "news",
]

LABEL_CANDIDATES = [
    "category",
    "label",
    "news_category",
    "class",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare NSina news categories as a SiMTEB "
            "clustering dataset."
        )
    )

    parser.add_argument(
        "--repo-id",
        default=TARGET_REPO,
        help="Target Hugging Face repository.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare and inspect without uploading.",
    )

    args = parser.parse_args()

    # ------------------------------------------------------------
    # Load original dataset
    # ------------------------------------------------------------

    print(f"Loading: {SOURCE_REPO}")

    raw = load_dataset(SOURCE_REPO)

    print()
    print("Available splits:")

    for split_name, split in raw.items():
        print(
            f"  {split_name}: "
            f"{len(split):,} examples"
        )

    # ------------------------------------------------------------
    # Detect source columns
    # ------------------------------------------------------------

    first_split = next(
        iter(raw.values())
    )

    print()
    print(
        "Source columns:",
        first_split.column_names,
    )

    text_col = first_existing(
        first_split.column_names,
        TEXT_CANDIDATES,
    )

    label_col = first_existing(
        first_split.column_names,
        LABEL_CANDIDATES,
    )

    print()
    print(f"Text column:  {text_col}")
    print(f"Label column: {label_col}")

    # Expected for the current source release:
    #
    # Text column:  News Content
    # Label column: Category

    # ------------------------------------------------------------
    # Convert examples
    # ------------------------------------------------------------

    def convert(example):
        text_value = example[text_col]
        label_value = example[label_col]

        text = (
            ""
            if text_value is None
            else str(text_value).strip()
        )

        label = (
            ""
            if label_value is None
            else str(label_value).strip()
        )

        return {
            "sentences": text,
            "labels": label,
        }

    prepared = DatasetDict()

    for split_name, split in raw.items():

        converted = split.map(
            convert,
            remove_columns=split.column_names,
            desc=f"Preparing {split_name}",
        )

        # --------------------------------------------------------
        # Remove empty rows
        # --------------------------------------------------------

        before = len(converted)

        converted = converted.filter(
            lambda example: (
                bool(example["sentences"])
                and bool(example["labels"])
            ),
            desc=f"Removing empty rows from {split_name}",
        )

        removed = before - len(converted)

        if removed:
            print(
                f"{split_name}: removed "
                f"{removed:,} empty examples"
            )

        prepared[split_name] = converted

    # ------------------------------------------------------------
    # Audit prepared data
    # ------------------------------------------------------------

    print()
    print("Prepared splits:")

    for split_name, split in prepared.items():

        distribution = Counter(
            split["labels"]
        )

        print()
        print(
            f"{split_name}: "
            f"{len(split):,} examples"
        )

        print("Category distribution:")

        for label, count in sorted(
            distribution.items(),
            key=lambda item: (
                -item[1],
                item[0],
            ),
        ):
            print(
                f"  {label}: "
                f"{count:,}"
            )

    # ------------------------------------------------------------
    # Check exact duplicates and train/test leakage
    # ------------------------------------------------------------

    print()
    print("Duplicate audit:")

    for split_name, split in prepared.items():

        texts = split["sentences"]

        unique_count = len(
            set(texts)
        )

        duplicates = (
            len(texts)
            - unique_count
        )

        print(
            f"  {split_name}: "
            f"{duplicates:,} duplicate occurrences"
        )

    if (
        "train" in prepared
        and "test" in prepared
    ):
        train_texts = set(
            prepared["train"]["sentences"]
        )

        test_texts = set(
            prepared["test"]["sentences"]
        )

        overlap = (
            train_texts
            & test_texts
        )

        print()
        print(
            "Exact train/test text overlap: "
            f"{len(overlap):,}"
        )

        if overlap:
            print(
                "WARNING: exact articles occur in both "
                "the source train and test splits."
            )

    # ------------------------------------------------------------
    # Show example
    # ------------------------------------------------------------

    first_split_name = next(
        iter(prepared)
    )

    print()
    print("Example:")
    print(
        ascii(
            prepared[first_split_name][0]
        )
    )

    # ------------------------------------------------------------
    # Dry run
    # ------------------------------------------------------------

    if args.dry_run:

        print()
        print(
            "Dry run complete. "
            "Dataset was NOT uploaded."
        )

        return

    # ------------------------------------------------------------
    # Upload
    # ------------------------------------------------------------

    print()
    print(
        f"Uploading to: {args.repo_id}"
    )

    revision = push_dataset_dict(
        prepared,
        args.repo_id,
    )

    print()
    print("Preparation complete.")
    print(
        "Pin this revision in "
        "src/simteb/tasks/clustering/nsina.py:"
    )
    print(revision)


if __name__ == "__main__":
    main()