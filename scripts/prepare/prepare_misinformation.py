#!/usr/bin/env python3

import argparse
from collections import Counter
from pathlib import Path
from typing import Union

import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split

from simteb.prepare_utils import push_dataset_dict


# The CSV version contains mixed/invalid UTF-8 bytes.
# Use the authors' XLSX release instead so that Sinhala text is preserved.
SOURCE_XLSX_URL = (
    "https://raw.githubusercontent.com/LIRNEasia/"
    "MisinformationCorpusSinhala/main/Corpus.xlsx"
)

TARGET_REPO = "sinhala-nlp/SiMTEB-Misinformation"

LABEL_MAP = {
    "CREDIBLE": 0,
    "FALSE": 1,
    "PARTIAL": 2,
    "UNCERTAIN": 3,
}


def load_source(source: Union[str, Path]) -> pd.DataFrame:
    """
    Load the misinformation corpus safely.

    The original CSV contains mixed/invalid UTF-8 bytes, so the default
    source is the XLSX version provided by the dataset authors.
    """
    source_str = str(source)
    source_lower = source_str.lower().split("?")[0]

    if source_lower.endswith(".xlsx"):
        return pd.read_excel(source_str, engine="openpyxl")

    if source_lower.endswith(".csv"):
        return pd.read_csv(source_str)

    raise ValueError(
        f"Unsupported input format: {source}\n"
        "Expected an .xlsx or .csv file."
    )


def choose_column(columns, exact=(), contains=()):
    """
    Find a column using exact names first, then substring matching.
    """
    lowered = {
        str(column).strip().lower(): column
        for column in columns
    }

    for name in exact:
        if name.lower() in lowered:
            return lowered[name.lower()]

    for column in columns:
        column_lower = str(column).strip().lower()

        if any(token in column_lower for token in contains):
            return column

    raise KeyError(
        "Could not identify a required column from: "
        f"{list(columns)}"
    )


def normalise_label(value: object) -> str:
    """
    Convert source labels to the four canonical SiMTEB labels.
    """
    if pd.isna(value):
        return ""

    label = str(value).strip().upper()

    # Handle minor spelling/format variations.
    label = label.replace("UN-CERTAIN", "UNCERTAIN")
    label = label.replace("UN CERTAIN", "UNCERTAIN")
    label = label.replace("PARTIALLY FALSE", "PARTIAL")
    label = label.replace("PARTIALLY-FALSE", "PARTIAL")
    label = label.replace("PARTIALLY_FALSE", "PARTIAL")

    return label


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the Sinhala misinformation corpus for SiMTEB "
            "classification evaluation."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Optional local Corpus.xlsx or Corpus.csv file. "
            "If omitted, the official Corpus.xlsx is downloaded."
        ),
    )

    parser.add_argument(
        "--repo-id",
        default=TARGET_REPO,
        help="Target Hugging Face dataset repository.",
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Fraction of examples used for the test split.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for the stratified train/test split.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare and validate the dataset without uploading it.",
    )

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load source
    # ------------------------------------------------------------------

    source = (
        args.input
        if args.input is not None
        else SOURCE_XLSX_URL
    )

    print(f"Loading: {source}")

    frame = load_source(source)

    print(f"Raw rows: {len(frame):,}")
    print("Columns:", list(frame.columns))

    # ------------------------------------------------------------------
    # Identify relevant columns
    # ------------------------------------------------------------------

    text_col = choose_column(
        frame.columns,
        exact=(
            "content",
            "text",
            "article",
            "body",
        ),
        contains=(
            "content",
            "article",
            "text",
            "body",
        ),
    )

    label_col = choose_column(
        frame.columns,
        exact=(
            "classification",
            "label",
            "class",
            "verdict",
        ),
        contains=(
            "class",
            "label",
            "verdict",
        ),
    )

    print(f"Text column:  {text_col}")
    print(f"Label column: {label_col}")

    # ------------------------------------------------------------------
    # Parse examples
    # ------------------------------------------------------------------

    rows = []

    skipped_empty = 0
    skipped_unknown_label = 0

    raw_label_counter = Counter()

    for _, row in frame.iterrows():

        if pd.isna(row[text_col]):
            text = ""
        else:
            text = str(row[text_col]).strip()

        raw_label = normalise_label(row[label_col])

        if raw_label:
            raw_label_counter[raw_label] += 1

        if not text:
            skipped_empty += 1
            continue

        if raw_label not in LABEL_MAP:
            skipped_unknown_label += 1
            continue

        rows.append(
            {
                "text": text,
                "label": LABEL_MAP[raw_label],
            }
        )

    print()
    print("Raw label distribution:")
    for label, count in sorted(raw_label_counter.items()):
        print(f"  {label}: {count:,}")

    print()
    print(f"Usable rows before deduplication: {len(rows):,}")
    print(f"Skipped empty documents:          {skipped_empty:,}")
    print(f"Skipped unknown labels:           {skipped_unknown_label:,}")

    if not rows:
        raise RuntimeError(
            "No usable rows were parsed from the source corpus."
        )

    # ------------------------------------------------------------------
    # Deduplicate
    # ------------------------------------------------------------------
    #
    # Exact duplicate documents are removed.
    #
    # If exactly the same text has two different labels, preparation
    # fails rather than silently choosing one.
    # ------------------------------------------------------------------

    by_text = {}

    duplicate_count = 0

    for row in rows:
        text = row["text"]
        label = row["label"]

        existing_label = by_text.get(text)

        if existing_label is not None:
            duplicate_count += 1

            if existing_label != label:
                raise ValueError(
                    "Conflicting labels found for an identical document."
                )

        by_text[text] = label

    rows = [
        {
            "text": text,
            "label": label,
        }
        for text, label in by_text.items()
    ]

    print(f"Exact duplicate occurrences removed: {duplicate_count:,}")
    print(f"Unique usable documents:             {len(rows):,}")

    # ------------------------------------------------------------------
    # Check final label distribution
    # ------------------------------------------------------------------

    label_names = {
        value: key
        for key, value in LABEL_MAP.items()
    }

    overall_counts = Counter(
        row["label"]
        for row in rows
    )

    print()
    print("Final class distribution:")

    for label_id in sorted(label_names):
        label_name = label_names[label_id]
        count = overall_counts.get(label_id, 0)

        print(
            f"  {label_id} ({label_name}): "
            f"{count:,}"
        )

    missing_classes = [
        label_name
        for label_id, label_name in label_names.items()
        if overall_counts.get(label_id, 0) == 0
    ]

    if missing_classes:
        raise RuntimeError(
            "One or more expected classes are missing: "
            f"{missing_classes}"
        )

    # ------------------------------------------------------------------
    # Stratified train/test split
    # ------------------------------------------------------------------

    labels = [
        row["label"]
        for row in rows
    ]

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

    # ------------------------------------------------------------------
    # Validate prepared splits
    # ------------------------------------------------------------------

    print()
    print("Prepared SiMTEB dataset:")

    for split_name, split in dataset.items():

        counts = Counter(split["label"])

        readable_counts = {
            label_names[label_id]: count
            for label_id, count in sorted(counts.items())
        }

        print(
            f"  {split_name}: "
            f"{len(split):,} examples | "
            f"{readable_counts}"
        )

    # There should be no exact document overlap after splitting.
    train_texts = set(dataset["train"]["text"])
    test_texts = set(dataset["test"]["text"])

    overlap = train_texts & test_texts

    print()
    print(
        "Exact train/test text overlap:",
        len(overlap),
    )

    if overlap:
        raise RuntimeError(
            f"Found {len(overlap)} exact documents appearing in "
            "both train and test."
        )

    print()
    print("Example:")
    print(ascii(dataset["train"][0]))

    # ------------------------------------------------------------------
    # Dry run
    # ------------------------------------------------------------------

    if args.dry_run:
        print()
        print("Dry run complete. Dataset was NOT uploaded.")
        return

    # ------------------------------------------------------------------
    # Upload
    # ------------------------------------------------------------------

    print()
    print(f"Uploading to: {args.repo_id}")

    push_dataset_dict(
        dataset,
        args.repo_id,
    )


if __name__ == "__main__":
    main()