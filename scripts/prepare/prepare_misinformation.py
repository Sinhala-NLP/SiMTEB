#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split

from simteb.prepare_utils import push_dataset_dict


DEFAULT_SOURCE = (
    "https://raw.githubusercontent.com/"
    "LIRNEasia/MisinformationCorpusSinhala/main/Corpus.xlsx"
)

TARGET_REPO = "sinhala-nlp/SiMTEB-Misinformation"

LABEL_MAP = {
    "CREDIBLE": 0,
    "FALSE": 1,
    "PARTIAL": 2,
    "UNCERTAIN": 3,
}

ID_TO_LABEL = {
    value: key
    for key, value in LABEL_MAP.items()
}

EXPECTED_RAW_ROWS = 3000


def load_source(source: str | Path) -> pd.DataFrame:
    """
    Load the released Sinhala misinformation Excel workbook.

    The CSV release is not used because its Sinhala text is corrupted.
    """

    source_str = str(source)

    return pd.read_excel(
        source_str,
        engine="openpyxl",
    )


def normalise_label(value: object) -> str:
    """
    Convert the source `type` field into one of the four canonical labels.

    Important:
    Excel/pandas interprets cells containing FALSE as Boolean False,
    so Boolean False must explicitly be mapped back to the label "FALSE".
    """

    if isinstance(value, (bool, np.bool_)):
        if value is False or not bool(value):
            return "FALSE"

        raise ValueError(
            f"Unexpected Boolean True value in label column: {value!r}"
        )

    if pd.isna(value):
        return ""

    label = str(value).strip().upper()

    aliases = {
        "CREDIBLE": "CREDIBLE",
        "FALSE": "FALSE",
        "PARTIAL": "PARTIAL",
        "UNCERTAIN": "UNCERTAIN",
        "UN-CERTAIN": "UNCERTAIN",
        "UN CERTAIN": "UNCERTAIN",
        "UN_CERTAIN": "UNCERTAIN",
    }

    return aliases.get(label, label)


def contains_sinhala(text: str) -> bool:
    """
    Return True if the text contains at least one Sinhala Unicode character.
    """

    return any(
        "\u0D80" <= char <= "\u0DFF"
        for char in text
    )


def print_label_distribution(
    title: str,
    labels: list[str],
) -> None:
    counts = Counter(labels)

    print()
    print(title)

    for label in LABEL_MAP:
        print(
            f"  {label:<10} "
            f"{counts.get(label, 0):>6,}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the LIRNEasia Sinhala misinformation corpus "
            "for SiMTEB classification."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Optional local Corpus.xlsx file. "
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
        help="Fraction of the cleaned dataset used for testing.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the stratified train/test split.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare and validate without uploading to Hugging Face.",
    )

    args = parser.parse_args()

    # ------------------------------------------------------------
    # Load source
    # ------------------------------------------------------------

    source = (
        args.input
        if args.input is not None
        else DEFAULT_SOURCE
    )

    print(f"Loading: {source}")

    frame = load_source(source)

    print()
    print(f"Raw rows: {len(frame):,}")
    print(f"Columns: {list(frame.columns)}")

    # ------------------------------------------------------------
    # Validate source structure
    # ------------------------------------------------------------

    required_columns = {
        "type",
        "content",
    }

    missing_columns = (
        required_columns
        - set(frame.columns)
    )

    if missing_columns:
        raise RuntimeError(
            "Required columns are missing: "
            f"{sorted(missing_columns)}\n"
            f"Available columns: {list(frame.columns)}"
        )

    if len(frame) != EXPECTED_RAW_ROWS:
        print()
        print(
            "WARNING: expected "
            f"{EXPECTED_RAW_ROWS:,} rows from the released workbook, "
            f"but loaded {len(frame):,}."
        )

    # ------------------------------------------------------------
    # Parse source labels and texts
    # ------------------------------------------------------------

    parsed_rows = []

    skipped_empty_text = 0
    skipped_missing_label = 0
    unexpected_labels = Counter()

    raw_labels = []

    for _, source_row in frame.iterrows():

        text_value = source_row["content"]
        label_value = source_row["type"]

        text = (
            ""
            if pd.isna(text_value)
            else str(text_value).strip()
        )

        label_name = normalise_label(label_value)

        if label_name:
            raw_labels.append(label_name)

        if not text:
            skipped_empty_text += 1
            continue

        if not label_name:
            skipped_missing_label += 1
            continue

        if label_name not in LABEL_MAP:
            unexpected_labels[label_name] += 1
            continue

        parsed_rows.append(
            {
                "text": text,
                "label_name": label_name,
                "label": LABEL_MAP[label_name],
            }
        )

    print_label_distribution(
        "Raw label distribution:",
        raw_labels,
    )

    if unexpected_labels:
        raise RuntimeError(
            "Unexpected labels found in source data: "
            f"{dict(unexpected_labels)}"
        )

    print()
    print(
        f"Rows with usable text + label: "
        f"{len(parsed_rows):,}"
    )
    print(
        f"Skipped empty text: "
        f"{skipped_empty_text:,}"
    )
    print(
        f"Skipped missing labels: "
        f"{skipped_missing_label:,}"
    )

    # ------------------------------------------------------------
    # Inspect Sinhala content
    # ------------------------------------------------------------

    no_sinhala = sum(
        not contains_sinhala(row["text"])
        for row in parsed_rows
    )

    print()
    print(
        "Documents containing no Sinhala-script characters: "
        f"{no_sinhala:,}"
    )

    # Do not automatically remove them here.
    # They may contain legitimate material, URLs, names, etc.
    # This diagnostic is only for auditing.

    # ------------------------------------------------------------
    # Group exact duplicate texts
    # ------------------------------------------------------------

    grouped = defaultdict(list)

    for row in parsed_rows:
        grouped[row["text"]].append(row)

    duplicated_texts = {
        text: rows
        for text, rows in grouped.items()
        if len(rows) > 1
    }

    duplicate_extra_occurrences = sum(
        len(rows) - 1
        for rows in duplicated_texts.values()
    )

    print()
    print(
        f"Unique texts appearing more than once: "
        f"{len(duplicated_texts):,}"
    )
    print(
        f"Extra duplicate occurrences: "
        f"{duplicate_extra_occurrences:,}"
    )

    # ------------------------------------------------------------
    # Separate clean duplicates from conflicting duplicates
    # ------------------------------------------------------------

    conflicting_texts = set()
    same_label_duplicate_texts = set()

    for text, rows in duplicated_texts.items():

        labels = {
            row["label"]
            for row in rows
        }

        if len(labels) > 1:
            conflicting_texts.add(text)
        else:
            same_label_duplicate_texts.add(text)

    print(
        f"Duplicate texts with identical labels: "
        f"{len(same_label_duplicate_texts):,}"
    )

    print(
        f"Duplicate texts with conflicting labels: "
        f"{len(conflicting_texts):,}"
    )

    # For conflicting duplicates, remove every occurrence.
    # We do not arbitrarily choose one annotation.
    if conflicting_texts:
        print()
        print(
            "Conflicting duplicate texts will be removed "
            "from all splits."
        )

        for index, text in enumerate(
            sorted(conflicting_texts),
            start=1,
        ):
            labels = sorted(
                {
                    ID_TO_LABEL[row["label"]]
                    for row in grouped[text]
                }
            )

            print(
                f"  Conflict {index}: "
                f"labels={labels}, "
                f"occurrences={len(grouped[text])}"
            )

    # ------------------------------------------------------------
    # Construct clean unique dataset
    # ------------------------------------------------------------

    clean_rows = []

    for text, rows in grouped.items():

        # Drop all occurrences of conflicting duplicate texts.
        if text in conflicting_texts:
            continue

        # For ordinary duplicates, retain exactly one copy.
        representative = rows[0]

        clean_rows.append(
            {
                "text": representative["text"],
                "label": representative["label"],
            }
        )

    print()
    print(
        f"Clean unique documents: "
        f"{len(clean_rows):,}"
    )

    # ------------------------------------------------------------
    # Validate final class distribution
    # ------------------------------------------------------------

    clean_label_names = [
        ID_TO_LABEL[row["label"]]
        for row in clean_rows
    ]

    print_label_distribution(
        "Clean class distribution:",
        clean_label_names,
    )

    missing_classes = [
        label
        for label in LABEL_MAP
        if label not in set(clean_label_names)
    ]

    if missing_classes:
        raise RuntimeError(
            "One or more expected classes disappeared after cleaning: "
            f"{missing_classes}"
        )

    # ------------------------------------------------------------
    # Create deterministic stratified train/test split
    # ------------------------------------------------------------

    labels = [
        row["label"]
        for row in clean_rows
    ]

    train_rows, test_rows = train_test_split(
        clean_rows,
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

    # ------------------------------------------------------------
    # Validate prepared splits
    # ------------------------------------------------------------

    print()
    print("Prepared SiMTEB splits:")

    for split_name, split in dataset.items():

        counts = Counter(split["label"])

        readable_counts = {
            ID_TO_LABEL[label_id]: count
            for label_id, count in sorted(counts.items())
        }

        print(
            f"  {split_name:<5} "
            f"{len(split):>6,} examples | "
            f"{readable_counts}"
        )

    # ------------------------------------------------------------
    # Check for exact leakage
    # ------------------------------------------------------------

    train_texts = set(
        dataset["train"]["text"]
    )

    test_texts = set(
        dataset["test"]["text"]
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
        raise RuntimeError(
            "Exact document leakage detected between "
            "train and test."
        )

    # ------------------------------------------------------------
    # Display one example
    # ------------------------------------------------------------

    print()
    print("Example:")
    print(dataset["train"][0])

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
        dataset,
        args.repo_id,
    )

    print()
    print("Preparation complete.")
    print(
        "Pin this revision in the SiMTEB task metadata:"
    )
    print(revision)


if __name__ == "__main__":
    main()