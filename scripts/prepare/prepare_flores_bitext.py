#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter

from datasets import Dataset, load_dataset

from simteb.prepare_utils import (
    push_bidirectional_bitext_dataset,
)


SOURCE_REPO = "mteb/flores"

# Pin the source resource used to construct SiMTEB.
SOURCE_REVISION = "69edd3336d102dd184dd531b57defac6c9c60c8f"

SOURCE_SPLIT = "devtest"

ENGLISH_COLUMN = "eng_Latn"
SINHALA_COLUMN = "sin_Sinh"

TARGET_REPO = "sinhala-nlp/SiMTEB-FLORES-EnSi"

FORWARD_CONFIG = "eng_Latn-sin_Sinh"
REVERSE_CONFIG = "sin_Sinh-eng_Latn"

EXPECTED_DEVTEST_SIZE = 1012


def contains_sinhala(text: str) -> bool:
    return any(
        "\u0D80" <= char <= "\u0DFF"
        for char in text
    )


def contains_latin(text: str) -> bool:
    return any(
        (
            "A" <= char <= "Z"
            or "a" <= char <= "z"
        )
        for char in text
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare bidirectional FLORES English-Sinhala "
            "bitext-mining evaluation data for SiMTEB."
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
        help="Prepare and validate without uploading.",
    )

    args = parser.parse_args()

    # ------------------------------------------------------------
    # Source information
    # ------------------------------------------------------------

    print(
        f"Source repository: {SOURCE_REPO}"
    )
    print(
        f"Source revision:   {SOURCE_REVISION}"
    )
    print(
        "Source config:     default"
    )
    print(
        f"Source split:      {SOURCE_SPLIT}"
    )

    # ------------------------------------------------------------
    # Load FLORES
    # ------------------------------------------------------------
    #
    # Important:
    #
    # mteb/flores has ONE HF configuration ("default").
    #
    # Individual languages such as:
    #
    #   eng_Latn
    #   sin_Sinh
    #
    # are columns, not Hugging Face configurations.
    # ------------------------------------------------------------

    raw = load_dataset(
        SOURCE_REPO,
        revision=SOURCE_REVISION,
        split=SOURCE_SPLIT,
    )

    print()
    print(
        f"Loaded rows: {len(raw):,}"
    )

    print(
        f"Number of language columns: "
        f"{len(raw.column_names):,}"
    )

    # ------------------------------------------------------------
    # Validate required language columns
    # ------------------------------------------------------------

    required_columns = {
        ENGLISH_COLUMN,
        SINHALA_COLUMN,
    }

    missing_columns = (
        required_columns
        - set(raw.column_names)
    )

    if missing_columns:
        raise RuntimeError(
            "Required FLORES language columns are missing: "
            f"{sorted(missing_columns)}"
        )

    print()
    print(
        f"English column: {ENGLISH_COLUMN}"
    )
    print(
        f"Sinhala column: {SINHALA_COLUMN}"
    )

    # ------------------------------------------------------------
    # Verify standard devtest size
    # ------------------------------------------------------------

    if len(raw) != EXPECTED_DEVTEST_SIZE:
        print()
        print(
            "WARNING: expected the standard FLORES devtest split "
            f"to contain {EXPECTED_DEVTEST_SIZE:,} rows, "
            f"but loaded {len(raw):,}."
        )

    # ------------------------------------------------------------
    # Build aligned pair list
    # ------------------------------------------------------------

    pairs = []

    skipped_empty = 0

    for example in raw:

        english = (
            ""
            if example[ENGLISH_COLUMN] is None
            else str(
                example[ENGLISH_COLUMN]
            ).strip()
        )

        sinhala = (
            ""
            if example[SINHALA_COLUMN] is None
            else str(
                example[SINHALA_COLUMN]
            ).strip()
        )

        if not english or not sinhala:
            skipped_empty += 1
            continue

        pairs.append(
            {
                "english": english,
                "sinhala": sinhala,
            }
        )

    print()
    print(
        f"Usable aligned pairs: {len(pairs):,}"
    )

    print(
        f"Skipped empty pairs: {skipped_empty:,}"
    )

    if not pairs:
        raise RuntimeError(
            "No usable English-Sinhala FLORES pairs found."
        )

    # ------------------------------------------------------------
    # Audit duplicates
    # ------------------------------------------------------------

    pair_counts = Counter(
        (
            pair["english"],
            pair["sinhala"],
        )
        for pair in pairs
    )

    exact_duplicate_pairs = sum(
        count - 1
        for count in pair_counts.values()
        if count > 1
    )

    english_counts = Counter(
        pair["english"]
        for pair in pairs
    )

    sinhala_counts = Counter(
        pair["sinhala"]
        for pair in pairs
    )

    repeated_english = sum(
        count > 1
        for count in english_counts.values()
    )

    repeated_sinhala = sum(
        count > 1
        for count in sinhala_counts.values()
    )

    print()
    print("Alignment audit:")

    print(
        f"  Exact duplicate pair occurrences: "
        f"{exact_duplicate_pairs:,}"
    )

    print(
        f"  Repeated English sentences: "
        f"{repeated_english:,}"
    )

    print(
        f"  Repeated Sinhala sentences: "
        f"{repeated_sinhala:,}"
    )

    # ------------------------------------------------------------
    # Do NOT resample or deduplicate FLORES
    # ------------------------------------------------------------
    #
    # We preserve the official FLORES devtest split exactly so that
    # SiMTEB results remain comparable with standard MTEB FLORES
    # evaluations.
    # ------------------------------------------------------------

    # ------------------------------------------------------------
    # Script sanity checks
    # ------------------------------------------------------------

    english_without_latin = sum(
        not contains_latin(
            pair["english"]
        )
        for pair in pairs
    )

    sinhala_without_sinhala = sum(
        not contains_sinhala(
            pair["sinhala"]
        )
        for pair in pairs
    )

    print()
    print("Script sanity checks:")

    print(
        "  English rows with no Latin characters: "
        f"{english_without_latin:,}"
    )

    print(
        "  Sinhala rows with no Sinhala characters: "
        f"{sinhala_without_sinhala:,}"
    )

    # These are diagnostics, not filters. Names, numbers and symbols
    # may occasionally cause unusual script ratios.

    # ------------------------------------------------------------
    # Forward direction: English -> Sinhala
    # ------------------------------------------------------------

    forward = Dataset.from_list(
        [
            {
                "sentence1": pair["english"],
                "sentence2": pair["sinhala"],
            }
            for pair in pairs
        ]
    )

    # ------------------------------------------------------------
    # Reverse direction: Sinhala -> English
    # ------------------------------------------------------------

    reverse = Dataset.from_list(
        [
            {
                "sentence1": pair["sinhala"],
                "sentence2": pair["english"],
            }
            for pair in pairs
        ]
    )

    # ------------------------------------------------------------
    # Validate correspondence
    # ------------------------------------------------------------

    if len(forward) != len(reverse):
        raise RuntimeError(
            "Forward and reverse datasets have different sizes."
        )

    for index in range(len(forward)):

        if (
            forward[index]["sentence1"]
            != reverse[index]["sentence2"]
        ):
            raise RuntimeError(
                f"Forward/reverse mismatch at row {index}."
            )

        if (
            forward[index]["sentence2"]
            != reverse[index]["sentence1"]
        ):
            raise RuntimeError(
                f"Forward/reverse mismatch at row {index}."
            )

    print()
    print(
        f"English -> Sinhala examples: "
        f"{len(forward):,}"
    )

    print(
        f"Sinhala -> English examples: "
        f"{len(reverse):,}"
    )

    # ------------------------------------------------------------
    # Show examples
    # ------------------------------------------------------------

    print()
    print("English -> Sinhala example:")
    print(
        ascii(
            forward[0]
        )
    )

    print()
    print("Sinhala -> English example:")
    print(
        ascii(
            reverse[0]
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
    # Upload both directions
    # ------------------------------------------------------------

    print()
    print(
        f"Uploading to: {args.repo_id}"
    )

    revision = push_bidirectional_bitext_dataset(
        repo_id=args.repo_id,
        forward=forward,
        reverse=reverse,
        forward_config=FORWARD_CONFIG,
        reverse_config=REVERSE_CONFIG,
        split="test",
    )

    print()
    print(
        "Preparation complete."
    )

    print(
        "Pin this revision in "
        "src/simteb/tasks/bitext_mining/flores.py:"
    )

    print(revision)


if __name__ == "__main__":
    main()