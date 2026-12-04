#!/usr/bin/env python3

from __future__ import annotations

import argparse
import io
import urllib.request
from collections import Counter

import pandas as pd
from datasets import Dataset, DatasetDict

from simteb.prepare_utils import push_dataset_dict


SOURCE_URL = (
    "https://raw.githubusercontent.com/"
    "Sinhala-NLP/SinGen/main/"
    "machine_translation/ta_si/ta_si.tsv"
)

TARGET_REPO = "sinhala-nlp/SiMTEB-TamSiPara"

DEFAULT_TEST_SIZE = 1000
DEFAULT_SEED = 42


def download_tsv(url: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "SiMTEB-dataset-preparation/1.0",
        },
    )

    with urllib.request.urlopen(request) as response:
        return response.read()


def sinhala_ratio(text: str) -> float:
    letters = [
        char
        for char in text
        if char.isalpha()
    ]

    if not letters:
        return 0.0

    sinhala = sum(
        "\u0D80" <= char <= "\u0DFF"
        for char in letters
    )

    return sinhala / len(letters)


def tamil_ratio(text: str) -> float:
    letters = [
        char
        for char in text
        if char.isalpha()
    ]

    if not letters:
        return 0.0

    tamil = sum(
        "\u0B80" <= char <= "\u0BFF"
        for char in letters
    )

    return tamil / len(letters)


def detect_language_columns(frame: pd.DataFrame) -> tuple[str, str]:
    """
    Detect Sinhala and Tamil columns from Unicode script statistics.

    This avoids depending on the exact column names used in the source TSV.
    """

    scores = {}

    for column in frame.columns:
        values = (
            frame[column]
            .dropna()
            .astype(str)
            .head(500)
        )

        if len(values) == 0:
            continue

        si_score = sum(
            sinhala_ratio(value)
            for value in values
        ) / len(values)

        ta_score = sum(
            tamil_ratio(value)
            for value in values
        ) / len(values)

        scores[column] = {
            "sinhala": si_score,
            "tamil": ta_score,
        }

    if not scores:
        raise RuntimeError(
            "Could not inspect any text columns in source TSV."
        )

    print()
    print("Language-column scores:")

    for column, score in scores.items():
        print(
            f"  {column!r}: "
            f"Sinhala={score['sinhala']:.4f}, "
            f"Tamil={score['tamil']:.4f}"
        )

    sinhala_column = max(
        scores,
        key=lambda column: scores[column]["sinhala"],
    )

    tamil_column = max(
        scores,
        key=lambda column: scores[column]["tamil"],
    )

    if sinhala_column == tamil_column:
        raise RuntimeError(
            "Sinhala and Tamil were detected as the same column."
        )

    if scores[sinhala_column]["sinhala"] < 0.50:
        raise RuntimeError(
            "Could not confidently identify a Sinhala column."
        )

    if scores[tamil_column]["tamil"] < 0.50:
        raise RuntimeError(
            "Could not confidently identify a Tamil column."
        )

    return sinhala_column, tamil_column


def load_source(url: str) -> pd.DataFrame:
    print(f"Downloading: {url}")

    raw = download_tsv(url)

    print(
        f"Downloaded: {len(raw):,} bytes"
    )

    text = raw.decode("utf-8")

    # First try assuming the TSV has a header.
    frame = pd.read_csv(
        io.StringIO(text),
        sep="\t",
        dtype=str,
    )

    # If pandas interpreted the first data row as headers and we only
    # have obviously sentence-like column names, retry without a header.
    if len(frame.columns) == 2:
        column_names = [
            str(column)
            for column in frame.columns
        ]

        looks_like_data = any(
            sinhala_ratio(column) > 0.50
            or tamil_ratio(column) > 0.50
            for column in column_names
        )

        if looks_like_data:
            frame = pd.read_csv(
                io.StringIO(text),
                sep="\t",
                dtype=str,
                header=None,
                names=[
                    "column_0",
                    "column_1",
                ],
            )

    return frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the Tamil-Sinhala parallel data from SinGen "
            "for SiMTEB bitext mining."
        )
    )

    parser.add_argument(
        "--source-url",
        default=SOURCE_URL,
        help="Source TSV URL.",
    )

    parser.add_argument(
        "--repo-id",
        default=TARGET_REPO,
        help="Target Hugging Face repository.",
    )

    parser.add_argument(
        "--test-size",
        type=int,
        default=DEFAULT_TEST_SIZE,
        help="Number of aligned pairs retained for bitext evaluation.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Sampling seed.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare and inspect without uploading.",
    )

    args = parser.parse_args()

    # ------------------------------------------------------------
    # Load source TSV
    # ------------------------------------------------------------

    frame = load_source(
        args.source_url
    )

    print()
    print(
        f"Raw rows: {len(frame):,}"
    )

    print(
        f"Columns: {list(frame.columns)}"
    )

    if len(frame.columns) < 2:
        raise RuntimeError(
            "Expected at least two columns in the Tamil-Sinhala TSV."
        )

    # ------------------------------------------------------------
    # Detect Sinhala/Tamil columns
    # ------------------------------------------------------------

    sinhala_col, tamil_col = detect_language_columns(
        frame
    )

    print()
    print(
        f"Sinhala column: {sinhala_col}"
    )

    print(
        f"Tamil column:   {tamil_col}"
    )

    # ------------------------------------------------------------
    # Convert aligned pairs
    # ------------------------------------------------------------

    rows = []

    skipped_empty = 0
    skipped_wrong_script = 0

    for _, row in frame.iterrows():

        sinhala = (
            ""
            if pd.isna(row[sinhala_col])
            else str(row[sinhala_col]).strip()
        )

        tamil = (
            ""
            if pd.isna(row[tamil_col])
            else str(row[tamil_col]).strip()
        )

        if not sinhala or not tamil:
            skipped_empty += 1
            continue

        # Basic language sanity check.
        if (
            sinhala_ratio(sinhala) < 0.50
            or tamil_ratio(tamil) < 0.50
        ):
            skipped_wrong_script += 1
            continue

        rows.append(
            {
                "sentence1": sinhala,
                "sentence2": tamil,
            }
        )

    print()
    print(
        f"Usable aligned pairs: {len(rows):,}"
    )

    print(
        f"Skipped empty pairs: {skipped_empty:,}"
    )

    print(
        f"Skipped script-mismatch pairs: "
        f"{skipped_wrong_script:,}"
    )

    if not rows:
        raise RuntimeError(
            "No usable Tamil-Sinhala aligned pairs found."
        )

    # ------------------------------------------------------------
    # Exact pair deduplication
    # ------------------------------------------------------------

    unique_pairs = {}

    for row in rows:
        key = (
            row["sentence1"],
            row["sentence2"],
        )

        unique_pairs[key] = row

    deduplicated = list(
        unique_pairs.values()
    )

    print()
    print(
        "Exact duplicate pair occurrences removed: "
        f"{len(rows) - len(deduplicated):,}"
    )

    print(
        f"Unique aligned pairs: "
        f"{len(deduplicated):,}"
    )

    # ------------------------------------------------------------
    # Check one-to-many / many-to-one alignments
    # ------------------------------------------------------------

    sinhala_counts = Counter(
        row["sentence1"]
        for row in deduplicated
    )

    tamil_counts = Counter(
        row["sentence2"]
        for row in deduplicated
    )

    repeated_sinhala = sum(
        count > 1
        for count in sinhala_counts.values()
    )

    repeated_tamil = sum(
        count > 1
        for count in tamil_counts.values()
    )

    print()
    print(
        "Sinhala sentences aligned to multiple Tamil sentences: "
        f"{repeated_sinhala:,}"
    )

    print(
        "Tamil sentences aligned to multiple Sinhala sentences: "
        f"{repeated_tamil:,}"
    )

    # For standard bitext mining we want a one-to-one gold set.
    # Drop any sentence that participates in more than one alignment.

    one_to_one = [
        row
        for row in deduplicated
        if (
            sinhala_counts[row["sentence1"]] == 1
            and tamil_counts[row["sentence2"]] == 1
        )
    ]

    print()
    print(
        f"Strict one-to-one pairs: "
        f"{len(one_to_one):,}"
    )

    if len(one_to_one) < args.test_size:
        raise RuntimeError(
            f"Only {len(one_to_one):,} strict one-to-one pairs "
            f"remain, but --test-size={args.test_size:,}."
        )

    # ------------------------------------------------------------
    # Fixed deterministic test sample
    # ------------------------------------------------------------

    test_frame = (
        pd.DataFrame(one_to_one)
        .sample(
            n=args.test_size,
            random_state=args.seed,
            replace=False,
        )
        .reset_index(drop=True)
    )

    test_dataset = Dataset.from_pandas(
        test_frame,
        preserve_index=False,
    )

    dataset = DatasetDict(
        {
            "test": test_dataset,
        }
    )

    # ------------------------------------------------------------
    # Final audit
    # ------------------------------------------------------------

    print()
    print(
        f"Final SiMTEB test size: "
        f"{len(dataset['test']):,}"
    )

    print()
    print("Example:")
    print(
        ascii(
            dataset["test"][0]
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
        dataset,
        args.repo_id,
    )

    print()
    print(
        "Preparation complete."
    )

    print(
        "Pin this revision in "
        "TamSiParaSinhalaTamilBitextMining:"
    )

    print(revision)


if __name__ == "__main__":
    main()