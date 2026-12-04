#!/usr/bin/env python3

from __future__ import annotations

import argparse
import io
import unicodedata
import urllib.request
from collections import Counter

import pandas as pd
from datasets import Dataset

from simteb.prepare_utils import push_bidirectional_bitext_dataset


SOURCE_URL = (
    "https://raw.githubusercontent.com/"
    "Sinhala-NLP/SinGen/main/"
    "machine_translation/ta_si/ta_si.tsv"
)

TARGET_REPO = "sinhala-nlp/SiMTEB-TamSiPara"

FORWARD_CONFIG = "sin_Sinh-tam_Taml"
REVERSE_CONFIG = "tam_Taml-sin_Sinh"

DEFAULT_TEST_SIZE = 1000
DEFAULT_SEED = 42


def normalise_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""

    text = unicodedata.normalize("NFC", str(value))
    return " ".join(text.split()).strip()


def script_ratio(text: str, start: str, end: str) -> float:
    letters = [char for char in text if char.isalpha()]

    if not letters:
        return 0.0

    hits = sum(start <= char <= end for char in letters)
    return hits / len(letters)


def sinhala_ratio(text: str) -> float:
    return script_ratio(text, "\u0D80", "\u0DFF")


def tamil_ratio(text: str) -> float:
    return script_ratio(text, "\u0B80", "\u0BFF")


def download_bytes(url: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "SiMTEB-dataset-preparation/1.0"},
    )

    with urllib.request.urlopen(request) as response:
        return response.read()


def detect_columns(frame: pd.DataFrame) -> tuple[object, object]:
    scores: dict[object, dict[str, float]] = {}

    for column in frame.columns:
        values = [
            normalise_text(value)
            for value in frame[column].dropna().head(500)
        ]
        values = [value for value in values if value]

        if not values:
            continue

        scores[column] = {
            "sinhala": sum(sinhala_ratio(value) for value in values) / len(values),
            "tamil": sum(tamil_ratio(value) for value in values) / len(values),
        }

    print("Language-column scores:")
    for column, score in scores.items():
        print(
            f"  column {column!r}: "
            f"Sinhala={score['sinhala']:.4f}, Tamil={score['tamil']:.4f}"
        )

    if len(scores) < 2:
        raise RuntimeError("Could not identify two textual columns.")

    sinhala_col = max(scores, key=lambda col: scores[col]["sinhala"])
    tamil_col = max(scores, key=lambda col: scores[col]["tamil"])

    if sinhala_col == tamil_col:
        raise RuntimeError("Sinhala and Tamil resolved to the same column.")

    if scores[sinhala_col]["sinhala"] < 0.50:
        raise RuntimeError("Could not confidently identify the Sinhala column.")

    if scores[tamil_col]["tamil"] < 0.50:
        raise RuntimeError("Could not confidently identify the Tamil column.")

    return sinhala_col, tamil_col


def strict_one_to_one(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    unique = {}
    for row in rows:
        unique[(row["sentence1"], row["sentence2"])] = row

    deduplicated = list(unique.values())
    source_counts = Counter(row["sentence1"] for row in deduplicated)
    target_counts = Counter(row["sentence2"] for row in deduplicated)

    clean = [
        row
        for row in deduplicated
        if source_counts[row["sentence1"]] == 1
        and target_counts[row["sentence2"]] == 1
    ]

    print(f"Exact duplicate pairs removed: {len(rows) - len(deduplicated):,}")
    print(
        "Sinhala strings with multiple Tamil targets: "
        f"{sum(count > 1 for count in source_counts.values()):,}"
    )
    print(
        "Tamil strings with multiple Sinhala sources: "
        f"{sum(count > 1 for count in target_counts.values()):,}"
    )
    print(f"Strict one-to-one pairs: {len(clean):,}")

    return clean


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare SinGen TamSiPara as bidirectional Sinhala-Tamil "
            "SiMTEB bitext-mining configs."
        )
    )
    parser.add_argument("--source-url", default=SOURCE_URL)
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print(f"Downloading: {args.source_url}")
    raw_bytes = download_bytes(args.source_url)
    print(f"Downloaded: {len(raw_bytes):,} bytes")

    text = raw_bytes.decode("utf-8")

    # Read without assuming headers.  If the first row is a textual header it
    # will naturally be rejected by the script-ratio filter below.
    frame = pd.read_csv(
        io.StringIO(text),
        sep="\t",
        header=None,
        dtype=str,
        keep_default_na=False,
    )

    print(f"Raw rows: {len(frame):,}")
    print(f"Columns:  {list(frame.columns)}")

    if frame.shape[1] != 2:
        raise RuntimeError(
            "Expected exactly two TSV columns, but found "
            f"{frame.shape[1]}."
        )

    sinhala_col, tamil_col = detect_columns(frame)
    print(f"Sinhala column: {sinhala_col!r}")
    print(f"Tamil column:   {tamil_col!r}")

    rows = []
    skipped_empty = 0
    skipped_script = 0

    for _, source_row in frame.iterrows():
        sinhala = normalise_text(source_row[sinhala_col])
        tamil = normalise_text(source_row[tamil_col])

        if not sinhala or not tamil:
            skipped_empty += 1
            continue

        if sinhala_ratio(sinhala) < 0.50 or tamil_ratio(tamil) < 0.50:
            skipped_script += 1
            continue

        rows.append({"sentence1": sinhala, "sentence2": tamil})

    print(f"Usable aligned pairs:         {len(rows):,}")
    print(f"Empty pairs dropped:          {skipped_empty:,}")
    print(f"Script-mismatch rows dropped: {skipped_script:,}")

    rows = strict_one_to_one(rows)

    if len(rows) < args.test_size:
        raise RuntimeError(
            f"Only {len(rows):,} strict one-to-one pairs remain; "
            f"requested --test-size={args.test_size:,}."
        )

    sampled = (
        pd.DataFrame(rows)
        .sample(n=args.test_size, random_state=args.seed, replace=False)
        .reset_index(drop=True)
        .to_dict("records")
    )

    forward = Dataset.from_list(sampled)
    reverse = Dataset.from_list(
        [
            {
                "sentence1": row["sentence2"],
                "sentence2": row["sentence1"],
            }
            for row in sampled
        ]
    )

    print(f"Final held-out pairs: {len(forward):,}")
    print("Forward example:", ascii(forward[0]))
    print("Reverse example:", ascii(reverse[0]))

    if args.dry_run:
        print("Dry run complete. Dataset was NOT uploaded.")
        return

    revision = push_bidirectional_bitext_dataset(
        repo_id=args.repo_id,
        forward=forward,
        reverse=reverse,
        forward_config=FORWARD_CONFIG,
        reverse_config=REVERSE_CONFIG,
    )

    print("Pin this revision in both TamSiPara SiMTEB task classes:")
    print(revision)


if __name__ == "__main__":
    main()
