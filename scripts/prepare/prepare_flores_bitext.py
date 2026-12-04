#!/usr/bin/env python3

from __future__ import annotations

import argparse
import unicodedata
from collections import Counter

from datasets import Dataset, load_dataset
from huggingface_hub import HfApi

from simteb.prepare_utils import push_bidirectional_bitext_dataset


SOURCE_REPO = "mteb/flores"
SOURCE_CONFIG = "eng_Latn-sin_Sinh"
SOURCE_SPLIT = "devtest"

TARGET_REPO = "sinhala-nlp/SiMTEB-FLORES-EnSi"

FORWARD_CONFIG = "eng_Latn-sin_Sinh"
REVERSE_CONFIG = "sin_Sinh-eng_Latn"


def normalise_text(value: object) -> str:
    if value is None:
        return ""

    text = unicodedata.normalize("NFC", str(value))
    return " ".join(text.split()).strip()


def strict_one_to_one(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    unique = {}

    for row in rows:
        key = (row["sentence1"], row["sentence2"])
        unique[key] = row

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
        "Source strings with multiple targets: "
        f"{sum(count > 1 for count in source_counts.values()):,}"
    )
    print(
        "Target strings with multiple sources: "
        f"{sum(count > 1 for count in target_counts.values()):,}"
    )
    print(f"Strict one-to-one pairs: {len(clean):,}")

    return clean


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze FLORES English-Sinhala devtest as two directional "
            "SiMTEB bitext-mining configs."
        )
    )
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source_info = HfApi().dataset_info(SOURCE_REPO)
    print(f"Source repository: {SOURCE_REPO}")
    print(f"Source revision:   {source_info.sha}")
    print(f"Source config:     {SOURCE_CONFIG}")
    print(f"Source split:      {SOURCE_SPLIT}")

    raw = load_dataset(
        SOURCE_REPO,
        SOURCE_CONFIG,
        split=SOURCE_SPLIT,
    )

    print(f"Raw rows: {len(raw):,}")
    print(f"Columns:  {raw.column_names}")

    required = {"sentence1", "sentence2"}
    missing = required - set(raw.column_names)
    if missing:
        raise RuntimeError(
            f"FLORES source is missing columns {sorted(missing)}; "
            f"available columns are {raw.column_names}"
        )

    rows = []
    skipped_empty = 0

    for example in raw:
        english = normalise_text(example["sentence1"])
        sinhala = normalise_text(example["sentence2"])

        if not english or not sinhala:
            skipped_empty += 1
            continue

        rows.append({"sentence1": english, "sentence2": sinhala})

    print(f"Empty pairs dropped: {skipped_empty:,}")
    rows = strict_one_to_one(rows)

    if not rows:
        raise RuntimeError("No usable FLORES pairs remain.")

    forward = Dataset.from_list(rows)
    reverse = Dataset.from_list(
        [
            {
                "sentence1": row["sentence2"],
                "sentence2": row["sentence1"],
            }
            for row in rows
        ]
    )

    print(f"Forward ({FORWARD_CONFIG}): {len(forward):,}")
    print(f"Reverse ({REVERSE_CONFIG}): {len(reverse):,}")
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

    print("Pin this revision in both FLORES SiMTEB task classes:")
    print(revision)


if __name__ == "__main__":
    main()
