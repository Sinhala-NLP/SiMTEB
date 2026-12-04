#!/usr/bin/env python3

from __future__ import annotations

import argparse
import unicodedata
from collections import Counter

from datasets import Dataset, load_dataset
from huggingface_hub import HfApi

from simteb.prepare_utils import push_bidirectional_bitext_dataset


SOURCE_REPO = "sinhala-nlp/pali-sinhala"
SOURCE_SPLIT = "train"

TARGET_REPO = "sinhala-nlp/SiMTEB-Pali-Sinhala"

FORWARD_CONFIG = "pli_Sinh-sin_Sinh"
REVERSE_CONFIG = "sin_Sinh-pli_Sinh"

DEFAULT_TEST_SIZE = 1000


def normalise_text(value: object) -> str:
    if value is None:
        return ""

    text = unicodedata.normalize("NFC", str(value))
    return " ".join(text.split()).strip()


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
        "Pali strings with multiple Sinhala targets: "
        f"{sum(count > 1 for count in source_counts.values()):,}"
    )
    print(
        "Sinhala strings with multiple Pali sources: "
        f"{sum(count > 1 for count in target_counts.values()):,}"
    )
    print(f"Strict one-to-one pairs: {len(clean):,}")

    return clean


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the SinGen Pali-Sinhala held-out set as two directional "
            "SiMTEB bitext-mining configs."
        )
    )
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source_info = HfApi().dataset_info(SOURCE_REPO)
    print(f"Source repository: {SOURCE_REPO}")
    print(f"Source revision:   {source_info.sha}")

    raw = load_dataset(SOURCE_REPO, split=SOURCE_SPLIT)

    required = {"pali_text", "sinhala_text"}
    missing = required - set(raw.column_names)
    if missing:
        raise RuntimeError(
            f"Pali-Sinhala source is missing {sorted(missing)}; "
            f"available columns are {raw.column_names}"
        )

    if len(raw) < args.test_size:
        raise RuntimeError(
            f"Source has only {len(raw):,} rows; requested {args.test_size:,}."
        )

    # SinGen's Pali->Sinhala evaluations use the final 1,000 rows as the
    # held-out test pool.  Keep the same pool for SiMTEB before ambiguity
    # cleaning so the benchmark remains aligned with that evaluation setup.
    held_out = raw.select(range(len(raw) - args.test_size, len(raw)))

    print(f"Source rows:          {len(raw):,}")
    print(f"Held-out final rows:  {len(held_out):,}")

    rows = []
    skipped_empty = 0

    for example in held_out:
        pali = normalise_text(example["pali_text"])
        sinhala = normalise_text(example["sinhala_text"])

        if not pali or not sinhala:
            skipped_empty += 1
            continue

        rows.append({"sentence1": pali, "sentence2": sinhala})

    print(f"Empty pairs dropped: {skipped_empty:,}")
    rows = strict_one_to_one(rows)

    if not rows:
        raise RuntimeError("No usable Pali-Sinhala pairs remain.")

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

    print("Pin this revision in both Pali-Sinhala SiMTEB task classes:")
    print(revision)


if __name__ == "__main__":
    main()
