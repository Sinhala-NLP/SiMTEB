#!/usr/bin/env python3

from __future__ import annotations

import argparse
import re
from collections import Counter

from datasets import Dataset, DatasetDict, load_dataset

from simteb.prepare_utils import push_dataset_dict


SOURCE_REPO = "sinhala-nlp/named-entity-recognition"
TARGET_REPO = "sinhala-nlp/SiMTEB-EntityTypes"

LABEL_ORDER = [
    "PER",
    "ORG",
    "LOC",
]

LABEL_TO_ID = {
    label: index
    for index, label in enumerate(LABEL_ORDER)
}


def parse_listish(value) -> list[str]:
    """
    Parse either:

        ["a", "b", "c"]

    or the string representation used by the released TSV:

        [a, b, c]

    The Sinhala NER HF dataset stores tokens and ner_tags as
    stringified list-like fields rather than Sequence(ClassLabel).
    """

    if value is None:
        return []

    if isinstance(value, (list, tuple)):
        return [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

    text = str(value).strip()

    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]

    if not text.strip():
        return []

    items = []

    for item in text.split(","):
        item = item.strip()

        if not item:
            continue

        # Remove simple surrounding quotes introduced by TSV
        # serialisation.
        item = item.strip("'\"")

        if item:
            items.append(item)

    return items


def tokens_to_text(value) -> str:
    """
    Reconstruct a readable sentence from the stringified token list.

    Exact token-level alignment is not required for this SiMTEB task:
    the target is the set of entity TYPES occurring in the sentence.
    """

    tokens = parse_listish(value)

    text = " ".join(tokens).strip()

    # Cosmetic punctuation cleanup.
    text = re.sub(
        r"\s+([.!?;:])",
        r"\1",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def canonical_entity_tag(tag: str) -> str | None:
    """
    Map source NER tags to the three entity types used by SiMTEB.

    Supports both the current flat labels:

        PER
        ORG
        LOC

    and BIO/BILOU variants such as:

        B-PER
        I-PER
        B-ORG
        U-LOC
    """

    value = str(tag).strip().upper()

    if not value or value == "O":
        return None

    # Remove BIO/BILOU prefixes if present.
    value = re.sub(
        r"^(B|I|E|S|U|L)-",
        "",
        value,
    )

    aliases = {
        "PER": "PER",
        "PERSON": "PER",

        "ORG": "ORG",
        "ORGANIZATION": "ORG",
        "ORGANISATION": "ORG",

        "LOC": "LOC",
        "LOCATION": "LOC",
    }

    return aliases.get(value)


def extract_entity_types(value) -> list[str]:
    """
    Extract the unique entity types occurring in one sentence.
    """

    tags = parse_listish(value)

    present = set()

    for tag in tags:
        entity_type = canonical_entity_tag(tag)

        if entity_type is not None:
            present.add(entity_type)

    return sorted(
        present,
        key=LABEL_TO_ID.get,
    )


def convert_split(split, split_name: str):
    rows = []

    no_entity = 0
    empty_text = 0
    malformed_tags = 0

    combinations = Counter()

    print()
    print(
        f"{split_name} source features:",
        split.features,
    )

    if len(split) > 0:
        print()
        print(
            f"{split_name} raw example:"
        )
        print(
            ascii(split[0])
        )

        print()
        print(
            "Raw tokens type:",
            type(split[0]["tokens"]).__name__,
        )

        print(
            "Raw ner_tags type:",
            type(split[0]["ner_tags"]).__name__,
        )

    for example in split:

        text = tokens_to_text(
            example["tokens"]
        )

        if not text:
            empty_text += 1
            continue

        raw_tags = parse_listish(
            example["ner_tags"]
        )

        if not raw_tags:
            malformed_tags += 1
            continue

        present = extract_entity_types(
            example["ner_tags"]
        )

        # For the multilabel task we retain only sentences containing
        # at least one PER, ORG or LOC entity.
        if not present:
            no_entity += 1
            continue

        label_ids = [
            LABEL_TO_ID[label]
            for label in present
        ]

        combinations[
            tuple(present)
        ] += 1

        rows.append(
            {
                "text": text,
                "label": label_ids,
            }
        )

    prepared = Dataset.from_list(rows)

    return (
        prepared,
        no_entity,
        empty_text,
        malformed_tags,
        combinations,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare sentence-level Sinhala entity-type "
            "multilabel classification for SiMTEB."
        )
    )

    parser.add_argument(
        "--repo-id",
        default=TARGET_REPO,
        help="Target Hugging Face dataset repository.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare and validate without uploading.",
    )

    args = parser.parse_args()

    # ------------------------------------------------------------
    # Load source NER corpus
    # ------------------------------------------------------------

    print(
        f"Loading: {SOURCE_REPO}"
    )

    raw = load_dataset(
        SOURCE_REPO
    )

    print()
    print(
        "Available splits:",
        list(raw.keys()),
    )

    required = {
        "train",
        "test",
    }

    missing = (
        required
        - set(raw.keys())
    )

    if missing:
        raise RuntimeError(
            "Missing expected NER splits: "
            f"{sorted(missing)}"
        )

    # ------------------------------------------------------------
    # Validate source columns
    # ------------------------------------------------------------

    for split_name in (
        "train",
        "test",
    ):
        required_columns = {
            "tokens",
            "ner_tags",
        }

        missing_columns = (
            required_columns
            - set(
                raw[split_name].column_names
            )
        )

        if missing_columns:
            raise RuntimeError(
                f"{split_name} is missing columns: "
                f"{sorted(missing_columns)}"
            )

    # ------------------------------------------------------------
    # Convert source NER to sentence-level multilabel task
    # ------------------------------------------------------------

    prepared_splits = {}

    for split_name in (
        "train",
        "test",
    ):

        (
            prepared,
            no_entity,
            empty_text,
            malformed_tags,
            combinations,
        ) = convert_split(
            raw[split_name],
            split_name,
        )

        prepared_splits[
            split_name
        ] = prepared

        print()
        print(
            f"{split_name}: "
            f"{len(prepared):,} retained"
        )

        print(
            f"{split_name}: "
            f"{no_entity:,} sentences without "
            "PER/ORG/LOC dropped"
        )

        print(
            f"{split_name}: "
            f"{empty_text:,} empty-text rows dropped"
        )

        print(
            f"{split_name}: "
            f"{malformed_tags:,} malformed-tag rows dropped"
        )

        print()
        print(
            f"{split_name} label combinations:"
        )

        for labels, count in (
            combinations.most_common()
        ):
            print(
                f"  {'+'.join(labels):<15} "
                f"{count:,}"
            )

    dataset = DatasetDict(
        prepared_splits
    )

    # ------------------------------------------------------------
    # Ensure conversion actually worked
    # ------------------------------------------------------------

    if (
        len(dataset["train"]) == 0
        or len(dataset["test"]) == 0
    ):
        raise RuntimeError(
            "Entity-type conversion produced an empty split. "
            "Inspect the raw example printed above."
        )

    # ------------------------------------------------------------
    # Audit label IDs
    # ------------------------------------------------------------

    print()
    print(
        "Label map:",
        LABEL_TO_ID,
    )

    all_valid_labels = set(
        LABEL_TO_ID.values()
    )

    for split_name in (
        "train",
        "test",
    ):

        for example in dataset[
            split_name
        ]:

            labels = set(
                example["label"]
            )

            if not labels:
                raise RuntimeError(
                    f"Empty label set found in "
                    f"{split_name}."
                )

            if not labels.issubset(
                all_valid_labels
            ):
                raise RuntimeError(
                    f"Invalid labels found in "
                    f"{split_name}: {labels}"
                )

    # ------------------------------------------------------------
    # Exact duplicate / leakage audit
    # ------------------------------------------------------------

    print()
    print(
        "Duplicate audit:"
    )

    for split_name in (
        "train",
        "test",
    ):

        texts = dataset[
            split_name
        ]["text"]

        duplicate_occurrences = (
            len(texts)
            - len(set(texts))
        )

        print(
            f"  {split_name}: "
            f"{duplicate_occurrences:,} "
            "duplicate occurrences"
        )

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
        "Exact train/test text overlap:",
        len(overlap),
    )

    if overlap:
        print(
            "WARNING: exact sentences appear "
            "in both train and test."
        )

    # ------------------------------------------------------------
    # Show prepared example
    # ------------------------------------------------------------

    print()
    print(
        "Prepared example:"
    )

    print(
        ascii(
            dataset["train"][0]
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
        "Pin this revision in the "
        "SinhalaEntityTypeClassification "
        "task metadata:"
    )

    print(revision)


if __name__ == "__main__":
    main()