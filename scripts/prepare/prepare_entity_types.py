#!/usr/bin/env python3

import argparse
from collections import Counter

from datasets import ClassLabel, Dataset, DatasetDict, Sequence, load_dataset

from simteb.prepare_utils import push_dataset_dict

SOURCE_REPO = "sinhala-nlp/named-entity-recognition"
TARGET_REPO = "sinhala-nlp/SiMTEB-EntityTypes"
LABEL_ORDER = ["PER", "ORG", "LOC"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABEL_ORDER)}


def get_tag_names(split) -> list[str] | None:
    """Return ClassLabel names for a sequence-valued ner_tags feature, if present."""
    feature = split.features.get("ner_tags")
    if feature is None:
        return None

    # datasets versions have used both Sequence and List-like wrappers.
    inner = getattr(feature, "feature", None)
    if isinstance(inner, ClassLabel):
        return list(inner.names)

    # Defensive fallback for newer feature wrappers.
    if isinstance(feature, Sequence) and hasattr(feature.feature, "names"):
        return list(feature.feature.names)

    if hasattr(feature, "names"):
        return list(feature.names)

    return None


def canonical_entity_tag(tag, tag_names: list[str] | None) -> str | None:
    if isinstance(tag, int) and tag_names is not None:
        if 0 <= tag < len(tag_names):
            tag = tag_names[tag]

    value = str(tag).strip().upper()
    if not value or value == "O":
        return None

    # Handle BIO/BILOU-style labels such as B-PER, I-ORG, U-LOC.
    for prefix in ("B-", "I-", "E-", "S-", "U-", "L-"):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break

    aliases = {
        "PERSON": "PER",
        "PER": "PER",
        "ORGANIZATION": "ORG",
        "ORGANISATION": "ORG",
        "ORG": "ORG",
        "LOCATION": "LOC",
        "LOC": "LOC",
    }
    return aliases.get(value)


def convert_split(split):
    tag_names = get_tag_names(split)
    if tag_names is not None:
        print("NER tag names:", tag_names)

    rows = []
    no_entity = 0
    combinations = Counter()

    for example in split:
        tokens = example["tokens"]
        tags = example["ner_tags"]
        text = " ".join(str(token) for token in tokens).strip()
        if not text:
            continue

        present = {
            entity
            for tag in tags
            if (entity := canonical_entity_tag(tag, tag_names)) is not None
        }
        present = sorted(present, key=LABEL_TO_ID.get)

        if not present:
            no_entity += 1
            continue

        label_ids = [LABEL_TO_ID[label] for label in present]
        combinations[tuple(present)] += 1
        rows.append({"text": text, "label": label_ids})

    return Dataset.from_list(rows), no_entity, combinations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = load_dataset(SOURCE_REPO)
    required = {"train", "test"}
    missing = required - set(raw.keys())
    if missing:
        raise RuntimeError(f"Missing expected NER splits: {sorted(missing)}")

    prepared = {}
    for split_name in ("train", "test"):
        split, dropped, combinations = convert_split(raw[split_name])
        prepared[split_name] = split
        print(
            f"{split_name}: {len(split):,} retained; "
            f"{dropped:,} no-entity sentences dropped"
        )
        print(" combinations:")
        for labels, count in combinations.most_common():
            print("  ", "+".join(labels), count)

    dataset = DatasetDict(prepared)
    if len(dataset["train"]) == 0 or len(dataset["test"]) == 0:
        raise RuntimeError(
            "Entity-type conversion produced an empty split. "
            "Inspect the source ner_tags feature and printed tag names."
        )

    overlap = set(dataset["train"]["text"]) & set(dataset["test"]["text"])
    print("Exact train/test text overlap:", len(overlap))
    print("Label map:", LABEL_TO_ID)
    print("Example:", ascii(dataset["train"][0]))

    if args.dry_run:
        return
    push_dataset_dict(dataset, args.repo_id)


if __name__ == "__main__":
    main()
