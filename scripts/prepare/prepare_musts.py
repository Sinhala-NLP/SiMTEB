#!/usr/bin/env python3

import argparse

from datasets import DatasetDict, load_dataset

from simteb.prepare_utils import push_dataset_dict

SOURCE_REPO = "musts/sinhala"
TARGET_REPO = "sinhala-nlp/SiMTEB-MUSTS"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = load_dataset(SOURCE_REPO)

    def convert(example):
        return {
            "sentence1": str(example["sentence_1"]).strip(),
            "sentence2": str(example["sentence_2"]).strip(),
            "score": float(example["similarity"]),
        }

    prepared = DatasetDict()
    for split in raw:
        prepared[split] = raw[split].map(
            convert,
            remove_columns=raw[split].column_names,
            desc=f"Preparing {split}",
        )
        scores = prepared[split]["score"]
        print(split, len(scores), min(scores), max(scores))

    print("Example:", ascii(prepared[next(iter(prepared))][0]))
    if args.dry_run:
        return
    push_dataset_dict(prepared, args.repo_id)


if __name__ == "__main__":
    main()
