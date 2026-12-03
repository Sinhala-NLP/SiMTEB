#!/usr/bin/env python3

import argparse

from datasets import Dataset, DatasetDict, load_dataset

from simteb.prepare_utils import push_dataset_dict

SOURCE_REPO = "sinhala-nlp/pali-sinhala"
TARGET_REPO = "sinhala-nlp/SiMTEB-Pali-Sinhala"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = load_dataset(SOURCE_REPO, split="train")
    if len(raw) <= args.test_size:
        raise ValueError("Dataset is smaller than requested test set.")
    test = raw.select(range(len(raw) - args.test_size, len(raw)))

    rows = {
        "sentence1": [str(x).strip() for x in test["pali_text"]],
        "sentence2": [str(x).strip() for x in test["sinhala_text"]],
    }
    prepared = DatasetDict({"test": Dataset.from_dict(rows)})
    print(prepared)
    print("Example:", ascii(prepared["test"][0]))
    if args.dry_run:
        return
    push_dataset_dict(prepared, args.repo_id)


if __name__ == "__main__":
    main()
