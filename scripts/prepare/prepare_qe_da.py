#!/usr/bin/env python3

import argparse

from datasets import DatasetDict, load_dataset

from simteb.prepare_utils import push_dataset_dict

SOURCE_REPO = "wmt/wmt20_mlqe_task1"
SOURCE_CONFIG = "si-en"
TARGET_REPO = "sinhala-nlp/SiMTEB-QE-DA"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument(
        "--score",
        choices=["z_mean", "mean"],
        default="z_mean",
        help="WMT20 officially evaluates the z-standardised mean DA score (z_mean).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = load_dataset(SOURCE_REPO, SOURCE_CONFIG)

    def convert(example):
        translation = example["translation"]
        source = str(translation["si"]).strip()
        hypothesis = str(example["nmt_output"]).strip()
        score = float(example[args.score])
        return {"sentence1": source, "sentence2": hypothesis, "score": score}

    prepared = DatasetDict()
    for split in raw:
        prepared[split] = raw[split].map(
            convert,
            remove_columns=raw[split].column_names,
            desc=f"Preparing {split}",
        )
        scores = prepared[split]["score"]
        print(split, len(scores), "min", min(scores), "max", max(scores))

    print("Example:", ascii(prepared["train"][0]))
    if args.dry_run:
        return
    push_dataset_dict(prepared, args.repo_id)


if __name__ == "__main__":
    main()
