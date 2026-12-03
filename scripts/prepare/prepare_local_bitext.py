#!/usr/bin/env python3
"""Prepare a local CSV/TSV/JSON/JSONL parallel corpus for SiMTEB bitext mining.

Use this for TamSiPara or EnSiTa when you have the source file locally.
The script deliberately does not scrape/re-host a resource whose redistribution
terms have not been verified.
"""

import argparse
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

from simteb.prepare_utils import push_dataset_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--source-column", required=True)
    parser.add_argument("--target-column", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    path = Path(args.input)
    ext = path.suffix.lower()
    if ext == ".csv":
        raw = load_dataset("csv", data_files=str(path), split="train")
    elif ext in {".tsv", ".txt"}:
        raw = load_dataset("csv", data_files=str(path), delimiter="\t", split="train")
    elif ext in {".json", ".jsonl"}:
        raw = load_dataset("json", data_files=str(path), split="train")
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    if args.source_column not in raw.column_names or args.target_column not in raw.column_names:
        raise KeyError(f"Columns are {raw.column_names}")

    n = min(args.test_size, len(raw))
    selected = raw.select(range(len(raw) - n, len(raw)))
    rows = {
        "sentence1": [str(x).strip() for x in selected[args.source_column]],
        "sentence2": [str(x).strip() for x in selected[args.target_column]],
    }
    prepared = DatasetDict({"test": Dataset.from_dict(rows)})
    print(prepared)
    print("Example:", ascii(prepared["test"][0]))
    if args.dry_run:
        return
    push_dataset_dict(prepared, args.repo_id)


if __name__ == "__main__":
    main()
