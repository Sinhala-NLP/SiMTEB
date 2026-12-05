from __future__ import annotations

import argparse
import os
from pathlib import Path

import mteb

from simteb.benchmark import get_benchmark_tasks
from simteb.registry import get_tasks


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate embedding models on SiMTEB."
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face / MTEB model name.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Embedding batch size.",
    )

    parser.add_argument(
        "--cache-folder",
        type=str,
        default="results",
        help="Folder in which MTEB result JSON files are stored.",
    )

    parser.add_argument(
        "--task",
        action="append",
        default=None,
        help=(
            "Evaluate only a specific SiMTEB task. "
            "Can be supplied multiple times."
        ),
    )

    parser.add_argument(
        "--category",
        action="append",
        default=None,
        help=(
            "Evaluate only a specific SiMTEB category. "
            "Can be supplied multiple times."
        ),
    )

    return parser.parse_args()


def select_tasks(args):
    if args.task and args.category:
        raise ValueError(
            "Use either --task or --category, not both."
        )

    if args.task:
        return get_tasks(names=args.task)

    if args.category:
        return get_tasks(categories=args.category)

    return get_benchmark_tasks()


def main():
    args = parse_args()

    cache_folder = Path(args.cache_folder).resolve()
    cache_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 70)
    print("SiMTEB")
    print("=" * 70)
    print(f"Model:       {args.model}")
    print(f"Batch size:  {args.batch_size}")
    print(f"Results:     {cache_folder}")
    print(f"HF_HOME:     {os.environ.get('HF_HOME', '')}")
    print(
        "HF datasets:",
        os.environ.get(
            "HF_DATASETS_CACHE",
            "",
        ),
    )
    print(
        "XDG cache:  ",
        os.environ.get(
            "XDG_CACHE_HOME",
            "",
        ),
    )
    print("=" * 70)
    print()

    print(f"Loading model: {args.model}")
    print()

    model = mteb.get_model(
        args.model
    )

    tasks = select_tasks(args)

    print("Tasks:")

    for task in tasks:
        print(
            f"  - {task.metadata.name}"
        )

    print()
    print("Starting evaluation...")
    print()

    # MTEB ResultCache stores each task result as JSON.
    cache = mteb.ResultCache(
        cache_path=cache_folder
    )

    results = mteb.evaluate(
        model,
        tasks=tasks,
        cache=cache,

        # IMPORTANT:
        # recompute every task even if a result already exists
        overwrite_strategy="always",

        encode_kwargs={
            "batch_size": args.batch_size,
        },
    )

    print()
    print("=" * 70)
    print("Evaluation completed")
    print("=" * 70)
    print(f"Results saved to: {cache_folder}")
    print()

    return results


if __name__ == "__main__":
    main()