from __future__ import annotations

import argparse
import os
from pathlib import Path

import mteb

from simteb.benchmark import get_benchmark_tasks
from simteb.registry import get_tasks


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate an embedding model on SiMTEB."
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
        help="Directory in which MTEB result files are stored.",
    )

    parser.add_argument(
        "--task",
        action="append",
        default=None,
        help=(
            "Evaluate one task only. "
            "Can be specified multiple times."
        ),
    )

    parser.add_argument(
        "--category",
        action="append",
        default=None,
        help=(
            "Evaluate one task category only. "
            "Can be specified multiple times."
        ),
    )

    return parser.parse_args()


def select_tasks(args):
    if args.task and args.category:
        raise ValueError(
            "Use either --task or --category, not both."
        )

    if args.task:
        return get_tasks(
            names=args.task
        )

    if args.category:
        return get_tasks(
            categories=args.category
        )

    return get_benchmark_tasks()


def main():
    args = parse_args()

    results_dir = Path(
        args.cache_folder
    ).resolve()

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Instantiate tasks BEFORE loading the large model.
    #
    # This catches registry/version problems such as the
    # SIB200 v2/v3 issue before spending time loading a model.
    # --------------------------------------------------------

    tasks = select_tasks(args)

    print()
    print("=" * 70)
    print("SiMTEB")
    print("=" * 70)
    print(f"Model:       {args.model}")
    print(f"Batch size:  {args.batch_size}")
    print(f"Results:     {results_dir}")
    print(f"HF_HOME:     {os.environ.get('HF_HOME', '')}")
    print(
        f"HF datasets: "
        f"{os.environ.get('HF_DATASETS_CACHE', '')}"
    )
    print(
        f"XDG cache:   "
        f"{os.environ.get('XDG_CACHE_HOME', '')}"
    )
    print("=" * 70)
    print()

    print("Tasks:")

    for task in tasks:
        print(
            f"  - {task.metadata.name}"
        )

    print()
    print(f"Loading model: {args.model}")
    print()

    model = mteb.get_model(
        args.model
    )

    # --------------------------------------------------------
    # Results cache
    # --------------------------------------------------------

    cache = mteb.ResultCache(
        cache_path=results_dir
    )

    print("Starting evaluation...")
    print()

    results = mteb.evaluate(
        model,
        tasks=tasks,
        cache=cache,

        # Re-evaluate every requested task even when a result
        # for this model/task already exists.
        overwrite_strategy="always",

        encode_kwargs={
            "batch_size": args.batch_size,
        },
    )

    print()
    print("=" * 70)
    print("Evaluation completed")
    print(f"Model:   {args.model}")
    print(f"Results: {results_dir}")
    print("=" * 70)
    print()

    return results


if __name__ == "__main__":
    main()