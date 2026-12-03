#!/usr/bin/env python3
"""Instantiate SiMTEB task definitions without downloading their datasets."""

from simteb.benchmark import SIMTEB_TASKS
from simteb.registry import get_task


def main():
    failures = []
    for name in SIMTEB_TASKS:
        try:
            task = get_task(name)
            meta = task.metadata
            print(
                f"OK  {name:42s} "
                f"type={meta.type:24s} main={meta.main_score}"
            )
        except Exception as exc:
            failures.append((name, exc))
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")

    if failures:
        raise SystemExit(f"{len(failures)} task definition(s) failed validation.")
    print(f"All {len(SIMTEB_TASKS)} SiMTEB task definitions instantiated successfully.")


if __name__ == "__main__":
    main()
