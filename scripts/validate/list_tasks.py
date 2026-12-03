#!/usr/bin/env python3
from simteb.benchmark import SIMTEB_TASKS
from simteb.registry import CATEGORY_REGISTRY


def main():
    print(f"SiMTEB tasks: {len(SIMTEB_TASKS)}")
    for category, tasks in CATEGORY_REGISTRY.items():
        print(f"\n{category} ({len(tasks)})")
        for task in tasks:
            print(f"  - {task}")


if __name__ == "__main__":
    main()
