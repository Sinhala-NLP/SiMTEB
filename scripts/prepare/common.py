"""Backward-compatible imports for older SiMTEB preparation scripts."""

from simteb.prepare_utils import (
    first_existing,
    push_dataset_dict,
    push_retrieval_dataset,
    stable_id,
)

__all__ = [
    "stable_id",
    "push_dataset_dict",
    "push_retrieval_dataset",
    "first_existing",
]
