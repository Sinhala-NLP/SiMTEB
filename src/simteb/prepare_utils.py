from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi


def stable_id(prefix: str, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]
    return f"{prefix}-{digest}"


def push_dataset_dict(dataset: DatasetDict, repo_id: str) -> str:
    dataset.push_to_hub(repo_id)
    info = HfApi().dataset_info(repo_id)
    print(f"Repository: {repo_id}")
    print(f"Revision:   {info.sha}")
    return info.sha


def push_retrieval_dataset(
    *,
    repo_id: str,
    corpus: Dataset,
    queries: Dataset,
    qrels: Dataset,
    top_ranked: Dataset | None = None,
    split: str = "test",
) -> str:
    """Upload MTEB v2 retrieval/reranking configs to one HF repository."""
    DatasetDict({split: corpus}).push_to_hub(repo_id, config_name="corpus")
    DatasetDict({split: queries}).push_to_hub(repo_id, config_name="queries")
    DatasetDict({split: qrels}).push_to_hub(repo_id, config_name="qrels")
    if top_ranked is not None:
        DatasetDict({split: top_ranked}).push_to_hub(repo_id, config_name="top_ranked")
    info = HfApi().dataset_info(repo_id)
    print(f"Repository: {repo_id}")
    print(f"Revision:   {info.sha}")
    return info.sha


def first_existing(columns: Iterable[str], candidates: Iterable[str]) -> str:
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    raise KeyError(f"None of {list(candidates)} found in columns {sorted(column_set)}")
