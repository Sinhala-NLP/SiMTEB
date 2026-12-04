from __future__ import annotations

import hashlib
import re
from typing import Iterable

from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi


def stable_id(prefix: str, text: str) -> str:
    digest = hashlib.sha1(
        text.encode("utf-8")
    ).hexdigest()[:20]

    return f"{prefix}-{digest}"


def push_dataset_dict(
    dataset: DatasetDict,
    repo_id: str,
) -> str:
    """
    Push a DatasetDict to Hugging Face and return the resulting
    repository revision SHA.
    """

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
    """
    Upload MTEB v2 retrieval/reranking configurations to a single
    Hugging Face dataset repository.
    """

    DatasetDict(
        {
            split: corpus,
        }
    ).push_to_hub(
        repo_id,
        config_name="corpus",
    )

    DatasetDict(
        {
            split: queries,
        }
    ).push_to_hub(
        repo_id,
        config_name="queries",
    )

    DatasetDict(
        {
            split: qrels,
        }
    ).push_to_hub(
        repo_id,
        config_name="qrels",
    )

    if top_ranked is not None:
        DatasetDict(
            {
                split: top_ranked,
            }
        ).push_to_hub(
            repo_id,
            config_name="top_ranked",
        )

    info = HfApi().dataset_info(repo_id)

    print(f"Repository: {repo_id}")
    print(f"Revision:   {info.sha}")

    return info.sha


def _normalise_column_name(name: str) -> str:
    """
    Normalise a column name for robust matching.

    Examples
    --------
    "News Content"  -> "newscontent"
    "news_content"  -> "newscontent"
    "news-content"  -> "newscontent"
    " NewsContent " -> "newscontent"

    This makes source-dataset column matching insensitive to:
      - case
      - spaces
      - underscores
      - hyphens
      - punctuation
    """

    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(name).strip().lower(),
    )


def first_existing(
    columns: Iterable[str],
    candidates: Iterable[str],
) -> str:
    """
    Return the first source column matching one of the candidate names.

    Matching is first attempted exactly, then using a normalised
    case/spacing/punctuation-insensitive representation.

    For example:

        candidate: "news_content"
        source:    "News Content"

    will correctly match.
    """

    columns = list(columns)
    candidates = list(candidates)

    # ------------------------------------------------------------
    # 1. Exact matching
    # ------------------------------------------------------------

    column_set = set(columns)

    for candidate in candidates:
        if candidate in column_set:
            return candidate

    # ------------------------------------------------------------
    # 2. Normalised matching
    # ------------------------------------------------------------

    normalised_columns: dict[str, str] = {}

    for column in columns:
        key = _normalise_column_name(column)

        # If two columns normalise to the same representation,
        # fail rather than silently picking the wrong one.
        if (
            key in normalised_columns
            and normalised_columns[key] != column
        ):
            raise KeyError(
                "Ambiguous source columns after normalisation: "
                f"{normalised_columns[key]!r} and {column!r}"
            )

        normalised_columns[key] = column

    for candidate in candidates:
        key = _normalise_column_name(candidate)

        if key in normalised_columns:
            return normalised_columns[key]

    raise KeyError(
        f"None of {candidates} found in columns {sorted(columns)}"
    )