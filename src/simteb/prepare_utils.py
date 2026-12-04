from __future__ import annotations

import hashlib
import re
from typing import Iterable

from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi


def stable_id(prefix: str, text: str) -> str:
    """
    Create a deterministic identifier from text.
    """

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


def push_bidirectional_bitext_dataset(
    *,
    repo_id: str,
    forward: Dataset,
    reverse: Dataset,
    forward_config: str,
    reverse_config: str,
    split: str = "test",
) -> str:
    """
    Upload a bidirectional bitext-mining dataset to one Hugging Face
    repository using two configurations.

    Example
    -------
    FLORES English-Sinhala:

        forward_config = "eng_Latn-sin_Sinh"
        reverse_config = "sin_Sinh-eng_Latn"

    The two configurations contain the same aligned pairs but with
    sentence1 and sentence2 reversed.

    Parameters
    ----------
    repo_id:
        Hugging Face dataset repository.

    forward:
        Dataset in source -> target direction.

        Expected schema:
            sentence1
            sentence2

    reverse:
        Dataset in target -> source direction.

        Expected schema:
            sentence1
            sentence2

    forward_config:
        Hugging Face config name for the forward direction.

    reverse_config:
        Hugging Face config name for the reverse direction.

    split:
        Dataset split name. Defaults to "test".

    Returns
    -------
    str
        Final Hugging Face repository commit SHA.
    """

    required_columns = {
        "sentence1",
        "sentence2",
    }

    # ------------------------------------------------------------
    # Validate forward dataset
    # ------------------------------------------------------------

    forward_columns = set(
        forward.column_names
    )

    missing_forward = (
        required_columns
        - forward_columns
    )

    if missing_forward:
        raise ValueError(
            "Forward bitext dataset is missing required columns: "
            f"{sorted(missing_forward)}"
        )

    # ------------------------------------------------------------
    # Validate reverse dataset
    # ------------------------------------------------------------

    reverse_columns = set(
        reverse.column_names
    )

    missing_reverse = (
        required_columns
        - reverse_columns
    )

    if missing_reverse:
        raise ValueError(
            "Reverse bitext dataset is missing required columns: "
            f"{sorted(missing_reverse)}"
        )

    # ------------------------------------------------------------
    # Basic consistency checks
    # ------------------------------------------------------------

    if len(forward) != len(reverse):
        raise ValueError(
            "Forward and reverse bitext datasets have different "
            f"sizes: {len(forward):,} vs {len(reverse):,}"
        )

    if not forward_config:
        raise ValueError(
            "forward_config must not be empty."
        )

    if not reverse_config:
        raise ValueError(
            "reverse_config must not be empty."
        )

    if forward_config == reverse_config:
        raise ValueError(
            "Forward and reverse config names must be different."
        )

    # ------------------------------------------------------------
    # Upload forward direction
    # ------------------------------------------------------------

    print()
    print(
        f"Uploading forward direction:"
    )
    print(
        f"  repository: {repo_id}"
    )
    print(
        f"  config:     {forward_config}"
    )
    print(
        f"  split:      {split}"
    )
    print(
        f"  examples:   {len(forward):,}"
    )

    DatasetDict(
        {
            split: forward,
        }
    ).push_to_hub(
        repo_id,
        config_name=forward_config,
    )

    # ------------------------------------------------------------
    # Upload reverse direction
    # ------------------------------------------------------------

    print()
    print(
        f"Uploading reverse direction:"
    )
    print(
        f"  repository: {repo_id}"
    )
    print(
        f"  config:     {reverse_config}"
    )
    print(
        f"  split:      {split}"
    )
    print(
        f"  examples:   {len(reverse):,}"
    )

    DatasetDict(
        {
            split: reverse,
        }
    ).push_to_hub(
        repo_id,
        config_name=reverse_config,
    )

    # ------------------------------------------------------------
    # Retrieve final revision
    # ------------------------------------------------------------

    info = HfApi().dataset_info(
        repo_id
    )

    print()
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

    Configurations:
        corpus
        queries
        qrels

    Optionally:
        top_ranked
    """

    # ------------------------------------------------------------
    # Corpus
    # ------------------------------------------------------------

    DatasetDict(
        {
            split: corpus,
        }
    ).push_to_hub(
        repo_id,
        config_name="corpus",
    )

    # ------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------

    DatasetDict(
        {
            split: queries,
        }
    ).push_to_hub(
        repo_id,
        config_name="queries",
    )

    # ------------------------------------------------------------
    # Qrels
    # ------------------------------------------------------------

    DatasetDict(
        {
            split: qrels,
        }
    ).push_to_hub(
        repo_id,
        config_name="qrels",
    )

    # ------------------------------------------------------------
    # Optional fixed reranking candidate set
    # ------------------------------------------------------------

    if top_ranked is not None:

        DatasetDict(
            {
                split: top_ranked,
            }
        ).push_to_hub(
            repo_id,
            config_name="top_ranked",
        )

    # ------------------------------------------------------------
    # Retrieve final revision
    # ------------------------------------------------------------

    info = HfApi().dataset_info(
        repo_id
    )

    print()
    print(f"Repository: {repo_id}")
    print(f"Revision:   {info.sha}")

    return info.sha


def _normalise_column_name(
    name: str,
) -> str:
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

    Example
    -------
    Candidate:

        news_content

    Source column:

        News Content

    These will correctly match.
    """

    columns = list(columns)
    candidates = list(candidates)

    # ------------------------------------------------------------
    # 1. Exact matching
    # ------------------------------------------------------------

    column_set = set(
        columns
    )

    for candidate in candidates:

        if candidate in column_set:
            return candidate

    # ------------------------------------------------------------
    # 2. Normalised matching
    # ------------------------------------------------------------

    normalised_columns: dict[str, str] = {}

    for column in columns:

        key = _normalise_column_name(
            column
        )

        # If two source columns collapse to the same normalised
        # representation, fail rather than silently selecting one.
        if (
            key in normalised_columns
            and normalised_columns[key] != column
        ):
            raise KeyError(
                "Ambiguous source columns after normalisation: "
                f"{normalised_columns[key]!r} and {column!r}"
            )

        normalised_columns[
            key
        ] = column

    for candidate in candidates:

        key = _normalise_column_name(
            candidate
        )

        if key in normalised_columns:
            return normalised_columns[
                key
            ]

    raise KeyError(
        f"None of {candidates} found in columns "
        f"{sorted(columns)}"
    )