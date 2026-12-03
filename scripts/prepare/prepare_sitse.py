#!/usr/bin/env python3
"""Prepare SiTSE as MTEB v2 Retrieval + Reranking data.

The source contains 1,000 complex Sinhala sentences and three human-written
simplifications per source sentence.  The complex sentence is the query; all
human simplifications for that source are relevant corpus documents.

This script intentionally detects the released column layout instead of
hard-coding one historical CSV schema.  Run --dry-run first and inspect the
printed source columns and examples.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Iterable

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from simteb.prepare_utils import push_retrieval_dataset, stable_id

SOURCE_REPO = "NLPC-UOM/SiTSE"
TARGET_REPO = "sinhala-nlp/SiMTEB-SiTSE"


COMPLEX_CANDIDATES = [
    "complex",
    "complex_sentence",
    "complex sentence",
    "complex-sentence",
    "source",
    "source_sentence",
    "original",
    "original_sentence",
    "input",
    "sentence",
    "text",
]

SIMPLIFIED_HINTS = (
    "simpl",
    "simple",
    "reference",
    "ref_",
    "ref-",
    "target",
)


def normalise_name(name: str) -> str:
    return " ".join(name.strip().lower().replace("_", " ").replace("-", " ").split())


def choose_complex_column(columns: Iterable[str]) -> str:
    columns = list(columns)
    normalised = {normalise_name(c): c for c in columns}

    for candidate in COMPLEX_CANDIDATES:
        key = normalise_name(candidate)
        if key in normalised:
            return normalised[key]

    # Prefer any column explicitly mentioning complex/source/original.
    for column in columns:
        key = normalise_name(column)
        if any(token in key for token in ("complex", "source", "original")):
            return column

    raise KeyError(
        "Could not identify the complex-sentence column. "
        f"Source columns are: {columns}"
    )


def choose_simplification_columns(columns: Iterable[str], complex_column: str) -> list[str]:
    columns = list(columns)
    candidates = []
    for column in columns:
        if column == complex_column:
            continue
        key = normalise_name(column)
        if any(hint in key for hint in SIMPLIFIED_HINTS):
            candidates.append(column)

    if candidates:
        return candidates

    # A number of releases use annotator-specific columns.  If the dataset has
    # exactly four text-like columns, treat the three non-source columns as refs.
    non_source = [c for c in columns if c != complex_column]
    if 2 <= len(non_source) <= 4:
        return non_source

    raise KeyError(
        "Could not identify simplification columns automatically. "
        f"Source columns are: {columns}. Please inspect the dry-run output and "
        "add the released column names to SIMPLIFIED_HINTS/candidates."
    )


def to_text_list(value) -> list[str]:
    if value is None:
        return []

    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value if str(x).strip()]

    text = str(value).strip()
    if not text:
        return []

    # Some CSV loaders expose a serialized Python/JSON-ish list as a string.
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (ValueError, SyntaxError):
            pass

    return [text]


def flatten_source_dataset(raw) -> Dataset:
    if isinstance(raw, Dataset):
        return raw

    if isinstance(raw, DatasetDict):
        # SiTSE is an evaluation dataset; if HF exposes only one split, use it.
        if len(raw) == 1:
            return next(iter(raw.values()))

        # Prefer an explicitly named test/evaluation split if present.
        for split_name in ("test", "evaluation", "eval", "validation", "train"):
            if split_name in raw:
                return raw[split_name]

    raise TypeError(f"Unexpected SiTSE dataset object: {type(raw)!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = flatten_source_dataset(load_dataset(SOURCE_REPO))
    print("Source columns:", raw.column_names)
    print("Source rows:", len(raw))

    complex_column = choose_complex_column(raw.column_names)
    simplification_columns = choose_simplification_columns(
        raw.column_names,
        complex_column,
    )

    print("Complex column:", complex_column)
    print("Simplification columns:", simplification_columns)

    corpus_by_id: dict[str, dict[str, str]] = {}
    query_rows: list[dict[str, str]] = []
    qrel_rows: list[dict[str, object]] = []
    positives_by_query: dict[str, list[str]] = {}

    skipped = 0
    for row_idx, row in enumerate(raw):
        complex_text = str(row.get(complex_column, "") or "").strip()
        if not complex_text:
            skipped += 1
            continue

        simplifications: list[str] = []
        for column in simplification_columns:
            simplifications.extend(to_text_list(row.get(column)))

        # Remove empty/duplicate refs for this source while preserving order.
        simplifications = list(dict.fromkeys(s for s in simplifications if s))
        if not simplifications:
            skipped += 1
            continue

        query_id = stable_id("q", f"{row_idx}\n{complex_text}")
        query_rows.append({"id": query_id, "text": complex_text})

        positives = []
        for simplification in simplifications:
            corpus_id = stable_id("doc", simplification)
            corpus_by_id[corpus_id] = {"id": corpus_id, "text": simplification}
            qrel_rows.append(
                {
                    "query-id": query_id,
                    "corpus-id": corpus_id,
                    "score": 1,
                }
            )
            positives.append(corpus_id)

        positives_by_query[query_id] = positives

    corpus = Dataset.from_list(list(corpus_by_id.values()))
    queries = Dataset.from_list(query_rows)
    qrels = Dataset.from_list(qrel_rows)

    if len(corpus) == 0 or len(queries) == 0:
        raise RuntimeError("No usable SiTSE retrieval examples were produced.")

    # Build deterministic lexical hard-negative candidate sets for reranking.
    vectorizer = TfidfVectorizer(min_df=1, max_features=100_000)
    corpus_matrix = vectorizer.fit_transform(corpus["text"])
    query_matrix = vectorizer.transform(queries["text"])
    similarities = cosine_similarity(query_matrix, corpus_matrix)

    corpus_ids = list(corpus["id"])
    k = min(args.candidates, len(corpus_ids))
    top_ranked_rows = []

    for query_idx, query_id in enumerate(queries["id"]):
        if k == len(corpus_ids):
            order = np.argsort(-similarities[query_idx])
        else:
            top = np.argpartition(-similarities[query_idx], kth=k - 1)[:k]
            order = top[np.argsort(-similarities[query_idx, top])]

        candidates = [corpus_ids[int(i)] for i in order]
        for positive in positives_by_query[query_id]:
            if positive not in candidates:
                candidates.append(positive)

        top_ranked_rows.append(
            {
                "query-id": query_id,
                "corpus-ids": candidates,
            }
        )

    top_ranked = Dataset.from_list(top_ranked_rows)

    print("Prepared SiTSE")
    print("  queries:", len(queries))
    print("  corpus documents:", len(corpus))
    print("  qrels:", len(qrels))
    print("  skipped source rows:", skipped)
    print("  reranking candidate rows:", len(top_ranked))
    print("  example query:", ascii(queries[0]))
    print("  example qrels:", [ascii(row) for row in qrels.select(range(min(3, len(qrels))))])

    # Expected scale from the SiTSE paper: 1,000 complex sentences and up to
    # 3,000 human simplifications.  Warn rather than hard-fail because exact
    # public-release formatting may deduplicate identical human simplifications.
    if len(queries) != 1000:
        print(f"WARNING: expected about 1,000 complex sentences, found {len(queries):,}.")
    if not 1500 <= len(qrels) <= 3500:
        print(f"WARNING: expected roughly 3,000 simplification relations, found {len(qrels):,}.")

    if args.dry_run:
        print("Dry run complete. Nothing uploaded.")
        return

    push_retrieval_dataset(
        repo_id=args.repo_id,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        top_ranked=top_ranked,
    )


if __name__ == "__main__":
    main()
