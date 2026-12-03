#!/usr/bin/env python3

import argparse
import json
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from simteb.prepare_utils import push_retrieval_dataset, stable_id

SOURCE_REPO = "csebuetnlp/xlsum"
TARGET_REPO = "sinhala-nlp/SiMTEB-XLSum-Retrieval"


def load_sinhala_test():
    try:
        return load_dataset(SOURCE_REPO, "sinhala", split="test")
    except Exception as exc:
        print("Direct datasets loading failed; using repository archive instead:", exc)

    archive = hf_hub_download(
        repo_id=SOURCE_REPO,
        repo_type="dataset",
        filename="data/sinhala_XLSum_v2.0.tar.bz2",
    )
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(archive, "r:bz2") as tar:
            tar.extractall(tmp)
        candidates = list(Path(tmp).rglob("*test*.jsonl"))
        if not candidates:
            raise FileNotFoundError("Could not find Sinhala XL-Sum test JSONL inside archive.")
        rows = []
        with candidates[0].open("r", encoding="utf-8") as handle:
            for line in handle:
                rows.append(json.loads(line))
        return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = load_sinhala_test()
    corpus_rows, query_rows, qrel_rows = [], [], []
    positive_by_query = {}

    for i, row in enumerate(raw):
        article = str(row["text"]).strip()
        summary = str(row["summary"]).strip()
        title = str(row.get("title", "") or "").strip()
        if not article or not summary:
            continue
        key = str(row.get("id", i))
        # Use content-based document IDs so exact duplicate articles collapse.
        corpus_id = stable_id("doc", article)
        query_id = stable_id("q", key + "\n" + summary)
        corpus_rows.append({"id": corpus_id, "text": article, "title": title})
        query_rows.append({"id": query_id, "text": summary})
        qrel_rows.append({"query-id": query_id, "corpus-id": corpus_id, "score": 1})
        positive_by_query[query_id] = corpus_id

    corpus_rows = list({row["id"]: row for row in corpus_rows}.values())
    corpus = Dataset.from_list(corpus_rows)
    queries = Dataset.from_list(query_rows)
    qrels = Dataset.from_list(qrel_rows)

    # Fixed lexical candidates make the reranking task deterministic.
    vectorizer = TfidfVectorizer(min_df=1, max_features=100_000)
    corpus_matrix = vectorizer.fit_transform(corpus["text"])
    query_matrix = vectorizer.transform(queries["text"])
    sims = cosine_similarity(query_matrix, corpus_matrix)
    corpus_ids = list(corpus["id"])
    k = min(args.candidates, len(corpus_ids))
    top_ranked_rows = []
    for qi, query_id in enumerate(queries["id"]):
        order = np.argpartition(-sims[qi], kth=k - 1)[:k]
        order = order[np.argsort(-sims[qi, order])]
        candidates = [corpus_ids[int(i)] for i in order]
        positive = positive_by_query[query_id]
        if positive not in candidates:
            candidates.append(positive)
        top_ranked_rows.append({"query-id": query_id, "corpus-ids": candidates})
    top_ranked = Dataset.from_list(top_ranked_rows)

    print("corpus", len(corpus), "queries", len(queries), "qrels", len(qrels), "top_ranked", len(top_ranked))
    if args.dry_run:
        print("query example", queries[0])
        print("top-ranked example", top_ranked[0])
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
