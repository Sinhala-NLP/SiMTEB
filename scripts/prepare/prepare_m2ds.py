#!/usr/bin/env python3

import argparse

import numpy as np
from datasets import Dataset, load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from simteb.prepare_utils import push_retrieval_dataset, stable_id

SOURCE_REPO = "KushanH/m2ds"
TARGET_REPO = "sinhala-nlp/SiMTEB-M2DS"
DELIMITER = "|||||"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = load_dataset(SOURCE_REPO, "sinhala", split="test")
    corpus_rows = []
    query_rows = []
    qrel_rows = []
    positives_by_query = {}

    for cluster_idx, row in enumerate(raw):
        summary = str(row["summary"]).strip()
        docs = [d.strip() for d in str(row["document"]).split(DELIMITER) if d.strip()]
        if not summary or not docs:
            continue
        query_id = f"q-{cluster_idx:05d}"
        query_rows.append({"id": query_id, "text": summary})
        positives = []
        for j, doc in enumerate(docs):
            corpus_id = stable_id("doc", doc)
            corpus_rows.append({"id": corpus_id, "text": doc})
            qrel_rows.append({"query-id": query_id, "corpus-id": corpus_id, "score": 1})
            positives.append(corpus_id)
        positives_by_query[query_id] = positives

    # Remove exact duplicate corpus ids while preserving order.
    dedup = {}
    for row in corpus_rows:
        dedup[row["id"]] = row
    corpus_rows = list(dedup.values())

    corpus = Dataset.from_list(corpus_rows)
    queries = Dataset.from_list(query_rows)
    qrels = Dataset.from_list(qrel_rows)

    # Deterministic lexical candidate mining for the reranking task.
    corpus_text = corpus["text"]
    query_text = queries["text"]
    vectorizer = TfidfVectorizer(min_df=1, max_features=100_000)
    corpus_matrix = vectorizer.fit_transform(corpus_text)
    query_matrix = vectorizer.transform(query_text)
    sims = cosine_similarity(query_matrix, corpus_matrix)
    corpus_ids = list(corpus["id"])
    id_to_pos = {cid: i for i, cid in enumerate(corpus_ids)}

    top_ranked_rows = []
    k = min(args.candidates, len(corpus_ids))
    for qi, query_id in enumerate(queries["id"]):
        order = np.argpartition(-sims[qi], kth=k - 1)[:k]
        order = order[np.argsort(-sims[qi, order])]
        candidates = [corpus_ids[int(i)] for i in order]
        # Guarantee that every gold document is included.
        for positive in positives_by_query[query_id]:
            if positive not in candidates:
                candidates.append(positive)
        top_ranked_rows.append({"query-id": query_id, "corpus-ids": candidates})

    top_ranked = Dataset.from_list(top_ranked_rows)
    print(
        "corpus", len(corpus), "queries", len(queries), "qrels", len(qrels),
        "top_ranked", len(top_ranked),
    )
    if args.dry_run:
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
