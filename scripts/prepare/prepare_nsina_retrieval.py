#!/usr/bin/env python3

import argparse

from datasets import Dataset, load_dataset

from simteb.prepare_utils import push_retrieval_dataset, stable_id

SOURCE_REPO = "sinhala-nlp/sinhala-headline-prediction"
TARGET_REPO = "sinhala-nlp/SiMTEB-NSina-Retrieval"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=TARGET_REPO)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = load_dataset(SOURCE_REPO, split="test")
    positives = raw.filter(lambda x: int(x["is_headline"]) == 1)

    corpus_by_id = {}
    query_rows = []
    qrel_rows = []
    seen_queries = set()

    for row in positives:
        article = str(row["news_content"]).strip()
        headline = str(row["headline"]).strip()
        if not article or not headline:
            continue
        corpus_id = stable_id("doc", article)
        query_id = stable_id("q", headline + "\n" + corpus_id)
        corpus_by_id[corpus_id] = article
        if query_id in seen_queries:
            continue
        seen_queries.add(query_id)
        query_rows.append({"id": query_id, "text": headline})
        qrel_rows.append({"query-id": query_id, "corpus-id": corpus_id, "score": 1})

    corpus = Dataset.from_list(
        [{"id": doc_id, "text": text} for doc_id, text in sorted(corpus_by_id.items())]
    )
    queries = Dataset.from_list(query_rows)
    qrels = Dataset.from_list(qrel_rows)

    print("corpus", len(corpus), "queries", len(queries), "qrels", len(qrels))
    print("query example", ascii(queries[0]))
    if args.dry_run:
        return
    push_retrieval_dataset(repo_id=args.repo_id, corpus=corpus, queries=queries, qrels=qrels)


if __name__ == "__main__":
    main()
