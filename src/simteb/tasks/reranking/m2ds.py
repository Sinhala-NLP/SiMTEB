import mteb
from mteb.abstasks import AbsTaskRetrieval


class M2DSSinhalaReranking(AbsTaskRetrieval):
    metadata = mteb.TaskMetadata(
        name="M2DSSinhalaReranking",
        description=(
            "Rerank a fixed candidate set of Sinhala news documents for an M2DS gold summary. "
            "All documents from the matching cluster are relevant."
        ),
        dataset={
            "path": "sinhala-nlp/SiMTEB-M2DS",
            "revision": "main",
        },
        type="Reranking",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="ndcg_at_10",
        domains=["News", "Written"],
        annotations_creators="derived",
        sample_creation="found",
    )
