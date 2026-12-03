import mteb
from mteb.abstasks import AbsTaskRetrieval


class NSinaHeadlineRetrieval(AbsTaskRetrieval):
    metadata = mteb.TaskMetadata(
        name="NSinaHeadlineRetrieval",
        description="Retrieve the correct Sinhala news article from its headline.",
        dataset={
            "path": "sinhala-nlp/SiMTEB-NSina-Retrieval",
            "revision": "main",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="ndcg_at_10",
        domains=["News", "Written"],
        annotations_creators="derived",
        sample_creation="found",
    )
