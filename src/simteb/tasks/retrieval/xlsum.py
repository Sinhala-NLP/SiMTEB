import mteb
from mteb.abstasks import AbsTaskRetrieval


class XLSumSinhalaRetrieval(AbsTaskRetrieval):
    metadata = mteb.TaskMetadata(
        name="XLSumSinhalaRetrieval",
        description="Retrieve a Sinhala BBC news article using its human-written summary as the query.",
        dataset={
            "path": "sinhala-nlp/SiMTEB-XLSum-Retrieval",
            "revision": "main",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="ndcg_at_10",
        domains=["News", "Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
    )
