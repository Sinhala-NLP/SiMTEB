import mteb
from mteb.abstasks import AbsTaskRetrieval


class M2DSSinhalaRetrieval(AbsTaskRetrieval):
    metadata = mteb.TaskMetadata(
        name="M2DSSinhalaRetrieval",
        description="Retrieve all source documents in an M2DS Sinhala cluster using its gold summary.",
        dataset={
            "path": "sinhala-nlp/SiMTEB-M2DS",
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
