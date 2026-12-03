import mteb
from mteb.abstasks import AbsTaskRetrieval


class XLSumSinhalaReranking(AbsTaskRetrieval):
    metadata = mteb.TaskMetadata(
        name="XLSumSinhalaReranking",
        description=(
            "Rerank a fixed candidate set of Sinhala BBC articles for an XL-Sum "
            "human-written summary, with the corresponding source article relevant."
        ),
        reference="https://huggingface.co/datasets/csebuetnlp/xlsum",
        dataset={
            "path": "sinhala-nlp/SiMTEB-XLSum-Retrieval",
            "revision": "main",
        },
        type="Reranking",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="ndcg_at_10",
        domains=["News", "Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
    )
