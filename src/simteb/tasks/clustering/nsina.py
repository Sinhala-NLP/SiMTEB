import mteb
from mteb.abstasks import AbsTaskClustering


class NSinaCategoryClustering(AbsTaskClustering):
    metadata = mteb.TaskMetadata(
        name="NSinaCategoryClustering",
        description=(
            "Cluster Sinhala news articles using the four NSina news categories "
            "as gold cluster labels."
        ),
        reference="https://huggingface.co/datasets/sinhala-nlp/NSINA-Categories",
        dataset={
            "path": "sinhala-nlp/SiMTEB-NSina-Clustering",
            "revision": "main",
        },
        type="Clustering",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="v_measure",
        domains=["News", "Written"],
        annotations_creators="derived",
        sample_creation="found",
        prompt="Represent the Sinhala news article for topic clustering.",
    )

    input_column_name = "sentences"
    label_column_name = "labels"
    # The prepared NSina test split is small enough to evaluate in full.
    max_fraction_of_documents_to_embed = None
    max_document_to_embed = None
