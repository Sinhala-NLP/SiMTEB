import mteb
from mteb.abstasks import AbsTaskMultilabelClassification


class SinhalaEntityTypeClassification(AbsTaskMultilabelClassification):
    """Sentence -> set of named-entity types occurring in that sentence."""

    metadata = mteb.TaskMetadata(
        name="SinhalaEntityTypeClassification",
        description=(
            "Predict the set of named-entity types present in a Sinhala news sentence. "
            "The task is derived from the Ananya/SINHALA-GLUE NER corpus by collapsing "
            "token labels to sentence-level PER, ORG, and LOC labels."
        ),
        reference="https://huggingface.co/datasets/sinhala-nlp/named-entity-recognition",
        dataset={
            "path": "sinhala-nlp/SiMTEB-EntityTypes",
            "revision": "main",
        },
        type="MultilabelClassification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="f1",
        domains=["News", "Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
        prompt="Represent the Sinhala news sentence for multi-label entity-type classification.",
    )

    input_column_name = "text"
    label_column_name = "label"
    samples_per_label = 8
    n_experiments = 10
    max_eval_samples = None
