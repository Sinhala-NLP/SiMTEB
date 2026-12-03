import mteb
from mteb.abstasks import AbsTaskMultilabelClassification


class SalAngaBhavaAspectClassification(AbsTaskMultilabelClassification):
    metadata = mteb.TaskMetadata(
        name="SalAngaBhavaAspectClassification",
        description="Predict the set of annotated aspect categories present in a Sinhala marketplace review.",
        dataset={
            "path": "sinhala-nlp/SiMTEB-SalAngaBhava",
            "revision": "main",
        },
        type="MultilabelClassification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="f1",
        domains=["Reviews", "E-commerce", "Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
        prompt="Represent the Sinhala review for multi-label aspect classification.",
    )

    input_column_name = "text"
    label_column_name = "label"
    samples_per_label = 8
    n_experiments = 10
    max_eval_samples = None
