import mteb
from mteb.abstasks import AbsTaskClassification


class SinhalaMisinformationClassification(AbsTaskClassification):
    """Four-way credibility classification from the LIRNEasia Sinhala corpus."""

    metadata = mteb.TaskMetadata(
        name="SinhalaMisinformationClassification",
        description=(
            "Classify a Sinhala misinformation/news document as CREDIBLE, FALSE, "
            "PARTIAL, or UNCERTAIN using frozen text embeddings and the standard "
            "MTEB few-shot classification probe."
        ),
        reference="https://github.com/LIRNEasia/MisinformationCorpusSinhala",
        dataset={
            "path": "sinhala-nlp/SiMTEB-Misinformation",
            "revision": "main",
        },
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="f1",
        domains=["News", "Web", "Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
        prompt="Represent the Sinhala document for credibility classification.",
    )

    input_column_name = "text"
    label_column_name = "label"
    samples_per_label = 8
    n_experiments = 10
