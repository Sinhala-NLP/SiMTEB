import mteb
from mteb.abstasks import AbsTaskClassification


class SOLDClassification(AbsTaskClassification):
    metadata = mteb.TaskMetadata(
        name="SOLDClassification",
        description=(
            "Sinhala offensive language identification. Given a Sinhala "
            "social-media post, classify it as offensive or not offensive."
        ),
        reference="https://doi.org/10.1007/s10579-024-09723-1",
        type="Classification",
        category="t2c",
        modalities=["text"],
        main_score="f1",
        eval_langs=["sin-Sinh"],
        eval_splits=["test"],
        dataset={
            "path": "sinhala-nlp/SiMTEB-SOLD",
            "revision": "c42e5cbd050d78ef73f056cb9a2de13e06166269",
        },
        domains=["Social", "Written"],
        task_subtypes=["Sentiment/Hate speech"],
        annotations_creators="human-annotated",
        sample_creation="found",
        prompt="Represent the Sinhala social-media post for offensive-language classification.",
    )

    input_column_name = "text"
    label_column_name = "label"
