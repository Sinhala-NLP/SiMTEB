import mteb
from mteb.abstasks import AbsTaskSTS


class MUSTSSinhalaSTS(AbsTaskSTS):
    metadata = mteb.TaskMetadata(
        name="MUSTSSinhalaSTS",
        description="Sinhala semantic textual similarity using the Sinhala portion of MUSTS.",
        dataset={
            "path": "sinhala-nlp/SiMTEB-MUSTS",
            "revision": "main",
        },
        type="STS",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="spearman",
        domains=["Written"],
        annotations_creators="human-annotated",
        sample_creation="human-translated and localized",
        prompt="Retrieve semantically similar Sinhala text.",
    )

    column_names = ("sentence1", "sentence2")
    min_score = 0
    max_score = 5
