import mteb

from .base import AbsTaskPairRegression


class SinhalaEnglishQEDA(AbsTaskPairRegression):
    metadata = mteb.TaskMetadata(
        name="SinhalaEnglishQEDA",
        description=(
            "Reference-free Sinhala-to-English machine-translation quality estimation. "
            "The Sinhala source and English MT hypothesis are embedded independently, "
            "and a regression probe predicts human Direct Assessment quality."
        ),
        dataset={
            "path": "sinhala-nlp/SiMTEB-QE-DA",
            "revision": "main",
        },
        type="Regression",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh", "eng-Latn"],
        main_score="pearson",
        domains=["Encyclopaedic", "Written"],
        annotations_creators="expert-annotated",
        sample_creation="found",
        prompt="Represent text for Sinhala-English translation quality estimation.",
    )
