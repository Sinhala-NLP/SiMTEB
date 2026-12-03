import mteb
from mteb.abstasks import AbsTaskBitextMining


class TamSiParaBitextMining(AbsTaskBitextMining):
    metadata = mteb.TaskMetadata(
        name="TamSiParaBitextMining",
        description="Tamil-Sinhala bitext mining using the TamSiPara parallel corpus.",
        dataset={
            "path": "sinhala-nlp/SiMTEB-TamSiPara",
            "revision": "main",
        },
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tam-Taml", "sin-Sinh"],
        main_score="f1",
        domains=["Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
    )
