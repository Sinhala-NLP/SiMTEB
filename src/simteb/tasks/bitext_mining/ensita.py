import mteb
from mteb.abstasks import AbsTaskBitextMining


class EnSiTaSinhalaEnglishBitextMining(AbsTaskBitextMining):
    metadata = mteb.TaskMetadata(
        name="EnSiTaSinhalaEnglishBitextMining",
        description="Sinhala-English bitext mining using EnSiTa.",
        dataset={
            "path": "sinhala-nlp/SiMTEB-EnSiTa-SiEn",
            "revision": "main",
        },
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh", "eng-Latn"],
        main_score="f1",
        domains=["Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
    )


class EnSiTaSinhalaTamilBitextMining(AbsTaskBitextMining):
    metadata = mteb.TaskMetadata(
        name="EnSiTaSinhalaTamilBitextMining",
        description="Sinhala-Tamil bitext mining using EnSiTa.",
        dataset={
            "path": "sinhala-nlp/SiMTEB-EnSiTa-SiTa",
            "revision": "main",
        },
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh", "tam-Taml"],
        main_score="f1",
        domains=["Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
    )
