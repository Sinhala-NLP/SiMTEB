import mteb
from mteb.abstasks import AbsTaskBitextMining


class PaliSinhalaBitextMining(AbsTaskBitextMining):
    metadata = mteb.TaskMetadata(
        name="PaliSinhalaBitextMining",
        description="Bitext mining between Pali (Sinhala script) and Sinhala using aligned Tipitaka passages.",
        dataset={
            "path": "sinhala-nlp/SiMTEB-Pali-Sinhala",
            "revision": "main",
        },
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["pli-Sinh", "sin-Sinh"],
        main_score="f1",
        domains=["Religious", "Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
    )
