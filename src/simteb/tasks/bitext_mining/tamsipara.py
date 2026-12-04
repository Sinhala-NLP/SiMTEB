import mteb
from mteb.abstasks import AbsTaskBitextMining


DATASET_PATH = "sinhala-nlp/SiMTEB-TamSiPara"
DATASET_REVISION = "main"  # Replace with the SHA printed by prepare_tamsipara.py


class TamSiParaSinhalaTamilBitextMining(AbsTaskBitextMining):
    metadata = mteb.TaskMetadata(
        name="TamSiParaSinhalaTamilBitextMining",
        description=(
            "Sinhala-to-Tamil bitext mining using the Tamil-Sinhala parallel "
            "resource distributed with SinGen."
        ),
        dataset={
            "path": DATASET_PATH,
            "name": "sin_Sinh-tam_Taml",
            "revision": DATASET_REVISION,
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
        reference=(
            "https://github.com/Sinhala-NLP/SinGen/"
            "blob/main/machine_translation/ta_si/ta_si.tsv"
        ),
    )


class TamSiParaTamilSinhalaBitextMining(AbsTaskBitextMining):
    metadata = mteb.TaskMetadata(
        name="TamSiParaTamilSinhalaBitextMining",
        description=(
            "Tamil-to-Sinhala bitext mining using the same TamSiPara held-out "
            "pairs with the retrieval direction reversed."
        ),
        dataset={
            "path": DATASET_PATH,
            "name": "tam_Taml-sin_Sinh",
            "revision": DATASET_REVISION,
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
        reference=(
            "https://github.com/Sinhala-NLP/SinGen/"
            "blob/main/machine_translation/ta_si/ta_si.tsv"
        ),
    )
