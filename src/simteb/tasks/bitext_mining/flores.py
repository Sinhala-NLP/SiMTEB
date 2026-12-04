import mteb
from mteb.abstasks import AbsTaskBitextMining


DATASET_PATH = "sinhala-nlp/SiMTEB-FLORES-EnSi"
DATASET_REVISION = "main"  # Replace with the SHA printed by prepare_flores_bitext.py


class FLORESEnglishSinhalaBitextMining(AbsTaskBitextMining):
    metadata = mteb.TaskMetadata(
        name="FLORESEnglishSinhalaBitextMining",
        description=(
            "English-to-Sinhala bitext mining using the FLORES English-Sinhala "
            "devtest pairs."
        ),
        dataset={
            "path": DATASET_PATH,
            "name": "eng_Latn-sin_Sinh",
            "revision": DATASET_REVISION,
        },
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn", "sin-Sinh"],
        main_score="f1",
        domains=["Non-fiction", "Encyclopaedic", "Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
        reference="https://aclanthology.org/2022.naacl-main.193/",
    )


class FLORESSinhalaEnglishBitextMining(AbsTaskBitextMining):
    metadata = mteb.TaskMetadata(
        name="FLORESSinhalaEnglishBitextMining",
        description=(
            "Sinhala-to-English bitext mining using the FLORES English-Sinhala "
            "devtest pairs with the retrieval direction reversed."
        ),
        dataset={
            "path": DATASET_PATH,
            "name": "sin_Sinh-eng_Latn",
            "revision": DATASET_REVISION,
        },
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh", "eng-Latn"],
        main_score="f1",
        domains=["Non-fiction", "Encyclopaedic", "Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
        reference="https://aclanthology.org/2022.naacl-main.193/",
    )
