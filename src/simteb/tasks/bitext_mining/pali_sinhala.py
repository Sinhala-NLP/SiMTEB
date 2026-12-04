import mteb
from mteb.abstasks import AbsTaskBitextMining


DATASET_PATH = "sinhala-nlp/SiMTEB-Pali-Sinhala"
DATASET_REVISION = "main"  # Replace with the SHA printed by prepare_pali_sinhala.py


class PaliSinhalaBitextMining(AbsTaskBitextMining):
    metadata = mteb.TaskMetadata(
        name="PaliSinhalaBitextMining",
        description=(
            "Pali-to-Sinhala bitext mining using aligned Tipitaka passages "
            "from the SinGen Pali-Sinhala resource."
        ),
        dataset={
            "path": DATASET_PATH,
            "name": "pli_Sinh-sin_Sinh",
            "revision": DATASET_REVISION,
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
        reference="https://huggingface.co/datasets/sinhala-nlp/pali-sinhala",
    )


class SinhalaPaliBitextMining(AbsTaskBitextMining):
    metadata = mteb.TaskMetadata(
        name="SinhalaPaliBitextMining",
        description=(
            "Sinhala-to-Pali bitext mining using the same aligned Tipitaka "
            "passages with the retrieval direction reversed."
        ),
        dataset={
            "path": DATASET_PATH,
            "name": "sin_Sinh-pli_Sinh",
            "revision": DATASET_REVISION,
        },
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh", "pli-Sinh"],
        main_score="f1",
        domains=["Religious", "Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
        reference="https://huggingface.co/datasets/sinhala-nlp/pali-sinhala",
    )
