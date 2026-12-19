import mteb

from .supervised import AbsTaskSupervisedPairClassification


class SinhalaHeadlinePrediction(AbsTaskSupervisedPairClassification):

    metadata = mteb.TaskMetadata(
        name="SinhalaHeadlinePrediction",

        description=(
            "Few-shot supervised pair classification of Sinhala news "
            "articles and candidate headlines, predicting whether "
            "each headline corresponds to its article."
        ),

        reference=(
            "https://huggingface.co/datasets/"
            "sinhala-nlp/sinhala-headline-prediction"
        ),

        dataset={
            "path": "sinhala-nlp/SiMTEB-NHP",

            # Replace with your actual Hugging Face
            # dataset revision SHA.
            "revision": "15cbde77537a2af61ab1d5c9807d77371d7d7e2a",
        },

        type="PairClassification",

        category="t2t",

        modalities=[
            "text",
        ],

        eval_splits=[
            "test",
        ],

        eval_langs=[
            "sin-Sinh",
        ],

        main_score="f1",

        date=(
            "2024-01-01",
            "2024-12-31",
        ),

        domains=[
            "News",
            "Written",
        ],

        license=None,

        annotations_creators="derived",

        dialect=[],

        sample_creation="found",

        bibtex_citation="",
    )

    # Use the same supervised pair-classification evaluator as
    # SinhalaContextualSentiment: frozen embeddings of both texts,
    # [u, v, |u-v|, u*v] pair features, logistic regression,
    # 8 examples per class, 10 experiments, macro-F1.
    #
    # The headline dataset uses "labels" (plural); the contextual
    # sentiment dataset uses "label" (singular).
    sentence1_column_name = "sentence1"
    sentence2_column_name = "sentence2"
    label_column_name = "labels"
    samples_per_label = 8
    n_experiments = 10
