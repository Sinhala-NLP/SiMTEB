import mteb

from .supervised import AbsTaskSupervisedPairClassification


class SinhalaContextualSentiment(AbsTaskSupervisedPairClassification):
    """News article + comment -> negative / neutral / positive."""

    metadata = mteb.TaskMetadata(
        name="SinhalaContextualSentiment",
        description=(
            "Contextual Sinhala sentiment classification. The associated news article "
            "and reader comment are embedded independently and a lightweight probe "
            "predicts negative, neutral, or positive sentiment."
        ),
        reference="https://huggingface.co/datasets/sinhala-nlp/sinhala-sentiment-analysis",
        dataset={
            "path": "sinhala-nlp/SiMTEB-Sentiment",
            "revision": "main",
        },
        type="PairClassification",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["sin-Sinh"],
        main_score="f1",
        domains=["News", "Social", "Written"],
        annotations_creators="human-annotated",
        sample_creation="found",
        task_subtypes=["Sentiment Analysis"],
        prompt="Represent Sinhala text for contextual sentiment classification.",
    )

    sentence1_column_name = "sentence1"
    sentence2_column_name = "sentence2"
    label_column_name = "label"
    samples_per_label = 8
    n_experiments = 10
