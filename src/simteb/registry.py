from __future__ import annotations

from collections.abc import Callable

import mteb

from simteb.tasks.bitext_mining import (
    FLORESEnglishSinhalaBitextMining,
    FLORESSinhalaEnglishBitextMining,
    PaliSinhalaBitextMining,
    SinhalaPaliBitextMining,
    TamSiParaSinhalaTamilBitextMining,
    TamSiParaTamilSinhalaBitextMining,
)

from simteb.tasks.classification import (
    SOLDClassification,
    SinhalaMisinformationClassification,
)

from simteb.tasks.clustering import (
    NSinaCategoryClustering,
)

from simteb.tasks.multilabel_classification import (
    SalAngaBhavaAspectClassification,
    SinhalaEntityTypeClassification,
)

from simteb.tasks.pair_classification import (
    SinhalaContextualSentiment,
    SinhalaHeadlinePrediction,
)

from simteb.tasks.pair_regression import (
    SinhalaEnglishQEDA,
    SinhalaEnglishQEHTER,
)

from simteb.tasks.reranking import (
    M2DSSinhalaReranking,
    SiTSEReranking,
    XLSumSinhalaReranking,
)

from simteb.tasks.retrieval import (
    M2DSSinhalaRetrieval,
    NSinaHeadlineRetrieval,
    SiTSERetrieval,
    XLSumSinhalaRetrieval,
)

from simteb.tasks.sts import (
    MUSTSSinhalaSTS,
)


TaskFactory = Callable[[], object]


# ============================================================
# Native MTEB tasks
# ============================================================

def _builtin_task(name: str, **kwargs):
    return mteb.get_task(name, **kwargs)


def _sinhala_news_classification():
    """
    Current maintained MTEB version of Sinhala News Classification.

    SiMTEB keeps the public benchmark name
    'SinhalaNewsClassification', while internally using v2.
    """
    return _builtin_task(
        "SinhalaNewsClassification.v2"
    )


def _sib200_classification():
    """
    Load only the Sinhala subset of the current SIB200
    classification task.
    """

    try:
        return _builtin_task(
            "SIB200Classification.v2",
            hf_subsets=["sin_Sinh"],
        )

    except Exception:
        task = _builtin_task(
            "SIB200Classification.v2"
        )

        subsets = list(
            getattr(task, "hf_subsets", []) or []
        )

        if "sin_Sinh" not in subsets:
            raise RuntimeError(
                "Current MTEB does not expose the expected "
                "SIB200 Sinhala subset 'sin_Sinh'. "
                f"Available subsets: {subsets!r}"
            )

        task.hf_subsets = ["sin_Sinh"]

        return task


def _sib200_clustering():
    """
    Load only the Sinhala subset of SIB200 clustering.
    """

    try:
        return _builtin_task(
            "SIB200ClusteringS2S",
            hf_subsets=["sin_Sinh"],
        )

    except Exception:
        task = _builtin_task(
            "SIB200ClusteringS2S"
        )

        subsets = list(
            getattr(task, "hf_subsets", []) or []
        )

        if "sin_Sinh" not in subsets:
            raise RuntimeError(
                "Current MTEB does not expose the expected "
                "SIB200 Sinhala subset 'sin_Sinh'. "
                f"Available subsets: {subsets!r}"
            )

        task.hf_subsets = ["sin_Sinh"]

        return task


# ============================================================
# Task registry
# ============================================================

TASK_REGISTRY: dict[str, TaskFactory] = {

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    "SOLDClassification":
        SOLDClassification,

    "SinhalaNewsClassification":
        _sinhala_news_classification,

    "SinhalaMisinformationClassification":
        SinhalaMisinformationClassification,

    "SIB200Classification":
        _sib200_classification,


    # --------------------------------------------------------
    # Clustering
    # --------------------------------------------------------

    "NSinaCategoryClustering":
        NSinaCategoryClustering,

    "SIB200ClusteringS2S":
        _sib200_clustering,


    # --------------------------------------------------------
    # Pair Classification
    # --------------------------------------------------------

    "SinhalaHeadlinePrediction":
        SinhalaHeadlinePrediction,

    "SinhalaContextualSentiment":
        SinhalaContextualSentiment,


    # --------------------------------------------------------
    # Regression
    # --------------------------------------------------------

    "SinhalaEnglishQEDA":
        SinhalaEnglishQEDA,

    "SinhalaEnglishQEHTER":
        SinhalaEnglishQEHTER,


    # --------------------------------------------------------
    # STS
    # --------------------------------------------------------

    "MUSTSSinhalaSTS":
        MUSTSSinhalaSTS,


    # --------------------------------------------------------
    # Bitext Mining
    # --------------------------------------------------------

    "FLORESEnglishSinhalaBitextMining":
        FLORESEnglishSinhalaBitextMining,

    "FLORESSinhalaEnglishBitextMining":
        FLORESSinhalaEnglishBitextMining,

    "TamSiParaSinhalaTamilBitextMining":
        TamSiParaSinhalaTamilBitextMining,

    "TamSiParaTamilSinhalaBitextMining":
        TamSiParaTamilSinhalaBitextMining,

    "PaliSinhalaBitextMining":
        PaliSinhalaBitextMining,

    "SinhalaPaliBitextMining":
        SinhalaPaliBitextMining,


    # --------------------------------------------------------
    # Retrieval
    # --------------------------------------------------------

    "NSinaHeadlineRetrieval":
        NSinaHeadlineRetrieval,

    "XLSumSinhalaRetrieval":
        XLSumSinhalaRetrieval,

    "M2DSSinhalaRetrieval":
        M2DSSinhalaRetrieval,

    "SiTSERetrieval":
        SiTSERetrieval,


    # --------------------------------------------------------
    # Reranking
    # --------------------------------------------------------

    "M2DSSinhalaReranking":
        M2DSSinhalaReranking,

    "XLSumSinhalaReranking":
        XLSumSinhalaReranking,

    "SiTSEReranking":
        SiTSEReranking,


    # --------------------------------------------------------
    # Multilabel Classification
    # --------------------------------------------------------

    "SalAngaBhavaAspectClassification":
        SalAngaBhavaAspectClassification,

    "SinhalaEntityTypeClassification":
        SinhalaEntityTypeClassification,
}


# ============================================================
# Task categories
# ============================================================

CATEGORY_REGISTRY: dict[str, list[str]] = {

    "Classification": [
        "SOLDClassification",
        "SinhalaNewsClassification",
        "SinhalaMisinformationClassification",
        "SIB200Classification",
    ],

    "Clustering": [
        "NSinaCategoryClustering",
        "SIB200ClusteringS2S",
    ],

    "PairClassification": [
        "SinhalaHeadlinePrediction",
        "SinhalaContextualSentiment",
    ],

    "Regression": [
        "SinhalaEnglishQEDA",
        "SinhalaEnglishQEHTER",
    ],

    "STS": [
        "MUSTSSinhalaSTS",
    ],

    "BitextMining": [
        "FLORESEnglishSinhalaBitextMining",
        "FLORESSinhalaEnglishBitextMining",
        "TamSiParaSinhalaTamilBitextMining",
        "TamSiParaTamilSinhalaBitextMining",
        "PaliSinhalaBitextMining",
        "SinhalaPaliBitextMining",
    ],

    "Retrieval": [
        "NSinaHeadlineRetrieval",
        "XLSumSinhalaRetrieval",
        "M2DSSinhalaRetrieval",
        "SiTSERetrieval",
    ],

    "Reranking": [
        "M2DSSinhalaReranking",
        "XLSumSinhalaReranking",
        "SiTSEReranking",
    ],

    "MultilabelClassification": [
        "SalAngaBhavaAspectClassification",
        "SinhalaEntityTypeClassification",
    ],
}


CATEGORY_ALIASES = {
    "PairRegression": "Regression",
}


# ============================================================
# Registry interface
# ============================================================

def get_task(name: str):
    """Instantiate one SiMTEB task."""

    if name not in TASK_REGISTRY:
        raise KeyError(
            f"Unknown task {name!r}. "
            f"Available tasks: {sorted(TASK_REGISTRY)}"
        )

    return TASK_REGISTRY[name]()


def get_tasks(
    names: list[str] | None = None,
    categories: list[str] | None = None,
):
    """Instantiate a set of SiMTEB tasks."""

    if names is not None and categories is not None:
        raise ValueError(
            "Specify names or categories, not both."
        )

    if names is not None:
        return [
            get_task(name)
            for name in names
        ]

    if categories is not None:

        selected: list[str] = []

        for category in categories:

            category = CATEGORY_ALIASES.get(
                category,
                category,
            )

            if category not in CATEGORY_REGISTRY:
                raise KeyError(
                    f"Unknown category {category!r}. "
                    f"Available categories: "
                    f"{sorted(CATEGORY_REGISTRY)}"
                )

            selected.extend(
                CATEGORY_REGISTRY[category]
            )

        # preserve order and remove duplicates
        selected = list(
            dict.fromkeys(selected)
        )

        return [
            get_task(name)
            for name in selected
        ]

    return [
        get_task(name)
        for name in TASK_REGISTRY
    ]