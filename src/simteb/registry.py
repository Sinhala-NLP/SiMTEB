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
from simteb.tasks.clustering import NSinaCategoryClustering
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
from simteb.tasks.sts import MUSTSSinhalaSTS


TaskFactory = Callable[[], object]


def _builtin_task(name: str, **kwargs):
    """Load a maintained MTEB task while keeping SiMTEB's registry uniform."""
    return mteb.get_task(name, **kwargs)


# ============================================================
# Native MTEB tasks used by SiMTEB
# ============================================================


def _sinhala_news_classification():
    return _builtin_task("SinhalaNewsClassification")


def _sib200_classification():
    """Load only the Sinhala subset of SIB200 Classification."""

    try:
        return _builtin_task(
            "SIB200Classification",
            hf_subsets=["sin_Sinh"],
        )

    except Exception:
        task = _builtin_task("SIB200Classification")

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
    """Load only the Sinhala subset of SIB200 Clustering."""

    try:
        return _builtin_task(
            "SIB200ClusteringS2S",
            hf_subsets=["sin_Sinh"],
        )

    except Exception:
        task = _builtin_task("SIB200ClusteringS2S")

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
    #
    # Both tasks use Sinhala source + English MT embedding
    # pairs with a regression probe.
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
    #
    # Three underlying resources, evaluated in both
    # translation/retrieval directions.
    # --------------------------------------------------------

    # FLORES
    "FLORESEnglishSinhalaBitextMining":
        FLORESEnglishSinhalaBitextMining,

    "FLORESSinhalaEnglishBitextMining":
        FLORESSinhalaEnglishBitextMining,

    # TamSiPara
    "TamSiParaSinhalaTamilBitextMining":
        TamSiParaSinhalaTamilBitextMining,

    "TamSiParaTamilSinhalaBitextMining":
        TamSiParaTamilSinhalaBitextMining,

    # Pali-Sinhala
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
# Category registry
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


# ============================================================
# Backwards-compatible aliases
# ============================================================

CATEGORY_ALIASES = {
    "PairRegression": "Regression",
}


# ============================================================
# Public registry API
# ============================================================


def get_task(name: str):
    """Instantiate a single SiMTEB task by name."""

    if name not in TASK_REGISTRY:
        raise KeyError(
            f"Unknown task {name!r}. "
            f"Available tasks: {sorted(TASK_REGISTRY)}"
        )

    return TASK_REGISTRY[name]()


def get_tasks(names=None, categories=None):
    """Instantiate SiMTEB tasks.

    Parameters
    ----------
    names:
        Optional iterable of explicit task names.

    categories:
        Optional iterable of SiMTEB task categories.

    If neither is supplied, all registered SiMTEB tasks are returned.
    """

    if names is not None and categories is not None:
        raise ValueError(
            "Specify names or categories, not both."
        )

    # --------------------------------------------------------
    # Explicit task selection
    # --------------------------------------------------------

    if names is not None:
        return [
            get_task(name)
            for name in names
        ]

    # --------------------------------------------------------
    # Category selection
    # --------------------------------------------------------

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
                    "Available categories: "
                    f"{sorted(CATEGORY_REGISTRY)}"
                )

            selected.extend(
                CATEGORY_REGISTRY[category]
            )

        # Preserve order while removing duplicates.
        selected = list(
            dict.fromkeys(selected)
        )

        return [
            get_task(name)
            for name in selected
        ]

    # --------------------------------------------------------
    # Entire benchmark
    # --------------------------------------------------------

    return [
        factory()
        for factory in TASK_REGISTRY.values()
    ]