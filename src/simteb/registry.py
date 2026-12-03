from __future__ import annotations

from collections.abc import Callable

import mteb

from simteb.tasks.bitext_mining import (
    EnSiTaSinhalaEnglishBitextMining,
    EnSiTaSinhalaTamilBitextMining,
    PaliSinhalaBitextMining,
    TamSiParaBitextMining,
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
from simteb.tasks.pair_regression import SinhalaEnglishQEDA, SinhalaEnglishQEHTER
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


def _sinhala_news_classification():
    return _builtin_task("SinhalaNewsClassification")


def _sib200_classification():
    # Current MTEB exposes SIB200 language subsets. Restrict the task to Sinhala.
    try:
        return _builtin_task("SIB200Classification", hf_subsets=["sin_Sinh"])
    except Exception:
        task = _builtin_task("SIB200Classification")
        subsets = list(getattr(task, "hf_subsets", []) or [])
        if "sin_Sinh" not in subsets:
            raise RuntimeError(
                "Current MTEB does not expose the expected SIB200 Sinhala subset "
                "'sin_Sinh'. Available subsets: " + repr(subsets)
            )
        task.hf_subsets = ["sin_Sinh"]
        return task


def _sib200_clustering():
    try:
        return _builtin_task("SIB200ClusteringS2S", hf_subsets=["sin_Sinh"])
    except Exception:
        task = _builtin_task("SIB200ClusteringS2S")
        subsets = list(getattr(task, "hf_subsets", []) or [])
        if "sin_Sinh" not in subsets:
            raise RuntimeError(
                "Current MTEB does not expose the expected SIB200 Sinhala subset "
                "'sin_Sinh'. Available subsets: " + repr(subsets)
            )
        task.hf_subsets = ["sin_Sinh"]
        return task


def _flores_sinhala_english():
    return _builtin_task(
        "FloresBitextMining",
        hf_subsets=["eng_Latn-sin_Sinh"],
    )


TASK_REGISTRY: dict[str, TaskFactory] = {
    # Classification
    "SOLDClassification": SOLDClassification,
    "SinhalaNewsClassification": _sinhala_news_classification,
    "SinhalaMisinformationClassification": SinhalaMisinformationClassification,
    "SIB200Classification": _sib200_classification,
    # Clustering
    "NSinaCategoryClustering": NSinaCategoryClustering,
    "SIB200ClusteringS2S": _sib200_clustering,
    # Pair classification
    "SinhalaHeadlinePrediction": SinhalaHeadlinePrediction,
    "SinhalaContextualSentiment": SinhalaContextualSentiment,
    # Regression (both SiMTEB tasks are pair-regression probes)
    "SinhalaEnglishQEDA": SinhalaEnglishQEDA,
    "SinhalaEnglishQEHTER": SinhalaEnglishQEHTER,
    # STS
    "MUSTSSinhalaSTS": MUSTSSinhalaSTS,
    # Bitext mining
    "FloresSinhalaEnglishBitextMining": _flores_sinhala_english,
    "PaliSinhalaBitextMining": PaliSinhalaBitextMining,
    "TamSiParaBitextMining": TamSiParaBitextMining,
    "EnSiTaSinhalaEnglishBitextMining": EnSiTaSinhalaEnglishBitextMining,
    "EnSiTaSinhalaTamilBitextMining": EnSiTaSinhalaTamilBitextMining,
    # Retrieval
    "NSinaHeadlineRetrieval": NSinaHeadlineRetrieval,
    "XLSumSinhalaRetrieval": XLSumSinhalaRetrieval,
    "M2DSSinhalaRetrieval": M2DSSinhalaRetrieval,
    "SiTSERetrieval": SiTSERetrieval,
    # Reranking
    "M2DSSinhalaReranking": M2DSSinhalaReranking,
    "XLSumSinhalaReranking": XLSumSinhalaReranking,
    "SiTSEReranking": SiTSEReranking,
    # Multilabel classification
    "SalAngaBhavaAspectClassification": SalAngaBhavaAspectClassification,
    "SinhalaEntityTypeClassification": SinhalaEntityTypeClassification,
}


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
    "STS": ["MUSTSSinhalaSTS"],
    "BitextMining": [
        "FloresSinhalaEnglishBitextMining",
        "PaliSinhalaBitextMining",
        "TamSiParaBitextMining",
        "EnSiTaSinhalaEnglishBitextMining",
        "EnSiTaSinhalaTamilBitextMining",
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

# Backwards-compatible alias for early SiMTEB scripts that used PairRegression.
CATEGORY_ALIASES = {
    "PairRegression": "Regression",
}


def get_task(name: str):
    if name not in TASK_REGISTRY:
        raise KeyError(
            f"Unknown task {name!r}. Available tasks: {sorted(TASK_REGISTRY)}"
        )
    return TASK_REGISTRY[name]()


def get_tasks(names=None, categories=None):
    if names is not None and categories is not None:
        raise ValueError("Specify names or categories, not both.")

    if names is not None:
        return [get_task(name) for name in names]

    if categories is not None:
        selected: list[str] = []
        for category in categories:
            category = CATEGORY_ALIASES.get(category, category)
            if category not in CATEGORY_REGISTRY:
                raise KeyError(
                    f"Unknown category {category!r}. "
                    f"Available categories: {sorted(CATEGORY_REGISTRY)}"
                )
            selected.extend(CATEGORY_REGISTRY[category])
        return [get_task(name) for name in dict.fromkeys(selected)]

    return [factory() for factory in TASK_REGISTRY.values()]
