from simteb.registry import get_tasks


SIMTEB_TASKS = [

    # Classification
    "SOLDClassification",
    "SinhalaNewsClassification",
    "SinhalaMisinformationClassification",
    "SIB200Classification",

    # Clustering
    "NSinaCategoryClustering",
    "SIB200ClusteringS2S",

    # Pair Classification
    "SinhalaHeadlinePrediction",
    "SinhalaContextualSentiment",

    # Regression
    "SinhalaEnglishQEDA",
    "SinhalaEnglishQEHTER",

    # STS
    "MUSTSSinhalaSTS",

    # Bitext Mining
    "FLORESEnglishSinhalaBitextMining",
    "FLORESSinhalaEnglishBitextMining",
    "TamSiParaSinhalaTamilBitextMining",
    "TamSiParaTamilSinhalaBitextMining",
    "PaliSinhalaBitextMining",
    "SinhalaPaliBitextMining",

    # Retrieval
    "NSinaHeadlineRetrieval",
    "XLSumSinhalaRetrieval",
    "M2DSSinhalaRetrieval",
    "SiTSERetrieval",

    # Reranking
    "M2DSSinhalaReranking",
    "XLSumSinhalaReranking",
    "SiTSEReranking",

    # Multilabel Classification
    "SalAngaBhavaAspectClassification",
    "SinhalaEntityTypeClassification",
]


def get_benchmark_tasks():
    """Return all 26 SiMTEB tasks."""

    return get_tasks(
        names=SIMTEB_TASKS
    )