from simteb.registry import get_tasks


# Official SiMTEB v1 candidate suite.
#
# M2DS is intentionally not used for clustering because the underlying BBC
# related-article groups overlap heavily.  SIB200 is used in Classification and
# Clustering through MTEB's maintained implementations.  SiTSE is used only for
# Retrieval and Reranking; its human simplifications are not treated as STS labels.
SIMTEB_TASKS = [
    # Classification
    "SOLDClassification",
    "SinhalaNewsClassification",
    "SinhalaMisinformationClassification",
    "SIB200Classification",
    # Clustering
    "NSinaCategoryClustering",
    "SIB200ClusteringS2S",
    # Pair classification
    "SinhalaHeadlinePrediction",
    "SinhalaContextualSentiment",
    # Regression
    "SinhalaEnglishQEDA",
    "SinhalaEnglishQEHTER",
    # STS
    "MUSTSSinhalaSTS",
    # Bitext mining
    "FloresSinhalaEnglishBitextMining",
    "PaliSinhalaBitextMining",
    "TamSiParaBitextMining",
    "EnSiTaSinhalaEnglishBitextMining",
    "EnSiTaSinhalaTamilBitextMining",
    # Retrieval
    "NSinaHeadlineRetrieval",
    "XLSumSinhalaRetrieval",
    "M2DSSinhalaRetrieval",
    "SiTSERetrieval",
    # Reranking
    "M2DSSinhalaReranking",
    "XLSumSinhalaReranking",
    "SiTSEReranking",
    # Multilabel classification
    "SalAngaBhavaAspectClassification",
    "SinhalaEntityTypeClassification",
]


def get_benchmark_tasks():
    return get_tasks(names=SIMTEB_TASKS)
