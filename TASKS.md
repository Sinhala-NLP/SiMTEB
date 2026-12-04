# SiMTEB Tasks

SiMTEB contains **26 evaluation tasks across 9 task types**.

## Classification

| Task | Description |
|---|---|
| `SOLDClassification` | Sinhala offensive-language classification |
| `SinhalaNewsClassification` | Sinhala news topic classification |
| `SinhalaMisinformationClassification` | Sinhala misinformation classification |
| `SIB200Classification` | Sinhala topic classification using the Sinhala subset of SIB200 |

The Classification category contains both binary and multiclass single-label classification tasks.

## Clustering

| Task | Description |
|---|---|
| `NSinaCategoryClustering` | Cluster Sinhala news articles according to news category |
| `SIB200ClusteringS2S` | Cluster Sinhala SIB200 texts according to topic |

## Pair Classification

| Task | Description |
|---|---|
| `SinhalaHeadlinePrediction` | Determine whether a headline corresponds to a Sinhala news article |
| `SinhalaContextualSentiment` | Predict sentiment from a Sinhala article/comment pair |

`SinhalaContextualSentiment` embeds both inputs independently and uses:

```text
[u, v, |u-v|, u*v]
```

as input to a multinomial logistic-regression probe.

## Regression

| Task | Description |
|---|---|
| `SinhalaEnglishQEDA` | Sinhala–English machine-translation quality estimation using Direct Assessment |
| `SinhalaEnglishQEHTER` | Sinhala–English machine-translation quality estimation using HTER |

For both tasks, the Sinhala source and English machine translation are independently embedded.

The regression probe uses:

```text
[u, v, |u-v|, u*v]
```

with Ridge regression.

The primary metric is Pearson correlation. Spearman correlation, MAE, MSE, RMSE, and R² are also returned.

## Semantic Textual Similarity

| Task | Description |
|---|---|
| `MUSTSSinhalaSTS` | Sinhala semantic textual similarity |

STS is evaluated directly from embedding similarity and does not train a downstream regression model.

## Bitext Mining

SiMTEB evaluates three parallel resources in both directions.

| Task | Direction |
|---|---|
| `FLORESEnglishSinhalaBitextMining` | English → Sinhala |
| `FLORESSinhalaEnglishBitextMining` | Sinhala → English |
| `TamSiParaSinhalaTamilBitextMining` | Sinhala → Tamil |
| `TamSiParaTamilSinhalaBitextMining` | Tamil → Sinhala |
| `PaliSinhalaBitextMining` | Pali → Sinhala |
| `SinhalaPaliBitextMining` | Sinhala → Pali |

The six tasks represent directional evaluation over three underlying parallel resources: FLORES, TamSiPara, and Pali–Sinhala.

## Retrieval

| Task | Description |
|---|---|
| `NSinaHeadlineRetrieval` | Retrieve the corresponding Sinhala news article using its headline |
| `XLSumSinhalaRetrieval` | Retrieve Sinhala documents using XL-Sum summaries |
| `M2DSSinhalaRetrieval` | Sinhala multi-document retrieval based on M2DS |
| `SiTSERetrieval` | Retrieve human simplifications for a complex Sinhala sentence |

Retrieval datasets use the MTEB v2:

```text
corpus
queries
qrels
```

representation.

## Reranking

| Task | Description |
|---|---|
| `M2DSSinhalaReranking` | Reranking on the Sinhala M2DS resource |
| `XLSumSinhalaReranking` | Reranking on Sinhala XL-Sum |
| `SiTSEReranking` | Reranking candidate simplifications for Sinhala complex sentences |

Reranking tasks use:

```text
corpus
queries
qrels
top_ranked
```

where applicable.

## Multilabel Classification

| Task | Description |
|---|---|
| `SalAngaBhavaAspectClassification` | Sinhala aspect multilabel classification |
| `SinhalaEntityTypeClassification` | Predict entity types occurring in a Sinhala sentence |

Unlike standard Classification, a single example in these tasks may be associated with multiple labels.

## Summary

| Task type | # Tasks |
|---|---:|
| Classification | 4 |
| Clustering | 2 |
| Pair Classification | 2 |
| Regression | 2 |
| STS | 1 |
| Bitext Mining | 6 |
| Retrieval | 4 |
| Reranking | 3 |
| Multilabel Classification | 2 |
| **Total** | **26** |

## Evaluation

All embedding models are frozen during SiMTEB evaluation.

Standard MTEB Classification uses **8 examples per label with 10 experiments**.

Task-specific lightweight probes are used only where required by the evaluation protocol. Similarity, retrieval, reranking, clustering, and bitext-mining tasks evaluate the embedding space directly using their corresponding MTEB protocols.

## Citation

Citation coming soon.