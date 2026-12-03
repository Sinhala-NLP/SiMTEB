# SiMTEB

SiMTEB is a Sinhala-focused text-embedding benchmark built on MTEB. Embedding
models are always frozen. Native MTEB evaluators are used wherever possible;
SiMTEB adds two generic extensions for tasks that are not represented by a
single native MTEB input column: supervised pair classification and pair
regression.

The code targets the **MTEB 2.27.x** API family (minimum tested target:
`mteb>=2.27.33,<3`).

## SiMTEB v1 candidate suite

The current executable target contains **25 tasks across 9 categories**.

| Category | Tasks |
|---|---|
| Classification | `SOLDClassification`, `SinhalaNewsClassification`, `SinhalaMisinformationClassification`, `SIB200Classification` |
| Clustering | `NSinaCategoryClustering`, `SIB200ClusteringS2S` |
| Pair Classification | `SinhalaHeadlinePrediction`, `SinhalaContextualSentiment` |
| Regression | `SinhalaEnglishQEDA`, `SinhalaEnglishQEHTER` |
| STS | `MUSTSSinhalaSTS` |
| Bitext Mining | `FloresSinhalaEnglishBitextMining`, `PaliSinhalaBitextMining`, `TamSiParaBitextMining`, `EnSiTaSinhalaEnglishBitextMining`, `EnSiTaSinhalaTamilBitextMining` |
| Retrieval | `NSinaHeadlineRetrieval`, `XLSumSinhalaRetrieval`, `M2DSSinhalaRetrieval`, `SiTSERetrieval` |
| Reranking | `M2DSSinhalaReranking`, `XLSumSinhalaReranking`, `SiTSEReranking` |
| Multilabel Classification | `SalAngaBhavaAspectClassification`, `SinhalaEntityTypeClassification` |

`SIB200Classification`, `SIB200ClusteringS2S`, `SinhalaNewsClassification`, and
FLORES are reused directly from MTEB rather than copied to the Sinhala-NLP
Hugging Face organisation.

M2DS is deliberately **not** used for clustering. Its BBC related-article groups
are overlapping rather than a partition of documents, so they are suitable for
multi-relevant Retrieval/Reranking but not standard single-label clustering.

The original Kadupitiya et al. relatedness labels are **not included** because
those labels are not currently available in a recoverable public form. MUSTS is
therefore the only STS task in v1.

## Installation

```bash
python -m pip install -e .
```

For development without an editable install:

```bash
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
```

## Validate task definitions

```bash
python scripts/validate/validate_tasks.py
```

This instantiates all 25 task definitions. It does not download every dataset.

## Dataset preparation

Always run `--dry-run` first when available.

### Classification

SOLD:

```bash
python scripts/prepare/prepare_sold.py
```

Sinhala misinformation:

```bash
python scripts/prepare/prepare_misinformation.py --dry-run
python scripts/prepare/prepare_misinformation.py
```

`SinhalaNewsClassification` and `SIB200Classification` are maintained by MTEB.

### Clustering

NSina:

```bash
python scripts/prepare/prepare_nsina_clustering.py --dry-run
python scripts/prepare/prepare_nsina_clustering.py
```

`SIB200ClusteringS2S` is maintained by MTEB.

### Pair Classification

Headline prediction:

```bash
python scripts/prepare/prepare_nhp.py --dry-run
python scripts/prepare/prepare_nhp.py
```

Contextual sentiment:

```bash
python scripts/prepare/prepare_sentiment.py --dry-run
python scripts/prepare/prepare_sentiment.py
```

### Regression / QE

The two regression tasks are pair-regression probes over frozen embeddings.

DA:

```bash
python scripts/prepare/prepare_qe_da.py --dry-run
python scripts/prepare/prepare_qe_da.py
```

HTER:

```bash
python scripts/prepare/prepare_qe_hter.py --dry-run
python scripts/prepare/prepare_qe_hter.py
```

### STS

```bash
python scripts/prepare/prepare_musts.py --dry-run
python scripts/prepare/prepare_musts.py
```

### Bitext Mining

Pali-Sinhala:

```bash
python scripts/prepare/prepare_pali_sinhala.py --dry-run
python scripts/prepare/prepare_pali_sinhala.py
```

TamSiPara and EnSiTa can be converted from the original files using:

```bash
python scripts/prepare/prepare_local_bitext.py \
  --input /path/to/file.tsv \
  --source-column sinhala \
  --target-column tamil \
  --repo-id sinhala-nlp/SiMTEB-example \
  --dry-run
```

FLORES Si-En is reused directly from MTEB.

### Retrieval and Reranking

NSina headline -> article:

```bash
python scripts/prepare/prepare_nsina_retrieval.py --dry-run
python scripts/prepare/prepare_nsina_retrieval.py
```

XL-Sum summary -> article; the same prepared repository includes fixed lexical
candidate sets for reranking:

```bash
python scripts/prepare/prepare_xlsum_retrieval.py --dry-run
python scripts/prepare/prepare_xlsum_retrieval.py
```

M2DS summary -> source documents; exact duplicate articles are globally
content-deduplicated and a document may be relevant to multiple summaries:

```bash
python scripts/prepare/prepare_m2ds.py --dry-run
python scripts/prepare/prepare_m2ds.py
```

SiTSE complex sentence -> human simplifications; the same prepared repository
contains TF-IDF-mined fixed candidates for reranking:

```bash
python scripts/prepare/prepare_sitse.py --dry-run
python scripts/prepare/prepare_sitse.py
```

The SiTSE script detects the released source-column layout and prints it during
the dry run. The intended scale is about 1,000 complex queries and roughly 3,000
human simplification relations.

### Multilabel Classification

SalAngaBhava:

```bash
python scripts/prepare/prepare_salangabhava.py --dry-run
python scripts/prepare/prepare_salangabhava.py
```

The preparation keeps native Sinhala-script reviews and excludes Romanised or
strongly code-mixed rows by default.

Entity types from the Ananya/SINHALA-GLUE NER corpus:

```bash
python scripts/prepare/prepare_entity_types.py --dry-run
python scripts/prepare/prepare_entity_types.py
```

Token-level `PER`, `ORG`, and `LOC` annotations are collapsed to sentence-level
multi-label targets. Sentences with no named entity are excluded.

## Pin dataset revisions

Preparation scripts print the Hugging Face commit SHA after upload. Replace every
temporary:

```python
"revision": "main"
```

with the exact SHA before the benchmark release.

## Run one task

```bash
python evaluate.py \
  --model Qwen/Qwen3-Embedding-8B \
  --tasks SOLDClassification \
  --batch-size 32 \
  --cache-folder /scratch/hpc/37/ranasint/mteb_cache
```

## Run one category

```bash
python evaluate.py \
  --model intfloat/multilingual-e5-large \
  --categories Regression \
  --batch-size 32 \
  --cache-folder /scratch/hpc/37/ranasint/mteb_cache
```

The old development alias `PairRegression` is also accepted and maps to
`Regression`.

## Run all SiMTEB tasks

```bash
python evaluate.py \
  --model intfloat/multilingual-e5-large \
  --batch-size 32 \
  --cache-folder /scratch/hpc/37/ranasint/mteb_cache
```

## Evaluation conventions

- Embedding models are always frozen.
- Standard MTEB Classification uses 8 examples per label and 10 experiments.
- `SinhalaContextualSentiment` embeds article/comment independently and trains a
  multinomial logistic-regression probe on `[u, v, |u-v|, u*v]`.
- Regression embeds Sinhala source and English MT independently and fits a Ridge
  probe on the same pair representation. SiMTEB reports Pearson as the main QE
  score, with Spearman/MAE/MSE/RMSE/R² also returned.
- STS directly evaluates embedding similarity against human similarity scores;
  it does not train a regression probe.
- Retrieval/Reranking use MTEB v2 `corpus`, `queries`, `qrels`, and optional
  `top_ranked` configurations.
