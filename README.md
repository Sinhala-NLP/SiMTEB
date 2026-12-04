# SiMTEB

**SiMTEB** is a benchmark for evaluating text embedding models on Sinhala.

It follows the MTEB evaluation framework and covers a broad range of embedding capabilities, including classification, clustering, semantic similarity, bitext mining, retrieval, reranking, regression, and multilabel classification.

SiMTEB currently contains **26 evaluation tasks across 9 task types**.

## Task types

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

For the complete task list, see [`TASKS.md`](TASKS.md).

## Installation

Clone the repository:

```bash
git clone https://github.com/Sinhala-NLP/SiMTEB.git
cd SiMTEB
```

Install SiMTEB in editable mode:

```bash
python -m pip install -e .
```

## Running the benchmark

Evaluate a model on the complete benchmark:

```bash
python evaluate.py \
    --model intfloat/multilingual-e5-large \
    --batch-size 32
```

A larger embedding model can be evaluated in the same way:

```bash
python evaluate.py \
    --model Qwen/Qwen3-Embedding-8B \
    --batch-size 8
```

SiMTEB uses the model identifier provided by Hugging Face/MTEB.

## Evaluation conventions

- Embedding models are always frozen.
- Standard MTEB Classification uses **8 examples per label and 10 experiments**.
- `SinhalaContextualSentiment` embeds the article and comment independently and trains a multinomial logistic-regression probe on:

  ```text
  [u, v, |u-v|, u*v]
  ```

- Regression tasks embed the Sinhala source and English machine translation independently and fit a Ridge regression probe using the same pair representation:

  ```text
  [u, v, |u-v|, u*v]
  ```

  SiMTEB reports **Pearson correlation** as the main quality-estimation score. Spearman correlation, MAE, MSE, RMSE, and R² are also returned.

- STS directly evaluates embedding similarity against human similarity scores. No regression probe is trained.
- Retrieval and Reranking use MTEB v2 `corpus`, `queries`, `qrels`, and, where applicable, `top_ranked` configurations.
- Other task types use their corresponding MTEB evaluation protocols.

## Bitext mining

SiMTEB evaluates three parallel resources in both directions:

| Resource | Direction |
|---|---|
| FLORES | English → Sinhala |
| FLORES | Sinhala → English |
| TamSiPara | Sinhala → Tamil |
| TamSiPara | Tamil → Sinhala |
| Pali–Sinhala | Pali → Sinhala |
| Pali–Sinhala | Sinhala → Pali |

These are treated as six directional evaluation tasks derived from three parallel resources.

## Benchmark scores

SiMTEB reports results at three levels:

1. individual task scores;
2. mean score for each task type;
3. overall benchmark scores.

The primary aggregate is **Mean(TaskType)**, which gives each task type equal weight.

**Mean(Task)** is also reported as a secondary aggregate.

## Dataset reproducibility

Prepared SiMTEB datasets are hosted under the [`sinhala-nlp`](https://huggingface.co/sinhala-nlp) organisation on Hugging Face.

Dataset revisions used by the benchmark are pinned to specific Hugging Face commit hashes in the task definitions to ensure reproducibility.

Existing MTEB tasks such as `SinhalaNewsClassification` and the Sinhala subsets of SIB200 are loaded through MTEB directly.

## Citation

Citation coming soon.

## Licence

Individual datasets retain their original licences. Please refer to the corresponding dataset repositories and publications for dataset-specific licensing information.