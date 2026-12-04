#!/usr/bin/env bash

set -euo pipefail


# ============================================================
# SiMTEB — prepare all datasets
#
# Usage:
#
#   Dry run:
#       bash scripts/prepare/prepare_all.sh --dry-run
#
#   Upload:
#       bash scripts/prepare/prepare_all.sh
#
# Optional environment variables:
#
#   MISINFO_XLSX=Corpus.xlsx
#   QE_HTER_SOURCE_DIR=data/raw/mlqe-pe
#   SALANGABHAVA_MIN_SINHALA_RATIO=1.00
#
# ============================================================


PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"


# ------------------------------------------------------------
# Arguments
# ------------------------------------------------------------

DRY_RUN=""

if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN="--dry-run"
elif [[ -n "${1:-}" ]]; then
    echo "Unknown argument: $1"
    echo
    echo "Usage:"
    echo "  bash scripts/prepare/prepare_all.sh --dry-run"
    echo "  bash scripts/prepare/prepare_all.sh"
    exit 1
fi


# ------------------------------------------------------------
# Local inputs
# ------------------------------------------------------------

MISINFO_XLSX="${MISINFO_XLSX:-Corpus.xlsx}"

QE_HTER_SOURCE_DIR="${QE_HTER_SOURCE_DIR:-data/raw/mlqe-pe}"

SALANGABHAVA_MIN_SINHALA_RATIO="${SALANGABHAVA_MIN_SINHALA_RATIO:-1.00}"


# ------------------------------------------------------------
# Environment
# ------------------------------------------------------------

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

mkdir -p logs/prepare


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

run_prepare() {

    local name="$1"
    shift

    local logfile="logs/prepare/${name}.log"

    echo
    echo "============================================================"
    echo "Preparing: ${name}"
    echo "============================================================"
    echo
    echo "Command:"
    printf ' %q' "$@"

    if [[ -n "${DRY_RUN}" ]]; then
        printf ' %q' "${DRY_RUN}"
    fi

    echo
    echo

    if [[ -n "${DRY_RUN}" ]]; then
        "$@" "${DRY_RUN}" 2>&1 | tee "${logfile}"
    else
        "$@" 2>&1 | tee "${logfile}"
    fi

    echo
    echo "Completed: ${name}"
    echo "Log:       ${logfile}"
}


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------

echo
echo "============================================================"
echo "SiMTEB dataset preparation"
echo "============================================================"

if [[ -n "${DRY_RUN}" ]]; then
    echo "Mode: DRY RUN"
else
    echo "Mode: UPLOAD"
fi

echo
echo "Project root:"
echo "  ${PROJECT_ROOT}"

echo
echo "Misinformation source:"
echo "  ${MISINFO_XLSX}"

echo
echo "QE HTER source:"
echo "  ${QE_HTER_SOURCE_DIR}"

echo
echo "SalAngaBhava minimum Sinhala ratio:"
echo "  ${SALANGABHAVA_MIN_SINHALA_RATIO}"

echo


# ============================================================
# 1. Classification
# ============================================================

# SOLD is already prepared and pinned.
#
# SinhalaNewsClassification is consumed directly.
#
# SIB200Classification is consumed directly.


run_prepare \
    "misinformation" \
    python scripts/prepare/prepare_misinformation.py \
        --input "${MISINFO_XLSX}"


# ============================================================
# 2. Clustering
# ============================================================

# SIB200ClusteringS2S is consumed directly.


run_prepare \
    "nsina_clustering" \
    python scripts/prepare/prepare_nsina_clustering.py


# ============================================================
# 3. Pair classification
# ============================================================

# SinhalaHeadlinePrediction (NHP) is already prepared and pinned.


run_prepare \
    "contextual_sentiment" \
    python scripts/prepare/prepare_sentiment.py


# ============================================================
# 4. Regression
# ============================================================

run_prepare \
    "qe_da" \
    python scripts/prepare/prepare_qe_da.py


run_prepare \
    "qe_hter" \
    python scripts/prepare/prepare_qe_hter.py \
        --source-dir "${QE_HTER_SOURCE_DIR}"


# ============================================================
# 5. STS
# ============================================================

run_prepare \
    "musts" \
    python scripts/prepare/prepare_musts.py


# ============================================================
# 6. Bitext mining
#
# Each preparation produces BOTH directions.
# ============================================================

run_prepare \
    "flores_bitext" \
    python scripts/prepare/prepare_flores_bitext.py


run_prepare \
    "tamsipara" \
    python scripts/prepare/prepare_tamsipara.py


run_prepare \
    "pali_sinhala" \
    python scripts/prepare/prepare_pali_sinhala.py


# ============================================================
# 7. Retrieval
# ============================================================

run_prepare \
    "nsina_retrieval" \
    python scripts/prepare/prepare_nsina_retrieval.py


run_prepare \
    "xlsum_retrieval" \
    python scripts/prepare/prepare_xlsum_retrieval.py


# M2DS preparation also constructs its reranking data.

run_prepare \
    "m2ds" \
    python scripts/prepare/prepare_m2ds.py


# SiTSE preparation also constructs its reranking data.

run_prepare \
    "sitse" \
    python scripts/prepare/prepare_sitse.py


# ============================================================
# 8. Multilabel classification
# ============================================================

run_prepare \
    "salangabhava" \
    python scripts/prepare/prepare_salangabhava.py \
        --min-sinhala-ratio "${SALANGABHAVA_MIN_SINHALA_RATIO}"


run_prepare \
    "entity_types" \
    python scripts/prepare/prepare_entity_types.py


# ============================================================
# Finished
# ============================================================

echo
echo "============================================================"

if [[ -n "${DRY_RUN}" ]]; then

    echo "ALL SiMTEB DATASET DRY RUNS COMPLETED SUCCESSFULLY"

else

    echo "ALL SiMTEB DATASETS UPLOADED SUCCESSFULLY"

fi

echo "============================================================"
echo

echo "Logs are available in:"
echo
echo "  logs/prepare/"
echo

if [[ -z "${DRY_RUN}" ]]; then

    echo "Next step:"
    echo
    echo "  grep -R 'revision.*main' -n src/simteb/tasks"
    echo
    echo "Then pin each prepared dataset to the SHA printed in its log."
    echo

fi