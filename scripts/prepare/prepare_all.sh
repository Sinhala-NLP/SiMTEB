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
#   MISINFO_XLSX=/path/to/Corpus.xlsx
#
#   QE_HTER_SOURCE_DIR=/path/to/mlqe-pe
#
#   SALANGABHAVA_MIN_SINHALA_RATIO=1.00
#
# If MISINFO_XLSX is not set, prepare_misinformation.py will use
# its own DEFAULT_SOURCE.
# ============================================================


PROJECT_ROOT="$(
    cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd
)"

cd "${PROJECT_ROOT}"


# ============================================================
# Arguments
# ============================================================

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


# ============================================================
# Optional local inputs / configuration
# ============================================================

# Leave empty by default.
#
# If empty:
#   prepare_misinformation.py uses its DEFAULT_SOURCE.
#
# If supplied:
#   MISINFO_XLSX=/path/to/Corpus.xlsx
#
MISINFO_XLSX="${MISINFO_XLSX:-}"


# MLQE-PE source directory for HTER preparation.
QE_HTER_SOURCE_DIR="${
    QE_HTER_SOURCE_DIR:-data/raw/mlqe-pe
}"


# Keep only native Sinhala-script SalAngaBhava examples by default.
SALANGABHAVA_MIN_SINHALA_RATIO="${
    SALANGABHAVA_MIN_SINHALA_RATIO:-1.00
}"


# ============================================================
# Environment
# ============================================================

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"


# ------------------------------------------------------------
# Hugging Face authentication
# ------------------------------------------------------------
#
# If a token exists in the normal location, expose it explicitly.
# This avoids HF_HOME/token-path mismatches on HPC systems.
#

if [[ -z "${HF_TOKEN:-}" ]]; then

    if [[ -f "${HOME}/.cache/huggingface/token" ]]; then

        export HF_TOKEN="$(
            cat "${HOME}/.cache/huggingface/token"
        )"

    fi

fi


# Make sure implicit token use is not disabled.
unset HF_HUB_DISABLE_IMPLICIT_TOKEN || true


# ------------------------------------------------------------
# Logs
# ------------------------------------------------------------

mkdir -p logs/prepare


# ============================================================
# Helper
# ============================================================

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
    echo
}


# ============================================================
# Header
# ============================================================

echo
echo "============================================================"
echo "SiMTEB dataset preparation"
echo "============================================================"
echo

if [[ -n "${DRY_RUN}" ]]; then
    echo "Mode: DRY RUN"
else
    echo "Mode: UPLOAD"
fi

echo
echo "Project root:"
echo "  ${PROJECT_ROOT}"

echo

if [[ -n "${MISINFO_XLSX}" ]]; then

    echo "Misinformation source:"
    echo "  ${MISINFO_XLSX}"

else

    echo "Misinformation source:"
    echo "  prepare_misinformation.py DEFAULT_SOURCE"

fi

echo
echo "QE HTER source directory:"
echo "  ${QE_HTER_SOURCE_DIR}"

echo
echo "SalAngaBhava minimum Sinhala ratio:"
echo "  ${SALANGABHAVA_MIN_SINHALA_RATIO}"

echo


# ============================================================
# 1. Classification
# ============================================================

# SOLD:
# Already prepared/pinned.
#
# SinhalaNewsClassification:
# Uses source task directly.
#
# SIB200Classification:
# Uses MTEB task directly.


if [[ -n "${MISINFO_XLSX}" ]]; then

    run_prepare \
        "misinformation" \
        python scripts/prepare/prepare_misinformation.py \
            --input "${MISINFO_XLSX}"

else

    run_prepare \
        "misinformation" \
        python scripts/prepare/prepare_misinformation.py

fi


# ============================================================
# 2. Clustering
# ============================================================

# SIB200ClusteringS2S:
# Uses MTEB task directly.


run_prepare \
    "nsina_clustering" \
    python scripts/prepare/prepare_nsina_clustering.py


# ============================================================
# 3. Pair Classification
# ============================================================

# SinhalaHeadlinePrediction:
# Already prepared/pinned.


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
# 6. Bitext Mining
#
# Each of these preparation scripts produces BOTH directions.
# ============================================================


# ------------------------------------------------------------
# FLORES
#
# English -> Sinhala
# Sinhala -> English
# ------------------------------------------------------------

run_prepare \
    "flores_bitext" \
    python scripts/prepare/prepare_flores_bitext.py


# ------------------------------------------------------------
# TamSiPara
#
# Sinhala -> Tamil
# Tamil -> Sinhala
# ------------------------------------------------------------

run_prepare \
    "tamsipara" \
    python scripts/prepare/prepare_tamsipara.py


# ------------------------------------------------------------
# Pali-Sinhala
#
# Pali -> Sinhala
# Sinhala -> Pali
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# M2DS
#
# Produces:
#   Retrieval
#   Reranking
# ------------------------------------------------------------

run_prepare \
    "m2ds" \
    python scripts/prepare/prepare_m2ds.py


# ------------------------------------------------------------
# SiTSE
#
# Produces:
#   Retrieval
#   Reranking
# ------------------------------------------------------------

run_prepare \
    "sitse" \
    python scripts/prepare/prepare_sitse.py


# ============================================================
# 8. Multilabel Classification
# ============================================================

run_prepare \
    "salangabhava" \
    python scripts/prepare/prepare_salangabhava.py \
        --min-sinhala-ratio \
        "${SALANGABHAVA_MIN_SINHALA_RATIO}"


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

    echo "Preparation logs containing Hugging Face revisions:"
    echo

    grep -RH \
        -E '^(Repository|Revision):' \
        logs/prepare/*.log \
        || true

    echo
    echo "Task definitions still using an unpinned revision:"
    echo

    grep -Rni \
        -E 'revision.*main|DATASET_REVISION.*main' \
        src/simteb/tasks \
        || true

    echo
    echo "Send me the logs in logs/prepare/ and I can update"
    echo "all task definitions with the final Hugging Face SHAs."
    echo

fi