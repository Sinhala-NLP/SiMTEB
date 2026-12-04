#!/bin/bash
#SBATCH --job-name=simteb-download
#SBATCH --partition=serial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/download_%A_%a.out
#SBATCH --error=logs/download_%A_%a.err
#SBATCH --mail-type=FAIL

set -euo pipefail

source /etc/profile
module add anaconda3/2023.09

source activate /storage/hpc/37/ranasint/conda_envs/llm_exp

cd "$SLURM_SUBMIT_DIR"

mkdir -p logs
mkdir -p logs/download_status


# ============================================================
# Hugging Face cache
# ============================================================

export HF_HOME=/scratch/hpc/37/ranasint/hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_TOKEN_PATH="${HF_HOME}/token"
export HF_XET_CACHE="${HF_HOME}/xet"

export XDG_CACHE_HOME=/scratch/hpc/37/ranasint/cache

# Fast Xet downloads
export HF_XET_HIGH_PERFORMANCE=1

export HF_HUB_DISABLE_TELEMETRY=1

mkdir -p \
    "$HF_HOME" \
    "$HF_HUB_CACHE" \
    "$HF_DATASETS_CACHE" \
    "$HF_XET_CACHE" \
    "$XDG_CACHE_HOME"


# ============================================================
# Hugging Face authentication
# ============================================================

if [[ -f "$HF_TOKEN_PATH" ]]; then
    export HF_TOKEN="$(cat "$HF_TOKEN_PATH")"
else
    echo "ERROR: Hugging Face token not found at:"
    echo "$HF_TOKEN_PATH"
    exit 1
fi

unset HF_HUB_DISABLE_IMPLICIT_TOKEN || true


# ============================================================
# Get ONE model for this array task
# ============================================================

MODELS_FILE="$SLURM_SUBMIT_DIR/models_open_weight.txt"

if [[ ! -f "$MODELS_FILE" ]]; then
    echo "ERROR: $MODELS_FILE not found."
    exit 1
fi

MODEL=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MODELS_FILE")

if [[ -z "$MODEL" ]]; then
    echo "ERROR: No model for array index ${SLURM_ARRAY_TASK_ID}"
    exit 1
fi


echo
echo "============================================================"
echo "SiMTEB model download"
echo "============================================================"
echo "SLURM job:   ${SLURM_JOB_ID}"
echo "Array job:   ${SLURM_ARRAY_JOB_ID}"
echo "Array task:  ${SLURM_ARRAY_TASK_ID}"
echo "Node:        $(hostname)"
echo "Model:       ${MODEL}"
echo "Started:     $(date)"
echo "============================================================"
echo


# ============================================================
# Download this model only
# ============================================================

if hf download "$MODEL"; then

    echo "SUCCESS" > \
        "logs/download_status/${SLURM_ARRAY_TASK_ID}.status"

    echo "MODEL=${MODEL}" >> \
        "logs/download_status/${SLURM_ARRAY_TASK_ID}.status"

    echo
    echo "============================================================"
    echo "DOWNLOAD COMPLETE"
    echo "Model: ${MODEL}"
    echo "End:   $(date)"
    echo "============================================================"

else

    EXIT_CODE=$?

    echo "FAILED" > \
        "logs/download_status/${SLURM_ARRAY_TASK_ID}.status"

    echo "MODEL=${MODEL}" >> \
        "logs/download_status/${SLURM_ARRAY_TASK_ID}.status"

    echo "EXIT_CODE=${EXIT_CODE}" >> \
        "logs/download_status/${SLURM_ARRAY_TASK_ID}.status"

    exit "$EXIT_CODE"

fi