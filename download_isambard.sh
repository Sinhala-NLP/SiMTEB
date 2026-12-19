#!/bin/bash
#SBATCH --job-name=simteb-download
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/download_%A_%a.out
#SBATCH --error=logs/download_%A_%a.err


# Run from the project directory, or from the SLURM submission directory.
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

MODELS_FILE="$PWD/mmteb_models_from_leaderboard.txt"
MAX_CONCURRENT=4

if [[ ! -f "$MODELS_FILE" ]]; then
    echo "ERROR: Model list not found: $MODELS_FILE" >&2
    exit 1
fi

# Ignore blank lines and comments, as in the SiMTEB evaluation script.
mapfile -t MODELS < <(awk 'NF && $1 !~ /^#/ {print $1}' "$MODELS_FILE")
NUM_MODELS=${#MODELS[@]}

if (( NUM_MODELS == 0 )); then
    echo "ERROR: No models found in $MODELS_FILE" >&2
    exit 1
fi

# Automatically submit one array task per model when run from a login node.
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    mkdir -p logs logs/download_status
    echo "Submitting $NUM_MODELS models (maximum $MAX_CONCURRENT concurrent jobs)"
    sbatch --array="0-$((NUM_MODELS - 1))%${MAX_CONCURRENT}" "$0"
    exit 0
fi

INDEX=$SLURM_ARRAY_TASK_ID
if (( INDEX < 0 || INDEX >= NUM_MODELS )); then
    echo "ERROR: Invalid array index $INDEX for $NUM_MODELS models" >&2
    exit 1
fi
MODEL=${MODELS[$INDEX]}

: "${SCRATCHDIR:?SCRATCHDIR must be defined on Isambard-AI}"

# Use the same Isambard-AI environment as the Qwen fine-tuning job.
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate "$SCRATCHDIR/conda-envs/llm_exp"

# Share the Hugging Face model cache with the fine-tuning jobs.
export HF_HOME="$SCRATCHDIR/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_TOKEN_PATH="$HF_HOME/token"
export HF_XET_CACHE="$HF_HOME/xet"
export XDG_CACHE_HOME="$SCRATCHDIR/cache"

export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" \
         "$HF_XET_CACHE" "$XDG_CACHE_HOME" logs/download_status

# Use an existing HF_TOKEN if supplied, otherwise the token stored at HF_TOKEN_PATH.
# Public models can be downloaded without authentication; gated models cannot.
if [[ -z "${HF_TOKEN:-}" && -f "$HF_TOKEN_PATH" ]]; then
    export HF_TOKEN="$(tr -d '\r\n' < "$HF_TOKEN_PATH")"
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "WARNING: No Hugging Face token found; gated models may fail." >&2
fi
unset HF_HUB_DISABLE_IMPLICIT_TOKEN || true

if ! command -v hf >/dev/null 2>&1; then
    echo "ERROR: 'hf' CLI is not installed in $CONDA_PREFIX" >&2
    exit 1
fi

STATUS_FILE="logs/download_status/${INDEX}.status"
printf 'RUNNING\nMODEL=%s\n' "$MODEL" > "$STATUS_FILE"

echo "=========================================="
echo "SiMTEB download on Isambard-AI"
echo "Job ID:     ${SLURM_JOB_ID:-unknown}"
echo "Array task: $INDEX / $((NUM_MODELS - 1))"
echo "Node:       $(hostname)"
echo "Model:      $MODEL"
echo "HF_HOME:    $HF_HOME"
echo "Start:      $(date)"
echo "=========================================="

if hf download "$MODEL"; then
    printf 'SUCCESS\nMODEL=%s\n' "$MODEL" > "$STATUS_FILE"
    echo "DOWNLOAD COMPLETE: $MODEL ($(date))"
else
    EXIT_CODE=$?
    printf 'FAILED\nMODEL=%s\nEXIT_CODE=%s\n' "$MODEL" "$EXIT_CODE" > "$STATUS_FILE"
    echo "DOWNLOAD FAILED: $MODEL (exit code $EXIT_CODE)" >&2
    exit "$EXIT_CODE"
fi
