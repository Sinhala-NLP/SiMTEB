#!/bin/bash
#SBATCH --job-name=simteb
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --output=logs/simteb_%A_%a.out
#SBATCH --error=logs/simteb_%A_%a.err


# Resolve the project directory, even if launched from elsewhere.
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

MODEL_FILE="mmteb_models_from_leaderboard.txt"
MAX_CONCURRENT=4

if [[ ! -f "$MODEL_FILE" ]]; then
    echo "ERROR: Cannot find $PROJECT_DIR/$MODEL_FILE" >&2
    exit 1
fi

# Read one Hugging Face model ID per line; ignore empty lines and comments.
mapfile -t MODELS < <(awk 'NF && $1 !~ /^#/ {print $1}' "$MODEL_FILE")
NUM_MODELS=${#MODELS[@]}

if (( NUM_MODELS == 0 )); then
    echo "ERROR: No models found in $MODEL_FILE" >&2
    exit 1
fi

# Calling this script directly submits the entire array automatically.
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    mkdir -p logs
    echo "Number of models: $NUM_MODELS"
    echo "Maximum concurrent jobs: $MAX_CONCURRENT"
    echo "Submitting array: 0-$((NUM_MODELS - 1))"
    sbatch --array="0-$((NUM_MODELS - 1))%${MAX_CONCURRENT}" "$PROJECT_DIR/$(basename "${BASH_SOURCE[0]}")"
    exit 0
fi

if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= NUM_MODELS )); then
    echo "ERROR: Invalid array index: $SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"

# Isambard-AI Conda installation (same as the Qwen and download scripts).
: "${SCRATCHDIR:?SCRATCHDIR is not set}"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate "$SCRATCHDIR/conda-envs/llm_exp"

# Repository modules and runtime configuration.
export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Same Hugging Face cache used by download_isambard.sh.
export HF_HOME="$SCRATCHDIR/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_TOKEN_PATH="$HF_HOME/token"
export XDG_CACHE_HOME="$SCRATCHDIR/cache"
export TMPDIR="$SCRATCHDIR/tmp"
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_XET_CACHE" \
         "$XDG_CACHE_HOME" "$TMPDIR" results

# Hugging Face Hub reads the stored token from HF_TOKEN_PATH, if present.
# Public models do not require a token.

echo '=========================================='
echo "Job ID: ${SLURM_JOB_ID}"
echo "Array Task: ${SLURM_ARRAY_TASK_ID}"
echo "Model: $MODEL"
echo "Hostname: $(hostname)"
echo "Start time: $(date)"
echo "Hugging Face cache: $HF_HUB_CACHE"
echo '=========================================='

nvidia-smi

# Rerun only the updated pair-classification task.
python -u evaluate.py \
    --model "$MODEL" \
    --batch-size 8 \
    --task SinhalaHeadlinePrediction \
    --cache-folder "$HF_HUB_CACHE"

echo "Completed: $MODEL"
echo "End time: $(date)"
