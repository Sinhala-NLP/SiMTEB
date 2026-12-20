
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

set -euo pipefail

# Use the actual project directory inside SLURM jobs.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}"
fi

MODEL_FILE="mmteb_models_from_leaderboard.txt"
MAX_CONCURRENT=4

if [[ ! -f "$MODEL_FILE" ]]; then
    echo "ERROR: Cannot find $PWD/$MODEL_FILE" >&2
    exit 1
fi

# Read models, ignoring blank lines and comments.
mapfile -t MODELS < <(
    awk 'NF && $1 !~ /^#/ {print $1}' "$MODEL_FILE"
)

NUM_MODELS=${#MODELS[@]}

if (( NUM_MODELS == 0 )); then
    echo "ERROR: No models found in $MODEL_FILE" >&2
    exit 1
fi

# Automatically submit the entire array when called directly.
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then

    mkdir -p logs

    echo "Number of models: $NUM_MODELS"
    echo "Maximum concurrent jobs: $MAX_CONCURRENT"
    echo "Submitting array: 0-$((NUM_MODELS - 1))"

    sbatch \
        --array="0-$((NUM_MODELS - 1))%${MAX_CONCURRENT}" \
        "$0"

    exit 0
fi

# Validate array index.
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= NUM_MODELS )); then
    echo "ERROR: Invalid array index: $SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi

MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"

# ==========================================
# Isambard-AI Conda environment
# ==========================================

: "${SCRATCHDIR:?SCRATCHDIR is not set}"

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate "$SCRATCHDIR/conda-envs/llm_exp"

# ==========================================
# Runtime configuration
# ==========================================

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

# ==========================================
# Hugging Face cache
# ==========================================

export HF_HOME="$SCRATCHDIR/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_TOKEN_PATH="$HF_HOME/token"

export XDG_CACHE_HOME="$SCRATCHDIR/cache"
export TMPDIR="$SCRATCHDIR/tmp"

mkdir -p \
    "$HF_HUB_CACHE" \
    "$HF_DATASETS_CACHE" \
    "$HF_XET_CACHE" \
    "$XDG_CACHE_HOME" \
    "$TMPDIR" \
    results

# ==========================================
# Job information
# ==========================================

echo "=========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Array Task: ${SLURM_ARRAY_TASK_ID}"
echo "Model: $MODEL"
echo "Project directory: $PWD"
echo "Hostname: $(hostname)"
echo "Start time: $(date)"
echo "Hugging Face cache: $HF_HUB_CACHE"
echo "=========================================="

nvidia-smi

# ==========================================
# Evaluate SinhalaHeadlinePrediction only
# ==========================================

python -u evaluate.py \
    --model "$MODEL" \
    --batch-size 8 \
    --task SinhalaHeadlinePrediction \
    --cache-folder "$HF_HUB_CACHE"

echo "Completed: $MODEL"
echo "End time: $(date)"
