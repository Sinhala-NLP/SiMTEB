#!/bin/bash
#SBATCH --job-name=simteb
#SBATCH -p gpu-medium
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --mem=60G
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/simteb_%A_%a.out
#SBATCH --error=logs/simteb_%A_%a.err

MODEL_FILE="models_open_weight.txt"
MAX_CONCURRENT=4

# Read models, ignoring blank lines and comments
mapfile -t MODELS < <(
    awk 'NF && $1 !~ /^#/ {print $1}' "$MODEL_FILE"
)

NUM_MODELS=${#MODELS[@]}

if [[ "$NUM_MODELS" -eq 0 ]]; then
    echo "ERROR: No models found in $MODEL_FILE"
    exit 1
fi

# Automatically submit array job when called directly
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

# Activate environment
source /etc/profile
module add anaconda3/2023.09
module add cuda/12.0
source activate /storage/hpc/37/ranasint/conda_envs/llm_exp

# Environment variables
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

# Cache directories
export HF_HOME=/scratch/hpc/37/ranasint/mteb_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TMPDIR="$HF_HOME/tmp"

mkdir -p "$HF_HUB_CACHE"
mkdir -p "$HF_DATASETS_CACHE"
mkdir -p "$TMPDIR"
mkdir -p results

# Validate array index
if [[ "$SLURM_ARRAY_TASK_ID" -ge "$NUM_MODELS" ]]; then
    echo "ERROR: Invalid array index"
    exit 1
fi

# Select model for the current array task
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Array Task: $SLURM_ARRAY_TASK_ID"
echo "Model: $MODEL"
echo "Hostname: $(hostname)"
echo "Start time: $(date)"
echo "=========================================="

nvidia-smi

# Evaluate model
python -u evaluate.py \
    --model "$MODEL" \
    --batch-size 8 \
    --task SinhalaHeadlinePrediction \
    --cache-folder "$HF_HUB_CACHE"

echo "Completed: $MODEL"
echo "End time: $(date)"