#!/bin/bash

#SBATCH -p gpu-medium
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --mem=60G
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=32

#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=t.ranasinghe@lancaster.ac.uk

#SBATCH --job-name=simteb
#SBATCH --output=logs/simteb_%j.out
#SBATCH --error=logs/simteb_%j.err



# ============================================================
# Environment
# ============================================================

source /etc/profile

module add anaconda3/2023.09
module add cuda/12.0

source activate \
    /storage/hpc/37/ranasint/conda_envs/llm_exp


# ============================================================
# Project
# ============================================================

cd "$SLURM_SUBMIT_DIR"

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false


# ============================================================
# Scratch
# ============================================================

export SCRATCH_BASE=/scratch/hpc/37/ranasint


# ============================================================
# Hugging Face cache
# ============================================================

export HF_HOME="${SCRATCH_BASE}/hf_cache"

export HF_HUB_CACHE="${HF_HOME}/hub"

export HF_DATASETS_CACHE="${HF_HOME}/datasets"

export HF_XET_CACHE="${HF_HOME}/xet"

export HF_TOKEN_PATH="${HF_HOME}/token"

export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_DISABLE_TELEMETRY=1


# ============================================================
# General cache
# ============================================================

export XDG_CACHE_HOME="${SCRATCH_BASE}/cache"


# ============================================================
# PyTorch / Triton cache
# ============================================================

export TORCHINDUCTOR_CACHE_DIR="${SCRATCH_BASE}/torchinductor_cache"

export TRITON_CACHE_DIR="${SCRATCH_BASE}/triton_cache"

export TRITON_HOME="${SCRATCH_BASE}/triton_home"

export CUDA_CACHE_PATH="${SCRATCH_BASE}/cuda_cache"


# ============================================================
# Temporary files
# ============================================================

export TMPDIR="${SCRATCH_BASE}/tmp/${SLURM_JOB_ID}"

export TMP="${TMPDIR}"

export TEMP="${TMPDIR}"


# ============================================================
# SiMTEB results
#
# Results are stored in the project, NOT scratch.
# ============================================================

export SIMTEB_RESULTS="$SLURM_SUBMIT_DIR/results"


# ============================================================
# Create cache directories
# ============================================================

mkdir -p \
    logs \
    "$HF_HOME" \
    "$HF_HUB_CACHE" \
    "$HF_DATASETS_CACHE" \
    "$HF_XET_CACHE" \
    "$XDG_CACHE_HOME" \
    "$TORCHINDUCTOR_CACHE_DIR" \
    "$TRITON_CACHE_DIR" \
    "$TRITON_HOME" \
    "$CUDA_CACHE_PATH" \
    "$TMPDIR"


# ============================================================
# Start results from scratch
# ============================================================

echo
echo "============================================================"
echo "Removing previous SiMTEB results"
echo "============================================================"
echo "$SIMTEB_RESULTS"
echo

rm -rf "$SIMTEB_RESULTS"

mkdir -p "$SIMTEB_RESULTS"


# ============================================================
# Hugging Face authentication
# ============================================================

if [[ -f "$HF_TOKEN_PATH" ]]; then

    export HF_TOKEN="$(
        cat "$HF_TOKEN_PATH"
    )"

else

    echo
    echo "ERROR: Hugging Face token not found."
    echo
    echo "Expected:"
    echo "  $HF_TOKEN_PATH"
    echo

    exit 1

fi

unset HF_HUB_DISABLE_IMPLICIT_TOKEN || true


# ============================================================
# Environment information
# ============================================================

echo
echo "============================================================"
echo "SiMTEB evaluation environment"
echo "============================================================"
echo "Node:                    $(hostname)"
echo "Working directory:       $(pwd)"
echo "Results:                 $SIMTEB_RESULTS"
echo "HF_HOME:                 $HF_HOME"
echo "HF datasets:             $HF_DATASETS_CACHE"
echo "TorchInductor cache:     $TORCHINDUCTOR_CACHE_DIR"
echo "Triton cache:            $TRITON_CACHE_DIR"
echo "TMPDIR:                  $TMPDIR"
echo "Python:                  $(which python)"
echo "Python version:          $(python --version)"
echo "============================================================"
echo

nvidia-smi


# ============================================================
# Verify Hugging Face authentication
# ============================================================

python - <<'PY'
from huggingface_hub import whoami

info = whoami()

print(
    "Hugging Face login:",
    info["name"],
)
PY


# ============================================================
# Models
# ============================================================

MODELS=(
    "codefuse-ai/F2LLM-v2-14B"
    "Qwen/Qwen3-Embedding-4B"
)


# ============================================================
# Run SiMTEB
# ============================================================

for model in "${MODELS[@]}"
do

    echo
    echo "============================================================"
    echo "Evaluating: ${model}"
    echo "Start:      $(date)"
    echo "============================================================"
    echo


    if [[ "${model}" == "codefuse-ai/F2LLM-v2-14B" ]]; then

        BATCH_SIZE=4

    else

        BATCH_SIZE=8

    fi


    echo "Batch size: ${BATCH_SIZE}"
    echo


    python -u evaluate.py \
        --model "${model}" \
        --batch-size "${BATCH_SIZE}" \
        --cache-folder "${SIMTEB_RESULTS}"


    echo
    echo "============================================================"
    echo "Completed: ${model}"
    echo "End:       $(date)"
    echo "============================================================"
    echo

done


echo
echo "============================================================"
echo "ALL SiMTEB EVALUATIONS COMPLETED"
echo "Results:"
echo "$SIMTEB_RESULTS"
echo "============================================================"