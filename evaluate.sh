#!/bin/bash
#SBATCH -p gpu-medium
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --mem=60G
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=t.ranasinghe@lancaster.ac.uk
#SBATCH --job-name=simteb_top3
#SBATCH --output=logs/simteb_%j.out
#SBATCH --error=logs/simteb_%j.err



source /etc/profile
module add anaconda3/2023.09
module add cuda/12.0

source activate /storage/hpc/37/ranasint/conda_envs/llm_exp


# ============================================================
# SiMTEB / Python
# ============================================================

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"


# ============================================================
# Hugging Face cache + authentication
# ============================================================

export HF_HOME=/scratch/hpc/37/ranasint/hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_TOKEN_PATH="${HF_HOME}/token"

export XDG_CACHE_HOME=/scratch/hpc/37/ranasint/cache

mkdir -p "${HF_HOME}"
mkdir -p "${HF_HUB_CACHE}"
mkdir -p "${HF_DATASETS_CACHE}"
mkdir -p "${XDG_CACHE_HOME}"

# Load Hugging Face token saved in scratch.
if [[ -f "${HF_TOKEN_PATH}" ]]; then
    export HF_TOKEN="$(cat "${HF_TOKEN_PATH}")"
else
    echo "ERROR: Hugging Face token not found."
    echo "Expected token file:"
    echo "  ${HF_TOKEN_PATH}"
    echo
    echo "Before submitting this job, run:"
    echo
    echo "  export HF_HOME=/scratch/hpc/37/ranasint/hf_cache"
    echo "  export HF_TOKEN_PATH=\${HF_HOME}/token"
    echo "  hf auth login"
    echo
    exit 1
fi

# Make sure Hugging Face is allowed to use the token automatically.
unset HF_HUB_DISABLE_IMPLICIT_TOKEN || true


# ============================================================
# Verify environment
# ============================================================

echo
echo "============================================================"
echo "SiMTEB evaluation environment"
echo "============================================================"
echo "Node:              $(hostname)"
echo "Working directory: $(pwd)"
echo "HF_HOME:           ${HF_HOME}"
echo "Python:            $(which python)"
echo "Python version:    $(python --version)"
echo "============================================================"
echo


# Verify Hugging Face authentication without exposing the token.
python - <<'PY'
from huggingface_hub import whoami

info = whoami()
print("Hugging Face login:", info["name"])
PY


# ============================================================
# Output directories
# ============================================================

mkdir -p logs
mkdir -p results


# ============================================================
# Models
# ============================================================

MODELS=(
    "microsoft/harrier-oss-v1-27b"
    "tencent/KaLM-Embedding-Gemma3-12B-2511"
    "nvidia/llama-embed-nemotron-8b"
)


# ============================================================
# Run SiMTEB
# ============================================================

for model in "${MODELS[@]}"; do

    echo
    echo "============================================================"
    echo "Evaluating: ${model}"
    echo "Node:       $(hostname)"
    echo "Start:      $(date)"
    echo "============================================================"
    echo

    if [[ "${model}" == "microsoft/harrier-oss-v1-27b" ]]; then
        BATCH_SIZE=4
    else
        BATCH_SIZE=8
    fi

    echo "Batch size: ${BATCH_SIZE}"
    echo

    python evaluate.py \
        --model "${model}" \
        --batch-size "${BATCH_SIZE}" \
        --cache-folder /scratch/hpc/37/ranasint/mteb_cache

    echo
    echo "============================================================"
    echo "Completed: ${model}"
    echo "End:       $(date)"
    echo "============================================================"
    echo

done


echo
echo "============================================================"
echo "ALL THREE SiMTEB MODEL EVALUATIONS COMPLETED"
echo "============================================================"
echo