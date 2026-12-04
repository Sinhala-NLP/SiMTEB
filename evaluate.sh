#!/bin/bash
#SBATCH -p gpu-medium
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --mem=100G
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=t.ranasinghe@lancaster.ac.uk
#SBATCH --job-name=simteb_top3
#SBATCH --output=logs/simteb_%j.out
#SBATCH --error=logs/simteb_%j.err

set -euo pipefail

source /etc/profile
module add anaconda3/2023.09
module add cuda/12.0

source activate /storage/hpc/37/ranasint/conda_envs/llm_exp

cd /mnt/nfs/homes/ranasint/projects/SiMTEB

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

export HF_HOME=/scratch/hpc/37/ranasint/hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export XDG_CACHE_HOME=/scratch/hpc/37/ranasint/cache

mkdir -p logs
mkdir -p results


MODELS=(
    "microsoft/harrier-oss-v1-27b"
    "tencent/KaLM-Embedding-Gemma3-12B-2511"
    "nvidia/llama-embed-nemotron-8b"
)


for model in "${MODELS[@]}"; do

    echo
    echo "============================================================"
    echo "Evaluating: ${model}"
    echo "Node:       $(hostname)"
    echo "Start:      $(date)"
    echo "============================================================"
    echo

    # Start conservatively for the 27B model.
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

