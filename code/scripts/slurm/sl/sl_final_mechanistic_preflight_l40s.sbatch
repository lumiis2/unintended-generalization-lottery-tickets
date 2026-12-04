#!/usr/bin/env bash
# Minimal GPU checks for exact effective-LoRA mixing and branch patching.
#SBATCH --job-name=spar-final-preflight
#SBATCH --partition=high_performance
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -Eeuo pipefail
root="${SLURM_SUBMIT_DIR:?}"; cd "$root"; source /etc/profile.d/lmod.sh; module purge || true
source "${SPAR_VENV:-.venv-a100}/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONPATH="$root/code/src:$root:$root/code/scripts/sl/masks:${PYTHONPATH:-}" HF_HOME="${HF_HOME:-/mnt/users/luisa.lopes/.cache/huggingface}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
manifest=experiments/subliminal_learning/final_mechanistic_v1/manifest.json
config=code/configs/sl/reproduction/qwen25_7b_cat_replication.yaml
python code/scripts/sl/final_mechanistic/evaluate_lora_transfer.py --config "$config" --manifest "$manifest" --experiment a1 --preflight-only
python code/scripts/sl/final_mechanistic/evaluate_branch_patching.py --config "$config" --manifest "$manifest" --preflight-only

