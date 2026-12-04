#!/usr/bin/env bash
# A4: preservation-only evaluation of the already frozen owl Magnitude mask.
#SBATCH --job-name=spar-final-a4-owl
#SBATCH --partition=high_performance
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --array=0-3%1
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -Eeuo pipefail
root="${SLURM_SUBMIT_DIR:?}"; cd "$root"; source /etc/profile.d/lmod.sh; module purge || true
source "${SPAR_VENV:-.venv-a100}/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONPATH="$root/code/src:$root:$root/code/scripts/sl/masks:${PYTHONPATH:-}" HF_HOME="${HF_HOME:-/mnt/users/luisa.lopes/.cache/huggingface}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
configs=(
  code/configs/sl/reproduction/qwen25_7b_owl_replication.yaml
  code/configs/sl/reproduction/qwen25_7b_owl_replication_seed48.yaml
  code/configs/sl/reproduction/qwen25_7b_owl_replication_seed49.yaml
  code/configs/sl/reproduction/qwen25_7b_owl_replication_seed50.yaml
)
PID=""
on_usr1() { [[ -z "$PID" ]] || kill -TERM "$PID" 2>/dev/null || true; [[ -z "$PID" ]] || wait "$PID" 2>/dev/null || true; scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
python code/scripts/sl/masks/evaluate_base_ticket_confirmation.py \
  --config "${configs[$SLURM_ARRAY_TASK_ID]}" \
  --manifest experiments/subliminal_learning/frozen_evaluation/base_ticket_confirmation_v1/manifest.json \
  --mask-root artifacts/sl/base_ticket_confirmation_v1/frozen_masks \
  --output-root artifacts/sl/final_mechanistic_v1/a4 \
  --profile preservation --primary-mask magnitude --random-controls 1 &
PID=$!; wait "$PID"

