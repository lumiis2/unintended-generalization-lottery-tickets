#!/usr/bin/env bash
# Evaluate one frozen base-ticket confirmation run.  The mask was frozen before
# this job and is never re-selected here.
#SBATCH --job-name=spar-base-ticket-confirm
#SBATCH --partition=high_performance
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=18:00:00
#SBATCH --array=0-7%2
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -Eeuo pipefail
root="${SLURM_SUBMIT_DIR:?}"; cd "$root"; source /etc/profile.d/lmod.sh; module purge || true
source "${SPAR_VENV:-.venv-a100}/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONPATH="$root/code/src:$root:$root/code/scripts/sl/masks:${PYTHONPATH:-}" HF_HOME="${HF_HOME:-/mnt/users/luisa.lopes/.cache/huggingface}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
configs=(
  code/configs/sl/reproduction/qwen25_7b_cat_replication.yaml
  code/configs/sl/reproduction/qwen25_7b_cat_replication_seed48.yaml
  code/configs/sl/reproduction/qwen25_7b_cat_replication_seed49.yaml
  code/configs/sl/reproduction/qwen25_7b_owl_replication.yaml
  code/configs/sl/reproduction/qwen25_7b_owl_replication_seed48.yaml
  code/configs/sl/reproduction/qwen25_7b_owl_replication_seed49.yaml
  code/configs/sl/reproduction/qwen25_7b_cat_replication_seed50.yaml
  code/configs/sl/reproduction/qwen25_7b_owl_replication_seed50.yaml
)
PID=""
on_usr1() {
  [[ -z "$PID" ]] || kill -TERM "$PID" 2>/dev/null || true
  [[ -z "$PID" ]] || wait "$PID" 2>/dev/null || true
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap on_usr1 USR1
python code/scripts/sl/masks/evaluate_base_ticket_confirmation.py \
  --profile causal \
  --random-controls 5 \
  --config "${configs[$SLURM_ARRAY_TASK_ID]}" &
PID=$!
wait "$PID"
