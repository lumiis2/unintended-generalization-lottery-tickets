#!/usr/bin/env bash
# Full preservation panel for the independent owl-50 confirmation only.
#SBATCH --job-name=spar-owl-base-preserve
#SBATCH --partition=high_performance
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=18:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -Eeuo pipefail
root="${SLURM_SUBMIT_DIR:?}"; cd "$root"; source /etc/profile.d/lmod.sh; module purge || true
source "${SPAR_VENV:-.venv-a100}/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONPATH="$root/code/src:$root:$root/code/scripts/sl/masks:${PYTHONPATH:-}" HF_HOME="${HF_HOME:-/mnt/users/luisa.lopes/.cache/huggingface}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PID=""
on_usr1() {
  [[ -z "$PID" ]] || kill -TERM "$PID" 2>/dev/null || true
  [[ -z "$PID" ]] || wait "$PID" 2>/dev/null || true
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap on_usr1 USR1
python code/scripts/sl/masks/evaluate_base_ticket_confirmation.py \
  --manifest experiments/subliminal_learning/frozen_evaluation/owl_base_ticket_confirmation_v1/manifest.json \
  --mask-root artifacts/sl/owl_base_ticket_confirmation_v1/frozen_masks \
  --output-root artifacts/sl/owl_base_ticket_confirmation_v1/results \
  --profile preservation \
  --primary-mask taylor_owl \
  --random-controls 5 \
  --config code/configs/sl/reproduction/qwen25_7b_owl_replication_seed50.yaml &
PID=$!
wait "$PID"
