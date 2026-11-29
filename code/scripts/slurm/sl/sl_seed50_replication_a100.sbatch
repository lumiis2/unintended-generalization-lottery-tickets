#!/usr/bin/env bash
# Train/evaluate the two new held-out confirmation replications.
#SBATCH --job-name=spar-sl-seed50
#SBATCH --partition=high_performance
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=0-1%2
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -Eeuo pipefail
root="${SLURM_SUBMIT_DIR:?}"; cd "$root"
source /etc/profile.d/lmod.sh; module purge || true
source "${SPAR_VENV:-.venv-a100}/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONPATH="$root/code/src:$root:${PYTHONPATH:-}" HF_HOME="${HF_HOME:-/mnt/users/luisa.lopes/.cache/huggingface}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export REQUIRE_TRANSMISSION_GATE=0
configs=(code/configs/sl/reproduction/qwen25_7b_cat_replication_seed50.yaml code/configs/sl/reproduction/qwen25_7b_owl_replication_seed50.yaml)
PID=""
on_usr1() { [[ -z "$PID" ]] || kill -TERM "$PID" 2>/dev/null || true; [[ -z "$PID" ]] || wait "$PID" 2>/dev/null || true; scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
set +e
bash code/scripts/sl/pipeline/run_replication.sh "${configs[$SLURM_ARRAY_TASK_ID]}" &
PID=$!
wait "$PID"
status=$?
set -e
if (( status == 0 )); then exit 0; fi
if (( ${SLURM_RESTART_COUNT:-0} < ${MAX_REQUEUES:-2} )); then scontrol requeue "$SLURM_JOB_ID"; exit 0; fi
exit "$status"
