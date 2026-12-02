#!/usr/bin/env bash
# CPU aggregation after the full frozen confirmation array.
#SBATCH --job-name=spar-base-ticket-aggregate
#SBATCH --partition=high_performance
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -Eeuo pipefail
root="${SLURM_SUBMIT_DIR:?}"; cd "$root"; source "${SPAR_VENV:-.venv-a100}/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONPATH="$root/code/src:$root:$root/code/scripts/sl/masks:${PYTHONPATH:-}" MPLBACKEND=Agg PYTHONUNBUFFERED=1
python code/scripts/sl/masks/aggregate_base_ticket_confirmation.py
