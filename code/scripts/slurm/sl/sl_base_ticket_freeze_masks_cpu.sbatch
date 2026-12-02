#!/usr/bin/env bash
# Freeze candidate and matched random coordinates before confirmation outcomes.
#SBATCH --job-name=spar-base-ticket-freeze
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
export PYTHONNOUSERSITE=1 PYTHONPATH="$root/code/src:$root:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
python code/scripts/sl/masks/build_base_ticket_confirmation_masks.py --density 0.01 --random-controls 10
