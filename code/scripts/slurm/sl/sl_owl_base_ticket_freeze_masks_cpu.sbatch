#!/usr/bin/env bash
# Freeze the owl-specific layers-0-2 candidate before owl-50 is evaluated.
#SBATCH --job-name=spar-owl-base-freeze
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
root="${SLURM_SUBMIT_DIR:?}"; cd "$root"
source "${SPAR_VENV:-.venv-a100}/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONPATH="$root/code/src:$root:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
python code/scripts/sl/masks/build_base_ticket_confirmation_masks.py \
  --output-root artifacts/sl/owl_base_ticket_confirmation_v1/frozen_masks \
  --layers 0 1 2 \
  --projections gate_proj up_proj down_proj \
  --density 0.001 \
  --random-controls 10 \
  --random-seed-base 2026112900
