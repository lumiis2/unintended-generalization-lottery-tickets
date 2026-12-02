#!/usr/bin/env bash
# Resume the shared candidate confirmation and run the owl-specific candidate
# confirmation from one seed-50 replication.  The two frozen-mask jobs finish
# before the new replication starts, so neither candidate can be changed after
# seeing the confirmation seed.
set -Eeuo pipefail
mkdir -p logs

generic_freeze=$(sbatch --parsable \
  code/scripts/slurm/sl/sl_base_ticket_freeze_masks_cpu.sbatch)
owl_freeze=$(sbatch --parsable \
  code/scripts/slurm/sl/sl_owl_base_ticket_freeze_masks_cpu.sbatch)
seed50=$(sbatch --parsable \
  --dependency="afterok:${generic_freeze}:${owl_freeze}" \
  code/scripts/slurm/sl/sl_seed50_replication_a100.sbatch)

# The six discovery-transfer runs completed successfully in job 24586. Reuse
# them only if every run-level completion marker is still present; otherwise
# the resumable evaluator fills whichever runs/conditions are missing.
generic_runs=(
  qwen25_7b_cat_cloud_replication
  qwen25_7b_cat_cloud_replication_seed48
  qwen25_7b_cat_cloud_replication_seed49
  qwen25_7b_owl_cloud_replication
  qwen25_7b_owl_cloud_replication_seed48
  qwen25_7b_owl_cloud_replication_seed49
)
generic_existing_complete=1
for run in "${generic_runs[@]}"; do
  marker="artifacts/sl/base_ticket_confirmation_v1/results/causal/${run}/run_manifest.json"
  if [[ ! -f "$marker" ]]; then
    generic_existing_complete=0
    break
  fi
done

generic_existing="reused-complete-artifacts"
generic_existing_dependency=""
if (( generic_existing_complete == 0 )); then
  generic_existing=$(sbatch --parsable --array=0-5%2 \
    --dependency="afterok:${generic_freeze}" \
    code/scripts/slurm/sl/sl_base_ticket_confirmation_l40s.sbatch)
  generic_existing_dependency=":${generic_existing}"
fi

generic_seed50=$(sbatch --parsable --array=6-7%2 \
  --dependency="afterok:${generic_freeze}:${seed50}" \
  code/scripts/slurm/sl/sl_base_ticket_confirmation_l40s.sbatch)
generic_preservation=$(sbatch --parsable \
  --dependency="afterok:${generic_freeze}:${seed50}" \
  code/scripts/slurm/sl/sl_base_ticket_preservation_l40s.sbatch)
generic_aggregate=$(sbatch --parsable \
  --dependency="afterok:${generic_seed50}:${generic_preservation}${generic_existing_dependency}" \
  code/scripts/slurm/sl/sl_base_ticket_confirmation_aggregate.sbatch)

owl_diagnostic=$(sbatch --parsable --array=0-2%2 \
  --dependency="afterok:${owl_freeze}" \
  code/scripts/slurm/sl/sl_owl_base_ticket_confirmation_l40s.sbatch)
owl_confirmation=$(sbatch --parsable --array=3 \
  --dependency="afterok:${owl_freeze}:${seed50}" \
  code/scripts/slurm/sl/sl_owl_base_ticket_confirmation_l40s.sbatch)
owl_preservation=$(sbatch --parsable \
  --dependency="afterok:${owl_freeze}:${seed50}" \
  code/scripts/slurm/sl/sl_owl_base_ticket_preservation_l40s.sbatch)
owl_aggregate=$(sbatch --parsable \
  --dependency="afterok:${owl_diagnostic}:${owl_confirmation}:${owl_preservation}" \
  code/scripts/slurm/sl/sl_owl_base_ticket_aggregate.sbatch)

printf '%s\n' \
  "generic_freeze=${generic_freeze}" \
  "owl_freeze=${owl_freeze}" \
  "seed50_replication=${seed50}" \
  "generic_existing=${generic_existing}" \
  "generic_seed50=${generic_seed50}" \
  "generic_preservation=${generic_preservation}" \
  "generic_aggregate=${generic_aggregate}" \
  "owl_discovery_diagnostic=${owl_diagnostic}" \
  "owl50_confirmation=${owl_confirmation}" \
  "owl50_preservation=${owl_preservation}" \
  "owl_aggregate=${owl_aggregate}"
