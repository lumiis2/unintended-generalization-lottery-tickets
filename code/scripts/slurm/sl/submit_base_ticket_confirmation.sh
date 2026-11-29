#!/usr/bin/env bash
# Freeze supports first, wait for the two genuinely new seed-50 replications,
# then evaluate the candidate on held-out data. This script never re-runs
# scoring and never inspects confirmation outcomes before the masks are frozen.
set -Eeuo pipefail
mkdir -p logs
freeze=$(sbatch --parsable code/scripts/slurm/sl/sl_base_ticket_freeze_masks_cpu.sbatch)
# Freeze coordinates before any new confirmation replication is generated or
# evaluated. This makes the temporal ordering auditable in Slurm itself.
seed50=$(sbatch --parsable --dependency="afterok:${freeze}" code/scripts/slurm/sl/sl_seed50_replication_a100.sbatch)
# Existing runs can start as soon as masks are frozen, in parallel with the
# genuinely new seed-50 replications.  The seed-50 causal and preservation
# arrays wait for both training and mask freezing.
causal_existing=$(sbatch --parsable --array=0-5%2 --dependency="afterok:${freeze}" code/scripts/slurm/sl/sl_base_ticket_confirmation_l40s.sbatch)
causal_seed50=$(sbatch --parsable --array=6-7%2 --dependency="afterok:${seed50}:${freeze}" code/scripts/slurm/sl/sl_base_ticket_confirmation_l40s.sbatch)
preservation=$(sbatch --parsable --dependency="afterok:${seed50}:${freeze}" code/scripts/slurm/sl/sl_base_ticket_preservation_l40s.sbatch)
aggregate=$(sbatch --parsable --dependency="afterok:${causal_existing}:${causal_seed50}:${preservation}" code/scripts/slurm/sl/sl_base_ticket_confirmation_aggregate.sbatch)
printf 'seed50_replication=%s\nfreeze_masks=%s\ncausal_existing=%s\ncausal_seed50=%s\npreservation_seed50=%s\nbase_ticket_aggregate=%s\n' \
  "$seed50" "$freeze" "$causal_existing" "$causal_seed50" "$preservation" "$aggregate"
