#!/usr/bin/env bash
# Submit independent Phase-A work; B1/B2 remain blocked on scientific review.
set -Eeuo pipefail
cd "$(git rev-parse --show-toplevel)"
mkdir -p logs artifacts/sl/final_mechanistic_v1/submissions

if squeue -h -u "$USER" -o '%j' | grep -q '^spar-final-'; then
  echo "Refusing duplicate submission: active spar-final-* jobs already exist." >&2
  squeue -u "$USER" -o '%.18i %.30j %.10T %.10M %.12l %R'
  exit 2
fi

echo "Current L40S allocation before submission:"
sinfo -N -p high_performance -o '%N %G %t' | grep -E 'NODELIST|viper10' || true
squeue -w viper10 -o '%.18i %.18u %.30j %.10T %.10M %R' || true

preflight=$(sbatch --parsable code/scripts/slurm/sl/sl_final_mechanistic_preflight_l40s.sbatch)
a1=$(sbatch --parsable --dependency="afterok:${preflight}" code/scripts/slurm/sl/sl_final_mechanistic_a1_l40s.sbatch)
a2=$(sbatch --parsable --dependency="afterok:${preflight}" code/scripts/slurm/sl/sl_final_mechanistic_a2_l40s.sbatch)
a3=$(sbatch --parsable --dependency="afterok:${preflight}" code/scripts/slurm/sl/sl_final_mechanistic_a3_pilot_l40s.sbatch)
a4=$(sbatch --parsable code/scripts/slurm/sl/sl_final_mechanistic_a4_l40s.sbatch)
aggregate=$(sbatch --parsable --dependency="afterok:${a1}:${a2}:${a3}:${a4}" code/scripts/slurm/sl/sl_final_mechanistic_aggregate_cpu.sbatch)

stamp=$(date -u +%Y%m%dT%H%M%SZ)
record="artifacts/sl/final_mechanistic_v1/submissions/${stamp}.txt"
{
  printf 'git_commit=%s\n' "$(git rev-parse HEAD)"
  printf 'preflight=%s\na1=%s\na2=%s\na3=%s\na4=%s\naggregate=%s\n' "$preflight" "$a1" "$a2" "$a3" "$a4" "$aggregate"
} | tee "$record"
echo "B1/B2 were not submitted; they remain gated on Phase-A review."
