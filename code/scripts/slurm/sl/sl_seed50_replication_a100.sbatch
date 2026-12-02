#!/usr/bin/env bash
# Train/evaluate the two new held-out confirmation replications.
#SBATCH --job-name=spar-sl-seed50
#SBATCH --partition=high_performance
#SBATCH --qos=low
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
python - <<'PY'
import importlib.util

# The cluster Python was built without _lzma.  Transformers works here as long
# as the optional Hugging Face `datasets` package is absent; if a later project
# install reintroduces it, Trainer fails during import.  Fail before loading a
# model or occupying an A100 for data generation.
if importlib.util.find_spec("datasets") is not None:
    try:
        import lzma  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Invalid SPAR environment: `datasets` is installed but this Python "
            "has no `_lzma`. Run `.venv-a100/bin/python -m pip uninstall -y "
            "datasets` once, then resubmit."
        ) from exc

from transformers import Trainer  # noqa: F401
import torch

assert torch.cuda.is_available(), "CUDA is unavailable in the seed-50 job"
assert torch.cuda.get_device_properties(0).total_memory >= 70 * 2**30
print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
PY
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
