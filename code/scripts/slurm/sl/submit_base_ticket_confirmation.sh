#!/usr/bin/env bash
# Backward-compatible entrypoint. The combined submitter reuses completed
# shared-candidate diagnostics and runs the owl-specific confirmation without
# duplicating the seed-50 replication.
set -Eeuo pipefail
exec bash code/scripts/slurm/sl/submit_all_base_ticket_confirmations.sh "$@"
