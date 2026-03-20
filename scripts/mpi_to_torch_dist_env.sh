#!/usr/bin/env bash
# Map common MPI launchers (Open MPI / MPICH / Intel MPI) to PyTorch distributed
# env vars expected by FastVideo (see fastvideo.distributed.parallel_state).
#
# Usage: do not source this file; it is invoked as the mpirun executable:
#   mpirun -np 8 ... bash /path/to/mpi_to_torch_dist_env.sh python ...
#
# Requires: MASTER_ADDR and MASTER_PORT set in the environment (or defaults below).

set -euo pipefail

if [[ -n "${OMPI_COMM_WORLD_RANK:-}" ]]; then
  export RANK="${OMPI_COMM_WORLD_RANK}"
  export WORLD_SIZE="${OMPI_COMM_WORLD_SIZE}"
  export LOCAL_RANK="${OMPI_COMM_WORLD_LOCAL_RANK}"
elif [[ -n "${PMIX_RANK:-}" && -n "${PMIX_SIZE:-}" ]]; then
  # PMIx (some launchers); local rank may be MPI_LOCALRANKID
  export RANK="${PMIX_RANK}"
  export WORLD_SIZE="${PMIX_SIZE}"
  export LOCAL_RANK="${MPI_LOCALRANKID:-${PMIX_LOCAL_RANK:-0}}"
elif [[ -n "${SLURM_PROCID:-}" && -n "${SLURM_STEP_NUM_TASKS:-}" ]]; then
  # srun / SLURM step (not used when you choose mpirun, but harmless to support)
  export RANK="${SLURM_PROCID}"
  export WORLD_SIZE="${SLURM_STEP_NUM_TASKS}"
  export LOCAL_RANK="${SLURM_LOCALID:-0}"
elif [[ -n "${PMI_RANK:-}" ]]; then
  export RANK="${PMI_RANK}"
  export WORLD_SIZE="${PMI_SIZE}"
  export LOCAL_RANK="${MPI_LOCALRANKID:-${PMI_RANK}}"
else
  echo "mpi_to_torch_dist_env: could not find OMPI_COMM_WORLD_* or PMIX_* or PMI_* rank variables." >&2
  echo "Set RANK, WORLD_SIZE, LOCAL_RANK yourself, or use Open MPI / MPICH / Intel MPI." >&2
  exit 1
fi

export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"

# Per-rank Triton cache (same idea as upstream FastVideo slurm scripts)
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache_${RANK}}"

exec "$@"
