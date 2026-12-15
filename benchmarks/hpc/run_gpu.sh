#!/usr/bin/env bash
set -eo pipefail
case "$(hostname -s)" in
  node*) ;;
  *) echo "Requires a scheduled compute node" >&2; exit 1 ;;
esac
cd /path/to/hpc_home/running/PxD_MD_World_v010_superfluid
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
echo "Started $(hostname) $(date -Is)"
exec /path/to/hpc_home/apps/mlip-gpu-env/bin/python -u benchmarks/run_superfluid_he4_cslwm_bench.py
