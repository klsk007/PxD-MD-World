#!/usr/bin/env bash
# Submit from the staged working directory with the command in README.md.
set -eo pipefail
[[ $(hostname -s) == node* && -n "${JH_JOBID:-${LSB_JOBID:-}}" ]] || exit 1
ROOT=$PWD
R=/path/to/hpc_home/running
source "$R/UniversalModel_al_eden_20261120/activate.sh"
cd "$ROOT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export BASELINE="$R/PxD_MD_World_v010"
export PYTHONPATH="$BASELINE/deps/PxD-World/src:$BASELINE/deps/PxD-TransJEPA/src:$R/Gemini_xbridge/release_v211check/wheel_test:$R/pxd_v1check.6bgbpd5y/native:$R/eqv3_nep_v1/src_repo/src:$R/eqv3_nep_v1/src_repo:$R/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:$PYTHONPATH"
PY="$R/eqv3_nep_v1/venv/bin/python"
echo "GPU allocation on $(hostname) at $(date -Is)"
PYTHONPATH="$BASELINE/src:$PYTHONPATH" "$PY" -u benchmarks/v020_baseline.py
PYTHONPATH="$ROOT/src:$PYTHONPATH" "$PY" -u benchmarks/run_v020_h3s_upgrade.py
