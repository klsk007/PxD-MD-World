#!/usr/bin/env bash
# From /path/to/hpc_home/running/PxD_MD_World_ambient
# source /opt/jhinno/unischeduler/etc/profile.unischeduler && jsub -q gpu -gpgpu 1 -n 8 -J nims300 -o ambient.out -e ambient.err < benchmarks/hpc/ambient_nims_300k.sh
set -eo pipefail
case "$(hostname -s)" in
  node*) ;;
  *) echo "Requires a scheduled GPU node" >&2; exit 1 ;;
esac
R=/path/to/hpc_home/running
ROOT="$R/PxD_MD_World_ambient"
source "$R/UniversalModel_al_eden_20261120/activate.sh"
cd "$ROOT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Add the Fairchem training dependencies torch_scatter + e3nn to mlip-gpu-env.
export PYTHONPATH="$ROOT/src:$ROOT/deps/PxD-World/src:$ROOT/deps/PxD-TransJEPA/src:$R/Gemini_xbridge/release_v211check/wheel_test:$R/pxd_v1check.6bgbpd5y/native:$R/eqv3_nep_v1/src_repo/src:$R/eqv3_nep_v1/src_repo:$R/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:$R/eqv3_nep_v1/venv/lib/python3.10/site-packages:$PYTHONPATH"
echo "Job ${JH_JOBID:-${LSB_JOBID:-unknown}}"; echo "GPU allocation on $(hostname) at $(date -Is)"
nvidia-smi --query-gpu=name,memory.free --format=csv; exec /path/to/hpc_home/apps/mlip-gpu-env/bin/python -u benchmarks/run_ambient_nims_300k_bench.py
