#!/usr/bin/env bash
# From /path/to/hpc_home/running/PxD_MD_World_v010, submit with
# source /opt/jhinno/unischeduler/etc/profile.unischeduler && jsub -q gpu -gpgpu 1 -n 8 -J pxd_md_300k -o run.out -e run.err < benchmarks/hpc/hyd81_300k.sh
set -eo pipefail
case "$(hostname -s)" in
  node*) ;;
  *) echo "Requires a scheduled compute node" >&2; exit 1 ;;
esac
ROOT=/path/to/hpc_home/running/PxD_MD_World_v010
R=/path/to/hpc_home/running
source "$R/UniversalModel_al_eden_20261120/activate.sh"
cd "$ROOT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT/src:$ROOT/deps/PxD-World/src:$ROOT/deps/PxD-TransJEPA/src:$R/Gemini_xbridge/release_v211check/wheel_test:$R/pxd_v1check.6bgbpd5y/native:$R/eqv3_nep_v1/src_repo/src:$R/eqv3_nep_v1/src_repo:$R/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:$PYTHONPATH"
echo "GPU allocation on $(hostname) at $(date -Is)"
check_env() {
    "$1" -u - <<'PY'
import sys, torch
print(sys.executable, torch.__version__, "cuda available:", torch.cuda.is_available())
assert torch.cuda.is_available()
import fairchem, edengnn
from importlib.util import find_spec
if not find_spec("torch_scatter"): sys.exit("Missing torch_scatter, trying EqV3 environment")
import torch_scatter
from pxd_trans_jepa.oracle import FrozenPxDOracle
print("Dependencies available", fairchem.__path__, edengnn.__path__)
PY
}
PY=/path/to/hpc_home/apps/mlip-gpu-env/bin/python
if ! check_env "$PY"; then
    # The training virtualenv inherits mlip-gpu-env and adds the Fairchem extensions.
    PY="$R/eqv3_nep_v1/venv/bin/python"
    check_env "$PY"
fi
exec "$PY" -u benchmarks/run_hyd81_300k_gpu_bench.py
