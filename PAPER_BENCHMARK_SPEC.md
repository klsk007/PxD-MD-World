# PAPER_BENCHMARK_SPEC.md · Paper-Grade Ablation, High-T Anharmonicity & Large-Supercell Scaling (Zero New DFT)

## 1. Objective

Address the three critical reviewer questions required for a top-tier computational physics / ML-for-science manuscript on **`pxd_md_world`**, using **zero new DFT calculations** and real **NVIDIA L40 GPU** runs on `hpc-cluster`:

1. **Mass-Weighted VDOS Rigor**: Update `compute_vdos` to support physical mass-weighted VDOS ($g(\omega) \propto \sum_i m_i |\mathbf{v}_i(\omega)|^2$, strictly matching harmonic phonon DOS under classical equipartition) and re-evaluate the 4 ambient NIMS crystals (`GaN`, `AlN`, `SiC`, `MgO`) against VASP PBE `phono3py` DOS.
2. **Beyond-Harmonic High-T Ablation (300 K → 600 K → 900 K)**: Prove quantitatively why `pxd_md_world` is **NOT** merely a harmonic Taylor wrapper, by running a strict 4-way ablation across 300 K, 600 K, and 900 K on `rocksalt-MgO` (64 atoms) and `wurtzite-GaN` (72 atoms):
   - **Baseline 1 — Pure Harmonic FC2 Only** (no live variational SCF, no equivariant residual: static quadratic potential only)
   - **Baseline 2 — Anchored Harmonic + Live Variational SCF (`xl_bomd`)** (zero-training; isolates the contribution of live self-consistent electronic multipoles)
   - **Full `pxd_md_world` — Anchored + Live SCF + `EquivariantAnharmonicResidual`** (trained on strictly zero-leakage independent thermal frames at 300/600/900 K)
   - **Gold Reference — Full `PxD-World` Oracle (`EqV3 + Eden + VariationalSCF`)**
3. **Large-Supercell Scaling (`64 → 216 → 512` atoms), GPU Peak Memory & Break-Even Curve**:
   - Measure real L40 GPU wall-clock `ms/step`, throughput (`atom·steps/s`), and peak allocated VRAM (`torch.cuda.max_memory_allocated()` in MiB) for `rocksalt-MgO` supercells of `64` ($2\times 2\times 2$), `216` ($3\times 3\times 3$), and `512` ($4\times 4\times 4$) atoms comparing Full `PxD-World` Oracle vs `pxd_md_world` (`xl_bomd`, 0 rollout oracle calls). (If Full Oracle hits OOM at 512 atoms, record that cleanly and honestly!)
   - Report symmetry-reduced anchor construction time and compute exact **break-even simulation time (ps)** and **total speedup including anchor setup** from `0.1 ps` to `100 ps`.

---

## 2. Cluster Safety & Engineering Rules (STRICT)

- **SSH**: `ssh <USER>@<HPC_HOST>`
- **NEVER run GPU/PyTorch/MD on login nodes (`login01`/`login02`).** Submit via `source /opt/jhinno/unischeduler/etc/profile.unischeduler && jsub -q gpu -gpgpu 1 -n 8 ...` (1 job at a time).
- **NEVER modify any file under `upstream/`.**
- **Remote workdir**: `/path/to/hpc_home/running/PxD_MD_World_paper/`
- **Remote Python**: `/path/to/hpc_home/apps/mlip-gpu-env/bin/python`
- **Production checkpoint**: `/path/to/hpc_home/running/PxD_EPC/runs/plan_b_scf_20261214/pxd_scf_sadl_fast/best_joint.pt` + `/path/to/hpc_home/running/eqv3_nep_v1/omat24_gradient.pt` + `/path/to/hpc_home/running/PxD_EPC/repo_plan_b_scf_20261214/eden-readout.yaml` (verify SHA-256).

---

## 3. Detailed Experiment Specifications

### 3.1 Mass-Weighted VDOS (`src/pxd_md_world/integrator.py`)
- Add optional `masses: Tensor | np.ndarray | None = None` to `compute_vdos(velocities, dt_fs, remove_mean=False, masses=None)`.
  - When `masses is None`, preserve exact backward compatibility.
  - When `masses` is provided, weight each atom's velocity power spectrum by $m_i$ (i.e. `sum_i m_i * |FFT(v_i)|^2`), which equals the exact classical phonon DOS under equipartition.
- Add unit tests in `tests/test_integrator_conservation.py` verifying mass-weighted VDOS normalization, exact backward compatibility when `masses=None`, and correct weighting on a two-mass diatomic test.
- Re-compute mass-weighted VDOS on the existing 4 ambient NIMS 2 ps trajectories (`outputs/*_ambient_nve.npz`) vs VASP PBE $\Gamma$-folded and full-BZ DOS, and save `outputs/paper_fig1_vdos_4crystals.png`.

### 3.2 High-Temperature 4-Way Anharmonic Ablation (`300 K`, `600 K`, `900 K`)
- Systems: **`rocksalt-MgO` (64 atoms)** and **`wurtzite-GaN` (72 atoms)** (relaxed equilibrium cells from the ambient benchmark).
- **Strict zero-leakage residual training**:
  - Generate 45–60 independent thermal displacement snapshots spanning 300 K, 600 K, and 900 K (distinct RNG seed, e.g. `train_seed=1001`, verified zero geometry overlap with test trajectories).
  - Train `EquivariantAnharmonicResidual` on GPU using oracle energy + force supervision.
- **Evaluation at `T = 300 K, 600 K, 900 K`** (test seed `2026`, `dt = 1.0 fs`):
  - For each temperature, run matched **200-step NVE** trajectories with identical initial 300/600/900 K velocities across all 4 models (`Full Oracle`, `Pure Harmonic FC2`, `Harmonic + Live SCF`, `Full pxd_md_world + Residual`) to measure:
    - Force RMSE / MAE (meV/Å) vs Full Oracle on the exact test frames
    - Energy RMSE (meV/atom) vs Full Oracle
    - NVE total energy drift (meV/atom)
    - Mean live electronic multipole shift $\|\Delta \mathbf{c}^*_{\mathrm{SCF}}(T)\|$ & fluctuation std (demonstrating electronic observables unavailable in pure harmonic / classical potentials)
  - Also run **1000-step (1.0 ps) NVE** with `Pure Harmonic`, `Live SCF`, and `Full pxd_md_world` at 300 K, 600 K, and 900 K to extract the **high-temperature anharmonic optical-phonon peak shift $\Delta\omega(T)$** relative to 300 K / harmonic reference.

### 3.3 Large-Supercell GPU Scaling (`64 → 216 → 512` atoms) & Break-Even Analysis
- Build cubic `rocksalt-MgO` supercells:
  - `2×2×2` conventional cell = **64 atoms**
  - `3×3×3` conventional cell = **216 atoms**
  - `4×4×4` conventional cell = **512 atoms**
- On L40 GPU:
  - Time **symmetry-reduced anchor construction** (wall-clock seconds & exact number of oracle calls — exploiting cubic MgO symmetry, only 2 irreducible displacements are needed regardless of supercell size!).
  - Time 50–100 rollout steps of `pxd_md_world` (`xl_bomd`, 0 rollout oracle calls) and 10–20 steps of Full `PxD-World` Oracle (with `torch.cuda.synchronize()` and `torch.cuda.reset_peak_memory_stats()`).
  - Record `ms/step`, rollout speedup (`×`), peak GPU VRAM (MiB) for both Full Oracle and Latent MD, and exact break-even duration (ps) + setup-inclusive speedup at `1 ps`, `10 ps`, `50 ps`, and `100 ps`.

---

## 4. Deliverables & Verification

1. Code update: `compute_vdos(..., masses=None)` in `src/pxd_md_world/integrator.py` + unit tests.
2. Reproducible benchmark scripts: `benchmarks/run_paper_benchmarks.py` + `benchmarks/hpc/paper_bench.sh` + `scripts/plot_paper_figures.py`.
3. Synced JSON archive: `benchmarks/paper_benchmark_summary.json`.
4. Three publication-quality figures (300+ dpi, crisp typography, honest annotations):
   - `outputs/paper_fig1_vdos_4crystals.png`
   - `outputs/paper_fig2_anharmonic_temp_ablation.png`
   - `outputs/paper_fig3_scaling_breakeven.png`
5. Update `README.md` with a `## Paper-Grade Ablation & Scaling Benchmarks` section containing exact measured numbers from `benchmarks/paper_benchmark_summary.json`.
6. Local verification: `pytest -q` (100% pass, 0 skipped), `ruff check src tests benchmarks scripts` (0 errors), 0 modified files in `upstream/`, no git commit or push.
