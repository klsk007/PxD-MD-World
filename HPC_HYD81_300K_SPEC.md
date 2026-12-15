# HPC_HYD81_300K_SPEC.md · Production `PxD-SCF-Hyd81-SADL.pt` 300 K GPU MD Benchmark & Animation

## 1. Objective

Run real **300 K physical molecular dynamics** on the `hpc-cluster` GPU cluster using the production frozen **`PxD-SCF-Hyd81-SADL.pt`** (`EqV3` + `EdenGNN` + `VariationalMultipoleSCF`) weights, compare **Full Reference Oracle MD** against **Anchored Latent Variational MD** (both zero-training `harmonic_taylor` and trained `EquivariantAnharmonicResidual`), sync all reproducible results back to `G:\antigravity\MD World Model`, and render a publication-quality 300 K real-physics trajectory animation.

---

## 2. Cluster Safety & Environment (STRICT)

- **SSH**: `ssh <USER>@<HPC_HOST>`
- **NEVER run PyTorch/GPU inference, training, or MD on login nodes (`login01`/`login02`).**
- Always submit compute jobs via:
  ```bash
  source /opt/jhinno/unischeduler/etc/profile.unischeduler
  jsub -q gpu -gpgpu 1 -n 8 -J pxd_md_300k -o run.out -e run.err <script.sh>
  ```
- Keep concurrent jobs to **1** at a time.
- **Remote workdir**: `/path/to/hpc_home/running/PxD_MD_World_v010/`
- **Remote Python env**: `/path/to/hpc_home/apps/mlip-gpu-env/bin/python` (verify `torch.cuda.is_available()`, `fairchem`, `edengnn` inside the `jsub` job; fallback to checking other envs if needed).
- **Production checkpoints on `hpc-cluster`**:
  - `PxD-SCF-Hyd81-SADL.pt`: `/path/to/hpc_home/running/PxD_EPC/runs/plan_b_scf_20261214/pxd_scf_sadl_fast/best_joint.pt` (verify SHA-256 matches local `upstream/PxD-World/checkpoints/PxD-SCF-Hyd81-SADL.pt`)
  - `eqv3_checkpoint`: `/path/to/hpc_home/running/eqv3_nep_v1/omat24_gradient.pt`
  - `eden_yaml_path`: `/path/to/hpc_home/running/PxD_EPC/repo_plan_b_scf_20261214/eden-readout.yaml`
- **NEVER modify any file under `upstream/`.**

---

## 3. Physical Experiment Design (Real 300 K Megabar H₃S)

### 3.1 Equilibrium High-Pressure Structure
- Construct the 8-atom cubic $Im\bar{3}m$ **H₃S** conventional cell at megabar pressure (~175–200 GPa, e.g. $a \approx 3.00\text{–}3.08\ \text{Å}$, matching the Hyd81 training pressure regime; verify pressure via `compute_stress=True`).
- Relax atomic positions at fixed cell using ASE `LBFGS` on the frozen production `PxD-SCF-Hyd81-SADL.pt` oracle until `fmax < 1e-3 eV/Å`. Verify the equilibrium cell has positive-definite optical/acoustic phonon modes (all non-translational Hessian eigenvalues $> 0$).

### 3.2 Benchmark A: 300 K NVE Accuracy & Speed Comparison (1000 steps = 500 fs, `dt = 0.5 fs`)
Initialize a genuine **300 K Maxwell–Boltzmann** velocity distribution (seed 2026, COM momentum removed). All methods start from the **exact same relaxed coordinates and 300 K velocities**:
1. **Full Reference Oracle MD** (`run_reference_oracle_md`, 1001 full GPU `EqV3 + Eden + VariationalSCF` force calls).
2. **Anchored Latent Variational MD — Zero-Training (`harmonic_taylor` + `xl_bomd`)**:
   - One-time anchor built at the relaxed structure (`hessian_method="fd"`, `fd_step=0.001` in FP32, or `0.0005` — verify FD gradient & Hessian stability in FP32!).
   - 1000-step NVE rollout with **0 oracle calls**.
3. **Anchored Latent Variational MD + `EquivariantAnharmonicResidual` (`xl_bomd`)**:
   - **Strict zero-leakage training frames**: Generate 40–60 independent 300 K thermal displacement snapshots (e.g. from short independent seeded NVT / normal-mode thermal sampling, NOT from the test NVE trajectory!) and label them with the frozen oracle.
   - Train `EquivariantAnharmonicResidual` on GPU (energy + force loss) and evaluate on the **unseen** 1000-step 300 K NVE test trajectory with **0 rollout oracle calls**.
   - Measure direct improvement over `harmonic_taylor` in:
     - Force RMSE & MAE on test frames (meV/Å)
     - Energy RMSE (meV/atom) and NVE total energy drift (meV/atom)
     - VDOS (300 K full thermal phonon spectrum!) Pearson correlation & peak frequency match vs Full Oracle MD
     - Position RMSE (Å) and maximum H displacement (Å)
     - Per-step GPU wall-clock speed (`ms/step`) and rollout speedup factor (`×`) vs Full Oracle MD.

### 3.3 Benchmark B: 300 K Long-Horizon NVT Production Trajectory (4000 steps = 2.0 ps, `dt = 0.5 fs`)
Run a 4000-step (`2.0 ps`) **300 K BAOAB Langevin NVT** simulation with the best latent model (`EquivariantAnharmonicResidual` + `xl_bomd`, `reanchor_radius=0.35` or monitored displacement) to demonstrate:
- Stable 300 K temperature control (mean temperature & std),
- Physical H–S bond length distribution and H atom mean-square displacement (MSD) in megabar H₃S,
- Live electronic multipole shift fluctuations $\|\Delta \mathbf{c}^*_{\mathrm{SCF}}(t)\|$,
- Total GPU wall-clock time and `0` (or counted) re-anchors.

*(Optional bonus if GPU time permits: also test a `2×2×2` 64-atom H₃S supercell or 14-atom `CaH₆` 185 GPa cell for 200–500 steps to report GPU scaling.)*

---

## 4. Deliverables & Verification

1. **Reproducible HPC benchmark script**: `benchmarks/run_hyd81_300k_gpu_bench.py` (and remote `jsub` wrapper script under `benchmarks/hpc/`).
2. **Synced quantitative archive**: `benchmarks/hyd81_300k_gpu_benchmark.json` (recording GPU name, checkpoint SHA-256, pressure in GPa, relaxation `fmax`, anchor setup time, and every metric for Full Oracle, `harmonic_taylor`, `equivariant_residual`, and 2.0 ps NVT).
3. **Synced 300 K trajectory & animation**:
   - `outputs/h3s_hyd81_300k_md.extxyz` (real 300 K NVE/NVT trajectory)
   - `scripts/render_hyd81_300k_animation.py`
   - `outputs/h3s_hyd81_300k_md.gif` (1400×800, 20 fps, looping — showing real 300 K H₃S thermal lattice vibration at `1×` or mild `2×` visual scale clearly labeled, live 300 K temperature / energy drift / electronic multipole shift / full thermal VDOS comparison vs Full Oracle, and real GPU speedup badge!)
   - `outputs/h3s_hyd81_300k_preview.png` (high-res static snapshot)
   - `outputs/h3s_hyd81_300k_interactive.html` (offline interactive 3D browser viewer)
4. **Update `README.md`**: Add a `## Production Hyd81 GPU Benchmark (300 K)` section with the exact measured numbers from `benchmarks/hyd81_300k_gpu_benchmark.json`, honest FP32 / training-frame provenance, and zero fabricated claims.
5. **Local verification**:
   - Run `pytest -q` and `ruff check src tests benchmarks scripts` locally (100% pass, 0 skipped).
   - Verify `upstream/` has 0 modified files.
   - Do NOT commit or push to git.
