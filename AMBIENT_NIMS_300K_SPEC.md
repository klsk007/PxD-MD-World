# AMBIENT_NIMS_300K_SPEC.md · Ambient-Pressure 300 K Latent Variational MD vs. NIMS VASP PBE Gold Standard (Zero DFT Cost)

## 1. Objective

Benchmark **`pxd_md_world`** on four standard **ambient-pressure semiconductors & oxides** (`wurtzite-GaN`, `wurtzite-AlN`, `wurtzite-SiC`, `rocksalt-MgO`) directly against **NIMS PhononDB VASP PBE ground truth** already staged locally under `data/nims_phonondb/` — **zero new DFT calculations required**.

---

## 2. Local VASP PBE Reference Datasets (Already Staged)

Under `G:\antigravity\MD World Model\data\nims_phonondb\`:
- `wurtzite-GaN.extxyz` + `wurtzite-GaN_phono3py_params.yaml.xz` (72-atom `Ga36N36` supercell, 85 VASP PBE force frames)
- `wurtzite-AlN.extxyz` + `wurtzite-AlN_phono3py_params.yaml.xz` (72-atom `Al36N36` supercell, 85 VASP PBE force frames)
- `wurtzite-SiC.extxyz` + `wurtzite-SiC_phono3py_params.yaml.xz` (72-atom `C36Si36` supercell, 85 VASP PBE force frames)
- `rocksalt-MgO.extxyz` + `rocksalt-MgO_phono3py_params.yaml.xz` (64-atom `Mg32O32` supercell, 85 VASP PBE force frames)

---

## 3. Cluster Safety & Production Model

- **SSH**: `ssh <USER>@<HPC_HOST>`
- **NEVER run GPU/PyTorch/MD on login nodes (`login01`/`login02`).** Always submit via `jsub -q gpu -gpgpu 1 -n 8 ...` (1 job at a time).
- **Remote workdir**: `/path/to/hpc_home/running/PxD_MD_World_ambient/`
- **Remote Python**: `/path/to/hpc_home/apps/mlip-gpu-env/bin/python`
- **Model**: Production `PxD-SCF-Hyd81-SADL.pt` (`best_joint.pt` with universal `OMat24` `EqV3` backbone `omat24_gradient.pt` + `eden-readout.yaml`). Optionally also audit zero-shot VASP PBE force RMSE on `PxD-EPC-MultiSC.pt` if compatible, and report honestly.
- **NEVER modify any file under `upstream/`.**

---

## 4. Benchmark Protocol (4 Ambient-Pressure Crystals at 300 K)

For each of the 4 crystals (`wurtzite-GaN`, `wurtzite-AlN`, `wurtzite-SiC`, `rocksalt-MgO`):

1. **Zero-Shot VASP PBE Force Benchmark (85 NIMS frames)**:
   - Evaluate frozen `PxD-World` on all 85 VASP PBE displaced supercell frames (`data/nims_phonondb/<mat>.extxyz`).
   - Report Force RMSE (meV/Å), Force MAE (meV/Å), and Pearson $r$ against VASP PBE forces.
2. **Exact VASP PBE Harmonic Phonon DOS & Peak Frequencies**:
   - Load `data/nims_phonondb/<mat>_phono3py_params.yaml.xz` (via `phono3py` / `phonopy`) to compute the exact VASP PBE harmonic phonon DOS (both full-BZ mesh and supercell-commensurate $\Gamma$-folded modes matching the 72/64-atom supercell!).
3. **One-Shot Anchoring & 300 K Latent Variational MD (`dt = 1.0 fs`)**:
   - Build one-time anchor at the relaxed equilibrium supercell (`72` or `64` atoms).
   - *Note on supercell anchoring speed*: Use symmetry-reduced or efficient anchor construction if helpful, or standard `hessian_method="fd"` on GPU (with 72 atoms, `1 + 6*72 = 433` GPU calls is fast on GPU, ~1–2 min; for 4 materials keep total GPU wall time modest by using symmetry-aware displacement reduction or primitive-to-supercell / clean GPU batching, or standard FD on GPU — verify exact Hessian symmetry & ASR!).
   - Run **300 K NVE Latent Variational MD (`xl_bomd`, 2000 steps = `2.0 ps`, 0 rollout oracle calls)** starting from a 300 K Maxwell–Boltzmann thermal state, plus a matched **200-step Full Oracle GPU timing & accuracy check** (same initial 300 K state) to measure exact GPU `ms/step`, speedup factor (`×`), position RMSE, force RMSE, and NVE energy drift (`meV/atom`).
4. **300 K VDOS vs. VASP PBE Phonon DOS & Anharmonic Frequency Shift**:
   - Compute 300 K MD VDOS via `compute_vdos(velocities, dt_fs=1.0)`.
   - Directly compare against VASP PBE `phono3py` DOS:
     - Acoustic & optical peak frequencies (THz)
     - 300 K anharmonic frequency shift $\Delta\omega(300\text{ K}) = \omega_{\mathrm{MD}}(300\text{ K}) - \omega_{\mathrm{VASP,harm}}$ (THz / %)
     - VDOS vs. VASP DOS cosine / Pearson overlap (with matched Gaussian broadening).

---

## 5. Deliverables

1. `benchmarks/run_ambient_nims_300k_bench.py` + `benchmarks/hpc/ambient_nims_300k.sh`
2. Synced JSON archive: `benchmarks/ambient_nims_300k_benchmark.json`
3. Synced 300 K `wurtzite-GaN` (72-atom) trajectory & animation:
   - `outputs/gan_ambient_300k_md.extxyz`
   - `scripts/render_ambient_gan_animation.py`
   - `outputs/gan_ambient_300k_md.gif` (1400×800, 20 fps, dark scientific theme showing the 72-atom wurtzite-GaN 300 K supercell vibration, live temperature/energy drift, live electronic multipole shift, and **300 K Latent MD VDOS overlaid directly on VASP PBE Phonon DOS**!)
   - `outputs/gan_ambient_300k_preview.png`
   - `outputs/gan_ambient_300k_interactive.html`
4. Update `README.md` with the `## Ambient-Pressure NIMS VASP PBE Benchmark (300 K)` section and exact measured tables.
5. Local verification: `pytest -q` and `ruff check src tests benchmarks scripts` (0 failures, 0 errors), 0 modified files in `upstream/`, no git commit/push.
