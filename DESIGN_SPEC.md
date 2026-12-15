# DESIGN_SPEC.md · `pxd_md_world` (`v0.1.0`)

## Zero-Reimport Anchored Latent Variational MD Engine on Frozen `PxD-World`

### 1. Mission & Scope

Build a clean, production-grade Python package **`pxd_md_world` (`v0.1.0`)** in `G:\antigravity\MD World Model` that performs **zero-reimport, energy-conserving latent variational molecular dynamics** on top of the frozen upstream `PxD-World` (`upstream/PxD-World/src`) and reusable `PxD-TransJEPA` (`upstream/PxD-TransJEPA/src`) modules.

**Strict non-modification boundary:**
- **DO NOT** modify any file inside `upstream/`. Treat `upstream/PxD-World` and `upstream/PxD-TransJEPA` as read-only upstream dependencies.

---

### 2. Core Physics & Mathematical Formulation

Conventional MD with `PxD-World` rebuilds periodic neighbor lists and executes the full dual-parity backbone (`EqV3` or `StandaloneDualParityBackbone`) + `ScreenedFlowBridge` at every `0.5 fs` timestep.

`pxd_md_world` eliminates per-step structure re-import and per-step backbone calls while **strictly preserving conservative forces, symplectic time-reversibility, momentum conservation, and exact per-step 3D Cartesian coordinate output** $\mathbf{R}_t = \boldsymbol{\tau} + \mathbf{u}_t$:

#### 2.1 One-Shot Reference Anchoring (`anchor.py`)
Given a periodic crystal (`ase.Atoms`) with reference positions $\boldsymbol{\tau} \in \mathbb{R}^{N \times 3}$, lattice cell $C \in \mathbb{R}^{3 \times 3}$, atomic numbers $Z \in \mathbb{Z}^N$, and atomic masses $M \in \mathbb{R}_+^N$:
1. Call `FrozenPxDOracle.extract_state(...)` **once** at $\boldsymbol{\tau}$ to obtain the exact reference `ElectroAtomicState` and fixed periodic neighbor topology `(edge_index, cell_shifts)` within `oracle.cutoff`.
2. Cache the frozen deep electronic anchor features:
   - `h_1_ref`, `s_1_ref`, `screening_ref` (`phi`, `field_cart`, `k_tf`), `coeff_ref`, `delta_coeff_ref`
   - Reference energy $E_{\mathrm{oracle}}(\boldsymbol{\tau})$ and forces $\mathbf{F}_{\mathrm{oracle}}(\boldsymbol{\tau})$.

#### 2.2 Live Geometry-Aware Anchored Variational SCF (`latent_functional.py`)
For any displacement $\mathbf{u} \in \mathbb{R}^{N \times 3}$ (so $\mathbf{R}(\mathbf{u}) = \boldsymbol{\tau} + \mathbf{u}$), **without calling the backbone or rebuilding neighbor lists**:
1. Compute live periodic edge vectors $\mathbf{r}_{ij}(\mathbf{u}) = (\boldsymbol{\tau}_j + \mathbf{u}_j) - (\boldsymbol{\tau}_i + \mathbf{u}_i) + \mathbf{S}_{ij} C$ and cyclic `e3nn` vectors `vec_cyclic = r_ij[:, [1, 2, 0]]`.
2. Re-evaluate the lightweight `VariationalMultipoleSCF.functional(...)` using the cached `(h_1_ref, s_1_ref, screening_ref)` and the live `(vec_cyclic, pos=R(u), cell=C)` to produce a live `SCFFunctional` $f(\mathbf{u})$.
   - Note: `pos_def` enters the reciprocal-space structure factors $\cos(\mathbf{G}\cdot \mathbf{R})$, $\sin(\mathbf{G}\cdot \mathbf{R})$ and `vec_cyclic` enters the $C^2$ cutoff envelope, RBFs, bond multipole couplings $\kappa$, spherical harmonics $Y_{\ell m}(\hat{\mathbf{r}}_{ij})$, and edge drive terms.
3. Implement **warm-started variational SCF solver** `solve_variational_scf_warm(f, config, x_init=None)`:
   - Same exact preconditioned Polak–Ribière+ nonlinear CG with exact Armijo energy-difference line search as `pxd_epc.variational_scf.solve_variational_scf`, but initialized at `x = x_init.clone()` (when provided) instead of zero.
   - Must converge to the identical stationary point $\nabla_{\mathbf{x}} \mathcal{E}_{\mathrm{SCF}}(\mathbf{u}, \mathbf{x}^*) = \mathbf{0}$ (RMS residual $\le \text{tol}$) in fewer iterations (typically 1–2 steps during MD).
   - **Exact Hellmann–Feynman force**: Because $\nabla_{\mathbf{x}} \mathcal{E}_{\mathrm{SCF}}(\mathbf{u}, \mathbf{x}^*) = \mathbf{0}$ at the stationary point, detaching $\mathbf{x}^*(\mathbf{u})$ and differentiating `f.energy(x_star.detach())` with respect to $\mathbf{u}$ gives the **exact** total derivative $\frac{\mathrm{d}}{\mathrm{d}\mathbf{u}}\mathcal{E}_{\mathrm{SCF}}(\mathbf{u}, \mathbf{x}^*(\mathbf{u}))$ with zero Sternheimer PCG overhead!
   - Also support an optional **Extended-Lagrangian Latent BOMD (`xl_bomd`)** mode where an auxiliary electronic multipole state $\tilde{\mathbf{x}}_t$ evolves via time-reversible Verlet:
     $$\tilde{\mathbf{x}}_{t+1} = 2\tilde{\mathbf{x}}_t - \tilde{\mathbf{x}}_{t-1} + \omega_{\mathrm{XL}}^2 (\mathbf{x}_t^* - \tilde{\mathbf{x}}_t) + \sum_{k=0}^{K} c_k \tilde{\mathbf{x}}_{t-k}$$
     (default $K=0$, $\omega_{\mathrm{XL}}^2 \in (0, 2)$, optional Niklasson dissipative stencil `dissipative_order` $\in \{0, 3, 5\}$) and seeds the warm-start SCF solver at step $t+1$.

#### 2.3 Exact Anchored Nuclear Backbone Surrogate (`anchor.py` & `residual.py`)
Define the residual potential between the full frozen `PxDWorldModel` and the live anchored SCF functional:
$$\Delta E_{\mathrm{res}}(\mathbf{u}) = E_{\mathrm{oracle}}(\boldsymbol{\tau} + \mathbf{u}) - \mathcal{E}_{\mathrm{SCF}}^{\mathrm{anc}}(\mathbf{u}, \mathbf{x}^*(\mathbf{u}))$$
Support two clean, composable surrogate levels:
1. **`harmonic_taylor` (Zero-Training Exact Reference Expansion, Default)**:
   - At anchor time, extract the exact residual energy $E_{\mathrm{res}}(\mathbf{0})$, residual force $\mathbf{F}_{\mathrm{res}}(\mathbf{0}) = \mathbf{F}_{\mathrm{oracle}}(\boldsymbol{\tau}) - \mathbf{F}_{\mathrm{SCF}}^{\mathrm{anc}}(\mathbf{0})$, and exact residual Hessian $\Phi_{\mathrm{res}} \in \mathbb{R}^{3N \times 3N}$ via central finite differences of $\mathbf{F}_{\mathrm{res}}$ (or exact autograd Jacobian when fast/small, configurable via `hessian_method="fd" | "autograd"`).
   - Enforce exact symmetry $\Phi_{\mathrm{res}} \leftarrow \frac{1}{2}(\Phi_{\mathrm{res}} + \Phi_{\mathrm{res}}^\top)$ and exact **Acoustic Sum Rule (ASR)** translational invariance so that global rigid translations produce strictly zero force and zero energy change ($\sum_J \Phi_{\mathrm{res}, IJ} = \mathbf{0}$, $\sum_I \mathbf{F}_{\mathrm{res}, I} = \mathbf{0}$).
   - Total anchored latent potential energy:
     $$\mathcal{E}_{\mathrm{lat}}(\mathbf{u}, \mathbf{x}^*) = \mathcal{E}_{\mathrm{SCF}}^{\mathrm{anc}}(\mathbf{u}, \mathbf{x}^*) + E_{\mathrm{res}}(\mathbf{0}) - \mathbf{F}_{\mathrm{res}}(\mathbf{0})\cdot \mathbf{u} + \frac{1}{2}\mathbf{u}^\top \Phi_{\mathrm{res}} \mathbf{u}$$
   - **Guaranteed physics**: At $\mathbf{u}=\mathbf{0}$, energy, forces, and the entire harmonic dynamical matrix (phonon spectrum) match the full `PxDWorldModel` to numerical precision, while retaining full nonlinear self-consistent multipole & reciprocal-space screened electrostatics from $\mathcal{E}_{\mathrm{SCF}}^{\mathrm{anc}}$!
2. **`equivariant_residual` (Trainable $O(3)$-Equivariant Anharmonic Residual Head, `residual.py`)**:
   - Adapted from `pxd_trans_jepa.intent_operator`’s Clebsch–Gordan coupling architecture.
   - Takes `(u, h_1_ref, s_1_ref, delta_coeff, edge_index, edge_vec_live)` and predicts an $O(3)$-invariant, translation-invariant scalar anharmonic energy correction $\Delta \mathcal{E}_\theta(\mathbf{u}, \boldsymbol{\delta})$ whose negative gradient $-\nabla_{\mathbf{u}} \Delta \mathcal{E}_\theta$ adds strictly conservative anharmonic forces.
   - Zero-initialized final readout layer so at initialization $\Delta \mathcal{E}_\theta \equiv 0$ (exact continuity with `harmonic_taylor`).
   - Provide a clean `train_residual(...)` helper that fits $\Delta \mathcal{E}_\theta$ on finite-amplitude oracle frames (energy + force loss) while keeping `PxDWorldModel` frozen.

#### 2.4 Symplectic Integrators, Thermostat & Adaptive Re-Anchoring (`integrator.py`)
Implement a self-contained PyTorch MD engine `LatentVariationalMD` (no per-step ASE overhead):
1. **Units**: Strict ASE physical unit consistency:
   - Length: Å, Energy: eV, Mass: amu, Time: fs (`FS_TO_ASE_TIME` / `EV_PER_AMU_A2_TO_A_PER_FS2 = 0.009648533212331001`, `KB_EV_PER_K = 8.617333262e-5`). Verify unit conversions against ASE `units.fs` and `units.kB` in tests!
2. **Integrators**:
   - `ensemble="nve"`: Time-reversible **Velocity Verlet** with optional initial COM zero-momentum removal (using `mass_weighted_com_project` from `pxd_trans_jepa.alignment`).
   - `ensemble="nvt"`: **BAOAB Langevin** thermostat with target temperature `temperature_K`, friction `friction_inv_fs`, and deterministic `torch.Generator` seeding.
3. **Adaptive Re-Anchoring Safety Fuse**:
   - Monitor $\max_I \|\mathbf{u}_I(t)\|$ at every step.
   - If `reanchor_radius > 0` and $\max_I \|\mathbf{u}_I(t)\| > \text{reanchor\_radius}$, transparently call `anchor_builder.build(...)` at the current coordinates $\mathbf{R}_t$, reset $\boldsymbol{\tau} \leftarrow \mathbf{R}_t, \mathbf{u}_t \leftarrow \mathbf{0}$, preserve velocities $\mathbf{v}_t$, and increment `n_reanchors`.
   - When `reanchor_radius` is `None` or not exceeded during solid-state thermal vibration, `n_reanchors == 0` (zero backbone calls for the entire trajectory).
4. **Streaming Output & Trajectory Diagnostics (`LatentMDResult`)**:
   - Directly outputs per-step Cartesian coordinates `positions` `(T+1, N, 3)`, velocities `velocities` `(T+1, N, 3)`, `potential_energies_eV`, `kinetic_energies_eV`, `total_energies_eV`, `temperatures_K`, `scf_iters`, `multipole_norms`, `n_oracle_calls`, `n_reanchors`, `wall_time_ms`, and `ms_per_step`.
   - Helper `to_ase_trajectory()` and `save_extxyz(path)` for seamless visualization/post-processing.
   - Built-in vibrational density of states (VDOS) calculator via velocity autocorrelation function (VACF) FFT (`compute_vdos(velocities, dt_fs)`).

---

### 3. Repository Layout & Deliverables

Create the following files in `G:\antigravity\MD World Model`:
1. `pyproject.toml` (package `pxd-md-world`, version `0.1.0`, entry point `pxd-md-bench = "pxd_md_world.cli:main"`)
2. `README.md` (clear overview, equations, installation, Python API & CLI quickstart, and **real measured benchmark tables** from `benchmarks/latent_md_benchmark.json`)
3. `src/pxd_md_world/`:
   - `__init__.py`
   - `units.py` (exact physical constants consistent with ASE)
   - `latent_functional.py` (`AnchoredSCFFunctional`, `solve_variational_scf_warm`, `XLBOMDState`)
   - `anchor.py` (`LatentMDAnchor`, `build_latent_anchor`, exact ASR-projected residual Hessian)
   - `residual.py` (`EquivariantAnharmonicResidual`, `train_anharmonic_residual`)
   - `integrator.py` (`LatentMDConfig`, `LatentMDResult`, `LatentVariationalMD`, `compute_vdos`, `run_reference_oracle_md`)
   - `cli.py` (`pxd-md-bench` CLI)
4. `tests/`:
   - `conftest.py` (auto-adds `upstream/PxD-World/src`, `upstream/PxD-TransJEPA/src`, and `src` to `sys.path`)
   - `test_anchor_and_warm_scf.py`
   - `test_integrator_conservation.py`
   - `test_equivariant_residual.py`
5. `benchmarks/run_latent_md_bench.py`:
   - Reproducible benchmark on periodic `H3S` (8-atom $Im\bar{3}m$ conventional cell) and `MgB2` (6-atom $1\times 1\times 2$ or $2\times 1\times 1$ cell) using `FrozenPxDOracle.standalone(seed=42, dtype=torch.float64)` (plus optional `--checkpoint` CLI flag for production `PxD-SCF-Hyd81-SADL.pt`).
   - Compares **Full Step-by-Step Oracle MD** vs **Anchored Latent Variational MD (`warm_scf` and `xl_bomd`)** on:
     - Total oracle force calls (`1` anchor + Hessian vs `N_steps` oracle calls)
     - Per-step wall-clock speed (`ms/step`) and rollout speedup factor
     - NVE total energy drift (`meV/atom`) over 500–1000 steps
     - VDOS (VACF power spectrum) Pearson correlation & peak frequency match vs full oracle MD
     - Average warm-start SCF iterations per step
   - Saves JSON report to `benchmarks/latent_md_benchmark.json`.

---

### 4. Verification Requirements

- Python interpreter: `C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`
- `PYTHONPATH`: `G:\antigravity\MD World Model\upstream\PxD-World\src;G:\antigravity\MD World Model\upstream\PxD-TransJEPA\src;G:\antigravity\MD World Model\src`
- Run `pytest -q` and ensure **100% pass, 0 skipped, 0 warnings from broken physics**.
- Run `benchmarks/run_latent_md_bench.py` and verify `benchmarks/latent_md_benchmark.json` has finite, physically sound, honestly reported metrics.
- Run `ruff check src tests benchmarks` (if ruff is installed) with zero errors.
- Do NOT commit or push to git.
