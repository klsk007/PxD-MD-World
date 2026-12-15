# EPC_MDEF_TTM_SPEC.md · Non-Adiabatic Electronic Friction (MDEF) & Two-Temperature MD (TTM-MD) for `pxd_md_world`

## 1. Objective

Extend `pxd_md_world` (in `G:\antigravity\MD World Model`) to support **electron-phonon coupled non-adiabatic molecular dynamics** via:
1. **MDEF (Molecular Dynamics with Electronic Friction)**: Anisotropic / mode- or atom-resolved electronic friction tensor $\boldsymbol{\Lambda} \in \mathbb{R}^{3N \times 3N}$ (or per-atom $3 \times 3$ / isotropic $\gamma_I$) coupled to the nuclear BAOAB Langevin integrator at electronic temperature $T_e$.
2. **TTM-MD (Two-Temperature Model MD)**: Self-consistent energy exchange between the electronic subsystem at temperature $T_e(t)$ (with electronic heat capacity $C_e(T_e)$, optional laser/optical pulse source $S_{\mathrm{laser}}(t)$) and the nuclear lattice evolving on the anchored `LatentMDAnchor` potential, strictly conserving total energy $E_{\mathrm{tot}} = E_{\mathrm{ion}} + E_{\mathrm{el}} - \int_0^t S_{\mathrm{laser}}(t')\,\mathrm{d}t'$ when no external bath is attached.

**Strict non-modification boundary:**
- **DO NOT** modify any file inside `upstream/` (`upstream/PxD-World` and `upstream/PxD-TransJEPA` are read-only).
- Keep all existing `pxd_md_world` public APIs, tests, and benchmarks 100% backward-compatible.

---

## 2. Physics & Upstream Integration

### 2.1 Electronic Friction Tensor $\boldsymbol{\Lambda}$ (Head-Gordon & Tully / Allen–Dynes–EPW Formalism)

In a metal or hydride near the Fermi level $E_F$, nuclear motion $\dot{\mathbf{R}}$ excites electron-hole pairs with friction tensor (in mass-weighted or Cartesian coordinates):
$$\Lambda_{I\alpha, J\beta} = \pi \hbar \sum_{n,m,\mathbf{k}} g^{I\alpha}_{mn}(\mathbf{k}) \left(g^{J\beta}_{mn}(\mathbf{k})\right)^* \delta(\varepsilon_{n\mathbf{k}} - E_F)\delta(\varepsilon_{m\mathbf{k}} - E_F)$$
(and its mass-weighted relaxation rate matrix $\Gamma = M^{-1/2} \Lambda M^{-1/2}$ in $\text{fs}^{-1}$).

Support **three clean, composable friction providers** in a new module `src/pxd_md_world/epc_friction.py`:
1. **`WannierEPCFriction` (from upstream `pxd_epc.wannier_epw`)**:
   - When an upstream model/checkpoint provides `wannier_head` (e.g., `PxD-ERC-Wannier-Hyd81.pt` or a standalone model with `EquivariantWannierHead`), inspect and reuse upstream `pxd_epc.wannier_epw` utilities (such as Bloch Hamiltonian / displacement response / Fermi level solver) to build the exact symmetric positive-semidefinite $3N \times 3N$ electronic friction matrix $\boldsymbol{\Lambda}$ (and mass-weighted $\boldsymbol{\Gamma}$ in $\text{fs}^{-1}$) at the anchor geometry $\boldsymbol{\tau}$, enforcing:
     - Exact symmetry: $\Lambda = \Lambda^\top$
     - Positive semidefiniteness (PSD): clip numerical negative eigenvalues to $0$
     - Acoustic Sum Rule (ASR) / translational invariance: project onto the translation-free subspace so rigid center-of-mass motion experiences **strictly zero** electronic friction ($\sum_J \Lambda_{IJ} = \mathbf{0}$).
   - Also compute and store the Fermi-level density of states $N(E_F)$ (states / eV / cell) and effective Sommerfeld coefficient $\gamma_e = \frac{\pi^2}{3} k_B^2 N(E_F)$ (eV / K$^2$ per cell) for TTM-MD.
2. **`ModeProjectedEPCFriction` / `EmpiricalEPCFriction` (direct EPC / Allen–Dynes / analytical input)**:
   - Construct $\boldsymbol{\Lambda}$ from:
     - Per-atom isotropic friction rates $\gamma_I$ ($\text{fs}^{-1}$) or per-atom $3 \times 3$ tensors, or
     - Normal-mode phonon linewidths $\gamma_\nu = 2\pi \lambda_\nu \omega_\nu^2 N(E_F)$ / mode-resolved $\lambda_\nu$ projected onto the anchor's dynamical matrix eigenvectors (automatically satisfying symmetry, PSD, and ASR), or
     - Scalar electron-phonon coupling constant $G_{\mathrm{ep}}$ ($\text{W}/(\text{m}^3\cdot\text{K})$ or $\text{eV}/(\text{fs}\cdot\text{K})$) + $N(E_F)$ (using the standard relation $\bar{\gamma} = G_{\mathrm{ep}} / (3 N_{\mathrm{dof}}/3 \cdot k_B)$ or $\gamma = \frac{\pi k_B \lambda \langle \omega^2 \rangle}{\hbar}$).
   - This ensures standalone / `PxD-SCF-Hyd81-SADL.pt` checkpoints (which do not have `wannier_head`, or do have `dos_head`) work cleanly out of the box without requiring a Wannier head.
3. **`FermiDOSHead` integration (when available on `oracle.model`)**:
   - Provide a helper to extract $N(E_F)$ from `oracle.model.dos_head` (if present) using the anchor's cached `(s_1_ref, coeff_ref, k_tf, z)` with zero extra oracle calls.

### 2.2 Anisotropic Matrix-BAOAB Integrator (MDEF)

Extend `src/pxd_md_world/integrator.py` (or add a dedicated helper used by `LatentVariationalMD`) to support:
- `ensemble="mdef"` (fixed electronic temperature $T_e$, anisotropic/tensor electronic friction $\boldsymbol{\Gamma}$).
- `ensemble="ttm"` (coupled two-temperature dynamics with live $T_e(t)$).

In the **O-step** of BAOAB for mass-weighted velocity vector $\tilde{\mathbf{v}} = M^{1/2} \mathbf{v} \in \mathbb{R}^{3N}$ and symmetric PSD rate matrix $\boldsymbol{\Gamma} = M^{-1/2} \boldsymbol{\Lambda} M^{-1/2}$ ($\text{fs}^{-1}$):
- Diagonalize $\boldsymbol{\Gamma} = Q \operatorname{diag}(\gamma_1, \dots, \gamma_{3N}) Q^\top$ **once** at initialization (cached on the friction object).
- Exact matrix Ornstein–Uhlenbeck update over $\Delta t$:
  $$\tilde{\mathbf{v}}' = Q \operatorname{diag}(e^{-\gamma_k \Delta t}) Q^\top \tilde{\mathbf{v}} + \sqrt{A k_B T_e} \, Q \operatorname{diag}\!\left(\sqrt{1 - e^{-2\gamma_k \Delta t}}\right) \boldsymbol{\xi}, \qquad \boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0}, I_{3N})$$
  where $A = \text{EV\_PER\_AMU\_A2\_TO\_A\_PER\_FS2}$.
- Notice that:
  - Acoustic (translation) modes have $\gamma_k = 0 \implies e^0 = 1, \sqrt{1 - 1} = 0$, so COM momentum is **exact to machine precision** without distorting the fluctuation-dissipation theorem (FDT)!
  - In the isotropic limit $\boldsymbol{\Gamma} = \gamma P_{\mathrm{ASR}}$, this reduces identically to the existing scalar BAOAB O-step.
  - Strictly satisfies the Fluctuation–Dissipation Theorem (FDT): at constant $T_e$, the stationary velocity distribution is exact Maxwell–Boltzmann at $T_e$.

### 2.3 Two-Temperature Model (TTM-MD) Energy Conservation

In `ensemble="ttm"`:
- Electronic heat capacity per simulation cell:
  - Default Sommerfeld model $C_e(T_e) = \gamma_e T_e$ (with optional constant $C_e$ or clamped floor $T_{e,\min} > 0$ to prevent singularity at $T_e \to 0$).
  - Electronic internal energy $E_{\mathrm{el}}(T_e) = \frac{1}{2} \gamma_e T_e^2$ (for linear $C_e = \gamma_e T_e$) or $C_e T_e$ (for constant $C_e$).
- Optional external laser/excitation pulse $S_{\mathrm{laser}}(t)$ (e.g., Gaussian pulse in eV/fs, specified by total absorbed fluence/energy `laser_energy_eV`, center time `laser_t0_fs`, width `laser_sigma_fs`).
- **Exact discrete energy exchange per step**:
  - In each BAOAB step, record the exact kinetic energy change of the ions during the O-step:
    $$\Delta K_{\mathrm{O}} = K_{\mathrm{after\,O}} - K_{\mathrm{before\,O}}$$
  - Update electronic internal energy strictly conservatively:
    $$E_{\mathrm{el}}(t + \Delta t) = E_{\mathrm{el}}(t) - \Delta K_{\mathrm{O}} + \Delta E_{\mathrm{laser}}(t)$$
  - Invert $E_{\mathrm{el}}(T_e)$ analytically to get the new $T_e(t + \Delta t)$ (guarding against $E_{\mathrm{el}} \le 0$ with a clear error or configurable floor).
  - Because the nuclear B-A-...-A-B steps are symplectic (Velocity Verlet) and the O-step transfers $\Delta K_{\mathrm{O}}$ **exactly** into $E_{\mathrm{el}}$, the total coupled system energy $E_{\mathrm{ion}} + E_{\mathrm{el}} - E_{\mathrm{laser,cum}}$ is conserved to Verlet integration accuracy (just like NVE)!

### 2.4 Trajectory Outputs & Diagnostics

Extend `LatentMDResult` (keeping all existing fields and backward compatibility; new fields default to `None` for standard `nve`/`nvt` runs):
- `electronic_temperatures_K: Tensor | None` — shape `(steps + 1,)`
- `electronic_energies_eV: Tensor | None` — shape `(steps + 1,)`
- `laser_energies_eV: Tensor | None` — cumulative laser energy deposited, shape `(steps + 1,)`
- `epc_energy_transfer_eV: Tensor | None` — cumulative energy transferred from electrons to ions, shape `(steps + 1,)`

---

## 3. Deliverables & Verification

1. **New module** `src/pxd_md_world/epc_friction.py`:
   - `ElectronicFriction` dataclass (stores $\boldsymbol{\Lambda}$, mass-weighted $\boldsymbol{\Gamma}$, eigendecomposition `(evals, evecs)`, $N(E_F)$, $\gamma_e$, metadata).
   - Builders: `build_isotropic_friction(...)`, `build_mode_friction(...)`, `build_wannier_epc_friction(...)`, `extract_fermi_dos_from_anchor(...)`.
   - `TTMConfig` dataclass (initial $T_e$, heat capacity model `sommerfeld` or `constant`, optional Gaussian laser pulse parameters).
2. **Integrator & API updates**:
   - Update `src/pxd_md_world/integrator.py` and `src/pxd_md_world/__init__.py` to expose `ensemble="mdef"` and `ensemble="ttm"`, accepting `friction: ElectronicFriction | None = None` and `ttm: TTMConfig | None = None` on `LatentVariationalMD` (or `LatentMDConfig`).
   - Update `README.md` with concise documentation and usage examples for MDEF and TTM-MD.
3. **Comprehensive tests** in `tests/test_epc_mdef_ttm.py`:
   - Symmetry, PSD, and exact Acoustic Sum Rule (zero friction on COM translation) of `ElectronicFriction`.
   - Isotropic MDEF reduces to standard BAOAB NVT statistics; anisotropic MDEF obeys FDT (equipartition at $T_e$, zero COM drift).
   - TTM-MD **hot-electron relaxation** test ($T_e(0) = 2000\,\text{K}$, $T_i(0) = 50\,\text{K}$): $T_e$ cools, $T_i$ heats, both approach equilibrium temperature $T_{\mathrm{eq}}$, and total energy $E_{\mathrm{ion}} + E_{\mathrm{el}}$ is conserved to tight Verlet tolerance.
   - TTM-MD **laser pulse excitation** test: total energy minus cumulative laser deposition is conserved; $T_e$ spikes during pulse and subsequently transfers energy to ions.
   - `WannierEPCFriction` unit test (using standalone `EquivariantWannierHead` or upstream `wannier_epw` path without requiring large external GPU weights) verifying finite, symmetric, PSD, ASR-compliant friction tensor and $N(E_F) > 0$.
   - Backward compatibility: all existing tests pass unchanged.
4. **Verification commands**:
   - Python: `C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe`
   - `PYTHONPATH="G:\antigravity\MD World Model\upstream\PxD-World\src;G:\antigravity\MD World Model\upstream\PxD-TransJEPA\src;G:\antigravity\MD World Model\src"`
   - Run `pytest -q` (100% pass, 0 skipped, 0 warnings from broken physics)
   - Run `ruff check src tests benchmarks` (0 errors)
   - Do NOT commit or push to git.
