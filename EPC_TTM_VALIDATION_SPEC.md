# EPC_TTM_VALIDATION_SPEC.md · Production GPU Validation of MDEF & TTM-MD (`H3S`/`CaH6` Wannier-EPC + `Al` UED)

## 1. Objective

Run two real, quantitative production GPU validation studies of `pxd_md_world`'s new MDEF / TTM-MD engine on the `hpc-cluster` GPU cluster (`jsub -q gpu -gpgpu 1 -n 8`), retrieve the measured data, generate clear diagnostic figures, write verification tests, and document the real measured results in `README.md`:

1. **Benchmark 1 — First-Principles Closed-Loop Wannier-EPC TTM-MD on Megabar Hydrides (`H3S` at ~189–200 GPa & `CaH6` at ~185 GPa)**
   - Potential & anchor: frozen production `PxD-SCF-Hyd81-SADL.pt` (`best_joint.pt`, SHA-256 `a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2`, with EqV3 OMat24 backbone & Eden readout).
   - Electronic friction & Fermi DOS: extracted **directly** with zero empirical parameters from `upstream/PxD-World/checkpoints/PxD-ERC-Wannier-Hyd81.pt` (`wannier_head`) via `build_wannier_epc_friction`!
2. **Benchmark 2 — Zero-Shot FCC Aluminum (`Al`) Ultrafast Electron Diffraction (UED) TTM-MD Validation vs. Waldecker et al., *Phys. Rev. X* 6, 021003 (2016)**
   - Potential & anchor: zero-shot FCC `Al` supercell (e.g. $2\times 2\times 2$ conventional cell = 32 atoms, equilibrium lattice relaxed under `PxD-SCF-Hyd81-SADL.pt` EqV3 OMat24 backbone; audit zero-shot lattice constant, phonon stability, and VDOS/Debye frequency first!).
   - Electronic friction & reservoir: experimental Al Sommerfeld coefficient $\gamma_e = 135\,\text{J}/(\text{m}^3\cdot\text{K}^2)$ (i.e. $1.35\,\text{mJ}/(\text{mol}\cdot\text{K}^2)$) and Waldecker et al. (2016) *PRX* **6**, 021003 experimental effective coupling $G_{\mathrm{ep}} = 2.45 \times 10^{17}\,\text{W}/(\text{m}^3\cdot\text{K})$ (optionally also running a sensitivity curve at $3.1 \times 10^{17}\,\text{W}/(\text{m}^3\cdot\text{K})$ to compare experimental vs DFT-TTM coupling).

**Strict constraints:**
- **DO NOT** modify any file inside `upstream/`.
- **DO NOT** fabricate any experimental data points or simulation metrics; every number reported must come from real GPU runs or verified analytical ODEs / published constants with explicit provenance.
- Stage the remote job in a fresh directory `/path/to/hpc_home/running/PxD_MD_World_epc_ttm` on `hpc-cluster` (do NOT overwrite existing `PxD_MD_World_v010` or `PxD_MD_World_ambient` directories).
- Follow the exact environment activation and `jsub` submission pattern in `benchmarks/hpc/hyd81_300k.sh` / `benchmarks/hpc/ambient_nims_300k.sh`.
- Do NOT commit or push to git.

---

## 2. Benchmark 1 Specification: `H3S` & `CaH6` Closed-Loop Wannier-EPC TTM-MD

### 2.1 Structures & Anchors
- **`H3S`**: 8-atom cubic $Im\bar{3}m$ cell at $a = 3.00\,\text{\AA}$ (or 16-atom $2\times 1\times 1$ / 8-atom cell matching `benchmarks/run_hyd81_300k_gpu_bench.py`, ~188.6 GPa). Relax with `PxD-SCF-Hyd81-SADL.pt` first and verify all $3N-3$ modes are dynamically stable.
- **`CaH6`**: 14-atom cubic $Im\bar{3}m$ cell at $a = 3.4276589176021077\,\text{\AA}$ (~185 GPa, matching `benchmarks/run_hyd81_cah6_scaling.py`). Verify dynamical stability.
- Build `LatentMDAnchor` using the frozen `PxD-SCF-Hyd81-SADL.pt` oracle (same settings as `run_hyd81_300k_gpu_bench.py`).

### 2.2 First-Principles Wannier-EPC Friction
- Load `wannier_head` from `PxD-ERC-Wannier-Hyd81.pt` (staged into the remote working directory from `upstream/PxD-World/checkpoints/PxD-ERC-Wannier-Hyd81.pt`, verify SHA-256 `7b127f7f31fdfedc9135aac1da7cceefb8876396b417be5f7c6c697e62012524`).
- Note: inspect how `PxD-ERC-Wannier-Hyd81.pt` stores its `wannier_head` and `WannierBasisSpec` / `valence` / `fermi_eV` so `build_wannier_epc_friction` computes physically valid $N(E_F)$, $\boldsymbol{\Lambda}$, $\boldsymbol{\Gamma}$, and $\gamma_e$. (Run a quick k-mesh / smearing convergence check on `k_mesh=(4,4,4)` vs `(6,6,6)` or `(8,8,8)` and record it in the JSON!)
- Record derived quantities:
  - $N(E_F)$ (states / eV / cell and states / eV / formula unit), Sommerfeld $\gamma_e$ (eV/K$^2$ per cell and J/(m$^3\cdot$K$^2$)).
  - Non-zero eigenvalues of $\boldsymbol{\Gamma}$ ($\text{fs}^{-1}$), mode-projected linewidths, and trace-equivalent effective $G_{\mathrm{ep}}$ ($\text{W}/(\text{m}^3\cdot\text{K})$) and relaxation time $\tau_{\mathrm{ep}}$.
  - Verify symmetry, PSD, and exact ASR ($\|\boldsymbol{\Lambda} T\|_\infty$).

### 2.3 TTM-MD Protocol & Comparisons
For both `H3S` and `CaH6`:
1. **Laser-excited anisotropic Wannier-EPC TTM-MD**:
   - Initial ionic temperature $T_i(0) = 300\,\text{K}$ (or equilibrated at 300 K before pulse), initial electronic temperature $T_e(0) = 300\,\text{K}$.
   - Gaussian laser pulse centered at $t_0 = 50\,\text{fs}$, $\sigma = 15\,\text{fs}$, with absorbed energy calibrated to raise peak $T_e$ to $\sim 2000\text{–}3000\,\text{K}$ (while keeping final equilibrium $T_{\mathrm{eq}}$ safely in the solid-state harmonic/anharmonic regime, e.g. $T_{\mathrm{eq}} \sim 400\text{–}600\,\text{K}$ so atoms stay within the valid anchor regime; monitor $\max_i |u_i|$ and enable `reanchor_radius` only if needed or log max excursion!).
   - Run for sufficient duration to capture full electron-lattice equilibration (e.g. 2–4 ps depending on measured $\tau_{\mathrm{ep}}$, with `dt_fs=0.5`, averaged over $M \ge 5$ independent seeds for smooth ensemble statistics).
2. **Matched Isotropic TTM-MD Control**:
   - Same anchor, same pulse, same seeds, same $N(E_F)/\gamma_e$, but using `build_isotropic_friction` with the exact trace-matched scalar rate $\bar{\gamma} = \mathrm{Tr}(\boldsymbol{\Gamma}) / (3N - 3)$.
3. **Analytical Two-Temperature ODE Reference**:
   - Solve the continuous TTM ODE with identical $C_e(T_e) = \gamma_e T_e$, $C_i = (3N-3) k_B$, $G_{\mathrm{ep}}$, and Gaussian laser source $S(t)$ using RK4/SciPy, and compute RMSE between ensemble-averaged TTM-MD $T_e(t), T_i(t)$ and the analytical ODE.
4. **Sublattice-Resolved Non-Thermal Heating Analysis**:
   - Compute per-species kinetic temperatures **$T_{\mathrm{H}}(t)$ vs $T_{\mathrm{S}}(t)$** (for `H3S`) and **$T_{\mathrm{H}}(t)$ vs $T_{\mathrm{Ca}}(t)$** (for `CaH6`) for both anisotropic Wannier-EPC and isotropic control, quantifying the peak sublattice temperature splitting $\max_t (T_{\mathrm{H}}(t) - T_{\mathrm{S/Ca}}(t))$!
5. **Energy Conservation & Speedup Audit**:
   - Record $\max_t |E_{\mathrm{tot}}(t) + E_{\mathrm{el}}(t) - E_{\mathrm{laser}}(t) - E_0|$ (meV/atom), wall time, `ms/step`, and zero-oracle-call rollout count.

---

## 3. Benchmark 2 Specification: Zero-Shot FCC Aluminum (`Al`) UED Validation

### 3.1 Zero-Shot Anchor & Static/Phonon Audit
- Construct FCC `Al` $2\times 2\times 2$ conventional supercell (32 atoms, experimental $a_0 = 4.05\,\text{\AA}$).
- Relax lattice parameter $a$ under frozen `PxD-SCF-Hyd81-SADL.pt` (record relaxed $a$ vs experimental $4.05\,\text{\AA}$, residual pressure, and check all $3N-3 = 93$ normal modes are dynamically stable!).
- Build `LatentMDAnchor` on GPU and run a brief 300 K NVE/NVT check (plus compute VDOS and compare acoustic/optical cutoff frequency against experimental Al phonon cutoff $\sim 9.6\,\text{THz}$).
- Also audit 10–20 snapshots along the trajectory against full oracle forces (force RMSE in meV/Å and energy RMSE in meV/atom) to prove anchor fidelity on zero-shot Al!

### 3.2 UED TTM-MD Protocol (vs. Waldecker et al., *PRX* 6, 021003 (2016))
- Electronic heat capacity: Sommerfeld $C_e(T_e) = \gamma_e T_e$ with experimental Al $\gamma_e = 135\,\text{J}/(\text{m}^3\cdot\text{K}^2)$.
- Electronic friction: `build_isotropic_friction(anchor, G_ep_W_per_m3_K=2.45e17, ...)` (Waldecker et al. 2016 experimental effective $G_{\mathrm{ep}}$), plus a second run at $G_{\mathrm{ep}} = 3.1 \times 10^{17}\,\text{W}/(\text{m}^3\cdot\text{K})$ (ab-initio TTM comparison).
- Excitation protocol:
  - Start from thermalized $T_i(0) = 300\,\text{K}$, $T_e(0) = 300\,\text{K}$.
  - Apply femtosecond Gaussian laser pulse ($t_0 = 100\,\text{fs}$, $\sigma = 25\,\text{fs}$, FWHM $\approx 59\,\text{fs}$, matching ~50–60 fs UED pump pulses) with absorbed energy density $\Delta u_{\mathrm{abs}}$ producing a clear, solid-state lattice heating $\Delta T_l \approx 150\text{–}250\,\text{K}$ (peak $T_e \approx 2400\text{–}3000\,\text{K}$, final $T_{\mathrm{eq}} \approx 450\text{–}550\,\text{K}$, well below Al melting point $933\,\text{K}$).
  - Run for 5–6 ps (`dt_fs=1.0`, averaged over $M \ge 6$ independent seeds).
- **Direct UED Observables**:
  - Ensemble-averaged $T_e(t)$, $T_i(t)$, and exponential/ODE fit relaxation time $\tau_{\mathrm{ep}}$ (ps).
  - Atomic mean-square displacement relative to equilibrium $\langle u^2(t) \rangle$ and $\Delta\langle u^2(t)\rangle = \langle u^2(t)\rangle - \langle u^2(0)\rangle$ ($\text{\AA}^2$).
  - Simulated UED Bragg peak relative intensity $I_{hkl}(t)/I_{hkl}(0) = \exp\!\left(-\frac{1}{3} q_{hkl}^2 \Delta\langle u^2(t)\rangle\right)$ for `(200)`, `(220)`, `(311)` reflections (using $q_{hkl} = \frac{2\pi}{a}\sqrt{h^2+k^2+l^2}$).
  - Exact total energy balance conservation $\max_t |E_{\mathrm{ion}} + E_{\mathrm{el}} - E_{\mathrm{laser}} - E_0|$ (meV/atom).
  - Compare $T_e(t), T_i(t)$ quantitatively against the analytical 2-temperature ODE and compare $\tau_{\mathrm{ep}}$ and $\Delta\langle u^2\rangle$ against Waldecker et al. (2016).

---

## 4. Deliverables & Verification

1. **Benchmark drivers & HPC wrapper**:
   - `benchmarks/run_epc_ttm_hyd81_bench.py`
   - `benchmarks/run_epc_ttm_al_ued_bench.py`
   - `benchmarks/hpc/epc_ttm_validation.sh`
   - `benchmarks/verify_epc_ttm_archive.py` (offline verification of hashes, ODE match, energy conservation, and JSON schema without requiring GPU).
2. **Measured outputs retrieved from GPU node**:
   - `benchmarks/epc_ttm_hyd81_validation.json`
   - `benchmarks/epc_ttm_al_ued_validation.json`
   - Compact `.npz` trajectory/observable archives in `outputs/` (`outputs/epc_ttm_h3s.npz`, `outputs/epc_ttm_cah6.npz`, `outputs/epc_ttm_al_ued.npz`).
3. **Publication-quality figures**:
   - Script `scripts/plot_epc_ttm_validation.py` generating:
     - `outputs/epc_ttm_h3s_cah6_validation.png`
     - `outputs/epc_ttm_al_ued_validation.png`
4. **Tests & Docs**:
   - `tests/test_epc_ttm_validation.py` (verifies archive consistency, analytical ODE agreement, energy balance, and sublattice/UED observables).
   - Update `README.md` with a concise, honest summary section of both GPU validation benchmarks with embedded figures and measured tables.
5. **Final checks**:
   - `pytest -q` (100% pass, 0 failed, 0 skipped)
   - `ruff check src tests benchmarks scripts` (0 errors)
   - Verify all `upstream/` file hashes are untouched.
   - Do NOT commit or push to git.
