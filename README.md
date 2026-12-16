# PxD MD World 0.2.0

[![arXiv](https://img.shields.io/badge/arXiv-2612.24987-b31b1b.svg)](https://arxiv.org/abs/2612.24987)

> **Paper**: Xin Chen, *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models*, [arXiv:2612.24987](https://arxiv.org/abs/2612.24987) (2026).

### 1. Adiabatic Latent Molecular Dynamics (`PxD-LatentMD v0.2.0`)
![Adiabatic latent MD in megabar H3S (PxD-LatentMD)](docs/assets/h3s_latent_md.gif)
*Device-resident anchored latent MD in compressed $\mathrm{H_3S}$ with live variational multipole SCF relaxation and $C^2$ quintic chart handoffs (zero chart-switching energy jumps; $53.2\times$--$60.2\times$ per-step speedup on ambient crystals).*

### 2. Non-Adiabatic Two-Temperature Laser Heating (`MDEF/TTM-MD`)
![Non-adiabatic laser heating and UED in fcc Al (MDEF/TTM-MD)](docs/assets/al_ued_nonadiabatic_ttm.gif)
*Zero-shot femtosecond laser heating ($440~\mathrm{J/cm^3}$) of fcc Al coupling the anchored latent potential to a dynamical Sommerfeld electronic thermal bath (total-energy ledger closed to $0.0197~\mathrm{meV/atom}$; reproduces the experimental UED displacement plateau).*

### 3. Superfluid $^4\mathrm{He}$ Quantum Hydrodynamics (`CS-LWM`)
![Superfluid 4He quantized vortex pinning and Ag dopant capture (CS-LWM)](docs/assets/superfluid_he4_vortex_pinning.gif)
*3D superfluid $^4\mathrm{He}$ complex-symplectic latent world model (`CS-LWM`): $U(1)$ phase-equivariant unitary--symplectic evolution conserving particle number to $1.26\times 10^{-16}$ and capturing Ag dopants into quantized vortex cores ($67.56\times$ faster than fine-grid OT-GPE).*

### 4. High-Pressure Supersolid $^4\mathrm{He}$: 3D Vortex Pinning & $^3\mathrm{He}$ Grain-Boundary Blockade
![High-pressure supersolid 4He 3D vortex reconnection delay and 3He grain-boundary capture](docs/assets/supersolid_3d_vortex_and_he3_gb.gif)
*Real-time high-pressure supersolid $^4\mathrm{He}$ dynamics (`SS-CS-LWM`): spontaneous crystalline density modulation delays 3D quantized vortex reconnection by $+180\text{--}330~\mathrm{fs}$ and traps mobile $^3\mathrm{He}$ impurities along grain-boundary superflow channels ($\Delta N/N \sim 10^{-16}$).*

### 5. Rapid-Quench Amorphous Superglass $^4\mathrm{He}$ (`CS-LWM` vs Dissipative CNN)
![Rapid-quench amorphous superglass 4He U(1) CS-LWM vs unconstrained CNN](docs/assets/superglass_quench_cslwm.gif)
*Metastable amorphous superglass $^4\mathrm{He}$ formed via rapid quench ($12.6\%$ topological $5/7$ disclinations, $+8.8\%$ disorder-enhanced superfluid stiffness relative to the perfect crystal): `U(1) CS-LWM` preserves particle number to $1.1\times 10^{-16}$ ($0.25\%$ ring-current error), whereas an unconstrained CNN suffers $3.7\%$ norm collapse and artificial peak melting.*

`pxd_md_world` runs fixed-cell molecular dynamics on a frozen variational PxD-World model. It builds a periodic graph and a local potential once, then returns unwrapped Cartesian positions and velocities for every frame. With a fixed anchor, **the entire rollout uses zero oracle calls**. Each step updates a multipole functional in PyTorch. There is no ASE import of the structure, neighbor search, backbone pass or flow refinement inside an ordinary step.

Use this model for vibrations near a reference structure. Large displacements and changes in coordination can make a local expansion inaccurate. Version 0.2.0 adds a periodic short-range wall, neighbor monitoring, cached anchors and smooth transitions. All four are optional. The [H₃S comparison](#h₃s-upgrade-verification-at-300-k) measures their effect together with a larger, rollout-trained correction.

## Installation

Python 3.10 or newer is required. The package depends on PyTorch, ASE, e3nn, NumPy, PxD-World 0.3.x and PxD-TransJEPA 0.2.x. With both upstream packages and their dependencies installed, run `python -m pip install -e ".[dev]"`.

For this Windows checkout the upstream sources are read-only. In PowerShell, run the following from the project root with the numerical dependencies already installed.

```powershell
$py = "C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPATH = "G:\antigravity\MD World Model\upstream\PxD-World\src;G:\antigravity\MD World Model\upstream\PxD-TransJEPA\src;G:\antigravity\MD World Model\src"
& $py -m pxd_md_world.cli --help
& $py -m pytest -q
& $py -m ruff check src tests benchmarks scripts
```

To install just the local package and the `pxd-md-bench` entry point in this source-based environment, run `& $py -m pip install --no-deps -e .` and keep the two upstream source paths on `PYTHONPATH`. The benchmark script and module CLI also run directly without installation.

## Python quickstart

```python
import torch
from ase import Atoms
from pxd_md_world import (
    LatentMDConfig, LatentVariationalMD, build_latent_anchor,
    compute_vdos, run_reference_oracle_md,
)
from pxd_trans_jepa.oracle import FrozenPxDOracle

atoms = Atoms(
    "MgB2",
    scaled_positions=[[0, 0, 0], [1/3, 2/3, 0.5], [2/3, 1/3, 0.5]],
    cell=[[3.086, 0, 0], [-1.543, 1.543 * 3**0.5, 0], [0, 0, 3.524]],
    pbc=True,
)
oracle = FrozenPxDOracle.standalone(seed=42, dtype=torch.float64)
anchor = build_latent_anchor(oracle, atoms, hessian_method="autograd")
cfg = LatentMDConfig(steps=20, dt_fs=0.5, temperature_K=5, seed=7, mode="warm_scf")
run = LatentVariationalMD(anchor, cfg).run()
frequency_THz, power = compute_vdos(run.velocities, run.dt_fs)
print(run.positions.shape, run.n_oracle_calls, run.ms_per_step)
run.save_extxyz("vibrations.extxyz")

# The same nuclear integration with a fresh graph and full oracle every frame.
full = run_reference_oracle_md(oracle, atoms, cfg, velocities=run.velocities[0])
```

The standalone oracle has random weights. The example exercises the mechanics and makes no prediction about experimental MgB₂.

- Supply a nonempty, fully periodic ASE cell with positive masses. Coordinates and displacements are in Å, energies in eV, forces in eV/Å, masses in amu, velocities in Å/fs and time in fs. Input positions stay unwrapped. The anchor preserves isotope masses.
- `anchor.evaluate(u, x_init=None, residual=None, repulsion=None, create_graph=False)` returns energy, forces, the converged shift `delta_coeff`, iteration count and RMS residual. Use tensors matching `anchor.tau` in shape, precision and device. The seed defaults to the reference solution. For force derivatives, supply a differentiable displacement and set `create_graph=True`.
- `LatentVariationalMD(anchor, cfg, residual=None, repulsion=None, anchor_pool=None).run(velocities=None, u0=None, steps=None)` starts an independent trajectory. The optional initial displacement and velocity each have shape `(N, 3)`. If velocities are omitted, a local generator draws Maxwell velocities at `temperature_K`. The default `remove_com=True` projects out the mass-weighted center-of-mass velocity.
- `LatentMDResult` stores `positions`, `velocities` and `forces` of shape `(steps + 1, N, 3)`. Frame zero is the initial state. Per-frame arrays are `potential_energies_eV`, `kinetic_energies_eV`, `total_energies_eV`, `temperatures_K`, `scf_iters` and `multipole_norms` (Frobenius norms of the shifts). The result also reports `n_oracle_calls`, `n_reanchors`, `wall_time_ms` and `ms_per_step`.
- `to_ase_trajectory()` returns ASE frames with converted velocities, energies and forces. `save_extxyz(path)` writes those frames. `compute_vdos(v, dt_fs, remove_mean=False)` returns frequencies in THz and the nonnegative Fourier transform of the velocity autocorrelation. For $L$ frames the implementation uses the Wiener–Khinchin identity, $\sum_{i,\alpha}|\mathrm{FFT}_{2L}(v_{i\alpha})|^2/(LN)$. Zero padding gives a linear, biased autocorrelation. Set `remove_mean=True` to subtract each channel's temporal mean.

## Potential and dynamics

### Fixed topology and live electrostatics

The anchor records the reference positions $\tau$, row cell $C$, species, masses, directed edges and integer shifts $S_{ij}$. One reference extraction supplies the oracle energy, forces, final features $h_1,s_1$, coefficients and relaxed shift. The oracle exposes the **relaxed** field at the top level. The SCF drive needs the **trial** field. The anchor evaluates the upstream Hartree readout once from $h_1,s_1$ to recover the corresponding $\phi$, Cartesian field and $k_{\mathrm{TF}}$.

At each displacement $u$, the live geometry is

$$
R_i=\tau_i+u_i,\qquad r_{ij}=R_j-R_i+S_{ij}C.
$$

`anchor.scf(u)` calls `VariationalMultipoleSCF.functional` with cyclic $(y,z,x)$ edge components and Cartesian positions. Bond weights, smooth cutoff, radial functions, spherical harmonics and reciprocal phases $\cos(G\cdot R)$ and $\sin(G\cdot R)$ all follow the motion.

For the anchored variational functional $f$, the relaxed shift $x^*$ has shape $(N,3,49)$. The previous root or an XL prediction seeds preconditioned Polak–Ribière+ nonlinear CG with an exact energy-difference Armijo search. `solve_variational_scf_warm(f, config, x_init)` returns the root and upstream diagnostics, including the energy history. It preserves the upstream iteration limit and RMS tolerance. An unconverged solution cannot be used for MD forces.

$$
\nabla_x f(u,x^*)=0,\qquad
\frac{d}{du} f(u,x^*(u))=\left.\partial_u f(u,x)\right|_{x=x^*}.
$$

Thus ordinary Hellmann–Feynman forces only need the derivative at fixed, detached $x^*$. Hessians require the implicit response of $x^*$. A learned scalar depending on $x^*$ also needs that response for its first derivative. Those paths use the upstream implicit Sternheimer solve.

### Harmonic reference and anharmonic correction

Write $D(u)=E_{\rm oracle}(\tau+u)-f(u,x^*(u))$. The default `harmonic_taylor` potential and optional equivariant correction are

$$
E_{\rm lat}= f(u,x^*) + D(0) - F_{\rm res}^{T} u
  + \tfrac12 u^T \Phi_{\rm res} u + \Delta E_\theta(u,x^*),
\qquad F_{\rm lat}=-\nabla_u E_{\rm lat}.
$$

Here $F_{\rm res}=-\nabla D(0)$ and $\Phi_{\rm res}=\nabla^2 D(0)$. The builder symmetrizes the Hessian and projects both axes onto the translation-free subspace using $P=(I-\mathbf 1\mathbf 1^T/N)\otimes I_3$. It removes the mean residual force. A rigid translation leaves energy and individual forces unchanged and the net force vanishes. The full energy, forces and mass-weighted harmonic matrix agree with the oracle at the reference up to solver precision and differentiation error.

| Hessian method | Oracle force calls during construction | Trade-off |
| --- | ---: | --- |
| `fd` (default) | $1+6N$ | Central differences of residual forces at $\pm$ `fd_step` along every Cartesian coordinate. The API default step is 0.001 Å. |
| `autograd` | 1 | Reuses the reference force graph for $3N$ derivative rows. Requires second derivatives through the backbone and more memory. |

Both methods store a dense $3N\times3N$ residual Hessian. Reuse one anchor across runs on the same frozen model, reference cell and species.

The optional `EquivariantAnharmonicResidual` couples scalar, vector and quadrupole features with the upstream INTACT Clebsch–Gordan operator. Its invariant readout starts at zero. Cubic and quartic relative-displacement factors preserve the reference energy, forces and Hessian after fitting. The default is 32 channels (41,696 parameters). Widths 16, 64 and 128 have 11,632, 157,120 and 609,152 parameters. For an older checkpoint, construct the head with `channels=16` or unpack its saved `params` before loading its state dictionary.

### Fitting and validating a correction

```python
from pxd_md_world import (
    EquivariantAnharmonicResidual, ShortRangeRepulsion,
    sample_thermal_and_ood_displacements, train_anharmonic_residual,
    train_residual_stage2_rollout,
)

head = EquivariantAnharmonicResidual(cutoff=oracle.cutoff).to(anchor.tau)
wall = ShortRangeRepulsion(anchor)
frames = sample_thermal_and_ood_displacements(anchor, n_frames=256, seed=8)
fit = train_anharmonic_residual(
    head, anchor, frames, val_fraction=0.2, seed=9, epochs=8, batch_size=16,
    repulsion=wall,
)
print(fit.metrics[fit.best_epoch])
starts = frames[fit.train_indices[:4]]
fine = train_residual_stage2_rollout(
    head, anchor, starts, rollout_steps=4, dt_fs=0.5, epochs=5,
    lambda_r=1e4, lambda_v=1e4, min_safe_dist=0.8, repulsion=wall,
)
print(fine.metrics[0], fine.metrics[-1])
```

The sampler draws independent normal coordinates at cyclic temperatures, projects out translations and returns zero-COM displacements. The final `ood_fraction` mixes amplified draws with first-shell pair compressions. Supply a full Cartesian `hessian` in eV/Å² to reuse a prior calculation. Otherwise the sampler differentiates the anchored force. Inspect soft or unstable modes before using this distribution for physical work.

`train_anharmonic_residual` (alias `train_residual`) labels each input once with the frozen oracle. It uses a seeded partition or explicit `val_displacements`, rejects overlapping geometries and restores the state with the lowest validation loss, including the initial state as a candidate. The objective sums weighted squared per-atom energy error and mean squared Cartesian force error. The list-compatible return value retains pre-update training losses. Its `metrics` records both losses and both sets of energy and force RMSE at epoch zero and after every epoch.

Stage 2 starts from training frames only. It generates independent oracle targets once, then backpropagates through 4–16 velocity Verlet steps with the implicit electronic response. The loss combines energy and force supervision with future position and velocity MSE and a squared periodic pair penetration penalty below `min_safe_dist` Å. The caller chooses a fixed number of updates. The metrics describe those short training trajectories. Reserve independent trajectories for assessing long-time accuracy.

### Short-range repulsion

`ShortRangeRepulsion(anchor, alpha=0.85, strength_eV=10.0)` fixes the switch distance $s_{ab}=\alpha r_{\min,ab}^{\rm ref}$ for each element pair using the initial periodic structure. For each distinct pair and periodic image at distance $r$ the energy is

$$
E_{\rm wall}(r)=\text{strength_eV}\left[\frac{\max(s_{ab}-r,0)}{r}\right]^3.
$$

This term vanishes through second order at the switch and throughout a neighborhood of equilibrium. It grows monotonically under further compression and diverges at coincidence, where force is undefined. Its distance dependence gives $O(3)$ and translation invariance. A reduced cell and a bounded image search cover pairs outside the frozen graph, with quadratic site-pair cost. A direct call `wall(positions)` expects absolute unwrapped positions. Pass the **same** wall to both training stages and MD to retain the original thresholds after re-anchoring.

### Nuclear and electronic updates

`ensemble="nve"` uses velocity Verlet. `ensemble="nvt"` uses BAOAB Langevin with `temperature_K`, `friction_inv_fs` and a private generator seeded by `seed`. With COM removal enabled, the stochastic kick is also projected. With $A=0.009648533212331001$ and $k_B=8.617333262\times10^{-5}$ eV/K,

$$
a_i=A F_i/M_i,\qquad K=\sum_i M_i |v_i|^2/(2A),\qquad T=2K/(N_{\rm dof} k_B).
$$

One fs corresponds to $\sqrt A$ ASE time units. Tests compare against ASE allowing for differences in the CODATA constants. Removing COM motion subtracts three degrees of freedom.

`mode="warm_scf"` reuses $x_t^*$. In `mode="xl_bomd"` auxiliary Verlet coordinates predict the next warm seed,

$$
\tilde x_{t+1}=2\tilde x_t-\tilde x_{t-1}+\omega_{\rm sq}(x_t^*-\tilde x_t)
 +\alpha\sum_{k=0}^K c_k\tilde x_{t-k}.
$$

`omega_sq` is dimensionless, defaults to 1.8 and must be in $(0,2)$. The auxiliary history starts at rest. The default `dissipative_order=0` is reversible. Orders 3 and 5 add [Niklasson et al. dissipative stencils, Table I](https://doi.org/10.1103/PhysRevB.82.075110). Every prediction is relaxed to the same stationarity criterion.

### Monitoring, caching and continuous re-anchoring

```python
from pxd_md_world import AnchorPool

pool = AnchorPool(anchor, capacity=12)
adaptive = LatentMDConfig(
    steps=1000, dt_fs=0.5, mode="xl_bomd", reanchor_radius=0.35,
    return_radius_A=0.30, min_pair_ratio=0.78, neighbor_skin_A=0.68,
    monitor_stride=1, blend_width_A=0.055,
)
trajectory = LatentVariationalMD(
    anchor, adaptive, residual=head, repulsion=wall, anchor_pool=pool
).run()
print(trajectory.n_oracle_calls, trajectory.n_cache_hits, trajectory.reanchor_events)
```

Enable any combination of the following checks, evaluated from step zero every `monitor_stride` steps (default 1), including during a transition.

| Control | Trigger | Disabled by |
| --- | --- | --- |
| `reanchor_radius` | Maximum atom displacement from the active reference exceeds the radius in Å | `None` or 0 |
| `min_pair_ratio` | Shortest periodic separation falls below this fraction of the active reference minimum | 0 |
| `neighbor_skin_A` | After half the skin is exceeded, the cutoff graph differs in site indices or image shifts | `None` |

The runtime reuses a compatible nearby cached expansion or builds one at the current positions. The bounded cache pins the initial anchor. `return_radius_A` gives it priority on returning to its basin. By default the cache is local to each run with `anchor_cache_size=8`. A shared pool reuses expansions across runs while keeping their electronic histories separate. Zero capacity disables reuse. `n_reanchors` counts builds and `n_cache_hits` counts restores.

`blend_width_A=0` retains hard switching. A positive width uses the RMS atomic motion since the trigger, divided by the width and clipped to $[0,1]$. The coordinate removes common translation except for a purely rigid change of origin. Each branch solves its own SCF. With $w=10s^3-15s^4+6s^5$,

$$
E=(1-w)E_A+wE_B,\qquad F=(1-w)F_A+wF_B-(E_B-E_A)\nabla_R w.
$$

`evaluate_blend` exposes the same potential at fixed `start_positions`. The product-rule term is essential for conservative forces. The switch preserves the old energy, force and Hessian on entry and joins the new expansion through second order at completion. If another safety trigger fires during a blend, its source is the entire current blended potential. Only elective returns to equilibrium wait for completion. Individual transitions use conservative forces, while the choice of anchors depends on trajectory history. Check NVE drift and finite-step work errors separately from continuity at the switching surface.

`reanchor_events` records the step, reason, action, maximum displacement, closest separation, pre/post energies, signed energy jump, maximum atomwise force jump, corresponding raw hard-switch differences and completion step. A blend without a completion step was still active at the end of the trajectory or retired by a later blend at `superseded_step`. Velocities stay continuous. The wall can act throughout a transition.

### Electronic friction and two-temperature dynamics

Use the quickstart's `anchor` for both ensembles. The rates and heat capacity below are illustrative. `temperature_K` sets the initial ionic Maxwell draw. In MDEF, `electronic_temperature_K` sets the fixed electron bath and defaults to `temperature_K`. In TTM, `TTMConfig` sets the initial electron temperature and the reservoir evolves with the ions.

```python
from pxd_md_world import TTMConfig, build_isotropic_friction

friction = build_isotropic_friction(anchor, gamma_inv_fs=0.02)
fixed = LatentMDConfig(
    ensemble="mdef", temperature_K=50, electronic_temperature_K=600,
    dt_fs=0.125, steps=40, seed=7,
)
mdef = LatentVariationalMD(anchor, fixed, friction=friction).run()

coupled = LatentMDConfig(ensemble="ttm", temperature_K=50, dt_fs=0.125, steps=40, seed=7)
reservoir = TTMConfig(
    initial_temperature_K=2000, gamma_e_eV_per_K2=2e-6,
    laser_energy_eV=0.4, laser_t0_fs=2, laser_sigma_fs=0.25,
)
ttm = LatentVariationalMD(anchor, coupled, friction=friction, ttm=reservoir).run()
balance = ttm.total_energies_eV + ttm.electronic_energies_eV - ttm.laser_energies_eV
print((balance - balance[0]).abs().max().item(), "eV")
```

Choose a friction builder from `pxd_md_world`. Each returns an `ElectronicFriction` with Cartesian `Lambda` in amu/fs, mass-weighted `Gamma` in fs⁻¹ and cached eigenpairs. The matrix BAOAB step damps each internal mode by $e^{-\gamma_k\Delta t}$ and adds the matching thermal noise. The three rigid translations have exactly zero rates, so even a nonzero initial COM momentum is preserved. The NVT option `friction_inv_fs` has no effect in either electronic ensemble.

- `build_isotropic_friction(anchor, gamma_inv_fs=...)` accepts a scalar, one rate per atom or symmetric positive semidefinite rate tensors of shape `(N, 3, 3)`. Rates are projected in mass-weighted coordinates. You can pass a mass vector in place of the anchor. For bulk coupling, replace the rate with `G_ep_eV_per_fs_K` per cell or `G_ep_W_per_m3_K` with an anchor or `volume_A3`. The mean rate is $G_{\rm cell}/[(3N-3)k_B]$. For a complete Cartesian tensor use `ElectronicFriction.from_cartesian(anchor.masses, matrix)`, which projects in Cartesian coordinates.
- `build_mode_friction(anchor, linewidths_inv_fs=...)` uses the full relaxed force Hessian. Supply $3N-3$ internal values in ascending squared-frequency order, or $3N$ including the three translations after any unstable modes. With `lambda_modes=...` instead, the rate is $2\pi\lambda_\nu(\hbar\omega_\nu)^2N(E_F)/\hbar$ for positive frequencies and zero otherwise.
- `build_wannier_epc_friction(anchor, k_mesh=(4, 4, 4), smearing_eV=0.2)` uses the model's `wannier_head` or an explicit `wannier_head=` on the same device and dtype. Setup uses $6N$ displaced electronic evaluations, the upstream Bloch and Fermi solvers, and a spin-summed Gaussian double-delta calculation. Specify `nelect_wannier` or `fermi_eV` if the basis lacks filling information. Check convergence in mesh, smearing and `disp_step_A`.

For empirical and mode inputs, `dos_per_eV` supplies the cell DOS. With an equipped anchor, the builders can instead call `extract_fermi_dos_from_anchor(anchor)` using cached features and zero oracle calls. The default Sommerfeld reservoir uses $E_{\rm el}=\gamma_e T_e^2/2$ with $\gamma_e=\pi^2 k_B^2 N(E_F)/3$ unless overridden. For $E_{\rm el}=C_e T_e$, set `heat_capacity_model="constant"` and `heat_capacity_eV_per_K`.

Both ensembles report `electronic_temperatures_K` and `epc_energy_transfer_eV`, the cumulative ionic kinetic energy gained during the O-steps. TTM subtracts each gain from the reservoir and integrates the Gaussian pulse over each time step. Only the portion of the pulse inside the run contributes. The default pulse energy is zero. With a fixed anchor, the balance above is conserved to Verlet and SCF accuracy. Re-anchoring can change the potential while the supplied friction remains fixed. All four electronic diagnostics are `None` for NVE and NVT.

The default `TTMConfig(depletion_policy="error")` raises `FloatingPointError` if a kick would exhaust the electronic reservoir. For small cells, `depletion_policy="reject"` leaves the velocity unchanged during that O-step, transfers zero energy and still deposits the full in-step laser contribution. This boundary condition can bias heat flow and electron temperatures. Check `result.rejected_epc_steps` alongside energy conservation.

## Benchmark CLI

Run the default comparison from this checkout or use the installed entry point.

```powershell
& $py benchmarks/run_latent_md_bench.py
pxd-md-bench --system both --steps 500 --threads 4 --output benchmarks/repeat.json
```

`--system` accepts `H3S`, `MgB2` or `both`. Override the integrator and solver prediction with `--dt-fs`, `--omega-sq` and `--dissipative-order`. Other options include `--seed`, `--device`, `--dtype`, `--hessian-method` and `--fd-step`. The default CLI FD offsets are 0.0001 Å for float64 and 0.001 Å for float32. Model construction and file output are outside the timings.

For the production Hyd81 weights, supply the matching EqV3 backbone and Eden readout and install the upstream `fairchem-core` and `edengnn` dependencies. The loader uses the checkpoint precision by default and retains upstream provenance checks.

```powershell
pxd-md-bench --system H3S --checkpoint upstream/PxD-World/checkpoints/PxD-SCF-Hyd81-SADL.pt `
  --eqv3-checkpoint C:\models\omat24_gradient.pt --eden-yaml-path C:\models\eden-readout.yaml `
  --dtype float32 --device cuda --output benchmarks/hyd81.json
```

## Pulsed two-temperature GPU validation

Both studies use frozen FP32 Hyd81 SCF forces, OMat24 EqV3 and Eden on NVIDIA L40 GPUs. Each pair shares a fixed anchor, pulse and six seeded initial states. With rigid translations removed, the initial harmonic potential and kinetic energies were each set to $(3N-3)k_B(300\,\mathrm{K})/2$. Timings are synchronized rollout times on a shared cluster and exclude setup.

The continuum reference uses the same Gaussian source, $C_e=\gamma_e T_e$, $C_i=(3N-3)k_B$ and $G_{\rm cell}=k_B\operatorname{Tr}\Gamma$. RMSE compares the unsmoothed seed mean to the continuous ODE over all frames. The balance error is the largest absolute change in $E_{\rm ion}+E_e-E_{\rm laser}$ across **all seeds and steps**, in meV/atom. Both studies explicitly reject reservoir overdrafts and count them. This finite-cell approximation affects the temperature comparison even when energy balance is good.

### Hydrides with Wannier electronic friction

[Job 328050 and mesh sweep](benchmarks/epc_ttm_hyd81_validation.json) · [H₃S observables](outputs/epc_ttm_h3s.npz) · [CaH₆ observables](outputs/epc_ttm_cah6.npz) · [Driver](benchmarks/run_epc_ttm_hyd81_bench.py)

At each relaxed geometry the frozen ERC-Wannier checkpoint supplied its own electronic features and Wannier head. The active valences H = 1, S = 6 and Ca = 2 fix the Fermi level by filling 18 or 16 electrons per cell. The 22³ mesh uses 0.20 eV Gaussian smearing. No fitted friction enters the hydride runs. The control uses the same DOS and the exact mean rate $\mathrm{Tr}(\Gamma)/(3N-3)$. Both friction tensors are symmetric and positive semidefinite to rounding, with $\|\Lambda T\|_\infty < 10^{-16}$ amu/fs.

| Cell | GPa | Stable modes (THz) | DOS per eV per cell / formula unit | γₑ (J m⁻³ K⁻²) | G (10¹⁹ W m⁻³ K⁻¹) | Linearized τ at 300 K (fs) |
|---|---:|---:|---:|---:|---:|---:|
| H₃S, 8 atoms | 188.56 | 21 (7.93–51.01) | 0.992 / 0.496 | 143.8 | 4.74 | 0.907 |
| CaH₆, 14 atoms | 185.00 | 39 (8.55–60.06) | 0.595 / 0.298 | 57.9 | 5.57 | 0.312 |

**The couplings remain mesh sensitive.** At 18³ the same calculation gives 2.68 and 8.50 × 10¹⁹ W m⁻³ K⁻¹, respectively. CaH₆ also failed the extra 5% curvature sensitivity check. Its 0.001 and 0.01 Å force stencils both gave stable modes, but the Hessians differed by 4.44% in Frobenius norm and individual frequencies by up to 7.38%. The largest directional discrepancy at 0.0005 Å was 58%. The runs retain the specified 0.001 Å anchor.

**Neither hydride equilibrated electronically.** Gaussian pulses centered at 50 fs with σ = 15 fs used 0.5462 eV per H₃S cell and 1.0102 eV per CaH₆ cell. At the 600 K equilibrium energy budget the ODE predicted peaks of 2,143 and 2,341 K. The raw MD peaks exceeded the 2,000–3,000 K target. In both the 1–1.5 ps and 1.5–2 ps windows, the mean electron–ion gap exceeded 1,100 K in H₃S and 1,700 K in CaH₆ for both models.

| Cell | Friction | Peak Tₑ (K) | Late Tₑ / Tᵢ (K) | RMSE Tₑ / Tᵢ (K) | Peak H−X (K) | Max motion (Å) | Balance | Rejected | ms/step |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H₃S | Wannier | 3215 | 1783 / 573 | 1265 / 59 | 466 | 0.622 | 0.365 | 14.90% | 27.02 |
| H₃S | Isotropic | 3791 | 1774 / 573 | 1197 / 56 | 423 | 0.646 | 0.395 | 15.95% | 27.08 |
| CaH₆ | Wannier | 4657 | 2484 / 582 | 2007 / 46 | 551 | 0.473 | 0.421 | 22.50% | 27.87 |
| CaH₆ | Isotropic | 4398 | 2313 / 584 | 1775 / 41 | 480 | 0.486 | 0.385 | 25.58% | 27.22 |

Late values average the final 0.5 ps. H−X is the ensemble kinetic temperature difference between hydrogen and S or Ca after accounting for the center-of-mass constraint. Peaks are unsmoothed maxima over 2 ps and can occur long after the pulse. The late CaH₆ splitting averaged 217 K with Wannier friction and 69 K with the control. Interpretation is limited by frequent rejected kicks, excursions from the fixed anchor and a 0.5 fs step longer than the CaH₆ linearized relaxation time. All 36 trajectories across both studies used zero rollout oracle calls and zero re-anchors.

![Hydride temperature histories, sublattice splitting and mode linewidths compared with the trace-matched control](outputs/epc_ttm_h3s_cah6_validation.png)

### Zero-shot FCC Al and ultrafast electron diffraction

[Job 328048 and static audit](benchmarks/epc_ttm_al_ued_validation.json) · [Al observables](outputs/epc_ttm_al_ued.npz) · [Driver](benchmarks/run_epc_ttm_al_ued_bench.py)

The 32-atom cell relaxed to **4.03547 Å** (−0.36% vs 4.05 Å) at −0.000003 GPa. All 93 internal modes were real, spanning 3.92–9.43 THz, near the [9.6 THz longitudinal cutoff, Table 2](https://iopscience.iop.org/article/10.1088/1361-648X/ac926a/meta). The 1 ps NVE check averaged 298.6 K with 99% of velocity spectral power below 9.99 THz. On 16 snapshots, the anchor differed from the frozen oracle by **110.1 meV/Å** force RMSE and **2.33 meV/atom** energy RMSE. This audit covers near-room-temperature configurations.

The [specified](EPC_TTM_VALIDATION_SPEC.md) Sommerfeld coefficient is 135 J m⁻³ K⁻². The two fixed couplings are benchmark inputs, with the higher value testing sensitivity. [Waldecker et al., Phys. Rev. X 6, 021003 (2016), Fig. 3](https://journals.aps.org/prx/pdf/10.1103/PhysRevX.6.021003#page=5) show excitation-dependent fitted couplings and larger full DFT values. Each 5 ps trajectory used 1 fs steps and a 440 J/cm³ Gaussian pulse centered at 100 fs with σ = 25 fs.

| G (10¹⁷ W m⁻³ K⁻¹) | Peak Tₑ (K) | Late Tₑ / Tᵢ (K) | RMSE Tₑ / Tᵢ (K) | Gap decay (ps) | MSD rise (ps) | Late ΔMSD (Å²) | Balance | Rejected | ms/step |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.45 | 2462 | 525 / 472 | 113.7 / 25.9 | 0.754 | 0.691 | 0.01160 | 0.0197 | 0.78% | 19.58 |
| 3.10 | 2438 | 531 / 472 | 126.5 / 25.7 | 0.595 | 0.540 | 0.01163 | 0.0202 | 0.92% | 14.92 |

**The late displacement is close to experiment, but both simulated rises are slower.** At this dose, [Waldecker et al., Fig. 2(b) and Eq. 2](https://journals.aps.org/prx/pdf/10.1103/PhysRevX.6.021003#page=3) report a 0.350 ± 0.045 ps rise. Reading their fitted (220) plateau as ≈0.928 gives ΔMSD ≈0.012 Å² using 4.05 Å. This is a graphical estimate. Simulated late values average 4–5 ps. The simulation uses frame zero as its reference and computes $I/I_0=\exp[-q^2\Delta\langle u^2\rangle/3]$ from ensemble MSD. The rise fit applies a 150 fs FWHM Gaussian response to both the simulation and exponential model. The separate temperature-gap fit starts at the maximum gap and allows an offset.

![Al temperatures, mean-square displacement, NVE spectrum and simulated (200), (220) and (311) intensities](outputs/epc_ttm_al_ued_validation.png)

### Reproducing the pulsed studies

On `hpc-cluster`, stage the [exact GPU source snapshot](benchmarks/epc_ttm_gpu_sources.tar.gz) (unpack into a fresh run directory to supply `src/`), the benchmark Python files and the [wrapper](benchmarks/hpc/epc_ttm_validation.sh). The reported directory was `/path/to/hpc_home/running/PxD_MD_World_epc_ttm`. Copy the two upstream packages' `src/` trees under `deps/PxD-World/` and `deps/PxD-TransJEPA/` and place `PxD-ERC-Wannier-Hyd81.pt` under `deps/PxD-World/checkpoints/`. The SCF loader uses the existing cluster paths for `best_joint.pt`, EqV3 and Eden. The wrapper runs both studies sequentially by default. The reported jobs each ran one study on a separate node.

```bash
source /opt/jhinno/unischeduler/etc/profile.unischeduler
jsub -q gpu -gpgpu 1 -n 8 -J epc_ttm -o ttm.out -e ttm.err < benchmarks/hpc/epc_ttm_validation.sh
```

After retrieving the JSON and NPZ files, verify them locally with NumPy and SciPy, then render with Matplotlib. The verifier checks the deployed engine against both job manifests, reports working-tree differences, checks driver, checkpoint and archive hashes, recomputes the observables and independently solves the temperature ODE.

```powershell
python -B benchmarks/verify_epc_ttm_archive.py
python -B scripts/plot_epc_ttm_validation.py
```

## Paper-Grade Ablation & Scaling Benchmarks

[Full numerical archive](benchmarks/paper_benchmark_summary.json) · [GPU driver](benchmarks/run_paper_benchmarks.py) · [Local audit](benchmarks/verify_paper_archive.py) · [Figure script](scripts/plot_paper_figures.py)

The reference for forces and energies is the frozen Hyd81 PxD-World oracle (EqV3, Eden and variational SCF). The phonon DOS comparison uses existing NIMS VASP PBE data. **No new DFT calculations** were performed. Temperatures denote initial kinetic temperatures for fixed-cell NVE. These are single-seed comparisons, so small differences do not establish statistical significance.

### Mass-weighted spectra at 300 K

Call `compute_vdos(run.velocities, run.dt_fs, masses=run.masses)` for the kinetic-energy spectrum. The raw power is the sum of squared Fourier amplitudes weighted by atomic mass, divided by the number of samples times the number of atoms. This gives equal expected weight to classical harmonic modes at equipartition. Omitting `masses` preserves the original unweighted result documented in the ambient section below.

We reused the four 2,001-frame trajectories from L40 job 327982. The references were rebuilt from the original phono3py second-order displacements. We checked their hashes and spectra against the ambient archive. Mass weighting improves the cosine agreement for all four crystals on both grids.

![Mass-weighted NVE spectra and harmonic DOS](outputs/paper_fig1_vdos_4crystals.png)

**Figure 1.** Mass-weighted vibrational spectra from 2 ps NVE runs initialized at 300 K. (a) GaN, (b) AlN, (c) SiC and (d) MgO. Teal shows latent MD. Orange shows the VASP PBE DOS folded to the MD cell at Γ. Blue dashes and shading show the full Brillouin zone DOS. Each spectrum excludes translations or DC and has Gaussian broadening σ = 0.50 THz and unit area over 0–40 THz. Cosine similarities compare MD to each reference over that full interval without alignment. Only the 0–30 THz range is displayed.

| Crystal | Folded cosine | Folded Pearson r | Full BZ cosine | Full BZ Pearson r | MD maxima (THz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GaN | 0.9673188610318476 | 0.9543173465843902 | 0.9611011902527413 | 0.9456258916322459 | 4.88 / 16.72 |
| AlN | 0.9727861820019216 | 0.9628134309890191 | 0.9588236743940382 | 0.9445073562174502 | 8.08 / 19.44 |
| SiC | 0.9635103569619266 | 0.948691270581701 | 0.9547112407727765 | 0.9370835236649141 | 13.18 / 22.6 |
| MgO | 0.9680716921570841 | 0.9564022180954218 | 0.9621995602589772 | 0.9482091625930964 | 7.62 / 11.8 |

The two maxima use the original low and high band windows. Peak identity can change. In SiC the lower window selects 13.18 THz while the folded maximum is 9.30 THz. MgO selects 7.62 THz versus 10.58 THz. These differences cannot be assigned to the softening or hardening of one phonon.

### Four-way thermal ablation

We used the ambient relaxed sites and both archived force-constant matrices. **FC2** uses only the total static quadratic potential and the equilibrium energy. **Live SCF** uses the residual Taylor expansion and updates the variational multipoles with `xl_bomd`. **SCF + residual** adds a separately trained conservative `EquivariantAnharmonicResidual` for each crystal. The **oracle** rebuilds the graph and runs the full network on each frame.

Each crystal has 60 independent training configurations, 20 per temperature, drawn in harmonic normal coordinates with seed 1001. The L40 fit used oracle energies and Cartesian forces, 50 full-batch Adam updates with cosine decay from 0.02, and the minimum training loss checkpoint. The loss weights are 100 for energy per atom squared and 1 for mean squared force components. No test scores enter selection.

| Crystal | Selected epoch | Initial loss | Selected loss | Closest train/test RMS (Å) | Overlaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| MgO | 50 | 0.08840778470039368 | 0.008360777050256729 | 0.06114550635156482 | 0 |
| GaN | 50 | 0.058949463069438934 | 0.006419285666197538 | 0.05952715950316268 | 0 |

For each temperature, all four models started from bitwise identical positions and velocities. The original 300 K draw used Maxwell seed 2026 and displacement seed 812026. We scaled both by √(T/300 K), removed center-of-mass motion and kept the time step at 1 fs. We reused the original 300 K oracle trajectories. The first 200 steps of each 1,000-step approximation give the matched NVE run. Every training geometry was compared to every saved test frame, including the long runs, at a Cartesian RMS threshold of 10⁻⁶ Å.

![Force and energy errors, electronic shifts and optical response](outputs/paper_fig2_anharmonic_temp_ablation.png)

**Figure 2.** Thermal ablation in rocksalt MgO (left) and wurtzite GaN (right). Orange squares denote pure FC2, blue circles add live SCF, teal diamonds add the learned residual to the SCF model, and navy triangles mark the full oracle. (a) and (b) show force component RMSE. (c) and (d) show potential energy RMSE. The bars compare models on identical oracle frames over 200 steps. (e) and (f) show the mean Frobenius norm of each trajectory’s converged electronic shift with ±1 temporal standard deviation. FC2 has no electronic observable. (g) and (h) show the in-plane Γ optical peak change relative to the same model at 300 K. Peaks use the mass-weighted relative velocity of the two sublattices with a Hann window over 1 ps and parabolic interpolation. Shifts below the nominal 1 THz resolution are exploratory. Points within each temperature are offset for clarity.

**Same-geometry errors.** Each approximation was evaluated independently on all 201 oracle positions, including the initial frame. The energy metric uses absolute potential energies with no fitted offset. The oracle has zero self-error by definition.

| Crystal | K | Model | Force RMSE (meV/Å) | Force MAE (meV/Å) | Energy RMSE (meV/atom) |
| --- | --- | --- | ---: | ---: | ---: |
| MgO | 300 | FC2 | 101.29433100962606 | 72.61618096052753 | 1.7859237866000908 |
| MgO | 300 | Live SCF | 101.3048480085194 | 72.62317847715418 | 1.7892106533588452 |
| MgO | 300 | SCF + residual | 51.165106728816866 | 39.15551593578682 | 1.5737354288490872 |
| MgO | 600 | FC2 | 191.2495559429488 | 133.69376280603498 | 3.3374777209175743 |
| MgO | 600 | Live SCF | 191.26172090085518 | 133.7016533045677 | 3.3434627287541994 |
| MgO | 600 | SCF + residual | 76.68486248175255 | 59.58033535996977 | 2.2814183341001057 |
| MgO | 900 | FC2 | 282.33023063131395 | 195.31329335911792 | 4.786584023802942 |
| MgO | 900 | Live SCF | 282.3424344509583 | 195.32015048644888 | 4.794613323980929 |
| MgO | 900 | SCF + residual | 110.80586254801938 | 84.14065516902171 | 1.9704114146488587 |
| GaN | 300 | FC2 | 113.43448557393967 | 79.04583003216689 | 0.6693590285376053 |
| GaN | 300 | Live SCF | 113.43332987609014 | 79.04518317404509 | 0.6686606162965301 |
| GaN | 300 | SCF + residual | 33.904689120740464 | 26.240865285501158 | 0.17463430082263048 |
| GaN | 600 | FC2 | 223.98514832721543 | 153.45431141372978 | 2.2832929581223804 |
| GaN | 600 | Live SCF | 223.98282891361004 | 153.4531029305973 | 2.2809622174112403 |
| GaN | 600 | SCF + residual | 66.17688030890046 | 47.90030098566554 | 0.5052136354540506 |
| GaN | 900 | FC2 | 335.8134881390066 | 228.2945762325522 | 5.017443576638516 |
| GaN | 900 | Live SCF | 335.8088504016018 | 228.29231496134145 | 5.0135245008952465 |
| GaN | 900 | SCF + residual | 112.69918497510567 | 76.3423048316621 | 1.4316180275241517 |

**What changed.** The residual reduces force and potential-energy RMSE in all six cases. At 900 K, adding it to live SCF reduces force RMSE by 60.75% for MgO and 66.44% for GaN. Live SCF alone changes the forces by just 0.032–0.088 meV/Å RMS relative to FC2. Its main contribution here is access to electronic observables. The oracle mean multipole norm rises with temperature in both materials, while the two anchored models show a decreasing mean in MgO. The live electronic response therefore needs separate validation.

**Independent dynamics.** Total energy drift is measured against frame zero over 200 steps. The electronic observable is the Frobenius norm of the converged SCF coefficient shift on each model’s own trajectory. The standard deviation is the population value over time. Dashes indicate that FC2 has no electronic state.

<details>
<summary>All 24 NVE drift and multipole measurements</summary>

| Crystal | K | Model | Final drift (meV/atom) | Max abs. drift (meV/atom) | Mean norm | SD |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MgO | 300 | Oracle | -0.014781951904296875 | 0.026226043701171875 | 0.173943967220202 | 3.765896166030303e-05 |
| MgO | 300 | FC2 | 0.006198883056640625 | 0.015735626220703125 | — | — |
| MgO | 300 | Live SCF | 0.006198883056640625 | 0.015735626220703125 | 0.17362367343250198 | 3.3065499873865956e-05 |
| MgO | 300 | SCF + residual | 0.003337860107421875 | 0.0133514404296875 | 0.17361924252403316 | 4.039572596274874e-05 |
| MgO | 600 | Oracle | -0.03147125244140625 | 0.040531158447265625 | 0.17407566887229237 | 7.080329706800352e-05 |
| MgO | 600 | FC2 | 0.012874603271484375 | 0.031948089599609375 | — | — |
| MgO | 600 | Live SCF | 0.012874603271484375 | 0.0324249267578125 | 0.1734676381841821 | 6.771485173112183e-05 |
| MgO | 600 | SCF + residual | -0.002384185791015625 | 0.026702880859375 | 0.1734654773675387 | 8.876006646381454e-05 |
| MgO | 900 | Oracle | -0.02193450927734375 | 0.047206878662109375 | 0.17421662562818668 | 0.00010388108633918514 |
| MgO | 900 | FC2 | 0.019073486328125 | 0.0476837158203125 | — | — |
| MgO | 900 | Live SCF | 0.019073486328125 | 0.048160552978515625 | 0.17331309638806244 | 0.00010245712672155908 |
| MgO | 900 | SCF + residual | -0.01811981201171875 | 0.050067901611328125 | 0.1733304467515566 | 0.00013763142294851295 |
| GaN | 300 | Oracle | -0.011867947048611112 | 0.01822577582465278 | 0.14247344486155913 | 3.289970473416781e-05 |
| GaN | 300 | FC2 | -0.002966986762152778 | 0.006781684027777778 | — | — |
| GaN | 300 | Live SCF | -0.002543131510416667 | 0.006781684027777778 | 0.14223912528794797 | 3.070011727416193e-05 |
| GaN | 300 | SCF + residual | 0.0008477105034722222 | 0.008053249782986112 | 0.1422355088280208 | 3.035639377863615e-05 |
| GaN | 600 | Oracle | -0.008053249782986112 | 0.027550591362847224 | 0.14275131919490758 | 6.731623414880536e-05 |
| GaN | 600 | FC2 | -0.005086263020833334 | 0.013563368055555556 | — | — |
| GaN | 600 | Live SCF | -0.005510118272569445 | 0.013563368055555556 | 0.14230382049558174 | 6.356202933911752e-05 |
| GaN | 600 | SCF + residual | 0.0004238552517361111 | 0.020345052083333336 | 0.14228313605287182 | 6.68897201531272e-05 |
| GaN | 900 | Oracle | 0.011444091796875 | 0.06400214301215278 | 0.14299587416115092 | 0.00010283191412907711 |
| GaN | 900 | FC2 | -0.008477105034722222 | 0.019921196831597224 | — | — |
| GaN | 900 | Live SCF | -0.008053249782986112 | 0.019921196831597224 | 0.14234306830078808 | 9.763272668802481e-05 |
| GaN | 900 | SCF + residual | -0.0008477105034722222 | 0.037299262152777776 | 0.14229672264993487 | 0.00010889415317985635 |

</details>

**Optical peak estimates.** The in-plane Γ optical coordinate uses the difference between species center-of-mass velocities times the square root of the reduced sublattice mass. We removed its time mean, applied a Hann window, summed x and y spectral power and located the maximum in 8–14 THz for MgO or 13–19 THz for GaN. A 50,000-point zero-padded FFT and a local parabolic interpolation sample a broad peak more finely. The 1 ps record still has roughly 1 THz resolution. These shifts describe the model trajectories. The 200-step oracle run cannot validate sub-THz changes.

At 900 K, the residual model's peak changes from 300 K by +0.330 THz for MgO and −0.258 THz for GaN. Both changes lie below the nominal resolution. The negligible change for FC2 is consistent with scaling the initial conditions of a linear system.

<details>
<summary>All 18 peak estimates in THz, with temperature and harmonic references</summary>

| Crystal | K | Model | Peak | Δ vs own 300 K | Δ vs FC2 at same T |
| --- | --- | --- | ---: | ---: | ---: |
| MgO | 300 | FC2 | 11.113357766934838 | 0.0 | 0.0 |
| MgO | 300 | Live SCF | 11.112544608894101 | 0.0 | -0.0008131580407368943 |
| MgO | 300 | SCF + residual | 11.280709677404008 | 0.0 | 0.1673519104691703 |
| MgO | 600 | FC2 | 11.11335767936226 | -8.757257852209932e-08 | 0.0 |
| MgO | 600 | Live SCF | 11.11256190503922 | 1.729614511880584e-05 | -0.0007957743230395664 |
| MgO | 600 | SCF + residual | 11.4422818851898 | 0.16157220778579173 | 0.32892420582754056 |
| MgO | 900 | FC2 | 11.113357533766186 | -2.331686523859844e-07 | 0.0 |
| MgO | 900 | Live SCF | 11.112577853675631 | 3.324478153032828e-05 | -0.0007796800905541801 |
| MgO | 900 | SCF + residual | 11.61047685591035 | 0.3297671785063425 | 0.4971193221441652 |
| GaN | 300 | FC2 | 15.753729014452862 | 0.0 | 0.0 |
| GaN | 300 | Live SCF | 15.753206953178628 | 0.0 | -0.0005220612742338204 |
| GaN | 300 | SCF + residual | 15.683816255866255 | 0.0 | -0.06991275858660728 |
| GaN | 600 | FC2 | 15.753728964134856 | -5.0318005762051143e-08 | 0.0 |
| GaN | 600 | Live SCF | 15.753234441768086 | 2.7488589458002366e-05 | -0.000494522366770056 |
| GaN | 600 | SCF + residual | 15.575972792984238 | -0.10784346288201618 | -0.1777561711506177 |
| GaN | 900 | FC2 | 15.753729113702592 | 9.924973021213646e-08 | 0.0 |
| GaN | 900 | Live SCF | 15.753258062404912 | 5.110922628404069e-05 | -0.0004710512976799919 |
| GaN | 900 | SCF + residual | 15.425351394586183 | -0.2584648612800713 | -0.3283777191164088 |

</details>

### MgO scaling and break-even time

Each size repeats the eight-atom conventional NIMS cell. The zero-training latent model uses `xl_bomd` without the learned head. Its anchor uses two symmetry-inequivalent sites, one central ±0.003 Å displacement pair per site, and one undisplaced reference. Cyclic rotations and lattice translations fill the remaining columns. There are five oracle calls per successful setup and zero during latent rollout.

Each model warmed up for two steps. The primary wall-clock interval starts after the initial force and ends at synchronized return from 20 oracle or 100 latent steps. The archive also records timing including initialization. We reset CUDA peak statistics for each measurement. MiB means `torch.cuda.max_memory_allocated() / 2**20` for the process including frame zero, resident model and trajectory storage. It excludes unused allocator reservations.

**Standard execution.** The full oracle ran out of memory (OOM) during rollout at 216 atoms after eight force calls including the initial evaluation. At 512 atoms it failed during warmup. The 512-atom anchor failed both on GPU and with CPU offload of saved tensors. Failure peaks only show allocation reached before an unsuccessful request. There is no valid elapsed time, completed peak or speedup for a failed rollout. The JSON preserves the original errors under `scaling_native`.

| Atoms | Model | ms/step | Peak MiB on success | Peak MiB before failure | Status |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 | Oracle | 993.5385663062334 | 13546.185546875 | — | ok |
| 64 | Latent | 25.161598697304726 | 174.24658203125 | — | ok |
| 216 | Oracle | — | — | 44549.42822265625 | oom |
| 216 | Latent | 24.59858790040016 | 256.01025390625 | — | ok |
| 512 | Oracle | — | — | 43990.54541015625 | oom |
| 512 | Latent | — | — | — | anchor_unavailable |

At 64 atoms the standard setup took 5.454052895307541 s. Its rollout speedup was 39.486305232769645× and continuous break-even was 0.0056321588366299484 ps. At 216 atoms setup took 10.154691278934479 s.

**GPU activation checkpointing.** We repeated the complete size series with all seven EqV3 blocks recomputed during backpropagation. Each parity pass uses its original Wigner rotation matrices. This changes memory use and wall time while retaining FP32, graph construction, weights and SCF settings. The latent integrator is unchanged. The following measurements and projections use this second protocol, recorded under `scaling`. Even latent timing varies between allocations, so the two runs do not isolate the timing effect of checkpointing.

| Displaced 64-atom seed | Abs. ΔE (eV) | Max abs. ΔF (eV/Å) | Force RMSE (meV/Å) | Max abs. ΔSCF coefficient |
| --- | ---: | ---: | ---: | ---: |
| 1729 | 0.0 | 5.960464477539062e-07 | 0.0002281371258221363 | 9.546056389808655e-09 |
| 1730 | 0.0 | 5.662441253662109e-07 | 0.0001980196326121224 | 7.450580596923828e-09 |

**Scope of the symmetry reduction.** At 64 atoms the relative Frobenius difference between the cubic residual Hessian and the archived translation-only result was 0.07444395372115352. The five-call construction is an approximation for this oracle. Only the scaling study uses it. The thermal ablation uses the original translation-only matrices.

![L40 step time, peak memory, throughput, setup time and projected speedup](outputs/paper_fig3_scaling_breakeven.png)

**Figure 3.** MgO supercell scaling on one NVIDIA L40. Navy triangles show the Full oracle (EqV3 checkpointing) and teal circles show latent MD. (a) Step time, (b) peak allocated GPU memory, and (c) throughput use logarithmic vertical axes. (d) Gray bars show measured symmetry-reduced anchor construction times. (e) Projected total speedup for 64 (solid blue), 216 (dashed orange) and 512 atoms (dash-dot purple). Oracle wall time divided by one anchor setup plus latent rollout assumes constant measured cost per step. The table gives the time at parity. Only completed measurements are shown. The oracle and anchor use GPU activation checkpointing in EqV3. Native oracle evaluation ran out of memory at 216 and 512 atoms. Native anchor setup also ran out of memory at 512 atoms.

| Atoms | Method | ms/step | atom·steps/s | Peak MiB | Status |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 | Oracle | 833.1924438476562 | 76.8129865706055 | 1455.07421875 | ok |
| 64 | Latent | 12.22806066274643 | 5233.863469043796 | 174.24658203125 | ok |
| 216 | Oracle | 2404.3243315070868 | 89.83812922801731 | 4579.80615234375 | ok |
| 216 | Latent | 13.060794845223427 | 16538.044013377577 | 256.01025390625 | ok |
| 512 | Oracle | 5641.65047518909 | 90.7535839470522 | 10681.63623046875 | ok |
| 512 | Latent | 16.26520909368992 | 31478.23043963389 | 436.04736328125 | ok |

| Atoms | Setup (s) | Setup calls | Rollout speedup (×) | Break-even (ps) |
| --- | ---: | ---: | ---: | ---: |
| 64 | 4.1715022996068 | 5 | 68.13774210214956 | 0.005081222017724528 |
| 216 | 11.766404308378696 | 5 | 184.0871371152723 | 0.004920580324159614 |
| 512 | 27.39176169782877 | 5 | 346.85385491771916 | 0.004869313016287236 |

**Projected speedup including one setup.** At 1 fs per step, a run of t ps takes 1000t steps. With setup S in seconds and per-step times O and L in milliseconds, speedup is tO/(S + tL) and continuous break-even is S/(O − L) ps when O > L. These projections assume fixed per-step costs and no reanchoring. At 512 atoms the projected setup-inclusive speedup is 129.23× at 1 ps and 341.11× at 100 ps. They exclude checkpoint loading and training.

| Atoms | 0.1 ps | 1 ps | 10 ps | 50 ps | 100 ps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 15.445769639672992 | 50.80577121233837 | 65.88996031123408 | 67.67599988978306 | 67.90608607587076 |
| 216 | 18.39225329782199 | 96.84235086817067 | 168.87341609550265 | 180.82897878679236 | 182.44351269634112 |
| 512 | 19.441710426342468 | 129.22679638334188 | 296.860455993416 | 335.55198958895585 | 341.10933266809457 |

### Reproduction and verification

Production used one NVIDIA L40 at a time with the ambient checkpoint, EqV3 and Eden SHA-256 checks enabled. The archive records references job `328039` on `node03`, scaling job `328052` on `node15`, ablation job `328055` on `node15`, recompute job `328061` on `node15`. The JSON includes model hashes, SCF settings, source hashes, per-stage oracle counts and paths to the raw files.

1. Run `python -B benchmarks/paper_ambient.py` locally with the ambient dependencies to build `benchmarks/paper_ambient.json`.
2. Use the [measured source snapshot](benchmarks/paper_run_sources.tar.gz) in a fresh work directory. Its `versions/` subdirectory retains earlier driver revisions for hash verification. Stage the benchmark JSON inputs, the two dependency source copies under `deps/`, `data/nims_phonondb/` and `outputs/*_ambient_nve.npz` under `/path/to/hpc_home/running/PxD_MD_World_paper/`. Run this command there for a fresh end-to-end calculation.

   ```bash
   source /opt/jhinno/unischeduler/etc/profile.unischeduler && jsub -q gpu -gpgpu 1 -n 8 -J mdpaper -o paper.out -e paper.err bash benchmarks/hpc/paper_bench.sh
   ```

3. The recorded run used the same command with `--stage references`, `--stage scaling`, `--stage ablation` and `--stage recompute` sequentially. All stages after the references requested node15 with `-m node15`. Only submit the next stage when its predecessor has exited successfully.
4. Sync `benchmarks/paper_benchmark_summary.json`, `outputs/paper_*.npz` and `outputs/paper_*.pt` back to the local checkout. Run `python -B benchmarks/verify_paper_archive.py` and then `python -B scripts/plot_paper_figures.py`. The PNGs are 17.78 cm wide at 600 dpi. Each embeds its caption and the source JSON SHA-256.

## Ambient-Pressure NIMS VASP PBE Benchmark (300 K)

[Interactive GaN viewer](outputs/gan_ambient_300k_interactive.html) · [GIF](outputs/gan_ambient_300k_md.gif) · [2 ps trajectory](outputs/gan_ambient_300k_md.extxyz) · [Benchmark JSON](benchmarks/ambient_nims_300k_benchmark.json)

![Wurtzite GaN in a 72-atom cell with the 300 K latent velocity spectrum and Γ-folded VASP PBE phonon density of states](outputs/gan_ambient_300k_preview.png)

A single NVIDIA L40 on `node23` ran job 327982 with PyTorch 2.5.1+cu121. The frozen FP32 `PxD-SCF-Hyd81-SADL.pt` model used the OMat24 EqV3 backbone and Eden readout. Its `best_joint.pt` SHA-256 is `a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2`. The run used the [staged NIMS PhononDB data](data/nims_phonondb/), with no new DFT calculations, fitting or re-anchoring.

**Across 340 NIMS frames, Hyd81 force RMSE ranged from 2.46 to 7.09 meV/Å.** The four 2 ps latent runs averaged 287.79–288.39 K and were 53.21–60.24× faster per step than the matched oracle checks, excluding anchor construction. Maximum absolute energy drift stayed below 0.027 meV/atom in all four latent runs. The largest position RMSE occurred in MgO, even though it had the lowest zero-shot RMSE.

**What the comparisons measure.** The force scores and harmonic spectra use VASP PBE as the reference. The 200-step trajectories use full Hyd81 as the reference, so they measure how accurately the fixed anchor reproduces the same model. Ambient pressure describes the NIMS equilibrium cells. MD kept these cells fixed and the table below reports the model's residual pressure.

### Hyd81 zero-shot forces against VASP PBE

The [training manifest audit](benchmarks/ambient_nims_training_overlap.json) found no NIMS entries in the Hyd81 hydride fine-tuning manifest. Zero-shot refers to that fine-tuning stage. The data history of every upstream pretrained component is outside this audit. Each crystal contributed all 85 frames, including its equilibrium frame. Scores pool all Cartesian components without offsets or force corrections. RMSE and MAE are in meV/Å.

| Crystal | Atoms | Components | Hyd81 RMSE | Hyd81 MAE | Hyd81 Pearson r | MultiSC train-split RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wurtzite-GaN | 72 | 18360 | 3.6399858077297664 | 2.6892369510087337 | 0.9980591112538517 | 2.5364426449554025 |
| wurtzite-AlN | 72 | 18360 | 5.1740736519703745 | 3.829404071624431 | 0.9970129853567548 | 2.8213313322527553 |
| wurtzite-SiC | 72 | 18360 | 7.085093813862749 | 5.259479270995467 | 0.9960550391608052 | 3.58131041669029 |
| rocksalt-MgO | 64 | 16320 | 2.45799495902953 | 1.3111851908429455 | 0.9980567720890718 | 2.50966619610217 |

**MultiSC has training-set overlap.** The optional EPC comparison used a frozen snapshot of the in-progress `PxD-EPC-MultiSC.pt` training run, SHA-256 `f42675c90e01517f476f4cd5503fa7de6f5a3d91302b63bb7b26681e9d260cd3`. All four extended XYZ files match the training files byte for byte. The MultiSC manifest assigns frames 0–84 in each file to the training split. The trainer samples a subset each epoch, so manifest membership alone cannot tell us which frames the snapshot had already seen. These scores do not establish zero-shot performance. Only Hyd81 supplied the oracle forces used for anchor construction and dynamics.

### Equilibrium and the one-time anchor

At the NIMS lattice vectors we solved for the symmetry-allowed relative sublattice height in wurtzite. Rocksalt has no internal free parameter. The listed force is the largest atomic force norm at the anchor. Pressure is the negative mean of the oracle's diagonal stresses. Central force differences at ±0.003 Å used a fixed EqV3 random seed of 42 per call. Pure lattice translations mapped 4 representative atoms to 72 sites in wurtzite and 2 to 64 in rocksalt. Each setup time includes the initial oracle evaluation and displacement calls. It excludes internal relaxation and four independent force calls used for validation.

| Crystal | Pressure (GPa) | Max force (eV/Å) | FD calls incl. reference | Setup (ms) | Lowest nonzero mode (THz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| wurtzite-GaN | -0.3401210308074951 | 1.2296921340748668e-05 | 25 | 16922.790832817554 | 3.072527084244443 |
| wurtzite-AlN | -0.6986740231513977 | 1.2419380254868884e-05 | 25 | 18567.421354353428 | 5.2601907670737855 |
| wurtzite-SiC | -0.7745133638381958 | 1.0602690053929109e-05 | 25 | 18571.42036408186 | 5.861741538271644 |
| rocksalt-MgO | -0.03182787448167801 | 3.4524691727710888e-06 | 13 | 8598.055340349674 | 5.232929834588372 |

The total Hessian supplies harmonic thermal coordinates. The Taylor term uses the total response minus the live SCF response so that electronic changes enter once. We projected out rigid translations and enforced pair symmetry in FP64. The total and residual matrices were exactly symmetric, including the residual after the FP32 cast used for dynamics. The acoustic sum rule (ASR) columns give the maximum absolute Cartesian block-row sum in eV/Å². The last two columns give relative errors in the predicted force derivative at ±0.004 Å for an independent site and a collective displacement.

| Crystal | Total ASR | Residual ASR (FP64) | Residual ASR (FP32) | Site FD error | Collective FD error |
| --- | ---: | ---: | ---: | ---: | ---: |
| wurtzite-GaN | 1.4210854715202004e-14 | 9.769962616701378e-15 | 9.080395102500916e-07 | 0.03429194332384155 | 0.07711235986463502 |
| wurtzite-AlN | 1.2656542480726785e-14 | 1.3322676295501878e-14 | 1.3499520719051361e-06 | 0.03253900500378251 | 0.07315325286753085 |
| wurtzite-SiC | 1.1546319456101628e-14 | 1.63202784619898e-14 | 8.25151801109314e-07 | 0.036814897518603916 | 0.109797702015691 |
| rocksalt-MgO | 3.774758283725532e-15 | 3.552713678800501e-15 | 4.5588240027427673e-07 | 0.07981353774652046 | 0.060774222174604854 |

Exact matrix symmetry after projection does not guarantee exact curvature. The unprojected total Hessians had relative antisymmetric norms ‖H − Hᵀ‖/‖H‖ of 5.3–7.2%. The independent force-derivative differences reach 11.0% for the collective displacement in SiC. The JSON preserves the raw and projected diagnostics.

### NVE dynamics at a 300 K start

Both integrators started at identical positions and velocities. Positions came from independent classical harmonic normal coordinates at 300 K (seed 812026), excluding the three translations. Maxwell–Boltzmann velocities (seed 2026) had zero center-of-mass momentum and were rescaled once to 300 K over 3N − 3 degrees of freedom. The unthermostatted temperature then fluctuated. Velocity Verlet used 1 fs steps. All materials used the same seeds. The 2,000-step `xl_bomd` run used one fixed anchor, zero rollout oracle calls and no learned residual. The SCF and PCG tolerances stayed at 2 × 10⁻⁶ with iteration limits 60 and 120.

CUDA-synchronized wall time includes the initial evaluation and excludes setup, trajectory export and offline scoring. Speedup divides ms/step for 200 full oracle steps (201 force calls) by ms/step for 2,000 latent steps. These are single-run measurements on a shared cluster.

| Crystal | Oracle ms/step | Latent ms/step | Rollout speedup (×) | Initial T (K) | Mean T (K), 2 ps | Max motion (Å) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wurtzite-GaN | 681.9743815809488 | 12.190403029322624 | 55.94354673430708 | 299.9999694824219 | 288.24892389315596 | 0.24319994449615479 |
| wurtzite-AlN | 728.8041757419705 | 12.107946962118149 | 60.19221739425876 | 300.0 | 287.9221271932393 | 0.20611616969108582 |
| wurtzite-SiC | 724.09214399755 | 12.019883215427399 | 60.24119627619884 | 300.0 | 287.7913363264657 | 0.19795723259449005 |
| rocksalt-MgO | 652.1725454553962 | 12.257360491901636 | 53.206605605365255 | 299.99993896484375 | 288.394054674018 | 0.27506405115127563 |

**Accuracy over 0–200 fs.** The position and path force RMSEs compare corresponding frames of the two free trajectories, including frame zero. The last column evaluates the latent force separately at each of the 201 oracle geometries. All three scores average over Cartesian components.

| Crystal | Position RMSE (Å) | Path force RMSE (meV/Å) | Same-geometry force RMSE (meV/Å) |
| --- | ---: | ---: | ---: |
| wurtzite-GaN | 0.010530348495351699 | 202.06616137244112 | 113.43332322947238 |
| wurtzite-AlN | 0.009656025656223994 | 224.42573458298983 | 113.22330959907345 |
| wurtzite-SiC | 0.009003214524620906 | 236.7557358355562 | 105.42462840324869 |
| rocksalt-MgO | 0.025415567227341427 | 263.6016033790039 | 101.3048391623136 |

**Total energy drift in meV/atom.** Final drift is 1,000 × (E(final) − E₀) / N, including kinetic energy. Maxima use the largest absolute departure from each trajectory's initial total energy.

| Crystal | Oracle final, 200 fs | Oracle max, 200 fs | Latent final, 200 fs | Latent max, 200 fs | Latent final, 2 ps | Latent max, 2 ps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wurtzite-GaN | -0.011867947048611112 | 0.01822577582465278 | -0.002543131510416667 | 0.006781684027777778 | 0.005086263020833334 | 0.016954210069444444 |
| wurtzite-AlN | -0.05001491970486111 | 0.05001491970486111 | -0.003390842013888889 | 0.011867947048611112 | 0.006781684027777778 | 0.026279025607638888 |
| wurtzite-SiC | -0.0016954210069444445 | 0.030517578125 | -0.003390842013888889 | 0.023735894097222224 | 0.017801920572916668 | 0.023735894097222224 |
| rocksalt-MgO | -0.014781951904296875 | 0.026226043701171875 | 0.006198883056640625 | 0.015735626220703125 | -0.003814697265625 | 0.015735626220703125 |

### 300 K velocity spectrum versus harmonic VASP PBE phonons

![Unit-area MD and harmonic spectra for the four NIMS crystals](outputs/ambient_nims_spectra.png)

**Comparison of thermal vibrations with the NIMS harmonic spectra.** Panels show (a) wurtzite GaN, (b) wurtzite AlN, (c) wurtzite SiC and (d) rocksalt MgO. The solid teal curves show the 300 K start MD velocity spectra. Orange gives the VASP PBE Γ-folded phonon DOS. Dashed blue lines with pale shading give the full-zone VASP PBE DOS. Open circles mark two competing SiC peaks. Densities in THz⁻¹ use the same 0.50 THz Gaussian broadening and unit-area normalization over 0–40 THz. The plot displays 0–30 THz with no frequency offsets. [Plotting script](scripts/plot_ambient_nims_spectra.py)

Phonopy 4.14.0 reconstructed the second-order force constants from the separate `phonon_displacements` in each phono3py YAML. These use six displacements of a 300-atom wurtzite cell or two of a 512-atom MgO cell. We used the traditional solver, two symmetrization iterations and the Gonze non-analytic correction from the supplied Born tensors and dielectric constants, with no limiting direction at Γ. These harmonic data never enter the Hyd81 anchor or its initial coordinates.

- **Γ-folded DOS** includes all primitive q points commensurate with the MD cell. That gives 18 points and 216 modes for each wurtzite, or 32 points and 192 modes for MgO, before removing three translations. This is the closest sampling match to the simulation.
- **Full-BZ DOS** uses symmetry weights on a Γ-centered 24 × 24 × 24 mesh. Repeating the calculation at 36 × 36 × 36 left the tabulated peaks unchanged at the 0.02 THz grid spacing.
- **MD VDOS** uses `compute_vdos(velocities, dt_fs=1.0)` on all 2,001 samples. We excluded DC and applied the same 0.50 THz Gaussian standard deviation to the MD power bins and harmonic lines. Each curve has unit area over 0–40 THz. Cosine similarity and Pearson r use that whole interval without alignment.

| Crystal | Γ-folded cosine | Γ-folded Pearson r | Full-BZ cosine | Full-BZ Pearson r |
| --- | ---: | ---: | ---: | ---: |
| wurtzite-GaN | 0.8289756104175268 | 0.7852867024928853 | 0.8276557720909312 | 0.7835201064752082 |
| wurtzite-AlN | 0.9458674020130103 | 0.9314561919377926 | 0.939256275638747 | 0.9255202429923067 |
| wurtzite-SiC | 0.9279820935330302 | 0.9095277531820576 | 0.9256958346572997 | 0.9099339716982472 |
| rocksalt-MgO | 0.9576948650808388 | 0.9425024803434219 | 0.948198183000441 | 0.9294322552652597 |

**Peak frequencies and shifts.** Frequencies and Δ are in THz. Δ equals MD minus the stated harmonic peak and percentages use that harmonic peak as denominator. Each band uses its strongest interior local maximum above 1% of the spectrum maximum. We split the bands at the midpoint of the folded three-lowest-branch and remaining-branch DOS maxima, capped at the highest acoustic frequency. The same windows apply to all three curves. The JSON retains the unrounded differences.

The labels are approximate where branches overlap, especially in MgO. The 2 ps record resolves roughly 0.5 THz even though the plotting grid is finer. **The shifts cannot isolate anharmonicity.** They also reflect model error, a single thermal draw, finite sampling and the stronger weighting of light atoms by unweighted velocities.

| Crystal and band | MD | Folded | Δ folded | Δ folded (%) | Full BZ | Δ full BZ | Δ full BZ (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wurtzite-GaN · acoustic | 4.84 | 4.78 | +0.06 | 1.2552301255230043 | 4.94 | -0.10 | -2.024291497975719 |
| wurtzite-GaN · optical | 16.74 | 16.54 | +0.20 | 1.2091898428053163 | 16.54 | +0.20 | 1.2091898428053163 |
| wurtzite-AlN · acoustic | 8.08 | 8.04 | +0.04 | 0.49751243781095683 | 7.74 | +0.34 | 4.392764857881135 |
| wurtzite-AlN · optical | 19.46 | 19.32 | +0.14 | 0.7246376811594232 | 19.46 | +0.00 | 0.0 |
| wurtzite-SiC · acoustic | 13.16 | 9.3 | +3.86 | 41.50537634408601 | 9.36 | +3.80 | 40.59829059829061 |
| wurtzite-SiC · optical | 22.6 | 22.52 | +0.08 | 0.3552397868561361 | 22.68 | -0.08 | -0.3527336860670119 |
| rocksalt-MgO · acoustic | 10.44 | 10.58 | -0.14 | -1.3232514177693815 | 8.28 | +2.16 | 26.086956521739133 |
| rocksalt-MgO · optical | 11.96 | 12.1 | -0.14 | -1.15702479338842 | 11.8 | +0.16 | 1.3559322033898316 |

**Two cases where the peak choice matters.** In SiC the two marked MD peaks at 9.22 and 13.16 THz reach 14.87% and 14.90% of the global maximum. The 13.16 THz peak is slightly taller, so the fixed rule selects it. The resulting +3.86 THz difference from 9.30 THz compares different features. The nearby 9.22 THz maximum gives −0.08 THz (−0.86%) versus the folded reference. In MgO the same 10.44 THz MD peak differs by −0.14 THz from the folded maximum and +2.16 THz from the full-zone maximum. All candidate peaks are in the JSON.

### Reproduction and audit

1. From the project root, run `python benchmarks/ambient_spectra.py` with Phonopy 4.14.0, PyYAML, NumPy and ASE. This creates `.scratch/ambient_reference.json`.
2. Stage the reference, `data/nims_phonondb/`, `src/`, the benchmark Python files and [scheduler script](benchmarks/hpc/ambient_nims_300k.sh) at `/path/to/hpc_home/running/PxD_MD_World_ambient`. Use copies of the two upstream source trees under `deps/`. For the optional audit place the frozen snapshot in `.scratch/PxD-EPC-MultiSC.pt`.
3. Submit [the driver](benchmarks/run_ambient_nims_300k_bench.py) from that remote directory with the command below. It uses the `mlip-gpu-env` Python interpreter with the Fairchem environment's additional packages. Keep only one benchmark job active.

   ```bash
   source /opt/jhinno/unischeduler/etc/profile.unischeduler && jsub -q gpu -gpgpu 1 -n 8 -J nims300 -o ambient.out -e ambient.err < benchmarks/hpc/ambient_nims_300k.sh
   ```

4. Copy the completed JSON, GaN extended XYZ, and `outputs/*_ambient_nve.npz`, `*_hyd81.npz` and `*_epc.npz` files back to their local paths. Run [`python benchmarks/verify_ambient_archive.py`](benchmarks/verify_ambient_archive.py) to check hashes, scores, modes, NVE trajectories and spectra locally.
5. Run `python scripts/plot_ambient_nims_spectra.py` to regenerate the four-panel comparison. Run [`python scripts/render_ambient_gan_animation.py`](scripts/render_ambient_gan_animation.py) with ASE, NumPy, Matplotlib and Pillow. The 1400 × 800 GIF shows every fifth frame at 20 fps with 3× displacements. The offline viewer retains all frames and offers physical displacement scale and both harmonic references. The multipole trace is the Frobenius norm of the converged electronic shift.

## H₃S upgrade verification at 300 K

[Comparison JSON](benchmarks/v020_h3s_upgrade_benchmark.json) · [Baseline and scoring](benchmarks/v020_baseline.py) · [Upgrade driver](benchmarks/run_v020_h3s_upgrade.py) · [CPU verification](benchmarks/verify_v020_h3s.py)

**The upgrade removed the instantaneous jumps in all eight NVT transitions and reduced rollout oracle calls by 55.6%.** The largest finite-step work error fell by a factor of 36.5. Accuracy regressed on both the NVT spot checks and the shared NVE test geometries. The results support smoother transitions in this cell. They do not establish a general improvement in force prediction.

Job 328064 ran both versions and the full reference sequentially on one NVIDIA L40 at `node02` with PyTorch 2.5.1+cu121. The scheduler requeued the same job during initial setup on a busy node. All reported measurements come from the complete run on `node02`. The frozen FP32 Hyd81 oracle gave **188.56224060058594 GPa** for the eight-atom cubic cell at 3.00 Å. All 21 nontranslational modes were stable. Each FD build used 49 calls at ±0.001 Å. The SCF and PCG tolerances remained $2\times 10^{-6}$ with 60 and 120 iterations respectively.

### 2 ps NVT with re-anchoring

Both versions started at equilibrium with the same COM-free 300 K Maxwell draw (seed 2026). BAOAB used 4,000 steps of 0.5 fs, a 300 K bath, friction 0.05 fs⁻¹ and noise seed 2027. Both used XL prediction, a 0.35 Å displacement radius and a 0.30 Å return radius. The original policy cached equilibrium and switched immediately. The upgrade checked every step with a 0.68 Å skin, a minimum-distance ratio of 0.78, a 12-anchor cache and a 0.055 Å blend width.

| Measured quantity | [v0.1.0 hard switch](outputs/v020_before_nvt.npz) | [v0.2.0 smooth switch](outputs/v020_after_nvt.npz) |
| --- | ---: | ---: |
| Mean temperature (K) | 301.9842105132286 | 297.87557830085933 |
| Temperature SD (K) | 98.35224862255028 | 94.84976886473595 |
| Maximum H displacement (Å) | 0.474592661760137 | 0.3694210878962463 |
| Frames beyond 0.35 Å | 114 | 15 |
| Closest pair (Å) | 1.2546939386686213 | 1.2124089273284548 |
| Mean H–S length (Å) | 1.5066818660174928 | 1.5054179177874223 |
| Mean H MSD (Å²) | 0.023756323507093932 | 0.02173213191098106 |
| New anchors | 9 | 4 |
| Cache hits | 9 | 4 |
| Rollout oracle calls | 441 | 196 |
| Maximum absolute switch jump (meV/atom) | 31.487345695495605 | 0 |
| Maximum atomwise force jump (eV/Å) | 1.6343239545822144 | 0 |
| Maximum absolute work error (meV/atom) | 30.24047819409799 | 0.8295536089264026 |
| Median absolute work error (meV/atom) | 0.0011614916656927082 | 0.0006852613138588412 |
| Audit energy RMSE (meV/atom) | 2.9467531150665196 | 3.3810410737690186 |
| Audit force RMSE (meV/Å) | 121.46256035434176 | 138.70049672783665 |
| ms/step | 139.5208805464208 | 90.98205175995827 |

Three builds followed changes in periodic connectivity and one followed a radius crossing. Four cache hits restored equilibrium. At step 3,257, directly replacing the active model would have changed the energy by 18.987059593200684 meV/atom. The blend began with zero jump and reached the new expansion at step 3,262. The table separates these same-position differences from the per-step work error $|\Delta E_{\rm pot} + (F_t+F_{t+1})\cdot\Delta R/2|/N$. The largest residual work error occurred at step 3,267, at the end of the return transition.

The temperature statistics include frame zero. Each NVT audit covers 22 full-oracle checks on that trajectory, one every 100 fs plus the largest excursion. The two trajectories visit different geometries. Timings include all in-trajectory builds and exclude initialization, training and post-run scoring.

### 500 fs NVE with thermal coordinates and velocities

The earlier NVE test below started at equilibrium and transferred much of its initial kinetic energy to vibrations. For this comparison we populated all 21 internal modes (seed 1002026) and used the same velocities as in NVT. The harmonic potential and kinetic energy were each set to $21 k_B(300\,\mathrm K)/2$ (about 0.271446 eV per cell). The three runs shared initial positions and velocities, with initial kinetic temperature 299.9999694824219 K. A microcanonical trajectory has no thermostat to enforce a 300 K time average.

| Measured quantity | [v0.1.0](outputs/v020_before_nve.npz) | [v0.2.0](outputs/v020_after_nve.npz) | [Full oracle](outputs/v020_oracle_nve.pt) |
| --- | ---: | ---: | ---: |
| Mean temperature (K) | 320.0236988582097 | 319.27896002313116 | 325.91167882867865 |
| Maximum excursion from equilibrium (Å) | 0.2964221905539032 | 0.32073080181679303 | 0.3348882383675854 |
| Closest pair (Å) | 1.2710055634279231 | 1.2327625769773691 | 1.2712242947836223 |
| Force RMSE (meV/Å) | 124.84235401333615 | 137.45467935586115 | 0 |
| Energy RMSE (meV/atom) | 2.400285669941382 | 2.6776589988881625 | 0 |
| Position RMSE (Å) | 0.09769457791361932 | 0.10294447252768586 | 0 |
| Final drift (meV/atom) | -0.0171661376953125 | -0.027894973754882812 | 0.05829334259033203 |
| Maximum absolute drift (meV/atom) | 0.13530254364013672 | 0.11742115020751953 | 0.1226663589477539 |
| VDOS Pearson r | 0.5571535565504485 | 0.5087608277993608 | 1 |
| Dominant peak (THz) | 53.946053946053944 | 52.947052947052946 | 21.978021978021978 |
| Rollout oracle calls | 0 | 0 | 1001 |
| ms/step | 40.804243206977844 | 44.55740451812744 | 786.9779333844781 |
| Speedup (×) | 19.28666902097816 | 17.66211344433918 | 1 |

Velocity Verlet took 1,000 steps of 0.5 fs. Neither latent NVE run switched anchors. The table scores energy and force at all 1,001 oracle positions with the equilibrium expansion and no fitted offset. Motion, drift and unweighted velocity spectra come from the three independent trajectories. The peak drift magnitude decreased, while the absolute final drift, force, energy and position errors increased. VDOS correlation declined and both latent spectra missed the dominant oracle peak.

### Training, validation and extrapolation

The baseline loaded the [archived 16-channel head](outputs/hyd81_residual.pt) fit to 50 independent 300 K frames for 50 updates. Its weights were verified by SHA-256. The [new 32-channel head](outputs/v020_residual.pt) used a fixed wall with $\alpha=0.85$ and strength 40 eV. Its [256 independent frames](outputs/v020_training.npz) comprised 192 harmonic draws at 150, 300 and 450 K, 32 amplified draws (1.45×) and 32 compressed pairs (0.82× reference separation). No sampled geometry matched the oracle NVE or upgraded NVT trajectory at the $10^{-6}$ Å RMS threshold.

Stage 1 used Adam with 205 training frames and 51 held out. Epoch 8 had the lowest validation loss across the initial parameters and eight epochs of 13 minibatches each. Stage 2 used six 300 K training starts, four differentiable 0.5 fs steps each and five Adam updates. The errors below describe the indicated validation or training sets. The JSON includes all per-epoch metrics, indices, seeds, loss weights and timings.

| Metric | Initial | Selected or final |
| --- | ---: | ---: |
| Stage 1 validation loss | 0.6168358325958252 | 0.2652212977409363 |
| Stage 1 validation energy RMSE (eV/atom) | 0.04968200996518135 | 0.017543505877256393 |
| Stage 1 validation force RMSE (eV/Å) | 0.6082808375358582 | 0.4841940104961395 |
| Stage 2 training position RMSE (Å) | 0.0046079750172793865 | 0.004563339054584503 |
| Stage 2 training velocity RMSE (Å/fs) | 0.004626463167369366 | 0.004585354123264551 |

**Fixed-anchor extrapolation remains unreliable.** On [archived frame 3,698](outputs/fixed_anchor/hyd81_md.npz), at a maximum displacement of 0.8107737302780151 Å, the signed energy error changed from -361.1544370651245 to +1083.2411050796509 meV/atom. The old artificial well became a larger positive error. The closest pair was 1.3013 Å away and the wall contributed exactly 0 eV. The adaptive NVT run stayed far closer to equilibrium. This probe illustrates why a short-range wall alone cannot control large-displacement extrapolation.

### Reproducing this comparison

Keep `PxD_MD_World_v010` intact under `/path/to/hpc_home/running/`, including its original source, dependencies, archived JSON, 16-channel checkpoint and fixed-anchor trajectory. In a separate working directory stage the v0.2.0 `src/` tree, the two drivers linked above, `benchmarks/run_hyd81_300k_gpu_bench.py`, `benchmarks/hyd81_metrics.py` and the [wrapper](benchmarks/hpc/v020_h3s.sh). Submit once from that directory.

```bash
source /opt/jhinno/unischeduler/etc/profile.unischeduler && jsub -q gpu -gpgpu 1 -n 8 -J pxd_v020 -o run.out -e run.err < benchmarks/hpc/v020_h3s.sh
```

Copy `benchmarks/v020_h3s_upgrade_benchmark.json` and `outputs/v020_*` back to matching paths. Run `python -B benchmarks/verify_v020_h3s.py` on the local checkout. This checks hashes, common initial conditions, trajectory statistics, switch accounting, sample separation and checkpoint selection. The full-oracle force evaluations require the GPU environment to repeat.

## Production Hyd81 GPU Benchmark (300 K)

The following measurements are the historical v0.1.0 experiments. Use the preceding tables for the matched upgrade comparison.

[Measured JSON](benchmarks/hyd81_300k_gpu_benchmark.json) · [Interactive 3D viewer](outputs/h3s_hyd81_300k_interactive.html) · [Looping GIF](outputs/h3s_hyd81_300k_md.gif) · [High-resolution snapshot](outputs/h3s_hyd81_300k_preview.png) · [2 ps trajectory](outputs/h3s_hyd81_300k_md.extxyz)

Job 327974 ran the frozen `PxD-SCF-Hyd81-SADL.pt` model (EqV3, EdenGNN and VariationalMultipoleSCF) in FP32 on an NVIDIA L40 at `node23` with PyTorch 2.5.1+cu121. Its SHA-256 is `a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2`. All accuracy measures below use this same oracle as the reference. CUDA reductions can vary slightly across runs.

**The learned correction lowered force RMSE by 16.65% and potential energy RMSE by 55.74%** relative to the harmonic model. It increased the VDOS correlation, but the strongest peak moved one frequency bin away from the oracle and position RMSE rose by 3.07%. The residual rollout was 19.64× faster than the oracle. Charging the anchor, label collection and training to this single 500 fs rollout reduces that ratio to 1.93×.

### Fixed-cell H₃S

The 8-atom cubic $Im\bar{3}m$ cell at $a=3.00$ Å gave **188.56224060058594 GPa** from $-\mathrm{Tr}(\sigma)/3$ with `compute_stress=True`. ASE LBFGS met the 0.001 eV/Å criterion at step 0 with a maximum force of 9.49584375575796e-07 eV/Å. All 21 non-translational eigenvalues of the mass-weighted cell Hessian were positive, spanning 0.2570122214319239 to 10.64813565341262 eV/(Å² amu). This checks the simulated periodic cell at the reference geometry.

The shared anchor took **25837.27740496397 ms** and 49 full force calls. The central force differences used ±0.001 Å, with the EqV3 edge-frame RNG reset to seed 42 on each call. Repeating the lowest, middle and highest mode directions at half step gave relative curvature-vector errors of 0.0019393253707805569, 0.0005237888631140347, 0.000985794516141559. At 0.03 Å along the normalized highest mode the projected force was -0.32591742277145386 eV/Å and the negative central energy derivative was -0.32520291209220886 eV/Å. These nine validation calls are separate from setup. SCF and implicit PCG retained the checkpoint's 2 × 10⁻⁶ tolerances and 60 and 120 iteration limits respectively.

### Independent training and NVE test

Before generating the test trajectory, the GPU job drew **50 independent 300 K harmonic snapshots** using Gaussian normal coordinates with variance $k_B T / \lambda$ on the 21 modes (seed 812026). The frozen oracle labeled each snapshot once. The 16-channel `EquivariantAnharmonicResidual` used full-batch Adam with cosine decay from 0.02 for 50 updates. The loss was 100 times the per-atom energy MSE plus the Cartesian force MSE in eV and Å. Only training loss determined the saved epoch (50). Label collection took 39.135930098593235 s and fitting took 160.6866132169962 s. The [training data](outputs/hyd81_training.npz) and [frozen residual](outputs/hyd81_residual.pt) are archived.

The split check compared all 50,050 training–test geometry pairs. **0 overlaps** were found within 1e-06 Å Cartesian RMS. The closest pair was 0.04297982434891101 Å apart. The shared equilibrium and its finite differences belong to anchor construction.

All NVE trajectories started at the same relaxed positions with identical Maxwell–Boltzmann velocities (seed 2026), COM motion removed and one rescaling to 300 K over 21 degrees of freedom. Initial temperature was 299.9999694824219 K. Each run took 1,000 velocity Verlet steps of 0.5 fs. Starting with no thermal displacements lets kinetic energy flow into vibrations, so the NVE mean temperature can differ from 300 K.

| 500 fs NVE | [Full oracle](outputs/h3s_hyd81_300k_oracle_nve.extxyz) | [Harmonic Taylor](outputs/h3s_hyd81_300k_harmonic_nve.extxyz) | [Equivariant residual](outputs/h3s_hyd81_300k_residual_nve.extxyz) |
| --- | ---: | ---: | ---: |
| Oracle calls | 1001 | 0 | 0 |
| Reanchors | 0 | 0 | 0 |
| Wall time (ms) | 482839.70937877893 | 12959.210716187954 | 24580.338798463345 |
| ms/step | 482.83970937877893 | 12.959210716187954 | 24.580338798463345 |
| Rollout speedup (×) | 1.0 | 37.2584195097346 | 19.64333011589588 |
| Force RMSE (meV/Å) | 0.0 | 68.82581685952708 | 57.36892411404575 |
| Force MAE (meV/Å) | 0.0 | 45.9961724892582 | 38.38359557850405 |
| Potential energy RMSE (meV/atom) | 0.0 | 2.0603072466386694 | 0.9118514118206338 |
| Final total energy drift (meV/atom) | 0.06008148193359375 | 0.0438690185546875 | 0.018835067749023438 |
| Max absolute drift (meV/atom) | 0.08285045623779297 | 0.07653236389160156 | 0.07462501525878906 |
| VDOS Pearson r | 1.0 | 0.5576034844922216 | 0.6877090124978016 |
| Peak (THz) | 23.976023976023974 | 23.976023976023974 | 24.975024975024972 |
| Peak error (THz) | 0.0 | 0.0 | 0.999000999000998 |
| Position RMSE (Å) | 0.0 | 0.08155595725013141 | 0.08406235573178088 |
| Max H displacement (Å) | 0.25766341357912204 | 0.3020005706419762 | 0.2494736882368105 |
| Mean temperature (K) | 153.50652541885606 | 150.3273506888619 | 157.91464511593142 |

Both latent runs use `xl_bomd` with the same anchor. [Force and potential energy predictions](outputs/hyd81_reference_frame_scores.npz) were scored on **all 1,001 oracle geometries** outside the timers, with no fitted offset. Position errors, maximum unwrapped H excursions, total energy changes from frame zero and VDOS use each method's own trajectory. The VDOS uses all velocity channels, zero-padded to 2,002 samples, with Pearson correlation over every positive-frequency bin and no alignment. The peak bin spacing is 0.9990009990009989 THz. GPU wall times include the initial evaluation and CUDA synchronization. Speedups exclude setup, fitting, scoring and export.

### 2 ps Langevin production trajectory

The first [fixed-anchor run](benchmarks/fixed_anchor/hyd81_300k_gpu_benchmark.json) held a mean of 298.0684930429075 K but left the sampled region. The largest training displacement was 0.38183016 Å. From step 2,661 onward, at least one atom remained more than 0.5 Å from equilibrium. At 1.4 ps an [independent oracle check](benchmarks/fixed_anchor/hyd81_nvt_audit.json) found an energy error of -351.8131971359253 meV/atom. Treat the late displacement as model extrapolation. The [original trajectory](outputs/fixed_anchor/h3s_hyd81_300k_md.extxyz) is preserved for diagnosis.

Job 327979 repeated only NVT with the same frozen head, initial velocities and thermostat seed. The final [2 ps archive](outputs/hyd81_md.npz) uses a 0.35 Å reanchor trigger. Each excursion beyond both the active and equilibrium radii builds a new local FD anchor at the current coordinates. The integrator reuses the equilibrium anchor on returning within 0.30 Å, or when leaving a local anchor within 0.35 Å of equilibrium. Switching preserves nuclear positions and velocities, resets XL history and may change the local potential energy discontinuously. The JSON records each event. The restored equilibrium model uses the same geometry and a new FP32 anchor built in 26071.887016296387 ms.

The trained residual ran 4,000 BAOAB steps at 0.5 fs with a 300 K bath, friction 0.05 fs⁻¹ and seed 2027. Across all 4,001 frames the temperature was **301.98668977660674 ± 98.35332402717412 K** (mean ± population standard deviation). The rollout took 348166.6445657611 ms (87.04166114144027 ms/step) including 441 oracle calls for 9 new anchors and 9 cached returns. The timer excludes the initial build and post-run validation. Displacements below are measured from equilibrium. The largest H displacement was 0.47460348405495506 Å and 114 frames exceeded 0.35 Å for any atom.

- The two nearest periodic S images per H gave 48,012 H–S lengths with mean 1.5066818460451559 Å and standard deviation 0.07619223253042831 Å. The range was 1.265559652941802–1.798616390063128 Å.
- The unwrapped H mean-square displacement from frame zero averaged 0.023756120717005086 Å² and ended at 0.030264226123267027 Å².
- The SCF shift Frobenius norm averaged 0.19624480514251064 with standard deviation 0.0010658927030232836, spanning 0.1947707235813141–0.20389564335346222. The JSON includes the H–S histogram and full H MSD series.

The [final oracle checks](benchmarks/hyd81_nvt_audit.json) used 22 extra calls outside the rollout, covering 100 fs intervals and the largest excursion. Comparing just the 21 regularly spaced frames of each run, the energy RMSE changed from 193.06508139215444 to 2.9386545134600057 meV/atom and force RMSE from 531.1655900302375 to 121.28362615208889 meV/Å. Each run was checked at its own geometries. The final check set includes the equilibrium anchor and a rebuild at step 3,400. These spot checks cannot establish accuracy at every step. The first audit motivated reanchoring. Both runs used the same frozen weights.

### CaH₆ scaling check

[Job 327978](benchmarks/hyd81_cah6_scaling.json) used the same GPU model for a 14-atom cubic cell at 3.4276589176021077 Å. The lattice parameter was chosen by solving for 185 GPa with the oracle and the fixed-cell LBFGS result gave 185.00083923339844 GPa. All 39 non-translational modes were stable. With the same 300 K initialization protocol over 200 NVE steps, the oracle took 636.5665042027831 ms/step and harmonic Taylor took 15.550740845501423 ms/step (40.93480243334719×, zero rollout oracle calls). Its 85-call anchor took 54765.459448099136 ms. The harmonic force RMSE was 71.33183341092086 meV/Å. This is a second system and a shorter interval, so the comparison also reflects composition and run length.

### Reproduction

Run `python -B benchmarks/verify_hyd81_archive.py` locally to check the archived hashes and independently recompute the metrics with NumPy. It requires the source files, local Hyd81 checkpoint, benchmark JSON and archived outputs. The verification uses no GPU.

For a fresh run, stage `src/`, `benchmarks/*.py` and the [job wrapper](benchmarks/hpc/hyd81_300k.sh) with their relative paths in `/path/to/hpc_home/running/PxD_MD_World_v010/`. Keep previous results in a separate directory. Copy the two read-only dependency source trees to `deps/PxD-World/src` and `deps/PxD-TransJEPA/src` there. The [driver](benchmarks/run_hyd81_300k_gpu_bench.py) uses the cluster checkpoint paths and checksums and the [metrics module](benchmarks/hyd81_metrics.py) scores saved frames outside the rollout timer. The wrapper checks CUDA and imports on the allocated node. This run used `/path/to/hpc_home/running/eqv3_nep_v1/venv/bin/python` because the base environment lacked `torch_scatter`.

```bash
cd /path/to/hpc_home/running/PxD_MD_World_v010
source /opt/jhinno/unischeduler/etc/profile.unischeduler && jsub -q gpu -gpgpu 1 -n 8 -J pxd_md_300k -o run.out -e run.err < benchmarks/hpc/hyd81_300k.sh
```

Wait for each job to finish successfully before submitting the next. Run the [NVT checks and CaH₆ driver](benchmarks/run_hyd81_cah6_scaling.py) second and the [reanchored NVT driver](benchmarks/run_hyd81_reanchored_nvt.py) third. For each, replace only `run_hyd81_300k_gpu_bench.py` on the last line of a copy of the wrapper with that driver's filename. Use a distinct pair of scheduler logs per submission. These measurements used `-m node23`. The third driver preserves the first run under `fixed_anchor/`, replaces the main NVT outputs and repeats the [oracle checks](benchmarks/audit_hyd81_nvt.py). The main JSON counts production and initialization force calls. The two audit files and CaH₆ report account for their own calls separately.

After completion, copy the benchmark JSON files and the Hyd81 files in `outputs/` back to the same relative paths, including both `fixed_anchor/` subdirectories. Run `python -B scripts/render_hyd81_300k_animation.py` locally with NumPy, ASE, Matplotlib and Pillow. The GIF samples the residual NVE trajectory every 2 fs at 20 fps with 2× visual displacements. Observables use the physical coordinates. The offline viewer includes every frame of all four trajectories and supports 1× and 2× displacement scales.

## Measured benchmark

The [machine-readable report](benchmarks/latent_md_benchmark.json) compares 500 unconstrained NVE steps in each cell. The standalone model uses seed 42 and float64. Both structures have unstable modes under these random weights. To keep the motion in the local regime, the benchmark excites one stable vibration per cell. Every method uses exactly the same initial velocities and coordinates. The velocities are recorded in the JSON. No projection onto the chosen mode occurs during propagation.

| System | Cell | Initial velocity pattern in Å/fs | Time step | Duration |
| --- | --- | --- | ---: | ---: |
| H₃S | 8-atom $Im\bar 3m$, $a=3.10$ Å | Four H atoms move along $x$ at $\pm0.001$ | 0.5 fs | 250 fs |
| MgB₂ | 6-atom $1\times1\times2$, $a=3.086$ Å, $c=3.524$ Å before doubling | The two B sublattices move along $z$ at $\pm0.0002$ | 2 fs | 1000 fs |

The longer MgB₂ interval resolves its slower oscillation. VDOS correlations and peak agreement characterize the excited modes at this resolution. They do not establish a full thermal phonon spectrum or accuracy against experiment. Longer runs can amplify unstable modes even from numerical noise.

The run used four PyTorch CPU threads on an Intel Core i7-9700 under Windows 11 with Python 3.12.3, PyTorch 2.12.1+cpu, ASE 3.29.0 and the existing e3nn 0.4.4 installation. The checkout used the source paths above. A normal dependency-resolving install follows PxD-World's newer e3nn requirement. Wall times are single measurements on a shared machine. Some verification work ran concurrently with the full oracle. Timings will vary with load.

### Reading the measurements

- Construction uses one reference call plus two force calls for each Cartesian coordinate at an FD offset of 0.0001 Å. Both latent modes reuse the same anchor. Rollout counts include frame zero, so the full oracle makes 501 calls. The average SCF iteration count excludes frame zero.
- Milliseconds per step equal total rollout time divided by 500. Rollout speedup divides full-oracle time by latent rollout time. The setup-inclusive speedup charges the entire anchor cost to each latent run separately.
- Final drift is $1000(E_{500}-E_0)/N$ in meV/atom. Maximum drift uses the largest absolute departure from $E_0$. Both use total kinetic plus potential energy.
- Pearson correlation uses every positive-frequency power bin of the velocity spectrum against the full oracle, with no frequency alignment. Peak error is the absolute difference between the strongest positive-frequency bins. A zero error means the peaks share a bin. Position RMSE averages over frames, atoms and Cartesian components.

### One-time setup

| Cell | Oracle force calls | Anchor time (ms) |
| --- | ---: | ---: |
| H₃S | 49 | 64230.151900002966 |
| MgB₂ | 37 | 20654.012099985266 |

### Rollout work

| Cell | Method | Oracle force calls | Reanchors | SCF iterations/step |
| --- | --- | ---: | ---: | ---: |
| H₃S | oracle | 501 | 0 | 5.0 |
| H₃S | warm_scf | 0 | 0 | 1.974 |
| H₃S | xl_bomd | 0 | 0 | 1.996 |
| MgB₂ | oracle | 501 | 0 | 4.0 |
| MgB₂ | warm_scf | 0 | 0 | 1.772 |
| MgB₂ | xl_bomd | 0 | 0 | 1.77 |

### Wall time and speedup

| Cell | Method | Total ms | ms/step | Speedup (×) | With setup (×) |
| --- | --- | ---: | ---: | ---: | ---: |
| H₃S | oracle | 679415.900299995 | 1358.83180059999 | 1.0 | — |
| H₃S | warm_scf | 13871.171499980846 | 27.742342999961693 | 48.98042680107683 | 8.699159895415239 |
| H₃S | xl_bomd | 13060.230600007344 | 26.120461200014688 | 52.02173844461927 | 8.790432629828224 |
| MgB₂ | oracle | 297732.4035000056 | 595.4648070000112 | 1.0 | — |
| MgB₂ | warm_scf | 10658.349000004819 | 21.316698000009637 | 27.934195389911796 | 9.508462250714778 |
| MgB₂ | xl_bomd | 10078.953999996884 | 20.157907999993768 | 29.540010153841127 | 9.687721078772755 |

### Energy conservation and motion

| Cell | Method | Final drift (meV/atom) | Max absolute drift (meV/atom) | Max motion (Å) | Position RMSE (Å) |
| --- | --- | ---: | ---: | ---: | ---: |
| H₃S | oracle | 3.3042396596627555e-07 | 9.483406400445649e-06 | 0.013124270034542942 | 0.0 |
| H₃S | warm_scf | 5.347382606157858e-07 | 9.519276512881536e-06 | 0.013099835786974193 | 0.00012038450123819124 |
| H₃S | xl_bomd | 5.347382675546797e-07 | 9.51927651982043e-06 | 0.013099835786968737 | 0.00012038450123562296 |
| MgB₂ | oracle | 2.7645915926891953e-06 | 2.9114848402548668e-06 | 0.014347080074802676 | 0.0 |
| MgB₂ | warm_scf | 2.8828224899838753e-06 | 2.931572216461712e-06 | 0.014279561996243473 | 0.00027028538801214394 |
| MgB₂ | xl_bomd | 2.8828224899838753e-06 | 2.931572216461712e-06 | 0.014279561996243473 | 0.00027028538801248704 |

### VDOS agreement

| Cell | Method | Pearson r | Peak (THz) | Peak error (THz) |
| --- | --- | ---: | ---: | ---: |
| H₃S | oracle | 1.0 | 11.976047904191617 | 0.0 |
| H₃S | warm_scf | 0.9998888891028684 | 11.976047904191617 | 0.0 |
| H₃S | xl_bomd | 0.9998888891028688 | 11.976047904191617 | 0.0 |
| MgB₂ | oracle | 1.0 | 1.996007984031936 | 0.0 |
| MgB₂ | warm_scf | 0.9996032271826478 | 1.996007984031936 | 0.0 |
| MgB₂ | xl_bomd | 0.9996032271826459 | 1.996007984031936 | 0.0 |

## Superfluid ⁴He · CS-LWM Milestone 2

`pxd_md_world.superfluid` compresses each field to one complex channel with a U(1)-equivariant autoencoder. [GPU job 328053](benchmarks/superfluid_he4_cslwm_benchmark.json) used FP64 on one NVIDIA L40. Each dimension had 16 independent training movies and eight held-out movies. Starting from contact repulsion, we fit radial kinetic, density and impurity terms and a local cubic from frame differences, then refined them with four-step rollouts and force matching. The Ag pair well was fixed. The reference is a calibrated model of helium.

| Fine → latent | Fewer amplitudes | Held-out density / current error | Maxon / roton (Å⁻¹) | Landau speed | Propagation speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 192² → 64² × 1 | 9× | 0.151% / 2.63% | 1.101 / 1.929 | 58.19 m/s | 12.67× |
| 72³ → 24³ × 1 | 27× | 0.291% / 3.27% | 1.100 / 1.932 | 58.49 m/s | 67.56× |

All held-out vortex crossings matched at plaquette resolution. Timings compare 1 fs oracle and 15 fs latent steps over equal physical time, excluding setup and decoding, for one free atom in 2D and six cooled atoms in 3D.

The oracle Landau speed was 58.11 m/s. Both solvers shed detached vortex pairs at 120 m/s. At 35 m/s, mean drag over the last 25.2 ps was −0.19, 5.51 and 7.43 µeV/Å for oracle, CS-LWM and baseline respectively. CS-LWM overpredicted subcritical drag. Over 3,000 free steps the largest sampled relative number drift was 1.26 × 10⁻¹⁶ versus 2.14 for the baseline. CS-LWM energy trended down by 4.52 × 10⁻⁵ relative. In single SPGPE runs, the dipole persisted at 0 K and disappeared at 1.6 and 1.95 K.

In 3D, the oracle pinning energy was −0.400 meV. The 15 ps radial RMSE was 0.432 Å. Over 120 ps, up to three atoms approached within 1.5 Å of the tracked filament. The largest captured cluster was a dimer. No six-atom wire formed. Some slices lost positive winding from 93.6 ps onward.

[Figure](outputs/superfluid_he4_cslwm_summary.png) · [Animation](outputs/superfluid_he4_vortex_pinning.gif) · [Snapshots](benchmarks/superfluid_he4_snapshots.npz) · [Checkpoints](outputs/superfluid_he4_models/)

Run `python benchmarks/verify_superfluid_archive.py` to audit the data and `python scripts/render_superfluid_he4_results.py` to render them. The [benchmark](benchmarks/run_superfluid_he4_cslwm_bench.py) supports `--fast-cpu` in a separate scratch directory.

## Milestone 2.5 Ablation

[L40 job 328083](benchmarks/superfluid_he4_ablation.json) measured signed drag over 4.8–30 ps in µeV/Å. Speedups use synchronized tow propagation at 35 and 120 m/s. Both oracle reruns reproduced Milestone 2 drag bit-for-bit, so the other six oracle rows reuse that archive.

| Model | Grid / step | 35 m/s | 48 m/s | Subcritical MAE | Landau speed (m/s) | Peak detached pairs at 120 m/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle | 192² / 1 fs | −0.188 | −0.391 | — | 58.11 | 5 | 1.00× |
| v1 checkpoint | 64² / 15 fs | 5.512 | 4.395 | 4.212 | 58.19 | 5 | 14.92× |
| A · expanded training | 64² / 15 fs | 6.272 | 4.556 | 4.461 | 59.23 | 4 | 14.91× |
| B · same weights | 64² / 8 fs | 6.275 | 4.554 | 4.463 | 59.23 | 4 | 7.97× |
| C · finer grid | 96² / 8 fs | −0.150 | −0.350 | 0.029 | 58.62 | 5 | 6.54× |

**Grid refinement gave the largest improvement.** A–C used 48 disjoint 1.2 ps movies, 12 encoder epochs and both 8 × 15 fs and 10 × 8 fs rollouts. A changed data and training together. Shortening the step alone barely changed drag. Refitting at 96² reduced the mean absolute error over 20, 35, 48 and 55 m/s by 99.3% versus v1. Static translation force fluctuations fell from 1.366 to 0.00033 µeV/Å RMS from B to C. This supports a grid effect, though the refit also changed the learned core. Both C and the oracle first showed detached pairs at 95 m/s in this sweep. Peak counts use nearest-step samples every 0.3 ps and depend on cadence.

**3D control.** The frozen 3D checkpoint retained all four axial lines and 100% target tracking at all 101 samples. Seven frames also contained a small closed loop. From 70.8 through 120 ps all six Ag were captured, ending in two trimers with contact alignment 0.992. The dipole peaked at three captured atoms and a dimer, then lost full tracking at 93.6 ps. Neither run formed a six-atom chain. The ring-like dipole density alone cannot confirm reconnection. The quadrupole also changed two starting radii and the vortex preparation, so these single trajectories cannot isolate drift alone.

[Figure](outputs/superfluid_he4_ablation.png) · [Snapshots](benchmarks/superfluid_he4_ablation_snapshots.npz) · [Runner with `--fast-cpu`](benchmarks/run_superfluid_he4_ablation.py) · [Audit](benchmarks/verify_superfluid_ablation.py) · [Renderer](scripts/render_superfluid_he4_ablation.py)

## He II wall heat transfer · `pxd_md_world.he2_wall_ht`

[GPU job 328217](benchmarks/he2_wall_ht_benchmark.json) used one NVIDIA L40 and FP64. The 64² HVBK–Vinen oracle advanced by 0.8 µs. Both 2,038-parameter models used a 16² grid, 8 µs steps and the same four-step training windows from 48 trajectories. The property splines use the [specified anchors](HE2_WALL_HEAT_TRANSFER_SPEC.md), which approximate [Donnelly & Barenghi](https://srd.nist.gov/jpcrdreprint/1.556028.pdf).

| Model | Pulse RMSE (mK) | Front speed (m/s) | Peak vs oracle | Max RMS div j (kg m⁻³ s⁻¹) | Max energy error (J/m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| HVBK oracle | — | 18.83 | 100% | 3.15 × 10⁻¹² | 6.68 × 10⁻⁵ |
| He2-Wall-LWM | 0.0635 | 18.07 | 102.9% | 7.53 × 10⁻¹³ | 1.37 × 10⁻¹³ |
| Unconstrained baseline | 0.3268 | 20.41 | 41.8% | 1.03 × 10⁶ | 98.1 |

RMSE covers two held-out pulses over 0.512 ms. Speed and peak use the uniform pulse. The LWM front lagged by 4.0% and relative L₂ error in ΔT was 23.9%. Conservation maxima cover 1,024 steps (8.192 ms). Local irreversible entropy production stayed nonnegative in the LWM. Starting from developed Gorter–Mellink flow at 2–10 kW/m², the fitted ΔT exponent was 2.99954 for the LWM and 3.00032 for the oracle.

**No λ crossing** occurred within 1.664 ms in 144 localized simulations at 1.90 K and 5–40 kW/m². The LWM predicted maxima of 1.90658 K in helium, 3.84681 K in the solid and 5.30 × 10¹¹ m⁻² in vortex density. Eight oracle checks gave 0.305 mK mean absolute error in peak helium temperature. These runs establish no quench boundary.

Synchronized propagation speedups over the oracle were 5.96× for one case and 13.41× for 144 together (6.07× and 15.33× with CUDA graphs). Timings exclude grid transfer and rendering.

[Figure](outputs/he2_wall_ht_summary.png) · [Animation](outputs/he2_wall_ht_counterflow.gif) · [Snapshots](benchmarks/he2_wall_ht_snapshots.npz) · [Both checkpoints](checkpoints/he2_wall_ht.pt) · [GPU launcher](benchmarks/hpc/he2_wall_ht.sh)

For a separate CPU smoke test, run `python benchmarks/run_he2_wall_ht_bench.py --fast-cpu` followed by `python scripts/render_he2_wall_ht_results.py --fast-cpu`.

## Milestone 2 · Cross-λ wall heat transfer and differentiable inversion

[GPU job 328273](benchmarks/he2_cross_lambda_benchmark.json) ran in FP64 on one NVIDIA L40. `CrossLambdaOracle` and `He2WallLWM(..., cross_lambda=True)` use a regularized 1.30–4.20 K liquid model. The default solver retains Milestone 1 behavior. Both new 32² models trained on the same 48 trajectories with 2,038 parameters each.

| Model | Second sound (m/s) | Speed error | Relative L₂(ΔT) | Peak vortex density MAE |
| --- | ---: | ---: | ---: | ---: |
| 64² oracle | 18.859 | — | — | — |
| 16² Milestone 1 checkpoint | 18.023 | 4.43% | 23.42% | 10.35% |
| 32² constrained | 18.984 | 0.67% | 8.59% | 1.34% |
| 32² unconstrained | 20.196 | 7.09% | 39.25% | 34.18% |

The two held-out pulses use a common 64² reference over 0.512 ms. Peak errors average the absolute relative errors of the two space-time maxima. Over 1,024 steps the 32² LWM kept local entropy production nonnegative, maximum RMS mass-flux divergence at 4.32 × 10⁻¹³ kg m⁻³ s⁻¹ and energy imbalance below 8.74 × 10⁻¹⁴ J/m.

**Quench.** At 2.08 K, 29 of 144 Gaussian heaters (σ = 3.1 mm, 10–60 kW/m², 0.4–3.2 ms) drove helium through 2.1768 K by 3.36 ms. Sampling concentrated near the boundary. The 4 µs oracle agreed on 11 of 12 classifications. Onset MAE was 42 µs across six shared crossings. At 60 kW/m² and 3.2 ms the oracle crossed at 1.808 ms and reached 3.706 K. The sole disagreement, 60 kW/m² for 1.8 ms, was step-sensitive. A separate CPU check at 2 µs removed that marginal crossing and retained the 3.2 ms crossing at 1.838 ms.

**Inversion.** Five unseen heaters used eight remote oracle sensors with 0.05 mK Gaussian noise. Mean absolute errors in peak flux, position and width were 1.35%, 0.0091 mm and 1.34% for the Sternheimer adjoint versus 1.24%, 0.0076 mm and 2.01% for finite differences. **Batched oracle differences ran faster** at 12.00 s versus 23.59 s for the adjoint. A separate two-heater fit gave 0.0605 mm mean position error. With prescribed flux and noisy solid–liquid temperature jumps, the cached-fluid fit recovered (a_K, n) = (740.10, 3.44994) from (740, 3.45). These are synthetic measurements.

[Figure](outputs/he2_cross_lambda_summary.png) · [Quench GIF](outputs/he2_cross_lambda_quench.gif) · [Snapshots](benchmarks/he2_cross_lambda_snapshots.npz) · [Checkpoint](checkpoints/he2_cross_lambda.pt) · [GPU launcher](benchmarks/hpc/he2_cross_lambda.sh)

Run `python benchmarks/run_he2_cross_lambda_bench.py --fast-cpu` then `python scripts/render_he2_cross_lambda_results.py --fast-cpu` for an isolated smoke test.

## Mesoscopic RuO₂ transport and multi-curve inversion · pxd_md_world.ruo2_meso

[GPU job 328371](benchmarks/ruo2_meso_benchmark.json) ran in FP64 on one NVIDIA L40. RuO2-Meso-LWM reduced the 2,304-grain RuO₂–glass network (16 × 12 × 12) to 36 nodes (4 × 3 × 3). Both 579-parameter models trained on the same 64 formulations at 97 temperatures from 0.30 to 300 K. Errors cover 16 unseen formulations. The zero-shot test used 48 additional temperatures from 0.05 K up to, but excluding, 0.30 K.

| Model | Interpolation ln R RMSE | Interpolation R MAPE | Zero-shot ln R RMSE | Zero-shot R MAPE | Zero-shot exponent MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| RuO2-Meso-LWM | 0.0274 | 1.90% | 0.1847 | 17.28% | 0.00508 |
| UnconstrainedRTBaseline | 0.1095 | 8.24% | 4.3366 | 72.90% | 0.46455 |

**Transport.** On the first held-out sensor, the median time for a 145-temperature sweep and Cohn gradient fell from 991.1 to 82.8 ms (11.97× over nine synchronized runs). Maximum RMS interior current divergence relative to terminal current was 8.67 × 10⁻¹⁶ on the fine graph and 1.35 × 10⁻¹⁴ on the coarse graph. On a separate 1.13 kΩ sensor, the current participation ratio fell monotonically from 0.3417 at 300 K to 0.1182 at 50 mK as dissipation concentrated on fewer bonds.

**Inversion.** The fine oracle generated 16 synthetic curves across four paste classes with 0.5% multiplicative noise. The joint fit used nominal paste priors and a model error estimated from independent contact networks. PxD-SADL Fisher effective rank rose from 1.12 for one curve to 5.46 for 16. Relative errors at 16 curves were 1.56% for localization length, 3.11% for the density of states and 1.67% on average for the Coulomb gap. The metallic scale and Debye temperature had larger errors of 15.84% and 17.96%. Measurement-only 1σ Cramér–Rao bounds remained broad at 28.0% for localization length and 64.0% for the density of states.

[Figure](outputs/ruo2_meso_transport_summary.png) · [Cooling GIF](outputs/ruo2_percolation_filamentation.gif) · [Snapshots](benchmarks/ruo2_meso_snapshots.npz) · [Checkpoint](checkpoints/ruo2_meso_lwm.pt) · [Runner](benchmarks/run_ruo2_meso_bench.py) · [GPU launcher](benchmarks/hpc/ruo2_meso.sh)

Run `python -m pxd_md_world.ruo2_meso.cli invert --input curves.csv --eps-r 12.5 --output report.json` for CSV, TSV, JSON or XLSX data. The CLI uses a reference network with an identity closure. The benchmark supplies the trained closure through the Python API.

## Milestone 3 · Micro-to-macro He II wall closure

[GPU job 328303](benchmarks/he2_multiscale_benchmark.json) ran 1,320 FP64 OTGPE + SPGPE trajectories on one NVIDIA L40. On the 128² slab at 1.90 K, sustained vortex pairs first appeared at 95, 55 and 60 m/s for ξ_w = 0, 0.5 and 1.0. Onset required two consecutive 0.8 ps windows in at least two of three seeds. Across 90–110 m/s and all four temperatures the mean positive part of dL/dt rose from 2.01 to 4.92 × 10²⁸ m⁻² s⁻¹ between the smooth and roughest walls.

**Generalization.** The 243-parameter closure held out all trajectories at 20, 45, 70 and 95 m/s. The archive retains signed momentum exchange. The dissipative target projects 8,457 of 33,000 driven windows with reverse exchange to zero. MAEs below use the [matched Vinen/GM scales](src/pxd_md_world/he2_wall_ht/multiscale_closure.py).

| Held-out observable | Empirical | MicroMacroClosure |
| --- | ---: | ---: |
| GM drag, 6,000 driven windows (N/m³) | 5.29 × 10¹⁴ | 3.26 × 10¹³ |
| Transient drag using instantaneous L (N/m³) | 7.75 × 10¹³ | 8.09 × 10¹³ |
| Signed dL/dt, all driven windows (m⁻² s⁻¹) | 2.23 × 10²⁸ | 2.76 × 10²⁸ |
| dL/dt, 728 positive-growth windows (m⁻² s⁻¹) | 7.50 × 10²⁸ | 5.73 × 10²⁸ |

At zero drive both models gave the same decay MAE of 9.38 × 10²⁷ m⁻² s⁻¹. Over 1,024 steps the coupled 32² LWM kept local entropy production nonnegative, maximum RMS mass-flux divergence at 4.60 × 10⁻¹³ kg m⁻³ s⁻¹ and maximum energy imbalance at 1.23 × 10⁻¹³ J/m.

**Quench at 2.08 K.** The frozen Milestone 2 LWM used 4 µs steps. Critical flux is the first sampled peak that reached 2.1768 K during the pulse. The last three columns use 65 kW/m² for 3.2 ms.

| Model | qcrit at 2.0 ms (kW/m²) | qcrit at 3.2 ms (kW/m²) | LWM onset (ms) | 64² oracle onset (ms) | Peak wall L (10¹³ m⁻²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empirical | 59.00 | 53.50 | 1.372 | 1.352 | 1.163 |
| ξ_w = 0 | 64.00 | 57.50 | 1.860 | 1.832 | 1.709 |
| ξ_w = 0.5 | 63.75 | 57.50 | 1.840 | 1.808 | 1.708 |
| ξ_w = 1 | 63.75 | 57.50 | 1.848 | 1.816 | 1.695 |

The roughness shift relative to the smooth closure was at most one 0.25 kW/m² sample. The oracle agreed on 19/28 boundary classifications. Onset MAE across 16 shared crossings was 41.25 µs, larger than the 12–20 µs roughness shifts at 65 kW/m². A separate CPU check at 2 µs gave shifts of 18 and 14 µs earlier on both grids. These are model sensitivities. The bridge assumes 58 m/s maps to 50 kW/m², a 156.25 µm wall layer and neural temperature features held at 2.00 K above the microscopic training range.

[Figure](outputs/he2_multiscale_summary.png) · [Animation](outputs/he2_multiscale_bridge.gif) · [Snapshots](benchmarks/he2_multiscale_snapshots.npz) · [Checkpoint](checkpoints/he2_multiscale_closure.pt) · [GPU launcher](benchmarks/hpc/he2_multiscale.sh)

Run `python benchmarks/run_he2_multiscale_bench.py --fast-cpu` then `python scripts/render_he2_multiscale_results.py --fast-cpu` for an isolated smoke test. Omit the closure or pass `closure=None` to retain the original solver.

## Milestone 4 · 3D Channel and 25-parameter wall inversion

[Job 328469](benchmarks/he2_3d_channel_benchmark.json) ran in FP64 on one NVIDIA L40. He2-3D-Channel-LWM and the unconstrained baseline each trained 1,272 parameters on the same 12 independent 48³ Oracle trajectories. Both used 16³ cells and 12 µs steps, spanning ten Oracle steps.

**Second sound at 1.90 K.** On the held-out pulse, volume-weighted temperature RMSE over 0.48 ms was 6.01 µK for the LWM and 56.52 µK for the baseline. Mean centerline crest amplitudes were 100.28% and 118.94% of the Oracle. Over 512 steps the LWM reached maximum RMS mass-flux divergence of 3.53 × 10⁻¹⁴ kg m⁻³ s⁻¹ and maximum energy imbalance of 7.24 × 10⁻¹⁶ J. Every cell had nonnegative irreversible entropy production.

| Synchronized median per 12 µs | Oracle | LWM | LWM speedup | Baseline |
| --- | ---: | ---: | ---: | ---: |
| Eager, 1 trajectory | 82.52 ms | 8.81 ms | 9.37× | 1.27 ms |
| CUDA Graph, 1 trajectory | 61.30 ms | 5.60 ms | 10.95× | 1.23 ms |
| Eager, batch of 8 | 521.45 ms | 9.40 ms | 55.50× | 0.71 ms |
| CUDA Graph, batch of 8 | 511.34 ms | 6.54 ms | 78.16× | 2.46 ms |

**Single-trajectory speedup fell short of 20×.** Timings exclude grid transfer, graph capture and diagnostics. The faster baseline accumulated 0.340 J of energy imbalance.

**Quench at 2.08 K.** An 80 kW/m² Gaussian heater ran for 1.92 ms with 8 µs LWM steps. Values below use native cells. The [native-grid check](outputs/he2_3d_channel_native.png) shows that the bright band in the decoded superfluid fraction comes from interpolation. The He I region remained shallow, and the empirical LWM overestimated its maximum volume by 81%.

| Closure | Onset (ms), Oracle / LWM | Max volume (mm³) | Max footprint radius (mm) | Peak T (K) |
| --- | ---: | ---: | ---: | ---: |
| Vinen | 0.792 / 0.832 | 2.173 / 3.926 | 1.939 / 2.443 | 3.438 / 3.210 |
| Stage 2 MicroMacroClosure, ξ_w = 1 | 1.064 / 1.040 | 1.183 / 1.309 | 1.430 / 1.410 | 3.135 / 2.998 |

**Wall inversion.** One unseen asymmetric map used 25 periodic RBF amplitudes. Both fits used 43 samples at each of 16 mid-height sensors with 0.05 mK Gaussian noise and ten L-BFGS evaluations. Relative map error started at 30.65%. The LWM Sternheimer adjoint reached 7.52% (967 W/m² RMSE) in 14.41 s. The Oracle with 26 batched forward solves per gradient reached 4.47% (575 W/m²) in 1,137.95 s. The 78.96× speedup includes spatial and temporal compression. The fine fit was more accurate.

[Figure](outputs/he2_3d_channel_summary.png) · [Animation](outputs/he2_3d_channel_quench.gif) · [Snapshots](benchmarks/he2_3d_channel_snapshots.npz) · [Checkpoint](checkpoints/he2_3d_channel.pt) · [GPU launcher](benchmarks/hpc/he2_3d_channel.sh)

Run `python benchmarks/run_he2_3d_channel_bench.py --fast-cpu` then `python scripts/render_he2_3d_channel_results.py --fast-cpu` for an isolated smoke test. Use `python scripts/render_he2_3d_channel_results.py --native-check` to replay the trained quench on CPU and verify its volume and temperature extrema against the GPU archive.


---

## Citation

If you use this code or pretrained checkpoints in your research, please cite:

```bibtex
@misc{Chen2026PxDWorld,
  author        = {Xin Chen},
  title         = {Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models},
  year          = {2026},
  eprint        = {2612.24987},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  url           = {https://arxiv.org/abs/2612.24987}
}
```
