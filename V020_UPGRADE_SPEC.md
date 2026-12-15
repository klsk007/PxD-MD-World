# V020_UPGRADE_SPEC.md · `pxd_md_world` v0.2.0 Reliability, Short-Range Repulsion, Continuous Re-Anchoring & Capacity/Rollout Upgrade

## 1. Mission

Directly fix every P0 and P1 engineering/physics weakness uncovered in the Red-Team Audit of `pxd_md_world v0.1.0`, upgrading the package cleanly to **`v0.2.0`** while maintaining **100% backward compatibility** with all existing passing tests (including MDEF/TTM and mass-weighted VDOS) and **zero modifications under `upstream/`**.

---

## 2. Core Upgrades Required

### Upgrade 1 (P0): Physical Short-Range Repulsion + Anti-Collapse Guard (`src/pxd_md_world/repulsion.py` & `residual.py`)
- **Problem**: The v0.1.0 `EquivariantAnharmonicResidual` (11,632 params) had no short-range repulsive wall and created an unphysical `-361 meV/atom` deep energy well at large OOD displacements (`0.81 Å`) in fixed-anchor 300 K H₃S NVT.
- **Solution**:
  - Implement a smooth, element-pair-aware short-range repulsive potential `ShortRangeRepulsion(nn.Module)` (e.g., calibrated ZBL or smooth $C^2$-tapered shifted-force repulsive wall active strictly below `r_switch = alpha * r_min_ref`, where `r_min_ref` is the reference shortest pair distance per element pair, with default `alpha = 0.85` so it is **identically zero** — value, force, AND second derivative — at the reference equilibrium structure $\mathbf{u}=\mathbf{0}$!).
  - Guarantee:
    1. Exact $O(3)$ rotation invariance and exact translation invariance ($\sum_I \mathbf{F}_I^{\mathrm{rep}} = \mathbf{0}$);
    2. Strictly zero perturbation to equilibrium energy, forces, and harmonic Hessian at $\mathbf{u} = \mathbf{0}$;
    3. Strictly positive, monotonically diverging repulsive energy when any atom pair compresses into non-physical short-range overlap (`r_ij < r_switch`), eliminating spurious low-energy collapse wells.
  - Integrate optional `repulsion: ShortRangeRepulsion | None = None` cleanly into `LatentMDAnchor.evaluate(...)` and `LatentVariationalMD`.

### Upgrade 2 (P0): Dynamic Neighbor Topology Monitoring & Smooth Energy-Blended Continuous Re-Anchoring (`src/pxd_md_world/integrator.py` & `anchor.py`)
- **Problem**:
  - Fixed periodic neighbor list `(edge_index, cell_shifts)` cannot detect new neighbors entering the cutoff or coordination changes during large displacements.
  - Discrete anchor switching in v0.1.0 caused energy jumps (~765× normal step energy imbalance) and required 441 oracle calls over 2 ps.
- **Solution**:
  - **Dynamic Neighbor & OOD Monitor**:
    - Track three lightweight safety criteria at configurable intervals (`monitor_stride`, default `1`):
      1. Max atomic displacement `max_disp = max_I ||u_I||` against `reanchor_radius`;
      2. Minimum interatomic distance `min_pair_dist` against `min_pair_ratio * r_min_ref`;
      3. Skin-based neighbor list check (`neighbor_skin_A`, e.g. `0.5 Å`): when `max_disp > 0.5 * neighbor_skin_A`, check whether periodic connectivity within `cutoff` changed and trigger re-anchoring if needed.
  - **Anchor Cache + Smooth Potential Blending (`AnchorPool` / `blend_width_A`)**:
    - Promote the anchor cache (reusing previously visited anchors when atoms return near an earlier basin) directly into core `integrator.py`.
    - When transitioning from anchor $A$ to anchor $B$ within a smooth transition zone `blend_width_A > 0` (using a $C^2$ quintic switching function $w(s) = 10s^3 - 15s^4 + 6s^5$), evaluate the **blended conservative potential**:
      $$E_{\mathrm{blend}}(\mathbf{R}) = (1 - w) E_A(\mathbf{R}) + w E_B(\mathbf{R}), \qquad \mathbf{F}_{\mathrm{blend}} = -\nabla_{\mathbf{R}} E_{\mathrm{blend}}$$
      (strictly conservative via autograd / product rule including $\nabla_{\mathbf{R}} w$!).
    - Log exact pre/post-switch energy & force discontinuities in `LatentMDResult` diagnostics (`reanchor_events`) so any energy jump is transparently audited and drastically suppressed compared to hard switching.

### Upgrade 3 (P1): Scalable Residual Capacity, Validation Split, OOD Data Augmentation & Stage-2 Differentiable Multi-Step Rollout Training (`src/pxd_md_world/residual.py`)
- **Problem**:
  - `EquivariantAnharmonicResidual` defaulted to `channels=16` (11,632 params), trained on 50 harmonic draws for 50 updates, selected by training loss without validation split, and had zero multi-step rollout stability loss.
- **Solution**:
  - Increase default capacity option and support clean scaling (`channels=32` default = `41,696` params, cleanly supporting `16 / 32 / 64 / 128`), keeping backward-compatible loading for existing `channels=16` checkpoints.
  - Upgrade `train_anharmonic_residual(...)`:
    - Add explicit **train / validation split** (`val_fraction=0.2` or explicit `val_displacements`) and select best checkpoint strictly by **validation loss** (never training loss!), recording both train and val Force/Energy RMSE per epoch;
    - Support **OOD / compressed & large-displacement frame generation helper** (`sample_thermal_and_ood_displacements`) combining multi-temperature harmonic draws + amplified finite-amplitude / compressed-pair perturbations;
    - Implement **Stage-2 Differentiable Short-Rollout Training** (`train_residual_stage2_rollout(...)`):
      - Unroll a differentiable short Velocity Verlet trajectory (`rollout_steps = 4..16`, `dt_fs`) with `create_graph=True` through `anchor.evaluate(u, residual=residual, create_graph=True)` against reference oracle short trajectories;
      - Optimize combined loss:
        $$\mathcal{L}_{\mathrm{stage2}} = \mathcal{L}_{E,F} + \lambda_r \mathcal{L}_{\mathrm{pos}} + \lambda_v \mathcal{L}_{\mathrm{vel}} + \lambda_c \mathcal{L}_{\mathrm{collision}}$$
        where $\mathcal{L}_{\mathrm{collision}}$ penalizes any unphysical short-range compression below `min_safe_dist`.

### Upgrade 4 (P1): Focused Verification & H₃S 300 K True-Thermal Re-Test (Local Unit Tests + Optional Fast GPU Verification)
- Bump version to `0.2.0` in `pyproject.toml` and `src/pxd_md_world/__init__.py`.
- Add comprehensive unit tests in `tests/test_v020_upgrades.py`:
  1. `ShortRangeRepulsion`: exact zero energy/force/Hessian at $\mathbf{u}=0$, strict $O(3)$ & translation invariance, monotonic repulsive barrier on pair compression, autograd vs FD force check (`< 1e-7` FP64).
  2. Smooth blended re-anchoring: exact conservative force check (`-dE_blend/dR` vs FD `< 1e-7` FP64), dramatic reduction in switch-step energy jump vs hard re-anchoring, dynamic neighbor-change trigger, and anchor cache hit reuse.
  3. Validation-split training + Stage-2 differentiable multi-step rollout training (`rollout_steps=4` on standalone oracle): verify gradients flow cleanly through Velocity Verlet steps, validation loss & multi-step position/velocity rollout error decrease strictly.
- **Real GPU Re-Verification on `hpc-cluster` (1 clean `jsub -q gpu -gpgpu 1 -n 8` job)**:
  - Re-run the exact **H₃S 188.6 GPa 300 K NVT (2 ps) & true-300 K NVE** benchmark that failed in v0.1.0, now comparing:
    - `v0.1.0` (`channels=16`, 50 frames, no repulsion, hard switch) vs
    - `v0.2.0` (`channels=32` or `64`, 200+ multi-T/OOD frames + validation split + Stage-2 short rollout + `ShortRangeRepulsion` + smooth blended re-anchoring),
  - Save comparison to `benchmarks/v020_h3s_upgrade_benchmark.json` and update `README.md` with exact before/after v0.1.0 → v0.2.0 tables!

---

## 3. Strict Guardrails

- **NEVER modify any file under `upstream/`.**
- **NEVER run GPU/PyTorch/MD on `hpc-cluster` login nodes (`login01`/`login02`).** Submit via `jsub -q gpu -gpgpu 1 -n 8`.
- **DO NOT touch** the existing `epc_friction.py`, `_wannier_friction.py`, or `benchmarks/paper_*` / `outputs/paper_fig*` files.
- Ensure **100% of existing + new `pytest -q` tests pass (0 skipped)** and `ruff check src tests benchmarks scripts` passes with 0 errors.
- Do NOT commit or push to git.
