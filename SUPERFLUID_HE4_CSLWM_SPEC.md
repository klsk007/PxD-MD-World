# SUPERFLUID_HE4_CSLWM_SPEC.md · Complex-Symplectic Latent World Model (`CS-LWM`) for Superfluid $^4\mathrm{He}$

## 1. Mission & Scientific Objective

Extend `pxd_md_world` (`G:\antigravity\MD World Model`) with a clean, self-contained subpackage **`pxd_md_world.superfluid`** that implements a **Complex-Symplectic Latent World Model (`CS-LWM`)** for mesoscopic superfluid $^4\mathrm{He}$ (nonlocal Orsay–Trento / roton-calibrated quantum fluid TD-DFT) coupled to **explicit mobile atomic impurities** $(\mathbf{R}_I, \mathbf{P}_I)_{I=1}^M$ and an optional **finite-temperature ($0 \le T < T_\lambda$) Stochastic Projected Gross–Pitaevskii (`SPGPE`) normal-fluid thermal bath**.

The implementation must prove two things quantitatively:
1. **Methodological Proof (True Superfluidity vs. Artificial Viscosity)**:
   - Standard unconstrained neural latent dynamics introduces implicit numerical dissipation ("artificial viscosity"), destroying superfluidity ($F_{\mathrm{drag}} > 0$ even below Landau's critical velocity $v_L$).
   - By combining a **$U(1)$-equivariant roton-aware complex autoencoder**, **bandlimited spectral particle-mesh impurity coupling** (zero sub-voxel "egg-box" pinning force), and an **exact 100%-explicit Unitary–Symplectic Strang Splitting integrator** ($\dot{\rho}_k \equiv 0$ in the nonlinear interaction sub-step), `CS-LWM` strictly preserves latent particle number $\|\mathbf{z}_t\|_2^2$ to machine precision, exhibits **near-zero drag below Landau's critical velocity** ($v < v_L \approx 58\ \mathrm{m/s}$), and reproduces **sharp onset of roton/vortex-shedding quantum drag** above $v_c$ at a fraction of fine-grid TD-DFT cost.
2. **Scientific Discovery Capability (Multi-Impurity Vortex Pinning & 1D Nanowire Self-Assembly)**:
   - Using the accelerated `CS-LWM` rollout at coarse latent spatial grids and macro-timesteps $\Delta\tau \gg \Delta t_{\mathrm{DFT}}$, simulate **long-horizon capture (vortex pinning) and 1D chain/dimer-trimer self-assembly of multiple mobile atomic impurities along quantized vortex cores** in superfluid $^4\mathrm{He}$ — the mesoscopic quantum-hydrodynamic mechanism underlying nanowire synthesis in superfluid helium nanodroplets.

### Strict Non-Modification & Compatibility Boundaries
- **DO NOT** modify any file inside `upstream/` (`upstream/PxD-World` and `upstream/PxD-TransJEPA` are strictly read-only).
- Keep all existing `pxd_md_world` modules, public exports, CLI entry points, and existing `tests/` 100% intact and passing.

---

## 2. Physical Units & Nonlocal Roton-Calibrated $^4\mathrm{He}$ Quantum Fluid Oracle (`oracle_ot_gpe.py`)

### 2.1 Physical Constants (Consistent with `pxd_md_world.units`)
Use exact physical constants consistent with ASE and `src/pxd_md_world/units.py`:
- Length: $\mathrm{\AA}$, Time: $\mathrm{fs}$, Energy: $\mathrm{eV}$ (with $k_B = 8.617333262 \times 10^{-5}\ \mathrm{eV/K}$), Mass: $\mathrm{amu}$.
- Conversion factor: $A = \text{EV\_PER\_AMU\_A2\_TO\_A\_PER\_FS2} = 0.009648533212331001\ \mathrm{\AA^2 / (fs^2 \cdot eV / amu)}$.
- Reduced Planck constant in $(\mathrm{eV}, \mathrm{fs})$: $\hbar = 0.6582119569\ \mathrm{eV \cdot fs}$, so $\frac{\hbar^2}{2 m_4} = \frac{\hbar^2 A}{2 m_4} \cdot (\text{in }\mathrm{eV\cdot\AA^2})$ — verify kinetic dispersion $\varepsilon_0(k) = \frac{\hbar^2 k^2}{2 m_4}$ carefully! Specifically:
  - $1\ \mathrm{amu \cdot \AA^2 / fs^2} = \frac{1}{A}\ \mathrm{eV} = 103.64269656\ \mathrm{eV}$.
  - Therefore $\frac{\hbar^2}{2 m_4} = \frac{(0.6582119569\ \mathrm{eV\cdot fs})^2 \cdot A}{2 \times 4.002602\ \mathrm{amu}} = 5.22162 \times 10^{-4}\ \mathrm{eV \cdot \AA^2}$ ($\approx 6.0594\ \mathrm{K \cdot \AA^2}$, matching the famous $^4\mathrm{He}$ constant $\frac{\hbar^2}{2 m_4 k_B} = 6.0596\ \mathrm{K\cdot\AA^2}$! Assert this exact value in unit tests!).
- Velocity unit check: $1\ \mathrm{\AA/fs} = 10^5\ \mathrm{m/s}$, so $1\ \mathrm{m/s} = 10^{-5}\ \mathrm{\AA/fs}$.
- Experimental bulk liquid $^4\mathrm{He}$ at saturated vapor pressure ($T \to 0$):
  - Bulk equilibrium number density: $\rho_0 = 0.021836\ \mathrm{\AA}^{-3}$ (in 2D slab geometry of thickness $L_z$, $\rho_{0,\mathrm{2D}} = \rho_0 L_z$, or normalize $\rho_0$ consistently so bulk chemical potential $\mu_0$ and Bogoliubov spectrum $\omega(k)$ match identical intensive units!).

### 2.2 Nonlocal Roton-Calibrated Superfluid $^4\mathrm{He}$ Functional (Simplified Orsay–Trento Oracle)
Unlike a naive local cubic GPE (which only has phonon-to-free-particle monotonic dispersion and **no roton minimum**), our ground-truth oracle implements a **nonlocal finite-range density functional** evaluated in $O(N\log N)$ via FFT on periodic 2D $(N_x, N_y)$ and 3D $(N_x, N_y, N_z)$ grids:
$$\mathcal{H}_{\mathrm{oracle}}[\psi, \psi^*, \mathbf{R}, \mathbf{P}] = \sum_{I=1}^M \frac{\|\mathbf{P}_I\|^2}{2 M_I} + \sum_{I<J} V_{\mathrm{imp\text{-}imp}}(\|\mathbf{R}_I - \mathbf{R}_J\|) + \int \left[\frac{\hbar^2}{2 m_4}|\nabla\psi|^2 + \frac{1}{2}\delta\rho (\mathcal{K}_{\mathrm{nl}} * \delta\rho) + \frac{g_3}{6}(\rho - \rho_0)^3 + \rho \sum_{I=1}^M V_{\mathrm{He\text{-}imp}}(\mathbf{r} - \mathbf{R}_I)\right]\mathrm{d}^d\mathbf{r}$$
where $\rho(\mathbf{r}) = |\psi(\mathbf{r})|^2$ and $\delta\rho(\mathbf{r}) = \rho(\mathbf{r}) - \rho_0$.

- **Exact Calibration of $\tilde{\mathcal{K}}_{\mathrm{nl}}(k)$ to Experimental $^4\mathrm{He}$ Phonon–Maxon–Roton Dispersion**:
  Linearizing around uniform condensate $\psi_0 = \sqrt{\rho_0}$ yields the exact Bogoliubov excitation energy:
  $$E_{\mathrm{Bog}}(k) = \hbar\omega(k) = \sqrt{\varepsilon_0(k)\left(\varepsilon_0(k) + 2\rho_0 \tilde{\mathcal{K}}_{\mathrm{nl}}(k)\right)}, \qquad \varepsilon_0(k) = \frac{\hbar^2 k^2}{2 m_4}.$$
  Parameterize $\tilde{\mathcal{K}}_{\mathrm{nl}}(k)$ radially in $k = |\mathbf{k}|$ (smooth analytic radial basis: constant $g_0$ + Gaussian maxon/roton shells $a_1 e^{-(k-k_1)^2/(2w_1^2)} - a_{\mathrm{rot}} e^{-(k-k_{\mathrm{rot}})^2/(2w_{\mathrm{rot}}^2)}$ with smooth high-$k$ decay so $\tilde{\mathcal{K}}_{\mathrm{nl}}(k) \to 0$ as $k \to \infty$ and stability $\varepsilon_0(k) + 2\rho_0\tilde{\mathcal{K}}_{\mathrm{nl}}(k) > 0$ holds strictly for all $k > 0$) calibrated so that:
  1. First-sound speed $c_s = \lim_{k\to 0} \frac{\omega(k)}{k} = \sqrt{\frac{\rho_0 \tilde{\mathcal{K}}_{\mathrm{nl}}(0)}{m_4}} = 238.0\ \mathrm{m/s}$ ($2.38 \times 10^{-3}\ \mathrm{\AA/fs}$);
  2. Maxon peak near $k_{\mathrm{maxon}} \approx 1.10\ \mathrm{\AA}^{-1}$ with $E_{\mathrm{Bog}}(k_{\mathrm{maxon}})/k_B \approx 13.8\ \mathrm{K}$;
  3. **Roton minimum** at $k_{\mathrm{roton}} = 1.93\ \mathrm{\AA}^{-1}$ with $\Delta_{\mathrm{roton}}/k_B = 8.65\ \mathrm{K}$, yielding the exact theoretical **Landau roton critical velocity**:
     $$v_L = \min_{k > 0} \frac{\omega(k)}{k} \approx 58\text{–}60\ \mathrm{m/s} \quad (5.8\text{–}6.0 \times 10^{-4}\ \mathrm{\AA/fs})!$$
- **Exact Split-Step Symplectic Oracle Integrator**:
  - Bandlimited spectral impurity potential $\tilde{V}_{\mathrm{He\text{-}imp}}(\mathbf{k}; \mathbf{R}) = \tilde{v}_{\mathrm{imp}}(|\mathbf{k}|)\sum_{I=1}^M e^{-i\mathbf{k}\cdot\mathbf{R}_I}$ (repulsive core + optional weak solvation/van der Waals shell, or pure repulsive core for vortex-core cavitation/pinning — note: in superfluid $^4\mathrm{He}$, a **repulsive** excluded-volume particle displaces superfluid density $|\psi|^2$ and therefore minimizes kinetic circulating energy when seated **inside a vortex core** where $|\psi|^2 = 0$, giving the exact physical Bernoulli + core-substitution attraction $\Delta E_{\mathrm{pin}} < 0$!).
  - Symmetric Strang Split-Step Fourier update on $(\psi, \mathbf{R}, \mathbf{P})$:
    1. Half kinetic + half impurity position drift;
    2. Full nonlinear phase kick $\psi \leftarrow \exp\!\left(-\frac{i\Delta t}{\hbar} V_{\mathrm{eff}}(\rho, \mathbf{R})\right)\psi$ AND exact conservative impurity force kick $\mathbf{P}_I \leftarrow \mathbf{P}_I - \Delta t\,\nabla_{\mathbf{R}_I}\mathcal{H}_{\mathrm{oracle}}$ (computed analytically in Fourier space via $i\mathbf{k}\,\tilde{\rho}^*(\mathbf{k})\tilde{v}_{\mathrm{imp}}(|\mathbf{k}|)e^{-i\mathbf{k}\cdot\mathbf{R}_I}$ + pairwise $-\nabla_{\mathbf{R}_I}V_{\mathrm{imp\text{-}imp}}$);
    3. Half kinetic + half impurity position drift.
  - Also include an **imaginary-time relaxation solver** (`relax_ground_state`, with optional imprinted quantized vortex phase singularities $\prod_v \frac{(x-x_v) + i s_v (y-y_v)}{|\mathbf{r}-\mathbf{r}_v|}$ and fixed particle-number renormalization) so initial states with vortices + impurities start cleanly on the physical manifold without shock-wave transients!

---

## 3. `CS-LWM` Architecture (`autoencoder.py`, `hamiltonian.py`, `integrator.py`, `spgpe_thermostat.py`)

### 3.1 Roton-Subband $U(1)$-Equivariant Complex Autoencoder (`autoencoder.py`)
Fine grid $\psi \in \mathbb{C}^{N_1 \times \dots \times N_d}$ ($\Delta x \approx 0.5\ \mathrm{\AA}$, $k_{\mathrm{Nyq}}^{\mathrm{fine}} \approx 6.28\ \mathrm{\AA}^{-1}$) is compressed to a coarse complex latent field $\mathbf{z} \in \mathbb{C}^{G_1 \times \dots \times G_d \times C}$ (spatial compression factor $s \in \{2, 4\}$ per axis, e.g., $128^2 \to 32^2 \times C$ or $64^3 \to 16^3 \times C$).

- **Solving the Roton Nyquist Bottleneck via Spectral Sub-band Folding + $U(1)$-Equivariant Complex ResNet/FNO**:
  - When $s = 4$ ($\Delta x_{\mathrm{lat}} = 2.0\ \mathrm{\AA}$), the naive coarse-grid Nyquist wavenumber is $\pi / 2.0 = 1.57\ \mathrm{\AA}^{-1} < k_{\mathrm{roton}} = 1.93\ \mathrm{\AA}^{-1}$.
  - To guarantee **zero aliasing loss of rotons AND sharp vortex cores**, the encoder maps $\psi$ into $C$ complex channels via an invertible/unitary **Fourier Sub-band Folding front-end** (partitioning $\tilde{\psi}(\mathbf{k})$ into the baseband hydrodynamic block plus high-$k$ roton-shell carrier blocks, followed by $U(1)$-equivariant complex residual layers on the $G^d$ coarse grid; the decoder applies the symmetric adjoint complex layers + sub-band unfolding).
- **Strict Global $U(1)$ Phase Equivariance**:
  - Every trainable layer in Encoder $\mathcal{E}$ and Decoder $\mathcal{D}$ must use **bias-free complex linear / 2D-or-3D spectral-conv operators** and **modulus-gated nonlinearities** $\phi(\mathbf{h}) = g(|\mathbf{h}|)\odot \mathbf{h}$ (where $g: \mathbb{R}_{\ge 0}^C \to \mathbb{R}^C$ is a smooth MLP/SiLU gate on channel magnitudes $|\mathbf{h}| = \sqrt{\mathrm{Re}(\mathbf{h})^2 + \mathrm{Im}(\mathbf{h})^2 + \epsilon^2}$).
  - Consequently, for **any** global phase $\alpha \in [0, 2\pi)$:
    $$\mathcal{E}(e^{i\alpha}\psi) = e^{i\alpha}\mathcal{E}(\psi), \qquad \mathcal{D}(e^{i\alpha}\mathbf{z}) = e^{i\alpha}\mathcal{D}(\mathbf{z})$$
    holds **to numerical machine precision**!
  - Include norm-alignment scaling so $\|\mathbf{z}\|_2^2 \Delta V_{\mathrm{lat}} = N_{\mathrm{He}} = \|\psi\|_2^2 \Delta V_{\mathrm{fine}}$ (or isometric Parseval penalty + exact norm projection if configured).
- **Singularity-Free Physics-Informed Autoencoder Loss**:
  $$\mathcal{L}_{\mathrm{AE}}(\psi, \hat{\psi}) = w_\psi \|\psi - \hat{\psi}\|_2^2 + w_\rho \||\psi|^2 - |\hat{\psi}|^2\|_2^2 + w_{\mathbf{j}} \|\mathbf{j}(\psi) - \mathbf{j}(\hat{\psi})\|_2^2 + w_{\omega} \|\boldsymbol{\omega}_{\mathrm{pseudo}}(\psi) - \boldsymbol{\omega}_{\mathrm{pseudo}}(\hat{\psi})\|_2^2 + w_{\mathrm{iso}}\left(\|\mathbf{z}\|_2^2 \Delta V_{\mathrm{lat}} - \|\psi\|_2^2 \Delta V_{\mathrm{fine}}\right)^2$$
  where:
  - Mass current: $\mathbf{j}(\psi) = \mathrm{Im}(\psi^* \nabla_{\mathrm{spec}} \psi)$,
  - Smooth polynomial pseudo-vorticity: $\boldsymbol{\omega}_{\mathrm{pseudo}}(\psi) = \nabla_{\mathrm{spec}}(\mathrm{Re}\,\psi) \times \nabla_{\mathrm{spec}}(\mathrm{Im}\,\psi)$ (in 2D, scalar $\partial_x\psi_{\mathrm{re}}\partial_y\psi_{\mathrm{im}} - \partial_y\psi_{\mathrm{re}}\partial_x\psi_{\mathrm{im}}$; in 3D, full 3-vector cross product). Zero divisions, zero branch-cut jumps, maximal gradient weight directly on quantized vortex cores!

### 3.2 Latent Superfluid + Impurity Hamiltonian (`hamiltonian.py`)
Define the $U(1)$-invariant, translation-invariant latent Hamiltonian:
$$\mathcal{H}_\theta(\mathbf{z}, \mathbf{z}^*, \mathbf{R}, \mathbf{P}) = \sum_{I=1}^M \frac{\|\mathbf{P}_I\|^2}{2 M_I} + \sum_{\mathbf{q} \in \mathcal{K}_{\mathrm{lat}}} \tilde{\mathbf{z}}^\dagger(\mathbf{q})\,\mathbf{D}_\theta(\mathbf{q})\,\tilde{\mathbf{z}}(\mathbf{q})\,\Delta V_{\mathrm{lat}} + \mathcal{U}_\theta(\boldsymbol{\rho}_z, \mathbf{R})$$
1. **Hermitian Latent Dispersion Operator $\mathbf{D}_\theta(\mathbf{q}) = \mathbf{D}_\theta^\dagger(\mathbf{q}) \in \mathbb{C}^{C \times C}$**:
   - Parameterized on coarse wavevectors $\mathbf{q}$ so each sub-band channel $c$ carries its effective carrier wavevector $\mathbf{k}_c^{(0)} + \mathbf{q}$ kinetic/dispersion matrix (initialized to the exact sub-band kinetic energy $\frac{\hbar^2 |\mathbf{k}_c^{(0)} + \mathbf{q}|^2}{2 m_4} \mathbf{I}_C$ plus learnable Hermitian cross-band coupling $\mathbf{A}_\theta(\mathbf{q}) + \mathbf{A}_\theta^\dagger(\mathbf{q})$).
2. **Modulus-Only Nonlinear & Impurity Interaction Functional $\mathcal{U}_\theta(\boldsymbol{\rho}_z, \mathbf{R})$**:
   - Depends on $\mathbf{z}$ **exclusively through per-voxel channel modulus-squared densities** $\rho_{z,\mathbf{g}, c} = |z_{\mathbf{g}, c}|^2 \ge 0$!
   - **Nonlocal He–He Latent Density Functional**: Spectral convolution ($\mathcal{F}^{-1}[\mathbf{W}_\theta(|\mathbf{q}|)\mathcal{F}[\delta\boldsymbol{\rho}_z]]$) + pointwise smooth polynomial / gated MLP potential energy density $u_\theta(\boldsymbol{\rho}_{z,\mathbf{g}}, (\mathcal{K}_\theta * \delta\boldsymbol{\rho}_z)_{\mathbf{g}})$ summed over all latent voxels $\mathbf{g}$.
   - **Zero-Egg-Box Spectral Particle-Mesh He–Impurity Coupling**:
     Evaluate the multi-channel bandlimited impurity potential field on the latent grid directly in Fourier space:
     $$V_{\mathrm{imp}, b}(\mathbf{x}_{\mathbf{g}}; \mathbf{R}) = \mathcal{F}^{-1}\!\left[\tilde{w}_{\theta, b}(|\mathbf{q}|)\sum_{I=1}^M s_{I,b}\,e^{-i\mathbf{q}\cdot\mathbf{R}_I}\right]_{\mathbf{g}}, \qquad b = 1,\dots,B$$
     coupled to $\boldsymbol{\rho}_{z,\mathbf{g}}$ via $\sum_{\mathbf{g}} \Phi_{\mathrm{int}, \theta}(\boldsymbol{\rho}_{z,\mathbf{g}}, \mathbf{V}_{\mathrm{imp}}(\mathbf{x}_{\mathbf{g}}; \mathbf{R}))\Delta V_{\mathrm{lat}}$, plus direct pairwise impurity interaction $\sum_{I<J} V_{\mathrm{imp\text{-}imp}}(\|\mathbf{R}_I - \mathbf{R}_J\|)$ (using minimum-image convention).
   - **Exact Symmetry Proof**: Because $\tilde{w}_{\theta, b}(|\mathbf{q}|)$ is bandlimited to the latent Nyquist grid, for any uniform latent state $\boldsymbol{\rho}_{z,\mathbf{g}} \equiv \bar{\boldsymbol{\rho}}$ and a single impurity at arbitrary continuous sub-voxel coordinates $\mathbf{R}_1 \in \mathbb{R}^d$, $\mathcal{U}_\theta(\bar{\boldsymbol{\rho}}, \mathbf{R}_1)$ is **strictly independent of $\mathbf{R}_1$ to machine precision** ($\nabla_{\mathbf{R}_1}\mathcal{U}_\theta(\bar{\boldsymbol{\rho}}, \mathbf{R}_1) = \mathbf{0}$)! Verify this in `tests/test_superfluid_cslwm.py`!

### 3.3 100%-Explicit Unitary–Symplectic Strang Integrator (`integrator.py`)
At macro-timestep $\Delta\tau$:
1. **Half Kinetic / Dispersion + Impurity Position Drift ($\Delta\tau / 2$)**:
   - In latent Fourier space, precompute or apply matrix exponential $\mathbf{U}_\theta(\mathbf{q}, \frac{\Delta\tau}{2}) = \exp\!\left(-\frac{i\Delta\tau}{2\hbar}\mathbf{D}_\theta(\mathbf{q})\right) \in U(C)$ (unitary to machine precision via `torch.linalg.eigh` of Hermitian $\mathbf{D}_\theta(\mathbf{q})$!):
     $$\tilde{\mathbf{z}}(\mathbf{q}) \leftarrow \mathbf{U}_\theta\!\left(\mathbf{q}, \frac{\Delta\tau}{2}\right)\tilde{\mathbf{z}}(\mathbf{q})$$
   - Drift impurity coordinates (wrapping into periodic box if `wrap_positions=True`, while keeping unwrapped coordinates for MSD / drag displacement tracking):
     $$\mathbf{R}_I \leftarrow \mathbf{R}_I + \frac{\Delta\tau}{2}\frac{\mathbf{P}_I}{M_I} A$$
     *(be meticulous with units: if $\mathbf{P}_I$ is stored as velocity $\mathbf{v}_I$ in $\mathrm{\AA/fs}$ or momentum $M_I \mathbf{v}_I$ in $\mathrm{amu\cdot\AA/fs}$, keep exact dimensional consistency with `EV_PER_AMU_A2_TO_A_PER_FS2` just like `src/pxd_md_world/integrator.py`!)*
2. **Full Nonlinear Interaction Kick ($\Delta\tau$, Single Autograd Pass, Zero Iterations!)**:
   - Compute $\boldsymbol{\rho}_z = |\mathbf{z}|^2$.
   - Evaluate scalar potential energy $U = \mathcal{U}_\theta(\boldsymbol{\rho}_z, \mathbf{R})$ and obtain **in one `torch.autograd.grad` call**:
     $$\mu_{\mathbf{g}, c} = \frac{1}{\Delta V_{\mathrm{lat}}}\frac{\partial \mathcal{U}_\theta}{\partial \rho_{z,\mathbf{g}, c}}, \qquad \mathbf{F}_I = -\nabla_{\mathbf{R}_I}\mathcal{U}_\theta(\boldsymbol{\rho}_z, \mathbf{R}).$$
   - Because $\dot{\rho}_{z,\mathbf{g}, c} \equiv 0$ throughout this sub-step, $\mu_{\mathbf{g}, c}$ is strictly constant over $[0, \Delta\tau]$, so the exact analytical Hamiltonian flow is:
     $$z_{\mathbf{g}, c} \leftarrow \exp\!\left(-\frac{i\Delta\tau}{\hbar}\mu_{\mathbf{g}, c}\right) z_{\mathbf{g}, c}, \qquad \mathbf{v}_I \leftarrow \mathbf{v}_I + \Delta\tau \frac{A}{M_I}\mathbf{F}_I.$$
3. **Half Kinetic / Dispersion + Impurity Position Drift ($\Delta\tau / 2$)**.

Also implement an **Unconstrained Dissipative Latent Baseline (`DissipativeLatentBaseline`)** in the same module (same latent dimension, trained with standard autoregressive 1-step/multi-step MSE on $\mathbf{z}_{t+1} = \mathbf{z}_t + \Delta\tau f_\phi(\mathbf{z}_t, \mathbf{R}_t, \mathbf{v}_t)$ without unitary/symplectic constraints) so Benchmark 1 provides an apples-to-apples ablation proving why symplectic structure is essential for superfluidity.

### 3.4 Finite-Temperature ($0 \le T < T_\lambda$) SPGPE Normal-Fluid Coupling (`spgpe_thermostat.py`)
To bridge $T = 0$ superfluidity and $0 < T < T_\lambda$ two-fluid dissipation (normal-fluid thermal excitations at temperature $T$ and normal-fluid drift velocity $\mathbf{v}_n$):
- Implement a symmetric **O–S–O** splitting around the symplectic step **S** above, where the **O-step** applies a projected complex Langevin / SPGPE relaxation step of duration $\Delta\tau / 2$ with dimensionless thermal damping coefficient $\gamma_{\mathrm{th}}(T) \ge 0$ (where $\gamma_{\mathrm{th}}(0) = 0$, e.g. Gorter–Mellink / normal-fraction scaling $\gamma_{\mathrm{th}}(T) = \gamma_0 (T / T_\lambda)^4$ for $T < T_\lambda = 2.1768\ \mathrm{K}$) plus optional BAOAB normal-fluid drag on impurities.
- At $T = 0$ ($\gamma_{\mathrm{th}} = 0$), the O-step is an exact no-op (`0` flops overhead, exact NVE superfluid conservation).
- At $T > 0$, thermal fluctuations inject complex Wiener noise scaled by $\sqrt{k_B T \gamma_{\mathrm{th}}(T)}$ while damping high-energy modes toward chemical potential $\mu_0$ in the normal-fluid rest frame, reproducing **vortex mutual friction** (kelvin-wave damping / vortex pair shrinkage at $T > 0$ vs perpetual translation at $T = 0$)!

---

## 4. Verification Suite (`tests/test_superfluid_cslwm.py`)

Write fast, deterministic CPU unit tests (`pytest -q` runs in $< 15\ \mathrm{s}$) verifying:
1. **Exact $^4\mathrm{He}$ Physical Constants & Bogoliubov Roton Calibration**:
   - $\frac{\hbar^2}{2 m_4 k_B} = 6.0596 \pm 0.001\ \mathrm{K\cdot\AA^2}$.
   - Oracle dispersion $\omega(k)$ matches $c_s = 238 \pm 3\ \mathrm{m/s}$, has a distinct maxon local maximum near $1.1\ \mathrm{\AA}^{-1}$ and roton local minimum near $1.93\ \mathrm{\AA}^{-1}$ ($\Delta_{\mathrm{roton}}/k_B \in [8.5, 8.8]\ \mathrm{K}$), and yields Landau critical velocity $v_L = \min_{k>0}\omega(k)/k \in [56, 62]\ \mathrm{m/s}$.
2. **Exact $U(1)$ Phase Equivariance & Vortex Topology**:
   - Autoencoder satisfies $\|\mathcal{E}(e^{i\alpha}\psi) - e^{i\alpha}\mathcal{E}(\psi)\|_\infty < 10^{-12}$ (in `float64`) for arbitrary $\alpha$.
   - On an analytic quantized vortex dipole state, polynomial pseudo-vorticity $\boldsymbol{\omega}_{\mathrm{pseudo}}$ peaks strictly at the $\pm 1$ vortex cores without NaN/Inf, and plaquette phase winding recovers $\pm 1$ circulation quanta.
3. **Zero Egg-Box Force & Exact Continuous Translational Symmetry**:
   - On a uniform latent condensate $\boldsymbol{\rho}_{z,\mathbf{g}} \equiv \bar{\boldsymbol{\rho}}$, moving an impurity across 37 arbitrary sub-voxel positions produces $\|\mathbf{F}_1\| < 10^{-13}\ \mathrm{eV/\AA}$ (`float64`).
   - Pairwise + field forces satisfy zero net force on translationally shifted joint states.
4. **Exact Machine-Precision Unitary–Symplectic Invariants**:
   - Over 500 macro-steps of coupled `CS-LWM` (nontrivial vortex field + 3 mobile impurities in `float64`):
     - Relative latent norm drift $\frac{|\|\mathbf{z}_{500}\|_2^2 - \|\mathbf{z}_0\|_2^2|}{\|\mathbf{z}_0\|_2^2} < 10^{-13}$!
     - Time-reversibility: running 50 steps forward with $+\Delta\tau$ then negating $\mathbf{v}_I \leftarrow -\mathbf{v}_I$ and conjugating/stepping backward with $-\Delta\tau$ recovers $(\mathbf{z}_0, \mathbf{R}_0, \mathbf{v}_0)$ to $< 10^{-12}$!
     - Bounded total latent Hamiltonian oscillation (zero secular drift, $< 10^{-4}$ relative oscillation, shrinking quadratically $O(\Delta\tau^2)$ when $\Delta\tau \to \Delta\tau/2$!).
5. **Finite-Temperature SPGPE Limit & Mutual Friction**:
   - At $T = 0\ \mathrm{K}$, O–S–O trajectory matches pure symplectic S trajectory bit-for-bit (`0.0` difference).
   - At $T = 1.6\ \mathrm{K}$, a counter-rotating 2D vortex dipole shrinks faster than at $T = 0\ \mathrm{K}$ due to thermal mutual friction.

---

## 5. GPU Training, Benchmarks & Discovery Experiment (`benchmarks/run_superfluid_he4_cslwm_bench.py`)

Execute production dataset generation, training, and benchmarking on the **`hpc-cluster` GPU cluster** (`jsub -q gpu -gpgpu 1`, following the strict cluster rules in `HPC_HYD81_300K_SPEC.md`: **never** run heavy compute on login nodes; sync code to a dedicated subfolder `/path/to/hpc_home/running/PxD_MD_World_v010_superfluid/`, submit 1 GPU job, and sync JSON + `.npz`/`.pt` checkpoints + rendered figures back to local `G:\antigravity\MD World Model`). Also support a `--fast-cpu` CLI flag so local verification can run anywhere.

### 5.1 Training Protocol (Zero Data Leakage)
- Generate diverse 2D ($128 \times 128$, $L = 64\ \mathrm{\AA}$, $\Delta x = 0.5\ \mathrm{\AA}$, $\Delta t_{\mathrm{oracle}} = 2.0\ \mathrm{fs}$) and/or 3D ($48^3$) nonlocal roton-calibrated $^4\mathrm{He}$ oracle trajectories containing:
  - Acoustic + roton wavepackets,
  - Quantized vortices ($\pm 1$ dipoles / vortex arrays),
  - Mobile repulsive atomic impurities ($M_{\mathrm{imp}} = 107.87\ \mathrm{amu}$, Ag atom in superfluid $^4\mathrm{He}$) at varied velocities and positions.
- **Stage 1**: Train the $U(1)$-equivariant roton-subband complex autoencoder ($128^2 \to 32^2 \times C$, macro-step $\Delta\tau = 20.0\ \mathrm{fs} = 10 \times \Delta t_{\mathrm{oracle}}$) with $\mathcal{L}_{\mathrm{AE}}$ (wavefunction + density + current $\mathbf{j}$ + pseudo-vorticity $\boldsymbol{\omega}_{\mathrm{pseudo}}$ + norm isometry).
- **Stage 2**: Freeze autoencoder and train `CS-LWM` $(\mathbf{D}_\theta, \mathcal{U}_\theta)$ via multi-step symplectic latent rollout loss + impurity force matching + Bogoliubov dispersion consistency, AND train `DissipativeLatentBaseline` on the exact same latent dataset for fair comparison.

### 5.2 Benchmark 1: Landau Critical Velocity Phase Transition & Long-Horizon Conservation
Sweep constant/initial impurity velocities $v \in [20, 35, 50, 65, 80, 100, 125]\ \mathrm{m/s}$ across the $^4\mathrm{He}$ Landau critical velocity ($v_L \approx 58\ \mathrm{m/s}$) on unseen initial configurations and compare **Fine-Grid Roton-DFT Oracle**, **`CS-LWM`**, and **`DissipativeLatentBaseline`**:
- Mean drag force $F_{\mathrm{drag}}(v)$ (or kinetic energy dissipation rate $-\mathrm{d}E_{\mathrm{imp}}/\mathrm{d}t$) vs $v$:
  - Subcritical ($v < v_L$): confirm Oracle and `CS-LWM` maintain **superfluid frictionless motion** ($F_{\mathrm{drag}} \approx 0$, zero secular energy loss over 2,000+ latent macro-steps = $40+\ \mathrm{ps}$), whereas `DissipativeLatentBaseline` exhibits spurious artificial viscosity / norm drift!
  - Supercritical ($v > v_L$): confirm onset of roton wake radiation and quantized vortex-dipole shedding with matching critical threshold and drag curve!
- Record wall-clock `ms / ps` speedup of `CS-LWM` vs Fine-Grid Oracle, latent norm drift ($< 10^{-13}$ in FP64 / $< 10^{-6}$ in FP32), field & vortex-core reconstruction accuracy, and finite-temperature ($T = 0\ \mathrm{K}$ vs $T = 1.8\ \mathrm{K}$) vortex-dipole decay curves.

### 5.3 Benchmark 2 (Discovery Showcase): Multi-Impurity Vortex Pinning & Assembly
In a larger domain / long-horizon multi-impurity rollout ($M = 6\text{–}8$ mobile Ag-like atomic impurities dispersed around quantized vortices in superfluid $^4\mathrm{He}$, evolved over long mesoscopic timescales up to $100\text{–}200\ \mathrm{ps}$ where fine-grid TD-DFT ensembles become expensive):
- Track impurity-to-vortex-core radial distances $r_{I,\mathrm{vortex}}(t)$, vortex-core density depletion $|\hat{\psi}(\mathbf{r}, t)|^2$, pseudo-vorticity $\boldsymbol{\omega}_{\mathrm{pseudo}}(\mathbf{r}, t)$, and impurity-impurity pair clustering / dimer-chain assembly inside the quantized vortex cores!
- Cross-validate a short window against the fine-grid Oracle to verify physical fidelity of the vortex-core Bernoulli capture force!

---

## 6. Deliverables

1. `src/pxd_md_world/superfluid/`:
   - `__init__.py`
   - `oracle_ot_gpe.py`
   - `autoencoder.py`
   - `hamiltonian.py`
   - `integrator.py`
   - `spgpe_thermostat.py`
2. `tests/test_superfluid_cslwm.py` (100% passing alongside all existing tests via `pytest -q`, zero `ruff` errors).
3. `benchmarks/run_superfluid_he4_cslwm_bench.py` + `benchmarks/superfluid_he4_cslwm_benchmark.json` (real GPU-measured quantitative results).
4. `scripts/render_superfluid_he4_results.py` producing:
   - `outputs/superfluid_he4_cslwm_summary.png` (4-panel publication figure: (a) Experimental vs calibrated $^4\mathrm{He}$ phonon–maxon–roton dispersion $\omega(k)$ & Landau slope $v_L$, (b) Landau critical velocity drag phase diagram comparing Oracle vs `CS-LWM` vs Dissipative Baseline, (c) Long-horizon particle-number & total-energy conservation + finite-$T$ SPGPE vortex mutual friction, (d) Multi-impurity vortex-pinning capture radius $r_{I,\mathrm{core}}(t)$ & assembly metrics).
   - `outputs/superfluid_he4_vortex_pinning.gif` (high-contrast animated visualization of superfluid density $|\hat{\psi}|^2$, quantized vortex cores / phase field, supercritical vortex shedding, and multi-impurity capture into vortex cores).
5. Append a concise, honest section to `README.md` documenting `pxd_md_world.superfluid` and the real measured metrics from `benchmarks/superfluid_he4_cslwm_benchmark.json`.
6. Do **NOT** commit or push to git.
