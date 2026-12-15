"""Superfluid helium-4 in Å, fs, eV and amu.

The fine field has one complex amplitude per voxel. Latent fields add
a final sub-band axis. In both solvers a state is (field, positions,
momenta), with momenta = masses[:, None] * velocities in amu Å/fs.
"""

from .autoencoder import (
    RotonAutoencoder,
    UVComplexAutoencoder,
    autoencoder_loss,
    mass_current,
    plaquette_winding,
    pseudo_vorticity,
    subband_wavevectors,
)
from .hamiltonian import LatentHamiltonian
from .integrator import DissipativeLatentBaseline, LatentTrajectory, UnitarySymplecticIntegrator
from .oracle_ot_gpe import (
    ANGSTROM_PER_FS_TO_M_S,
    HBAR_EV_FS,
    HE4_MASS_AMU,
    KINETIC_EV_A2,
    RHO0,
    OTGPEOracle,
    bogoliubov_energy,
    density_kernel,
)
from .spgpe_thermostat import T_LAMBDA_K, SPGPEThermostat

__all__ = [
    "ANGSTROM_PER_FS_TO_M_S",
    "HBAR_EV_FS",
    "HE4_MASS_AMU",
    "KINETIC_EV_A2",
    "RHO0",
    "T_LAMBDA_K",
    "DissipativeLatentBaseline",
    "LatentHamiltonian",
    "LatentTrajectory",
    "OTGPEOracle",
    "RotonAutoencoder",
    "SPGPEThermostat",
    "UVComplexAutoencoder",
    "UnitarySymplecticIntegrator",
    "autoencoder_loss",
    "bogoliubov_energy",
    "density_kernel",
    "mass_current",
    "plaquette_winding",
    "pseudo_vorticity",
    "subband_wavevectors",
]
