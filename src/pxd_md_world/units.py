"""Internal units are Å, fs, eV and amu.

One fs is FS_TO_ASE_TIME in the ASE mechanical time unit
Å sqrt(amu/eV). The specified constants differ slightly from ASE builds
that use older CODATA tables.
"""

from math import sqrt

EV_PER_AMU_A2_TO_A_PER_FS2 = 0.009648533212331001
FS_TO_ASE_TIME = sqrt(EV_PER_AMU_A2_TO_A_PER_FS2)
KB_EV_PER_K = 8.617333262e-5
