"""raidpy.absorption — Electron collision frequencies and HF dispersion relations.

Two modules provide the core physics of HF radio wave absorption and phase shift:

``collision.py`` — Four electron collision-frequency models
    * FT  (Friedrich-Tonker 1983): empirical D-region fit
    * SN  (Schunk-Nagy 2018): species-dependent en + Coulomb ei
    * AV_CC: Chapman-Cowling limit, ν_CC = 2.5 × ν_FT
    * AV_MB: Maxwell-Boltzmann average, ν_MB = 1.5 × ν_FT
    All are Numba-JIT compiled for ~10–100× speedup over pure Python.

``dispersion.py`` — Appleton-Hartree (AH) and Sen-Wyller (SW) dispersion
    ``compute_ah(ne, nu, B_T, B_L, freq)`` — cold-plasma O-mode
    ``compute_sw(ne, nu, freq)``            — Sen-Wyller generalised AH
    ``integrate_path(kappa, mu, ds, freq)`` — path integral → β [dB] + Φ [rad]
    The SW C(p,y) integral uses 32-point Gauss-Laguerre quadrature (JIT).

Examples
--------
::

    import numpy as np
    from raidpy.absorption import compute_ah, integrate_path, CollisionFrequencies
    from raidpy.absorption.collision import compute_collision

    col = compute_collision(Te=Te, Tn=Tn, nn=nn)
    kappa, mu = compute_ah(ne, col.nu_av_cc, B_T, B_L, freq_hz=30e6)
    beta, phi = integrate_path(kappa, mu, ds_m=np.full(61, 1000.), freq_hz=30e6)
"""

from raidpy.absorption.collision import CollisionFrequencies
from raidpy.absorption.dispersion import compute_ah, compute_sw, integrate_path

__all__ = ["CollisionFrequencies", "compute_ah", "compute_sw", "integrate_path"]
