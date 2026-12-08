"""raidpy.irradiance — Solar irradiance and photo-ionisation production rate.

Two modules:

``euvac.py`` — EUVAC+ 37-bin spectral model
    Scales the Richards et al. (1994) quiet-sun reference spectrum by F10.7
    and optionally injects GOES XRS fluxes into the two hard/soft X-ray bins
    for real-time flare modelling.  Key class: ``Euvac`` and its
    ``from_goes_dataset()`` factory for time-resolved (ntime, 37) flux arrays.

``chapman.py`` — Chapman photo-ionisation production rate
    Computes q(χ, h, t) [m⁻³ s⁻¹] via the plane-parallel optical depth
    integral.  The triple loop (time × wavelength × altitude) is Numba-JIT
    compiled with ``parallel=True`` for multi-core speedup.

Examples
--------
::

    import numpy as np
    from raidpy.irradiance import Euvac, production_rate

    flux_nt37 = Euvac.from_goes_dataset(f107d=120., f107a=110., xrs_dataset=xrs,
                                         times=times)
    q = production_rate(flux_nt37, nn, Tn, chi_deg, alts_km)
    # q.shape == (ntime, nalt), units m⁻³ s⁻¹
"""

from raidpy.irradiance.chapman import production_rate
from raidpy.irradiance.euvac import Euvac

__all__ = ["Euvac", "production_rate"]
