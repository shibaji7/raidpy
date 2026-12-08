"""raidpy.precipitation — HF absorption from energetic particle precipitation.

Two compute functions mirror the ``compute_swf`` top-level API but for
particle-driven rather than photon-driven ionisation:

``compute_pca(proton_flux, energy_bins_MeV, background, path)``
    Polar Cap Absorption from GOES P1–P7 integral proton channels.
    Uses NIST PSTAR stopping power to compute the D-region ionisation rate,
    then feeds it into the GPI solver.  PCA events last hours to days and
    affect the entire sunlit polar cap (MLAT > 60°).

``compute_aa(electron_flux, energy_bins_keV, background, path)``
    Auroral Absorption from energetic electron precipitation (POES, MetOp,
    OVATION).  Uses NIST ESTAR stopping power.  AA events last minutes to
    hours in the auroral oval (MLAT 65°–75°).

Both functions return the same ``AbsorptionResult`` container as
``compute_swf``, enabling direct comparison of all three absorption drivers.

Examples
--------
::

    from raidpy.precipitation import compute_pca, compute_aa

    pca_result = compute_pca(proton_flux, E_MeV, background, nvis_path)
    aa_result  = compute_aa(electron_flux, E_keV, background, nvis_path)
    print(f"PCA peak: {pca_result.beta_ah_cc.max():.1f} dB")
    print(f"AA peak:  {aa_result.beta_ah_cc.max():.1f} dB")
"""

from raidpy.precipitation.aa import compute_aa
from raidpy.precipitation.pca import compute_pca

__all__ = ["compute_pca", "compute_aa"]
