"""sep_heating.py — Empirical SEP-driven electron temperature perturbation.

During Solar Energetic Particle (SEP) events the secondary electron cascade
from proton stopping deposits energy into the electron gas.  In the D region
(< 90 km) the electron-neutral cooling time is very short (< 10 s), so Te
stays near Tn and no significant perturbation arises.  In the E region
(90–130 km) the cooling weakens and ΔTe can reach 50–200 K for moderate to
strong events (Verronen et al. 2005; Turunen et al. 2009).

The empirical scaling implemented here is a power-law fit to EISCAT
observations during SEP events::

    ΔTe(h, t) = A · (q(h,t) / q₀)^β     [K],   h ≥ 90 km
    ΔTe(h, t) = 0                                h < 90 km

with default parameters A = 50 K, q₀ = 1×10⁴ cm⁻³ s⁻¹, β = 0.4 and a cap
of 300 K above background.  These values bracket the published range and can
be adjusted via keyword arguments.

The result is Te_nt of shape (ntime, nalt), ready to be passed to
``_build_result`` in ``pca.py``.

References
----------
Verronen, P. T., et al. (2005). Diurnal variation of ionospheric electron
concentration during a solar proton event. *Journal of Geophysical Research*,
110, A09S32. https://doi.org/10.1029/2004JA010934

Turunen, E., et al. (2009). Impact of different energies of precipitating
particles on NOx generation in the middle and upper atmosphere during the
Halloween 2003 solar proton event. *Journal of Atmospheric and Solar-Terrestrial
Physics*, 71(10–11), 1176–1189. https://doi.org/10.1016/j.jastp.2008.07.005
"""

from __future__ import annotations

import numpy as np

#: Altitude threshold [km] below which D-region fast cooling keeps ΔTe ≈ 0.
_D_E_BOUNDARY_KM: float = 90.0


def sep_electron_heating(
    Te_bg: np.ndarray,
    q_nt: np.ndarray,
    alts_km: np.ndarray,
    *,
    A: float = 50.0,
    q0: float = 1.0e4,
    beta: float = 0.4,
    delta_max: float = 300.0,
) -> np.ndarray:
    """Return time-varying electron temperature perturbed by SEP ionisation.

    Parameters
    ----------
    Te_bg : np.ndarray, shape (nalt,)
        Background electron temperature [K] from IRI-2020 on the path grid.
    q_nt : np.ndarray, shape (ntime, nalt)
        Proton ionisation rate [cm⁻³ s⁻¹] from ``ionisation_from_proton_spectrum``.
        Units must be cm⁻³ s⁻¹ to be consistent with the empirical q₀.
    alts_km : np.ndarray, shape (nalt,)
        Altitude grid [km].
    A : float, optional
        Amplitude coefficient [K] for the power-law scaling.  Default 50 K.
    q0 : float, optional
        Reference ionisation rate [cm⁻³ s⁻¹].  Default 1×10⁴ cm⁻³ s⁻¹.
    beta : float, optional
        Power-law exponent.  Default 0.4.
    delta_max : float, optional
        Maximum allowed ΔTe above background [K].  Default 300 K.

    Returns
    -------
    Te_nt : np.ndarray, shape (ntime, nalt)
        Electron temperature [K] at every (time, altitude) point.  Below
        90 km this equals ``Te_bg`` broadcast over time.  Above 90 km the
        empirical perturbation is added and capped at ``delta_max``.

    Notes
    -----
    The ionisation rate from ``ionisation_from_proton_spectrum`` is in m⁻³ s⁻¹.
    Pass it in m⁻³ s⁻¹ and use the default ``q0=1e10`` m⁻³ s⁻¹, or convert to
    cm⁻³ s⁻¹ (divide by 1e6) and keep the default ``q0=1e4`` cm⁻³ s⁻¹ — the
    ratio q/q0 is the same either way.  The default parameters here match the
    cm⁻³ s⁻¹ convention used in Verronen et al. (2005).
    """
    ntime, nalt = q_nt.shape

    # Broadcast background to (ntime, nalt) — below 90 km this is the answer.
    Te_nt = np.broadcast_to(Te_bg, (ntime, nalt)).copy()

    # Altitude mask for E region (>= 90 km)
    e_mask = alts_km >= _D_E_BOUNDARY_KM
    if not np.any(e_mask):
        return Te_nt

    # q safety: avoid 0^beta = 0 issues for zero flux (correct) and log(0)
    q_safe = np.maximum(q_nt[:, e_mask], 0.0)

    delta = A * (q_safe / q0) ** beta          # (ntime, n_e_alts)
    delta = np.minimum(delta, delta_max)        # cap

    Te_nt[:, e_mask] += delta

    return Te_nt
