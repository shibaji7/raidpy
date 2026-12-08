"""_blend.py — Sigmoid GPI→IRI altitude blend helper.

Used by all four chemistry solvers to smooth the transition between the
GPI D-region ODE solution and the IRI background above the GPI domain.
"""

from __future__ import annotations

import numpy as np


def iri_blend_weight(
    alts_km: np.ndarray,
    center_km: float,
    width_km: float,
) -> np.ndarray:
    """Sigmoid weight for IRI blend: 0 = pure GPI, 1 = pure IRI.

    Parameters
    ----------
    alts_km : np.ndarray, shape (nalt,)
        Altitude grid [km].
    center_km : float
        Sigmoid centre altitude [km].  Default 90 km (GPI upper boundary).
    width_km : float
        10–90% transition width [km].  Set to 0 for a hard cutoff.

    Returns
    -------
    np.ndarray, shape (nalt,)
        Blend weight w(h) ∈ [0, 1].
    """
    if width_km <= 0.0:
        return np.where(alts_km >= center_km, 1.0, 0.0).astype(float)
    return 1.0 / (1.0 + np.exp(-(alts_km - center_km) / (width_km / 4.0)))
