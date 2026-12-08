"""chapman.py — Chapman ionisation production rate q(χ, h, t).

Implements the classic Chapman (1931) photo-ionisation production rate
integral, following the formulation in Schunk & Nagy (2018), equations
9.17 and 9.24.  The output is the primary electron production rate
q(h,t) [m⁻³ s⁻¹] which drives the GPI D-region chemistry solver.

Physical model
--------------
For each wavelength bin λ and neutral species s, the photon flux I₀(λ, t)
attenuates exponentially with the column optical depth above altitude h::

    τ(λ, h, t) = sec(χ) × Σ_s [ n_s(h) × σ_abs(λ,s) × H_s(h) ]

where:

* χ           — solar zenith angle [rad]
* n_s(h)      — neutral number density of species s at altitude h [m⁻³]
* σ_abs(λ,s)  — photo-absorption cross-section [m²]
* H_s(h)      — pressure scale height of species s: H_s = k_B T_n / (m_s × g)

The attenuated flux I(λ, h, t) = I₀(λ, t) × exp(−τ) then produces primary
and secondary ion pairs::

    P_e(λ, h, t) = Σ_s [ n_s(h) × I(λ,h,t) × σ_abs(λ,s) × Σ_k br_k(λ,s) ]
    S_e(λ, h, t) = P_e × η(λ, s)   [secondary via Auger / photoelectrons]

    q(h, t) = Σ_λ Σ_s [ P_e + S_e ]

Note on the optical depth approximation
-----------------------------------------
The Chapman function Ch(χ, h) is approximated here by sec(χ) (plane-parallel
atmosphere).  This is accurate to < 5% for χ < 75°.  At χ ≥ 90° (nightside /
terminator), sec(χ) → ∞ and τ → ∞, so the attenuated flux exp(−τ) → 0,
correctly yielding zero production on the nightside.  A large cutoff value
(sec_chi = 1e6) is used numerically to avoid overflow.

Numba JIT compilation
----------------------
The triple loop over (time, wavelength, altitude) — typically 60 × 37 × 61 =
≈ 135,000 iterations — is compiled with ``@numba.njit(parallel=True)`` so
that the time axis is parallelised across CPU cores.  On a 4-core laptop this
gives a ~3× speedup relative to pure Python/NumPy.

Altitude grid
-------------
The production rate is computed on the same altitude grid as the ionospheric
background (``alts_km``, typically 60–120 km for the D-region).  The
gravitational acceleration g(h) is height-dependent via

    g(h) = g₀ / (1 + h/R_Earth)²

where g₀ = 9.81 m s⁻² and R_Earth = 6.371×10⁶ m.

Usage
-----
::

    import numpy as np
    from raidpy.irradiance.chapman import production_rate
    from raidpy.irradiance.euvac import Euvac

    alts_km   = np.arange(60., 121., 1.)      # 61-point D-region grid
    flux_nt37 = Euvac.from_goes_dataset(f107d, f107a, xrs_ds, times)
    chi_deg   = np.full(len(times), 30.0)      # 30° SZA throughout

    q = production_rate(flux_nt37, nn, Tn, chi_deg, alts_km)
    # q.shape == (ntime, 61)  in m⁻³ s⁻¹

References
----------
Chapman, S. (1931). The absorption and dissociative or ionizing effect of
monochromatic radiation in an atmosphere on a rotating earth, part 2.
*Proceedings of the Physical Society*, 43, 483–501.

Schunk, R. W., & Nagy, A. F. (2018). *Ionospheres: Physics, Plasma Physics,
and Chemistry* (2nd ed.), §9.3. Cambridge University Press.
"""

from __future__ import annotations

import numba
import numpy as np

from raidpy.constants import IRR
from raidpy.constants import Re_m as _Re_m
from raidpy.constants import amu as _AMU
from raidpy.constants import g0 as _G0
from raidpy.constants import kB as _BOLTZ
from raidpy.irradiance.euvac import (
    BR_SUB_TYPES,
    BR_VALUES,
    ETA,
    ION_THRESH,
    XSEC_ABS,
)

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------


#: Species included in the optical depth integral (dominant D-region absorbers)
_SPECIES = ("O", "O2", "N2", "NO")

#: Molecular masses [amu] for pressure scale height H_s = k_B T_n / (m_s g)
_MASS = {
    sp: IRR[f"mass_{sp}"]
    for sp in ("O", "O2", "N2", "NO", "H", "He", "CO", "CO2", "H2O")
}

# Numba-visible module-level scalars (baked in at JIT compile time)
_BOLTZ_NB: float = _BOLTZ
_AMU_NB: float = _AMU
_SZA_DEG_MAX: float = IRR["sza_deg_max"]
_SZA_SEC_MAX: float = IRR["sza_sec_max"]


def production_rate(
    flux_nt37: np.ndarray,
    nn: dict,
    Tn: np.ndarray,
    chi_deg: np.ndarray,
    alts_km: np.ndarray,
) -> np.ndarray:
    """Compute the Chapman photo-ionisation production rate q(h, t).

    Implements Σ_λ Σ_s [P_e + S_e] for the four D-region species (O, O₂,
    N₂, NO) using the Numba-JIT inner kernel ``_production_jit``.

    Parameters
    ----------
    flux_nt37 : np.ndarray, shape (ntime, 37)
        Solar photon flux [photon m⁻² s⁻¹] at each EUVAC wavelength bin and
        time step.  Typically produced by ``Euvac.from_goes_dataset()``.
    nn : dict
        Neutral species number densities [m⁻³] at each altitude.
        Required keys: ``"O"``, ``"O2"``, ``"N2"``, ``"NO"``.
        Missing keys default to zero arrays of length ``nalt``.
    Tn : np.ndarray, shape (nalt,)
        Neutral temperature [K] from MSIS.  Used to compute pressure scale
        heights H_s(h) = k_B × Tn(h) / (m_s × g(h)).
    chi_deg : np.ndarray, shape (ntime,) or (ntime, nalt)
        Solar zenith angle [degrees].  If 1-D, the same SZA is applied at
        all altitudes at each time step (valid for NVIS / single-station).
        For precise ray-tracing, pass a 2-D array.
    alts_km : np.ndarray, shape (nalt,)
        Altitude grid [km].  Must be monotonically increasing.  Typically
        60–120 km for D-region computations.

    Returns
    -------
    np.ndarray, shape (ntime, nalt)
        Total electron production rate q [m⁻³ s⁻¹] from all species and
        wavelength bins.  Values are non-negative (floor at 0 from exp(−τ)).

    Notes
    -----
    **Altitude range**: For D-region SWF computations, ``alts_km`` should
    span 60–90 km where photo-ionisation by EUV/X-rays peaks.  Including
    higher altitudes is harmless (the neutral density falls off exponentially)
    but adds computation time.

    **SZA treatment**: The plane-parallel approximation sec(χ) is used for
    χ < 89.9°.  For χ ≥ 89.9° the function sets sec(χ) = 10⁶, effectively
    making τ → ∞ and exp(−τ) → 0 (no dayside production beyond the terminator).

    **Performance**: On a typical D-region grid (60 times × 61 altitudes ×
    37 bins), this function runs in ~0.05 s on a 4-core CPU with Numba JIT.
    The first call takes ~2 s for JIT compilation (cached thereafter).

    Examples
    --------
    ::

        import numpy as np
        from raidpy.irradiance.euvac import Euvac
        from raidpy.irradiance.chapman import production_rate
        from pysolar.solar import get_altitude_fast
        from datetime import datetime, timezone

        alts_km   = np.arange(60., 121., 1.)
        # Build a 60-minute, 1-minute cadence SZA time series
        times     = [datetime(2015, 3, 11, 16, m, tzinfo=timezone.utc) for m in range(60)]
        chi_deg   = np.array([90.0 - get_altitude_fast(45.4, -75.5, t) for t in times])
        flux_nt37 = Euvac.from_goes_dataset(120.0, 110.0, xrs_ds, times=np.array(times))
        q = production_rate(flux_nt37, nn_dict, Tn_arr, chi_deg, alts_km)
    """
    ntime, n37 = flux_nt37.shape
    nalt = len(alts_km)
    alts_m = alts_km * 1e3

    # Height-dependent gravitational acceleration g(h) [m s⁻²]
    g = _G0 / (1.0 + alts_m / _Re_m) ** 2  # (nalt,)

    species = _SPECIES
    nsp = len(species)

    # Stack per-species arrays into 2-D arrays for the JIT kernel
    nn_arr = np.stack(
        [nn.get(sp, np.zeros(nalt)) for sp in species], axis=0
    )  # (nsp, nalt)
    xsec_arr = np.stack([XSEC_ABS[sp] for sp in species], axis=0)  # (nsp, 37)
    mass_arr = np.array([_MASS[sp] for sp in species])  # (nsp,) amu
    thresh_arr = np.array([ION_THRESH[sp] for sp in species])  # (nsp,) m

    # Secondary ionisation efficiency summed over available species arrays
    eta_arr = np.stack(
        [ETA.get(sp, np.zeros(37)) for sp in species], axis=0
    )  # (nsp, 37)

    # Total branching ratio per species per bin: Σ_k br_k (usually ≤ 1)
    # Chapman production sums over all ionisation products so we just need
    # the total fraction, not the individual sub-types.
    br_total = np.zeros((nsp, 37))
    for i, sp in enumerate(species):
        for sub in BR_SUB_TYPES.get(sp, []):
            br_total[i] += BR_VALUES[sp][sub]

    # Broadcast SZA to (ntime, nalt) if provided as 1-D (ntime,)
    if chi_deg.ndim == 1:
        chi_2d = np.broadcast_to(chi_deg[:, np.newaxis], (ntime, nalt)).copy()
    else:
        chi_2d = chi_deg

    q = _production_jit(
        flux_nt37,
        nn_arr,
        xsec_arr,
        eta_arr,
        br_total,
        Tn,
        g,
        mass_arr,
        thresh_arr,
        chi_2d,
        alts_m,
    )
    return q


@numba.njit(parallel=True, cache=True)
def _production_jit(
    flux,  # (ntime, 37) photon m⁻² s⁻¹
    nn_arr,  # (nsp, nalt) m⁻³
    xsec_arr,  # (nsp, 37) m²
    eta_arr,  # (nsp, 37) ion pairs per photon
    br_total,  # (nsp, 37) total branching fraction
    Tn,  # (nalt,) K
    g,  # (nalt,) m s⁻²
    mass_arr,  # (nsp,) amu
    thresh_arr,  # (nsp,) m — not used directly; check done via xsec_arr == 0
    chi_2d,  # (ntime, nalt) degrees
    alts_m,  # (nalt,) m
):
    """Numba-JIT inner loop: Chapman production rate triple sum.

    Evaluates::

        q(t, h) = Σ_λ Σ_s [n_s(h) × I₀(λ,t) × exp(−τ(λ,h,t)) × σ(λ,s)
                  × br_total(λ,s) × (1 + η(λ,s))]

    where τ(λ,h,t) = sec(χ(t,h)) × Σ_s [n_s(h) × σ(λ,s) × H_s(h)].

    Parallelised over the time axis (numba.prange) so multiple time steps
    run concurrently on available CPU cores.

    Parameters
    ----------
    (All parameters are pre-formatted numpy arrays; see production_rate().)

    Returns
    -------
    q : np.ndarray, shape (ntime, nalt)
        Production rate [m⁻³ s⁻¹].  Guaranteed non-negative.

    Notes
    -----
    The Boltzmann constant and AMU are hard-coded because Numba cannot access
    module-level constants from the caller's namespace in ``@njit`` mode.

    Bins with zero cross-section (``xsec_arr[i, j] == 0``) are skipped for
    both the τ integral and the P_e term — this is correct because a zero
    cross-section means the photon cannot interact with that species.
    """
    ntime = flux.shape[0]
    n37 = flux.shape[1]
    nsp = nn_arr.shape[0]
    nalt = nn_arr.shape[1]

    # Pre-compute pressure scale heights H_s(h) = kB Tn / (g × m_s) [m]
    Hp = np.empty((nsp, nalt))
    for i in numba.prange(nsp):
        for h in range(nalt):
            Hp[i, h] = _BOLTZ_NB * Tn[h] / (g[h] * mass_arr[i] * _AMU_NB)

    q = np.zeros((ntime, nalt))

    # Outer loop parallelised over time; inner loops are sequential
    for t in numba.prange(ntime):
        for j in range(n37):
            Io = flux[t, j]
            if Io <= 0.0:
                continue  # zero flux bin — skip all altitudes

            for h in range(nalt):
                chi = chi_2d[t, h]

                # Plane-parallel sec(χ): clamp at 89.9° to avoid overflow
                if chi >= _SZA_DEG_MAX:
                    sec_chi = _SZA_SEC_MAX
                else:
                    cos_chi = np.cos(chi * (3.14159265358979 / 180.0))
                    sec_chi = 1.0 / cos_chi

                # Optical depth τ = sec(χ) × Σ_s [n_s σ_abs H_s]
                tau = 0.0
                for i in range(nsp):
                    sigma = xsec_arr[i, j]
                    if sigma == 0.0:
                        continue
                    tau += nn_arr[i, h] * sigma * Hp[i, h]
                tau *= sec_chi

                att = np.exp(-tau)  # attenuation factor: exp(−τ)

                # Primary and secondary production: P_e + S_e for each species
                dq = 0.0
                for i in range(nsp):
                    sigma = xsec_arr[i, j]
                    if sigma == 0.0:
                        continue
                    br = br_total[i, j]
                    eta = eta_arr[i, j]
                    Pe = nn_arr[i, h] * Io * att * sigma * br
                    Se = Pe * eta  # secondary ionisation
                    dq += Pe + Se

                q[t, h] += dq

    return q
