"""collision.py — Electron collision frequency models (Numba-JIT).

Four collision-frequency formulations are implemented, all operating on
1-D spatial grids of arbitrary length.  The same functions work identically
for NVIS altitude grids (nalt points) and oblique ray waypoint arrays
(nwaypoints points), so no path-type branching is needed here.

The four formulations
---------------------
+----------+-----------------------------------+----------------------------+
| Key      | Formula                           | Reference                  |
+==========+===================================+============================+
| FT       | See below (Friedrich-Tonker)      | Friedrich & Tonker (1983)  |
+----------+-----------------------------------+----------------------------+
| SN (en)  | Species-dependent en collisions   | Schunk & Nagy (2018) §4.4  |
+----------+-----------------------------------+----------------------------+
| SN (ei)  | Coulomb log for O₂⁺, O⁺          | Schunk & Nagy (2018) §4.4  |
+----------+-----------------------------------+----------------------------+
| AV_CC    | ν_CC  = 2.5 × ν_FT               | Chapman-Cowling limit      |
+----------+-----------------------------------+----------------------------+
| AV_MB    | ν_MB  = 1.5 × ν_FT               | Maxwell-Boltzmann average  |
+----------+-----------------------------------+----------------------------+

Friedrich-Tonker (FT)
~~~~~~~~~~~~~~~~~~~~~
The Friedrich-Tonker expression (Friedrich & Tonker 1983) is an empirical
fit to radar-derived collision frequencies in the mesosphere and lower
thermosphere::

    ν_FT = (2.637×10⁶ / √Tₑ  +  4.945×10⁵) × nₙ × kB × Tₙ

where:
* ``Tₑ`` — electron temperature [K]
* ``nₙ`` — total neutral number density [m⁻³]
* ``Tₙ`` — neutral temperature [K]
* ``kB`` — Boltzmann constant [J K⁻¹]

Units: s⁻¹.

Schunk-Nagy (SN)
~~~~~~~~~~~~~~~~
The Schunk & Nagy formulation (Ionospheres, 2nd ed. 2018, Table 4.1)
gives species-specific electron-neutral collision rates::

    ν_eN₂  = 2.33×10⁻¹⁷ nN₂ Tₑ (1 − 1.21×10⁻⁴ Tₑ)
    ν_eO₂  = 1.82×10⁻¹⁹ nO₂ √Tₑ (1 + 3.6×10⁻² √Tₑ)
    ν_eO   = 8.9×10⁻¹⁷ nO  Tₑ (1 + 5.7×10⁻⁴ Tₑ)
    ν_eHe  = 4.6×10⁻²² nHe Tₑ
    ν_eH   = 4.5×10⁻²¹ nH  Tₑ (1 − 1.35×10⁻⁴ Tₑ)

All densities in m⁻³, temperatures in K, result in s⁻¹.

The electron-ion Coulomb collision rate (SN ei)::

    ν_ei = 54.5 × nᵢ / Tₑ^1.5   [s⁻¹]

where nᵢ is the ion density of species i (typically O₂⁺ and O⁺).

Numba JIT
---------
The inner loops are decorated with ``@numba.njit`` for ~10–100× speed-up
over pure NumPy.  The JIT-compiled functions do not return named-tuple or
dataclass objects; the Python wrapper ``compute_collision()`` assembles the
``CollisionFrequencies`` dataclass.

References
----------
Friedrich, M., & Tonker, K. M. (1983).  Electron densities and collision
frequencies in the D-region.  *Advances in Space Research*, 2(10), 97–101.

Schunk, R. W., & Nagy, A. F. (2018).  *Ionospheres: Physics, Plasma Physics,
and Chemistry* (2nd ed.).  Cambridge University Press.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

from raidpy.constants import COLL
from raidpy.constants import kB as _kB

# ---------------------------------------------------------------------------
# Module-level scalars for Numba JIT (baked in at compile time)
# ---------------------------------------------------------------------------
_FT_A: float = COLL["ft_a"]
_FT_B: float = COLL["ft_b"]
_AV_CC: float = COLL["av_cc_factor"]
_AV_MB: float = COLL["av_mb_factor"]
_TE_FLOOR: float = COLL["Te_floor"]
_SN_N2_A: float = COLL["sn_N2_a"]
_SN_N2_B: float = COLL["sn_N2_b"]
_SN_O2_A: float = COLL["sn_O2_a"]
_SN_O2_B: float = COLL["sn_O2_b"]
_SN_O_A: float = COLL["sn_O_a"]
_SN_O_B: float = COLL["sn_O_b"]
_SN_HE_A: float = COLL["sn_He_a"]
_SN_H_A: float = COLL["sn_H_a"]
_SN_H_B: float = COLL["sn_H_b"]
_EI_COULOMB: float = COLL["ei_coulomb"]


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------


@dataclass
class CollisionFrequencies:
    """All four electron collision-frequency profiles, each in s⁻¹.

    Attributes
    ----------
    nu_ft : np.ndarray, shape (N,)
        Friedrich-Tonker collision frequency.  Used directly in the
        Sen-Wyller dispersion relation as the monoenergetic collision
        frequency, and as the base for AV_CC and AV_MB.
    nu_sn : np.ndarray, shape (N,)
        Schunk-Nagy total collision frequency (electron-neutral + electron-ion
        Coulomb).  Used in the Appleton-Hartree + SN formulation.
    nu_av_cc : np.ndarray, shape (N,)
        Appleton-Hartree + Chapman-Cowling collision frequency.
        ν_CC = 2.5 × ν_FT.  The factor 2.5 arises from averaging the
        Maxwellian velocity distribution using the Chapman-Cowling hard-sphere
        model (see Budden 1961, §3.9).
    nu_av_mb : np.ndarray, shape (N,)
        Appleton-Hartree + Maxwell-Boltzmann collision frequency.
        ν_MB = 1.5 × ν_FT.  The factor 1.5 corresponds to the
        Maxwell-Boltzmann soft-sphere (power-law) velocity averaging.
    """

    nu_ft: np.ndarray  # Friedrich-Tonker, s⁻¹
    nu_sn: np.ndarray  # Schunk-Nagy (en + ei), s⁻¹
    nu_av_cc: np.ndarray  # Chapman-Cowling = 2.5 × FT, s⁻¹
    nu_av_mb: np.ndarray  # Maxwell-Boltzmann = 1.5 × FT, s⁻¹


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_collision(
    Te: np.ndarray,
    Tn: np.ndarray,
    nn: dict,
    ion_frac: dict | None = None,
    ne: np.ndarray | None = None,
) -> CollisionFrequencies:
    """Compute all four electron collision-frequency profiles.

    Parameters
    ----------
    Te : np.ndarray, shape (N,)
        Electron temperature in K.  IRI fill values (< 0) are replaced by
        Tn before the calculation.
    Tn : np.ndarray, shape (N,)
        Neutral temperature in K (from MSIS).  Used in the FT formula.
    nn : dict
        Neutral species number densities in m⁻³.  Required keys for the
        full SN formulation: ``"nn"`` (total), ``"N2"``, ``"O2"``, ``"O"``,
        ``"He"``, ``"H"``.  Missing keys default to zero arrays.
    ion_frac : dict or None, optional
        Ion species fractions relative to electron density (dimensionless).
        Keys ``"O2"`` and ``"O"`` are used for the Coulomb electron-ion
        term.  If *None*, the ei term is omitted from ``nu_sn``.
    ne : np.ndarray or None, optional
        Electron density in m⁻³, shape (N,).  Required only when
        ``ion_frac`` is provided (to convert fractions to absolute ion
        densities for the Coulomb term).

    Returns
    -------
    CollisionFrequencies
        Dataclass with ``nu_ft``, ``nu_sn``, ``nu_av_cc``, ``nu_av_mb``.
        All values are non-negative; IRI fill-value guards are applied
        before the JIT call.

    Notes
    -----
    The units of all returned frequencies are **s⁻¹**.  To use them in the
    Appleton-Hartree formula the ratio ``Z = ν / ω`` (dimensionless) is
    computed in ``dispersion.py``, where ``ω = 2π f`` is the angular wave
    frequency.

    For typical D-region conditions (h = 70–80 km, f = 30 MHz)::

        ν_FT   ≈ 5 × 10⁶ s⁻¹
        ω      = 2π × 30×10⁶ ≈ 1.88 × 10⁸ s⁻¹
        Z = ν/ω ≈ 0.027

    So Z ≪ 1 at 30 MHz in the D-region; at lower frequencies (≤ 3 MHz) Z
    can approach unity and the choice of collision model matters much more.
    """
    N = len(Te)
    Te = np.asarray(Te, dtype=float)
    Tn = np.asarray(Tn, dtype=float)

    # Replace IRI fill values (Te < 0) with local neutral temperature;
    # this is physically reasonable because Te ≈ Tn in the D-region.
    Te = np.where(Te > 0.0, Te, Tn)

    # Extract neutral densities; default to zero for missing species
    nn_total = np.asarray(nn.get("nn", np.zeros(N)), dtype=float)
    nn_N2 = np.asarray(nn.get("N2", np.zeros(N)), dtype=float)
    nn_O2 = np.asarray(nn.get("O2", np.zeros(N)), dtype=float)
    nn_O = np.asarray(nn.get("O", np.zeros(N)), dtype=float)
    nn_He = np.asarray(nn.get("He", np.zeros(N)), dtype=float)
    nn_H = np.asarray(nn.get("H", np.zeros(N)), dtype=float)

    # JIT-compiled core: FT + SN electron-neutral
    nu_ft, nu_sn_en = _collision_jit(Te, Tn, nn_total, nn_N2, nn_O2, nn_O, nn_He, nn_H)

    # Optional Schunk-Nagy electron-ion Coulomb term
    nu_sn_ei = np.zeros(N)
    if ne is not None and ion_frac is not None:
        ne = np.asarray(ne, dtype=float)
        for ion in ("O2", "O"):
            # Convert ion fraction (dimensionless) → absolute ion density (m⁻³)
            ni = ne * np.asarray(ion_frac.get(ion, np.zeros(N)), dtype=float)
            nu_sn_ei += _sn_ei_jit(Te, ni)

    # Total SN = electron-neutral + Coulomb (all non-negative)
    nu_sn = nu_sn_en + nu_sn_ei
    # AV_CC and AV_MB are simple multiples of FT (averaging factors from
    # kinetic theory, independent of species composition).
    nu_av_cc = _AV_CC * nu_ft
    nu_av_mb = _AV_MB * nu_ft

    return CollisionFrequencies(
        nu_ft=nu_ft,
        nu_sn=np.maximum(nu_sn, 0.0),
        nu_av_cc=nu_av_cc,
        nu_av_mb=nu_av_mb,
    )


# ---------------------------------------------------------------------------
# JIT-compiled kernels
# ---------------------------------------------------------------------------


@numba.njit(cache=True)
def _collision_jit(Te, Tn, nn_total, nn_N2, nn_O2, nn_O, nn_He, nn_H):
    """Numba-JIT kernel: FT and SN electron-neutral collision frequencies.

    Parameters
    ----------
    Te, Tn, nn_total, nn_N2, nn_O2, nn_O, nn_He, nn_H : 1-D float64 arrays
        All shape (N,); densities in m⁻³, temperatures in K.

    Returns
    -------
    nu_ft : np.ndarray (N,)
        Friedrich-Tonker collision frequency, s⁻¹.
    nu_sn_en : np.ndarray (N,)
        Schunk-Nagy electron-neutral total, s⁻¹.

    Notes
    -----
    Temperature floors:

    * ``Te`` is floored at 100 K to avoid division by zero in the √Tₑ term.
    * ``Tn`` is floored at 100 K for the same reason.

    The Boltzmann constant used inside the JIT kernel is hard-coded to
    ``1.38066e-23 J K⁻¹``  (Numba cannot access module-level constants from
    the caller's namespace directly).
    """
    N = len(Te)
    nu_ft = np.empty(N)
    nu_sn_en = np.empty(N)

    for i in range(N):
        Te_i = max(Te[i], _TE_FLOOR)
        Tn_i = max(Tn[i], _TE_FLOOR)
        nn_i = max(nn_total[i], 0.0)

        nu_ft[i] = (_FT_A / (Te_i**0.5) + _FT_B) * nn_i * _kB * Tn_i

        sn = 0.0

        n_N2 = max(nn_N2[i], 0.0)
        sn += _SN_N2_A * n_N2 * Te_i * (1.0 - _SN_N2_B * Te_i)

        n_O2 = max(nn_O2[i], 0.0)
        sn += _SN_O2_A * n_O2 * (Te_i**0.5) * (1.0 + _SN_O2_B * Te_i**0.5)

        n_O = max(nn_O[i], 0.0)
        sn += _SN_O_A * n_O * Te_i * (1.0 + _SN_O_B * Te_i)

        n_He = max(nn_He[i], 0.0)
        sn += _SN_HE_A * n_He * Te_i

        n_H = max(nn_H[i], 0.0)
        sn += _SN_H_A * n_H * Te_i * (1.0 + _SN_H_B * Te_i)

        nu_sn_en[i] = max(sn, 0.0)

    return nu_ft, nu_sn_en


@numba.njit(cache=True)
def _sn_ei_jit(Te, ni):
    """Schunk-Nagy electron-ion Coulomb collision frequency (s⁻¹).

    For each ion species with number density ``nᵢ`` (m⁻³)::

        ν_ei = 54.5 × nᵢ / Tₑ^1.5

    This expression follows from Schunk & Nagy (2018), eq. (4.144), in SI
    units.  The Coulomb logarithm is implicit in the coefficient 54.5.

    Parameters
    ----------
    Te : np.ndarray (N,), float64
        Electron temperature, K.  Floored at 100 K internally.
    ni : np.ndarray (N,), float64
        Ion number density, m⁻³ (absolute, not fraction).

    Returns
    -------
    nu_ei : np.ndarray (N,)
        Coulomb electron-ion collision frequency, s⁻¹.

    Notes
    -----
    The Coulomb term is negligible in the D-region (ni ≪ nn) but becomes
    important in the E/F-region at high plasma densities.  For most SWF
    computations (D-region focus), this term contributes < 5% to the total
    collision frequency.
    """
    N = len(Te)
    nu = np.empty(N)
    for i in range(N):
        Te_i = max(Te[i], 100.0)
        # Avoid division by zero if ni is exactly zero
        nu[i] = _EI_COULOMB * max(ni[i], 0.0) / (Te_i**1.5)
    return nu
