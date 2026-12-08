"""six_species.py — 6-species D-region ion chemistry solver for SPE/PCA events.

Extends the 4-species GPI scheme by resolving the primary-ion / cluster-ion
bifurcation that dominates D-region chemistry below ~80 km at high latitudes.

Species vector  y = [Ne, Np1, Np2, Npc, Nm, Nmc]
------------------------------------------------------------------------------
  Ne   — free electrons                            [m⁻³]
  Np1  — primary positive ions: NO⁺               [m⁻³]
  Np2  — primary positive ions: O₂⁺               [m⁻³]
  Npc  — cluster positive ions: H₃O⁺·(H₂O)n      [m⁻³]
  Nm   — primary negative ions: O₂⁻               [m⁻³]
  Nmc  — cluster negative ions: CO₃⁻              [m⁻³]

ODE system
----------
The coupled continuity equations follow Verronen et al. (2005) reduced scheme
and Reid (1974), adapted to SI units:

    dNe/dt  = q − α₁·Ne·Np1 − α₂·Ne·Np2 − αc·Ne·Npc
              − β·Ne + γ₁·Nm + γc·Nmc

    dNp1/dt = fN·q − kc·Np1 − α₁·Ne·Np1 − αmn·(Nm+Nmc)·Np1

    dNp2/dt = fO·q − kc·Np2 − α₂·Ne·Np2 − αmn·(Nm+Nmc)·Np2

    dNpc/dt = kc·(Np1 + Np2) − αc·Ne·Npc − αmn·(Nm+Nmc)·Npc

    dNm/dt  = β·Ne − γ₁·Nm − katt·Nm − αmn·Nm·(Np1+Np2+Npc)

    dNmc/dt = katt·Nm − γc·Nmc − αmn·Nmc·(Np1+Np2+Npc)

Rate constants
--------------
+-------+-------------------------------------------------+---------------------+
| Sym.  | Process                                         | Value (300 K)       |
+=======+=================================================+=====================+
| α₁    | NO⁺ + e⁻ → N + O                               | 4.0×10⁻⁸ m³/s      |
+-------+-------------------------------------------------+---------------------+
| α₂    | O₂⁺ + e⁻ → O + O                               | 2.0×10⁻⁷ m³/s      |
+-------+-------------------------------------------------+---------------------+
| αc    | H₃O⁺·(H₂O)n + e⁻ → neutrals                   | 1.0×10⁻⁶ m³/s      |
+-------+-------------------------------------------------+---------------------+
| αmn   | ion⁺ + ion⁻ → neutrals                         | 1.0×10⁻¹³ m³/s     |
+-------+-------------------------------------------------+---------------------+
| β     | 3-body O₂ attachment (altitude-dependent)       | ~10⁻³ s⁻¹ @ 70 km  |
+-------+-------------------------------------------------+---------------------+
| γ₁    | O₂⁻ + hν → O₂ + e⁻ (photodetachment)          | 5×10⁻³ s⁻¹ (day)   |
+-------+-------------------------------------------------+---------------------+
| γc    | CO₃⁻ + hν → CO₃ + e⁻                          | 1×10⁻³ s⁻¹ (day)   |
+-------+-------------------------------------------------+---------------------+
| kc    | NO⁺/O₂⁺ → H₃O⁺·(H₂O)n  (3-body clustering)   | ~1e-31·n² s⁻¹       |
+-------+-------------------------------------------------+---------------------+
| katt  | O₂⁻ + CO₂ + M → CO₃⁻ + O₂  (3-body)          | ~1.6e-44·n² s⁻¹     |
+-------+-------------------------------------------------+---------------------+

Dissociative recombination temperature dependence (Sheehan & St.-Maurice 2004):

    α₁(Tₑ) = 4.0×10⁻⁸ × (300/Tₑ)^{0.85}   m³/s
    α₂(Tₑ) = 2.0×10⁻⁷ × (300/Tₑ)^{0.70}   m³/s
    αc(Tₑ) = 1.0×10⁻⁶ × (300/Tₑ)^{0.50}   m³/s

Ionisation branching fraction fN / fO
--------------------------------------
The ratio of NO⁺ to O₂⁺ production depends on the primary ionisation
mechanism (EUV vs. particle) and altitude.  At lower altitudes NO⁺
is dominant (via N₂⁺ + O → NO⁺ + N charge transfer); O₂⁺ dominates
at higher altitudes where direct EUV photoionisation of O₂ prevails:

    fN(h) = 0.6 − 0.2 × (h − 60) / 30      (linear, 0.6 at 60 km → 0.4 at 90 km)
    fO(h) = 1 − fN(h)

This parameterisation follows Lehtinen & Turunen (1997) Table 1.

When to use
-----------
Use ``SixSpeciesSolver`` for:
  - Polar Cap Absorption (PCA) from moderate-to-strong Solar Proton Events
    (GOES P5 channel > 10 pfu at >10 MeV).
  - Any scenario where absorption is > 3 dB and originates below ~80 km,
    where the cluster-ion regime dominates.

For weak events or mid-latitude SWF, use ``GPISolver`` or ``PolarGPISolver``.
For very strong SPEs or when NOx/HOx feedback is needed, use ``SICReducedSolver``.

Output
------
Returns ``SixSpeciesResult``.  Call ``.to_gpi_result()`` for a ``GPIResult``-
compatible container that plugs directly into the downstream absorption pipeline.

References
----------
Verronen, P. T., et al. (2005). Ann. Geophys., 23, 2343–2355.
Reid, G. C. (1974). J. Geophys. Res., 79, 5227–5234.
Lehtinen, N. G., & Turunen, E. (1997). J. Geophys. Res., 102, 22481–22496.
Sheehan, C. H., & St.-Maurice, J.-P. (2004). J. Geophys. Res., 109, A03302.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from loguru import logger
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

from raidpy.chemistry._blend import iri_blend_weight
from raidpy.chemistry.gpi import GPIResult
from raidpy.constants import CHEM as _CHEM
from raidpy.constants import GPI as _GPI
from raidpy.constants import SIX as _SIX
from raidpy.chemistry._threads import ode_n_jobs

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------


_K3_CO2: float = _SIX["K3_CO2"]
_F_CO2: float = _SIX["F_CO2"]


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------


@dataclass
class SixSpeciesResult:
    """Output of the 6-species D-region chemistry solver.

    All arrays have shape (ntime, nalt).

    Attributes
    ----------
    time_s:
        Time axis [s from start], shape (ntime,).
    Ne:
        Free electrons [m⁻³].
    Np_NO:
        NO⁺ primary positive ion density [m⁻³].
    Np_O2:
        O₂⁺ primary positive ion density [m⁻³].
    Np_cl:
        H₃O⁺·(H₂O)n cluster positive ion density [m⁻³].
    Nm_O2:
        O₂⁻ primary negative ion density [m⁻³].
    Nm_CO3:
        CO₃⁻ cluster negative ion density [m⁻³].

    Notes
    -----
    Charge quasi-neutrality:  Ne + Nm_O2 + Nm_CO3 ≈ Np_NO + Np_O2 + Np_cl.
    Minor (~10–20%) violation is normal from adaptive stepping.
    """

    time_s: np.ndarray  # (ntime,)
    Ne: np.ndarray  # (ntime, nalt)
    Np_NO: np.ndarray  # (ntime, nalt)
    Np_O2: np.ndarray  # (ntime, nalt)
    Np_cl: np.ndarray  # (ntime, nalt)
    Nm_O2: np.ndarray  # (ntime, nalt)
    Nm_CO3: np.ndarray  # (ntime, nalt)

    def to_gpi_result(self) -> GPIResult:
        """Map to a ``GPIResult`` for use with the downstream absorption pipeline.

        Lumps Np_NO + Np_O2 → Np (primary positive ions) and
        Np_cl → Nxp (cluster positive ions), Nm_O2 + Nm_CO3 → Nm (negative ions).
        Ne is passed through unchanged.

        Returns
        -------
        gpi : GPIResult
            Compatible with ``compute_collision()`` and ``integrate_path()``.
        """
        return GPIResult(
            time_s=self.time_s,
            Ne=self.Ne,
            Nm=self.Nm_O2 + self.Nm_CO3,
            Np=self.Np_NO + self.Np_O2,
            Nxp=self.Np_cl,
        )


# ---------------------------------------------------------------------------
# SixSpeciesSolver
# ---------------------------------------------------------------------------


class SixSpeciesSolver:
    """6-species D-region ion chemistry solver.

    Parameters
    ----------
    q_nt:
        Photo-/particle-ionisation production rate [m⁻³ s⁻¹], shape (ntime, nalt).
    Ne_iri:
        IRI background electron density [m⁻³], shape (nalt,).
    Tn:
        Neutral temperature [K], shape (nalt,).
    Te:
        Electron temperature [K], shape (nalt,).  Negative fill values → Tn.
    nn:
        Neutral species dict [m⁻³] with keys ``"O2"``, ``"N2"``, ``"nn"``.
    alts_km:
        Altitude grid [km], shape (nalt,).
    t_eval:
        Evaluation times [s], shape (ntime,).
    daytime:
        If ``True`` (default), photodetachment rates γ₁ and γc are active.
        Set ``False`` for nighttime or polar-night events.
    alt_min_km:
        Lower D-region boundary [km].  Default 60.
    alt_max_km:
        Upper D-region boundary [km].  Default 90.
    rtol:
        ODE relative tolerance.  Default 1e-5.
    atol:
        ODE absolute tolerance.  Default 1e-10.
    ode_method:
        scipy solve_ivp method.  Default ``"LSODA"`` (handles stiff six-species system well).

    Notes
    -----
    The solver always applies temperature-corrected αd values (altitude-
    dependent arrays), unlike the scalar αd used in ``GPISolver``.  This
    is significant below 70 km where Te is low and αc (cluster) is the
    dominant loss term.
    """

    def __init__(
        self,
        q_nt: np.ndarray,
        Ne_iri: np.ndarray,
        Tn: np.ndarray,
        Te: np.ndarray,
        nn: dict,
        alts_km: np.ndarray,
        t_eval: np.ndarray,
        daytime: bool = True,
        alt_min_km: float = 60.0,
        alt_max_km: float = 90.0,
        rtol: float = 1e-5,
        atol: float = 1e-10,
        ode_method: str = "LSODA",
        blend_center_km: float = _CHEM["blend_center_km"],
        blend_width_km: float = _CHEM["blend_width_km"],
    ) -> None:
        self.q_nt = q_nt
        self.Ne_iri = Ne_iri
        self.Tn = Tn
        self.Te = Te
        self.nn = nn
        self.alts_km = alts_km
        self.t_eval = t_eval
        self.daytime = daytime
        self.alt_min = alt_min_km
        self.alt_max = alt_max_km
        self.rtol = rtol
        self.atol = atol
        self.ode_method = ode_method
        self.blend_center_km = blend_center_km
        self.blend_width_km = blend_width_km

        self._compute_rate_constants()

    # ------------------------------------------------------------------
    # Rate constants
    # ------------------------------------------------------------------

    def _compute_rate_constants(self) -> None:
        """Pre-compute altitude-dependent 6-species rate constants.

        Sets the following (nalt,) arrays:

        ``alpha1``, ``alpha2``, ``alphac``
            Temperature-corrected dissociative recombination rates [m³/s].
        ``alphamn``
            Ion-ion mutual neutralization rate [m³/s] (temperature-independent).
        ``beta``
            Effective electron attachment rate [s⁻¹].
        ``kc``
            Clustering rate NO⁺/O₂⁺ → cluster⁺ [s⁻¹].
        ``katt``
            O₂⁻ → CO₃⁻ conversion rate [s⁻¹].
        ``gamma1``, ``gammac``
            Photodetachment rates [s⁻¹] (zero if daytime=False).
        ``fN``, ``fO``
            Ionisation branching fractions to NO⁺ and O₂⁺ (dimensionless).
        """
        Te = np.maximum(self.Te, 100.0)

        N_O2 = self.nn.get("O2", np.zeros_like(self.alts_km)) * 1e-6  # cm⁻³
        N_N2 = self.nn.get("N2", np.zeros_like(self.alts_km)) * 1e-6
        N = self.nn.get("nn", N_O2 + N_N2) * 1e-6

        # --- Temperature-corrected dissociative recombination [m³/s] ---
        # Sheehan & St.-Maurice (2004)
        _Tref = _SIX["Te_ref_rec"]
        self.alpha1 = _SIX["alpha1_ref"] * (_Tref / Te) ** _SIX["alpha1_exp"]
        self.alpha2 = _SIX["alpha2_ref"] * (_Tref / Te) ** _SIX["alpha2_exp"]
        self.alphac = _SIX["alphac_ref"] * (_Tref / Te) ** _SIX["alphac_exp"]
        self.alphamn = _SIX["alphamn"] * np.ones_like(self.alts_km)

        beta = _GPI["k_att1"] * N_O2 * N_N2 + _GPI["k_att2"] * N_O2**2 * (
            _GPI["att_Te_ref"] / Te
        ) * np.exp(-_GPI["att_Te_exp"] / Te)
        self.beta = np.maximum(beta, 0.0)
        self.kc = np.maximum(_GPI["k_cluster"] * N**2, 0.0)

        # --- O₂⁻ → CO₃⁻ conversion rate katt [s⁻¹] ---
        # O₂⁻ + CO₂ + M → CO₃⁻ + O₂; 3-body with CO₂ as reactant
        # katt = k3 × [CO₂] × [M];  [CO₂] = fCO2 × nn (SI m⁻³)
        nn_si = self.nn.get("nn", N_O2 * 1e6 + N_N2 * 1e6)
        self.katt = np.maximum(_K3_CO2 * _F_CO2 * nn_si**2, 0.0)

        # --- Photodetachment rates [s⁻¹] ---
        if self.daytime:
            # γ₁: O₂⁻ + hν → O₂ + e⁻  (Lyman-α dominated, Mitra 1975)
            self.gamma1 = _SIX["gamma1_day"] * np.ones_like(self.alts_km)
            self.gammac = _SIX["gammac_day"] * np.ones_like(self.alts_km)
        else:
            self.gamma1 = np.zeros_like(self.alts_km)
            self.gammac = np.zeros_like(self.alts_km)

        # --- Ionisation branching fraction fN / fO ---
        # fN = fraction of total q going to NO⁺; linear with altitude
        h = self.alts_km
        self.fN = np.clip(0.6 - 0.2 * (h - 60.0) / 30.0, 0.4, 0.6)
        self.fO = 1.0 - self.fN

    # ------------------------------------------------------------------
    # ODE helpers
    # ------------------------------------------------------------------

    def _make_q_interp(self, h: int):
        """Linear interpolator for q(t) at altitude index h."""
        q_h = self.q_nt[:, h]
        return interp1d(
            self.t_eval,
            q_h,
            kind="linear",
            fill_value=(q_h[0], q_h[-1]),
            bounds_error=False,
        )

    @staticmethod
    def _rhs(t, y, q_interp, a1, a2, ac, amn, b, g1, gc, kc, katt, fN, fO):
        """6-species ODE RHS — all densities floored at zero.

        State vector y = [Ne, Np1(NO⁺), Np2(O₂⁺), Npc(cluster+), Nm(O₂⁻), Nmc(CO₃⁻)].
        """
        Ne, Np1, Np2, Npc, Nm, Nmc = [max(v, 0.0) for v in y]

        q = float(q_interp(t))
        Np_tot = Np1 + Np2 + Npc  # total positive ion density
        Nm_tot = Nm + Nmc  # total negative ion density

        dNe = (
            q
            - a1 * Ne * Np1
            - a2 * Ne * Np2
            - ac * Ne * Npc
            - b * Ne
            + g1 * Nm
            + gc * Nmc
        )

        dNp1 = fN * q - kc * Np1 - a1 * Ne * Np1 - amn * Nm_tot * Np1

        dNp2 = fO * q - kc * Np2 - a2 * Ne * Np2 - amn * Nm_tot * Np2

        dNpc = kc * (Np1 + Np2) - ac * Ne * Npc - amn * Nm_tot * Npc

        dNm = b * Ne - g1 * Nm - katt * Nm - amn * Nm * Np_tot

        dNmc = katt * Nm - gc * Nmc - amn * Nmc * Np_tot

        return [dNe, dNp1, dNp2, dNpc, dNm, dNmc]

    # ------------------------------------------------------------------
    # Main solver
    # ------------------------------------------------------------------

    def _solve_alt(self, h: int) -> tuple:
        """Solve SixSpecies ODE at a single altitude index h.

        Returns (Ne, Np_NO, Np_O2, Np_cl, Nm_O2, Nm_CO3) each of shape (ntime,).
        """
        ntime = len(self.t_eval)
        alt = self.alts_km[h]
        ne0 = max(float(self.Ne_iri[h]), 0.0)
        zeros = np.zeros(ntime)

        if alt < self.alt_min or alt > self.alt_max:
            lam_h = max(self.beta[h] / max(self.alpha1[h] * ne0, 1e-30), 0.0)
            return (
                np.full(ntime, ne0),
                np.full(ntime, ne0 * float(self.fN[h])),
                np.full(ntime, ne0 * float(self.fO[h])),
                zeros,
                np.full(ntime, ne0 * lam_h * 0.5),
                np.full(ntime, ne0 * lam_h * 0.5),
            )

        fN_h = float(self.fN[h])
        fO_h = float(self.fO[h])
        g1_h = float(self.gamma1[h])
        katt_h = float(self.katt[h])
        amn_h = float(self.alphamn[h])
        denom = g1_h + katt_h + amn_h * ne0
        nm0 = (float(self.beta[h]) * ne0 / max(denom, 1e-30)) if denom > 0 else 0.0
        nmc0 = (katt_h / max(float(self.gammac[h]) + amn_h * ne0, 1e-30)) * nm0
        np_total_0 = ne0 + nm0 + nmc0
        y0 = [ne0, np_total_0 * fN_h, np_total_0 * fO_h, 0.0, nm0, nmc0]

        sol = solve_ivp(
            self._rhs,
            (self.t_eval[0], self.t_eval[-1]),
            y0,
            method=self.ode_method,
            t_eval=self.t_eval,
            rtol=self.rtol,
            atol=self.atol,
            args=(
                self._make_q_interp(h),
                float(self.alpha1[h]),
                float(self.alpha2[h]),
                float(self.alphac[h]),
                amn_h,
                float(self.beta[h]),
                g1_h,
                float(self.gammac[h]),
                float(self.kc[h]),
                katt_h,
                fN_h,
                fO_h,
            ),
        )
        if not sol.success:
            logger.warning(
                f"SixSpecies ODE did not converge at alt={alt:.0f} km: {sol.message}"
            )
        return (
            np.maximum(sol.y[0], 0.0),
            np.maximum(sol.y[1], 0.0),
            np.maximum(sol.y[2], 0.0),
            np.maximum(sol.y[3], 0.0),
            np.maximum(sol.y[4], 0.0),
            np.maximum(sol.y[5], 0.0),
        )

    def solve(self) -> SixSpeciesResult:
        """Solve the 6-species ODE at each D-region altitude.

        Returns
        -------
        result : SixSpeciesResult
            All six species arrays, shape (ntime, nalt).  Call
            ``.to_gpi_result()`` for compatibility with the absorption
            pipeline.

        Notes
        -----
        Initial conditions for NO⁺, O₂⁺ are split from the IRI electron
        density using the altitude-dependent fN/fO fractions.  Cluster ions
        start from the GPI-style λ-fraction of the IRI background.
        """
        ntime = len(self.t_eval)
        nalt = len(self.alts_km)

        Ne = np.zeros((ntime, nalt))
        Np_NO = np.zeros((ntime, nalt))
        Np_O2 = np.zeros((ntime, nalt))
        Np_cl = np.zeros((ntime, nalt))
        Nm_O2 = np.zeros((ntime, nalt))
        Nm_CO3 = np.zeros((ntime, nalt))

        results = Parallel(n_jobs=ode_n_jobs(self.ode_method), prefer="threads")(
            delayed(self._solve_alt)(h) for h in range(nalt)
        )
        for h, cols in enumerate(results):
            Ne[:, h] = cols[0]
            Np_NO[:, h] = cols[1]
            Np_O2[:, h] = cols[2]
            Np_cl[:, h] = cols[3]
            Nm_O2[:, h] = cols[4]
            Nm_CO3[:, h] = cols[5]

        w = iri_blend_weight(self.alts_km, self.blend_center_km, self.blend_width_km)
        Ne_iri = self.Ne_iri[np.newaxis, :]
        Ne[:, :] = (1.0 - w) * Ne + w * Ne_iri
        Ne_pos = Np_NO + Np_O2 + Np_cl
        scale = ((1.0 - w) * Ne_pos + w * Ne_iri) / np.maximum(Ne_pos, 1.0)
        Np_NO[:, :] *= scale
        Np_O2[:, :] *= scale
        Np_cl[:, :] *= scale

        logger.info(
            f"SixSpecies solver complete: daytime={self.daytime}, "
            f"{nalt} altitudes, {ntime} time steps"
        )
        return SixSpeciesResult(
            time_s=self.t_eval,
            Ne=Ne,
            Np_NO=Np_NO,
            Np_O2=Np_O2,
            Np_cl=Np_cl,
            Nm_O2=Nm_O2,
            Nm_CO3=Nm_CO3,
        )
