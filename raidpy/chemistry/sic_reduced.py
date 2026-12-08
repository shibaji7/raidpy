"""sic_reduced.py — 10-species SIC-reduced D/E-region chemistry solver.

Implements a reduced form of the Sodankylä Ion and neutral Chemistry (SIC)
model capturing the dominant reaction pathways during energetic particle
precipitation events (SPEs, substorms, prolonged auroral activity).

Species vector  y (10 total)
----------------------------
  Electrons (1):        Ne
  Positive ions (3):    Np_NO (NO⁺),  Np_O2 (O₂⁺),  Np_cl (H₃O⁺·(H₂O)n)
  Negative ions (4):    Nm_O2 (O₂⁻),  Nm_O3 (O₃⁻),  Nm_CO3 (CO₃⁻),  Nm_NO3 (NO₃⁻)
  Neutral intermediates (2): Nnox (NO),  Nhox (OH)

New physics relative to 6-species
----------------------------------
  1. O₃⁻ as explicit intermediate — O₂⁻ + O₃ → O₃⁻ + O₂ (fast at < 70 km)
  2. NO₃⁻ as terminal negative-ion sink — CO₃⁻ + NO₂ → NO₃⁻ + CO₂
  3. NO⁺ charge-exchange gain — O₂⁺ + NO → NO⁺ + O₂  (k_cx)
  4. NOx (NO) production — N(²D) + O₂ and N + O → NO; yield αNOx ≈ 1.25 per ionisation
  5. HOx (OH) production — H₂O + ionisation → H₃O⁺ → OH; yield αHOx ≈ 0.7 per ionisation
  6. NOx/HOx feed back into chemistry via k_cx and kNO2

ODE system (full 10-species)
-----------------------------

    dNe/dt    = q − α₁·Ne·Np_NO − α₂·Ne·Np_O2 − αc·Ne·Np_cl
                − β·Ne + γ₁·Nm_O2 + γO3·Nm_O3 + γc·Nm_CO3 + γNO3·Nm_NO3

    dNp_NO/dt = fN·q  +  k_cx·Np_O2·Nnox
                − α₁·Ne·Np_NO − kc·Np_NO − αmn·Nm_tot·Np_NO

    dNp_O2/dt = fO·q  −  k_cx·Np_O2·Nnox
                − α₂·Ne·Np_O2 − kc·Np_O2 − αmn·Nm_tot·Np_O2

    dNp_cl/dt = kc·(Np_NO + Np_O2) − αc·Ne·Np_cl − αmn·Nm_tot·Np_cl

    dNm_O2/dt = β·Ne − γ₁·Nm_O2 − kO3·Nm_O2 − katt·Nm_O2
                − αmn·Nm_O2·Np_tot

    dNm_O3/dt = kO3·Nm_O2 − γO3·Nm_O3 − kO3CO2·Nm_O3
                − αmn·Nm_O3·Np_tot

    dNm_CO3/dt = katt·Nm_O2 + kO3CO2·Nm_O3 − γc·Nm_CO3 − kNO2·Nm_CO3
                 − αmn·Nm_CO3·Np_tot

    dNm_NO3/dt = kNO2·Nm_CO3 − γNO3·Nm_NO3 − αmn·Nm_NO3·Np_tot

    dNnox/dt   = αNOx·q − jNO·Nnox           (NOx = NO production and photolysis)

    dNhox/dt   = αHOx·q − lHOx·Nhox          (HOx = OH proxy, fast loss)

Rate constants
--------------
+----------+-------------------------------------------+--------------------+
| Symbol   | Process                                   | Value / formula    |
+==========+===========================================+====================+
| α₁       | NO⁺ + e⁻ → N + O                        | 4×10⁻⁸(300/Te)^.85|
+----------+-------------------------------------------+--------------------+
| α₂       | O₂⁺ + e⁻ → O + O                        | 2×10⁻⁷(300/Te)^.70|
+----------+-------------------------------------------+--------------------+
| αc       | H₃O⁺·(H₂O)n + e⁻ → neutrals             | 1×10⁻⁶(300/Te)^.50|
+----------+-------------------------------------------+--------------------+
| αmn      | ion⁺ + ion⁻ → neutrals                   | 1×10⁻¹³ m³/s      |
+----------+-------------------------------------------+--------------------+
| k_cx     | O₂⁺ + NO → NO⁺ + O₂                     | 4.4×10⁻¹⁶ m³/s   |
+----------+-------------------------------------------+--------------------+
| kO3      | O₂⁻ + O₃ → O₃⁻ + O₂  (rate × [O₃])     | kO3 × [O₃]  s⁻¹  |
+----------+-------------------------------------------+--------------------+
| katt     | O₂⁻ + CO₂ + M → CO₃⁻ + O₂  (3-body)    | 1.63×10⁻⁴⁴·n² s⁻¹|
+----------+-------------------------------------------+--------------------+
| kO3CO2   | O₃⁻ + CO₂ → CO₃⁻ + O  (rate × [CO₂])   | kO3CO2 × [CO₂]    |
+----------+-------------------------------------------+--------------------+
| kNO2     | CO₃⁻ + NO₂ → NO₃⁻ + CO₂  (× [NO₂])     | kNO2 × fNO2·Nnox  |
+----------+-------------------------------------------+--------------------+
| αNOx     | NOx production yield per ionisation       | 1.25               |
+----------+-------------------------------------------+--------------------+
| αHOx     | HOx production yield per ionisation       | 0.70               |
+----------+-------------------------------------------+--------------------+
| jNO      | NO Lyman-α photolysis rate                | 5×10⁻⁶ s⁻¹ (day)  |
+----------+-------------------------------------------+--------------------+
| lHOx     | HOx loss rate (OH + OH → H₂O₂ + hν)     | 1×10⁻⁵ s⁻¹       |
+----------+-------------------------------------------+--------------------+

[O₃] profile — parameterised as a Gaussian secondary ozone layer:
    [O₃](h) = n_O3_peak × exp[−(h − 70)² / (2 × 10²)]   (m⁻³)
    n_O3_peak = 5×10¹⁶ m⁻³  (typical D-region; Hargreaves 1992)
Can be overridden by providing ``nn["O3"]`` in the nn dict.

[NO₂] is approximated as a fixed fraction of the evolving NOx:
    [NO₂] = fNO2 × Nnox,   fNO2 = 0.2  (Jackman et al. 2005)

NOx and HOx production yields
------------------------------
From Jackman et al. (2005) and Seppälä et al. (2008):

    αNOx = 1.25 NO molecules per ion pair (primary + secondary production
           via N(²D) + O₂ → NO + O and N(⁴S) recombination)

    αHOx = 0.70 OH molecules per ion pair at D-region altitudes
           (from H₂O ionisation chain: H₂O⁺ + H₂O → H₃O⁺ + OH)

References
----------
Verronen, P. T., et al. (2005). Ann. Geophys., 23, 2343–2355.
Lehtinen, N. G., & Turunen, E. (1997). J. Geophys. Res., 102, 22481–22496.
Jackman, C. H., et al. (2005). J. Geophys. Res., 110, A09S27.
Seppälä, A., et al. (2008). J. Geophys. Res., 113, A11311.
Mitra, A. P. (1975). J. Atmos. Terr. Phys., 37, 895–913.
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
from raidpy.constants import SIC as _SIC
from raidpy.constants import SIX as _SIX
from raidpy.chemistry._threads import ode_n_jobs

# ---------------------------------------------------------------------------
# Physical constants and fixed parameters
# ---------------------------------------------------------------------------


_K_O3: float = _SIC["K_O3"]
_K_O3CO2: float = _SIC["K_O3CO2"]
_K3_CO2: float = _SIC["K3_CO2"]
_K_CX: float = _SIC["K_CX"]
_K_NO2: float = _SIC["K_NO2"]
_F_CO2: float = _SIC["F_CO2"]
_F_NO2: float = _SIC["F_NO2"]
_ALPHA_NOx: float = _SIC["alpha_nox"]
_ALPHA_HOx: float = _SIC["alpha_hox"]
_J_NO_DAY: float = _SIC["J_NO_day"]
_L_HOx: float = _SIC["L_HOx"]
_N_O3_PEAK: float = _SIC["N_O3_peak"]
_H_O3: float = _SIC["H_O3"]


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------


@dataclass
class SICResult:
    """Output of the 10-species SIC-reduced chemistry solver.

    All arrays have shape (ntime, nalt).

    Attributes
    ----------
    time_s:
        Time axis [s from start of event], shape (ntime,).
    Ne:
        Free electrons [m⁻³].
    Np_NO:
        NO⁺ primary positive ion density [m⁻³].
    Np_O2:
        O₂⁺ primary positive ion density [m⁻³].
    Np_cl:
        H₃O⁺·(H₂O)n cluster positive ion density [m⁻³].
    Nm_O2:
        O₂⁻ primary negative ion [m⁻³].
    Nm_O3:
        O₃⁻ intermediate negative ion [m⁻³].
    Nm_CO3:
        CO₃⁻ cluster negative ion [m⁻³].
    Nm_NO3:
        NO₃⁻ terminal negative ion [m⁻³].  This species has no significant
        photodetachment channel and is effectively a sink for negative charge.
    Nnox:
        NO (nitric oxide) density [m⁻³].
    Nhox:
        OH (hydroxyl radical, representative HOx) density [m⁻³].

    Notes
    -----
    Charge neutrality:  Ne + ΣNm ≈ ΣNp.  Minor violation (~10–20%) is
    expected from adaptive stepping across altitudes.

    The large NO₃⁻ sink means that for long-duration SPEs (days–weeks),
    the effective negative ion fraction λ_eff = (Nm_O2 + Nm_O3 + Nm_CO3 + Nm_NO3)/Ne
    grows substantially relative to the 4-species GPI prediction, leading
    to significantly lower Ne and hence less absorption than GPI predicts.
    This counter-intuitive behaviour (stronger SPE → temporarily less absorption
    increase per unit ionisation) is well documented (Verronen et al. 2005,
    Fig. 7).
    """

    time_s: np.ndarray
    Ne: np.ndarray
    Np_NO: np.ndarray
    Np_O2: np.ndarray
    Np_cl: np.ndarray
    Nm_O2: np.ndarray
    Nm_O3: np.ndarray
    Nm_CO3: np.ndarray
    Nm_NO3: np.ndarray
    Nnox: np.ndarray
    Nhox: np.ndarray

    def to_gpi_result(self) -> GPIResult:
        """Map to ``GPIResult`` for compatibility with the absorption pipeline.

        Lumped mapping:
            Nm  ← Nm_O2 + Nm_O3 + Nm_CO3 + Nm_NO3  (all negative ions)
            Np  ← Np_NO + Np_O2                      (primary positive ions)
            Nxp ← Np_cl                              (cluster positive ions)

        Returns
        -------
        gpi : GPIResult
        """
        return GPIResult(
            time_s=self.time_s,
            Ne=self.Ne,
            Nm=self.Nm_O2 + self.Nm_O3 + self.Nm_CO3 + self.Nm_NO3,
            Np=self.Np_NO + self.Np_O2,
            Nxp=self.Np_cl,
        )


# ---------------------------------------------------------------------------
# SICReducedSolver
# ---------------------------------------------------------------------------


class SICReducedSolver:
    """10-species SIC-reduced D/E-region ion chemistry solver.

    Parameters
    ----------
    q_nt:
        Ionisation production rate [m⁻³ s⁻¹], shape (ntime, nalt).
        For SPE/PCA: from ``proton_ionisation_rate()``; for AA: from
        ``electron_ionisation_rate()``; for SWF: from ``production_rate()``.
    Ne_iri:
        IRI-2020 background electron density [m⁻³], shape (nalt,).
    Tn:
        Neutral temperature [K], shape (nalt,).
    Te:
        Electron temperature [K], shape (nalt,).  Negative fill → Tn.
    nn:
        Neutral species [m⁻³].  Required: ``"O2"``, ``"N2"``, ``"nn"``.
        Optional: ``"O3"`` — if absent, a Gaussian D-region ozone profile
        centred at 70 km is used.
    alts_km:
        Altitude grid [km], shape (nalt,).
    t_eval:
        Evaluation times [s from start], shape (ntime,).
    daytime:
        Whether solar UV is present.  Controls photodetachment rates γ
        and NO photolysis rate jNO.  Default ``True``.
    nox_bg:
        Pre-event background NOx density [m⁻³], shape (nalt,) or scalar.
        Default 0 (no pre-existing NOx).  Supply for multi-day SPE
        continuations where NOx has already accumulated.
    alt_min_km:
        Lower D-region boundary [km].  Default 60.
    alt_max_km:
        Upper D-region boundary [km].  Default 90.
    rtol:
        RK45 relative tolerance.  Default 1e-5.
    atol:
        RK45 absolute tolerance.  Default 1e-10.

    Notes
    -----
    NOx/HOx neutrals are evolved as two additional ODEs alongside the eight
    ion species.  At D-region altitudes, the NOx lifetime is hours to days
    (limited by Lyman-α photolysis in daytime, essentially infinite at night),
    so on the 60-minute SWF/PCA simulation window, NOx acts as a slowly
    growing reservoir.

    The NO₃⁻ sink is important for long-duration SPEs: as NOx accumulates,
    the CO₃⁻ + NO₂ → NO₃⁻ pathway increasingly sequesters negative charge,
    which reduces λ over days to weeks (the so-called "NOx negative ion
    feedback", Verronen et al. 2005).

    For single-event SWF simulations (< 2 h), the 6-species model gives
    nearly identical Ne; the SICReducedSolver is most distinguishable for
    multi-day particle precipitation events.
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
        nox_bg: np.ndarray | float = 0.0,
        alt_min_km: float = 60.0,
        alt_max_km: float = 90.0,
        rtol: float = 1e-5,
        atol: float = 1e-10,
        method: str = "LSODA",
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
        self.nox_bg = (
            nox_bg * np.ones_like(alts_km)
            if np.isscalar(nox_bg)
            else np.asarray(nox_bg, float)
        )
        self.alt_min = alt_min_km
        self.alt_max = alt_max_km
        self.rtol = rtol
        self.atol = atol
        self.method = method
        self.blend_center_km = blend_center_km
        self.blend_width_km = blend_width_km

        self._compute_rate_constants()

    # ------------------------------------------------------------------
    # Rate constants
    # ------------------------------------------------------------------

    def _compute_rate_constants(self) -> None:
        """Pre-compute all altitude-dependent rate constants and ozone profile.

        In addition to the 6-species quantities, adds:

        ``kO3``     O₂⁻ → O₃⁻ effective first-order rate [s⁻¹]
        ``kO3CO2``  O₃⁻ → CO₃⁻ effective first-order rate [s⁻¹]
        ``kNO2``    CO₃⁻ → NO₃⁻ rate (updated each step, since [NO₂] ∝ Nnox)
        ``jNO``     NO Lyman-α photolysis rate [s⁻¹]
        ``n_O3``    [O₃] altitude profile [m⁻³]
        """
        Te = np.maximum(self.Te, 100.0)

        N_O2 = self.nn.get("O2", np.zeros_like(self.alts_km)) * 1e-6
        N_N2 = self.nn.get("N2", np.zeros_like(self.alts_km)) * 1e-6
        N = self.nn.get("nn", N_O2 + N_N2) * 1e-6
        nn_si = N * 1e6  # SI m⁻³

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

        # --- O₃ profile [m⁻³] ---
        if "O3" in self.nn:
            self.n_O3 = np.asarray(self.nn["O3"], float)
        else:
            # Gaussian secondary ozone layer centred at 70 km
            self.n_O3 = _N_O3_PEAK * np.exp(
                -((self.alts_km - 70.0) ** 2) / (2.0 * _H_O3**2)
            )

        # --- O₂⁻ → O₃⁻ (k_O3 × [O₃]) [s⁻¹] ---
        self.kO3 = np.maximum(_K_O3 * self.n_O3, 0.0)

        # --- O₃⁻ → CO₃⁻ (k_O3CO2 × [CO₂]) [s⁻¹] ---
        self.kO3CO2 = np.maximum(_K_O3CO2 * _F_CO2 * nn_si, 0.0)

        # --- O₂⁻ → CO₃⁻ 3-body [s⁻¹] ---
        self.katt = np.maximum(_K3_CO2 * _F_CO2 * nn_si**2, 0.0)

        # --- Photodetachment rates [s⁻¹] ---
        if self.daytime:
            self.gamma1 = _SIC["gamma1_day"] * np.ones_like(self.alts_km)
            self.gammaO3 = _SIC["gammaO3_day"] * np.ones_like(self.alts_km)
            self.gammac = _SIC["gammac_day"] * np.ones_like(self.alts_km)
            self.gammaN3 = 0.0 * np.ones_like(self.alts_km)  # NO₃⁻ not photodetached
            self.jNO = _J_NO_DAY * np.ones_like(self.alts_km)
        else:
            self.gamma1 = np.zeros_like(self.alts_km)
            self.gammaO3 = np.zeros_like(self.alts_km)
            self.gammac = np.zeros_like(self.alts_km)
            self.gammaN3 = np.zeros_like(self.alts_km)
            self.jNO = np.zeros_like(self.alts_km)

        # --- Ionisation branching NO⁺ / O₂⁺ ---
        h = self.alts_km
        self.fN = np.clip(0.6 - 0.2 * (h - 60.0) / 30.0, 0.4, 0.6)
        self.fO = 1.0 - self.fN

    # ------------------------------------------------------------------
    # ODE helpers
    # ------------------------------------------------------------------

    def _make_q_interp(self, h: int):
        """Linear interpolator q(t) at altitude index h."""
        q_h = self.q_nt[:, h]
        return interp1d(
            self.t_eval,
            q_h,
            kind="linear",
            fill_value=(q_h[0], q_h[-1]),
            bounds_error=False,
        )

    @staticmethod
    def _rhs(
        t,
        y,
        q_interp,
        a1,
        a2,
        ac,
        amn,
        beta,
        kc,
        kO3,
        katt,
        kO3CO2,
        g1,
        gO3,
        gc,
        gN3,
        jNO,
        fN,
        fO,
        kCX,
    ):
        """10-species RHS — all densities floored at zero before use.

        kNO2 is computed inside the RHS from the current Nnox (dynamic):
            [NO₂] = fNO2 × Nnox  →  kNO2_eff [s⁻¹] = K_NO2 × fNO2 × Nnox
        """
        Ne, Np_NO, Np_O2, Np_cl, Nm_O2, Nm_O3, Nm_CO3, Nm_NO3, Nnox, Nhox = [
            max(v, 0.0) for v in y
        ]

        q = float(q_interp(t))
        Np_tot = Np_NO + Np_O2 + Np_cl
        Nm_tot = Nm_O2 + Nm_O3 + Nm_CO3 + Nm_NO3

        # NO₂ density drives CO₃⁻ → NO₃⁻: kNO2_eff [s⁻¹] = K_NO2 × [NO₂]
        kNO2_eff = _K_NO2 * _F_NO2 * Nnox

        # --- Electrons ---
        dNe = (
            q
            - a1 * Ne * Np_NO
            - a2 * Ne * Np_O2
            - ac * Ne * Np_cl
            - beta * Ne
            + g1 * Nm_O2
            + gO3 * Nm_O3
            + gc * Nm_CO3
            + gN3 * Nm_NO3
        )

        # --- Positive ions ---
        cx = kCX * Np_O2 * Nnox  # O₂⁺ + NO → NO⁺ + O₂ charge exchange

        dNp_NO = fN * q + cx - a1 * Ne * Np_NO - kc * Np_NO - amn * Nm_tot * Np_NO
        dNp_O2 = fO * q - cx - a2 * Ne * Np_O2 - kc * Np_O2 - amn * Nm_tot * Np_O2
        dNp_cl = kc * (Np_NO + Np_O2) - ac * Ne * Np_cl - amn * Nm_tot * Np_cl

        # --- Negative ions ---
        dNm_O2 = (
            beta * Ne - g1 * Nm_O2 - kO3 * Nm_O2 - katt * Nm_O2 - amn * Nm_O2 * Np_tot
        )
        dNm_O3 = kO3 * Nm_O2 - gO3 * Nm_O3 - kO3CO2 * Nm_O3 - amn * Nm_O3 * Np_tot
        dNm_CO3 = (
            katt * Nm_O2
            + kO3CO2 * Nm_O3
            - gc * Nm_CO3
            - kNO2_eff * Nm_CO3
            - amn * Nm_CO3 * Np_tot
        )
        dNm_NO3 = kNO2_eff * Nm_CO3 - gN3 * Nm_NO3 - amn * Nm_NO3 * Np_tot

        # --- Neutral intermediates ---
        dNnox = _ALPHA_NOx * q - jNO * Nnox
        dNhox = _ALPHA_HOx * q - _L_HOx * Nhox

        return [
            dNe,
            dNp_NO,
            dNp_O2,
            dNp_cl,
            dNm_O2,
            dNm_O3,
            dNm_CO3,
            dNm_NO3,
            dNnox,
            dNhox,
        ]

    # ------------------------------------------------------------------
    # Main solver
    # ------------------------------------------------------------------

    def _solve_alt(self, h: int) -> tuple:
        """Solve SICReduced ODE at a single altitude index h.

        Returns a 10-tuple (Ne, Np_NO, Np_O2, Np_cl, Nm_O2, Nm_O3,
        Nm_CO3, Nm_NO3, Nnox, Nhox) each of shape (ntime,).
        """
        ntime = len(self.t_eval)
        alt = self.alts_km[h]
        ne0 = max(float(self.Ne_iri[h]), 0.0)
        zeros = np.zeros(ntime)

        if alt < self.alt_min or alt > self.alt_max:
            return (
                np.full(ntime, ne0),
                np.full(ntime, ne0 * float(self.fN[h])),
                np.full(ntime, ne0 * float(self.fO[h])),
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                np.full(ntime, float(self.nox_bg[h])),
                zeros,
            )

        fN_h = float(self.fN[h])
        fO_h = float(self.fO[h])
        b_h = float(self.beta[h])
        g1_h = float(self.gamma1[h])
        katt_h = float(self.katt[h])
        amn_h = float(self.alphamn[h])
        kO3_h = float(self.kO3[h])
        gc_h = float(self.gammac[h])
        kO3CO2_h = float(self.kO3CO2[h])
        q0 = float(self.q_nt[0, h])

        denom_O2 = g1_h + katt_h + kO3_h + amn_h * ne0
        nm_O2_0 = b_h * ne0 / max(denom_O2, 1e-30)
        nm_O3_0 = (
            kO3_h
            * nm_O2_0
            / max(float(self.gammaO3[h]) + kO3CO2_h + amn_h * ne0, 1e-30)
        )
        nm_CO3_0 = (katt_h * nm_O2_0 + kO3CO2_h * nm_O3_0) / max(
            gc_h + amn_h * ne0, 1e-30
        )
        nhox_0 = _ALPHA_HOx * q0 / max(_L_HOx, 1e-30)
        np_total_0 = ne0 + nm_O2_0 + nm_O3_0 + nm_CO3_0
        y0 = [
            ne0,
            np_total_0 * fN_h,
            np_total_0 * fO_h,
            0.0,
            nm_O2_0,
            nm_O3_0,
            nm_CO3_0,
            0.0,
            float(self.nox_bg[h]),
            nhox_0,
        ]

        sol = solve_ivp(
            self._rhs,
            (self.t_eval[0], self.t_eval[-1]),
            y0,
            method=self.method,
            t_eval=self.t_eval,
            rtol=self.rtol,
            atol=self.atol,
            args=(
                self._make_q_interp(h),
                float(self.alpha1[h]),
                float(self.alpha2[h]),
                float(self.alphac[h]),
                amn_h,
                b_h,
                float(self.kc[h]),
                kO3_h,
                katt_h,
                kO3CO2_h,
                g1_h,
                float(self.gammaO3[h]),
                gc_h,
                float(self.gammaN3[h]),
                float(self.jNO[h]),
                fN_h,
                fO_h,
                _K_CX,
            ),
        )
        if not sol.success:
            logger.warning(
                f"SICReduced ODE did not converge at alt={alt:.0f} km: {sol.message}"
            )
        y = sol.y
        return (
            np.maximum(y[0], 0.0),
            np.maximum(y[1], 0.0),
            np.maximum(y[2], 0.0),
            np.maximum(y[3], 0.0),
            np.maximum(y[4], 0.0),
            np.maximum(y[5], 0.0),
            np.maximum(y[6], 0.0),
            np.maximum(y[7], 0.0),
            np.maximum(y[8], 0.0),
            np.maximum(y[9], 0.0),
        )

    def solve(self) -> SICResult:
        """Solve the 10-species ODE at each D-region altitude.

        Returns
        -------
        result : SICResult
            Ten-species density arrays, shape (ntime, nalt).
            Call ``.to_gpi_result()`` for absorption-pipeline compatibility.

        Notes
        -----
        Initial NOx = ``nox_bg`` (pre-event background).  Initial HOx is
        estimated from the steady-state balance:
        Nhox₀ = αHOx × q₀ / lHOx  where q₀ = q(t=0).

        Outside the D-region band the IRI background is used and NOx/HOx
        are set to zero (no particle forcing outside the integration range).
        """
        ntime = len(self.t_eval)
        nalt = len(self.alts_km)

        Ne = np.zeros((ntime, nalt))
        Np_NO = np.zeros((ntime, nalt))
        Np_O2 = np.zeros((ntime, nalt))
        Np_cl = np.zeros((ntime, nalt))
        Nm_O2 = np.zeros((ntime, nalt))
        Nm_O3 = np.zeros((ntime, nalt))
        Nm_CO3 = np.zeros((ntime, nalt))
        Nm_NO3 = np.zeros((ntime, nalt))
        Nnox = np.zeros((ntime, nalt))
        Nhox = np.zeros((ntime, nalt))

        results = Parallel(n_jobs=ode_n_jobs(self.method), prefer="threads")(
            delayed(self._solve_alt)(h) for h in range(nalt)
        )
        for h, cols in enumerate(results):
            Ne[:, h] = cols[0]
            Np_NO[:, h] = cols[1]
            Np_O2[:, h] = cols[2]
            Np_cl[:, h] = cols[3]
            Nm_O2[:, h] = cols[4]
            Nm_O3[:, h] = cols[5]
            Nm_CO3[:, h] = cols[6]
            Nm_NO3[:, h] = cols[7]
            Nnox[:, h] = cols[8]
            Nhox[:, h] = cols[9]

        w = iri_blend_weight(self.alts_km, self.blend_center_km, self.blend_width_km)
        Ne_iri = self.Ne_iri[np.newaxis, :]
        Ne[:, :] = (1.0 - w) * Ne + w * Ne_iri
        Ne_pos = Np_NO + Np_O2 + Np_cl
        scale = ((1.0 - w) * Ne_pos + w * Ne_iri) / np.maximum(Ne_pos, 1.0)
        Np_NO[:, :] *= scale
        Np_O2[:, :] *= scale
        Np_cl[:, :] *= scale

        logger.info(
            f"SICReduced solver complete: daytime={self.daytime}, "
            f"{nalt} altitudes, {ntime} time steps, "
            f"nox_bg max={self.nox_bg.max():.2e} m⁻³"
        )
        return SICResult(
            time_s=self.t_eval,
            Ne=Ne,
            Np_NO=Np_NO,
            Np_O2=Np_O2,
            Np_cl=Np_cl,
            Nm_O2=Nm_O2,
            Nm_O3=Nm_O3,
            Nm_CO3=Nm_CO3,
            Nm_NO3=Nm_NO3,
            Nnox=Nnox,
            Nhox=Nhox,
        )
