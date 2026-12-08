"""polar_gpi.py — Polar-adjusted 4-species D-region GPI chemistry solver.

Same four-species ODE structure as ``gpi.py`` (Glukhov–Paznukhov–Ilyushin)
with three physics additions for high-latitude and polar ionosphere:

  1. EISCAT-derived λ(h)     — higher negative-ion fraction below 75 km.
  2. Temperature-corrected β — 3-body attachment ∝ (300/Tₙ)^{n_β}.
  3. Temperature-corrected α — recombination ∝ (300/Tₑ)^{0.5}.
  4. Polar-night option       — γ = 0 when no solar photodetachment.
  5. MLAT blending            — smooth transition mid-lat → polar via w(MLAT).

Negative-ion fraction λ(h)
--------------------------
Two empirical tables are stored: one for polar day and one for polar night,
derived from EISCAT incoherent scatter radar measurements at Tromsø
(69.6°N, 19.2°E) and from Friedrich & Rapp (2009) model.

Polar day (solar illuminated, |χ| < 90°):

    alt (km):   60    65    70    75    80    85    90
    λ_day:      80    30    10   3.5   0.8  0.15  0.02

Polar night (|χ| ≥ 90°, no photodetachment):

    alt (km):   60     65     70     75     80    85    90
    λ_night:   300    120     50     18    4.0   0.6  0.05

The Mid-latitude baseline (Rishbeth & Garriott 1969) used in ``gpi.py``
is blended with the polar table using:

    λ(h, MLAT) = (1 − w) × λ_mid(h)  +  w × λ_polar(h)

    w(MLAT) = clip( (|MLAT| − 50°) / 20°,  0,  1 )

At |MLAT| < 50° the solver is identical to ``GPISolver``; at |MLAT| > 70°
the full polar profile is used.

Temperature corrections to rate constants
-----------------------------------------
β_polar(h) = β_mid(h) × [(300 / Tₙ)^{n_β}]^w

where n_β = 1.0 follows Mitra (1975) regression of E-region attachment data.

αd_polar  = αd_mid  × (300 / Tₑ)^{0.5}    (Sheehan & St.-Maurice 2004)
αdc_polar = αdc_mid × (300 / Tₑ)^{0.5}

Applicability
-------------
+--------------------------------+--------------------+
| Scenario                       | Recommended solver |
+================================+====================+
| Mid-lat SWF  (|MLAT| < 50°)   | GPISolver          |
+--------------------------------+--------------------+
| High-lat SWF (|MLAT| 50–70°)  | PolarGPISolver     |
+--------------------------------+--------------------+
| Polar-cap PCA, weak SPE        | PolarGPISolver     |
+--------------------------------+--------------------+
| Strong SPE (P₅ > 10 pfu)       | SixSpeciesSolver   |
+--------------------------------+--------------------+

References
----------
Turunen, E., et al. (1996). J. Atmos. Solar-Terr. Phys., 58, 215–227.
Friedrich, M., & Rapp, M. (2009). Surveys in Geophysics, 30, 525–559.
Mitra, A. P. (1975). J. Atmos. Terr. Phys., 37, 895–913.
Sheehan, C. H., & St.-Maurice, J.-P. (2004). J. Geophys. Res., 109, A03302.
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from loguru import logger
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

from raidpy.chemistry._blend import iri_blend_weight
from raidpy.chemistry.gpi import GPIResult, _legacy_extrap1d
from raidpy.constants import CHEM as _CHEM
from raidpy.constants import GPI as _GPI

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Polar λ(h) lookup tables (from config.toml)
# ---------------------------------------------------------------------------

_POL_ALT_KM = np.array(_GPI["polar_alt_km"])
_POL_DAY_LAM = np.array(_GPI["polar_day_lam"])
_POL_NIGHT_LAM = np.array(_GPI["polar_night_lam"])
_MID_ALT_KM = np.array(_GPI["lam_alt_km"])
_MID_LAM = np.array(_GPI["lam_values"])


# ---------------------------------------------------------------------------
# PolarGPISolver
# ---------------------------------------------------------------------------


class PolarGPISolver:
    """Polar-adjusted 4-species GPI D-region chemistry solver.

    Solves the same ODE system as ``GPISolver`` but with latitude- and
    temperature-corrected rate constants appropriate for high-latitude and
    polar ionospheric conditions.

    Parameters
    ----------
    q_nt:
        Photo-ionisation production rate [m⁻³ s⁻¹], shape (ntime, nalt).
    Ne_iri:
        IRI-2020 background electron density [m⁻³], shape (nalt,).
    Tn:
        Neutral temperature [K] from MSIS-2.0, shape (nalt,).
    Te:
        Electron temperature [K] from IRI-2020, shape (nalt,).
        Negative fill values are replaced by Tn.
    nn:
        Neutral species densities [m⁻³].  Dict with keys
        ``"O2"``, ``"N2"``, ``"nn"`` (total).
    alts_km:
        Altitude grid [km], shape (nalt,).
    t_eval:
        Evaluation times [s from start], shape (ntime,).
    mlat:
        Magnetic latitude of the observation point [degrees].
        Controls the blend weight w(MLAT) between mid-lat and polar
        rate constants.  Default: 65° (typical high-latitude station).
    polar_night:
        If ``True``, set γ (photodetachment) to zero throughout — appropriate
        for polar winter darkness (|χ| ≥ 90°).
        If ``False`` (default), γ is computed from neutral density as in
        the standard GPI formulation.
    alt_min_km:
        Lower limit of GPI integration [km].  Default 60.
    alt_max_km:
        Upper limit of GPI integration [km].  Default 90.
    rtol:
        ODE relative tolerance.  Default 1e-5.
    atol:
        ODE absolute tolerance.  Default 1e-10.
    ode_method:
        scipy solve_ivp method.  Default ``"RK45"``.
    lam_const:
        Scalar multiplier applied to the blended λ(h) after MLAT weighting.
        Use > 1 to explore sensitivity to higher negative-ion content
        (e.g., during strong SPEs before switching to SixSpeciesSolver).
        Default 1.0.

    Notes
    -----
    The temperature corrections to αd and αdc make them altitude-dependent
    arrays (unlike the scalar values in ``GPISolver``).  The ``_rhs`` method
    is therefore slightly modified to accept arrays and index by altitude.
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
        mlat: float = 65.0,
        polar_night: bool = False,
        alt_min_km: float = 60.0,
        alt_max_km: float = 90.0,
        rtol: float = 1e-5,
        atol: float = 1e-10,
        ode_method: str = "RK45",
        blend_center_km: float = _CHEM["blend_center_km"],
        blend_width_km: float = _CHEM["blend_width_km"],
        lam_const: float = 1.0,
    ) -> None:
        self.q_nt = q_nt
        self.Ne_iri = Ne_iri
        self.Tn = Tn
        self.Te = Te
        self.nn = nn
        self.alts_km = alts_km
        self.t_eval = t_eval
        self.mlat = mlat
        self.polar_night = polar_night
        self.alt_min = alt_min_km
        self.alt_max = alt_max_km
        self.rtol = rtol
        self.atol = atol
        self.ode_method = ode_method
        self.blend_center_km = blend_center_km
        self.blend_width_km = blend_width_km
        self.lam_const = lam_const

        self._compute_rate_constants()

    # ------------------------------------------------------------------
    # Rate-constant computation
    # ------------------------------------------------------------------

    def _compute_rate_constants(self) -> None:
        """Build polar-adjusted altitude-dependent rate constants.

        Steps
        -----
        1. Compute mid-latitude λ, β, B, γ (same formulas as GPISolver).
        2. Compute polar λ (day or night table via cubic spline).
        3. Blend λ and β with weight w(|MLAT|).
        4. Apply temperature correction to αd, αdc.
        5. Zero γ if polar_night=True.

        Sets ``self.lam``, ``self.beta``, ``self.ad``, ``self.adc``,
        ``self.ai``, ``self.B``, ``self.gm`` as 1-D arrays of shape (nalt,).
        """
        Te = np.maximum(self.Te, 100.0)
        Tn = np.maximum(self.Tn, 100.0)

        # Neutral densities in CGS (cm⁻³) for rate constant formulas
        N_O2 = self.nn.get("O2", np.zeros_like(self.alts_km)) * 1e-6
        N_N2 = self.nn.get("N2", np.zeros_like(self.alts_km)) * 1e-6
        N = self.nn.get("nn", N_O2 + N_N2) * 1e-6

        # --- Mid-latitude λ (Rishbeth & Garriott 1969) ---
        # Outside the table, extrapolate linearly in log10 (as GPISolver does);
        # cubic extrapolation turns upward above 83 km (λ ~ 10³ at 120 km).
        mid_interp = _legacy_extrap1d(_MID_ALT_KM, np.log10(_MID_LAM), kind="cubic")
        lam_mid = np.maximum(10.0 ** mid_interp(self.alts_km), 0.0)

        # --- Polar λ (day or night table) ---
        pol_lam_vals = _POL_NIGHT_LAM if self.polar_night else _POL_DAY_LAM
        pol_interp = _legacy_extrap1d(_POL_ALT_KM, np.log10(pol_lam_vals), kind="cubic")
        lam_polar = np.maximum(10.0 ** pol_interp(self.alts_km), 0.0)

        # --- MLAT blending weight w ∈ [0, 1] ---
        # w = 0 at |MLAT| ≤ 50°  (pure mid-latitude GPI)
        # w = 1 at |MLAT| ≥ 70°  (full polar profile)
        _lo = _GPI["polar_mlat_lo"]
        _hi = _GPI["polar_mlat_hi"]
        w = float(np.clip((abs(self.mlat) - _lo) / (_hi - _lo), 0.0, 1.0))
        lam = self.lam_const * ((1.0 - w) * lam_mid + w * lam_polar)

        # --- Mid-lat β (3-body attachment, CGS) ---
        beta_mid = _GPI["k_att1"] * N_O2 * N_N2 + _GPI["k_att2"] * N_O2**2 * (
            _GPI["att_Te_ref"] / Te
        ) * np.exp(-_GPI["att_Te_exp"] / Te)
        beta_mid = np.maximum(beta_mid, 0.0)

        T_corr = (_GPI["Tn_ref"] / Tn) ** _GPI["n_beta"]
        beta = beta_mid * (1.0 + w * (T_corr - 1.0))

        alpha_corr = np.sqrt(_GPI["Te_ref"] / np.maximum(Te, 100.0))
        ad = _GPI["alpha_d"] * (1.0 + w * (alpha_corr - 1.0))
        adc = _GPI["alpha_dc"] * (1.0 + w * (alpha_corr - 1.0))
        ai = _GPI["alpha_i"] * np.ones_like(self.alts_km)
        B = np.maximum(_GPI["k_cluster"] * N**2, 0.0)
        gm = (
            np.zeros_like(self.alts_km)
            if self.polar_night
            else np.maximum(_GPI["k_detach"] * N, 0.0)
        )

        self.lam = lam
        self.beta = beta
        self.ad = ad  # (nalt,) array — differs from GPISolver scalar
        self.adc = adc  # (nalt,) array
        self.ai = ai  # (nalt,) array
        self.B = B
        self.gm = gm

        logger.debug(
            f"PolarGPISolver rate constants: MLAT={self.mlat:.1f}°, "
            f"w={w:.2f}, polar_night={self.polar_night}, "
            f"λ(70 km)={lam[np.argmin(np.abs(self.alts_km - 70))]:.2f}"
        )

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
    def _rhs(t, y, q_interp, b, gm, ad, adc, ai, B):
        """4-species GPI RHS — identical to GPISolver._rhs."""
        Ne, Nm, Np, Nxp = y
        Ne = max(Ne, 0.0)
        Nm = max(Nm, 0.0)
        Np = max(Np, 0.0)
        Nxp = max(Nxp, 0.0)
        q = float(q_interp(t))
        dNe = q + gm * Nm - b * Ne - ad * Ne * Np - adc * Ne * Nxp
        dNm = b * Ne - gm * Nm - ai * Nm * (Np + Nxp)
        dNp = q - B * Np - ad * Ne * Np - ai * Nm * Np
        dNxp = B * Np - adc * Ne * Nxp - ai * Nm * Nxp
        return [dNe, dNm, dNp, dNxp]

    # ------------------------------------------------------------------
    # Main solver
    # ------------------------------------------------------------------

    def _solve_alt(self, h: int) -> tuple:
        """Solve PolarGPI ODE at a single altitude index h.

        Returns (Ne_col, Nm_col, Np_col, Nxp_col) each of shape (ntime,).
        """
        ntime = len(self.t_eval)
        alt = self.alts_km[h]
        ne0 = max(float(self.Ne_iri[h]), 0.0)

        if alt < self.alt_min or alt > self.alt_max:
            nm0 = ne0 * self.lam[h]
            return (
                np.full(ntime, ne0),
                np.full(ntime, nm0),
                np.full(ntime, ne0),
                np.full(ntime, nm0),
            )

        y0 = [ne0, ne0 * self.lam[h], ne0, ne0 * self.lam[h]]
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
                float(self.beta[h]),
                float(self.gm[h]),
                float(self.ad[h]),
                float(self.adc[h]),
                float(self.ai[h]),
                float(self.B[h]),
            ),
        )
        if not sol.success:
            logger.warning(
                f"PolarGPI ODE did not converge at alt={alt:.0f} km: {sol.message}"
            )
        return (
            np.maximum(sol.y[0], 0.0),
            np.maximum(sol.y[1], 0.0),
            np.maximum(sol.y[2], 0.0),
            np.maximum(sol.y[3], 0.0),
        )

    def solve(self) -> GPIResult:
        """Solve polar-adjusted GPI ODE for all altitudes.

        Returns
        -------
        result : GPIResult
            Four-species density arrays, shape (ntime, nalt).
            Compatible with the standard GPI result — passes directly
            into ``compute_collision()`` and ``integrate_path()``.

        Notes
        -----
        The initial condition uses the blended λ(h) (polar or mid-lat) to
        set Nm₀ = Ne₀ × λ.  This means the solver starts from a
        high-latitude equilibrium rather than the mid-latitude one used
        by ``GPISolver``, which is important for events whose pre-event
        state (e.g., polar night) differs substantially from mid-latitude.
        """
        ntime = len(self.t_eval)
        nalt = len(self.alts_km)

        Ne = np.zeros((ntime, nalt))
        Nm = np.zeros((ntime, nalt))
        Np = np.zeros((ntime, nalt))
        Nxp = np.zeros((ntime, nalt))

        results = Parallel(n_jobs=-1, prefer="threads")(
            delayed(self._solve_alt)(h) for h in range(nalt)
        )
        for h, (ne_h, nm_h, np_h, nxp_h) in enumerate(results):
            Ne[:, h] = ne_h
            Nm[:, h] = nm_h
            Np[:, h] = np_h
            Nxp[:, h] = nxp_h

        w = iri_blend_weight(self.alts_km, self.blend_center_km, self.blend_width_km)
        Ne_iri = self.Ne_iri[np.newaxis, :]
        Ne[:, :] = (1.0 - w) * Ne + w * Ne_iri
        Ne_pos = Np + Nxp
        scale = ((1.0 - w) * Ne_pos + w * Ne_iri) / np.maximum(Ne_pos, 1.0)
        Np *= scale
        Nxp *= scale

        logger.info(
            f"PolarGPI solver complete: MLAT={self.mlat:.1f}°, "
            f"polar_night={self.polar_night}, "
            f"{nalt} altitudes, {ntime} time steps"
        )
        return GPIResult(time_s=self.t_eval, Ne=Ne, Nm=Nm, Np=Np, Nxp=Nxp)
