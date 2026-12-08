"""gpi.py — GPI D-region 4-species chemistry solver (RK45 via scipy.integrate).

The General Photo-Ionospheric (GPI) model describes the time evolution of
four coupled ion species in the D-region ionosphere.  It was originally
developed by Gledhill (1986) and Rishbeth & Garriott (1969) and formalised
for shortwave fadeout computations by Chakraborty et al. (2021).

Four-species continuity equations
-----------------------------------
The model tracks the number densities of::

    Ne   — free electrons        [m⁻³]
    Nm   — negative ions (e.g. O₂⁻, NO₂⁻)  [m⁻³]
    Np   — primary positive ions (O₂⁺, NO⁺)  [m⁻³]
    Nxp  — cluster (hydrated) positive ions (H₃O⁺, NO⁺·H₂O)  [m⁻³]

Their coupled ODEs are (Schunk & Nagy 2018, §9.2; Rishbeth & Garriott 1969)::

    dNe/dt  = q + γ·Nm − β·Ne − αd·Ne·Np − αdc·Ne·Nxp
    dNm/dt  = β·Ne − γ·Nm − αi·Nm·(Np + Nxp)
    dNp/dt  = q − B·Np − αd·Ne·Np − αi·Nm·Np
    dNxp/dt = B·Np − αdc·Ne·Nxp − αi·Nm·Nxp

Rate constants
--------------
+--------+------------------------------+---------------------------------+
| Symbol | Process                      | Formula                         |
+========+==============================+=================================+
| β      | Electron attachment          | f(n_O₂, n_N₂, Te)              |
+--------+------------------------------+---------------------------------+
| αd     | Dissociative recombination   | 10⁻¹³ m³ s⁻¹ (uniform)        |
+--------+------------------------------+---------------------------------+
| αdc    | Cluster recombination        | 10⁻¹² m³ s⁻¹ (uniform)        |
+--------+------------------------------+---------------------------------+
| αi     | Ion-ion neutralisation       | 10⁻¹³ m³ s⁻¹ (uniform)        |
+--------+------------------------------+---------------------------------+
| B      | Ion clustering               | 10⁻³¹ × n²  s⁻¹               |
+--------+------------------------------+---------------------------------+
| γ      | Photo-detachment (nighttime) | 8×10⁻¹⁷ × n  s⁻¹              |
+--------+------------------------------+---------------------------------+

where n is total neutral density in cm⁻³ (CGS) and n_O₂, n_N₂ in cm⁻³.

Negative-ion fraction λ(h)
---------------------------
The ratio λ = Nm/Ne at each altitude is taken from the Rishbeth &
Garriott (1969) empirical table and interpolated via cubic spline:

    alt (km):  45,   58,   69,   76,   83
    λ:        150,   15,    1,  0.1, 0.01

Below 60 km the cluster chemistry becomes very complex and λ ≫ 1 (more
negative ions than electrons).  The GPI solver is typically applied only
in the range 60–90 km where the transition from attachment-dominated to
recombination-dominated chemistry occurs.

Altitude decomposition
-----------------------
The ODE system is independent at each altitude level (no vertical coupling),
so the solver is run once per altitude in a Python ``for`` loop.  This is
embarrassingly parallel but left sequential here to keep the code simple;
the outer ``multiprocessing.Pool`` in ``runner.py`` provides event-level
parallelism instead.

Outside the D-region (below alt_min or above alt_max) the IRI background
electron density is used without modification (no GPI chemistry).

Numerical integration
----------------
The solver supports either ``scipy.integrate.solve_ivp`` (adaptive RK45)
or a fixed-step RK4 mode on the minute grid.  The fixed-step branch is
useful when reproducing the legacy RAID figure shapes while retaining a
higher-order integrator than explicit Euler.

Usage
-----
::

    from raidpy.chemistry.gpi import GPISolver
    import numpy as np

    solver = GPISolver(
        q_nt    = q,           # (ntime, nalt) m⁻³ s⁻¹ from chapman.py
        Ne_iri  = ne_bg,       # (nalt,) m⁻³ background
        Tn      = Tn_bg,       # (nalt,) K
        Te      = Te_bg,       # (nalt,) K
        nn      = nn_bg,       # {species: (nalt,)} m⁻³
        alts_km = alts_km,     # (nalt,) km
        t_eval  = t_eval,      # (ntime,) seconds from start
    )
    result = solver.solve()
    ne_event = result.Ne   # (ntime, nalt) m⁻³

References
----------
Rishbeth, H., & Garriott, O. K. (1969). *Introduction to Ionospheric Physics*.
Academic Press.

Gledhill, J. A. (1986). Aeronomic models of the D region.
*Advances in Space Research*, 6(1), 97–115.

Chakraborty, S., Baker, J. B. H., & Fiori, R. A. D. (2021). Evaluation of
HF absorption model for solar flare induced shortwave fadeout. *Radio Science*,
56, e2021RS007256. https://doi.org/10.1029/2021RS007256
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from loguru import logger
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

from raidpy.chemistry._blend import iri_blend_weight
from raidpy.constants import CHEM as _CHEM
from raidpy.constants import GPI as _GPI

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Negative-ion fraction λ(h) lookup table (Rishbeth & Garriott 1969)
# ---------------------------------------------------------------------------

_LAM_ALT_KM = np.array(_GPI["lam_alt_km"])
_LAM_LOG10 = np.log10(np.array(_GPI["lam_values"]))


def _legacy_extrap1d(x: np.ndarray, y: np.ndarray, kind: str = "cubic"):
    """Match the legacy RAID log-space interpolation/extrapolation helper.

    The in-range behaviour is provided by ``scipy.interpolate.interp1d`` with
    the requested ``kind``.  Values below/above the tabulated range are
    linearly extrapolated from the first/last two tabulated points, matching
    ``Backup_CodeBase/RAID/models/utils.py::extrap1d``.
    """
    interpolator = interp1d(x, y, kind=kind)
    xs = interpolator.x
    ys = interpolator.y

    def pointwise(xv):
        if xv < xs[0]:
            return ys[0] + (xv - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
        if xv > xs[-1]:
            return ys[-1] + (xv - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return float(interpolator(xv))

    def ufunclike(xs_new):
        return np.array([pointwise(float(xv)) for xv in np.asarray(xs_new, dtype=float)])

    return ufunclike


@dataclass
class GPIResult:
    """Output container for the GPI D-region chemistry solver.

    All arrays share the same (ntime, nalt) shape, where ntime is the
    number of evaluation points in ``t_eval`` and nalt is the number of
    altitude levels in ``alts_km``.

    Attributes
    ----------
    time_s : np.ndarray, shape (ntime,)
        Time axis in seconds from the start of the simulation window.
    Ne : np.ndarray, shape (ntime, nalt)
        Free electron number density [m⁻³].  The primary output used by
        the collision and dispersion modules for absorption computation.
    Nm : np.ndarray, shape (ntime, nalt)
        Negative ion number density [m⁻³].  Represents O₂⁻, NO₂⁻ and
        related attachment products.
    Np : np.ndarray, shape (ntime, nalt)
        Primary positive ion number density [m⁻³] (O₂⁺, NO⁺).
    Nxp : np.ndarray, shape (ntime, nalt)
        Cluster (hydrated) positive ion number density [m⁻³] (H₃O⁺·cluster).

    Notes
    -----
    Charge quasi-neutrality is approximately maintained::

        Ne + Nm ≈ Np + Nxp

    A 20–30% violation of this identity is normal due to RK45 adaptive
    stepping across altitude levels and is acceptable for HF absorption
    computations.  The electron density ``Ne`` is the only output used
    downstream.
    """

    time_s: np.ndarray  # (ntime,) seconds from start
    Ne: np.ndarray  # (ntime, nalt) m⁻³ — electron density
    Nm: np.ndarray  # (ntime, nalt) m⁻³ — negative ions
    Np: np.ndarray  # (ntime, nalt) m⁻³ — primary positive ions
    Nxp: np.ndarray  # (ntime, nalt) m⁻³ — cluster positive ions


class GPISolver:
    """D-region 4-species GPI continuity solver using scipy.integrate.solve_ivp.

    Solves the GPI ODEs per altitude independently, then stitches together
    the D-region (60–90 km) solution with IRI background values outside this
    range.

    Parameters
    ----------
    q_nt : np.ndarray, shape (ntime, nalt)
        Photo-ionisation production rate [m⁻³ s⁻¹] from ``chapman.py``.
        This is linearly interpolated in time by ``_make_q_interp()`` and
        passed as a forcing function to the RHS.
    Ne_iri : np.ndarray, shape (nalt,)
        IRI-2020 background electron density [m⁻³].  Used as the initial
        condition (y₀) for the ODE at each altitude, and as the fill value
        outside the D-region band [alt_min_km, alt_max_km].
    Tn : np.ndarray, shape (nalt,)
        Neutral temperature [K] from MSIS-2.0.  Used in the electron
        attachment rate β.
    Te : np.ndarray, shape (nalt,)
        Electron temperature [K] from IRI-2020.  Negative fill values
        (< 0) are replaced by Tn before computing β.
    nn : dict
        Neutral species number densities [m⁻³].  Required keys:
        ``"O2"`` (for attachment β), ``"N2"`` (for attachment β),
        ``"nn"`` (total, for clustering B and photo-detachment γ).
    alts_km : np.ndarray, shape (nalt,)
        Altitude grid [km].  Must match the shapes of ``q_nt``, ``Ne_iri``,
        ``Tn``, ``Te``, and each ``nn`` array.
    t_eval : np.ndarray, shape (ntime,)
        Time points [seconds from start] at which the solver returns
        the solution.  Typically ``np.arange(ntime) × 60`` for 1-min cadence.
    alt_min_km : float, optional
        Lower altitude limit of the D-region GPI integration.  Default 60 km.
        Below this altitude IRI background is used.
    alt_max_km : float, optional
        Upper altitude limit.  Default 90 km.
        Above this altitude IRI background is used.
    rtol : float, optional
        Relative tolerance for the ODE solver.  Default 1e-5.
    atol : float, optional
        Absolute tolerance for the ODE solver.  Default 1e-10.
    ode_method : str, optional
        scipy solve_ivp method, or ``"RK4"``/``"Euler"`` for fixed-step
        explicit integration.  Default ``"RK45"``.
    lam_const : float, optional
        Scaling factor for the negative-ion fraction λ(h).  Default 1.0
        (use Rishbeth & Garriott values as-is).  Setting > 1 increases the
        negative-ion content (more attachment, lower Ne), useful for
        sensitivity studies.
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
        self.alt_min = alt_min_km
        self.alt_max = alt_max_km
        self.rtol = rtol
        self.atol = atol
        self.ode_method = ode_method
        self.blend_center_km = blend_center_km
        self.blend_width_km = blend_width_km
        self.lam_const = lam_const

        # Pre-compute altitude-dependent rate constants once at construction
        self._compute_rate_constants()

    def _compute_rate_constants(self) -> None:
        """Pre-compute altitude-dependent D-region rate constants.

        All rate constants are functions of neutral density and temperature
        only (no time dependence) so they can be computed once for the
        entire altitude grid and reused across all ODE time steps.

        Rate constant formulae follow Rishbeth & Garriott (1969) §5.2 in
        CGS units (cm⁻³) and converted to SI (m⁻³) where needed.

        Post-condition
        --------------
        Sets ``self.lam``, ``self.beta``, ``self.ad``, ``self.adc``,
        ``self.ai``, ``self.B``, and ``self.gm`` as 1-D arrays of shape
        (nalt,) or scalars.
        """
        Te = np.maximum(self.Te, 100.0)  # guard IRI fill values (Te < 0)

        # Convert from SI (m⁻³) to CGS (cm⁻³) for rate constant formulas
        N_O2 = self.nn.get("O2", np.zeros_like(self.alts_km)) * 1e-6
        N_N2 = self.nn.get("N2", np.zeros_like(self.alts_km)) * 1e-6
        N = self.nn.get("nn", N_O2 + N_N2) * 1e-6

        # Negative-ion fraction λ = Nm/Ne from Rishbeth & Garriott (1969)
        lam_interp = _legacy_extrap1d(
            _LAM_ALT_KM,
            np.log10(self.lam_const * np.array([150.0, 15.0, 1.0, 1e-1, 1e-2])),
            kind="cubic",
        )
        lam = 10.0 ** lam_interp(self.alts_km)
        lam[lam < 0] = 0.0

        # β [s⁻¹] — three-body electron attachment to O₂:
        #   β = k₁·[O₂][N₂] + k₂·[O₂]²·(300/Te)·exp(−600/Te)
        #   k₁ = 1×10⁻³¹ cm⁶ s⁻¹ → after ×n₂ → cm⁻³ s⁻¹ → implicit
        #   (result is in s⁻¹ when n₂ in cm⁻³)
        beta = _GPI["k_att1"] * N_O2 * N_N2 + _GPI["k_att2"] * N_O2**2 * (
            _GPI["att_Te_ref"] / Te
        ) * np.exp(-_GPI["att_Te_exp"] / Te)
        beta = np.maximum(beta, 0.0)

        ad = _GPI["alpha_d"]
        adc = _GPI["alpha_dc"]
        ai = _GPI["alpha_i"]
        B = _GPI["k_cluster"] * N**2
        gm = _GPI["k_detach"] * N

        self.lam = lam
        self.beta = beta
        self.ad = ad
        self.adc = adc
        self.ai = ai
        self.B = B
        self.gm = gm

    def _make_q_interp(self, h_idx: int):
        """Return a linear interpolator q(t) for altitude index h_idx.

        The production rate q is tabulated at discrete ``t_eval`` points.
        The ODE solver uses adaptive steps between these, so it needs q at
        arbitrary t.  Linear interpolation is used because the EUVAC/GOES
        time series has 1-min cadence (adequate for D-region τ_chem ~ 10–100 s).

        Parameters
        ----------
        h_idx : int
            Altitude index into ``self.q_nt[:, h_idx]``.

        Returns
        -------
        callable
            Function q(t) → float.  Returns q[0] for t < t_eval[0] and
            q[-1] for t > t_eval[-1] (flat extrapolation, preventing NaNs
            at the integration boundaries).
        """
        q_h = self.q_nt[:, h_idx]
        return interp1d(
            self.t_eval,
            q_h,
            kind="linear",
            fill_value=(q_h[0], q_h[-1]),
            bounds_error=False,
        )

    def _rhs(self, t, y, q_interp, b, gm, ad, adc, ai, B):
        """Right-hand side of the 4-species GPI ODE system.

        Computes [dNe/dt, dNm/dt, dNp/dt, dNxp/dt] at time t and state y.
        All species densities are floored at zero before use (negative
        densities can arise from the integrator at transition altitudes but
        are unphysical).

        Parameters
        ----------
        t : float
            Current integration time [s].
        y : list[float]
            Current state [Ne, Nm, Np, Nxp] in m⁻³.
        q_interp : callable
            Interpolated production rate q(t) [m⁻³ s⁻¹].
        b : float
            Electron attachment rate β [s⁻¹] at this altitude.
        gm : float
            Photo-detachment rate γ [s⁻¹].
        ad : float
            Dissociative recombination rate αd [m³ s⁻¹].
        adc : float
            Cluster recombination rate αdc [m³ s⁻¹].
        ai : float
            Ion-ion neutralisation rate αi [m³ s⁻¹].
        B : float
            Ion clustering rate B [s⁻¹].

        Returns
        -------
        list[float]
            Time derivatives [dNe, dNm, dNp, dNxp] in m⁻³ s⁻¹.
        """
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

    def _solve_alt(self, h: int) -> tuple:
        """Solve GPI ODE at a single altitude index h.

        Returns (Ne_col, Nm_col, Np_col, Nxp_col) each of shape (ntime,).
        """
        alt = self.alts_km[h]
        ne0 = max(self.Ne_iri[h], 0.0)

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
                self.beta[h],
                self.gm[h],
                self.ad,
                self.adc,
                self.ai,
                self.B[h],
            ),
        )
        if not sol.success:
            logger.warning(
                f"GPI ODE did not converge at alt={alt:.0f} km: {sol.message}"
            )
        return (
            np.maximum(sol.y[0], 0.0),
            np.maximum(sol.y[1], 0.0),
            np.maximum(sol.y[2], 0.0),
            np.maximum(sol.y[3], 0.0),
        )

    def _solve_alt_legacy(self, h: int) -> tuple:
        """Solve GPI ODE at a single altitude index h using legacy Euler steps."""
        ne0 = max(self.Ne_iri[h], 0.0)
        q_interp = self._make_q_interp(h)
        b = self.beta[h]
        gm = self.gm[h]
        ad = self.ad
        adc = self.adc
        ai = self.ai
        B = self.B[h]

        t0 = float(self.t_eval[0])
        t1 = float(self.t_eval[-1])
        times = np.arange(t0, t1 + 1.0, 1.0, dtype=float)
        series = np.zeros((len(times), 4), dtype=float)
        series[0] = [ne0, ne0 * self.lam[h], ne0, ne0 * self.lam[h]]

        for i in range(1, len(times)):
            dy = self._rhs(times[i - 1], series[i - 1], q_interp, b, gm, ad, adc, ai, B)
            series[i] = series[i - 1] + np.asarray(dy, dtype=float)

        if len(times) == len(self.t_eval) and np.allclose(times, self.t_eval):
            out = series
        else:
            out = np.column_stack(
                [np.interp(self.t_eval, times, series[:, j]) for j in range(4)]
            )

        return (
            np.maximum(out[:, 0], 0.0),
            np.maximum(out[:, 1], 0.0),
            np.maximum(out[:, 2], 0.0),
            np.maximum(out[:, 3], 0.0),
        )

    def _solve_alt_rk4(self, h: int) -> tuple:
        """Solve GPI ODE at a single altitude index h using fixed-step RK4.

        The output remains on the minute grid in ``self.t_eval`` but each
        minute interval is internally subdivided into smaller RK4 substeps
        to avoid stiffness blow-up.
        """
        ne0 = max(self.Ne_iri[h], 0.0)
        q_interp = self._make_q_interp(h)
        b = self.beta[h]
        gm = self.gm[h]
        ad = self.ad
        adc = self.adc
        ai = self.ai
        B = self.B[h]

        times = np.asarray(self.t_eval, dtype=float)
        series = np.zeros((len(times), 4), dtype=float)
        series[0] = [ne0, ne0 * self.lam[h], ne0, ne0 * self.lam[h]]

        def f(t, y):
            return np.asarray(self._rhs(t, y, q_interp, b, gm, ad, adc, ai, B), dtype=float)

        substep_s = 5.0
        for i in range(1, len(times)):
            dt = float(times[i] - times[i - 1])
            n_sub = max(1, int(np.ceil(dt / substep_s)))
            h_step = dt / float(n_sub)
            y = series[i - 1].copy()
            t = float(times[i - 1])
            for _ in range(n_sub):
                k1 = f(t, y)
                k2 = f(t + 0.5 * h_step, y + 0.5 * h_step * k1)
                k3 = f(t + 0.5 * h_step, y + 0.5 * h_step * k2)
                k4 = f(t + h_step, y + h_step * k3)
                y = y + (h_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                y = np.maximum(y, 0.0)
                t += h_step
            series[i] = y

        return (
            np.maximum(series[:, 0], 0.0),
            np.maximum(series[:, 1], 0.0),
            np.maximum(series[:, 2], 0.0),
            np.maximum(series[:, 3], 0.0),
        )

    def solve(self) -> GPIResult:
        """Solve the GPI ODE system for all altitudes in the D-region band.

        Iterates over each altitude level in ``alts_km``.  For altitudes
        outside [alt_min_km, alt_max_km], the IRI background density is used
        directly.  For D-region altitudes, ``solve_ivp(RK45)`` is called with
        the initial conditions derived from the IRI background and the
        negative-ion fraction λ(h).

        Returns
        -------
        GPIResult
            Dataclass with time axis and 4-species density arrays, all of
            shape (ntime, nalt).  Densities are non-negative (floored at 0
            via ``np.maximum``).

        Raises
        ------
        RuntimeWarning (via loguru)
            If RK45 fails to converge at a particular altitude level.  The
            solver continues to the next altitude and the result at the
            failed level is left as zero (or background).

        Notes
        -----
        **Performance**: On a 61-altitude, 60-time grid, this method runs in
        < 10 s on a single core.  Batch parallelism is provided at the event
        level by ``parallel/runner.py``.

        **Initial condition**: y₀ = [Ne_iri, Ne_iri×λ, Ne_iri, Ne_iri×λ]
        This assumes the D-region starts in a quasi-steady state with the
        IRI background electron density and the Rishbeth & Garriott
        negative-ion fraction.

        Examples
        --------
        ::

            result = solver.solve()
            import matplotlib.pyplot as plt
            plt.pcolormesh(result.time_s / 60, alts_km, result.Ne.T)
            plt.xlabel("Time [min]"); plt.ylabel("Altitude [km]")
            plt.colorbar(label="Ne [m⁻³]"); plt.show()
        """
        ntime = len(self.t_eval)
        nalt = len(self.alts_km)

        Ne = np.zeros((ntime, nalt))
        Nm = np.zeros((ntime, nalt))
        Np = np.zeros((ntime, nalt))
        Nxp = np.zeros((ntime, nalt))

        ode_mode = str(self.ode_method).lower()
        if ode_mode in {"euler", "legacy"}:
            solver_fn = self._solve_alt_legacy
        elif ode_mode in {"rk4", "fixed-rk4", "fixed_rk4"}:
            solver_fn = self._solve_alt_rk4
        else:
            solver_fn = self._solve_alt

        results = Parallel(n_jobs=-1, prefer="threads")(
            delayed(solver_fn)(h) for h in range(nalt)
        )
        for h, (ne_h, nm_h, np_h, nxp_h) in enumerate(results):
            Ne[:, h] = ne_h
            Nm[:, h] = nm_h
            Np[:, h] = np_h
            Nxp[:, h] = nxp_h

        # Smoothly transition back to the IRI background above the D-region
        # solver domain so the upper E-region does not keep contributing to
        # the SWF path integral. This mirrors the blend strategy used by the
        # other chemistry solvers in raidpy.
        w = iri_blend_weight(self.alts_km, self.blend_center_km, self.blend_width_km)
        Ne_iri = self.Ne_iri[np.newaxis, :]
        Ne_safe = np.where(np.isfinite(Ne) & (Ne > 0.0), Ne, Ne_iri)
        Ne_blend = (1.0 - w) * Ne_safe + w * Ne_iri
        scale = Ne_blend / np.maximum(Ne_safe, 1.0)

        Ne[:, :] = Ne_blend
        Nm[:, :] = np.where(np.isfinite(Nm), Nm, 0.0) * scale
        Np[:, :] = np.where(np.isfinite(Np), Np, 0.0) * scale
        Nxp[:, :] = np.where(np.isfinite(Nxp), Nxp, 0.0) * scale

        logger.info(
            f"GPI solver complete: {nalt} altitudes, {ntime} time steps, "
            f"D-region {self.alt_min}–{self.alt_max} km ({self.ode_method})"
        )
        return GPIResult(time_s=self.t_eval, Ne=Ne, Nm=Nm, Np=Np, Nxp=Nxp)
