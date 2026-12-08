"""swf.py — Full solar-flare shortwave-fadeout (SWF) pipeline.

This module is the top-level orchestrator for the SWF computation.  It
stitches together every sub-module (GOES fetch → background ionosphere →
EUVAC+ irradiance → Chapman production → GPI chemistry → collision
frequencies → dispersion → path integral) into a single callable:
``compute_swf()``.

Pipeline steps
--------------
1. **Background ionosphere** — IRI-2020 / MSIS-2.0 / IGRF-13, interpolated
   onto the path altitude grid.
2. **GOES XRS data** — fetched automatically (3-tier) or injected by the
   caller.
3. **EUVAC+ solar flux** — 37-bin photon spectrum, F10.7-scaled, with
   observed GOES HXR/SXR photon flux replacing bins 35 and 36 at each
   minute.
4. **Solar zenith angle** — computed via ``pysolar`` at each time step for
   the path location; falls back to χ = 60° if ``pysolar`` is unavailable.
5. **Chapman production rate** q(χ, h, t) — Numba-JIT triple loop over
   time × wavelength bins × altitude.
6. **GPI ODE solver** — adaptive RK45 over the D-region; IRI fill-in above
   ``gpi_alt_max_km``.
7. **Collision frequencies** — all four formulations (FT, SN, AV_CC, AV_MB).
8. **Dispersion** — Appleton-Hartree O-mode (AH) and Sen-Wyller (SW) with
   Gauss-Laguerre C(p,y); each returns the complex refractive index profile
   κ(h) [dB/m] and μ(h) = Re(n).
9. **Path integral** — β [dB] and φ [rad] via ``integrate_path()``, identical
   for NVIS (ds = 1 km) and oblique (user-supplied ds_m).

Oblique path override
---------------------
When the caller supplies an ``ObliquePath``, the user-provided ``ne``, ``Te``,
``Tn``, ``nn`` arrays replace the GPI output along the ray.  IGRF is still
evaluated internally at each waypoint to obtain the local magnetic field
components B_L (longitudinal) and B_T (transverse) needed by the
Appleton-Hartree dispersion relation.

Reference
---------
Chakraborty et al. (2021), Radio Science, §2–3.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from loguru import logger

from raidpy.absorption.collision import compute_collision
from raidpy.absorption.dispersion import compute_ah, compute_sw, integrate_path
from raidpy.chemistry.gpi import GPISolver
from raidpy.config import Config
from raidpy.ionosphere.background import IonosphereProfile, get_background
from raidpy.irradiance.chapman import production_rate
from raidpy.irradiance.euvac import Euvac
from raidpy.path.profile import AbsorptionResult, NVISPath, ObliquePath


def compute_swf(
    date: datetime,
    path: "NVISPath | ObliquePath",
    goes_dataset=None,
    background: IonosphereProfile | None = None,
    f107d: float = 120.0,
    f107a: float = 120.0,
    duration_hours: float = 2.0,
    dt_min: float = 1.0,
    config: Config = Config(),
) -> AbsorptionResult:
    """Run the full solar-flare SWF pipeline for one event and one path.

    The function is intentionally stateless: every call is independent so
    that ``parallel.runner.run_batch`` can map it across (event × path)
    pairs using ``multiprocessing.Pool``.

    Parameters
    ----------
    date : datetime
        Event start time in UTC.  The GOES XRS window and the EUVAC time
        series both begin here.
    path : NVISPath or ObliquePath
        Propagation path geometry.

        * ``NVISPath`` — vertical column at a fixed (lat, lon); the
          altitude grid and ``ds_m = 1000 m`` steps are set internally.
        * ``ObliquePath`` — user-supplied (lat, lon, alt_km) waypoints with
          precomputed ``ds_m`` arc-length elements and event-modified
          ionospheric state (``ne``, ``Te``, ``Tn``, ``nn``).

    goes_dataset : xr.Dataset or None, optional
        Pre-fetched GOES XRS dataset (variables ``xrsa_W_m2``,
        ``xrsb_W_m2`` vs ``time``).  If *None* the function calls
        ``goes.fetch_xrs()`` automatically using the 3-tier strategy.
        Pass an explicit dataset to avoid repeated network fetches in
        batch mode.
    background : IonosphereProfile or None, optional
        Pre-computed background ionosphere.  If *None*, ``get_background()``
        is called using IRI-2020, MSIS-2.0, and IGRF-13.  Reuse across
        multiple events to save IRI/MSIS call overhead.
    f107d : float, optional
        Daily F10.7 solar flux index in solar flux units (sfu = 10⁻²²
        W m⁻² Hz⁻¹).  Used to scale the quiet-Sun EUVAC spectrum.
        Typical range: 70 (solar minimum) – 250 (solar maximum).
        Default: 120.
    f107a : float, optional
        81-day centred average of F10.7 (sfu).  The EUVAC scaling uses
        ``P = (f107d + f107a) / 2``; see Richards et al. (1994).
        Default: 120.
    duration_hours : float, optional
        Length of the simulation window in hours, starting at ``date``.
        Default: 2.0.
    dt_min : float, optional
        Time resolution of the output in minutes.  The GPI solver uses
        adaptive stepping internally; ``dt_min`` only controls the time
        grid on which results are reported.  Default: 1.0.
    config : Config, optional
        Package-wide configuration object.

    Returns
    -------
    AbsorptionResult
        Dataclass containing:

        * ``time``        — datetime64[ns] array, length ``ntime``
        * ``beta_ah_sn``  — column absorption, AH + Schunk-Nagy  [dB]
        * ``beta_ah_cc``  — column absorption, AH + Chapman-Cowling [dB]
        * ``beta_ah_mb``  — column absorption, AH + Maxwell-Boltzmann [dB]
        * ``beta_sw_me``  — column absorption, Sen-Wyller + monoenergetic [dB]
        * ``phi_ah_sn``   — excess phase, AH + SN  [rad]
        * ``phi_ah_cc``   — excess phase, AH + CC  [rad]
        * ``phi_ah_mb``   — excess phase, AH + MB  [rad]
        * ``phi_sw_me``   — excess phase, SW + ME  [rad]

    Notes
    -----
    **Magnetic field decomposition** (NVIS path):

        B_L = B_total × |sin(incl)|   — longitudinal (field-aligned) component
        B_T = B_total × |cos(incl)|   — transverse component

    where ``incl`` is the magnetic dip angle from IGRF-13.  The O-mode
    Appleton-Hartree expression depends on both components; the X-mode and
    circular modes (R, L) depend only on B_L.  This implementation uses the
    O-mode as the dominant propagation mode for riometer / ionosonde paths.

    **Oblique path override**: when ``ObliquePath`` is detected, the GPI
    solver still runs on the NVIS background to produce a D-region
    reference, but the absorption integral uses the user-supplied ``ne``
    (event-modified density along the ray) instead.  IGRF is evaluated at
    each waypoint individually to get the correct local B-field.

    Examples
    --------
    Reproduce Figure 4 of Chakraborty et al. (2021)::

        from datetime import datetime
        import raidpy

        result = raidpy.compute_swf(
            date=datetime(2015, 3, 11, 16, 0),
            path=raidpy.NVISPath(lat=45.4, lon=-75.5, freq_hz=30e6),
            f107d=148.0,
            f107a=134.0,
            duration_hours=3.0,
        )
        print(f"Peak β_AH+SN = {result.beta_ah_sn.max():.2f} dB")

    Raises
    ------
    RuntimeError
        If GOES data cannot be fetched from any tier and no ``goes_dataset``
        is provided.  In practice the function degrades gracefully to a
        quiet-Sun EUVAC spectrum with a warning.
    """
    alts_km = path.alts_km
    # Total number of output time steps
    ntime = int(duration_hours * 60 / dt_min) + 1
    # Time vector in seconds from event start; passed to GPI solver and SZA
    t_eval = np.arange(ntime) * dt_min * 60.0

    # ------------------------------------------------------------------ #
    # Step 1 — Background ionosphere
    # ------------------------------------------------------------------ #
    # For NVIS we know the exact lat/lon.  For an oblique path we use the
    # path centroid as an approximation for the single IRI/MSIS evaluation
    # point (the caller can pre-supply `background` to avoid this).
    if background is None:
        if isinstance(path, NVISPath):
            lat, lon = path.lat, path.lon
        else:
            lat = float(path.lats.mean())
            lon = float(path.lons.mean())
        logger.info(f"Computing background ionosphere at ({lat:.2f}°N, {lon:.2f}°E) …")
        background = get_background(date, lat, lon, alts_km=alts_km, config=config)

    # Interpolate every background quantity onto the path altitude grid.
    # This is necessary because the background may be computed on the full
    # 10–500 km grid while `alts_km` may be only the 60–120 km D-region.
    ne_iri = np.interp(alts_km, background.alts_km, background.ne)
    Te_bg = np.interp(alts_km, background.alts_km, background.Te)
    Tn_bg = np.interp(alts_km, background.alts_km, background.Tn)
    nn_bg = {
        sp: np.interp(
            alts_km,
            background.alts_km,
            background.nn.get(sp, np.zeros_like(background.alts_km)),
        )
        for sp in ("N2", "O2", "O", "He", "H", "NO", "nn")
    }
    # Decompose IGRF total field into longitudinal (B_L) and transverse (B_T)
    # components relative to the wave propagation direction (vertical for NVIS).
    # dip angle `incl` is the angle between B and the horizontal plane.
    B_total = np.interp(alts_km, background.alts_km, background.B_total)
    B_incl = np.interp(alts_km, background.alts_km, background.B_incl)
    B_L = B_total * np.abs(np.sin(np.deg2rad(B_incl)))  # field-aligned
    B_T = B_total * np.abs(np.cos(np.deg2rad(B_incl)))  # perpendicular

    # ------------------------------------------------------------------ #
    # Step 2 — GOES XRS data
    # ------------------------------------------------------------------ #
    if goes_dataset is None:
        from raidpy.goes.fetcher import fetch_xrs

        start = date
        end = date + timedelta(hours=duration_hours)
        logger.info(f"Fetching GOES XRS data for {start.date()} …")
        try:
            goes_dataset = fetch_xrs(start, end, config=config)
        except Exception as exc:
            # Non-fatal: fall back to quiet-Sun spectrum with a warning.
            # This happens for historical events where no GOES data is cached
            # and the network is unavailable.
            logger.warning(
                f"GOES XRS fetch failed ({exc}); falling back to "
                "F10.7-scaled quiet-sun EUVAC spectrum."
            )
            goes_dataset = None

    # ------------------------------------------------------------------ #
    # Step 3 — EUVAC+ solar irradiance time series: shape (ntime, 37)
    # ------------------------------------------------------------------ #
    # Build the datetime64 time axis for the output arrays.
    times_dt64 = np.array(
        [np.datetime64(date + timedelta(seconds=float(ts)), "ns") for ts in t_eval]
    )

    if goes_dataset is not None:
        # Interpolate observed GOES XRS onto the model time axis, then
        # overwrite EUVAC bins 35 (HXR 0.05–0.4 nm) and 36 (SXR 0.1–0.8 nm)
        # with photon-flux equivalents derived from W m⁻² measurements.
        flux_nt37 = Euvac.from_goes_dataset(
            f107d, f107a, goes_dataset, times=times_dt64
        )
    else:
        # Quiet-sun spectrum only: replicate the static 37-element vector
        # across all time steps.
        euvac = Euvac(f107d, f107a)
        flux_nt37 = np.tile(euvac.flux, (ntime, 1))

    # ------------------------------------------------------------------ #
    # Step 4 — Solar zenith angle χ(t) for the path location
    # ------------------------------------------------------------------ #
    # χ enters the Chapman optical depth τ = sec(χ) Σ_s [n_s σ_s H_s].
    # For a NVIS path we use the fixed station lat/lon.
    # For an oblique path we use the path centroid (approximation).
    if isinstance(path, NVISPath):
        lat_sza, lon_sza = path.lat, path.lon
    else:
        lat_sza = float(path.lats.mean())
        lon_sza = float(path.lons.mean())
    chi_deg = _sza_series(lat_sza, lon_sza, date, t_eval)  # (ntime,)

    # ------------------------------------------------------------------ #
    # Step 5 — Chapman ionisation production rate q(ntime, nalt)
    # ------------------------------------------------------------------ #
    logger.info("Computing Chapman production rate q(h,t) …")
    q_nt = production_rate(flux_nt37, nn_bg, Tn_bg, chi_deg, alts_km)
    # q_nt units: m⁻³ s⁻¹ (ion pairs produced per unit volume per second)

    # ------------------------------------------------------------------ #
    # Step 6 — GPI D-region chemistry solver → ne(ntime, nalt)
    # ------------------------------------------------------------------ #
    # The solver integrates the 4-species ODE at each altitude independently
    # using scipy's RK45.  Altitudes outside [gpi_alt_min_km, gpi_alt_max_km]
    # receive the IRI background directly.
    logger.info("Running GPI RK45 chemistry solver …")
    solver = GPISolver(
        q_nt=q_nt,
        Ne_iri=ne_iri,
        Tn=Tn_bg,
        Te=Te_bg,
        nn=nn_bg,
        alts_km=alts_km,
        t_eval=t_eval,
        alt_min_km=config.gpi_alt_min_km,
        alt_max_km=config.gpi_alt_max_km,
        rtol=config.gpi_rtol,
        atol=config.gpi_atol,
    )
    gpi = solver.solve()

    # ------------------------------------------------------------------ #
    # Oblique-path density override
    # ------------------------------------------------------------------ #
    if isinstance(path, ObliquePath):
        # Replace GPI-derived ne with the user-supplied event-modified density
        # along the oblique ray.  The user has accounted for the actual ray
        # geometry in their own forward model; we just integrate along it.
        ne_path = np.tile(path.ne, (ntime, 1))  # broadcast (nwp,) → (ntime, nwp)
        Te_bg = path.Te
        Tn_bg = path.Tn
        nn_bg = path.nn

        # Evaluate IGRF at each waypoint to get the correct local B-field.
        # This must be done per-waypoint because the field varies along the ray.
        from raidpy.ionosphere.igrf13 import IGRF2d

        igrf_obj = IGRF2d()
        B_L = np.zeros(len(path.alts_km))
        B_T = np.zeros(len(path.alts_km))
        for i, (la, lo, alt) in enumerate(path.waypoints):
            igrf = igrf_obj.compute(date, np.array([alt]), la, lo)
            incl = igrf["incl"][0]  # dip angle at this waypoint, degrees
            B_tot = igrf["total"][0]  # total field magnitude, T
            B_L[i] = B_tot * np.abs(np.sin(np.deg2rad(incl)))
            B_T[i] = B_tot * np.abs(np.cos(np.deg2rad(incl)))
    else:
        # NVIS: use GPI-derived electron density
        ne_path = gpi.Ne  # shape (ntime, nalt)

    # ------------------------------------------------------------------ #
    # Step 7 — Collision frequencies + dispersion + path integral
    # ------------------------------------------------------------------ #
    # For each time step:
    #   a) Compute 4 collision-frequency profiles (FT, SN, AV_CC, AV_MB)
    #   b) Feed each into AH or SW dispersion → κ [dB/m], μ = Re(n)
    #   c) Integrate along the path → β [dB], φ [rad]
    logger.info("Computing absorption and phase profiles …")
    ds_m = path.ds_m  # (nalt,) or (nwp,) arc-length element, m
    freq_hz = path.freq_hz

    # Pre-allocate output arrays
    beta_ah_sn = np.zeros(ntime)
    phi_ah_sn = np.zeros(ntime)
    beta_ah_cc = np.zeros(ntime)
    phi_ah_cc = np.zeros(ntime)
    beta_ah_mb = np.zeros(ntime)
    phi_ah_mb = np.zeros(ntime)
    beta_sw_me = np.zeros(ntime)
    phi_sw_me = np.zeros(ntime)

    for t in range(ntime):
        ne_h = ne_path[t]  # electron density profile at this time step, m⁻³

        # All four collision-frequency profiles at this time step
        col = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg, ne=ne_h)

        # Appleton-Hartree O-mode with three collision formulations
        k_sn, mu_sn = compute_ah(ne_h, col.nu_sn, B_T, B_L, freq_hz)
        k_cc, mu_cc = compute_ah(ne_h, col.nu_av_cc, B_T, B_L, freq_hz)
        k_mb, mu_mb = compute_ah(ne_h, col.nu_av_mb, B_T, B_L, freq_hz)

        # Sen-Wyller with monoenergetic (Friedrich-Tonker) collision frequency
        k_sw, mu_sw = compute_sw(ne_h, col.nu_ft, freq_hz)

        # Path integral: β [dB] = ∫κ ds,  φ [rad] = (ω/c) ∫(Re(n)−1) ds
        beta_ah_sn[t], phi_ah_sn[t] = integrate_path(k_sn, mu_sn, ds_m, freq_hz)
        beta_ah_cc[t], phi_ah_cc[t] = integrate_path(k_cc, mu_cc, ds_m, freq_hz)
        beta_ah_mb[t], phi_ah_mb[t] = integrate_path(k_mb, mu_mb, ds_m, freq_hz)
        beta_sw_me[t], phi_sw_me[t] = integrate_path(k_sw, mu_sw, ds_m, freq_hz)

    return AbsorptionResult(
        time=times_dt64,
        beta_ah_sn=beta_ah_sn,
        beta_ah_cc=beta_ah_cc,
        beta_ah_mb=beta_ah_mb,
        beta_sw_me=beta_sw_me,
        phi_ah_sn=phi_ah_sn,
        phi_ah_cc=phi_ah_cc,
        phi_ah_mb=phi_ah_mb,
        phi_sw_me=phi_sw_me,
    )


# ---------------------------------------------------------------------------
# Private helper
# ---------------------------------------------------------------------------


def _sza_series(
    lat: float,
    lon: float,
    start: datetime,
    t_eval: np.ndarray,
) -> np.ndarray:
    """Compute the solar zenith angle time series at a fixed geographic point.

    Uses ``pysolar.solar.get_altitude`` to compute the solar elevation angle
    at each time step, then converts to zenith angle (χ = 90° − elevation).

    Parameters
    ----------
    lat : float
        Geographic latitude, degrees north.
    lon : float
        Geographic longitude, degrees east (negative for west).
    start : datetime
        Simulation start time (UTC, naive or timezone-aware).
    t_eval : np.ndarray
        Time offsets from ``start`` in seconds, shape (ntime,).

    Returns
    -------
    np.ndarray
        Solar zenith angle in degrees, shape (ntime,).  Values in [0°, 180°].
        Returns a constant 60° array with a warning if ``pysolar`` is not
        installed — a physically plausible mid-latitude daytime value.

    Notes
    -----
    χ = 0° means directly overhead (subsolar point); χ = 90° is the
    terminator.  For χ > 90° the sun is below the horizon; the Chapman
    production rate clips to near-zero in that case (exp(-sec(χ)·τ) → 0).
    """
    try:
        from datetime import timezone

        from pysolar.solar import get_altitude

        sza = np.empty(len(t_eval))
        for i, dt_s in enumerate(t_eval):
            # Build a timezone-aware UTC datetime for each evaluation point
            ts = start + timedelta(seconds=float(dt_s))
            ts = ts.replace(tzinfo=timezone.utc)
            elev = get_altitude(lat, lon, ts)  # solar elevation above horizon, deg
            sza[i] = 90.0 - elev  # convert to zenith angle
        return sza

    except ImportError:
        # pysolar is listed as an optional dependency; if missing, use a
        # constant mid-latitude daytime approximation and warn the user.
        logger.warning(
            "pysolar not installed — using constant χ = 60° for all time steps. "
            "Install pysolar for accurate solar zenith angles."
        )
        return np.full(len(t_eval), 60.0)
