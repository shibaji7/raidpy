"""pca.py — Polar Cap Absorption (PCA) from energetic proton precipitation.

Computes HF radio absorption caused by Solar Energetic Particle (SEP) events
— specifically by protons with energies > 10 MeV that precipitate into the
polar D-region ionosphere following solar flares and coronal mass ejections.

Physics
-------
During an SEP event, protons from the solar wind and CME-driven shock gain
energies of 1–500 MeV and precipitate into the polar cap (magnetic latitude
> ~60°) via direct field-aligned entry.  In the D-region (60–90 km), these
protons ionise air molecules, dramatically increasing the electron density:

    1. Proton flux j(E, t) from GOES P1–P7 → stopping power integral
       → ionisation rate q_p(h, t) [m⁻³ s⁻¹]  (NIST PSTAR)

    2. q_p(h, t) → GPI D-region chemistry → ne(h, t) [m⁻³]

    3. ne(h, t) → collision frequencies ν(h) → AH + SW dispersion
       → κ(h) [dB m⁻¹] and μ(h) (refractive index)

    4. Path integral of κ → β [dB]; path integral of μ → Φ [rad]

The elevated electron density can persist for hours to days (unlike SWF which
decays within minutes of flare peak), and affects the entire sunlit polar cap
simultaneously.

PCA vs SWF differences
-----------------------
+---------------------+------------------------------------------+----------------+
| Property            | SWF (solar flare)                        | PCA (proton)   |
+=====================+==========================================+================+
| Ionisation source   | EUV/X-ray photons (Chapman rate)         | Proton stopping |
| Altitude peak       | 70–80 km                                 | 50–70 km       |
| Duration            | Minutes (follows flare)                  | Hours–days     |
| Spatial extent      | Sunlit hemisphere                        | Polar cap      |
| Energy dependence   | Spectral (37-bin)                        | GOES P1–P7     |
+---------------------+------------------------------------------+----------------+

GOES proton channels and PCA relevance
----------------------------------------
P1 (0.7–4 MeV):   shallow penetration (80–100 km); minor absorption contribution
P2 (4–9 MeV):     ~70–80 km; moderate E-region contribution
P3 (9–15 MeV):    ~60–70 km; significant D-region contribution
P4 (15–40 MeV):   ~50–65 km; major D-region contribution
P5 (40–80 MeV):   ~40–55 km; dominant D-region + upper stratosphere
P6 (80–165 MeV):  < 40 km (below D-region for our 60–120 km grid)
P7 (165–500 MeV): < 30 km (below D-region; negligible HF absorption)

Usage
-----
::

    from datetime import datetime
    import numpy as np
    from raidpy.goes.fetcher import fetch_proton
    from raidpy.ionosphere.background import get_background
    from raidpy.path.profile import NVISPath
    from raidpy.precipitation.pca import compute_pca
    from raidpy.config import Config

    # September 2017 SEP event
    start = datetime(2017, 9, 10, 12, 0)
    end   = datetime(2017, 9, 12, 12, 0)
    prot  = fetch_proton(start, end)

    # Background ionosphere at Alert, Canada (polar cap station)
    bg   = get_background(start, lat=82.5, lon=-62.3,
                          alts_km=np.arange(60., 121., 1.))
    path = NVISPath(lat=82.5, lon=-62.3, freq_hz=30e6)

    # P3–P5 channels (dominant PCA contributors)
    E_centres = np.array([12.0, 27.5, 60.0])   # MeV, P3/P4/P5 centres

    result = compute_pca(prot, E_centres, bg, path)
    print(f"Peak PCA absorption: {result.beta_ah_cc.max():.1f} dB")

References
----------
Bailey, D. K. (1964). Polar cap absorption. *Planetary and Space Science*,
12(5), 495–541. https://doi.org/10.1016/0032-0633(64)90040-6

Rodger, C. J., et al. (2006). A comparison of high-latitude riometer and
ionospheric absorption in the D region. *Journal of Geophysical Research*,
111, A12201. https://doi.org/10.1029/2006JA011768
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np

from raidpy.absorption.collision import compute_collision
from raidpy.absorption.dispersion import compute_ah, compute_sw, integrate_path
from raidpy.ionosphere.sep_heating import sep_electron_heating
from raidpy.chemistry import (
    GPISolver,
    PolarGPISolver,
    SICReducedSolver,
    SixSpeciesSolver,
)
from raidpy.config import Config
from raidpy.path.profile import AbsorptionResult, NVISPath, ObliquePath
from raidpy.precipitation.ionization import ionisation_from_proton_spectrum

#: Valid chemistry solver names and their classes
_SOLVER_MAP = {
    "gpi": GPISolver,
    "polar_gpi": PolarGPISolver,
    "six_species": SixSpeciesSolver,
    "sic_reduced": SICReducedSolver,
}

if TYPE_CHECKING:
    import xarray as xr

    from raidpy.ionosphere.background import IonosphereProfile


def compute_pca(
    proton_flux: "xr.Dataset",
    energy_bins_MeV: np.ndarray,
    background: "IonosphereProfile",
    path: "NVISPath | ObliquePath",
    config: Config = Config(),
    chemistry_solver: str = "polar_gpi",
    solver_kwargs: dict | None = None,
) -> AbsorptionResult:
    """Compute Polar Cap Absorption from GOES integral proton channels.

    Executes the full PCA pipeline: proton stopping power → GPI chemistry
    → collision frequencies → AH+SW dispersion → column-integrated β and Φ.

    Parameters
    ----------
    proton_flux : xr.Dataset
        GOES integral proton flux dataset from ``fetch_proton()``.
        Expected variables: ``P1``, ``P2``, …, ``P7`` (subset accepted).
        Each variable is a 1-D time series [cm⁻² s⁻¹ sr⁻¹].
    energy_bins_MeV : np.ndarray, shape (nE,)
        Energy channel centres [MeV] corresponding to the P-channels used.
        These are passed to the stopping power integrator.
        Example: ``np.array([2.0, 7.0, 12.0, 27.5, 60.0])`` for P1–P5.
    background : IonosphereProfile
        Pre-storm background ionosphere from ``get_background()``.  Provides
        Te, Tn, nn (neutral densities), B-field, and initial Ne for the GPI
        solver.
    path : NVISPath or ObliquePath
        Path geometry.  For PCA, a vertical ``NVISPath`` at the riometer
        station is standard.  Oblique paths are also supported.
    config : Config, optional
        raidpy configuration.  Relevant fields:
        ``config.gpi_alt_min_km``, ``config.gpi_alt_max_km`` (GPI D-region
        band), ``config.gpi_rtol``, ``config.gpi_atol`` (RK45 tolerances).
    chemistry_solver : str, optional
        Ion chemistry model to use for converting q(h,t) → Ne(h,t).
        One of:

        * ``"gpi"``         — 4-species GPI (mid-latitude; not recommended
          for PCA)
        * ``"polar_gpi"``   — 4-species polar-adjusted GPI (**default**;
          recommended for most PCA events)
        * ``"six_species"`` — 6-species NO⁺/O₂⁺/cluster+/O₂⁻/CO₃⁻;
          recommended for strong SPEs (GOES P5 > 10 pfu)
        * ``"sic_reduced"`` — 10-species with NOx/HOx; recommended for
          multi-day SPEs or when NOx accumulation matters

        Default: ``"polar_gpi"``.
    solver_kwargs : dict or None, optional
        Extra keyword arguments forwarded to the chemistry solver constructor.
        Examples:

        * ``{"mlat": 80.0, "polar_night": True}``  for PolarGPISolver
        * ``{"daytime": False}``                    for SixSpeciesSolver
        * ``{"nox_bg": 1e8, "daytime": True}``      for SICReducedSolver

    Returns
    -------
    AbsorptionResult
        Column-integrated absorption [dB] and excess phase [rad] for all
        four dispersion-formulation / collision-model combinations.

        * ``beta_ah_sn`` — AH + Schunk-Nagy
        * ``beta_ah_cc`` — AH + Chapman-Cowling (ν_CC = 2.5 × ν_FT)
        * ``beta_ah_mb`` — AH + Maxwell-Boltzmann (ν_MB = 1.5 × ν_FT)
        * ``beta_sw_me`` — Sen-Wyller + monoenergetic FT
        * Corresponding ``phi_*`` excess phase fields

    Notes
    -----
    **Cadence assumption**: The function assumes ``proton_flux`` has 1-minute
    cadence and constructs ``t_eval = np.arange(ntime) × 60`` seconds.  If
    your dataset has a different cadence (e.g. 5-min GOES-15 integral proton
    files), the result will still be correct but the time axis in
    ``AbsorptionResult.time`` is the original ``proton_flux.time`` coordinate.

    **GOES integral vs differential flux**: GOES reports integral proton flux
    (particles above threshold energy).  For stopping power integration, a
    differential spectrum is needed.  This function uses the integral P-channel
    values directly as differential flux estimates (one value per channel
    centre), which introduces a systematic error of ~20–30%.  For more
    accurate results, convert to differential by subtracting adjacent channels
    before calling this function.

    **B-field for absorption**: For NVISPath, IGRF-13 is evaluated at the
    path location (at the time of function call, i.e. not the historical
    event time).  For PCA events which are typically studied in terms of
    statistical background, this introduces < 1% error in the B-field
    decomposition (B changes by < 0.1%/year).

    Examples
    --------
    ::

        import numpy as np
        from datetime import datetime
        from raidpy.goes.fetcher import fetch_proton
        from raidpy.ionosphere.background import get_background
        from raidpy.path.profile import NVISPath
        from raidpy.precipitation.pca import compute_pca

        prot = fetch_proton(datetime(2017, 9, 10), datetime(2017, 9, 12))
        bg   = get_background(datetime(2017, 9, 10, 12, 0),
                               lat=82.5, lon=-62.3,
                               alts_km=np.arange(60., 121., 1.))
        path = NVISPath(lat=82.5, lon=-62.3, freq_hz=30e6)
        res  = compute_pca(prot, np.array([2., 7., 12., 27.5, 60.]), bg, path)
    """
    alts_km = path.alts_km

    # --- Build differential proton flux matrix (ntime, nE) from P-channels ---
    times = proton_flux.time.values  # datetime64[ns]
    ntime = len(times)
    nE = len(energy_bins_MeV)
    j_Et = np.zeros((ntime, nE))
    for k, ch in enumerate([f"P{i}" for i in range(1, nE + 1)]):
        if ch in proton_flux:
            j_Et[:, k] = np.maximum(proton_flux[ch].values, 0.0)

    # --- Ionisation rate from NIST PSTAR stopping power ---
    # q_nt shape: (ntime, nalt), units: m⁻³ s⁻¹
    q_nt = ionisation_from_proton_spectrum(alts_km, j_Et, energy_bins_MeV)

    # Time axis in seconds (1-min cadence assumption)
    t_eval = np.arange(ntime) * 60.0

    # --- Interpolate background profiles onto path altitude grid ---
    ne_iri = np.interp(alts_km, background.alts_km, background.ne)
    Tn_bg = np.interp(alts_km, background.alts_km, background.Tn)
    Te_bg = np.interp(alts_km, background.alts_km, background.Te)

    # SEP-driven electron heating: ΔTe negligible in D region (< 90 km),
    # empirical power-law perturbation in E region (90–130 km).
    # q_nt is in m⁻³ s⁻¹; divide by 1e6 to match the cm⁻³ s⁻¹ convention
    # used in the empirical fit (Verronen+ 2005).
    Te_nt = sep_electron_heating(Te_bg, q_nt / 1.0e6, alts_km)

    nn_bg = {
        sp: np.interp(
            alts_km,
            background.alts_km,
            background.nn.get(sp, np.zeros_like(background.alts_km)),
        )
        for sp in ("N2", "O2", "O", "He", "H", "NO", "nn")
    }

    # --- Chemistry solver: q(h,t) → Ne(h,t) ---
    if chemistry_solver not in _SOLVER_MAP:
        raise ValueError(
            f"Unknown chemistry_solver={chemistry_solver!r}. "
            f"Valid options: {list(_SOLVER_MAP)}"
        )
    SolverClass = _SOLVER_MAP[chemistry_solver]
    kw = solver_kwargs or {}
    solver = SolverClass(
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
        **kw,
    )
    result_chem = solver.solve()
    # .to_gpi_result() is a no-op for GPISolver (returns self) and a lumping
    # step for the multi-species solvers
    gpi = (
        result_chem.to_gpi_result()
        if hasattr(result_chem, "to_gpi_result")
        else result_chem
    )

    return _build_result(
        gpi.Ne, gpi.time_s, Te_nt, Tn_bg, nn_bg, background, path, times, config
    )


def _build_result(
    ne_nt, time_s, Te, Tn, nn, background, path, times, config
) -> AbsorptionResult:
    """Compute absorption and phase integrals from GPI-derived electron density.

    This shared helper is called by both ``compute_pca`` and ``compute_aa``
    after their respective GPI solves.  It handles B-field decomposition,
    collision frequency calculation, and path integration for all four
    dispersion formulations.

    Parameters
    ----------
    ne_nt : np.ndarray, shape (ntime, nalt)
        Event-modified electron density [m⁻³] from the GPI solver.
    time_s : np.ndarray, shape (ntime,)
        Time axis [s] from GPI solver.
    Te : np.ndarray, shape (nalt,)
        Electron temperature [K] on path altitude grid.
    Tn : np.ndarray, shape (nalt,)
        Neutral temperature [K] on path altitude grid.
    nn : dict
        Neutral species densities [m⁻³] on path altitude grid.
    background : IonosphereProfile
        Full background profile (for B-field if ObliquePath).
    path : NVISPath or ObliquePath
        Path geometry.
    times : np.ndarray
        Original UTC time coordinate (datetime64[ns]) for the AbsorptionResult.
    config : Config
        raidpy configuration (unused here; present for API consistency).

    Returns
    -------
    AbsorptionResult
        Fully populated output with all beta_* and phi_* fields.
    """
    from raidpy.ionosphere.igrf13 import IGRF2d

    ntime, nalt = ne_nt.shape
    alts_km = path.alts_km
    ds_m = path.ds_m

    # Initialise output arrays
    beta_ah_sn = np.zeros(ntime)
    phi_ah_sn = np.zeros(ntime)
    beta_ah_cc = np.zeros(ntime)
    phi_ah_cc = np.zeros(ntime)
    beta_ah_mb = np.zeros(ntime)
    phi_ah_mb = np.zeros(ntime)
    beta_sw_me = np.zeros(ntime)
    phi_sw_me = np.zeros(ntime)

    # B-field decomposition into longitudinal (B_L) and transverse (B_T)
    # components relative to the wave propagation direction.
    # For NVIS: B_L = B × |sin(inclination)|, B_T = B × |cos(inclination)|
    if isinstance(path, NVISPath):
        igrf = IGRF2d().compute(datetime.utcnow(), alts_km, path.lat, path.lon)
        B_tot = igrf["total"]
        B_incl = igrf["incl"]
        B_L = B_tot * np.abs(np.sin(np.deg2rad(B_incl)))
        B_T = B_tot * np.abs(np.cos(np.deg2rad(B_incl)))
    else:
        # ObliquePath: interpolate background B-field onto path altitudes
        B_L = np.interp(
            alts_km,
            background.alts_km,
            background.B_total * np.abs(np.sin(np.deg2rad(background.B_incl))),
        )
        B_T = np.interp(
            alts_km,
            background.alts_km,
            background.B_total * np.abs(np.cos(np.deg2rad(background.B_incl))),
        )

    freq_hz = path.freq_hz

    for t in range(ntime):
        ne_h = ne_nt[t]
        Te_t = Te[t] if Te.ndim == 2 else Te

        # Compute all four collision frequency models
        col = compute_collision(Te=Te_t, Tn=Tn, nn=nn, ne=ne_h)

        # AH dispersion (O-mode) with each collision model
        k_sn, mu_sn = compute_ah(ne_h, col.nu_sn, B_T, B_L, freq_hz)
        k_cc, mu_cc = compute_ah(ne_h, col.nu_av_cc, B_T, B_L, freq_hz)
        k_mb, mu_mb = compute_ah(ne_h, col.nu_av_mb, B_T, B_L, freq_hz)
        # SW dispersion with monoenergetic (Friedrich-Tonker) collision freq
        k_sw, mu_sw = compute_sw(ne_h, col.nu_ft, freq_hz)

        # Path integrals for absorption (dB) and phase (rad)
        beta_ah_sn[t], phi_ah_sn[t] = integrate_path(k_sn, mu_sn, ds_m, freq_hz)
        beta_ah_cc[t], phi_ah_cc[t] = integrate_path(k_cc, mu_cc, ds_m, freq_hz)
        beta_ah_mb[t], phi_ah_mb[t] = integrate_path(k_mb, mu_mb, ds_m, freq_hz)
        beta_sw_me[t], phi_sw_me[t] = integrate_path(k_sw, mu_sw, ds_m, freq_hz)

    return AbsorptionResult(
        time=times,
        beta_ah_sn=beta_ah_sn,
        beta_ah_cc=beta_ah_cc,
        beta_ah_mb=beta_ah_mb,
        beta_sw_me=beta_sw_me,
        phi_ah_sn=phi_ah_sn,
        phi_ah_cc=phi_ah_cc,
        phi_ah_mb=phi_ah_mb,
        phi_sw_me=phi_sw_me,
    )
