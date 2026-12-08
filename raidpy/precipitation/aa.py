"""aa.py — Auroral Absorption (AA) from energetic electron precipitation.

Computes HF radio absorption caused by energetic electrons precipitating
from the radiation belts and magnetospheric boundary layers into the auroral
D-region and E-region ionosphere.

Physics
-------
During geomagnetic storms and substorms, electrons with energies of 1–300 keV
are scattered into the atmospheric loss cone and precipitate along auroral
field lines (typically magnetic latitudes 65°–75°).  In the upper D-region
and lower E-region (70–120 km), these electrons ionise air molecules:

    1. Electron flux j(E, t) from POES/MetOp/OVATION → ESTAR stopping power
       → ionisation rate q_e(h, t) [m⁻³ s⁻¹]

    2. q_e(h, t) → GPI D-region chemistry → ne(h, t) [m⁻³]

    3. ne(h, t) → collision frequencies → AH+SW dispersion
       → κ(h) [dB m⁻¹] and μ(h)

    4. Path integral → β [dB] and Φ [rad]

The pipeline is identical to PCA; only the particle species and energy range
differ.  The shared ``_build_result()`` helper from ``pca.py`` is reused.

AA vs PCA differences
----------------------
+--------------------+------------------------------------------+------------------------------+
| Property           | PCA (proton)                             | AA (electron)                |
+====================+==========================================+==============================+
| Particle           | Protons (SEP event)                      | Electrons (storm/substorm)   |
| Energy range       | 1–500 MeV                                | 1–300 keV                    |
| Altitude peak      | 40–70 km                                 | 70–120 km                    |
| Duration           | Hours–days                               | Minutes–hours                |
| Spatial extent     | Polar cap (>60° MLAT)                    | Auroral oval (65–75° MLAT)   |
| Measurement        | GOES P1–P7                               | POES SEM-2, MetOp MEPED      |
+--------------------+------------------------------------------+------------------------------+

Electron energy channels (typical instruments)
------------------------------------------------
POES SEM-2 / MetOp MEPED:
    E1: > 30 keV (integral), E2: > 100 keV, E3: > 300 keV

OVATION-Prime model:
    Differential flux on 0.1–20 keV energy grid

Auroral Electrojet (AE) proxy:
    AE index > 500 nT typically indicates significant AA (> 1 dB at 30 MHz).

Usage
-----
::

    import numpy as np
    from datetime import datetime
    import xarray as xr
    from raidpy.ionosphere.background import get_background
    from raidpy.path.profile import NVISPath
    from raidpy.precipitation.aa import compute_aa

    # Synthetic electron flux dataset (e.g. from OVATION or POES)
    times = np.arange(
        np.datetime64("2015-03-17T06:00"),
        np.datetime64("2015-03-17T12:00"),
        np.timedelta64(1, "m"),
    )
    ntime = len(times)
    E_keV = np.array([30., 100., 300.])   # 3 energy channels
    flux_e = xr.Dataset(
        {
            "E1": ("time", 1e4 * np.ones(ntime)),    # cm⁻² s⁻¹ sr⁻¹ keV⁻¹
            "E2": ("time", 1e3 * np.ones(ntime)),
            "E3": ("time", 1e2 * np.ones(ntime)),
        },
        coords={"time": times},
    )

    bg   = get_background(datetime(2015, 3, 17, 6, 0),
                          lat=67.4, lon=26.6,
                          alts_km=np.arange(60., 121., 1.))
    path = NVISPath(lat=67.4, lon=26.6, freq_hz=30e6)
    res  = compute_aa(flux_e, E_keV, bg, path)
    print(f"Peak AA: {res.beta_ah_cc.max():.2f} dB")

References
----------
Hargreaves, J. K. (1969). Auroral absorption of HF radio waves in the
ionosphere: A review of results from the first decade of riometry.
*Proceedings of the IEEE*, 57(8), 1348–1373.

Nesse Tyssøy, H., et al. (2019). Energetic electron precipitation into the
middle atmosphere — constructing the loss cone fluxes from MEPED POES.
*Journal of Geophysical Research: Space Physics*, 124, 6485–6502.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from raidpy.config import Config
from raidpy.path.profile import AbsorptionResult, NVISPath, ObliquePath
from raidpy.precipitation.ionization import ionisation_from_electron_spectrum
from raidpy.precipitation.pca import _SOLVER_MAP, _build_result

if TYPE_CHECKING:
    import xarray as xr

    from raidpy.ionosphere.background import IonosphereProfile


def compute_aa(
    electron_flux: "xr.Dataset",
    energy_bins_keV: np.ndarray,
    background: "IonosphereProfile",
    path: "NVISPath | ObliquePath",
    config: Config = Config(),
    chemistry_solver: str = "polar_gpi",
    solver_kwargs: dict | None = None,
) -> AbsorptionResult:
    """Compute Auroral Absorption from energetic electron precipitation.

    Executes the full AA pipeline: electron stopping power (NIST ESTAR)
    → GPI D-region chemistry → collision frequencies → AH+SW dispersion
    → column-integrated absorption and phase.

    Parameters
    ----------
    electron_flux : xr.Dataset
        Differential electron flux dataset.  Variables should be named by
        energy channel label (e.g. ``"E1"``, ``"E2"``, etc.) or any
        sequence of 1-D (time,) variables.  Units: cm⁻² s⁻¹ sr⁻¹ keV⁻¹.
        Negative values are clipped to zero.
    energy_bins_keV : np.ndarray, shape (nE,)
        Energy channel centres [keV] corresponding to the dataset variables.
        Must match the order of variables extracted from ``electron_flux``.
        Example: ``np.array([30., 100., 300.])`` for a 3-channel POES dataset.
    background : IonosphereProfile
        Pre-storm background ionosphere from ``get_background()``.  Provides
        Te, Tn, nn (neutral densities), B-field, and initial Ne for the GPI.
    path : NVISPath or ObliquePath
        Propagation path geometry.
    config : Config, optional
        raidpy configuration.  Relevant fields: ``gpi_alt_min_km``,
        ``gpi_alt_max_km``, ``gpi_rtol``, ``gpi_atol``.
    chemistry_solver : str, optional
        Ion chemistry model.  One of ``"gpi"``, ``"polar_gpi"`` (default),
        ``"six_species"``, ``"sic_reduced"``.  For auroral absorption at
        high latitudes, ``"polar_gpi"`` with ``mlat`` and ``polar_night``
        kwargs is the minimum recommended upgrade over plain GPI.
        Use ``"six_species"`` for moderate-to-strong precipitation events,
        and ``"sic_reduced"`` if NOx/HOx feedback is important (e.g. prolonged
        substorm activity over multiple hours).
    solver_kwargs : dict or None, optional
        Extra keyword arguments forwarded to the chemistry solver constructor.
        Examples:

        * ``{"mlat": 68.0, "polar_night": False}``  → PolarGPISolver
        * ``{"daytime": False}``                     → SixSpeciesSolver night
        * ``{"nox_bg": 5e7, "daytime": True}``       → SICReducedSolver

    Returns
    -------
    AbsorptionResult
        Column-integrated absorption [dB] and excess phase [rad] for all
        four formulations (``beta_ah_sn``, ``beta_ah_cc``, ``beta_ah_mb``,
        ``beta_sw_me`` and corresponding ``phi_*`` fields).

    Notes
    -----
    **Variable ordering**: The function extracts all 1-D (time,) variables
    from ``electron_flux`` in the order they appear in ``data_vars`` and
    maps them sequentially to ``energy_bins_keV[0]``, ``energy_bins_keV[1]``,
    etc.  If the dataset has more variables than energy bins, excess variables
    are ignored.

    **E-region contribution**: Auroral electrons (< 300 keV) primarily
    deposit energy in the lower E-region (80–120 km).  The default GPI
    D-region band (60–90 km) may underestimate AA for soft spectra dominated
    by < 30 keV electrons.  Consider extending ``config.gpi_alt_max_km``
    to 120 km for auroral applications.

    **Precipitation isotropy**: The 4π sr conversion in
    ``ionisation_from_electron_spectrum`` assumes isotropic precipitation.
    POES MEPED 0°-telescope data measures the loss cone flux directly;
    90°-telescope data needs a factor of 2π (hemisphere).  Apply the
    appropriate correction before passing to this function.

    **Cadence**: The function assumes 1-min cadence and constructs the GPI
    time axis as ``np.arange(ntime) × 60`` seconds.

    Examples
    --------
    ::

        import numpy as np
        from raidpy.precipitation.aa import compute_aa

        E_keV   = np.array([30., 100., 300.])
        result  = compute_aa(flux_e, E_keV, background, path)
        # Peak absorption at riometer frequency 30 MHz
        print(f"β_peak (AH+CC): {result.beta_ah_cc.max():.2f} dB")
    """
    alts_km = path.alts_km
    times = electron_flux.time.values  # datetime64[ns]
    ntime = len(times)
    nE = len(energy_bins_keV)

    # Extract flux from all 1-D (time,) variables, in dataset order
    data_vars = [
        v for v in electron_flux.data_vars if electron_flux[v].dims == ("time",)
    ]

    j_Et = np.zeros((ntime, nE))
    for k, var in enumerate(data_vars[:nE]):
        j_Et[:, k] = np.maximum(electron_flux[var].values, 0.0)

    # --- Ionisation rate from NIST ESTAR stopping power ---
    q_nt = ionisation_from_electron_spectrum(alts_km, j_Et, energy_bins_keV)

    # Time axis in seconds (1-min cadence)
    t_eval = np.arange(ntime) * 60.0

    # --- Interpolate background profiles onto path altitude grid ---
    ne_iri = np.interp(alts_km, background.alts_km, background.ne)
    Tn_bg = np.interp(alts_km, background.alts_km, background.Tn)
    Te_bg = np.interp(alts_km, background.alts_km, background.Te)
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
    gpi = (
        result_chem.to_gpi_result()
        if hasattr(result_chem, "to_gpi_result")
        else result_chem
    )

    # Reuse the shared absorption-building helper from pca.py
    return _build_result(
        gpi.Ne, gpi.time_s, Te_bg, Tn_bg, nn_bg, background, path, times, config
    )
