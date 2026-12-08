"""background.py — Unified background ionosphere profile (IRI-2020 + MSIS-2.0 + IGRF-13).

This module provides the ``IonosphereProfile`` dataclass and the
``get_background()`` factory function that assembles a complete ionospheric
state by calling the three standard empirical models:

+----------+---------------------+------------------------------------------+
| Model    | Python interface    | Quantities provided                      |
+==========+=====================+==========================================+
| IRI-2020 | ``pyiri``           | Ne, Te, Ti, Tn, ion fractions            |
+----------+---------------------+------------------------------------------+
| MSIS-2.0 | ``pymsis``          | Neutral densities (N₂,O₂,O,He,H,Ar,NO), Tn |
+----------+---------------------+------------------------------------------+
| IGRF-13  | ``igrf``            | B_N, B_E, B_D, |B|, inclination         |
+----------+---------------------+------------------------------------------+

Override mechanism
------------------
Any of ``ne``, ``Te``, or ``nn`` can be replaced at call time using the
keyword arguments ``ne_override``, ``Te_override``, ``nn_override``.  This is
the standard hook for:

* Injecting assimilated or observed electron density into the SWF pipeline.
* Supplying a different thermal structure from a physics-based model.
* Unit-testing sub-modules with controlled inputs.

The override values must already be on the same altitude grid as ``alts_km``.

Usage
-----
::

    from datetime import datetime
    import numpy as np
    from raidpy.ionosphere.background import get_background

    bg = get_background(
        datetime(2015, 3, 11, 16, 22),
        lat=45.4, lon=-75.5,
        alts_km=np.arange(60., 121., 1.),
    )
    print(bg.ne.max())   # peak electron density, m⁻³
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from raidpy.config import Config
from raidpy.ionosphere.igrf13 import IGRF2d
from raidpy.ionosphere.iri import IRI2d
from raidpy.ionosphere.msise import MSISE2d


@dataclass
class IonosphereProfile:
    """Complete, self-consistent ionospheric state on a 1-D altitude grid.

    This is the primary data container that flows between sub-modules in
    the SWF / PCA / AA pipelines.  All arrays must share the same altitude
    axis ``alts_km``.

    Attributes
    ----------
    alts_km : np.ndarray
        Altitude grid in kilometres, shape (N,).  Must be monotonically
        increasing.  Typically either the full 10–500 km IRI grid or the
        60–120 km D-region grid, depending on the calling context.
    lat : float
        Geographic latitude in degrees north.
    lon : float
        Geographic longitude in degrees east.
    ne : np.ndarray
        Electron number density [m⁻³], shape (N,).  Sourced from IRI-2020
        unless overridden.  Negative fill values are clamped to 0.
    Te : np.ndarray
        Electron temperature [K], shape (N,).  Used by the Schunk-Nagy
        electron-neutral and electron-ion collision frequency formulas.
    Ti : np.ndarray
        Ion temperature [K], shape (N,).  Stored for completeness; not
        currently used in absorption calculations.
    Tn : np.ndarray
        Neutral temperature [K], shape (N,).  From MSIS-2.0.  Used in the
        pressure scale height H_s = k_B Tn / (m_s g) and in the
        Friedrich-Tonker collision frequency ν_FT ∝ nn · Tn.
    nn : dict
        Neutral species number densities [m⁻³], each value an array of
        shape (N,).  Keys: ``"N2"``, ``"O2"``, ``"O"``, ``"He"``, ``"H"``,
        ``"Ar"``, ``"N"``, ``"NO"``, ``"nn"`` (total).
    B_north : np.ndarray
        Northward magnetic field component [T], shape (N,).  From IGRF-13.
    B_east : np.ndarray
        Eastward magnetic field component [T], shape (N,).
    B_down : np.ndarray
        Downward magnetic field component [T], shape (N,).
        Positive = into the ground (convention used by IGRF).
    B_total : np.ndarray
        Total magnetic field magnitude |**B**| [T], shape (N,).
    B_incl : np.ndarray
        Magnetic inclination (dip angle) [degrees], shape (N,).
        Positive = downward; ≈ +70° at Ottawa, ≈ 0° at the magnetic equator.

    Notes
    -----
    The B-field arrays are used only for the Appleton-Hartree dispersion
    relation.  For NVIS paths the longitudinal component is::

        B_L = B_total × |sin(B_incl)|

    and the transverse component is::

        B_T = B_total × |cos(B_incl)|

    These are computed in ``swf.py`` / ``pca.py`` rather than stored here,
    because the decomposition depends on the ray direction which varies
    between NVIS and oblique geometries.
    """

    # --- Core grid and location ---
    alts_km: np.ndarray
    lat: float
    lon: float

    # --- IRI-2020 outputs ---
    ne: np.ndarray  # electron density, m⁻³
    Te: np.ndarray  # electron temperature, K
    Ti: np.ndarray  # ion temperature, K
    Tn: np.ndarray  # neutral temperature, K  (from IRI; MSIS Tn preferred in nn)

    # --- MSIS-2.0 neutral species ---
    nn: dict = field(default_factory=dict)
    """Dict mapping species name → np.ndarray of number density (m⁻³).
    Keys: N2, O2, O, He, H, Ar, N, NO, nn (total)."""

    # --- IGRF-13 geomagnetic field ---
    B_north: np.ndarray = field(default_factory=lambda: np.array([]))
    B_east: np.ndarray = field(default_factory=lambda: np.array([]))
    B_down: np.ndarray = field(default_factory=lambda: np.array([]))
    B_total: np.ndarray = field(default_factory=lambda: np.array([]))
    B_incl: np.ndarray = field(default_factory=lambda: np.array([]))


def get_background(
    date: datetime,
    lat: float,
    lon: float,
    alts_km: np.ndarray | None = None,
    *,
    f107: float = 150.0,
    Te_override: np.ndarray | None = None,
    ne_override: np.ndarray | None = None,
    nn_override: dict | None = None,
    config: Config = Config(),
) -> IonosphereProfile:
    """Assemble a background ``IonosphereProfile`` from IRI-2020, MSIS-2.0, IGRF-13.

    This is the standard entry point for obtaining the pre-storm / background
    ionospheric state.  The three empirical models are called sequentially and
    their outputs are assembled into a single dataclass.

    Parameters
    ----------
    date : datetime
        UTC date and time of the background evaluation.  For a solar-flare
        event, this is typically the onset time (or the pre-flare epoch if
        the caller wants a truly unperturbed background).
    lat : float
        Geographic latitude in degrees north (−90 to +90).
    lon : float
        Geographic longitude in degrees east (−180 to +360).
    alts_km : np.ndarray or None, optional
        Altitude grid in kilometres.  If *None*, ``config.alt_full_km``
        (10–500 km) is used.  For D-region-only calculations it is more
        efficient to pass ``config.alt_d_km`` (60–120 km).
    f107 : float, optional
        Daily F10.7 solar flux index [sfu] passed to IRI.  Default 150
        (moderate solar activity).  Use the observed value for the event date
        for best IRI accuracy.
    Te_override : np.ndarray or None, optional
        Replace IRI electron temperature with this array (same shape as
        ``alts_km``).  Useful for injecting temperatures from a data
        assimilation run or a physics-based model.
    ne_override : np.ndarray or None, optional
        Replace IRI electron density with this array.  The GPI solver uses
        this as the initial condition, so it affects the entire flare
        response.
    nn_override : dict or None, optional
        Replace MSIS neutral densities with this dictionary.  Must contain
        at minimum the keys ``"N2"``, ``"O2"``, ``"O"``, ``"nn"``; all
        values must be 1-D arrays of length ``len(alts_km)``.
    config : Config, optional
        Package configuration (used for ``alt_full_km`` fallback).

    Returns
    -------
    IonosphereProfile
        Fully populated dataclass with all fields described above.

    Notes
    -----
    **Model call order**: IRI → MSIS → IGRF.  IGRF adds negligible overhead
    (< 50 ms for a 60-element grid) but is always evaluated; it cannot be
    overridden because the magnetic field is always needed for dispersion.

    **Neutral temperature priority**: raidpy uses ``Tn`` from MSIS (via
    ``nn_bg["Tn"]`` in downstream code), not the IRI ``Tn``.  The MSIS
    neutral temperature is more accurate in the D-region because IRI focuses
    on the ionised plasma.  Both are stored in the profile for reference.

    Examples
    --------
    ::

        from datetime import datetime
        import numpy as np
        from raidpy.ionosphere.background import get_background
        from raidpy.config import Config

        cfg = Config()
        bg  = get_background(
            datetime(2015, 3, 11, 16, 0),
            lat=45.4,
            lon=-75.5,
            alts_km=cfg.alt_d_km,
        )

        # Inject a doubled electron density (e.g. from GNSS tomography)
        ne_obs = bg.ne * 2.0
        bg2 = get_background(
            datetime(2015, 3, 11, 16, 0),
            lat=45.4, lon=-75.5,
            ne_override=ne_obs,
        )
    """
    if alts_km is None:
        alts_km = config.alt_full_km

    # --- Call the three empirical models ---
    iri_model = IRI2d(f107=f107)
    iri_data = iri_model.compute(date, alts_km, lat, lon)
    msis_data = MSISE2d().compute(date, alts_km, lat, lon)
    igrf_data = IGRF2d().compute(date, alts_km, lat, lon)

    # --- Apply overrides (ne, Te, nn) ---
    ne = ne_override if ne_override is not None else iri_data["edens"]
    Te = Te_override if Te_override is not None else iri_data["etemp"]
    Tn = msis_data["Tn"]  # always use MSIS neutral temperature
    Ti = iri_data["itemp"]
    if getattr(iri_model, "temperatures_are_fallback", False):
        # IRI temperatures unavailable (a RuntimeWarning was already issued):
        # use MSIS Tn, the physical D/E-region Te ~ Ti ~ Tn state.
        if Te_override is None:
            Te = Tn.copy()
        Ti = Tn.copy()

    nn = (
        nn_override
        if nn_override is not None
        else {
            sp: msis_data[sp]
            for sp in ("N2", "O2", "O", "He", "H", "Ar", "N", "NO", "nn")
        }
    )

    return IonosphereProfile(
        alts_km=alts_km,
        lat=lat,
        lon=lon,
        ne=ne,
        Te=Te,
        Ti=Ti,
        Tn=Tn,
        nn=nn,
        B_north=igrf_data["north"],
        B_east=igrf_data["east"],
        B_down=igrf_data["down"],
        B_total=igrf_data["total"],
        B_incl=igrf_data["incl"],
    )
