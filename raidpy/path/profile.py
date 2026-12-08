"""profile.py — Path geometry dataclasses and unified AbsorptionResult output.

This module defines the three core data structures that flow through the
entire raidpy pipeline:

``NVISPath``
    Vertical (normal-incidence) path for a riometer or ionosonde at a fixed
    geographic location.  The altitude grid and constant 1 km path-length
    element are determined automatically from the configuration.

``ObliquePath``
    Oblique ray path for arbitrary HF link geometries.  The user supplies
    the ray waypoints (lat, lon, alt_km) and the event-modified ionospheric
    state (ne, Te, Tn, nn) already interpolated onto those waypoints.
    raidpy evaluates IGRF internally at each waypoint and then integrates
    the dispersion relation along the provided arc-length elements.

``AbsorptionResult``
    Unified output container returned by ``compute_swf``, ``compute_pca``,
    and ``compute_aa``.  Holds column-integrated absorption β [dB] and
    excess phase φ [rad] for all four dispersion formulations, plus optional
    xarray diagnostic profiles.

Design notes
------------
* Both path classes expose the same ``alts_km`` and ``ds_m`` properties so
  the dispersion and path-integral code is **path-type agnostic**.
* ``ObliquePath`` stores the full ray state (ne, Te, Tn, nn) because an
  oblique ray samples many geographic cells and cannot use a single
  point-based IRI/MSIS call.
* ``AbsorptionResult`` uses plain NumPy arrays (not xarray) for the
  time-series scalars to keep serialisation simple; the optional
  ``*_profile`` fields use xarray for labelled multi-dimensional output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # xarray is only imported at runtime when profiles are actually created
    import xarray as xr


# ---------------------------------------------------------------------------
# NVISPath
# ---------------------------------------------------------------------------


@dataclass
class NVISPath:
    """Vertical (normal-incidence) propagation path for a riometer or ionosonde.

    For a NVIS geometry the HF wave travels straight up and straight back
    down through the ionosphere.  The path integral reduces to a simple
    altitude integral from ``alts_km[0]`` to ``alts_km[-1]`` with a
    constant path-length element ``ds = 1 km``.

    Attributes
    ----------
    lat : float
        Geographic latitude of the station / path mid-point, degrees north.
    lon : float
        Geographic longitude of the station, degrees east.
        Ottawa: lon = −75.5° (or equivalently 284.5°).
    freq_hz : float
        HF operating frequency in Hz.  Default: 30 MHz (standard riometer).
        Must match the frequency used for any observational data comparison.
    alts_km : np.ndarray
        Altitude integration grid in kilometres.  Default: 60–120 km at
        1 km resolution (61 points).  The default spans the entire D-region
        and lower E-region where EUV/X-ray absorption peaks.

    Properties
    ----------
    ds_m : np.ndarray
        Path-length element at each altitude step in metres.
        For NVIS this is a constant array of 1000 m (1 km).

    Examples
    --------
    Standard riometer path at Ottawa, 30 MHz::

        path = NVISPath(lat=45.4, lon=-75.5, freq_hz=30e6)

    Custom frequency and altitude grid::

        import numpy as np
        path = NVISPath(lat=67.4, lon=26.6, freq_hz=10e6,
                        alts_km=np.arange(55., 115., 0.5))
    """

    lat: float  # geographic latitude, degrees north
    lon: float  # geographic longitude, degrees east
    freq_hz: float = 30.0e6  # operating frequency, Hz (default 30 MHz)
    alts_km: np.ndarray = field(default_factory=lambda: np.arange(60.0, 121.0, 1.0))

    @property
    def ds_m(self) -> np.ndarray:
        """Path-length element ds at each altitude step, metres.

        For NVIS the ray is vertical so ds equals the altitude step (1 km).
        Returns a constant array of 1000 m, same shape as ``alts_km``.
        """
        # 1 km = 1000 m; constant for uniform vertical sampling
        return np.full(len(self.alts_km), 1000.0)


# ---------------------------------------------------------------------------
# ObliquePath
# ---------------------------------------------------------------------------


@dataclass
class ObliquePath:
    """Oblique ray path with user-supplied geometry and event-modified densities.

    This class represents an arbitrary HF ray traced through the ionosphere
    at an oblique angle.  The user (or an external ray-tracer) supplies:

    1. The **ray geometry**: (lat, lon, alt_km) at each waypoint.
    2. The **arc-length elements**: ds_m at each sample.
    3. The **event-modified ionospheric state** along the ray: ne, Te, Tn, nn.

    raidpy then:
    * Evaluates IGRF-13 at each waypoint to get the local B-field (needed
      for the Appleton-Hartree dispersion relation).
    * Integrates κ(h) and μ(h) along ds_m to obtain β and φ.

    Attributes
    ----------
    waypoints : np.ndarray, shape (N, 3)
        Ray sample points; each row is ``[lat_deg, lon_deg, alt_km]``.
        ``N`` is the number of samples along the ray.
    ds_m : np.ndarray, shape (N,)
        Arc-length element at each sample in metres.  For a straight oblique
        ray at elevation angle ε above the horizontal::

            ds_m[i] = dh_km[i] × 1000 / sin(ε)

        where ``dh_km[i]`` is the altitude step at sample ``i``.
        For a curved ray from a ray-tracer, supply the actual arc-length
        increments along the curved path.
    ne : np.ndarray, shape (N,)
        Event-modified electron density along the ray in m⁻³.  This should
        already account for the solar-flare or precipitation enhancement;
        raidpy does **not** run the GPI solver for oblique paths (the user
        provides the density).
    Te : np.ndarray, shape (N,)
        Electron temperature along the ray in K.
    Tn : np.ndarray, shape (N,)
        Neutral temperature along the ray in K.
    nn : dict
        Neutral species number densities along the ray in m⁻³.
        Required keys: ``"N2"``, ``"O2"``, ``"O"``, ``"He"``, ``"H"``,
        ``"NO"``, ``"nn"`` (total).  Each value is an array of shape (N,).
    freq_hz : float
        HF operating frequency in Hz (same for all waypoints).

    Properties
    ----------
    lats : np.ndarray, shape (N,)
        Geographic latitudes of all waypoints, degrees north.
    lons : np.ndarray, shape (N,)
        Geographic longitudes of all waypoints, degrees east.
    alts_km : np.ndarray, shape (N,)
        Altitudes of all waypoints, km.

    Notes
    -----
    The oblique path must be consistent: ``waypoints``, ``ds_m``, ``ne``,
    ``Te``, ``Tn``, and all ``nn`` arrays must have the same length N.

    A simple test of path correctness: for a straight oblique ray at
    elevation angle ε, the total path length through a column of thickness
    ΔH should be ΔH / sin(ε).  At ε = 45°, this is √2 ≈ 1.414 times the
    vertical NVIS column, giving a similarly scaled absorption.

    Examples
    --------
    Build a 45°-elevation oblique path through a 60–120 km column::

        import numpy as np
        from raidpy.path.profile import ObliquePath

        alt_grid = np.arange(60., 121., 1.)   # km
        elev_deg = 45.0
        # horizontal distance per 1 km altitude step
        dx_km    = 1.0 / np.tan(np.deg2rad(elev_deg))
        # arc-length element = sqrt(dh² + dx²) × 1000 m
        ds_m     = np.full(len(alt_grid), 1000.0 / np.sin(np.deg2rad(elev_deg)))

        # lats/lons drift along the oblique ray
        lats = 45.4 + np.cumsum(np.full(len(alt_grid), dx_km / 111.0))
        lons = np.full(len(alt_grid), -75.5)

        path = ObliquePath(
            waypoints=np.column_stack([lats, lons, alt_grid]),
            ds_m=ds_m,
            ne=ne_event,   # user-supplied event-modified profile
            Te=Te_bg,
            Tn=Tn_bg,
            nn=nn_bg,
            freq_hz=30e6,
        )
    """

    waypoints: np.ndarray  # (N, 3) — [lat_deg, lon_deg, alt_km] per sample
    ds_m: np.ndarray  # (N,)   — arc-length element, m
    ne: np.ndarray  # (N,)   — electron density, m⁻³
    Te: np.ndarray  # (N,)   — electron temperature, K
    Tn: np.ndarray  # (N,)   — neutral temperature, K
    nn: dict  # {species: (N,) m⁻³}
    freq_hz: float = 30.0e6

    @property
    def lats(self) -> np.ndarray:
        """Geographic latitudes of all waypoints (degrees north)."""
        return self.waypoints[:, 0]

    @property
    def lons(self) -> np.ndarray:
        """Geographic longitudes of all waypoints (degrees east)."""
        return self.waypoints[:, 1]

    @property
    def alts_km(self) -> np.ndarray:
        """Altitudes of all waypoints (km)."""
        return self.waypoints[:, 2]


# ---------------------------------------------------------------------------
# AbsorptionResult
# ---------------------------------------------------------------------------


@dataclass
class AbsorptionResult:
    """Unified output container for all raidpy compute functions.

    Returned by ``compute_swf()``, ``compute_pca()``, and ``compute_aa()``.
    Contains column-integrated absorption and excess phase for all four
    dispersion-formulation / collision-model combinations.

    Naming convention
    -----------------
    ``beta_<dispersion>_<collision>``
        Column-integrated HF absorption, dB.
    ``phi_<dispersion>_<collision>``
        Column-integrated excess phase relative to free space, rad.

    Where:

    * ``ah``  — Appleton-Hartree (cold plasma, O-mode)
    * ``sw``  — Sen-Wyller (generalised AH with energy-averaged collisions)
    * ``sn``  — Schunk-Nagy collision frequency (electron-neutral + e-ion)
    * ``cc``  — Chapman-Cowling: ν_CC = 2.5 × ν_FT
    * ``mb``  — Maxwell-Boltzmann: ν_MB = 1.5 × ν_FT
    * ``me``  — Monoenergetic (Friedrich-Tonker ν_FT used as-is in SW)

    Attributes
    ----------
    time : np.ndarray
        UTC timestamps as ``datetime64[ns]``, shape (ntime,).

    beta_ah_sn, beta_ah_cc, beta_ah_mb, beta_sw_me : np.ndarray
        Column-integrated absorption [dB], each shape (ntime,).
        Positive values indicate attenuation; 0 dB = no absorption.

    phi_ah_sn, phi_ah_cc, phi_ah_mb, phi_sw_me : np.ndarray
        Column-integrated excess phase [rad], each shape (ntime,).
        Negative values indicate phase advance (Re(n) < 1 in D-region);
        positive values indicate phase retardation.

        Physical meaning::

            Φ = (ω/c) ∫ [Re(n) − 1] ds

        For O-mode propagation in the D-region, Re(n) < 1 during flares
        (slightly under-dense plasma), producing a small negative Φ.
        The total TEC contribution from the F-region is much larger and
        positive, but is not included here (only the D-region path is
        integrated).

    beta_profile : xr.DataArray or None
        Height/waypoint absorption profile, dims (time, alt|waypoint),
        units dB/km.  Set to *None* unless the caller explicitly requests
        profiles (to keep memory usage low in batch mode).

    phi_profile : xr.DataArray or None
        Height/waypoint excess phase rate profile, dims (time, alt|waypoint),
        units rad/km.

    ne_profile : xr.DataArray or None
        Electron density profile used in the calculation,
        dims (time, alt|waypoint), units m⁻³.  Useful for diagnosing GPI
        solver behaviour or validating against incoherent scatter radar.

    Notes
    -----
    **Absorption sign convention**: positive β means the wave is attenuated
    (power decreases along the path).  The physical relation is::

        P_out / P_in = 10^{−β/10}

    **Phase sign convention**: negative φ means phase advance (the wave
    arrives earlier than in free space).  In the D-region this occurs because
    the plasma reduces Re(n) below 1.

    Examples
    --------
    ::

        result = raidpy.compute_swf(date, path)

        # Time of peak absorption
        t_peak = result.time[result.beta_ah_sn.argmax()]

        # Skill score against DRAP2
        from raidpy.validate.scores import skill_score, drap2_baseline
        A_drap = drap2_baseline(chi_deg, F_sxr)
        sf = skill_score(obs, result.beta_ah_cc, A_drap)
    """

    # --- Time axis ---
    time: np.ndarray  # datetime64[ns], shape (ntime,)

    # --- Column absorption [dB] ---
    beta_ah_sn: np.ndarray  # AH + Schunk-Nagy
    beta_ah_cc: np.ndarray  # AH + Chapman-Cowling
    beta_ah_mb: np.ndarray  # AH + Maxwell-Boltzmann
    beta_sw_me: np.ndarray  # Sen-Wyller + monoenergetic

    # --- Column excess phase [rad] ---
    phi_ah_sn: np.ndarray  # Φ = (ω/c) ∫ [Re(n)−1] ds, AH+SN
    phi_ah_cc: np.ndarray  # AH + CC
    phi_ah_mb: np.ndarray  # AH + MB
    phi_sw_me: np.ndarray  # SW + ME

    # --- Optional diagnostic profiles (set None by default to save memory) ---
    beta_profile: "xr.DataArray | None" = None
    phi_profile: "xr.DataArray | None" = None
    ne_profile: "xr.DataArray | None" = None
