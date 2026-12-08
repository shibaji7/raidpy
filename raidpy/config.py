"""config.py — Package-wide configuration dataclass for raidpy.

All physical defaults, altitude grids, solver tolerances, and filesystem paths
are centralised here.  No other module in the package should hard-code a path
or a magic number; they should instead accept a ``Config`` instance (defaulting
to ``Config()``) and read values from it.

Design rationale
----------------
* **Single source of truth** — changing a default in one place propagates
  everywhere without hunting through source files.
* **Override-friendly** — callers can create a custom ``Config`` with a few
  keyword overrides without touching any source code::

      cfg = Config(freq_hz=10e6, gpi_alt_max_km=100.0)

* **Environment-aware cache** — ``RAIDPY_CACHE`` env-var lets CI, cluster jobs,
  or Docker containers redirect the data cache without code changes.

Usage
-----
::

    from raidpy.config import Config

    cfg = Config()                       # all defaults
    cfg2 = Config(freq_hz=10e6)          # 10 MHz riometer
    cfg3 = Config(gpi_rtol=1e-4)         # looser GPI tolerance (faster)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from raidpy.constants import CHEM as _CHEM
from raidpy.constants import MODEL as _MODEL

# ---------------------------------------------------------------------------
# Private factory helpers (dataclass default_factory callables)
# ---------------------------------------------------------------------------


def _default_alt_d() -> np.ndarray:
    """Return the default D-region altitude grid: 60–120 km at 1 km steps.

    The D-region (roughly 60–90 km) is where solar EUV/X-ray absorption
    produces the bulk of HF radio wave attenuation during solar flares.
    Extending to 120 km captures the lower E-region boundary so that IRI
    electron density can be blended seamlessly above the GPI solver domain.

    Returns
    -------
    np.ndarray
        Shape (61,), values [60, 61, …, 120] km.
    """
    return np.arange(60.0, 121.0, 1.0)


def _default_alt_full() -> np.ndarray:
    """Return the full ionospheric altitude grid: 10–500 km at 1 km steps.

    This wider grid is used when calling IRI-2020 and MSIS-2.0 to obtain
    background electron and neutral densities across all ionospheric layers
    (D, E, F1, F2).  The GPI solver then selects the D-region sub-range
    (``gpi_alt_min_km`` to ``gpi_alt_max_km``) from this wider profile.

    Returns
    -------
    np.ndarray
        Shape (491,), values [10, 11, …, 500] km.
    """
    return np.arange(10.0, 501.0, 1.0)


def _config_dir() -> Path:
    """Return the path to the package ``config/`` directory.

    The config directory (``<repo>/config/``) contains:

    * ``riometers.csv``    — station catalogue (lat, lon, freq, name)
    * ``xsec.*.csv``       — photoionisation cross-section tables
      (O, O2, N2, NO, CO, CO2, H2O species)

    The path is resolved relative to this source file so it works regardless
    of the current working directory or how the package is installed.

    Returns
    -------
    Path
        Absolute path to ``<package_root>/config/``.
    """
    # __file__ is raidpy/config.py  → parent is raidpy/  → parent.parent is <repo>/
    return Path(__file__).parent.parent / "config"


def _cache_dir() -> Path:
    """Return (and create) the local data cache directory.

    Priority order:

    1. ``$RAIDPY_CACHE`` environment variable — useful for cluster jobs where
       home directories are not writable or where a shared NFS cache is preferred.
    2. ``~/.raidpy/cache`` — user-level default.

    The directory is created (with ``parents=True``) if it does not exist, so
    callers never need to check for its existence before writing files.

    Returns
    -------
    Path
        Absolute path to the cache root directory (guaranteed to exist).
    """
    p = Path(os.environ.get("RAIDPY_CACHE", Path.home() / ".raidpy" / "cache"))
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Main Config dataclass
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Central configuration object for the raidpy HF absorption framework.

    Every public function that has tuneable parameters accepts a ``Config``
    instance so that users can customise behaviour without touching source code.
    All fields have scientifically sensible defaults that reproduce the results
    of Chakraborty et al. (2021).

    Attributes
    ----------
    alt_d_km : np.ndarray
        Altitude grid used by the GPI D-region chemistry solver, km.
        Default: 60–120 km at 1 km spacing (shape (61,)).
        The GPI ODE is only solved between ``gpi_alt_min_km`` and
        ``gpi_alt_max_km``; the rest of this grid receives IRI fill-in.

    alt_full_km : np.ndarray
        Full ionospheric altitude grid used when calling IRI-2020 and MSIS-2.0
        for the background profile, km.
        Default: 10–500 km at 1 km spacing (shape (491,)).

    freq_hz : float
        Default HF operating frequency in Hz.  Used by ``NVISPath`` if not
        overridden.  30 MHz is the standard riometer frequency and was used
        throughout the validation study (Chakraborty et al. 2021, Table 1).

    iri_version : int
        IRI model version tag passed to ``pyiri``.  20 → IRI-2020.

    goes_sat_order : tuple[int, ...]
        GOES satellite numbers tried in descending preference order when
        fetching XRS data via SunPy Fido.  GOES-18 is the current primary;
        15 is the oldest supported (FITS format, pre-2020 events).

    config_dir : Path
        Directory containing ``riometers.csv`` and ``xsec.*.csv`` files.
        Resolved automatically relative to the installed package; override
        only if you maintain a custom cross-section database.

    cache_dir : Path
        Root of the local data cache.  GOES netCDF files are stored under
        ``cache_dir/goes/``.  Respect ``$RAIDPY_CACHE`` if set.

    gpi_rtol : float
        Relative tolerance for the ``scipy.integrate.solve_ivp(RK45)`` GPI
        ODE solver.  1e-5 matches the accuracy of the original Euler stepper
        at 1 s resolution while being far faster.  Loosen to 1e-4 for a ~3×
        speed-up if high precision is not required.

    gpi_atol : float
        Absolute tolerance for the RK45 solver.  1e-10 m⁻³ prevents the
        adaptive stepper from wasting steps near zero density.

    sw_gl_order : int
        Number of Gauss-Laguerre quadrature nodes used to evaluate the
        Sen-Wyller special function C(p, y).  32 nodes give < 0.1% error
        across all physically relevant (p, y) ranges while remaining fast
        enough to JIT-compile with Numba.  Increasing to 64 costs ~2×
        runtime with negligible accuracy gain.

    gpi_alt_min_km : float
        Lower boundary of the GPI D-region solver domain, km.
        Below this altitude, neutral densities are so high and electron
        densities so low that the solver contributes nothing; IRI values
        are used directly.

    gpi_alt_max_km : float
        Upper boundary of the GPI solver domain, km.  Above this altitude
        (lower E-region) the Chapman-layer chemistry breaks down and IRI
        provides a more accurate background.

    Examples
    --------
    Default configuration (reproduces paper results)::

        from raidpy.config import Config
        cfg = Config()

    Custom frequency and tighter solver tolerance::

        cfg = Config(freq_hz=10.0e6, gpi_rtol=1e-6)

    Redirect cache to a scratch disk::

        import os
        os.environ["RAIDPY_CACHE"] = "/scratch/raidpy_cache"
        cfg = Config()   # cache_dir now points to /scratch/raidpy_cache
    """

    # ------------------------------------------------------------------
    # Altitude grids
    # ------------------------------------------------------------------
    alt_d_km: np.ndarray = field(default_factory=_default_alt_d)
    """D-region grid used by GPI chemistry solver (60–120 km, 1 km steps)."""

    alt_full_km: np.ndarray = field(default_factory=_default_alt_full)
    """Full ionospheric grid for IRI/MSIS background (10–500 km, 1 km steps)."""

    # ------------------------------------------------------------------
    # HF propagation
    # ------------------------------------------------------------------
    freq_hz: float = _MODEL["freq_hz"]
    """Default riometer / ionosonde operating frequency in Hz (30 MHz)."""

    # ------------------------------------------------------------------
    # IRI model
    # ------------------------------------------------------------------
    iri_version: int = 20
    """IRI model version (20 = IRI-2020; passed to pyiri)."""

    # ------------------------------------------------------------------
    # GOES satellite preference order
    # ------------------------------------------------------------------
    goes_sat_order: tuple[int, ...] = (18, 17, 16, 15)
    """GOES satellite numbers tried in order when fetching XRS / proton data.

    GOES-16/17/18 use the EXIS/SEISS instruments (FITS/netCDF via SunPy).
    GOES-15 and earlier use the legacy XRS FITS format.
    """

    # ------------------------------------------------------------------
    # Filesystem paths
    # ------------------------------------------------------------------
    config_dir: Path = field(default_factory=_config_dir)
    """Package config directory containing cross-section CSV files."""

    cache_dir: Path = field(default_factory=_cache_dir)
    """Local cache root for downloaded GOES and riometer data files."""

    # ------------------------------------------------------------------
    # GPI ODE solver tolerances  (scipy.integrate.solve_ivp, method='RK45')
    # ------------------------------------------------------------------
    gpi_rtol: float = _CHEM["rtol"]
    """Relative tolerance for the RK45 GPI ODE solver.

    1e-5 provides a good balance between speed and accuracy.
    Loosen to 1e-4 for exploratory runs; tighten to 1e-6 for publication
    figures where the solver timestep matters.
    """

    gpi_atol: float = _CHEM["atol"]
    """Absolute tolerance (m⁻³) for the RK45 GPI ODE solver.

    Should be many orders of magnitude below the smallest physically
    meaningful electron density (~10² m⁻³ in the night-time D-region).
    """

    # ------------------------------------------------------------------
    # Sen-Wyller C(p,y) quadrature
    # ------------------------------------------------------------------
    sw_gl_order: int = _MODEL["sw_gl_order"]
    """Gauss-Laguerre quadrature order for the Sen-Wyller C(p,y) integral.

    32 nodes give < 0.1% error for p ∈ [1, 3] and y ∈ [0.01, 100],
    which covers all realistic D-region collision-to-wave-frequency ratios.
    """

    # ------------------------------------------------------------------
    # GPI altitude domain
    # ------------------------------------------------------------------
    gpi_alt_min_km: float = _CHEM["alt_min_km"]
    """Lower altitude boundary for GPI chemistry ODE integration, km.

    Below 60 km the ionisation rate is negligible for solar EUV/X-ray
    inputs and the neutral chemistry is dominated by processes not modelled
    by GPI (mesospheric metal ions, etc.).
    """

    gpi_alt_max_km: float = _CHEM["alt_max_km"]
    """Upper altitude boundary for GPI chemistry ODE integration, km.

    Above 90 km (lower E-region) ion production and loss are better
    described by IRI than by the simplified D-region chemistry in GPI.
    The transition is stitched by using IRI electron density directly
    above this altitude.
    """
