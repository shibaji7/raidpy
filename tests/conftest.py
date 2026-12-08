"""conftest.py — Shared pytest fixtures for the raidpy test suite.

All fixtures are session-scoped unless otherwise noted, so heavy setup
(e.g. building ionospheric profiles) is performed once per test session
rather than once per test function.

Fixture hierarchy
-----------------
``alts_km``       → altitude grid (60–120 km, 61 points)
``ne_bg``         → background electron density profile
``Te_bg``         → electron temperature profile
``Tn_bg``         → neutral temperature profile
``nn_bg``         → neutral species densities dict
``mock_bg``       → IonosphereProfile assembled from the above
``mock_goes_xrs`` → synthetic xr.Dataset mimicking a GOES X2.1 flare
``nvis_path``     → NVISPath at Ottawa (45.4°N, 284.5°E), 30 MHz
``t_eval``        → 60-point time axis (1-min cadence, 1 hour)
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from raidpy.ionosphere.background import IonosphereProfile
from raidpy.path.profile import NVISPath

# ---------------------------------------------------------------------------
# Altitude grid (session-scoped: reused across all test modules)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def alts_km() -> np.ndarray:
    """60–120 km altitude grid at 1 km resolution (61 points)."""
    return np.arange(60.0, 121.0, 1.0)


# ---------------------------------------------------------------------------
# D-region electron density — Chapman-layer profile
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def ne_bg(alts_km) -> np.ndarray:
    """Background electron density [m⁻³] — simple Chapman-layer peak at 90 km.

    Uses a double-Gaussian approximation typical of quiet D/E-region:
        Ne(h) = Ne_peak × exp(−0.5 × ((h − h0) / σ)²)
    with Ne_peak = 5×10⁹ m⁻³, h0 = 90 km, σ = 10 km.
    """
    h0 = 90.0  # peak altitude [km]
    sigma = 10.0  # width [km]
    ne_max = 5e9  # peak density [m⁻³]
    return ne_max * np.exp(-0.5 * ((alts_km - h0) / sigma) ** 2)


@pytest.fixture(scope="session")
def ne_flare(alts_km) -> np.ndarray:
    """Enhanced electron density [m⁻³] during an X2.1 flare (×10 background).

    Represents a rough approximation of the GPI solver output at flare peak,
    used to test absorption calculations at realistic flare-enhanced densities.
    """
    h0 = 75.0  # D-region peak during flare (lower than background)
    sigma = 8.0
    ne_max = 5e10  # 10× background
    return ne_max * np.exp(-0.5 * ((alts_km - h0) / sigma) ** 2)


# ---------------------------------------------------------------------------
# Temperature profiles
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def Te_bg(alts_km) -> np.ndarray:
    """Electron temperature [K] — increases from 200 K at 60 km to 1500 K at 120 km."""
    return 200.0 + (1500.0 - 200.0) * (alts_km - 60.0) / (120.0 - 60.0)


@pytest.fixture(scope="session")
def Tn_bg(alts_km) -> np.ndarray:
    """Neutral temperature [K] — D-region mesopause (200 K at 85 km) profile."""
    Tn = 250.0 - 50.0 * np.exp(-((alts_km - 85.0) ** 2) / 200.0)
    return np.maximum(Tn, 150.0)  # floor at 150 K (physical minimum)


# ---------------------------------------------------------------------------
# Neutral species densities (barometric exponential, approximate)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def nn_bg(alts_km) -> dict:
    """Neutral species number densities [m⁻³] from barometric approximation.

    Each species follows ρ(h) = n₀ × exp(−h / H_s) with scale height H_s.
    n₀ values are calibrated to give realistic MSIS-like densities at 70 km:
        N₂: H_s = 7 km,  n₀ = 2.1×10²⁵ m⁻³  → N₂(70) ≈ 9.5×10²⁰ m⁻³
        O₂: H_s = 7 km,  n₀ = 5.6×10²⁴ m⁻³  → O₂(70) ≈ 2.5×10²⁰ m⁻³
        O:  H_s = 15 km, n₀ = 5.0×10²⁰ m⁻³  (trace below 90 km)
        He: H_s = 50 km, n₀ = 5.0×10¹⁵ m⁻³  (trace)
        H:  H_s = 100 km,n₀ = 1.0×10¹⁴ m⁻³  (trace)
        NO: constant 5×10¹⁵ m⁻³ (trace at D-region altitudes)
    """

    def _barometric(n0, H_km):
        return n0 * np.exp(-alts_km / H_km)

    N2 = _barometric(2.1e25, 7.0)
    O2 = _barometric(5.6e24, 7.0)
    O = _barometric(5.0e20, 15.0)  # noqa: E741  atomic oxygen
    He = _barometric(5.0e15, 50.0)
    H = _barometric(1.0e14, 100.0)
    NO = np.full_like(alts_km, 5e15)
    nn = N2 + O2 + O + He + H + NO

    return {"N2": N2, "O2": O2, "O": O, "He": He, "H": H, "NO": NO, "nn": nn}


# ---------------------------------------------------------------------------
# Full IonosphereProfile (assembled from component fixtures)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def mock_bg(alts_km, ne_bg, Te_bg, Tn_bg, nn_bg) -> IonosphereProfile:
    """Minimal IonosphereProfile for Ottawa (45.4°N, −75.5°E) without real IGRF.

    B-field values are taken from the IGRF-13 model at Ottawa:
        |B| ≈ 5.3×10⁻⁵ T, inclination ≈ 70°.
    Arrays are constant vs altitude (adequate for unit-test absorption integrals).
    """
    nalt = len(alts_km)
    B_total = np.full(nalt, 5.3e-5)  # T, Ottawa geomagnetic field
    B_incl = np.full(nalt, 70.0)  # degrees inclination
    return IonosphereProfile(
        alts_km=alts_km,
        lat=45.4,
        lon=-75.5,
        ne=ne_bg,
        Te=Te_bg,
        Ti=Te_bg * 0.9,
        Tn=Tn_bg,
        nn=nn_bg,
        B_north=B_total * np.cos(np.deg2rad(B_incl)) * 0.3,
        B_east=B_total * 0.1,
        B_down=B_total * np.sin(np.deg2rad(B_incl)),
        B_total=B_total,
        B_incl=B_incl,
    )


# ---------------------------------------------------------------------------
# Synthetic GOES XRS dataset — X2.1 flare (2015-03-11 style)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def mock_goes_xrs() -> xr.Dataset:
    """Synthetic 60-minute GOES XRS dataset mimicking an X2.1 flare at t=20 min.

    XRS-B (SXR) peaks at 2×10⁻⁴ W m⁻² (X2 class) at t = 20 min,
    then decays exponentially.  XRS-A (HXR) peaks at 5×10⁻⁵ W m⁻².
    Background is 5×10⁻⁸ W m⁻² (quiet sun, A-class level).
    """
    times = np.arange(
        np.datetime64("2015-03-11T16:00:00", "ns"),
        np.datetime64("2015-03-11T17:00:00", "ns"),
        np.timedelta64(1, "m"),
    )
    t_min = np.arange(len(times), dtype=float)

    # Gaussian rise + exponential decay (flare at t = 20 min)
    peak_sxr = 2e-4  # X2 class SXR peak [W m⁻²]
    peak_hxr = 5e-5
    bg = 5e-8

    t_peak = 20.0
    rise = np.exp(-0.5 * ((t_min - t_peak) / 3.0) ** 2)  # Gaussian rise
    decay = np.exp(-0.04 * np.maximum(t_min - t_peak, 0.0))  # exponential tail

    xrsb = bg + peak_sxr * np.where(t_min < t_peak, rise, decay * rise.max())
    xrsa = bg * 0.1 + peak_hxr * np.where(t_min < t_peak, rise, decay * rise.max())

    return xr.Dataset(
        {
            "xrsa_W_m2": ("time", xrsa),
            "xrsb_W_m2": ("time", xrsb),
        },
        coords={"time": times},
        attrs={"satellite": "synthetic", "source": "raidpy test fixture"},
    )


# ---------------------------------------------------------------------------
# Path objects
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def nvis_path(alts_km) -> NVISPath:
    """NVIS riometer path at Ottawa, 30 MHz."""
    return NVISPath(lat=45.4, lon=-75.5, freq_hz=30e6, alts_km=alts_km)


@pytest.fixture(scope="session")
def nvis_path_10mhz(alts_km) -> NVISPath:
    """NVIS path at Ottawa, 10 MHz (lower frequency → stronger absorption)."""
    return NVISPath(lat=45.4, lon=-75.5, freq_hz=10e6, alts_km=alts_km)


# ---------------------------------------------------------------------------
# Time axis
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def t_eval() -> np.ndarray:
    """60-point time axis [s], 0–3540 s (1-min cadence, 1-hour window)."""
    return np.arange(60) * 60.0  # 0, 60, 120, ..., 3540 s


# ---------------------------------------------------------------------------
# Ionisation rate arrays for chemistry solver tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def q_nt_simple(alts_km, t_eval) -> np.ndarray:
    """Constant-in-time Gaussian ionisation rate [m⁻³ s⁻¹] peaked at 75 km.

    Mimics a moderate steady particle precipitation (background ionisation).
    Peak ~10⁷ m⁻³ s⁻¹ at 75 km, half-width ~5 km.
    Shape: (ntime, nalt).
    """
    q_profile = 1e7 * np.exp(-0.5 * ((alts_km - 75.0) / 5.0) ** 2)
    return np.tile(q_profile, (len(t_eval), 1))


@pytest.fixture(scope="session")
def q_nt_particle(alts_km, t_eval) -> np.ndarray:
    """Time-varying SPE-like ionisation rate [m⁻³ s⁻¹].

    Gaussian rise peaking at t = 20 min, exponential decay after.
    Profile: 10⁸ m⁻³ s⁻¹ at 70 km (proton stopping depth ~60–75 km).
    Shape: (ntime, nalt).
    """
    t_min = t_eval / 60.0
    t_peak = 20.0
    rise = np.exp(-0.5 * ((t_min - t_peak) / 3.0) ** 2)
    decay = np.exp(-0.04 * np.maximum(t_min - t_peak, 0.0))
    t_factor = np.where(t_min < t_peak, rise, decay * rise.max())  # (ntime,)

    q_profile = 1e8 * np.exp(-0.5 * ((alts_km - 70.0) / 5.0) ** 2)  # (nalt,)
    return np.outer(t_factor, q_profile)  # (ntime, nalt)


@pytest.fixture(scope="session")
def q_nt_zero(alts_km, t_eval) -> np.ndarray:
    """All-zero ionisation rate — baseline for testing no-forcing behaviour."""
    return np.zeros((len(t_eval), len(alts_km)))


# ---------------------------------------------------------------------------
# Fast (coarse) fixtures for chemistry solver tests
# Uses 10-point altitude grid + 20-min time window → ~10× speedup
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def alts_km_c() -> np.ndarray:
    """10-point coarse altitude grid (60–120 km) for fast chemistry solver tests."""
    return np.array([60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 105.0, 120.0])


@pytest.fixture(scope="session")
def t_eval_c() -> np.ndarray:
    """20-point time axis [s] (0–19 min, 1-min cadence) for fast chemistry tests."""
    return np.arange(20) * 60.0


@pytest.fixture(scope="session")
def ne_bg_c(alts_km_c) -> np.ndarray:
    """Background electron density on coarse altitude grid."""
    return 5e9 * np.exp(-0.5 * ((alts_km_c - 90.0) / 10.0) ** 2)


@pytest.fixture(scope="session")
def Te_bg_c(alts_km_c) -> np.ndarray:
    """Electron temperature on coarse altitude grid."""
    return 200.0 + (1500.0 - 200.0) * (alts_km_c - 60.0) / (120.0 - 60.0)


@pytest.fixture(scope="session")
def Tn_bg_c(alts_km_c) -> np.ndarray:
    """Neutral temperature on coarse altitude grid."""
    Tn = 250.0 - 50.0 * np.exp(-((alts_km_c - 85.0) ** 2) / 200.0)
    return np.maximum(Tn, 150.0)


@pytest.fixture(scope="session")
def nn_bg_c(alts_km_c) -> dict:
    """Neutral species densities on coarse altitude grid."""

    def _baro(n0, H_km):
        return n0 * np.exp(-alts_km_c / H_km)

    N2 = _baro(2.1e25, 7.0)
    O2 = _baro(5.6e24, 7.0)
    O = _baro(5.0e20, 15.0)  # noqa: E741  atomic oxygen
    He = _baro(5.0e15, 50.0)
    H = _baro(1.0e14, 100.0)
    NO = np.full_like(alts_km_c, 5e15)
    return {
        "N2": N2,
        "O2": O2,
        "O": O,
        "He": He,
        "H": H,
        "NO": NO,
        "nn": N2 + O2 + O + He + H + NO,
    }


@pytest.fixture(scope="session")
def q_nt_c(alts_km_c, t_eval_c) -> np.ndarray:
    """SPE-like ionisation rate on coarse grid, shape (ntime_c, nalt_c)."""
    t_min = t_eval_c / 60.0
    t_peak = 10.0
    rise = np.exp(-0.5 * ((t_min - t_peak) / 3.0) ** 2)
    decay = np.exp(-0.04 * np.maximum(t_min - t_peak, 0.0))
    t_fac = np.where(t_min < t_peak, rise, decay * rise.max())
    q_prof = 1e8 * np.exp(-0.5 * ((alts_km_c - 70.0) / 5.0) ** 2)
    return np.outer(t_fac, q_prof)


@pytest.fixture(scope="session")
def q_nt_zero_c(alts_km_c, t_eval_c) -> np.ndarray:
    """All-zero ionisation rate on coarse grid."""
    return np.zeros((len(t_eval_c), len(alts_km_c)))
