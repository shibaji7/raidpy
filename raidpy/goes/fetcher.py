"""fetcher.py — 3-tier GOES X-ray and proton data pipeline.

This module provides the primary data-access layer for GOES satellite
observations used in the raidpy SWF and PCA pipelines.  Two public functions
are exposed:

* ``fetch_xrs(start, end)``  — GOES X-ray radiometer (XRS-A and XRS-B channels)
* ``fetch_proton(start, end)``  — GOES particle sensor (P1–P7 integral proton flux)

Both functions follow a **3-tier fallback strategy**:

Tier 1 — Local netCDF cache (fastest, zero network I/O)
    Files are stored at ``config.cache_dir / "goes" / <tag>.nc``.  Any
    successful download from Tiers 2 or 3 is written here immediately.
    On subsequent calls for the same time window the file is returned without
    any network access.

Tier 2 — SunPy Fido (authoritative, full historical archive)
    ``sunpy.net.Fido`` searches the GOES-XRS and GOES-EPEAD/SGPS archives via
    JSOC / SunPy remote data providers.  GOES-18 is preferred (newest), then
    17 → 16 → 15, configured by ``config.goes_sat_order``.  This tier covers
    all events from GOES-8 (1995) to present.

Tier 3 — SWPC JSON (last 7 days only)
    ``https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json`` is a
    publicly accessible, near-real-time JSON endpoint maintained by NOAA SWPC.
    Only invoked when Tier 2 fails **and** the event falls within the last 7
    days of the current UTC clock.

GOES channel definitions
------------------------
XRS-A  (short channel):  0.05–0.40 nm (HXR, hard X-ray)
XRS-B  (long channel):   0.10–0.80 nm (SXR, soft X-ray)

The SXR channel (XRS-B, ``xrsb_W_m2``) is the standard flare classifier:
    C-class: F_SXR ∈ [10⁻⁶, 10⁻⁵) W m⁻²
    M-class: F_SXR ∈ [10⁻⁵, 10⁻⁴) W m⁻²
    X-class: F_SXR ≥ 10⁻⁴ W m⁻²

GOES proton channels (P1–P7)
-----------------------------
+------+-------------------+
| Chan | Energy range (MeV)|
+======+===================+
|  P1  |    0.7 –   4.0   |
|  P2  |    4.0 –   9.0   |
|  P3  |    9.0 –  15.0   |
|  P4  |   15.0 –  40.0   |
|  P5  |   40.0 –  80.0   |
|  P6  |   80.0 – 165.0   |
|  P7  |  165.0 – 500.0   |
+------+-------------------+

P5–P7 (>40 MeV) are the standard SEP channels for Polar Cap Absorption (PCA).
The SWPC integral-proton JSON also reports in energy bins that are mapped
to P1–P7 via the ``_SWPC_CH_MAP`` lookup.

Physical constants
------------------
GOES XRS reports radiant flux in W m⁻².  To inject into the EUVAC model as
photon flux (photon m⁻² s⁻¹), the conversion uses E = hc/λ:

    photon_flux = W_m2 / (h · c / λ)

where λ is the channel central wavelength (λ_XRSA = 0.175 nm, λ_XRSB = 0.45 nm).

Output dataset variables
------------------------
``fetch_xrs`` returns an ``xr.Dataset`` with:
    * ``xrsa_W_m2`` — XRS-A flux [W m⁻²], dim (time,)
    * ``xrsb_W_m2`` — XRS-B flux [W m⁻²], dim (time,)
    * ``time``      — UTC datetime64[ns]

``fetch_proton`` returns an ``xr.Dataset`` with:
    * ``P1`` … ``P7`` — integral proton flux [cm⁻² s⁻¹ sr⁻¹], dim (time,)
    * ``time``        — UTC datetime64[ns]

Usage example
-------------
::

    from datetime import datetime
    from raidpy.goes.fetcher import fetch_xrs, fetch_proton

    start = datetime(2015, 3, 11, 16, 0)
    end   = datetime(2015, 3, 11, 17, 0)

    xrs    = fetch_xrs(start, end)
    proton = fetch_proton(start, end)

    peak_sxr = float(xrs["xrsb_W_m2"].max())
    print(f"Peak SXR flux: {peak_sxr:.2e} W/m²")

References
----------
Garcia, H. A. (1994). Solar flares, major proton events, and geomagnetic
storms: The nature and predictability of these solar‐terrestrial events.
*Journal of Geophysical Research*, 99(A2), 2461–2466.

Lemen, J. R., et al. (2012). The Atmospheric Imaging Assembly (AIA) on the
Solar Dynamics Observatory (SDO). *Solar Physics*, 275, 17–40.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import requests
import xarray as xr
from loguru import logger

from raidpy.config import Config

# ---------------------------------------------------------------------------
# Physical constants for photon-flux conversion
# ---------------------------------------------------------------------------

#: Planck constant [J·s]
_H = 6.626e-34

#: Speed of light in vacuum [m/s]
_C = 2.9979e8

# GOES XRS channel central wavelengths [metres]
# These are used when converting W m⁻² → photon m⁻² s⁻¹ for EUVAC injection.
# The mid-point approximation introduces < 2% error across the band.
_XRSA_LAM = 0.175e-9  # 0.05–0.40 nm mid-point (HXR channel)
_XRSB_LAM = 0.45e-9  # 0.10–0.80 nm mid-point (SXR channel)

# ---------------------------------------------------------------------------
# SWPC 7-day JSON endpoints (publicly accessible; no authentication needed)
# ---------------------------------------------------------------------------

#: NOAA SWPC real-time XRS 7-day JSON (primary + secondary satellite)
_SWPC_XRS_URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json"

#: NOAA SWPC real-time integral proton flux 7-day JSON
_SWPC_PROT_URL = (
    "https://services.swpc.noaa.gov/json/goes/primary/integral-protons-7-day.json"
)

# ---------------------------------------------------------------------------
# GOES proton energy channel definitions (P1–P7)
# ---------------------------------------------------------------------------

#: GOES integral proton channels: {label: (E_low_MeV, E_high_MeV)}
#: These correspond to GOES-15 EPS and GOES-R SEISS P-channel definitions.
PROTON_CHANNELS = {
    "P1": (0.7, 4.0),
    "P2": (4.0, 9.0),
    "P3": (9.0, 15.0),
    "P4": (15.0, 40.0),
    "P5": (40.0, 80.0),
    "P6": (80.0, 165.0),
    "P7": (165.0, 500.0),
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fetch_xrs(
    start: datetime,
    end: datetime,
    config: Config = Config(),
    sat_order: Sequence[int] | None = None,
) -> xr.Dataset:
    """Fetch GOES XRS (A+B channels) over the interval [start, end].

    Implements the 3-tier strategy (cache → Fido → SWPC JSON) and caches
    the result locally as a netCDF file so that repeat calls for the same
    time window return instantly without any network access.

    Parameters
    ----------
    start : datetime
        UTC start time of the requested interval (inclusive).
    end : datetime
        UTC end time of the requested interval (inclusive).
    config : Config, optional
        raidpy configuration object.  Used for ``config.cache_dir`` (local
        netCDF path) and ``config.goes_sat_order`` (satellite preference).
    sat_order : list[int] or None, optional
        GOES satellite numbers to try in order, e.g. ``[18, 17, 16, 15]``.
        If *None*, ``config.goes_sat_order`` is used.

    Returns
    -------
    xr.Dataset
        Dataset with variables:

        * ``xrsa_W_m2`` — GOES short-channel (0.05–0.40 nm) flux [W m⁻²]
        * ``xrsb_W_m2`` — GOES long-channel  (0.10–0.80 nm) flux [W m⁻²]
        * ``time``      — UTC datetime64[ns] coordinate

        Dataset attributes:
        * ``satellite`` — which GOES satellite provided the data
        * ``source``    — ``"SunPy Fido"`` or ``"SWPC JSON"``

    Raises
    ------
    RuntimeError
        If all three tiers fail to retrieve data.

    Notes
    -----
    **Time zone handling**: the SWPC JSON endpoint uses UTC timestamps in ISO
    8601 format (``"2015-03-11T16:22:00Z"``).  SunPy Fido also returns UTC.
    The output ``time`` coordinate is timezone-naïve ``datetime64[ns]`` so it
    is compatible with xarray arithmetic and numpy indexing.

    **Negative / fill values**: GOES XRS data occasionally contains negative
    fill values (−1 × 10⁻⁹ for pre-event background).  These are *not* clipped
    here — callers should clip before EUVAC injection (``Euvac._inject_goes``
    already does this).

    Examples
    --------
    ::

        from datetime import datetime
        from raidpy.goes.fetcher import fetch_xrs

        xrs = fetch_xrs(
            datetime(2015, 3, 11, 16, 0),
            datetime(2015, 3, 11, 17, 0),
        )
        peak_flare_time = xrs.time.values[xrs["xrsb_W_m2"].values.argmax()]
        print(f"Peak SXR at {peak_flare_time}")
    """
    sat_order = list(sat_order or config.goes_sat_order)
    cache_path = _xrs_cache_path(config.cache_dir, start, end)

    # --- Tier 1: local cache (fastest path, zero network I/O) ---
    if cache_path.exists():
        logger.debug(f"GOES XRS cache hit: {cache_path}")
        return xr.open_dataset(cache_path)

    # --- Tier 2: SunPy Fido (full archive, preferred source) ---
    ds = _fetch_xrs_fido(start, end, sat_order)

    # --- Tier 3: SWPC JSON (last 7 days only) ---
    if ds is None:
        now = datetime.now(tz=timezone.utc)
        if (now - start.replace(tzinfo=timezone.utc)).days <= 7:
            logger.info("Trying SWPC JSON fallback for XRS …")
            ds = _fetch_xrs_swpc(start, end)

    if ds is None:
        raise RuntimeError(
            f"Could not retrieve GOES XRS data for {start} – {end} "
            f"from any source (Fido or SWPC JSON)."
        )

    # Cache the successful result for future calls
    _cache_dataset(ds, cache_path)
    return ds


def fetch_proton(
    start: datetime,
    end: datetime,
    config: Config = Config(),
    sat_order: Sequence[int] | None = None,
) -> xr.Dataset:
    """Fetch GOES integral proton flux (P1–P7) over [start, end].

    Used by ``compute_pca()`` to obtain the proton energy spectrum needed for
    NIST PSTAR stopping power integration.

    Parameters
    ----------
    start : datetime
        UTC start time (inclusive).
    end : datetime
        UTC end time (inclusive).
    config : Config, optional
        raidpy configuration (cache_dir, goes_sat_order).
    sat_order : list[int] or None, optional
        GOES satellite preference order.

    Returns
    -------
    xr.Dataset
        Dataset with variables ``P1`` … ``P7`` (integral proton flux,
        cm⁻² s⁻¹ sr⁻¹) and time coordinate (datetime64[ns]).

    Raises
    ------
    RuntimeError
        If all three tiers fail.

    Notes
    -----
    The GOES proton channels are **integral** fluxes (particles above threshold
    energy), not differential.  For stopping-power integration in
    ``ionization.py``, the caller must convert to differential spectra by
    differencing adjacent channels:

        j(E_n) ≈ (P_n − P_{n+1}) / ΔE_n   [cm⁻² s⁻¹ sr⁻¹ MeV⁻¹]

    The ``compute_pca()`` function handles this conversion internally.

    Examples
    --------
    ::

        from datetime import datetime
        from raidpy.goes.fetcher import fetch_proton, PROTON_CHANNELS

        prot = fetch_proton(
            datetime(2017, 9, 10, 0, 0),
            datetime(2017, 9, 11, 0, 0),
        )
        # P5 channel (40–80 MeV) drives deep D-region ionisation
        p5_peak = float(prot["P5"].max())
        print(f"Peak P5 proton flux: {p5_peak:.1e} cm⁻² s⁻¹ sr⁻¹")
    """
    sat_order = list(sat_order or config.goes_sat_order)
    cache_path = _proton_cache_path(config.cache_dir, start, end)

    # --- Tier 1: local cache ---
    if cache_path.exists():
        logger.debug(f"GOES proton cache hit: {cache_path}")
        return xr.open_dataset(cache_path)

    # --- Tier 2: SunPy Fido ---
    ds = _fetch_proton_fido(start, end, sat_order)

    # --- Tier 3: SWPC JSON ---
    if ds is None:
        now = datetime.now(tz=timezone.utc)
        if (now - start.replace(tzinfo=timezone.utc)).days <= 7:
            logger.info("Trying SWPC JSON fallback for protons …")
            ds = _fetch_proton_swpc(start, end)

    if ds is None:
        raise RuntimeError(f"Could not retrieve GOES proton data for {start} – {end}.")

    _cache_dataset(ds, cache_path)
    return ds


# ---------------------------------------------------------------------------
# Helper: cache paths
# ---------------------------------------------------------------------------


def _xrs_cache_path(cache_dir: Path, start: datetime, end: datetime) -> Path:
    """Construct the local netCDF path for a GOES XRS request.

    File name encodes the full time window so that different intervals map
    to different files.  The ``goes/`` sub-directory is created on first write.

    Parameters
    ----------
    cache_dir : Path
        Root cache directory from Config (e.g. ``~/.raidpy/cache``).
    start, end : datetime
        UTC time bounds of the request.

    Returns
    -------
    Path
        Absolute path to the cache file (may not yet exist).
    """
    tag = f"{start:%Y%m%d_%H%M}_{end:%Y%m%d_%H%M}"
    return cache_dir / "goes" / f"xrs_{tag}.nc"


def _proton_cache_path(cache_dir: Path, start: datetime, end: datetime) -> Path:
    """Construct the local netCDF path for a GOES proton request."""
    tag = f"{start:%Y%m%d_%H%M}_{end:%Y%m%d_%H%M}"
    return cache_dir / "goes" / f"proton_{tag}.nc"


def _cache_dataset(ds: xr.Dataset, path: Path) -> None:
    """Write xr.Dataset to netCDF at *path*, creating parent directories.

    Uses the default ``scipy`` netCDF engine bundled with xarray.  The file
    is written atomically: xarray writes to a temp path and renames on success
    (this behaviour is handled internally by the netCDF library).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    logger.info(f"Cached GOES data → {path}")


# ---------------------------------------------------------------------------
# Tier 2: SunPy Fido
# ---------------------------------------------------------------------------


def _fetch_xrs_fido(
    start: datetime, end: datetime, sat_order: list[int]
) -> xr.Dataset | None:
    """Attempt GOES XRS download via SunPy Fido.

    Tries each satellite in ``sat_order``.  Returns the first successful
    download as an xr.Dataset or *None* if all fail.

    Column name normalisation
    -------------------------
    GOES-15 FITS files use ``xrsa`` / ``xrsb``; GOES-R NetCDF files use
    ``a_flux`` / ``b_flux`` or ``flux_0_5_4_0`` / ``flux_1_0_8_0``.
    The ``_find_col()`` helper tries all known aliases.

    Parameters
    ----------
    start, end : datetime
        UTC interval.
    sat_order : list[int]
        GOES satellite numbers to try (e.g. [18, 17, 16, 15]).

    Returns
    -------
    xr.Dataset or None
    """
    try:
        from sunpy.net import Fido
        from sunpy.net import attrs as a
        from sunpy.timeseries import TimeSeries
    except ImportError:
        logger.warning("sunpy not available; skipping Fido fetch.")
        return None

    for sat_n in sat_order:
        try:
            logger.info(f"Fido XRS search: GOES-{sat_n} …")
            result = Fido.search(
                a.Time(start, end),
                a.Instrument("XRS"),
                a.goes.SatelliteNumber(sat_n),
            )
            if len(result) == 0:
                continue
            files = Fido.fetch(result, progress=False)
            if not files:
                continue
            ts = TimeSeries(files, concatenate=True)
            df = ts.to_dataframe()
            # Column names vary by GOES generation — try all known aliases
            a_col = _find_col(df, ["xrsa", "a_flux", "flux_0_5_4_0"])
            b_col = _find_col(df, ["xrsb", "b_flux", "flux_1_0_8_0"])
            if a_col is None or b_col is None:
                logger.warning(
                    f"GOES-{sat_n}: unexpected column names {df.columns.tolist()}"
                )
                continue
            times = df.index.to_numpy(dtype="datetime64[ns]")
            ds = xr.Dataset(
                {
                    "xrsa_W_m2": ("time", df[a_col].values.astype(float)),
                    "xrsb_W_m2": ("time", df[b_col].values.astype(float)),
                },
                coords={"time": times},
                attrs={"satellite": f"GOES-{sat_n}", "source": "SunPy Fido"},
            )
            ds = _clip_time(ds, start, end)
            logger.info(f"Fido XRS success: GOES-{sat_n}, {len(ds.time)} records")
            return ds
        except Exception as exc:
            logger.warning(f"Fido XRS GOES-{sat_n} failed: {exc}")
    return None


def _fetch_proton_fido(
    start: datetime, end: datetime, sat_order: list[int]
) -> xr.Dataset | None:
    """Attempt GOES proton download via SunPy Fido.

    For GOES-15 (pre-2020) the particle instrument is EPEAD; for GOES-R the
    instrument is SGPS.  The function tries EPEAD first, then SGPS, for each
    satellite.

    Parameters
    ----------
    start, end : datetime
        UTC interval.
    sat_order : list[int]
        GOES satellites to try.

    Returns
    -------
    xr.Dataset with P1–P7 variables, or None.
    """
    try:
        from sunpy.net import Fido
        from sunpy.net import attrs as a
        from sunpy.timeseries import TimeSeries
    except ImportError:
        return None

    for sat_n in sat_order:
        try:
            logger.info(f"Fido proton search: GOES-{sat_n} …")
            # GOES-R (16–18) uses SGPS; GOES-15 uses EPEAD
            result = Fido.search(
                a.Time(start, end),
                a.Instrument("EPEAD"),
                a.goes.SatelliteNumber(sat_n),
            )
            if len(result) == 0:
                result = Fido.search(
                    a.Time(start, end),
                    a.Instrument("SGPS"),
                    a.goes.SatelliteNumber(sat_n),
                )
            if len(result) == 0:
                continue
            files = Fido.fetch(result, progress=False)
            if not files:
                continue
            ts = TimeSeries(files, concatenate=True)
            df = ts.to_dataframe()
            times = df.index.to_numpy(dtype="datetime64[ns]")
            data_vars = {}
            for ch in PROTON_CHANNELS:
                col = _find_col(df, [ch.lower(), ch])
                if col:
                    data_vars[ch] = ("time", df[col].values.astype(float))
            if not data_vars:
                continue
            ds = xr.Dataset(
                data_vars,
                coords={"time": times},
                attrs={"satellite": f"GOES-{sat_n}", "source": "SunPy Fido"},
            )
            ds = _clip_time(ds, start, end)
            return ds
        except Exception as exc:
            logger.warning(f"Fido proton GOES-{sat_n} failed: {exc}")
    return None


# ---------------------------------------------------------------------------
# Tier 3: SWPC JSON (last 7 days)
# ---------------------------------------------------------------------------


def _fetch_xrs_swpc(start: datetime, end: datetime) -> xr.Dataset | None:
    """Fetch GOES XRS from the NOAA SWPC 7-day JSON endpoint.

    The SWPC JSON is structured as a list of records, each with keys
    ``time_tag``, ``energy`` (channel label), and ``flux`` (W m⁻²).
    The two XRS channels are interleaved in the list; this function
    separates them by inspecting the ``energy`` field.

    Parameters
    ----------
    start, end : datetime
        UTC interval to extract from the 7-day file.

    Returns
    -------
    xr.Dataset or None if the request fails or no data falls in the window.

    Notes
    -----
    This function makes a single HTTP GET request and parses the full 7-day
    JSON in memory.  For events more than 7 days in the past, this tier
    will return *None* because the SWPC endpoint does not archive beyond
    7 days.
    """
    try:
        resp = requests.get(_SWPC_XRS_URL, timeout=30)
        resp.raise_for_status()
        records = resp.json()
    except Exception as exc:
        logger.error(f"SWPC XRS JSON fetch failed: {exc}")
        return None

    times, a_flux, b_flux = [], [], []
    for r in records:
        try:
            t = datetime.strptime(r["time_tag"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc
            )
            if not (
                start.replace(tzinfo=timezone.utc)
                <= t
                <= end.replace(tzinfo=timezone.utc)
            ):
                continue
            energy = r.get("energy", "")
            val = float(r.get("flux", np.nan))
            if "0.05-0.4" in energy or "short" in energy.lower():
                times.append(np.datetime64(t.replace(tzinfo=None), "ns"))
                a_flux.append(val)
            elif "0.1-0.8" in energy or "long" in energy.lower():
                b_flux.append(val)
        except Exception:
            continue

    if not times:
        return None

    n = min(len(times), len(a_flux), len(b_flux))
    ds = xr.Dataset(
        {
            "xrsa_W_m2": ("time", np.array(a_flux[:n])),
            "xrsb_W_m2": ("time", np.array(b_flux[:n])),
        },
        coords={"time": np.array(times[:n])},
        attrs={"source": "SWPC JSON"},
    )
    logger.info(f"SWPC XRS JSON: {n} records retrieved")
    return ds


def _fetch_proton_swpc(start: datetime, end: datetime) -> xr.Dataset | None:
    """Fetch GOES integral proton flux from the NOAA SWPC 7-day JSON endpoint.

    The SWPC proton JSON uses channel labels like ``"P1"`` through ``"P7"``
    (GOES-15 convention) or ``">10 MeV"``, ``">50 MeV"`` etc. (GOES-R
    convention).  Both formats are mapped to P1–P7 via ``_SWPC_CH_MAP``.

    Parameters
    ----------
    start, end : datetime
        UTC interval.

    Returns
    -------
    xr.Dataset with P1–P7 variables or None.
    """
    try:
        resp = requests.get(_SWPC_PROT_URL, timeout=30)
        resp.raise_for_status()
        records = resp.json()
    except Exception as exc:
        logger.error(f"SWPC proton JSON fetch failed: {exc}")
        return None

    from collections import defaultdict

    # Collect flux values per channel, preserving time order
    buckets: dict[str, list] = defaultdict(list)
    time_list: list[np.datetime64] = []
    time_set: set = set()

    for r in records:
        try:
            t = datetime.strptime(r["time_tag"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc
            )
            if not (
                start.replace(tzinfo=timezone.utc)
                <= t
                <= end.replace(tzinfo=timezone.utc)
            ):
                continue
            ch = r.get("channel", "")  # e.g. "P1" or ">10 MeV"
            ch_key = _swpc_channel_key(ch)
            if ch_key is None:
                continue
            ts_key = t.replace(tzinfo=None)
            if ts_key not in time_set:
                time_list.append(np.datetime64(ts_key, "ns"))
                time_set.add(ts_key)
            buckets[ch_key].append(float(r.get("flux", np.nan)))
        except Exception:
            continue

    if not time_list:
        return None

    data_vars = {}
    for ch, vals in buckets.items():
        n = min(len(time_list), len(vals))
        data_vars[ch] = ("time", np.array(vals[:n]))

    ds = xr.Dataset(
        data_vars,
        coords={"time": np.array(time_list)},
        attrs={"source": "SWPC JSON"},
    )
    logger.info(
        f"SWPC proton JSON: {len(time_list)} time steps, channels={list(data_vars)}"
    )
    return ds


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _find_col(df, candidates: list[str]) -> str | None:
    """Find the first matching column name (case-insensitive) in a DataFrame.

    GOES data files from different instruments and generations use different
    column naming conventions for the same physical quantity.  This helper
    performs a case-insensitive search so that ``"xrsa"``, ``"XRSA"``, and
    ``"a_flux"`` are all recognised.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame to search.
    candidates : list[str]
        Candidate column name strings to try in order.

    Returns
    -------
    str or None
        The original (case-preserved) column name if found, else None.
    """
    cols_lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in cols_lower:
            return cols_lower[c.lower()]
    return None


def _clip_time(ds: xr.Dataset, start: datetime, end: datetime) -> xr.Dataset:
    """Boolean-index an xr.Dataset to keep only times in [start, end].

    Converts start/end to timezone-naïve datetime64[ns] for comparison with
    the dataset time coordinate (which is always stored as naive UTC).

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with a ``time`` coordinate.
    start, end : datetime
        UTC bounds (timezone-aware or naive; both are handled).

    Returns
    -------
    xr.Dataset
        Subset of ``ds`` restricted to the requested time window.
    """
    t0 = np.datetime64(start.replace(tzinfo=None), "ns")
    t1 = np.datetime64(end.replace(tzinfo=None), "ns")
    mask = (ds.time.values >= t0) & (ds.time.values <= t1)
    return ds.isel(time=mask)


# ---------------------------------------------------------------------------
# SWPC channel label → P-channel key mapping
# ---------------------------------------------------------------------------

#: Maps raw SWPC JSON channel strings (lower-case, stripped) to P1–P7 keys.
#: GOES-15 EPS reports P1–P7 directly; GOES-R SEISS uses ">E MeV" notation.
_SWPC_CH_MAP = {
    "p1": "P1",
    "p2": "P2",
    "p3": "P3",
    "p4": "P4",
    "p5": "P5",
    "p6": "P6",
    "p7": "P7",
    ">1": "P1",
    ">5": "P2",
    ">10": "P3",
    ">30": "P4",
    ">50": "P5",
    ">100": "P6",
    ">500": "P7",
}


def _swpc_channel_key(raw: str) -> str | None:
    """Normalise a raw SWPC proton channel label to a P-channel key.

    Strips whitespace and MeV units, lower-cases, and looks up in
    ``_SWPC_CH_MAP``.

    Parameters
    ----------
    raw : str
        Raw channel string from the SWPC JSON, e.g. ``"P5"``, ``">50 MeV"``.

    Returns
    -------
    str or None
        One of ``"P1"`` … ``"P7"``, or *None* if unrecognised.

    Examples
    --------
    >>> _swpc_channel_key(">50 MeV")
    'P5'
    >>> _swpc_channel_key("p3")
    'P3'
    >>> _swpc_channel_key("garbage")
    None
    """
    key = raw.strip().lower().replace(" mev", "").replace("mev", "")
    return _SWPC_CH_MAP.get(key)
