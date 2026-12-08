"""raidpy.goes — GOES satellite data pipeline (3-tier: cache → SunPy → SWPC JSON).

This sub-package retrieves GOES X-ray radiometer (XRS) and particle sensor
(P1–P7 integral proton flux) data via a three-tier fallback strategy:

Tier 1 — Local netCDF cache:
    ``~/.raidpy/cache/goes/<tag>.nc`` is returned immediately if present.
    Created automatically on the first successful download from Tier 2 or 3.

Tier 2 — SunPy Fido:
    Full historical GOES archive via the SunPy remote data providers.
    Supports GOES-8 through GOES-R (16/17/18).  Requires ``sunpy`` ≥ 5.0.

Tier 3 — SWPC JSON (last 7 days only):
    ``https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json``
    and the corresponding integral-proton endpoint.  No authentication needed.

Public API
----------
``fetch_xrs(start, end, ...)``
    Returns ``xr.Dataset`` with ``xrsa_W_m2`` and ``xrsb_W_m2`` [W m⁻²].
    Used by ``Euvac.from_goes_dataset()`` to inject time-resolved X-ray flux
    into the 37-bin EUVAC spectrum (bins 35 and 36).

``fetch_proton(start, end, ...)``
    Returns ``xr.Dataset`` with ``P1``–``P7`` integral proton flux
    [cm⁻² s⁻¹ sr⁻¹].  Used by ``compute_pca()`` for PCA events.

Examples
--------
::

    from datetime import datetime
    from raidpy.goes import fetch_xrs, fetch_proton

    xrs   = fetch_xrs(datetime(2015, 3, 11, 16, 0),
                      datetime(2015, 3, 11, 17, 0))
    prot  = fetch_proton(datetime(2017, 9, 10), datetime(2017, 9, 12))
    print(f"Peak SXR: {float(xrs['xrsb_W_m2'].max()):.2e} W/m²")
"""

from raidpy.goes.fetcher import fetch_proton, fetch_xrs

__all__ = ["fetch_xrs", "fetch_proton"]
