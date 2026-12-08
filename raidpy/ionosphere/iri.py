"""iri.py — IRI-2016/2020 wrapper via PyIRI (sh_library).

Provides ``IRI2d`` for evaluating IRI electron density profiles at one or
many (lat, lon) points on a common altitude grid, using
``PyIRI.sh_library.IRI_density_1day`` directly.

Key design decisions (aligned with hfpytrace.density.iri)
----------------------------------------------------------
* **scipy shim** — some PyIRI builds ship without
  ``scipy.special.assoc_legendre_p``; the shim in ``_import_pyiri_sh()``
  injects a ``lpmv``-based fallback so the import always succeeds.
* **vectorized first, per-point fallback** — ``IRI_density_1day`` accepts
  arrays of (lat, lon) which is fast; if the returned array shape is
  ambiguous (PyIRI version differences), we fall back to one call per point
  and interpolate if needed.
* **single-point convenience** — ``IRI2d.compute()`` wraps the machinery for
  the common single-(lat,lon) case and returns the raidpy output dict.

Output dict keys (all arrays shape ``(nalt,)``, densities in m⁻³, temps in K)
-------------------------------------------------------------------------------
edens   Ne electron density
ntemp   Tn neutral temperature (from IRI; MSIS preferred for chemistry)
itemp   Ti ion temperature
etemp   Te electron temperature
o       O⁺  density
h       H⁺  density
he      He⁺ density
o2      O₂⁺ density
no      NO⁺ density
cluster cluster-ion density

References
----------
Bilitza, D., et al. (2022). Reviews of Geophysics, 60, e2022RG000792.
"""

from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np

# ---------------------------------------------------------------------------
# PyIRI import with scipy compatibility shim
# ---------------------------------------------------------------------------


def _import_pyiri_sh():
    """Import PyIRI.sh_library, injecting an assoc_legendre_p shim if needed."""
    try:
        import scipy.special as ss

        if not hasattr(ss, "assoc_legendre_p"):

            def _assoc_legendre_p(n, m, z):
                n_arr = np.atleast_1d(np.asarray(n, dtype=int))
                m_arr = np.atleast_1d(np.asarray(m, dtype=int))
                z_arr = np.asarray(z, dtype=float)
                out = np.empty((m_arr.size, n_arr.size) + z_arr.shape, dtype=float)
                for i, mi in enumerate(m_arr):
                    for j, nj in enumerate(n_arr):
                        out[i, j, ...] = ss.lpmv(int(mi), int(nj), z_arr)
                return out

            ss.assoc_legendre_p = _assoc_legendre_p
    except Exception:
        pass

    try:
        from PyIRI import sh_library as sh
    except ModuleNotFoundError as exc:
        raise ImportError(
            "PyIRI is required for raidpy.ionosphere.iri. "
            "Install it with: pip install PyIRI"
        ) from exc
    return sh


# ---------------------------------------------------------------------------
# Output-shape normalisation helper
# ---------------------------------------------------------------------------


def _dens_to_points_by_alt(den_raw, npts: int, nalt: int) -> np.ndarray | None:
    """Coerce PyIRI density output to shape (npts, nalt).

    Returns None if the shape cannot be resolved (triggers per-point fallback).
    """
    den = np.asarray(den_raw, dtype=float)
    if den.size == 0:
        return None
    s = np.squeeze(den)
    if s.ndim == 1:
        if s.size == nalt and npts == 1:
            return s.reshape(1, nalt)
        if s.size == npts and nalt == 1:
            return s.reshape(npts, 1)
        return None
    if s.ndim == 2:
        if s.shape == (npts, nalt):
            return s
        if s.shape == (nalt, npts):
            return s.T
        return None
    if s.size == npts * nalt:
        return s.reshape(npts, nalt)
    return None


# ---------------------------------------------------------------------------
# Core PyIRI caller (vectorized with per-point fallback)
# ---------------------------------------------------------------------------


def _pyiri_profiles_vectorized(
    time: datetime,
    alts: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    f107: float,
    foF2_coeff: str,
    hmF2_model: str,
    coord: str,
) -> np.ndarray:
    """Call IRI_density_1day for multiple (lat, lon) points.

    Returns electron density in **m⁻³**, shape ``(npts, nalt)``.
    Falls back to per-point evaluation when the vectorized output shape is
    ambiguous (differences between PyIRI versions).
    """
    sh = _import_pyiri_sh()
    ts = time if isinstance(time, datetime) else datetime.fromisoformat(str(time))
    ut_hours = (
        float(ts.hour)
        + float(ts.minute) / 60.0
        + (float(ts.second) + float(ts.microsecond) * 1e-6) / 3600.0
    )
    lats = np.asarray(lats, dtype=float).ravel()
    lons = np.asarray(lons, dtype=float).ravel()
    alts = np.asarray(alts, dtype=float).ravel()
    if lats.size != lons.size:
        raise ValueError("lats and lons must have same size")
    npts = int(lats.size)
    nalt = int(alts.size)

    out = sh.IRI_density_1day(
        int(ts.year),
        int(ts.month),
        int(ts.day),
        np.array([ut_hours], dtype=float),
        lons,
        lats,
        alts,
        float(f107),
        coeff_dir=None,
        foF2_coeff=foF2_coeff,
        hmF2_model=hmF2_model,
        coord=coord,
    )
    # IRI_density_1day returns a tuple; Ne is the last element.
    den = _dens_to_points_by_alt(out[-1], npts=npts, nalt=nalt)
    if den is not None:
        return den  # m⁻³, shape (npts, nalt)

    # Fallback: evaluate one point at a time
    out_pts = np.zeros((npts, nalt), dtype=float)
    for i in range(npts):
        out_i = sh.IRI_density_1day(
            int(ts.year),
            int(ts.month),
            int(ts.day),
            np.array([ut_hours], dtype=float),
            np.array([float(lons[i])], dtype=float),
            np.array([float(lats[i])], dtype=float),
            alts,
            float(f107),
            coeff_dir=None,
            foF2_coeff=foF2_coeff,
            hmF2_model=hmF2_model,
            coord=coord,
        )
        den_i = np.asarray(out_i[-1], dtype=float).squeeze().ravel()
        if den_i.size != nalt:
            z_model = np.linspace(float(alts[0]), float(alts[-1]), den_i.size)
            den_i = np.interp(alts, z_model, den_i)
        out_pts[i, :] = den_i
    return out_pts


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------


class IRI2d:
    """IRI electron density (and temperatures) on a 1-D altitude grid.

    Uses ``PyIRI.sh_library.IRI_density_1day`` with a vectorized call and
    automatic per-point fallback for robustness across PyIRI versions.

    The class is stateless; ``compute()`` can be called multiple times.

    Parameters
    ----------
    f107 : float
        Daily F10.7 solar flux index (sfu).  Default 150 (moderate activity).
    foF2_coeff : str
        Coefficient set for the F2-layer critical frequency: ``"CCIR"``
        (default) or ``"URSI"``.
    hmF2_model : str
        Model for the F2-layer peak height: ``"SHU2015"`` (default) or
        ``"BSE1979"``.
    coord : str
        Input coordinate system: ``"GEO"`` (default) or ``"MAG"``.

    Examples
    --------
    ::

        from datetime import datetime
        import numpy as np
        from raidpy.ionosphere.iri import IRI2d

        alts = np.arange(60.0, 121.0, 1.0)
        data = IRI2d(f107=120.0).compute(datetime(2015, 3, 11, 16, 0), alts, 45.4, -75.5)
        print(data["edens"].max())   # peak Ne in m⁻³
    """

    def __init__(
        self,
        f107: float = 150.0,
        foF2_coeff: str = "CCIR",
        hmF2_model: str = "SHU2015",
        coord: str = "GEO",
    ) -> None:
        self.f107 = float(f107)
        self.foF2_coeff = str(foF2_coeff)
        self.hmF2_model = str(hmF2_model)
        self.coord = str(coord)

    def compute(
        self,
        date: datetime,
        alts_km: np.ndarray,
        lat: float,
        lon: float,
    ) -> dict:
        """Evaluate IRI at a single geographic point.

        Parameters
        ----------
        date : datetime
            UTC evaluation time.
        alts_km : np.ndarray
            Altitude grid in km, shape ``(nalt,)``.  Valid IRI range: 60–2000 km.
        lat : float
            Geographic latitude [degrees north].
        lon : float
            Geographic longitude [degrees east].

        Returns
        -------
        dict
            Keys: ``edens``, ``ntemp``, ``itemp``, ``etemp``, ``o``, ``h``,
            ``he``, ``o2``, ``no``, ``cluster``.  All arrays shape ``(nalt,)``
            in m⁻³ (densities) or K (temperatures).  IRI fill values (< 0)
            are clamped to 0.

        Notes
        -----
        Temperature output (Te, Ti, Tn) requires a second PyIRI call via the
        high-level ``PyIRI.IRI()`` xarray API, because ``IRI_density_1day``
        only returns electron density.  If that call fails, temperatures fall
        back to a simple empirical profile.
        """
        alts_km = np.asarray(alts_km, dtype=float)
        nalt = alts_km.size

        # --- Electron density via low-level sh_library call ---
        ne_m3 = _pyiri_profiles_vectorized(
            time=date,
            alts=alts_km,
            lats=np.array([float(lat)]),
            lons=np.array([float(lon)]),
            f107=self.f107,
            foF2_coeff=self.foF2_coeff,
            hmF2_model=self.hmF2_model,
            coord=self.coord,
        )[
            0
        ]  # (nalt,) m⁻³
        ne_m3 = np.maximum(ne_m3, 0.0)

        # --- Temperatures via high-level PyIRI.IRI() ---
        Te, Ti, Tn = self._fetch_temperatures(date, alts_km, lat, lon)

        # --- Ion fractions: attempt IRI xarray API ---
        ions = self._fetch_ion_fractions(date, alts_km, lat, lon, ne_m3)

        out = {
            "edens": ne_m3,
            "ntemp": Tn,
            "itemp": Ti,
            "etemp": Te,
            "o": ions.get("nO+", np.zeros(nalt)),
            "h": ions.get("nH+", np.zeros(nalt)),
            "he": ions.get("nHe+", np.zeros(nalt)),
            "o2": ions.get("nO2+", np.zeros(nalt)),
            "no": ions.get("nNO+", np.zeros(nalt)),
            "cluster": ions.get("nCluster+", np.zeros(nalt)),
        }
        for k, v in out.items():
            if isinstance(v, np.ndarray):
                out[k] = np.maximum(v, 0.0)
        return out

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_temperatures(
        self,
        date: datetime,
        alts_km: np.ndarray,
        lat: float,
        lon: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (Te, Ti, Tn) from PyIRI.IRI() xarray API; fall back if unavailable.

        On failure this warns (RuntimeWarning) and sets
        ``self.temperatures_are_fallback = True``.  The fallback is
        Te = Ti = Tn, which is the physical D/E-region state below ~100 km
        and a lower bound for Te above ~110 km.  It replaces an earlier
        linear Te ramp (200 K at 60 km -> 1500 K) that was physically wrong
        in the D-region (Te ~ 650 K at 90 km vs Tn ~ 190 K) and inflated
        Schunk-Nagy collision frequencies by 2.5-4x there.
        """
        self.temperatures_are_fallback = False
        try:
            import PyIRI as pyiri

            result = pyiri.IRI(date, alts_km.tolist(), lat, lon)
            Te = np.asarray(result["Te"].values, dtype=float)
            Ti = np.asarray(result["Ti"].values, dtype=float)
            Tn = np.asarray(result["Tn"].values, dtype=float)
            return Te, Ti, Tn
        except Exception as exc:
            self.temperatures_are_fallback = True
            warnings.warn(
                f"IRI temperatures unavailable ({type(exc).__name__}: {exc}); "
                "using Te = Ti = Tn.  Valid in the D/E region (< ~100 km); "
                "Te is underestimated above ~110 km.",
                RuntimeWarning,
                stacklevel=2,
            )
            Tn = np.maximum(
                250.0 - 50.0 * np.exp(-((alts_km - 85.0) ** 2) / 200.0), 150.0
            )
            return Tn.copy(), Tn.copy(), Tn

    def _fetch_ion_fractions(
        self,
        date: datetime,
        alts_km: np.ndarray,
        lat: float,
        lon: float,
        ne_m3: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return ion-species densities in m⁻³ from PyIRI xarray API.

        Returns an empty dict on failure; ``compute()`` fills missing species
        with zeros.
        """
        try:
            import PyIRI as pyiri

            result = pyiri.IRI(date, alts_km.tolist(), lat, lon)
            out: dict[str, np.ndarray] = {}
            for key in ("nO+", "nH+", "nHe+", "nO2+", "nNO+", "nCluster+", "nN+"):
                if key in result:
                    frac = np.asarray(result[key].values, dtype=float)
                    out[key] = frac * ne_m3  # fraction → m⁻³
            return out
        except Exception:
            return {}
