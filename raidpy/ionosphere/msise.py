"""msise.py — NRLMSIS 2.0 neutral atmosphere wrapper via ``pymsis``.

The NRLMSIS 2.0 model provides empirical profiles of neutral atmospheric
composition and temperature.  In raidpy, MSIS output supplies:

* Neutral number densities (N₂, O₂, O, He, H, Ar, NO) for the Chapman
  optical-depth integral and D-region rate constants.
* Neutral temperature Tn(h) for pressure scale heights and collision rates.

Reference
---------
Emmert, J. T., et al. (2021). NRLMSIS 2.0: A whole-atmosphere empirical model
of temperature and neutral species densities. *Earth and Space Science*, 8,
e2020EA001321. https://doi.org/10.1029/2020EA001321
"""

from __future__ import annotations

from datetime import datetime

import numpy as np


class MSISE2d:
    """Run NRLMSIS 2.0 over a 1-D altitude grid at a single geographic point.

    The class is stateless; ``compute()`` can be called multiple times.

    Output dictionary
    -----------------
    All number densities in **m⁻³**; temperatures in **K**.

    +----------+--------------------------------------------------+
    | Key      | Description                                      |
    +==========+==================================================+
    | nn       | Total neutral number density (sum of species)    |
    +----------+--------------------------------------------------+
    | N2       | Molecular nitrogen N₂                            |
    +----------+--------------------------------------------------+
    | O2       | Molecular oxygen O₂                              |
    +----------+--------------------------------------------------+
    | O        | Atomic oxygen O                                  |
    +----------+--------------------------------------------------+
    | He       | Helium He                                        |
    +----------+--------------------------------------------------+
    | H        | Atomic hydrogen H                                |
    +----------+--------------------------------------------------+
    | Ar       | Argon Ar                                         |
    +----------+--------------------------------------------------+
    | N        | Atomic nitrogen N                                |
    +----------+--------------------------------------------------+
    | O_Anomalous | Anomalous oxygen (exosphere)                 |
    +----------+--------------------------------------------------+
    | NO       | Nitric oxide NO (from pymsis column index 9)    |
    +----------+--------------------------------------------------+
    | t_nn     | Neutral temperature at each altitude [K]         |
    +----------+--------------------------------------------------+
    | Tn       | Alias of ``t_nn`` (identical array)              |
    +----------+--------------------------------------------------+

    Notes
    -----
    ``pymsis`` returns SI units (m⁻³) natively.  No CGS conversion is needed.
    Negative fill values are clamped to 0.

    Examples
    --------
    ::

        from datetime import datetime
        import numpy as np
        from raidpy.ionosphere.msise import MSISE2d

        alts = np.arange(60.0, 121.0, 1.0)
        data = MSISE2d().compute(datetime(2015, 3, 11, 16, 0), alts, 45.4, -75.5)
        print(data["N2"][20])   # N₂ density at 80 km, m⁻³
    """

    def compute(
        self,
        date: datetime,
        alts_km: np.ndarray,
        lat: float,
        lon: float,
    ) -> dict:
        """Evaluate NRLMSIS 2.0 at a given time, altitude grid, and location.

        Parameters
        ----------
        date : datetime
            UTC date and time.  MSIS internally derives F10.7 and Ap from
            tabulated solar-geomagnetic indices for this date.
        alts_km : np.ndarray
            1-D array of altitudes in kilometres (valid range 0–1000 km).
        lat : float
            Geographic latitude in decimal degrees, −90° to +90°.
        lon : float
            Geographic longitude in decimal degrees (east positive).
        Returns
        -------
        dict
            Mapping of species name → np.ndarray of shape (len(alts_km),).
            All values are non-negative.

        Notes
        -----
        ``pymsis.calculate()`` signature::

            pymsis.calculate(date, lon, lat, alts_km, geomagnetic_activity=-1)

        The ``geomagnetic_activity=-1`` flag tells pymsis to look up the
        daily Ap index from its internal tabulation rather than accepting a
        user-supplied value.

        ``pymsis`` output column order (version ≥ 0.7)::

            [total_mass, N2, O2, O, He, H, Ar, N, O_anomalous, NO, Tn]

        Shape of the returned array from pymsis: ``(1, nalt, 11)``.
        We index ``[0]`` to collapse the leading singleton dimension.
        """
        import pymsis

        out_arr = pymsis.calculate(date, lon, lat, alts_km, geomagnetic_activity=-1)
        # pymsis output shape varies by version: (nalt, 11), (1, nalt, 11),
        # or (1, 1, 1, nalt, 11). Squeeze all leading singleton dims.
        data = np.squeeze(out_arr)
        if data.ndim == 1:
            data = data[np.newaxis, :]  # single-altitude edge case → (1, 11)
        # data is now (nalt, 11)

        # --- Extract species columns (pymsis ≥ 0.7 column order) ---
        # Column 0: total mass density (kg/m³) — not used, we sum species instead
        N2 = data[:, 1]  # molecular nitrogen, m⁻³
        O2 = data[:, 2]  # molecular oxygen, m⁻³
        O = data[:, 3]  # noqa: E741  atomic oxygen, m⁻³
        He = data[:, 4]  # helium, m⁻³
        H = data[:, 5]  # atomic hydrogen, m⁻³
        Ar = data[:, 6]  # argon, m⁻³
        N = data[:, 7]  # atomic nitrogen, m⁻³
        O_an = data[:, 8]  # anomalous oxygen (hot O in exosphere), m⁻³
        NO = data[:, 9]  # nitric oxide, m⁻³
        Tn = data[:, 10]  # temperature, K

        # Clamp negative fill values and NaN to 0 for each species first.
        # pymsis returns NaN for H, N, NO below ~80 km (absent from model grid).
        def _clean(a):
            a = np.asarray(a, dtype=float)
            a[~np.isfinite(a)] = 0.0
            a[a < 0.0] = 0.0
            return a

        N2, O2, O, He, H, Ar, N, O_an, NO, Tn = (
            _clean(x) for x in (N2, O2, O, He, H, Ar, N, O_an, NO, Tn)
        )

        # Total neutral number density recomputed from cleaned species arrays.
        nn_total = N2 + O2 + O + He + H + Ar + N + NO

        result = {
            "nn": nn_total,
            "N2": N2,
            "O2": O2,
            "O": O,
            "He": He,
            "H": H,
            "Ar": Ar,
            "N": N,
            "O_Anomalous": O_an,
            "NO": NO,
            "t_nn": Tn,  # keep legacy key
            "Tn": Tn,  # preferred key used throughout raidpy
        }

        return result
