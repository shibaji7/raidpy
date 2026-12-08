"""euvac.py — EUVAC+ 37-bin solar EUV/UV irradiance model with GOES X-ray injection.

The EUVAC (EUV Flux Model for Aeronomic Calculations) model provides a
physics-based estimate of the solar EUV and UV spectral irradiance from
50 nm down to 0.5 Å (0.05 nm), binned into 37 spectral intervals.  The
model uses the daily F10.7 solar radio flux index as its primary activity
proxy.

Model equations
---------------
The quiet-sun spectrum is scaled by F10.7 following Richards, Fennelly &
Torr (1994):

    P = (F10.7d + F10.7a) / 2

    I(λ, P) = I_ref(λ) × max(0.8, 1 + A(λ) × (P − 80))

where:

* ``F10.7d`` — daily 10.7 cm solar radio flux [sfu]
* ``F10.7a`` — 81-day centered average F10.7 [sfu]
* ``I_ref``  — reference quiet-sun photon flux at each bin [photon m⁻² s⁻¹]
* ``A``      — empirically derived A-factor for each bin (``AFAC`` array)
* The floor of 0.8 × I_ref applies when P < 80 sfu (very low solar activity)

GOES X-ray injection (bins 35 and 36)
--------------------------------------
For solar flares, the EUVAC empirical scaling fails to capture the rapid
increase in hard and soft X-ray flux.  The two highest-energy bins are
therefore replaced by time-resolved GOES XRS observations:

    bin 35 (SXR, 0.40–0.80 nm):  I[35] = F_XRSB / (h·c/λ_XRSB)
    bin 36 (HXR, 0.05–0.40 nm):  I[36] = F_XRSA / (h·c/λ_XRSA)

Note: bin 35 spans WAVE1[35]=4 Å to WAVE2[35]=8 Å (0.40–0.80 nm), which
overlaps the GOES XRS-B (SXR) channel (0.1–0.8 nm).  Bin 36 spans
WAVE1[36]=0.5 Å to WAVE2[36]=4 Å (0.05–0.40 nm), matching the XRS-A (HXR)
channel (0.05–0.4 nm).  The assignments are therefore XRSB→bin35, XRSA→bin36.

where F_XRSA and F_XRSB are the GOES short- and long-channel irradiances
in W m⁻², and the denominator is the photon energy (J) at the channel
central wavelength (λ_XRSA = 0.175 nm, λ_XRSB = 0.45 nm).

This injection makes the EUVAC spectrum respond in real time to flare
evolution observed by GOES, which is the key step that allows raidpy to
reproduce the temporal shape of shortwave fadeout events.

Spectral bins (37 total)
-------------------------
Bins 0–33: UV / EUV range (1750 Å → 8 Å), from Richards et al. (1994) Table 1.
Bin 34:    Hard X-ray, 4–18 Å (0.4–1.8 nm)
Bin 35:    Soft X-ray, 4–8 Å = 0.40–0.80 nm (SXR / GOES XRS-B channel) — GOES-injected
Bin 36:    Hard X-ray, 0.5–4 Å = 0.05–0.40 nm (HXR / GOES XRS-A channel) — GOES-injected

Cross-section tables (``XSEC_ABS``)
-------------------------------------
Photo-absorption cross-sections [m²] for 7 neutral species (O, O₂, N₂, NO,
CO, CO₂, H₂O) at each of the 37 wavelength bins.  These are taken from
Richards et al. (1994) Table 2 and subsequently used by ``chapman.py`` to
compute the optical depth τ(λ,h) in the Chapman production rate integral.

Secondary ionisation efficiency (``ETA``)
------------------------------------------
Each absorbed EUV photon can create additional ion pairs via Auger emission
and secondary photoelectron cascading.  The efficiency η(λ) [ion pairs per
photon] rises steeply at short wavelengths (hard X-ray bins have η > 100).
These values follow Schunk & Nagy (2018), Table 9.3.

Branching ratios (``BR_VALUES``)
----------------------------------
Photon absorption produces different ion or dissociation products depending
on the wavelength.  The branching ratios describe what fraction of absorption
events in each bin lead to each product (O₂⁺, O⁺ (⁴S, ²D, ²P), N₂⁺, etc.).
Ratios sum to ≤ 1 per bin (the remainder is neutral dissociation).

Usage
-----
::

    from raidpy.irradiance.euvac import Euvac
    import numpy as np

    # Quiet-sun spectrum for a moderate F10.7 day
    ev = Euvac(f107d=120.0, f107a=110.0)
    print(ev.flux.shape)   # (37,)

    # Flare spectrum with GOES XRS injection
    from raidpy.goes.fetcher import fetch_xrs
    from datetime import datetime

    xrs = fetch_xrs(datetime(2015, 3, 11, 16, 0),
                    datetime(2015, 3, 11, 16, 30))
    ev_flare = Euvac(f107d=120.0, f107a=110.0, xrs_dataset=xrs)
    # ev_flare.flux[35] is now the GOES-derived HXR photon flux

    # Time-series flux array (ntime, 37) with per-minute GOES injection
    times  = xrs.time.values
    flux_ts = Euvac.from_goes_dataset(120.0, 110.0, xrs, times=times)
    print(flux_ts.shape)   # (ntime, 37)

References
----------
Richards, P. G., Fennelly, J. A., & Torr, D. G. (1994). EUVAC: A solar EUV
flux model for aeronomic calculations. *Journal of Geophysical Research*,
99(A5), 8981–8992.  https://doi.org/10.1029/94JA00518

Schunk, R. W., & Nagy, A. F. (2018). *Ionospheres: Physics, Plasma Physics,
and Chemistry* (2nd ed.). Cambridge University Press.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import xarray as xr

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

#: Planck constant [J·s]
_H = 6.626e-34

#: Speed of light in vacuum [m/s]
_C = 2.9979e8

# GOES XRS channel central wavelengths used for W m⁻² → photon m⁻² s⁻¹ conversion.
# The mid-point approximation introduces < 2% error relative to integrating
# a Planck spectrum across the band.
_LAM_XRSA = 0.175e-9  # 0.05–0.40 nm mid-point (HXR channel)
_LAM_XRSB = 0.45e-9  # 0.10–0.80 nm mid-point (SXR channel)

#: Photon energy [J] for the GOES XRS-A channel (HXR)
_E_XRSA = _H * _C / _LAM_XRSA

#: Photon energy [J] for the GOES XRS-B channel (SXR)
_E_XRSB = _H * _C / _LAM_XRSB


# ---------------------------------------------------------------------------
# 37-bin spectral data (ported verbatim from legacy euvac.py / RAID model)
# ---------------------------------------------------------------------------

#: Wavelength bin lower edges [m] — originally in Angström, converted to SI.
#: Bins are not contiguous; some ranges overlap or are replicated for species
#: with different ionisation thresholds (e.g. bins 19/20 both cover 913–975 Å).
WAVE1 = (
    np.array(
        [
            1700.00,
            1650.00,
            1600.00,
            1550.00,
            1500.00,
            1450.00,
            1400.00,
            1350.00,
            1300.00,
            1250.00,
            1200.00,
            1215.67,
            1150.00,
            1100.00,
            1050.00,
            1027.00,
            987.00,
            975.00,
            913.00,
            913.00,
            913.00,
            798.00,
            798.00,
            798.00,
            650.00,
            650.00,
            540.00,
            320.00,
            290.00,
            224.00,
            155.00,
            70.00,
            32.00,
            18.00,
            8.00,
            4.00,
            0.50,
        ]
    )
    * 1e-10
)  # Å → m

#: Wavelength bin upper edges [m].
WAVE2 = (
    np.array(
        [
            1750.00,
            1700.00,
            1650.00,
            1600.00,
            1550.00,
            1500.00,
            1450.00,
            1400.00,
            1350.00,
            1300.00,
            1250.00,
            1215.67,
            1200.00,
            1150.00,
            1100.00,
            1050.00,
            1027.00,
            987.00,
            975.00,
            975.00,
            975.00,
            913.00,
            913.00,
            913.00,
            798.00,
            798.00,
            650.00,
            540.00,
            320.00,
            290.00,
            224.00,
            155.00,
            70.00,
            32.00,
            18.00,
            8.00,
            4.00,
        ]
    )
    * 1e-10
)  # Å → m

#: Reference quiet-sun spectrum [photon m⁻² s⁻¹] at F10.7 = 80 sfu.
#: Originally reported in photon cm⁻² s⁻¹; converted by × 10⁴.
#: The Lyman-α line (bin 11, 1215.67 Å) dominates the UV at ~4 × 10¹⁵ m⁻² s⁻¹.
REFERENCE = (
    np.array(
        [
            3.397e11,
            1.998e11,
            1.055e11,
            7.260e10,
            5.080e10,
            2.802e10,
            1.824e10,
            1.387e10,
            2.659e10,
            7.790e09,
            1.509e10,
            3.940e11,
            8.399e09,
            3.200e09,
            3.298e09,
            4.235e09,
            4.419e09,
            4.482e09,
            7.156e08,
            1.028e09,
            3.818e08,
            8.448e08,
            3.655e09,
            2.364e09,
            1.142e09,
            1.459e09,
            4.830e09,
            2.861e09,
            8.380e09,
            4.342e09,
            5.612e09,
            1.270e09,
            5.326e08,
            2.850e07,
            2.000e06,
            1.000e04,
            5.010e01,
        ]
    )
    * 1e4
)  # cm⁻² s⁻¹ → m⁻² s⁻¹

#: EUVAC A-factor coefficients (dimensionless) per wavelength bin.
#: Encodes how strongly each spectral bin scales with solar activity.
#: Short-wavelength (hard X-ray) bins have very large A-factors (up to 0.62),
#: meaning they increase dramatically during flares and elevated F10.7.
AFAC = np.array(
    [
        5.937e-04,
        6.089e-04,
        1.043e-03,
        1.125e-03,
        1.531e-03,
        1.202e-03,
        1.873e-03,
        2.632e-03,
        2.877e-03,
        2.610e-03,
        3.739e-03,
        4.230e-03,
        2.541e-03,
        2.099e-03,
        3.007e-03,
        4.825e-03,
        5.021e-03,
        3.950e-03,
        4.422e-03,
        4.955e-03,
        4.915e-03,
        5.437e-03,
        5.261e-03,
        5.310e-03,
        3.680e-03,
        5.719e-03,
        5.857e-03,
        1.458e-02,
        7.059e-03,
        2.575e-02,
        1.433e-02,
        9.182e-03,
        1.343e-02,
        6.247e-02,
        2.000e-01,
        3.710e-01,
        6.240e-01,
    ]
)

# ---------------------------------------------------------------------------
# Photo-absorption cross-sections [m²] for D-region neutral species
# (37 bins × 7 species, from Richards et al. 1994 Table 2)
# ---------------------------------------------------------------------------

#: Ionisation threshold wavelengths [m] per species.
#: Photons with λ > threshold cannot ionise the species.
ION_THRESH = {
    "O2": 102.8e-9,
    "O": 91.03e-9,
    "N2": 79.58e-9,
    "NO": 133.8e-9,
    "CO": 88.49e-9,
    "H2O": 98.42e-9,
    "CO2": 90.04e-9,
}

#: Photo-absorption cross-sections [m²] at each of the 37 wavelength bins.
#: Values are in units of 10⁻²² m² (i.e., the stored floats are multiplied
#: by 1e-22 to get SI cross-sections).  Zero entries indicate the photon
#: energy is below the ionisation threshold of that species at that bin.
XSEC_ABS: dict[str, np.ndarray] = {
    "O": np.array(
        [
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            3.79e00,
            4.10e00,
            3.00e00,
            4.79e00,
            8.52e00,
            1.31e01,
            1.07e01,
            7.72e00,
            6.02e00,
            3.78e00,
            1.32e00,
            3.25e-01,
            1.05e-01,
            1.13e-01,
            1.70e-02,
            2.27e-03,
        ]
    )
    * 1e-22,
    "O2": np.array(
        [
            5.00e-01,
            1.50e00,
            3.40e00,
            6.00e00,
            1.00e01,
            1.30e01,
            1.50e01,
            1.20e01,
            2.20e00,
            4.00e-01,
            1.30e01,
            1.00e-02,
            1.40e00,
            4.00e-01,
            1.00e00,
            1.15e00,
            1.63e00,
            1.87e01,
            3.25e01,
            1.44e01,
            1.34e01,
            1.33e01,
            1.09e01,
            1.05e01,
            2.49e01,
            2.36e01,
            2.70e01,
            2.03e01,
            1.68e01,
            1.32e01,
            7.63e00,
            2.63e00,
            6.46e-01,
            2.10e-01,
            2.25e-01,
            3.40e-02,
            4.54e-03,
        ]
    )
    * 1e-22,
    "N2": np.array(
        [
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            2.55e00,
            1.15e02,
            1.44e01,
            2.18e00,
            7.17e01,
            1.31e01,
            2.14e00,
            5.45e01,
            2.30e01,
            2.31e01,
            1.97e01,
            1.17e01,
            9.94e00,
            5.09e00,
            1.53e00,
            3.46e-01,
            1.14e00,
            1.41e-01,
            2.01e-02,
            2.53e-03,
        ]
    )
    * 1e-22,
    "NO": np.array(
        [
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            1.85e00,
            2.04e00,
            2.04e00,
            0.00e00,
            2.41e00,
            3.70e00,
            6.48e00,
            3.70e00,
            7.82e00,
            1.98e01,
            2.41e01,
            2.41e01,
            2.41e01,
            1.55e01,
            1.55e01,
            1.55e01,
            1.36e01,
            1.40e01,
            2.00e01,
            2.02e01,
            2.30e01,
            2.40e01,
            2.22e01,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
        ]
    )
    * 1e-22,
    "CO": np.array(
        [
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            1.92e00,
            3.53e00,
            5.48e00,
            8.02e00,
            1.00e01,
            1.17e01,
            1.10e01,
            1.25e01,
            1.25e01,
            1.54e01,
            1.47e01,
            1.95e01,
            2.01e01,
            2.01e01,
            2.01e01,
            2.18e01,
            2.18e01,
            2.18e01,
            2.23e01,
            2.22e01,
            2.38e01,
            1.86e01,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
        ]
    )
    * 1e-22,
    "CO2": np.array(
        [
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            4.42e00,
            7.51e00,
            1.10e01,
            1.50e01,
            1.79e01,
            2.12e01,
            2.00e01,
            2.34e01,
            2.34e01,
            2.57e01,
            2.49e01,
            2.83e01,
            2.93e01,
            2.93e01,
            2.93e01,
            3.21e01,
            3.21e01,
            3.21e01,
            3.20e01,
            2.57e01,
            3.36e01,
            2.02e01,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
        ]
    )
    * 1e-22,
    "H2O": np.array(
        [
            5.00e00,
            5.00e00,
            5.00e00,
            3.00e00,
            1.50e00,
            8.00e-01,
            8.00e-01,
            1.10e00,
            5.00e00,
            8.00e00,
            8.00e00,
            0.00e00,
            4.44e00,
            4.44e00,
            4.44e00,
            1.41e01,
            2.46e01,
            1.10e01,
            1.85e01,
            1.85e01,
            1.85e01,
            2.36e01,
            2.36e01,
            2.36e01,
            3.98e01,
            2.33e01,
            2.28e01,
            2.45e01,
            2.22e01,
            1.91e01,
            1.11e01,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
            0.00e00,
        ]
    )
    * 1e-22,
}

# ---------------------------------------------------------------------------
# Secondary ionisation efficiencies η [ion pairs / photon] per bin per species
# (Schunk & Nagy 2018, Table 9.3)
# ---------------------------------------------------------------------------

#: Secondary ionisation efficiency η(λ) for major species.
#: η = 0 for bins below the K-shell ionisation threshold (~1 keV);
#: η rises steeply at hard X-ray bins (35–36) due to Auger cascading.
ETA: dict[str, np.ndarray] = {
    "N2": np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.031,
            0.178,
            0.361,
            0.933,
            2.859,
            7.789,
            10.834,
            32.162,
            80.880,
            342.66,
        ]
    ),
    "O": np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.127,
            0.418,
            0.694,
            1.092,
            2.192,
            4.995,
            71.378,
            23.562,
            50.593,
            217.12,
        ]
    ),
    "O2": np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.024,
            0.105,
            0.242,
            0.579,
            1.613,
            4.271,
            59.953,
            20.290,
            50.156,
            210.83,
        ]
    ),
    "NO": np.zeros(37),
    "CO": np.zeros(37),
    "CO2": np.zeros(37),
    "H2O": np.zeros(37),
}

# ---------------------------------------------------------------------------
# Branching ratios: fraction of absorption events per bin producing each product
# (Richards et al. 1994; sums to ≤ 1 per bin; remainder is neutral dissociation)
# ---------------------------------------------------------------------------

#: Sub-type product labels per species.
BR_SUB_TYPES: dict[str, list[str]] = {
    "O2": ["O2+", "D1", "Dissoc"],
    "N2": ["N2+", "N1", "Dissoc"],
    "O": ["4S", "2D", "2P"],
    "NO": ["NO"],
    "CO": ["CO"],
    "CO2": ["CO2"],
    "H2O": ["H2O"],
}

#: Branching ratios for each species and product type, shape (37,) per key.
#: BR_VALUES[species][product] = array of fractions at each wavelength bin.
#: These determine what ion species the Chapman production rate allocates
#: ionisation events to, which matters for the GPI 4-species chemistry.
BR_VALUES: dict[str, dict[str, np.ndarray]] = {
    "O2": {
        "O2+": np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.613,
                0.830,
                0.620,
                0.786,
                0.756,
                0.534,
                0.574,
                0.549,
                0.477,
                0.672,
                0.874,
                0.759,
                0.649,
                0.624,
                0.553,
                0.347,
                0.108,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        ),
        "D1": np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.001,
                0.108,
                0.240,
                0.351,
                0.376,
                0.447,
                0.653,
                0.892,
                1.0,
                1.0,
                1.0,
                1.0,
            ]
        ),
        "Dissoc": np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.387,
                0.170,
                0.380,
                0.214,
                0.244,
                0.466,
                0.426,
                0.451,
                0.524,
                0.327,
                0.017,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        ),
    },
    "N2": {
        "N2+": np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.429,
                0.679,
                1.000,
                0.996,
                0.908,
                0.754,
                0.747,
                0.751,
                0.717,
                0.040,
                0.040,
                0.040,
                0.040,
            ]
        ),
        "N1": np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.005,
                0.093,
                0.246,
                0.253,
                0.249,
                0.282,
                0.960,
                0.960,
                0.960,
                0.960,
            ]
        ),
        "Dissoc": np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                0.571,
                0.320,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        ),
    },
    "O": {
        "4S": np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                0.930,
                0.655,
                0.298,
                0.317,
                0.346,
                0.350,
                0.367,
                0.389,
                0.393,
                0.390,
                0.390,
                0.390,
                0.390,
            ]
        ),
        "2D": np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.070,
                0.337,
                0.451,
                0.424,
                0.403,
                0.402,
                0.392,
                0.377,
                0.374,
                0.378,
                0.378,
                0.378,
                0.378,
            ]
        ),
        "2P": np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.009,
                0.252,
                0.260,
                0.246,
                0.241,
                0.233,
                0.227,
                0.226,
                0.224,
                0.224,
                0.224,
                0.224,
            ]
        ),
    },
    "NO": {"NO": np.ones(37)},
    "CO": {"CO": np.ones(37)},
    "CO2": {"CO2": np.ones(37)},
    "H2O": {"H2O": np.ones(37)},
}


# ---------------------------------------------------------------------------
# Euvac class
# ---------------------------------------------------------------------------


class Euvac:
    """EUVAC+ solar irradiance model: 37-bin spectrum scaled by F10.7.

    This class computes the solar photon flux spectrum used by the Chapman
    production rate integrator in ``chapman.py``.  For quiet-sun conditions
    it returns the Richards et al. (1994) F10.7-scaled spectrum; for solar
    flares the two X-ray bins (35 and 36) are replaced by GOES observations.

    Parameters
    ----------
    f107d : float
        Daily 10.7 cm solar radio flux index [sfu].  Used together with
        f107a to compute the activity index P = (f107d + f107a) / 2.
        Typical values: solar minimum ~65 sfu, solar maximum ~200+ sfu.
    f107a : float
        81-day centred average F10.7 [sfu].  More stable than the daily
        value and less sensitive to short-term active-region rotation.
    xrs_dataset : xr.Dataset or None, optional
        GOES XRS dataset from ``fetch_xrs()``.  If provided, the time-mean
        of ``xrsa_W_m2`` and ``xrsb_W_m2`` is used to overwrite bins 35 and
        36 of the EUVAC spectrum with GOES-derived photon fluxes.

    Attributes
    ----------
    flux : np.ndarray, shape (37,)
        Solar photon flux [photon m⁻² s⁻¹] at each of the 37 spectral bins.
        This is the quantity consumed by ``production_rate()`` in chapman.py.

    Examples
    --------
    Quiet-sun spectrum::

        ev = Euvac(f107d=120.0, f107a=110.0)
        ev.flux[11]    # Lyman-α flux, photon m⁻² s⁻¹

    Flare spectrum with GOES injection::

        xrs     = fetch_xrs(start, end)
        ev_flr  = Euvac(f107d=120.0, f107a=110.0, xrs_dataset=xrs)
        ev_flr.flux[36]   # GOES XRS-A (HXR) photon flux, bin 36
    """

    def __init__(
        self,
        f107d: float,
        f107a: float,
        xrs_dataset=None,
    ) -> None:
        self.f107d = f107d
        self.f107a = f107a
        self._flux_quiet = self._compute_quiet_flux()
        self.flux = self._flux_quiet.copy()  # (37,) photon m⁻² s⁻¹

        if xrs_dataset is not None:
            self._inject_goes(xrs_dataset)

    def _compute_quiet_flux(self) -> np.ndarray:
        """Compute the F10.7-scaled quiet-sun EUVAC spectrum.

        The activity index P = (F10.7d + F10.7a) / 2 is used to scale
        the REFERENCE spectrum.  For P < 80 sfu (very low activity), the
        flux is floored at 0.8 × REFERENCE to prevent unphysical underestimates.

        Returns
        -------
        np.ndarray, shape (37,)
            Photon flux [photon m⁻² s⁻¹] for quiet-sun conditions.
        """
        P = (self.f107d + self.f107a) / 2.0
        if P < 80.0:
            # Solar minimum floor: Richards et al. recommend 0.8 × reference
            return 0.8 * REFERENCE
        return REFERENCE * (1.0 + AFAC * (P - 80.0))

    def _inject_goes(self, xrs: "xr.Dataset") -> None:
        """Replace bins 35 and 36 with time-averaged GOES photon fluxes.

        The GOES XRS fluxes (W m⁻²) are converted to photon flux using
        E = hc/λ with the channel central wavelength.  Negative or fill
        values are clipped to zero before conversion.

        Parameters
        ----------
        xrs : xr.Dataset
            GOES XRS dataset with ``xrsa_W_m2`` and ``xrsb_W_m2`` variables.
        """
        xrsa = float(xrs["xrsa_W_m2"].mean().values)
        xrsb = float(xrs["xrsb_W_m2"].mean().values)
        # Clip negative fill values (GOES sometimes reports −1e-9 for background)
        xrsa = max(xrsa, 0.0)
        xrsb = max(xrsb, 0.0)
        # Convert W m⁻² → photon m⁻² s⁻¹: N_photon = E_total / E_per_photon
        # Bin 35 (0.40–0.80 nm = SXR range) ← GOES XRS-B (SXR channel)
        # Bin 36 (0.05–0.40 nm = HXR range) ← GOES XRS-A (HXR channel)
        self.flux[35] = xrsb / _E_XRSB
        self.flux[36] = xrsa / _E_XRSA

    @classmethod
    def from_goes_dataset(
        cls,
        f107d: float,
        f107a: float,
        xrs_dataset,
        times: np.ndarray | None = None,
    ) -> "np.ndarray":
        """Build a time-series flux array (ntime, 37) with per-timestamp injection.

        This is the primary factory method used by ``swf.py`` to obtain the
        full flare time series for the Chapman production rate calculation.
        For each timestamp, GOES XRS-A and XRS-B are linearly interpolated
        to the requested time grid and injected into bins 35 and 36.

        Parameters
        ----------
        f107d : float
            Daily F10.7 [sfu].
        f107a : float
            81-day average F10.7 [sfu].
        xrs_dataset : xr.Dataset
            GOES XRS dataset with ``xrsa_W_m2``, ``xrsb_W_m2``, and ``time``.
        times : np.ndarray or None, optional
            Target time grid (datetime64[ns]).  If *None*, returns the
            time-mean spectrum as shape (1, 37).

        Returns
        -------
        np.ndarray, shape (ntime, 37)
            Solar photon flux [photon m⁻² s⁻¹] for each requested timestamp.

        Notes
        -----
        Linear interpolation is used for the GOES time series.  The GOES-XRS
        cadence is typically 1-minute (GOES-15) or 10-second (GOES-R), which
        is adequate for the 1-minute raidpy time step.

        Examples
        --------
        ::

            from datetime import datetime
            import numpy as np
            from raidpy.irradiance.euvac import Euvac
            from raidpy.goes.fetcher import fetch_xrs

            xrs   = fetch_xrs(datetime(2015, 3, 11, 16, 0),
                               datetime(2015, 3, 11, 17, 0))
            times = xrs.time.values   # (ntime,) datetime64
            flux  = Euvac.from_goes_dataset(120.0, 110.0, xrs, times)
            # flux.shape == (ntime, 37)
            print(f"Peak HXR (XRS-A) photon flux: {flux[:, 36].max():.2e} m⁻² s⁻¹")
        """
        if times is None:
            obj = cls(f107d, f107a, xrs_dataset)
            return obj.flux[np.newaxis, :]  # (1, 37)

        quiet = cls(f107d, f107a).flux.copy()
        ntime = len(times)
        flux_ts = np.tile(quiet, (ntime, 1))  # (ntime, 37)

        # Interpolate GOES channels to the requested time axis
        xrsa_arr = np.interp(
            times.astype("float64"),
            xrs_dataset.time.values.astype("float64"),
            xrs_dataset["xrsa_W_m2"].values,
        )
        xrsb_arr = np.interp(
            times.astype("float64"),
            xrs_dataset.time.values.astype("float64"),
            xrs_dataset["xrsb_W_m2"].values,
        )
        xrsa_arr = np.maximum(xrsa_arr, 0.0)
        xrsb_arr = np.maximum(xrsb_arr, 0.0)

        # Inject per-timestamp GOES photon fluxes into X-ray bins:
        # bin 35 (SXR, 0.40–0.80 nm) ← XRSB; bin 36 (HXR, 0.05–0.40 nm) ← XRSA
        flux_ts[:, 35] = xrsb_arr / _E_XRSB
        flux_ts[:, 36] = xrsa_arr / _E_XRSA
        return flux_ts  # (ntime, 37) photon m⁻² s⁻¹
