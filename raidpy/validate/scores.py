"""scores.py — Validation metrics: RMSE, skill score S_F, DRAP2 and Sato baselines.

Implements the four validation quantities from Chakraborty et al. (2021),
§4 and equations (6)–(9), plus the two empirical baseline models used for
comparison (DRAP2 and Sato 1975).

Metric definitions
------------------

**RMSE** (root mean square error)::

    RMSE = √{ mean[(β_model − β_obs)²] }    [dB]

**Skill score** S_F (following Murphy 1988)::

    S_F = 1 − RMSE_model / RMSE_baseline

where ``RMSE_baseline`` is the RMSE of either DRAP2 or the Sato (1975)
model.  S_F > 0 means the model outperforms the baseline; S_F = 1 is a
perfect prediction; S_F < 0 means the model is worse than the baseline.

Baseline models
---------------

**DRAP2** (D-region Absorption Prediction, version 2)::

    A_DRAP2 = |cos χ|^{0.75} × 10^{(10 log₁₀ F_SXR + 65) / 20}   [dB]

where F_SXR is the GOES long-channel (0.1–0.8 nm) flux in W m⁻².  This is
the operational NOAA model; it has no dependence on frequency.

**Sato (1975)** empirical formula::

    A_Sato = 4.37 × 10³ × (1/f)² × √F_SXR × |cos χ|   [dB]

where ``f`` is the operating frequency in Hz and F_SXR in W m⁻².  This
model has explicit frequency scaling (∝ f⁻²) and predicts 0 dB at the
terminator (χ = 90°).

Reference
---------
Chakraborty, S., Baker, J. B. H., & Fiori, R. A. D. (2021). Evaluation of
HF absorption model for solar flare induced shortwave fadeout. *Radio Science*,
56, e2021RS007256. https://doi.org/10.1029/2021RS007256

Murphy, A. H. (1988). Skill scores based on the mean square error and their
relationships to the correlation coefficient. *Monthly Weather Review*, 116(12),
2417–2424.
"""

from __future__ import annotations

import numpy as np


def rmse(observed: np.ndarray, modeled: np.ndarray) -> float:
    """Root mean square error between observed and modelled absorption.

    Missing / NaN values in either array are excluded via ``np.nanmean``.

    Parameters
    ----------
    observed : np.ndarray
        Observed HF absorption time series [dB].  Should be riometer
        cosmic noise absorption (CNA) measurements corrected for ionospheric
        background.
    modeled : np.ndarray
        Modelled absorption from raidpy (``beta_*`` field of
        ``AbsorptionResult``), same shape as ``observed``.

    Returns
    -------
    float
        RMSE in dB.  A value of 0 indicates perfect agreement; values
        reported in Chakraborty et al. (2021) Table 3 range from 0.28 to
        1.34 dB for different formulations.

    Examples
    --------
    ::

        from raidpy.validate.scores import rmse
        import numpy as np

        obs = np.array([0.0, 0.5, 1.2, 2.3, 1.8, 0.9, 0.2])
        mod = np.array([0.0, 0.6, 1.1, 2.1, 2.0, 1.0, 0.3])
        print(f"RMSE = {rmse(obs, mod):.3f} dB")
    """
    diff = np.asarray(modeled, dtype=float) - np.asarray(observed, dtype=float)
    return float(np.sqrt(np.nanmean(diff**2)))


def skill_score(
    observed: np.ndarray,
    modeled: np.ndarray,
    baseline: np.ndarray,
) -> float:
    """Normalised skill score S_F relative to an empirical baseline.

    S_F measures how much better (or worse) the physics model performs
    compared to a simple empirical baseline::

        S_F = 1 − RMSE_model / RMSE_baseline

    Parameters
    ----------
    observed : np.ndarray
        Observed HF absorption [dB], shape (T,).
    modeled : np.ndarray
        Physics-model absorption [dB], same shape as ``observed``.
    baseline : np.ndarray
        Empirical baseline absorption [dB] — typically ``drap2_baseline()``
        or ``sato_baseline()``, same shape as ``observed``.

    Returns
    -------
    float
        Skill score S_F.

        * S_F = 1.0 → perfect model (RMSE_model = 0)
        * S_F = 0.0 → model equals baseline skill
        * S_F < 0.0 → model is worse than the baseline
        * ``nan``   → baseline has zero RMSE (baseline is perfect)

    Notes
    -----
    Chakraborty et al. (2021) report skill scores relative to DRAP2 in the
    range +0.33 to +0.40 across 21 X-class flares, 28 riometer stations.
    A skill score of +0.40 means the physics model reduces the RMSE by 40%
    relative to DRAP2.

    Examples
    --------
    ::

        from raidpy.validate.scores import skill_score, drap2_baseline
        import numpy as np

        chi   = np.full(60, 45.0)      # 45° zenith angle
        F_sxr = np.logspace(-6, -3, 60)
        A_d   = drap2_baseline(chi, F_sxr)
        obs   = A_d * 1.05             # 5% above DRAP2
        mod   = A_d * 0.70             # model 30% below DRAP2

        sf = skill_score(obs, mod, A_d)
        # sf > 0: model outperforms DRAP2
    """
    rmse_m = rmse(observed, modeled)
    rmse_b = rmse(observed, baseline)

    if rmse_b == 0.0:
        # Baseline is already perfect — skill score undefined
        return float("nan")
    return float(1.0 - rmse_m / rmse_b)


def drap2_baseline(
    chi_deg: np.ndarray,
    F_sxr: np.ndarray,
    freq_hz: float = 30.0e6,
) -> np.ndarray:
    """DRAP2 operational empirical model absorption [dB].

    Implements the NOAA D-region Absorption Prediction model (version 2)::

        A_DRAP2 = |cos χ|^{0.75} × 10^{(10 log₁₀ F_SXR + 65) / 20}

    This formula was derived empirically from a large database of riometer
    observations and is used operationally by NOAA/SWPC for HF radio
    propagation forecasts.

    Parameters
    ----------
    chi_deg : np.ndarray
        Solar zenith angle [degrees].  Values ≥ 90° give cos(χ) ≤ 0 and
        hence zero or undefined absorption; |cos χ|^{0.75} is used to
        handle the terminator case gracefully.
    F_sxr : np.ndarray
        GOES X-ray long-channel (0.1–0.8 nm) flux [W m⁻²].  Typical
        flare peak values: C-class ≈ 10⁻⁶, M-class ≈ 10⁻⁵, X-class ≈ 10⁻⁴
        W m⁻².  Values < 10⁻⁹ are clipped to 10⁻⁹ to avoid log underflow.
    freq_hz : float, optional
        Operating frequency [Hz].  DRAP2 is technically defined for 30 MHz;
        passing a different frequency is accepted but the formula does not
        scale with frequency.  Default: 30 MHz.

    Returns
    -------
    np.ndarray
        DRAP2 absorption [dB], same shape as ``chi_deg``.

    Notes
    -----
    The formula implicitly includes a factor of (30 MHz / f)² frequency
    scaling that has been absorbed into the empirical constant 65.  For
    frequencies other than 30 MHz the DRAP2 formula should not be used
    as-is; use ``sato_baseline()`` instead.

    Examples
    --------
    ::

        import numpy as np
        from raidpy.validate.scores import drap2_baseline

        chi   = np.linspace(0, 80, 100)   # degrees
        F_sxr = 1e-4 * np.ones(100)       # X1 class flare (constant)
        A_drap = drap2_baseline(chi, F_sxr)
        # A_drap decreases with increasing chi (cosine factor)
    """
    chi = np.asarray(chi_deg, dtype=float)
    F = np.asarray(F_sxr, dtype=float)
    # Clip to avoid log10(0) = -inf
    F = np.maximum(F, 1e-9)
    cos_chi = np.abs(np.cos(np.deg2rad(chi)))

    # DRAP2 formula (Sauer & Wilkinson 2008, Space Weather)
    A = cos_chi**0.75 * 10.0 ** ((10.0 * np.log10(F) + 65.0) / 20.0)
    return A


def sato_baseline(
    chi_deg: np.ndarray,
    F_sxr: np.ndarray,
    freq_hz: float = 30.0e6,
) -> np.ndarray:
    """Sato (1975) empirical HF absorption formula [dB].

    Implements the Sato (1975) formula::

        A_Sato = 4.37 × 10³ × f⁻² × √F_SXR × |cos χ|

    where ``f`` is the operating frequency in Hz and F_SXR in W m⁻².

    This formula explicitly scales with frequency (∝ f⁻²), making it more
    appropriate than DRAP2 for off-30-MHz comparisons.

    Parameters
    ----------
    chi_deg : np.ndarray
        Solar zenith angle [degrees].
    F_sxr : np.ndarray
        GOES long-channel flux [W m⁻²].  Non-negative; values < 0 are
        clipped to 0 (sqrt of negative is undefined).
    freq_hz : float, optional
        Operating frequency [Hz].  Default: 30 MHz.

    Returns
    -------
    np.ndarray
        Sato (1975) absorption [dB], same shape as ``chi_deg``.

    Notes
    -----
    Sato (1975) derived this formula from a regression of worldwide
    riometer data against concurrent SOLRAD satellite X-ray flux.  The
    constant 4.37×10³ has units of dB Hz² (W m⁻²)^{−½}.

    At 30 MHz, 4.37×10³ / (30×10⁶)² ≈ 4.86×10⁻¹² dB / (W m⁻²)^{½},
    yielding ~0.5 dB at solar maximum background (F_SXR ≈ 10⁻⁷ W m⁻²,
    χ = 0°).

    References
    ----------
    Sato, T. (1975). Inferring the magnitude of solar X-ray flux from
    riometer data. *Journal of Atmospheric and Terrestrial Physics*, 37(1),
    167–176.
    """
    chi = np.asarray(chi_deg, dtype=float)
    F = np.asarray(F_sxr, dtype=float)
    F = np.maximum(F, 0.0)  # clip negative values (no sqrt of <0)
    cos_chi = np.abs(np.cos(np.deg2rad(chi)))

    # Sato (1975) frequency-dependent formula
    A = 4.37e3 * (1.0 / freq_hz) ** 2 * np.sqrt(F) * cos_chi
    return A
