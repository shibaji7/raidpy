"""raidpy.validate — Validation metrics and empirical baseline models.

Implements the four validation quantities from Chakraborty et al. (2021) §4:

``rmse(observed, modeled)``
    Root mean square error between observed (riometer CNA) and modelled
    absorption.  NaN values are excluded via ``np.nanmean``.

``skill_score(observed, modeled, baseline)``
    Murphy (1988) skill score S_F = 1 − RMSE_model / RMSE_baseline.
    S_F > 0 means the physics model outperforms the empirical baseline.

``drap2_baseline(chi_deg, F_sxr)``
    NOAA DRAP2 operational model:
    A = |cos χ|^0.75 × 10^{(10 log₁₀ F_SXR + 65) / 20}

``sato_baseline(chi_deg, F_sxr, freq_hz)``
    Sato (1975) empirical formula:
    A = 4.37×10³ × f⁻² × √F_SXR × |cos χ|   (frequency-explicit)

Typical results (Chakraborty et al. 2021, Table 3 & Figure 6)
--------------------------------------------------------------
RMSE (dB): AH+SN ≈ 0.32, AH+CC ≈ 0.31, AH+MB ≈ 1.34, SW+ME ≈ 0.28
S_F (vs DRAP2): 0.33–0.40 across 21 X-class flares, 28 stations

Examples
--------
::

    from raidpy.validate import rmse, skill_score, drap2_baseline

    A_drap = drap2_baseline(chi_deg, F_sxr)
    sf     = skill_score(obs, model_beta, A_drap)
    print(f"RMSE = {rmse(obs, model_beta):.2f} dB, S_F = {sf:.3f}")
"""

from raidpy.validate.scores import drap2_baseline, rmse, sato_baseline, skill_score

__all__ = ["rmse", "skill_score", "drap2_baseline", "sato_baseline"]
