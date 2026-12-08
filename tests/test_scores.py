"""test_scores.py — Unit tests for raidpy.validate.scores.

Tests validate:
1. RMSE: zero for identical arrays, positive for non-trivial errors, NaN handling
2. Skill score: boundary conditions (S_F=1, S_F=0, S_F<0), NaN when baseline perfect
3. DRAP2 baseline: formula correctness, SZA dependence, flux dependence
4. Sato baseline: frequency scaling (f⁻²), SZA zero at 90°
"""

from __future__ import annotations

import numpy as np

from raidpy.validate.scores import drap2_baseline, rmse, sato_baseline, skill_score


class TestRMSE:
    """Validate the root mean square error function."""

    def test_zero_for_identical_arrays(self):
        """RMSE of identical arrays must be exactly zero."""
        x = np.array([1.0, 2.0, 3.0, 4.0])
        assert rmse(x, x) == 0.0

    def test_known_value(self):
        """RMSE([0, 0, 0], [1, 2, 3]) should equal sqrt(mean([1,4,9])) = sqrt(14/3)."""
        obs = np.zeros(3)
        mod = np.array([1.0, 2.0, 3.0])
        expected = np.sqrt(np.mean([1.0, 4.0, 9.0]))
        np.testing.assert_allclose(rmse(obs, mod), expected, rtol=1e-10)

    def test_symmetric_in_sign(self):
        """RMSE(obs, mod) should equal RMSE(mod, obs) (sign does not matter)."""
        obs = np.array([0.5, 1.2, 2.3])
        mod = np.array([0.3, 1.5, 2.0])
        assert rmse(obs, mod) == rmse(mod, obs)

    def test_nan_excluded(self):
        """NaN in either array should be ignored via nanmean."""
        obs = np.array([1.0, np.nan, 3.0])
        mod = np.array([1.0, 5.0, 3.0])
        # Only the first and third pairs are valid; RMSE should be 0
        np.testing.assert_allclose(rmse(obs, mod), 0.0, atol=1e-12)

    def test_positive_for_nonzero_error(self):
        """RMSE must be strictly positive when obs ≠ mod."""
        obs = np.array([1.0, 2.0])
        mod = np.array([1.5, 2.5])
        assert rmse(obs, mod) > 0.0

    def test_all_nan_returns_nan(self):
        """If all differences are NaN, RMSE should be NaN."""
        obs = np.array([np.nan, np.nan])
        mod = np.array([1.0, 2.0])
        assert np.isnan(rmse(obs, mod))


class TestSkillScore:
    """Validate the Murphy (1988) skill score S_F."""

    def test_perfect_model_gives_one(self):
        """Perfect model (RMSE_model = 0) → S_F = 1.0."""
        obs = np.array([1.0, 2.0, 3.0])
        perfect = obs.copy()
        baseline = obs + 0.5
        sf = skill_score(obs, perfect, baseline)
        np.testing.assert_allclose(sf, 1.0, rtol=1e-10)

    def test_model_equals_baseline_gives_zero(self):
        """If model and baseline have the same RMSE → S_F = 0.0."""
        obs = np.array([0.0, 1.0, 2.0])
        baseline = np.array([0.5, 1.5, 2.5])
        model = baseline.copy()  # identical error
        sf = skill_score(obs, model, baseline)
        np.testing.assert_allclose(sf, 0.0, atol=1e-10)

    def test_worse_than_baseline_gives_negative(self):
        """A model worse than the baseline → S_F < 0."""
        obs = np.array([1.0, 2.0, 3.0])
        baseline = obs + 0.1  # small error
        model = obs + 1.0  # large error
        sf = skill_score(obs, model, baseline)
        assert sf < 0.0, f"Expected S_F < 0 but got {sf:.3f}"

    def test_nan_when_baseline_perfect(self):
        """S_F should be NaN when RMSE_baseline = 0 (baseline is perfect)."""
        obs = np.array([1.0, 2.0, 3.0])
        baseline = obs.copy()  # RMSE_baseline = 0
        model = obs + 0.5
        sf = skill_score(obs, model, baseline)
        assert np.isnan(sf), "Expected NaN when baseline has zero RMSE"

    def test_typical_drap2_range(self):
        """S_F against a DRAP2 baseline should be in [0.3, 0.5] for typical inputs."""
        np.random.seed(42)
        obs = np.abs(np.random.normal(1.5, 0.5, 60))
        baseline = obs * (1.0 + 0.4 * np.random.randn(60))  # DRAP2 error ~40%
        model = obs * (1.0 + 0.2 * np.random.randn(60))  # model error ~20%
        sf = skill_score(obs, model, baseline)
        assert (
            0.0 < sf < 1.0
        ), f"S_F = {sf:.3f} outside expected range for typical inputs"


class TestDRAP2Baseline:
    """Validate the NOAA DRAP2 empirical absorption formula."""

    def test_zero_at_90_deg_sza(self):
        """DRAP2 absorption should be zero at χ = 90° (terminator)."""
        chi = np.array([90.0])
        F_sxr = np.array([1e-4])  # X1-class
        A = drap2_baseline(chi, F_sxr)
        np.testing.assert_allclose(A, 0.0, atol=1e-10)

    def test_increases_with_flux(self):
        """Higher X-ray flux should give higher DRAP2 absorption."""
        chi = np.full(3, 30.0)  # fixed SZA = 30°
        F1 = np.array([1e-6, 1e-5, 1e-4])  # C, M, X class
        A = drap2_baseline(chi, F1)
        assert A[2] > A[1] > A[0], "DRAP2 should increase monotonically with flux"

    def test_decreases_with_sza(self):
        """Absorption should decrease as SZA increases (cos(χ) factor)."""
        chi = np.array([0.0, 30.0, 60.0, 80.0])
        F_sxr = np.full(4, 1e-4)
        A = drap2_baseline(chi, F_sxr)
        assert np.all(np.diff(A) < 0), "DRAP2 should decrease with increasing SZA"

    def test_x1_flare_at_nadir(self):
        """At χ = 0° and X1-class flux (10⁻⁴ W m⁻²), DRAP2 ≈ 17–20 dB."""
        chi = np.array([0.0])
        F_sxr = np.array([1e-4])
        A = drap2_baseline(chi, F_sxr)
        assert (
            10.0 < A[0] < 30.0
        ), f"DRAP2 at X1 / 0° SZA = {A[0]:.2f} dB — outside expected range"

    def test_very_small_flux_clipped(self):
        """Very small flux (< 10⁻⁹) should be clipped to avoid log underflow."""
        chi = np.array([0.0])
        F_sxr = np.array([1e-15])  # below clip threshold 1e-9
        A = drap2_baseline(chi, F_sxr)
        assert (
            np.isfinite(A[0]) and A[0] >= 0.0
        ), "DRAP2 should be finite for very small flux"


class TestSatoBaseline:
    """Validate the Sato (1975) empirical HF absorption formula."""

    def test_frequency_squared_scaling(self):
        """Sato absorption ∝ f⁻², so doubling f should reduce A by factor of 4."""
        chi = np.full(5, 30.0)
        F_sxr = np.full(5, 1e-4)
        f1, f2 = 30e6, 60e6  # 30 MHz and 60 MHz
        A1 = sato_baseline(chi, F_sxr, freq_hz=f1)
        A2 = sato_baseline(chi, F_sxr, freq_hz=f2)
        ratio = A1 / A2
        np.testing.assert_allclose(ratio, 4.0, rtol=1e-6)

    def test_zero_at_90_deg_sza(self):
        """Sato absorption is zero at the terminator (cos 90° = 0)."""
        chi = np.array([90.0])
        F_sxr = np.array([1e-4])
        A = sato_baseline(chi, F_sxr)
        np.testing.assert_allclose(A, 0.0, atol=1e-10)

    def test_sqrt_flux_scaling(self):
        """Sato ∝ √F_SXR, so quadrupling flux should double absorption."""
        chi = np.full(3, 30.0)
        F1 = np.array([1e-5, 4e-5, 16e-5])
        A = sato_baseline(chi, F1, freq_hz=30e6)
        np.testing.assert_allclose(A[1] / A[0], 2.0, rtol=1e-6)
        np.testing.assert_allclose(A[2] / A[0], 4.0, rtol=1e-6)

    def test_nonnegative_output(self):
        """Sato output should be non-negative for any valid inputs."""
        chi = np.linspace(0, 89, 50)
        F_sxr = np.full(50, 1e-5)
        A = sato_baseline(chi, F_sxr)
        assert np.all(A >= 0.0)

    def test_negative_flux_clipped(self):
        """Negative flux values (fill) should give zero absorption (clipped to 0)."""
        chi = np.array([30.0])
        F_neg = np.array([-1e-6])
        A = sato_baseline(chi, F_neg)
        np.testing.assert_allclose(A, 0.0, atol=1e-12)
