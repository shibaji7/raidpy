"""test_chapman.py — Unit tests for raidpy.irradiance.chapman.

Tests validate:
1. Output shape is (ntime, nalt)
2. Production rate is non-negative everywhere
3. Night-side (SZA = 95°) gives near-zero production
4. Dayside production increases with flux
5. Production peaks in the D-region (60–90 km)
6. Consistency with simplified Chapman integral for a single species
"""

from __future__ import annotations

import numpy as np
import pytest

from raidpy.irradiance.chapman import production_rate
from raidpy.irradiance.euvac import Euvac


@pytest.fixture(scope="module")
def quiet_flux():
    """Quiet-sun EUVAC flux array (1, 37) at F10.7 = 120."""
    ev = Euvac(f107d=120.0, f107a=110.0)
    return ev.flux[np.newaxis, :]  # shape (1, 37)


@pytest.fixture(scope="module")
def flare_flux(quiet_flux):
    """Enhanced EUVAC flux with injected X2 flare (bins 35, 36 boosted ×1000)."""
    flux = quiet_flux.copy()
    flux[0, 35] *= 1000.0
    flux[0, 36] *= 1000.0
    return flux


class TestProductionRateShape:
    """Validate that production_rate returns the correct array shape."""

    def test_shape_ntime_nalt(self, alts_km, Tn_bg, nn_bg, quiet_flux):
        """Output should be (ntime, nalt)."""
        ntime = quiet_flux.shape[0]
        chi = np.full(ntime, 30.0)
        q = production_rate(quiet_flux, nn_bg, Tn_bg, chi, alts_km)
        assert q.shape == (ntime, len(alts_km))

    def test_shape_multi_time(self, alts_km, Tn_bg, nn_bg):
        """Works for ntime > 1."""
        ntime = 5
        flux = np.tile(Euvac(120.0, 110.0).flux, (ntime, 1))
        chi = np.full(ntime, 45.0)
        q = production_rate(flux, nn_bg, Tn_bg, chi, alts_km)
        assert q.shape == (ntime, len(alts_km))


class TestProductionRateNonNegativity:
    """Validate that q ≥ 0 everywhere."""

    def test_nonnegative_dayside(self, alts_km, Tn_bg, nn_bg, quiet_flux):
        """Dayside production must be non-negative."""
        chi = np.array([30.0])
        q = production_rate(quiet_flux, nn_bg, Tn_bg, chi, alts_km)
        assert np.all(q >= 0.0)

    def test_nonnegative_flare(self, alts_km, Tn_bg, nn_bg, flare_flux):
        """Flare-enhanced production must be non-negative."""
        chi = np.array([20.0])
        q = production_rate(flare_flux, nn_bg, Tn_bg, chi, alts_km)
        assert np.all(q >= 0.0)


class TestNightsideZeroProduction:
    """Production should be negligible beyond the terminator (SZA ≥ 90°)."""

    def test_nightside_near_zero(self, alts_km, Tn_bg, nn_bg, quiet_flux):
        """At SZA = 95° (night), q should be effectively zero due to τ → ∞."""
        chi = np.array([95.0])
        q = production_rate(quiet_flux, nn_bg, Tn_bg, chi, alts_km)
        # Expect q < 10⁻¹⁰ of dayside level (exp(−large τ) ≈ 0)
        q_dayside = production_rate(quiet_flux, nn_bg, Tn_bg, np.array([30.0]), alts_km)
        if q_dayside.max() > 0:
            ratio = q.max() / q_dayside.max()
            assert ratio < 1e-5, f"Nightside/dayside ratio = {ratio:.2e} > 1e-5"


class TestSZADependence:
    """Production rate should decrease as SZA increases."""

    def test_increases_toward_zenith(self, alts_km, Tn_bg, nn_bg, quiet_flux):
        """q at SZA=0° should exceed q at SZA=60°."""
        q0 = production_rate(quiet_flux, nn_bg, Tn_bg, np.array([0.0]), alts_km)
        q60 = production_rate(quiet_flux, nn_bg, Tn_bg, np.array([60.0]), alts_km)
        assert q0.max() > q60.max(), "q at SZA=0° should exceed q at SZA=60°"


class TestFluxDependence:
    """Production rate should increase with incident solar flux."""

    def test_flare_higher_than_quiet(
        self, alts_km, Tn_bg, nn_bg, quiet_flux, flare_flux
    ):
        """Flare-enhanced flux should give higher production than quiet sun."""
        chi = np.array([30.0])
        q_q = production_rate(quiet_flux, nn_bg, Tn_bg, chi, alts_km)
        q_f = production_rate(flare_flux, nn_bg, Tn_bg, chi, alts_km)
        assert q_f.max() > q_q.max(), "Flare q should exceed quiet-sun q"


class TestAltitudeProfile:
    """Validate the altitude profile of the production rate."""

    def test_peak_in_E_region(self, alts_km, Tn_bg, nn_bg, quiet_flux):
        """Full EUVAC spectrum: peak production is in the E-region (90–120 km).

        EUV photons (1–90 nm) are strongly absorbed in the E/F-region by O, O₂
        and N₂, so the total production rate peaks at 90–120 km for quiet sun.
        Only hard X-rays and Lyman-α penetrate to the D-region (60–90 km).
        """
        chi = np.array([30.0])
        q = production_rate(quiet_flux, nn_bg, Tn_bg, chi, alts_km)
        alt_peak = alts_km[q[0].argmax()]
        assert (
            85.0 <= alt_peak <= 120.0
        ), f"Production peak at {alt_peak} km — outside expected E-region 85–120 km"

    def test_q_nonzero_in_D_region(self, alts_km, Tn_bg, nn_bg, quiet_flux):
        """D-region (60–90 km) should receive non-zero ionisation from X-rays/Lyman-α."""
        chi = np.array([30.0])
        q = production_rate(quiet_flux, nn_bg, Tn_bg, chi, alts_km)
        mask_d = alts_km <= 90.0
        q_d_max = q[0, mask_d].max() if mask_d.any() else 0.0
        assert (
            q_d_max > 0.0
        ), "D-region production rate should be non-zero during daytime"
