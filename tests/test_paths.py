"""test_paths.py — Unit tests for raidpy.path.profile dataclasses.

Tests validate:
1. NVISPath: ds_m is constant 1000 m, shape matches alts_km
2. ObliquePath: lats/lons/alts_km properties extract waypoint columns correctly
3. ObliquePath: ds_m shape matches waypoints
4. AbsorptionResult: all required fields present, correct shapes
"""

from __future__ import annotations

import numpy as np
import pytest

from raidpy.path.profile import AbsorptionResult, NVISPath, ObliquePath


class TestNVISPath:
    """Tests for the NVISPath vertical path dataclass."""

    def test_ds_m_constant_1000(self, nvis_path):
        """ds_m should be a constant array of 1000 m (1 km altitude step)."""
        np.testing.assert_allclose(nvis_path.ds_m, 1000.0)

    def test_ds_m_shape_matches_alts(self, nvis_path):
        """ds_m should have the same length as alts_km."""
        assert nvis_path.ds_m.shape == nvis_path.alts_km.shape

    def test_default_alts_60_to_120(self):
        """Default altitude grid should span 60–120 km (61 points)."""
        path = NVISPath(lat=0.0, lon=0.0)
        assert path.alts_km[0] == pytest.approx(60.0)
        assert path.alts_km[-1] == pytest.approx(120.0)
        assert len(path.alts_km) == 61

    def test_default_freq_30mhz(self):
        """Default operating frequency should be 30 MHz."""
        path = NVISPath(lat=45.4, lon=-75.5)
        assert path.freq_hz == pytest.approx(30e6)

    def test_custom_freq(self):
        """Custom frequency should be stored correctly."""
        path = NVISPath(lat=45.4, lon=-75.5, freq_hz=10e6)
        assert path.freq_hz == pytest.approx(10e6)

    def test_custom_alt_grid(self):
        """Custom altitude grid should be used and reflected in ds_m."""
        alts = np.arange(60.0, 100.0, 2.0)  # 2-km steps
        path = NVISPath(lat=45.4, lon=-75.5, alts_km=alts)
        assert len(path.alts_km) == len(alts)
        assert len(path.ds_m) == len(alts)
        np.testing.assert_allclose(path.ds_m, 1000.0)  # ds still 1 km


class TestObliquePath:
    """Tests for the ObliquePath oblique ray dataclass."""

    @pytest.fixture
    def oblique(self, alts_km, ne_bg, Te_bg, Tn_bg, nn_bg):
        """Construct a simple 45°-elevation oblique path over Ottawa."""
        nalt = len(alts_km)
        sin45 = np.sin(np.deg2rad(45.0))
        ds_m = np.full(nalt, 1000.0 / sin45)
        # Lat drifts as the ray travels horizontally
        dx_km = 1.0 / np.tan(np.deg2rad(45.0))
        lats = 45.4 + np.cumsum(np.full(nalt, dx_km / 111.0))
        lons = np.full(nalt, -75.5)
        return ObliquePath(
            waypoints=np.column_stack([lats, lons, alts_km]),
            ds_m=ds_m,
            ne=ne_bg,
            Te=Te_bg,
            Tn=Tn_bg,
            nn=nn_bg,
            freq_hz=30e6,
        )

    def test_lats_property(self, oblique, alts_km):
        """lats property should return the first column of waypoints."""
        assert oblique.lats.shape == (len(alts_km),)
        # First lat should be close to Ottawa
        assert 45.0 < oblique.lats[0] < 46.5

    def test_lons_property(self, oblique, alts_km):
        """lons property should return the second column of waypoints."""
        np.testing.assert_allclose(oblique.lons, -75.5)

    def test_alts_km_property(self, oblique, alts_km):
        """alts_km property should return the third column of waypoints."""
        np.testing.assert_allclose(oblique.alts_km, alts_km)

    def test_ds_m_shape(self, oblique, alts_km):
        """ds_m should have the same length as waypoints."""
        assert oblique.ds_m.shape == (len(alts_km),)

    def test_oblique_ds_gt_nvis(self, oblique, nvis_path):
        """Oblique path elements should be longer than NVIS (ds = 1 km / sin θ)."""
        # At 45°, ds = 1 km / sin(45°) = √2 km ≈ 1414 m > 1000 m
        assert np.all(oblique.ds_m > nvis_path.ds_m)

    def test_oblique_factor(self, oblique):
        """ds_m for 45° elevation should be ≈ √2 × 1000 m."""
        expected_ds = 1000.0 / np.sin(np.deg2rad(45.0))
        np.testing.assert_allclose(oblique.ds_m, expected_ds, rtol=1e-6)


class TestAbsorptionResult:
    """Tests for the AbsorptionResult output dataclass."""

    @pytest.fixture
    def synthetic_result(self, alts_km):
        """Minimal AbsorptionResult with synthetic data (not physics-based)."""
        ntime = 10
        t0 = np.datetime64("2015-03-11T16:00", "m")
        times = np.array([t0 + np.timedelta64(i, "m") for i in range(ntime)])
        return AbsorptionResult(
            time=times,
            beta_ah_sn=np.linspace(0, 5, ntime),
            beta_ah_cc=np.linspace(0, 4, ntime),
            beta_ah_mb=np.linspace(0, 8, ntime),
            beta_sw_me=np.linspace(0, 3, ntime),
            phi_ah_sn=np.linspace(0, -0.1, ntime),
            phi_ah_cc=np.linspace(0, -0.09, ntime),
            phi_ah_mb=np.linspace(0, -0.12, ntime),
            phi_sw_me=np.linspace(0, -0.08, ntime),
        )

    def test_all_beta_fields_exist(self, synthetic_result):
        """AbsorptionResult must have all four beta_* fields."""
        r = synthetic_result
        assert hasattr(r, "beta_ah_sn")
        assert hasattr(r, "beta_ah_cc")
        assert hasattr(r, "beta_ah_mb")
        assert hasattr(r, "beta_sw_me")

    def test_all_phi_fields_exist(self, synthetic_result):
        """AbsorptionResult must have all four phi_* fields."""
        r = synthetic_result
        assert hasattr(r, "phi_ah_sn")
        assert hasattr(r, "phi_ah_cc")
        assert hasattr(r, "phi_ah_mb")
        assert hasattr(r, "phi_sw_me")

    def test_default_profiles_are_none(self, synthetic_result):
        """Optional profile fields should default to None if not set."""
        r = synthetic_result
        assert r.beta_profile is None
        assert r.phi_profile is None
        assert r.ne_profile is None

    def test_shapes_consistent(self, synthetic_result):
        """All beta_* and phi_* arrays should have the same length as time."""
        r = synthetic_result
        ntime = len(r.time)
        for field in (
            "beta_ah_sn",
            "beta_ah_cc",
            "beta_ah_mb",
            "beta_sw_me",
            "phi_ah_sn",
            "phi_ah_cc",
            "phi_ah_mb",
            "phi_sw_me",
        ):
            arr = getattr(r, field)
            assert arr.shape == (ntime,), f"{field}.shape != ({ntime},)"
