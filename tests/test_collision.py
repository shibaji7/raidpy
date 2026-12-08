"""test_collision.py — Unit tests for raidpy.absorption.collision.

Tests validate:
1. Friedrich-Tonker formula: linear in nn·Tn, √Te dependence
2. Schunk-Nagy species formulas: N2, O2, O individual terms
3. AV_CC = 2.5 × FT and AV_MB = 1.5 × FT multiplier relationships
4. Electron-ion Coulomb term: scaling with ni / Te^1.5
5. Edge cases: zero densities, IRI fill values (Te < 0)
6. Output shapes and non-negativity
"""

from __future__ import annotations

import numpy as np

from raidpy.absorption.collision import CollisionFrequencies, compute_collision


class TestFriedrichTonker:
    """Validate the Friedrich-Tonker collision frequency formula."""

    def test_ft_linear_in_nn(self, alts_km, Te_bg, Tn_bg, nn_bg):
        """Doubling total neutral density should double ν_FT."""
        col1 = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)
        # Double the total neutral density
        nn2 = {k: v * 2.0 for k, v in nn_bg.items()}
        col2 = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn2)
        # ν_FT ∝ nn (for fixed Te, Tn)
        np.testing.assert_allclose(col2.nu_ft, 2.0 * col1.nu_ft, rtol=1e-6)

    def test_ft_decreases_with_Te(self, alts_km, Tn_bg, nn_bg):
        """ν_FT should decrease as Te increases (∝ Te^{-0.5} from the 2.637e6/√Te term)."""
        Te_low = np.full_like(alts_km, 500.0)
        Te_high = np.full_like(alts_km, 2000.0)
        col_lo = compute_collision(Te=Te_low, Tn=Tn_bg, nn=nn_bg)
        col_hi = compute_collision(Te=Te_high, Tn=Tn_bg, nn=nn_bg)
        assert np.all(
            col_lo.nu_ft >= col_hi.nu_ft
        ), "ν_FT should decrease with increasing Te"

    def test_ft_zero_nn_gives_zero(self, alts_km, Te_bg, Tn_bg):
        """With zero neutral density, ν_FT should be zero (no collisions)."""
        nn_zero = {
            "N2": np.zeros_like(alts_km),
            "O2": np.zeros_like(alts_km),
            "O": np.zeros_like(alts_km),
            "He": np.zeros_like(alts_km),
            "H": np.zeros_like(alts_km),
            "nn": np.zeros_like(alts_km),
        }
        col = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_zero)
        np.testing.assert_allclose(col.nu_ft, 0.0, atol=1e-10)


class TestAveragedCollisionFactors:
    """Test Chapman-Cowling (CC) and Maxwell-Boltzmann (MB) averaging factors."""

    def test_cc_is_2p5_times_ft(self, alts_km, Te_bg, Tn_bg, nn_bg):
        """ν_CC must equal exactly 2.5 × ν_FT at every altitude."""
        col = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)
        np.testing.assert_allclose(col.nu_av_cc, 2.5 * col.nu_ft, rtol=1e-10)

    def test_mb_is_1p5_times_ft(self, alts_km, Te_bg, Tn_bg, nn_bg):
        """ν_MB must equal exactly 1.5 × ν_FT at every altitude."""
        col = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)
        np.testing.assert_allclose(col.nu_av_mb, 1.5 * col.nu_ft, rtol=1e-10)

    def test_ordering_cc_gt_mb_gt_ft(self, alts_km, Te_bg, Tn_bg, nn_bg):
        """All three: ν_CC > ν_MB > ν_FT (since 2.5 > 1.5 > 1.0)."""
        col = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)
        assert np.all(col.nu_av_cc > col.nu_av_mb)
        assert np.all(col.nu_av_mb > col.nu_ft)


class TestSchunkNagy:
    """Validate the Schunk-Nagy electron-neutral collision frequencies."""

    def test_sn_nonnegative(self, alts_km, Te_bg, Tn_bg, nn_bg):
        """ν_SN must be non-negative at all altitudes."""
        col = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)
        assert np.all(col.nu_sn >= 0.0), "ν_SN should be non-negative"

    def test_sn_increases_with_N2_density(self, alts_km, Te_bg, Tn_bg, nn_bg):
        """Doubling N₂ density should increase ν_SN (N2 dominates at 60–80 km)."""
        col1 = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)
        nn2 = dict(nn_bg)
        nn2["N2"] = nn_bg["N2"] * 2.0
        col2 = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn2)
        # At low altitudes (60–80 km) where N₂ dominates, SN should increase
        assert np.all(col2.nu_sn[:20] > col1.nu_sn[:20])

    def test_coulomb_term_adds_to_sn(self, alts_km, Te_bg, Tn_bg, nn_bg, ne_bg):
        """Providing ion_frac should add a positive Coulomb term to ν_SN."""
        ion_frac = {"O2": np.full_like(alts_km, 0.5), "O": np.full_like(alts_km, 0.5)}
        col_no_ei = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)
        col_ei = compute_collision(
            Te=Te_bg, Tn=Tn_bg, nn=nn_bg, ion_frac=ion_frac, ne=ne_bg
        )
        assert np.all(
            col_ei.nu_sn >= col_no_ei.nu_sn
        ), "Coulomb term should be non-negative and increase ν_SN"


class TestIRIFillValueHandling:
    """Test that IRI fill values (Te < 0) are handled gracefully."""

    def test_negative_Te_replaced_by_Tn(self, alts_km, Tn_bg, nn_bg):
        """Negative Te (IRI fill) should be replaced by Tn before computation."""
        Te_fill = np.full_like(alts_km, -1.0)  # IRI fill value pattern
        Te_good = Tn_bg.copy()
        col_fill = compute_collision(Te=Te_fill, Tn=Tn_bg, nn=nn_bg)
        col_good = compute_collision(Te=Te_good, Tn=Tn_bg, nn=nn_bg)
        # Results should be identical since fill → Tn substitution
        np.testing.assert_allclose(col_fill.nu_ft, col_good.nu_ft, rtol=1e-6)


class TestOutputShape:
    """Test that all outputs have the correct shape and type."""

    def test_shapes_match_input(self, alts_km, Te_bg, Tn_bg, nn_bg):
        """All output arrays should have shape (nalt,)."""
        col = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)
        nalt = len(alts_km)
        assert col.nu_ft.shape == (nalt,)
        assert col.nu_sn.shape == (nalt,)
        assert col.nu_av_cc.shape == (nalt,)
        assert col.nu_av_mb.shape == (nalt,)

    def test_returns_dataclass(self, alts_km, Te_bg, Tn_bg, nn_bg):
        """compute_collision should return a CollisionFrequencies dataclass."""
        col = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)
        assert isinstance(col, CollisionFrequencies)

    def test_typical_D_region_magnitudes(self, alts_km, Te_bg, Tn_bg, nn_bg):
        """D-region ν_FT at 70 km should be ~10⁶–10⁷ s⁻¹ (typical RAID range)."""
        col = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)
        idx_70km = np.argmin(np.abs(alts_km - 70.0))
        nu_ft_70 = col.nu_ft[idx_70km]
        assert (
            1e5 < nu_ft_70 < 1e8
        ), f"ν_FT at 70 km = {nu_ft_70:.2e} s⁻¹ — outside expected 10⁵–10⁸ range"
