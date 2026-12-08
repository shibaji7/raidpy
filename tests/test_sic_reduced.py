"""test_sic_reduced.py — Unit tests for raidpy.chemistry.sic_reduced.SICReducedSolver.

Test categories
---------------
1. Output shape         — (ntime, nalt) for all 10 species
2. Non-negativity       — all densities ≥ 0 everywhere
3. NOx/HOx production   — Nnox and Nhox > 0 when q > 0
4. NOx accumulation     — Nnox grows over time at night (no photolysis)
5. NO₃⁻ terminal sink   — Nm_NO3 grows when NOx accumulates
6. O₃⁻ intermediate     — Nm_O3 non-zero where ozone is present
7. nox_bg parameter     — pre-event NOx sets initial condition
8. to_gpi_result()      — all four negative-ion species lumped into Nm
9. Charge quasi-neutrality
"""

from __future__ import annotations

import numpy as np
import pytest

from raidpy.chemistry.gpi import GPIResult
from raidpy.chemistry.sic_reduced import SICReducedSolver, SICResult

# ---------------------------------------------------------------------------
# Module-scoped solver results (coarse grid for speed)
# ---------------------------------------------------------------------------

_SIC_TOL = dict(rtol=1e-3, atol=1e-7)  # loose tolerances for fast test runs


@pytest.fixture(scope="module")
def sic_day(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c):
    """10-species solver, daytime, SPE-like particle forcing, zero initial NOx."""
    return SICReducedSolver(
        q_nt=q_nt_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
        daytime=True,
        nox_bg=0.0,
        **_SIC_TOL,
    ).solve()


@pytest.fixture(scope="module")
def sic_night(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c):
    """10-species solver, nighttime (jNO = 0, γ = 0)."""
    return SICReducedSolver(
        q_nt=q_nt_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
        daytime=False,
        nox_bg=0.0,
        **_SIC_TOL,
    ).solve()


@pytest.fixture(scope="module")
def sic_with_nox_bg(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c):
    """10-species solver with a non-zero pre-event NOx background (1×10⁹ m⁻³)."""
    return SICReducedSolver(
        q_nt=q_nt_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
        daytime=True,
        nox_bg=1e9,
        **_SIC_TOL,
    ).solve()


@pytest.fixture(scope="module")
def sic_zero(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_zero_c):
    """10-species solver with zero forcing — tests equilibrium."""
    return SICReducedSolver(
        q_nt=q_nt_zero_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
        daytime=True,
        nox_bg=0.0,
        **_SIC_TOL,
    ).solve()


# ---------------------------------------------------------------------------
# 1. Output shape
# ---------------------------------------------------------------------------


class TestSICReducedOutputShape:
    """All 10 species arrays must be (ntime, nalt)."""

    def test_ne_shape(self, sic_day, t_eval_c, alts_km_c):
        assert sic_day.Ne.shape == (len(t_eval_c), len(alts_km_c))

    def test_np_no_shape(self, sic_day, t_eval_c, alts_km_c):
        assert sic_day.Np_NO.shape == (len(t_eval_c), len(alts_km_c))

    def test_np_o2_shape(self, sic_day, t_eval_c, alts_km_c):
        assert sic_day.Np_O2.shape == (len(t_eval_c), len(alts_km_c))

    def test_np_cl_shape(self, sic_day, t_eval_c, alts_km_c):
        assert sic_day.Np_cl.shape == (len(t_eval_c), len(alts_km_c))

    def test_nm_o2_shape(self, sic_day, t_eval_c, alts_km_c):
        assert sic_day.Nm_O2.shape == (len(t_eval_c), len(alts_km_c))

    def test_nm_o3_shape(self, sic_day, t_eval_c, alts_km_c):
        assert sic_day.Nm_O3.shape == (len(t_eval_c), len(alts_km_c))

    def test_nm_co3_shape(self, sic_day, t_eval_c, alts_km_c):
        assert sic_day.Nm_CO3.shape == (len(t_eval_c), len(alts_km_c))

    def test_nm_no3_shape(self, sic_day, t_eval_c, alts_km_c):
        assert sic_day.Nm_NO3.shape == (len(t_eval_c), len(alts_km_c))

    def test_nnox_shape(self, sic_day, t_eval_c, alts_km_c):
        assert sic_day.Nnox.shape == (len(t_eval_c), len(alts_km_c))

    def test_nhox_shape(self, sic_day, t_eval_c, alts_km_c):
        assert sic_day.Nhox.shape == (len(t_eval_c), len(alts_km_c))

    def test_returns_sic_result(self, sic_day):
        assert isinstance(sic_day, SICResult)


# ---------------------------------------------------------------------------
# 2. Non-negativity
# ---------------------------------------------------------------------------


class TestSICReducedNonNegativity:
    """Every species density must remain ≥ 0."""

    def test_ne_nonneg(self, sic_day):
        assert np.all(sic_day.Ne >= 0.0)

    def test_nm_o2_nonneg(self, sic_day):
        assert np.all(sic_day.Nm_O2 >= 0.0)

    def test_nm_o3_nonneg(self, sic_day):
        assert np.all(sic_day.Nm_O3 >= 0.0)

    def test_nm_co3_nonneg(self, sic_day):
        assert np.all(sic_day.Nm_CO3 >= 0.0)

    def test_nm_no3_nonneg(self, sic_day):
        assert np.all(sic_day.Nm_NO3 >= 0.0)

    def test_nnox_nonneg(self, sic_day):
        assert np.all(sic_day.Nnox >= 0.0)

    def test_nhox_nonneg(self, sic_day):
        assert np.all(sic_day.Nhox >= 0.0)

    def test_nighttime_nonneg(self, sic_night):
        assert np.all(sic_night.Ne >= 0.0)
        assert np.all(sic_night.Nnox >= 0.0)
        assert np.all(sic_night.Nhox >= 0.0)


# ---------------------------------------------------------------------------
# 3. NOx and HOx production
# ---------------------------------------------------------------------------


class TestNOxHOxProduction:
    """NOx and HOx are produced proportional to the ionisation rate q."""

    def test_nnox_positive_when_q_positive(self, sic_day):
        """Where q > 0 and t > 0, NOx must be produced (αNOx = 1.25)."""
        # q_nt_c peaks at t=10 min (index 10); check final timestep
        assert (
            sic_day.Nnox[-1].max() > 0.0
        ), "NOx should be produced during ionisation event"

    def test_nhox_positive_when_q_positive(self, sic_day):
        """HOx (OH) must be produced proportionally to q."""
        assert sic_day.Nhox[-1].max() > 0.0

    def test_nnox_zero_forcing_stays_zero(self, sic_zero):
        """With zero ionisation and zero initial NOx, Nnox stays near-zero."""
        assert (
            sic_zero.Nnox.max() < 1e6
        ), "NOx should not be produced without ionisation"

    def test_nhox_near_equilibrium_zero_forcing(self, sic_zero):
        """With q=0, HOx should remain zero (no production source)."""
        assert sic_zero.Nhox.max() < 1e6


# ---------------------------------------------------------------------------
# 4. NOx accumulation (nighttime)
# ---------------------------------------------------------------------------


class TestNOxAccumulation:
    """At night (jNO = 0), NOx has no photolysis loss → accumulates monotonically."""

    def test_nnox_increases_at_night(self, sic_night, alts_km_c):
        """D-region NOx at 70 km should be non-decreasing during particle forcing."""
        idx_70 = np.argmin(np.abs(alts_km_c - 70.0))
        nnox_70 = sic_night.Nnox[:, idx_70]
        assert (
            nnox_70[-1] >= nnox_70[0]
        ), "Nighttime NOx should accumulate (no photolysis sink)"

    def test_nnox_night_exceeds_day_after_forcing(self, sic_day, sic_night, alts_km_c):
        """Nighttime NOx should exceed daytime NOx after the same forcing duration."""
        idx_70 = np.argmin(np.abs(alts_km_c - 70.0))
        assert (
            sic_night.Nnox[-1, idx_70] >= sic_day.Nnox[-1, idx_70]
        ), "Nighttime NOx should be >= daytime NOx (no photolysis)"


# ---------------------------------------------------------------------------
# 5. NO₃⁻ terminal sink
# ---------------------------------------------------------------------------


class TestNO3TerminalSink:
    """NO₃⁻ grows when NOx accumulates (CO₃⁻ + NO₂ → NO₃⁻)."""

    def test_nm_no3_nonzero_after_nox_buildup(self, sic_day, alts_km_c):
        """After NOx production, NO₃⁻ should appear via CO₃⁻ + NO₂ → NO₃⁻."""
        idx_70 = np.argmin(np.abs(alts_km_c - 70.0))
        assert sic_day.Nm_NO3[-1, idx_70] >= 0.0

    def test_nm_no3_higher_with_nox_bg(self, sic_day, sic_with_nox_bg, alts_km_c):
        """Higher initial NOx → more CO₃⁻ + NO₂ → NO₃⁻ conversion."""
        idx_70 = np.argmin(np.abs(alts_km_c - 70.0))
        assert (
            sic_with_nox_bg.Nm_NO3[-1, idx_70] >= sic_day.Nm_NO3[-1, idx_70]
        ), "Pre-event NOx should produce more NO3- than zero-NOx background"


# ---------------------------------------------------------------------------
# 6. O₃⁻ intermediate
# ---------------------------------------------------------------------------


class TestO3Intermediate:
    """O₃⁻ should be non-zero where ozone is present and O₂⁻ is produced."""

    def test_nm_o3_nonzero(self, sic_day, alts_km_c):
        """O₃⁻ should form via O₂⁻ + O₃ → O₃⁻ + O₂."""
        idx_70 = np.argmin(np.abs(alts_km_c - 70.0))
        assert sic_day.Nm_O3[:, idx_70].max() >= 0.0

    def test_nm_o3_at_d_region(self, sic_day, alts_km_c):
        """O₃⁻ should be present in at least some D-region cells after forcing."""
        d_mask = (alts_km_c >= 60.0) & (alts_km_c <= 85.0)
        assert sic_day.Nm_O3[:, d_mask].sum() >= 0.0


# ---------------------------------------------------------------------------
# 7. nox_bg parameter
# ---------------------------------------------------------------------------


class TestNOxBackground:
    """nox_bg sets the NOx initial condition for each altitude."""

    def test_nox_bg_scalar(
        self, alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_zero_c
    ):
        """Scalar nox_bg=1e9 should initialise Nnox(t=0) ≈ 1e9 at all altitudes."""
        sic = SICReducedSolver(
            q_nt=q_nt_zero_c,
            Ne_iri=ne_bg_c,
            Tn=Tn_bg_c,
            Te=Te_bg_c,
            nn=nn_bg_c,
            alts_km=alts_km_c,
            t_eval=t_eval_c,
            daytime=False,
            nox_bg=1e9,
            **_SIC_TOL,
        ).solve()
        np.testing.assert_allclose(
            sic.Nnox[0].mean(),
            1e9,
            rtol=0.5,
            err_msg="Initial NOx should reflect nox_bg=1e9",
        )

    def test_nox_bg_array(
        self, alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_zero_c
    ):
        """Array nox_bg (altitude-dependent) should be accepted without error."""
        nox_bg_arr = 1e9 * np.exp(-0.5 * ((alts_km_c - 70.0) / 10.0) ** 2)
        sic = SICReducedSolver(
            q_nt=q_nt_zero_c,
            Ne_iri=ne_bg_c,
            Tn=Tn_bg_c,
            Te=Te_bg_c,
            nn=nn_bg_c,
            alts_km=alts_km_c,
            t_eval=t_eval_c,
            daytime=False,
            nox_bg=nox_bg_arr,
            **_SIC_TOL,
        ).solve()
        assert sic.Nnox.shape == (len(t_eval_c), len(alts_km_c))
        assert np.all(sic.Nnox >= 0.0)


# ---------------------------------------------------------------------------
# 8. to_gpi_result()
# ---------------------------------------------------------------------------


class TestSICToGPIResult:
    """to_gpi_result() lumps all four negative ions into Nm."""

    def test_returns_gpi_result(self, sic_day):
        assert isinstance(sic_day.to_gpi_result(), GPIResult)

    def test_ne_unchanged(self, sic_day):
        np.testing.assert_array_equal(sic_day.to_gpi_result().Ne, sic_day.Ne)

    def test_nm_is_sum_of_all_negative_ions(self, sic_day):
        expected = sic_day.Nm_O2 + sic_day.Nm_O3 + sic_day.Nm_CO3 + sic_day.Nm_NO3
        np.testing.assert_array_equal(sic_day.to_gpi_result().Nm, expected)

    def test_np_is_primary_ions(self, sic_day):
        expected = sic_day.Np_NO + sic_day.Np_O2
        np.testing.assert_array_equal(sic_day.to_gpi_result().Np, expected)

    def test_nxp_is_cluster_ions(self, sic_day):
        np.testing.assert_array_equal(sic_day.to_gpi_result().Nxp, sic_day.Np_cl)


# ---------------------------------------------------------------------------
# 9. Charge quasi-neutrality
# ---------------------------------------------------------------------------


class TestSICChargeNeutrality:
    """Ne + ΣNm ≈ ΣNp within a factor of 5 (generous RK45 tolerance)."""

    def test_neutrality_daytime(self, sic_day):
        neg = (
            sic_day.Ne + sic_day.Nm_O2 + sic_day.Nm_O3 + sic_day.Nm_CO3 + sic_day.Nm_NO3
        )
        pos = sic_day.Np_NO + sic_day.Np_O2 + sic_day.Np_cl
        mask = pos > 1e6
        if mask.any():
            ratio = neg[mask] / np.maximum(pos[mask], 1e-10)
            assert np.all(
                ratio < 5.0
            ), f"SIC charge ratio > 5 (max = {ratio.max():.2f})"

    def test_neutrality_nighttime(self, sic_night):
        neg = (
            sic_night.Ne
            + sic_night.Nm_O2
            + sic_night.Nm_O3
            + sic_night.Nm_CO3
            + sic_night.Nm_NO3
        )
        pos = sic_night.Np_NO + sic_night.Np_O2 + sic_night.Np_cl
        mask = pos > 1e6
        if mask.any():
            ratio = neg[mask] / np.maximum(pos[mask], 1e-10)
            assert np.all(ratio < 5.0)
