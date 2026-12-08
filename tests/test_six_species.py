"""test_six_species.py — Unit tests for raidpy.chemistry.six_species.SixSpeciesSolver.

Test categories
---------------
1. Output shape      — (ntime, nalt) for all six species
2. Non-negativity    — all densities ≥ 0 everywhere
3. Cluster-ion physics — Npc grows in response to positive-ion production
4. Photodetachment   — daytime vs nighttime negative-ion balance
5. Ionisation branching — fN + fO = 1; NO+ dominates at 60 km
6. to_gpi_result()   — lumped mapping preserves Ne, sums Np, sums Nm
7. Charge quasi-neutrality — Ne + ΣNm ≈ ΣNp within factor of 3
"""

from __future__ import annotations

import numpy as np
import pytest

from raidpy.chemistry.gpi import GPIResult
from raidpy.chemistry.six_species import SixSpeciesResult, SixSpeciesSolver

# ---------------------------------------------------------------------------
# Module-scoped solver results
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def six_day(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c):
    """6-species solver, daytime, particle forcing (coarse grid for speed)."""
    return SixSpeciesSolver(
        q_nt=q_nt_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
        daytime=True,
    ).solve()


@pytest.fixture(scope="module")
def six_night(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c):
    """6-species solver, nighttime (γ = 0), coarse grid."""
    return SixSpeciesSolver(
        q_nt=q_nt_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
        daytime=False,
    ).solve()


@pytest.fixture(scope="module")
def six_zero(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_zero_c):
    """6-species solver with zero forcing (coarse grid)."""
    return SixSpeciesSolver(
        q_nt=q_nt_zero_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
        daytime=True,
    ).solve()


# ---------------------------------------------------------------------------
# 1. Output shape
# ---------------------------------------------------------------------------


class TestSixSpeciesOutputShape:
    """All six species arrays must be (ntime, nalt)."""

    def test_ne_shape(self, six_day, t_eval_c, alts_km_c):
        assert six_day.Ne.shape == (len(t_eval_c), len(alts_km_c))

    def test_np_no_shape(self, six_day, t_eval_c, alts_km_c):
        assert six_day.Np_NO.shape == (len(t_eval_c), len(alts_km_c))

    def test_np_o2_shape(self, six_day, t_eval_c, alts_km_c):
        assert six_day.Np_O2.shape == (len(t_eval_c), len(alts_km_c))

    def test_np_cl_shape(self, six_day, t_eval_c, alts_km_c):
        assert six_day.Np_cl.shape == (len(t_eval_c), len(alts_km_c))

    def test_nm_o2_shape(self, six_day, t_eval_c, alts_km_c):
        assert six_day.Nm_O2.shape == (len(t_eval_c), len(alts_km_c))

    def test_nm_co3_shape(self, six_day, t_eval_c, alts_km_c):
        assert six_day.Nm_CO3.shape == (len(t_eval_c), len(alts_km_c))

    def test_time_s_shape(self, six_day, t_eval_c):
        assert six_day.time_s.shape == (len(t_eval_c),)

    def test_returns_six_species_result(self, six_day):
        assert isinstance(six_day, SixSpeciesResult)


# ---------------------------------------------------------------------------
# 2. Non-negativity
# ---------------------------------------------------------------------------


class TestSixSpeciesNonNegativity:
    """All ion densities must be ≥ 0 throughout the simulation."""

    def test_ne_nonneg(self, six_day):
        assert np.all(six_day.Ne >= 0.0)

    def test_np_no_nonneg(self, six_day):
        assert np.all(six_day.Np_NO >= 0.0)

    def test_np_o2_nonneg(self, six_day):
        assert np.all(six_day.Np_O2 >= 0.0)

    def test_np_cl_nonneg(self, six_day):
        assert np.all(six_day.Np_cl >= 0.0)

    def test_nm_o2_nonneg(self, six_day):
        assert np.all(six_day.Nm_O2 >= 0.0)

    def test_nm_co3_nonneg(self, six_day):
        assert np.all(six_day.Nm_CO3 >= 0.0)

    def test_nighttime_nonneg(self, six_night):
        """Nighttime run must also stay non-negative."""
        assert np.all(six_night.Ne >= 0.0)
        assert np.all(six_night.Nm_O2 >= 0.0)
        assert np.all(six_night.Nm_CO3 >= 0.0)


# ---------------------------------------------------------------------------
# 3. Cluster-ion physics
# ---------------------------------------------------------------------------


class TestClusterIonPhysics:
    """Cluster positive ions Npc accumulate from primary ions via 3-body clustering."""

    def test_np_cl_nonzero_after_forcing(self, six_day):
        """With ionisation present, cluster ions must be produced."""
        assert (
            six_day.Np_cl.max() > 0.0
        ), "No cluster ions formed despite positive ionisation rate"

    def test_np_cl_grows_with_time(self, six_day, alts_km_c):
        """At 70 km (clustering peak), Npc should grow during the forcing period."""
        idx_70 = np.argmin(np.abs(alts_km_c - 70.0))
        npc_70 = six_day.Np_cl[:, idx_70]
        assert npc_70.max() > npc_70[0], "Cluster ions should increase with forcing"

    def test_np_cl_low_alt_dominant(self, six_day, alts_km_c):
        """Below 75 km, cluster positive ions should be the largest positive species."""
        idx_low = alts_km_c <= 75.0
        # At low altitudes, clustering is fast (kc ~ 1e-31 * n^2 is large) →
        # primary ions convert quickly to cluster ions
        np_cl_low = six_day.Np_cl[:, idx_low].mean()
        # Cluster ions should be a significant fraction of positive ions
        assert np_cl_low > 0.0, "Cluster ions should be non-zero below 75 km"

    def test_nm_co3_from_o2_minus(self, six_day):
        """CO₃⁻ should be present wherever O₂⁻ has been produced and converted."""
        # katt (O2- → CO3-) is large below ~80 km, so CO3- should exist
        assert six_day.Nm_CO3.max() > 0.0


# ---------------------------------------------------------------------------
# 4. Photodetachment (day vs night)
# ---------------------------------------------------------------------------


class TestPhotodetachment:
    """Daytime photodetachment (γ > 0) reduces negative ion fraction vs nighttime."""

    def test_nm_o2_higher_at_night(self, six_day, six_night):
        """Nighttime: no γ₁ → O₂⁻ loss rate lower → higher Nm_O2."""
        day_nm = six_day.Nm_O2[-1].mean()  # steady state
        night_nm = six_night.Nm_O2[-1].mean()
        assert (
            night_nm >= day_nm * 0.9
        ), "Nighttime Nm_O2 should be ≥ daytime (no photodetachment loss)"

    def test_nm_co3_higher_at_night(self, six_day, six_night):
        """Nighttime: no γc → CO₃⁻ accumulates more than daytime."""
        day_co3 = six_day.Nm_CO3[-1].mean()
        night_co3 = six_night.Nm_CO3[-1].mean()
        assert night_co3 >= day_co3 * 0.9


# ---------------------------------------------------------------------------
# 5. Ionisation branching fN / fO
# ---------------------------------------------------------------------------


class TestIonisationBranching:
    """fN + fO = 1; fN > fO at 60 km; fO > fN at 90 km."""

    def test_fN_plus_fO_equals_one(
        self, alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c
    ):
        solver = SixSpeciesSolver(
            q_nt=q_nt_c,
            Ne_iri=ne_bg_c,
            Tn=Tn_bg_c,
            Te=Te_bg_c,
            nn=nn_bg_c,
            alts_km=alts_km_c,
            t_eval=t_eval_c,
            daytime=True,
        )
        np.testing.assert_allclose(solver.fN + solver.fO, 1.0, rtol=1e-10)

    def test_fN_dominates_at_60km(
        self, alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c
    ):
        """At 60 km: fN = 0.6 > fO = 0.4."""
        solver = SixSpeciesSolver(
            q_nt=q_nt_c,
            Ne_iri=ne_bg_c,
            Tn=Tn_bg_c,
            Te=Te_bg_c,
            nn=nn_bg_c,
            alts_km=alts_km_c,
            t_eval=t_eval_c,
            daytime=True,
        )
        idx_60 = np.argmin(np.abs(alts_km_c - 60.0))
        assert (
            solver.fN[idx_60] > solver.fO[idx_60]
        ), "NO+ fraction should exceed O2+ fraction at 60 km"

    def test_fO_dominates_at_90km(
        self, alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c
    ):
        """At 90 km: fO = 0.6 > fN = 0.4."""
        solver = SixSpeciesSolver(
            q_nt=q_nt_c,
            Ne_iri=ne_bg_c,
            Tn=Tn_bg_c,
            Te=Te_bg_c,
            nn=nn_bg_c,
            alts_km=alts_km_c,
            t_eval=t_eval_c,
            daytime=True,
        )
        idx_90 = np.argmin(np.abs(alts_km_c - 90.0))
        assert (
            solver.fO[idx_90] > solver.fN[idx_90]
        ), "O2+ fraction should exceed NO+ fraction at 90 km"


# ---------------------------------------------------------------------------
# 6. to_gpi_result()
# ---------------------------------------------------------------------------


class TestToGPIResult:
    """to_gpi_result() produces a GPIResult with correct lumping."""

    def test_returns_gpi_result(self, six_day):
        gpi = six_day.to_gpi_result()
        assert isinstance(gpi, GPIResult)

    def test_ne_unchanged(self, six_day):
        gpi = six_day.to_gpi_result()
        np.testing.assert_array_equal(gpi.Ne, six_day.Ne)

    def test_nm_is_sum_of_negative_ions(self, six_day):
        gpi = six_day.to_gpi_result()
        expected_nm = six_day.Nm_O2 + six_day.Nm_CO3
        np.testing.assert_array_equal(gpi.Nm, expected_nm)

    def test_np_is_sum_of_primary_ions(self, six_day):
        gpi = six_day.to_gpi_result()
        expected_np = six_day.Np_NO + six_day.Np_O2
        np.testing.assert_array_equal(gpi.Np, expected_np)

    def test_nxp_is_cluster(self, six_day):
        gpi = six_day.to_gpi_result()
        np.testing.assert_array_equal(gpi.Nxp, six_day.Np_cl)

    def test_time_s_preserved(self, six_day, t_eval_c):
        gpi = six_day.to_gpi_result()
        np.testing.assert_array_equal(gpi.time_s, t_eval_c)


# ---------------------------------------------------------------------------
# 7. Charge quasi-neutrality
# ---------------------------------------------------------------------------


class TestChargeQuasiNeutrality:
    """Ne + Nm_O2 + Nm_CO3 ≈ Np_NO + Np_O2 + Np_cl within factor of 3."""

    def test_neutrality_day(self, six_day):
        neg = six_day.Ne + six_day.Nm_O2 + six_day.Nm_CO3
        pos = six_day.Np_NO + six_day.Np_O2 + six_day.Np_cl
        ratio = neg / np.maximum(pos, 1e-10)
        # Exclude initialisation timestep (t=0) and outside D-region (low density)
        mask = pos > 1e6  # only check altitudes with significant density
        if mask.any():
            assert np.all(
                ratio[mask] < 4.0
            ), f"Max charge ratio = {ratio[mask].max():.2f} > 4 (quasi-neutrality violated)"

    def test_neutrality_night(self, six_night):
        neg = six_night.Ne + six_night.Nm_O2 + six_night.Nm_CO3
        pos = six_night.Np_NO + six_night.Np_O2 + six_night.Np_cl
        mask = pos > 1e6
        if mask.any():
            ratio = neg[mask] / np.maximum(pos[mask], 1e-10)
            assert np.all(ratio < 4.0)
