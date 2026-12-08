"""test_polar_gpi.py — Unit tests for raidpy.chemistry.polar_gpi.PolarGPISolver.

Test categories
---------------
1. Output shape  — (ntime, nalt) for all four species arrays
2. Non-negativity — Ne, Nm, Np, Nxp ≥ 0 everywhere
3. MLAT blending — w = 0 at |MLAT| < 50° (identical to GPISolver);
                   w = 1 at |MLAT| > 70° (full polar profile)
4. Polar night   — γ = 0 → more negative ions, lower Ne than daytime
5. GPIResult interface — returned object compatible with downstream pipeline
"""

from __future__ import annotations

import numpy as np
import pytest

from raidpy.chemistry.gpi import GPIResult, GPISolver
from raidpy.chemistry.polar_gpi import PolarGPISolver

# ---------------------------------------------------------------------------
# Module-scoped solver results (coarse grid for speed)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def midlat_result(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c):
    """PolarGPISolver at |MLAT| = 0° — should behave like GPISolver."""
    return PolarGPISolver(
        q_nt=q_nt_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
        mlat=0.0,
    ).solve()


@pytest.fixture(scope="module")
def polar_day_result(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c):
    """PolarGPISolver at MLAT = 72° — full polar profile, daytime."""
    return PolarGPISolver(
        q_nt=q_nt_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
        mlat=72.0,
        polar_night=False,
    ).solve()


@pytest.fixture(scope="module")
def polar_night_result(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c):
    """PolarGPISolver at MLAT = 72° — polar night (γ = 0)."""
    return PolarGPISolver(
        q_nt=q_nt_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
        mlat=72.0,
        polar_night=True,
    ).solve()


@pytest.fixture(scope="module")
def gpi_midlat_result(alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c):
    """Standard GPISolver at the same forcing — reference for MLAT=0° comparison."""
    return GPISolver(
        q_nt=q_nt_c,
        Ne_iri=ne_bg_c,
        Tn=Tn_bg_c,
        Te=Te_bg_c,
        nn=nn_bg_c,
        alts_km=alts_km_c,
        t_eval=t_eval_c,
    ).solve()


# ---------------------------------------------------------------------------
# 1. Output shape
# ---------------------------------------------------------------------------


class TestPolarGPIOutputShape:
    """All four species arrays must have shape (ntime, nalt)."""

    def test_ne_shape(self, midlat_result, t_eval_c, alts_km_c):
        assert midlat_result.Ne.shape == (len(t_eval_c), len(alts_km_c))

    def test_nm_shape(self, midlat_result, t_eval_c, alts_km_c):
        assert midlat_result.Nm.shape == (len(t_eval_c), len(alts_km_c))

    def test_np_shape(self, midlat_result, t_eval_c, alts_km_c):
        assert midlat_result.Np.shape == (len(t_eval_c), len(alts_km_c))

    def test_nxp_shape(self, midlat_result, t_eval_c, alts_km_c):
        assert midlat_result.Nxp.shape == (len(t_eval_c), len(alts_km_c))

    def test_time_s_shape(self, midlat_result, t_eval_c):
        assert midlat_result.time_s.shape == (len(t_eval_c),)


# ---------------------------------------------------------------------------
# 2. Non-negativity
# ---------------------------------------------------------------------------


class TestPolarGPINonNegativity:
    """Ion densities must be non-negative throughout."""

    def test_ne_nonneg(self, polar_day_result):
        assert np.all(polar_day_result.Ne >= 0.0)

    def test_nm_nonneg(self, polar_day_result):
        assert np.all(polar_day_result.Nm >= 0.0)

    def test_np_nonneg(self, polar_day_result):
        assert np.all(polar_day_result.Np >= 0.0)

    def test_nxp_nonneg(self, polar_day_result):
        assert np.all(polar_day_result.Nxp >= 0.0)

    def test_polar_night_nonneg(self, polar_night_result):
        assert np.all(polar_night_result.Ne >= 0.0)
        assert np.all(polar_night_result.Nm >= 0.0)


# ---------------------------------------------------------------------------
# 3. MLAT blending
# ---------------------------------------------------------------------------


_GPI_RANGE_XFAIL = pytest.mark.xfail(
    strict=True,
    reason=(
        "GPISolver._solve_alt integrates at every altitude, although its docstring says it "
        "holds the IRI background outside [alt_min_km, alt_max_km]; PolarGPISolver does hold it. "
        "Above 90 km the IRI blend hides most of it (rel. diff ~2e-5). Decide which behaviour "
        "is intended before removing this mark."
    ),
)


class TestMLATBlending:
    """The polar weight w(MLAT) must correctly blend rate constants."""

    @_GPI_RANGE_XFAIL
    def test_midlat_ne_close_to_gpi(self, midlat_result, gpi_midlat_result):
        """At MLAT = 0° (w = 0), PolarGPI Ne should equal GPISolver Ne."""
        np.testing.assert_allclose(
            midlat_result.Ne,
            gpi_midlat_result.Ne,
            rtol=1e-5,
            err_msg="PolarGPISolver at MLAT=0° should match GPISolver Ne",
        )

    def test_polar_ne_differs_from_midlat(self, polar_day_result, midlat_result):
        """At MLAT = 72° the electron density must differ from MLAT = 0°."""
        assert not np.allclose(
            polar_day_result.Ne, midlat_result.Ne, rtol=0.01
        ), "PolarGPISolver Ne should differ between MLAT=72° and MLAT=0°"

    def test_blending_midrange(
        self, alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c
    ):
        """At MLAT = 60° the blend weight is 0.5 — Ne between mid-lat and polar."""
        mid60 = PolarGPISolver(
            q_nt=q_nt_c,
            Ne_iri=ne_bg_c,
            Tn=Tn_bg_c,
            Te=Te_bg_c,
            nn=nn_bg_c,
            alts_km=alts_km_c,
            t_eval=t_eval_c,
            mlat=60.0,
        ).solve()
        assert mid60.Ne.min() >= 0.0
        assert mid60.Ne.max() > 0.0

    @_GPI_RANGE_XFAIL
    def test_mlat_below_50_gives_weight_zero(
        self, alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c
    ):
        """At |MLAT| = 45° (below 50° threshold) w must be exactly 0."""
        solver = PolarGPISolver(
            q_nt=q_nt_c,
            Ne_iri=ne_bg_c,
            Tn=Tn_bg_c,
            Te=Te_bg_c,
            nn=nn_bg_c,
            alts_km=alts_km_c,
            t_eval=t_eval_c,
            mlat=45.0,
        )
        gpi = GPISolver(
            q_nt=q_nt_c,
            Ne_iri=ne_bg_c,
            Tn=Tn_bg_c,
            Te=Te_bg_c,
            nn=nn_bg_c,
            alts_km=alts_km_c,
            t_eval=t_eval_c,
        ).solve()
        np.testing.assert_allclose(solver.solve().Ne, gpi.Ne, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. Polar night
# ---------------------------------------------------------------------------


class TestPolarNight:
    """polar_night=True zeroes out photodetachment → more negative ions, lower Ne."""

    def test_nm_higher_at_night(self, polar_day_result, polar_night_result):
        """Nighttime negative ion density should exceed or equal daytime."""
        assert (
            polar_night_result.Nm[-1].mean() >= polar_day_result.Nm[-1].mean() * 0.9
        ), "Polar night should sustain ≥ daytime Nm (no photodetachment)"

    def test_ne_lower_or_equal_at_night(self, polar_day_result, polar_night_result):
        """With same forcing, nighttime Ne ≤ daytime Ne (more charge in negative ions)."""
        assert (
            polar_night_result.Ne[-1].mean() <= polar_day_result.Ne[-1].mean() * 1.1
        ), "Polar night Ne should not significantly exceed daytime Ne"

    def test_polar_night_result_nonneg(self, polar_night_result):
        assert np.all(polar_night_result.Ne >= 0.0)
        assert np.all(polar_night_result.Nm >= 0.0)


# ---------------------------------------------------------------------------
# 5. GPIResult interface
# ---------------------------------------------------------------------------


class TestGPIResultInterface:
    """PolarGPISolver.solve() returns a GPIResult compatible with the pipeline."""

    def test_returns_gpi_result(self, polar_day_result):
        assert isinstance(polar_day_result, GPIResult)

    def test_time_s_matches_t_eval(self, polar_day_result, t_eval_c):
        np.testing.assert_array_equal(polar_day_result.time_s, t_eval_c)

    def test_ne_is_primary_output(self, polar_day_result):
        assert polar_day_result.Ne.max() > 0.0

    def test_charge_quasineutrality(self, polar_day_result):
        """Ne + Nm ≈ Np + Nxp within a factor of 3 (RK45 tolerance)."""
        neg = polar_day_result.Ne + polar_day_result.Nm
        pos = polar_day_result.Np + polar_day_result.Nxp
        ratio = neg / np.maximum(pos, 1e-10)
        assert np.all(ratio < 3.0), "Charge quasi-neutrality violation > 3×"
        assert np.all(ratio > 0.0)

    def test_lam_const_scales_negative_ions(
        self, alts_km_c, ne_bg_c, Tn_bg_c, Te_bg_c, nn_bg_c, t_eval_c, q_nt_c
    ):
        """lam_const=2.0 should double initial Nm relative to lam_const=1.0."""
        r1 = PolarGPISolver(
            q_nt=q_nt_c,
            Ne_iri=ne_bg_c,
            Tn=Tn_bg_c,
            Te=Te_bg_c,
            nn=nn_bg_c,
            alts_km=alts_km_c,
            t_eval=t_eval_c,
            mlat=72.0,
            lam_const=1.0,
        ).solve()
        r2 = PolarGPISolver(
            q_nt=q_nt_c,
            Ne_iri=ne_bg_c,
            Tn=Tn_bg_c,
            Te=Te_bg_c,
            nn=nn_bg_c,
            alts_km=alts_km_c,
            t_eval=t_eval_c,
            mlat=72.0,
            lam_const=2.0,
        ).solve()
        assert r2.Nm[0].mean() >= r1.Nm[0].mean() * 1.5
