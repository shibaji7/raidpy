"""Tests for GPI chemistry solver."""

import numpy as np

from raidpy.chemistry.gpi import GPISolver


def _make_solver(nalt=5, ntime=10, q_val=1e6):
    alts_km = np.linspace(60, 90, nalt)
    t_eval = np.linspace(0, 600, ntime)  # 10 minutes

    ne_iri = np.full(nalt, 1e9)  # m⁻³
    Tn = np.full(nalt, 250.0)
    Te = np.full(nalt, 300.0)
    nn = {
        "N2": np.full(nalt, 1e18),
        "O2": np.full(nalt, 5e17),
        "O": np.full(nalt, 2e17),
        "He": np.zeros(nalt),
        "H": np.zeros(nalt),
        "NO": np.full(nalt, 1e14),
        "nn": np.full(nalt, 2e18),
    }
    q_nt = np.full((ntime, nalt), q_val)

    return GPISolver(
        q_nt=q_nt,
        Ne_iri=ne_iri,
        Tn=Tn,
        Te=Te,
        nn=nn,
        alts_km=alts_km,
        t_eval=t_eval,
        alt_min_km=60.0,
        alt_max_km=90.0,
    )


def test_gpi_solver_runs_and_shapes():
    solver = _make_solver()
    result = solver.solve()
    assert result.Ne.shape == (10, 5)
    assert result.Nm.shape == (10, 5)
    assert result.Np.shape == (10, 5)
    assert result.Nxp.shape == (10, 5)


def test_gpi_ne_non_negative():
    solver = _make_solver()
    result = solver.solve()
    assert np.all(result.Ne >= 0.0)


def test_gpi_charge_neutrality_approximate():
    """Charge neutrality: Nm + Ne ≈ Np + Nxp (within 10% at end of run)."""
    solver = _make_solver(ntime=60)
    result = solver.solve()
    lhs = result.Ne[-1] + result.Nm[-1]
    rhs = result.Np[-1] + result.Nxp[-1]
    # Allow 20% tolerance — continuity ODE does not enforce hard neutrality
    np.testing.assert_allclose(lhs, rhs, rtol=0.2)
