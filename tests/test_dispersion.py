"""Tests for AH and SW dispersion relations."""

import numpy as np
import pytest

from raidpy.absorption.dispersion import compute_ah, compute_sw, integrate_path


def _sample_profile(nalt=61):
    ne = np.linspace(1e8, 1e10, nalt)  # m⁻³
    nu = np.linspace(1e5, 5e6, nalt)  # s⁻¹
    B_T = np.full(nalt, 2e-5)  # T
    B_L = np.full(nalt, 4e-5)
    return ne, nu, B_T, B_L


def test_ah_no_plasma_returns_zero_absorption():
    """No plasma → no absorption."""
    nalt = 61
    ne = np.zeros(nalt)
    nu = np.ones(nalt) * 1e6
    B_T = np.zeros(nalt)
    B_L = np.zeros(nalt)
    kappa, mu = compute_ah(ne, nu, B_T, B_L, freq_hz=30e6)
    np.testing.assert_allclose(kappa, 0.0, atol=1e-10)


def test_ah_mu_approaches_unity_no_plasma():
    """No plasma → Re(n) = 1."""
    nalt = 10
    ne, nu, B_T, B_L = _sample_profile(nalt)
    kappa, mu = compute_ah(np.zeros(nalt), nu, B_T, B_L, 30e6)
    np.testing.assert_allclose(mu, 1.0, atol=1e-10)


def test_sw_kappa_non_negative():
    ne, nu, _, _ = _sample_profile(61)
    kappa, _ = compute_sw(ne, nu, freq_hz=30e6)
    assert np.all(kappa >= 0.0)


def test_integrate_path_nvis():
    """NVIS path: ds=1 km over 61 alts = 60 km column."""
    nalt = 61
    ds_m = np.full(nalt, 1000.0)
    kappa = np.ones(nalt)  # 1 dB/m
    mu = np.ones(nalt)  # Re(n) = 1 → phase = 0
    beta, phi = integrate_path(kappa, mu, ds_m, 30e6)
    assert beta == pytest.approx(60e3, rel=1e-3)  # 60 km × 1 dB/m
    assert phi == pytest.approx(0.0, abs=1e-6)


def test_sw_c_function_GL_consistency():
    """C(p,y) via GL should match scipy.integrate.quad of the Sen-Wyller integral."""
    from math import gamma

    from scipy.integrate import quad

    from raidpy.absorption.dispersion import _GL_NODES, _GL_WEIGHTS, _C_gauss_laguerre

    def C_scipy(p, y):
        # Sen & Wyller (1960): C_p(y) = (1/p!) * int_0^inf t^p e^-t / (t^2 + y^2) dt
        def integrand(t):
            return t**p * np.exp(-t) / (t**2 + y**2)

        val, _ = quad(integrand, 0, np.inf)
        return val / gamma(p + 1)

    # p = 3/2 and 5/2 enter the SW refractive index; y spans the D-region range.
    for p in [1.5, 2.5]:
        for y in [0.5, 1.0, 2.0, 10.0]:
            c_gl = _C_gauss_laguerre(p, y, _GL_NODES, _GL_WEIGHTS)
            c_ref = C_scipy(p, y)
            assert (
                abs(c_gl - c_ref) / max(abs(c_ref), 1e-12) < 0.01
            ), f"C({p},{y}): GL={c_gl:.6f} vs scipy={c_ref:.6f}"
    # Appleton-Hartree limit: C_p(y) -> 1/y^2 for large y
    for p in [1.5, 2.5]:
        y = 100.0
        c = _C_gauss_laguerre(p, y, _GL_NODES, _GL_WEIGHTS)
        assert abs(c * y**2 - 1.0) < 0.01, f"C({p},{y}) * y^2 = {c * y**2:.4f}, expected 1"
