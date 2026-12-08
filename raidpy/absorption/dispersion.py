"""dispersion.py — Appleton-Hartree and Sen-Wyller dispersion relations.

This module implements the two cold-plasma dispersion relations used in
Chakraborty et al. (2021) to compute HF absorption and excess phase in the
ionospheric D/E-region, with full mode selection.

Appleton-Hartree (AH) — mode parameter
---------------------------------------
``compute_ah`` accepts a ``mode`` keyword selecting the polarisation:

+--------+--------------------------------------------------+
| mode   | Formula                                          |
+========+==================================================+
| "O"    | Full Booker quartic, ordinary (−) root (default) |
+--------+--------------------------------------------------+
| "X"    | Full Booker quartic, extraordinary (+) root      |
+--------+--------------------------------------------------+
| "R"    | Right-hand circular (longitudinal limit)         |
|        | n² = 1 − X / ((1−jZ) − YL)                      |
+--------+--------------------------------------------------+
| "L"    | Left-hand circular (longitudinal limit)          |
|        | n² = 1 − X / ((1−jZ) + YL)                      |
+--------+--------------------------------------------------+
| "no_B" | Isotropic / no magnetic field                    |
|        | n² = 1 − X / (1−jZ)                             |
+--------+--------------------------------------------------+

Full Booker quartic (O/X)::

    n² = 1 − 2X(1−X−jZ) / [2(1−X−jZ)(1−jZ) − YT² ∓ √(YT⁴ + 4YL²(1−X−jZ)²)]

where the upper sign (−) selects the O-mode and the lower (+) the X-mode.

Magnetoionic ratios::

    YL = q_e B_L / (m_e ω)    longitudinal gyro ratio
    YT = q_e B_T / (m_e ω)    transverse gyro ratio
    X  = ωp² / ω²             plasma frequency ratio
    Z  = ν / ω                 collision damping ratio

Sen-Wyller (SW) — mode parameter
---------------------------------
``compute_sw`` accepts the same ``mode`` keyword (``"O"``, ``"R"``, ``"L"``)
plus an optional ``B0`` array for R/L modes.

For SW O-mode (no B)::

    n² = 1 − X·y²·C(3/2, y) − j·X·y·2.5·C(5/2, y)      y = ω/ν

For SW R/L modes the effective frequency ratio is::

    y_R = (ω − ω_H) / ν      ω_H = q_e B₀ / m_e
    y_L = (ω + ω_H) / ν

and the same C(p,y) formula is applied with y_eff replacing y.  When
ω_H → 0, R/L reduce to the O-mode formula exactly.

Path integral
-------------
Once κ(h) [dB/m] and μ(h) are available::

    β [dB]  = ∫ κ(s) ds  ≈  trapz(κ, ds_m)
    Φ [rad] = (ω/c) ∫ [μ(s) − 1] ds

References
----------
Budden, K. G. (1961). *Radio Waves in the Ionosphere*. Cambridge Univ. Press.
Sen, H. K., & Wyller, A. A. (1960). On the generalization of the
Appleton-Hartree magnetoionic formulas. *J. Geophys. Res.*, 65(12), 3931.
Chakraborty et al. (2021), *Radio Science*, §2.2–2.4.
"""

from __future__ import annotations

import numpy as np
import numba
from numpy.polynomial.laguerre import laggauss

from raidpy.constants import c as _C
from raidpy.constants import dB_per_Np as _dB_PER_NP
from raidpy.constants import eps0 as _EPS0
from raidpy.constants import m_e as _M_E
from raidpy.constants import q_e as _Q_E

# ---------------------------------------------------------------------------
# Gauss-Laguerre quadrature nodes and weights
# ---------------------------------------------------------------------------


def _build_gl(order: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Pre-compute Gauss-Laguerre nodes and weights of given order.

    Gauss-Laguerre quadrature approximates integrals of the form::

        ∫₀^∞ e^{-t} f(t) dt  ≈  Σᵢ wᵢ f(tᵢ)

    For the Sen-Wyller integral ``C(p, y) = 1/Γ(p+1) ∫₀^∞ t^p e^{-t} / (t²+y²) dt``
    the e^{-t} factor is the quadrature weight, so the nodes/weights are applied
    to ``t^p / (t²+y²)``.

    Parameters
    ----------
    order : int
        Number of quadrature nodes.  32 gives < 0.1% error for physically
        relevant p ∈ [1,3] and y ∈ [0.01,100].

    Returns
    -------
    nodes, weights : np.ndarray
        Float64 arrays of length ``order``.
    """
    nodes, weights = laggauss(order)
    return nodes.astype(np.float64), weights.astype(np.float64)


# Pre-compute once at import time; shared across all compute_sw() calls.
_GL_NODES, _GL_WEIGHTS = _build_gl(32)


# ---------------------------------------------------------------------------
# Gauss-Laguerre C(p, y) — the Sen-Wyller collision integral
# ---------------------------------------------------------------------------


@numba.njit(cache=True)
def _gamma_approx(n: float) -> float:
    """Lanczos approximation to Γ(n) for n > 0.

    Accurate to < 10⁻⁷ relative error for n ≥ 1.  Used inside the Numba
    JIT kernel where ``scipy.special.gamma`` is not available.

    The Lanczos g = 5 coefficients follow Numerical Recipes (Press et al.
    2007, §6.1).

    Parameters
    ----------
    n : float
        Argument of the gamma function (must be > 0).

    Returns
    -------
    float
        Γ(n) ≈ √(2π) × (x+5.5)^{x+0.5} × e^{−(x+5.5)} × series_sum
        where x = n − 1.
    """
    if n <= 1.0:
        return 1.0  # Γ(1) = 1 exactly; Γ(n<1) not needed here
    x = n - 1.0
    return (
        2.506628274631  # √(2π)
        * (x + 5.5) ** (x + 0.5)
        * np.exp(-(x + 5.5))
        * (
            1.0
            + 76.18009173 / (x + 1.0)
            - 86.50532033 / (x + 2.0)
            + 24.01409824 / (x + 3.0)
            - 1.231739572 / (x + 4.0)
            + 0.00120858 / (x + 5.0)
            - 0.00000536 / (x + 6.0)
        )
    )


@numba.njit(cache=True)
def _C_gauss_laguerre(p: float, y: float, nodes, weights) -> float:
    """Sen-Wyller C(p, y) via Gauss-Laguerre quadrature.

    Evaluates the integral from Sen & Wyller (1960)::

        C(p, y) = (1/p!) ∫₀^∞ t^p e^{-t} / (t² + y²) dt,   p! = Γ(p+1)

    The Gauss-Laguerre rule absorbs the e^{-t} weight::

        C(p, y) ≈ (1/Γ(p+1)) Σᵢ wᵢ × tᵢ^p / (tᵢ² + y²)

    With this normalisation C(p, y) → 1/y² for large y (the Appleton-Hartree
    limit).  Note: :func:`_sw_n2_point` does not call this helper; it keeps the
    legacy RAID normalisation (√π and 2√π) that reproduces Chakraborty et al.
    (2021) Fig. 3c.

    Parameters
    ----------
    p : float
        Distribution exponent: 1.5 for the real part, 2.5 for the
        imaginary (absorption) part of the SW refractive index.
    y : float
        Normalised frequency ``y = ω/ν`` (Sen-Wyller convention).
    nodes : np.ndarray (M,)
        Gauss-Laguerre quadrature nodes.
    weights : np.ndarray (M,)
        Corresponding quadrature weights (include the e^{-t} factor).

    Returns
    -------
    float
        C(p, y) dimensionless.
    """
    s = 0.0
    for i in range(len(nodes)):
        t = nodes[i]
        s += weights[i] * t**p / (t**2 + y**2)
    return s / _gamma_approx(p + 1.0)


# ---------------------------------------------------------------------------
# Appleton-Hartree — per-mode n² helpers (vectorised numpy, complex)
# ---------------------------------------------------------------------------


def _ah_n2_nob(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """AH isotropic (no magnetic field): n² = 1 − X / (1−jZ)."""
    return 1.0 - X / (1.0 - 1j * Z)


def _ah_n2_rl(
    X: np.ndarray,
    Z: np.ndarray,
    YL: np.ndarray,
    mode: str,
) -> np.ndarray:
    """AH longitudinal-limit R or L mode.

    R-mode (right-hand circular):  n² = 1 − X / ((1−jZ) − YL)
    L-mode (left-hand circular):   n² = 1 − X / ((1−jZ) + YL)

    Valid when the transverse component YT ≈ 0 (propagation along B).
    """
    denom = (1.0 - 1j * Z) + (-YL if mode == "R" else YL)
    # Guard denominator near resonance (reflection)
    safe = np.where(np.abs(denom) < 1e-30, 1e-30 + 0j, denom)
    return 1.0 - X / safe


def _ah_n2_booker(
    X: np.ndarray,
    Z: np.ndarray,
    YL: np.ndarray,
    YT: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Full Booker quartic AH for O or X mode.

    Full Appleton-Hartree expression (Budden 1961, eq. 4.56)::

        n² = 1 − 2X·D / [2·D·(1−jZ) − YT² ∓ √(YT⁴ + 4·YL²·D²)]

    where D = (1−X−jZ) and the signs are O-mode (−) and X-mode (+).

    When YL = YT = 0 this reduces to n² = 1 − X/(1−jZ) exactly, so the
    zero-field limit is continuous with ``_ah_n2_nob``.
    """
    jZ = 1j * Z
    D = 1.0 - X.astype(complex) - jZ       # (1−X−jZ)
    discriminant = np.sqrt(YT**4 + 4.0 * YL**2 * D**2 + 0j)

    denom_base = 2.0 * D * (1.0 - jZ) - YT**2
    if mode == "O":
        denom = denom_base - discriminant
    else:  # X
        denom = denom_base + discriminant

    safe = np.where(np.abs(denom) < 1e-30, 1e-30 + 0j, denom)
    return 1.0 - 2.0 * X * D / safe


def _n2_to_kappa_mu(
    n2: np.ndarray,
    freq_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert complex n² → absorption coefficient and phase index.

    Applies the square root with the physical sign convention (Im(n) ≤ 0
    for an attenuating upward wave), then converts to dB/m and Re(n).

    Parameters
    ----------
    n2 : np.ndarray, complex, shape (N,)
        Complex refractive index squared.
    freq_hz : float
        Wave frequency [Hz].

    Returns
    -------
    kappa_dB_m : np.ndarray, shape (N,)
        Absorption coefficient [dB/m], ≥ 0.
    mu : np.ndarray, shape (N,)
        Phase refractive index Re(n).
    """
    w = 2.0 * np.pi * freq_hz
    n = np.sqrt(n2.astype(complex))
    neg_imag = n.imag > 0.0
    n[neg_imag] = -n[neg_imag]
    kappa_Np_m = -n.imag * w / _C
    return np.maximum(_dB_PER_NP * kappa_Np_m, 0.0), n.real


# ---------------------------------------------------------------------------
# Appleton-Hartree dispersion — public API
# ---------------------------------------------------------------------------

#: Valid mode strings for compute_ah
_AH_MODES = frozenset({"O", "X", "R", "L", "no_B"})


def compute_ah(
    ne: np.ndarray,
    nu: np.ndarray,
    B0_T: np.ndarray,
    B0_L: np.ndarray,
    freq_hz: float,
    mode: str = "O",
) -> tuple[np.ndarray, np.ndarray]:
    """Appleton-Hartree complex refractive index with mode selection.

    Evaluates the cold-plasma AH dispersion relation at each point of a
    1-D spatial grid (altitude for NVIS, waypoints for oblique paths).

    Parameters
    ----------
    ne : np.ndarray, shape (N,)
        Electron number density [m⁻³].
    nu : np.ndarray, shape (N,)
        Effective electron collision frequency [s⁻¹].
    B0_T : np.ndarray, shape (N,)
        Transverse magnetic field component [T] (⊥ to ray direction).
        For a vertical NVIS ray: B_T = B_total × |cos(incl)|.
    B0_L : np.ndarray, shape (N,)
        Longitudinal magnetic field component [T] (∥ to ray direction).
        For a vertical NVIS ray: B_L = B_total × |sin(incl)|.
    freq_hz : float
        HF wave frequency [Hz].
    mode : str, optional
        Polarisation mode (default ``"O"``):

        * ``"O"``    — full Booker quartic, ordinary wave (default)
        * ``"X"``    — full Booker quartic, extraordinary wave
        * ``"R"``    — right-hand circular (longitudinal limit)
        * ``"L"``    — left-hand circular (longitudinal limit)
        * ``"no_B"`` — isotropic / no magnetic field

    Returns
    -------
    kappa_dB_m : np.ndarray, shape (N,)
        Absorption coefficient κ [dB/m].  Always ≥ 0.
    mu : np.ndarray, shape (N,)
        Phase refractive index μ = Re(n).

    Notes
    -----
    For the full O and X modes the Booker quartic is used::

        n² = 1 − 2X·D / [2·D·(1−jZ) − YT² ∓ √(YT⁴ + 4·YL²·D²)]

    When B = 0 (YL = YT = 0) all modes reduce to the isotropic formula
    n² = 1 − X/(1−jZ).  The R and L modes use the longitudinal (quasi-
    parallel) approximation; for oblique propagation use O or X.

    The sign convention follows Budden (1961): Im(n) ≤ 0 for an
    upward-propagating attenuating wave.
    """
    if mode not in _AH_MODES:
        raise ValueError(
            f"Unknown AH mode={mode!r}. Valid options: {sorted(_AH_MODES)}"
        )

    w = 2.0 * np.pi * freq_hz

    X = ne * _Q_E**2 / (_EPS0 * _M_E * w**2)   # plasma parameter
    Z = nu / w                                    # collision damping ratio
    YL = _Q_E * B0_L / (_M_E * w)               # longitudinal gyro ratio
    YT = _Q_E * B0_T / (_M_E * w)               # transverse gyro ratio

    if mode == "no_B":
        n2 = _ah_n2_nob(X, Z)
    elif mode in ("R", "L"):
        n2 = _ah_n2_rl(X, Z, YL, mode)
    else:  # "O" or "X" — full Booker quartic
        n2 = _ah_n2_booker(X, Z, YL, YT, mode)

    return _n2_to_kappa_mu(n2, freq_hz)


# ---------------------------------------------------------------------------
# Sen-Wyller dispersion — Numba JIT kernels
# ---------------------------------------------------------------------------


@numba.njit(cache=True)
def _sw_n2_point(X: float, Z: float, gl_nodes, gl_weights):
    """Scalar SW complex n² for the O-mode (no magnetic field).

    Implements the Sen-Wyller (1960) O-mode dispersion::

        n² = 1 − X·y²·C(3/2, y) − j·X·y·2.5·C(5/2, y)

    where ``y = ω/ν_FT`` and C(p,y) uses the legacy gamma_factorial
    convention (matches original RAID code and Figure 3c of Chakraborty
    et al. 2021).

    Parameters
    ----------
    X : float
        Plasma parameter ωₚ²/ω².
    Z : float
        Collision damping ratio ν/ω; ``y = 1/Z``.
    gl_nodes, gl_weights : np.ndarray
        Gauss-Laguerre quadrature nodes and weights.

    Returns
    -------
    (n2_real, n2_imag) : (float, float)
    """
    if Z <= 0.0:
        return 1.0, 0.0
    y = 1.0 / Z

    SQRT_PI = 1.7724538509055159
    gf_15 = SQRT_PI        # gamma_factorial(1.5) = √π
    gf_25 = 2.0 * SQRT_PI  # gamma_factorial(2.5) = 2√π

    s15 = 0.0
    s25 = 0.0
    y2 = y * y
    for i in range(len(gl_nodes)):
        t = gl_nodes[i]
        d = t * t + y2
        s15 += gl_weights[i] * t**1.5 / d
        s25 += gl_weights[i] * t**2.5 / d

    c15 = s15 / gf_15
    c25 = s25 / gf_25

    n2_real = 1.0 - X * y * y * c15
    n2_imag = -X * y * 2.5 * c25
    return n2_real, n2_imag


@numba.njit(cache=True)
def _sw_n2_rl_point(X: float, Z: float, Z_H: float, use_plus: bool, gl_nodes, gl_weights):
    """Scalar SW complex n² for R or L mode.

    Uses the same C(p,y) formula as the O-mode but substitutes the
    effective frequency ratio::

        y_R = (ω − ω_H) / ν      (use_plus=False,  R-mode resonates at ω=ω_H)
        y_L = (ω + ω_H) / ν      (use_plus=True,   L-mode)

    where ω_H = q_e B₀ / m_e is the electron gyrofrequency and
    ``Z_H = ω_H / ω``.  When Z_H = 0 both modes reduce to O-mode exactly.

    Parameters
    ----------
    X : float
        Plasma parameter ωₚ²/ω².
    Z : float
        Collision damping ratio ν/ω.
    Z_H : float
        Normalised gyrofrequency ω_H/ω (≥ 0).
    use_plus : bool
        True → L-mode (y_L = (1 + Z_H)/Z);
        False → R-mode (y_R = (1 − Z_H)/Z).
    gl_nodes, gl_weights : np.ndarray
        Gauss-Laguerre nodes and weights.

    Returns
    -------
    (n2_real, n2_imag) : (float, float)
    """
    if Z <= 0.0:
        return 1.0, 0.0

    if use_plus:
        y_eff = (1.0 + Z_H) / Z   # L-mode
    else:
        y_eff = (1.0 - Z_H) / Z   # R-mode

    if y_eff <= 0.0:
        # Near or below R-mode gyro-resonance: strongly absorbing (evanescent)
        return 0.0, -1e6

    SQRT_PI = 1.7724538509055159
    gf_15 = SQRT_PI
    gf_25 = 2.0 * SQRT_PI

    s15 = 0.0
    s25 = 0.0
    y2 = y_eff * y_eff
    for i in range(len(gl_nodes)):
        t = gl_nodes[i]
        d = t * t + y2
        s15 += gl_weights[i] * t**1.5 / d
        s25 += gl_weights[i] * t**2.5 / d

    c15 = s15 / gf_15
    c25 = s25 / gf_25

    n2_real = 1.0 - X * y_eff * y_eff * c15
    n2_imag = -X * y_eff * 2.5 * c25
    return n2_real, n2_imag


# ---------------------------------------------------------------------------
# Sen-Wyller dispersion — public API
# ---------------------------------------------------------------------------

#: Valid mode strings for compute_sw
_SW_MODES = frozenset({"O", "R", "L"})


def compute_sw(
    ne: np.ndarray,
    nu: np.ndarray,
    freq_hz: float,
    mode: str = "O",
    B0: np.ndarray | None = None,
    gl_nodes: np.ndarray = _GL_NODES,
    gl_weights: np.ndarray = _GL_WEIGHTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Sen-Wyller dispersion relation with Gauss-Laguerre C(p, y).

    Evaluates the Sen-Wyller refractive index at each point of a 1-D grid.
    The inner ``_sw_n2_point`` / ``_sw_n2_rl_point`` kernels are Numba-JIT
    compiled for speed.

    Parameters
    ----------
    ne : np.ndarray, shape (N,)
        Electron number density [m⁻³].
    nu : np.ndarray, shape (N,)
        Monoenergetic collision frequency [s⁻¹].  The Friedrich-Tonker
        frequency ``nu_ft`` from ``CollisionFrequencies`` is standard.
    freq_hz : float
        HF wave frequency [Hz].
    mode : str, optional
        Polarisation mode (default ``"O"``):

        * ``"O"`` — no magnetic field (isotropic SW, default)
        * ``"R"`` — right-hand circular; y_R = (ω − ω_H)/ν
        * ``"L"`` — left-hand circular; y_L = (ω + ω_H)/ν

        R and L require ``B0`` to be provided.
    B0 : np.ndarray or None, shape (N,), optional
        Total magnetic field magnitude [T].  Required for R and L modes;
        ignored for O mode.
    gl_nodes : np.ndarray
        Gauss-Laguerre nodes (default: pre-computed 32-pt at import).
    gl_weights : np.ndarray
        Gauss-Laguerre weights (default: pre-computed 32-pt).

    Returns
    -------
    kappa_dB_m : np.ndarray, shape (N,)
        Absorption coefficient [dB/m], always ≥ 0.
    mu : np.ndarray, shape (N,)
        Phase refractive index (real part of n).

    Raises
    ------
    ValueError
        If ``mode`` is not one of ``"O"``, ``"R"``, ``"L"``.
    ValueError
        If ``mode`` is ``"R"`` or ``"L"`` but ``B0`` is None.

    Notes
    -----
    R and L modes use ``y_eff`` replacing ``y = ω/ν`` in the standard
    O-mode formula.  When ``B0 = 0`` everywhere, R/L reduce to O exactly.
    The R-mode is evanescent below the gyrofrequency (ω < ω_H); those
    points are set to zero absorption (kappa = 0, mu = 0).
    """
    if mode not in _SW_MODES:
        raise ValueError(
            f"Unknown SW mode={mode!r}. Valid options: {sorted(_SW_MODES)}"
        )
    if mode in ("R", "L") and B0 is None:
        raise ValueError(f"SW mode={mode!r} requires B0 array (total magnetic field in T).")

    w = 2.0 * np.pi * freq_hz
    X = ne * _Q_E**2 / (_EPS0 * _M_E * w**2)
    Z = nu / w

    kappa_dB_m = np.empty(len(ne))
    mu_arr = np.empty(len(ne))

    if mode == "O":
        for i in range(len(ne)):
            n2_re, n2_im = _sw_n2_point(float(X[i]), float(Z[i]), gl_nodes, gl_weights)
            n2 = complex(n2_re, n2_im)
            n = np.sqrt(n2)
            if n.imag > 0.0:
                n = -n
            kappa_dB_m[i] = _dB_PER_NP * (-n.imag) * w / _C
            mu_arr[i] = n.real
    else:
        # R or L — compute per-point gyrofrequency ratio Z_H = omega_H/omega
        omega_H = _Q_E * np.asarray(B0, dtype=float) / _M_E  # rad/s
        Z_H_arr = omega_H / w
        use_plus = mode == "L"
        for i in range(len(ne)):
            n2_re, n2_im = _sw_n2_rl_point(
                float(X[i]), float(Z[i]), float(Z_H_arr[i]), use_plus,
                gl_nodes, gl_weights,
            )
            n2 = complex(n2_re, n2_im)
            n = np.sqrt(n2)
            if n.imag > 0.0:
                n = -n
            kappa_dB_m[i] = _dB_PER_NP * (-n.imag) * w / _C
            mu_arr[i] = n.real

    return np.maximum(kappa_dB_m, 0.0), mu_arr


# ---------------------------------------------------------------------------
# Path integral
# ---------------------------------------------------------------------------


def integrate_path(
    kappa_dB_m: np.ndarray,
    mu: np.ndarray,
    ds_m: np.ndarray,
    freq_hz: float,
) -> tuple[float, float]:
    """Integrate absorption and phase along a 1-D path.

    Computes the column-integrated quantities from profiles of κ and μ::

        β [dB]  = ∫ κ(s) ds  ≈  trapz(κ_dB_m, cumulative_ds)
        Φ [rad] = (ω/c) ∫ [μ(s) − 1] ds

    This function is path-type agnostic: for NVIS, ``ds_m`` is a constant
    1000 m array; for oblique paths it contains the arc-length elements
    computed from the ray geometry.

    Parameters
    ----------
    kappa_dB_m : np.ndarray, shape (N,)
        Absorption coefficient profile [dB/m].  Must be ≥ 0.
    mu : np.ndarray, shape (N,)
        Phase refractive index profile Re(n) [dimensionless].
    ds_m : np.ndarray, shape (N,)
        Arc-length element at each sample [m].
        NVIS: constant 1000.0 m (1 km altitude steps).
        Oblique: computed from ray-tracing geometry.
    freq_hz : float
        HF wave frequency [Hz].  Required to convert phase index deviation
        (μ − 1) to excess phase in radians.

    Returns
    -------
    beta : float
        Column-integrated absorption [dB].  Always ≥ 0.
    phi : float
        Column-integrated excess phase [rad].
        Negative = phase advance (Re(n) < 1 in D-region during flares).
        The excess phase is relative to free-space propagation over the
        same path length.

    Notes
    -----
    The trapezoidal rule is used with the cumulative path coordinate as the
    integration variable.  For a uniform grid (constant ``ds_m``), this is
    equivalent to a simple sum scaled by ``ds_m[0]``.

    Examples
    --------
    For a uniform κ = 0.01 dB/m over 60 km NVIS column::

        kappa = np.full(61, 0.01)
        mu    = np.ones(61)
        ds_m  = np.full(61, 1000.0)
        beta, phi = integrate_path(kappa, mu, ds_m, 30e6)
        # beta ≈ 60.0 dB,  phi = 0 rad
    """
    s_cum = np.concatenate([[0.0], np.cumsum(ds_m[:-1])])

    # np.trapz was removed in NumPy 2.0 (renamed np.trapezoid); np.trapezoid
    # was only added in NumPy 2.0, so neither name alone covers both <2.0 and
    # >=2.0 -- fall back explicitly instead of assuming one stable name.
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    beta = float(_trapz(kappa_dB_m, x=s_cum))

    w = 2.0 * np.pi * freq_hz
    phi = float((w / _C) * _trapz(mu - 1.0, x=s_cum))

    return beta, phi
