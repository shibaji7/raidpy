"""Reproduce Figure 3 of Chakraborty et al. (2021): altitude profiles.

Event:   2015-03-11, X2.1 flare, GOES-15
Station: Ottawa (OTT), 45.4°N, -75.5°E
Freq:    30 MHz

Figure layout (2 time points × 3 panel types):
  Row 1:  Pre-flare  (16:02 UT, t=2 min)
  Row 2:  Flare peak (16:22 UT, t=22 min)
  Col a:  Ion density profiles (Ne, Nm, Np, Nxp)  [m⁻³]
  Col b:  Collision frequency profiles (ν_SN, ν_ME, ν_CC, ν_MB)  [s⁻¹]
  Col c:  Absorption coefficient profiles (β_AH+SN, β_AH+CC, β_AH+MB, β_SW+ME) [dB/km]

Expected from paper (Table 3):
  Peak absorption (β integrated over 60-120 km):
    AH+SN = 0.32 dB, AH+CC = 0.31 dB, AH+MB = 1.34 dB, SW+ME = 0.28 dB
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.interpolate import interp1d

from raidpy.absorption.collision import compute_collision
from raidpy.absorption.dispersion import compute_ah, compute_sw
from raidpy.chemistry.gpi import GPISolver

# ---- raidpy modules ----
from raidpy.ionosphere.background import get_background
from raidpy.irradiance.chapman import production_rate
from raidpy.irradiance.euvac import Euvac

# ---------------------------------------------------------------------------
# Event configuration
# ---------------------------------------------------------------------------
LAT, LON = 45.4, -75.5  # Ottawa, ON
FREQ_HZ = 30.0e6  # 30 MHz riometer
F107D = 148.0  # daily F10.7 for 2015-03-11
F107A = 134.0  # 81-day average
START = datetime(2015, 3, 11, 16, 0, tzinfo=timezone.utc)
DT_MIN = 1.0  # 1-min time step
NTIME = 60  # 60-min simulation
ALTS_KM = np.arange(60.0, 121.0, 1.0)  # 61 altitude levels

IDX_PREFLARE = 2  # 16:02 UT (t = 2 min)
IDX_PEAK = 22  # 16:22 UT (t = 22 min, flare peak)

# ---------------------------------------------------------------------------
# Step 1: Background ionosphere (IRI-2020 + MSIS-2.0 + IGRF-13)
# ---------------------------------------------------------------------------
print("Computing background ionosphere …")
bg = get_background(START, lat=LAT, lon=LON, alts_km=ALTS_KM)

# ---------------------------------------------------------------------------
# Step 2: Synthetic GOES XRS time series for the X2.2 flare
# ---------------------------------------------------------------------------
# Model: XRSB rises from ~3e-8 (pre-flare) to 2.2e-4 W/m² (X2.2 peak) over
# 20 min starting at t=2 min; then exponential decay with τ=25 min.
# XRSA ≈ XRSB / 30 (typical ratio for X-class; Aschwanden 2006).
t_min = np.arange(NTIME, dtype=float)  # 0, 1, …, 59 min
t_rise = 20.0  # rise duration, min
t_peak = float(IDX_PEAK)  # peak at t=22 min
xrsb_bg = 3.0e-8  # quiet background [W m⁻²]
xrsb_peak = 2.2e-4  # X2.2 peak
xrsa_ratio = 1.0 / 30.0  # XRSA/XRSB ratio

# Rise phase: exponential from IDX_PREFLARE to IDX_PEAK
xrsb = np.full(NTIME, xrsb_bg)
for i in range(IDX_PREFLARE, IDX_PEAK):
    frac = (i - IDX_PREFLARE) / (t_peak - IDX_PREFLARE)
    xrsb[i] = xrsb_bg * (xrsb_peak / xrsb_bg) ** frac
xrsb[IDX_PEAK] = xrsb_peak
# Decay phase: exponential with 25-min e-folding time
for i in range(IDX_PEAK + 1, NTIME):
    dt = float(i - IDX_PEAK)
    xrsb[i] = max(xrsb_bg, xrsb_peak * np.exp(-dt / 25.0))

xrsa = xrsb * xrsa_ratio

# Pack into xr.Dataset matching what fetch_xrs() returns
times_dt64 = np.array(
    [START + timedelta(minutes=float(m)) for m in t_min], dtype="datetime64[ns]"
)
xrs_ds = xr.Dataset(
    {"xrsa_W_m2": ("time", xrsa), "xrsb_W_m2": ("time", xrsb)},
    coords={"time": times_dt64},
)

# ---------------------------------------------------------------------------
# Step 3: EUVAC+ solar flux time series (ntime, 37)
# ---------------------------------------------------------------------------
print("Building EUVAC flux time series …")
flux_nt37 = Euvac.from_goes_dataset(F107D, F107A, xrs_ds, times=times_dt64)

# ---------------------------------------------------------------------------
# Step 4: Solar zenith angle series
# ---------------------------------------------------------------------------
try:
    from pysolar.solar import get_altitude

    chi_deg = np.empty(NTIME)
    for i in range(NTIME):
        ts = START + timedelta(minutes=float(i))
        elev = get_altitude(LAT, LON, ts)
        chi_deg[i] = 90.0 - elev
    print(f"SZA at flare peak ({IDX_PEAK} min): {chi_deg[IDX_PEAK]:.1f}°")
except ImportError:
    chi_deg = np.full(NTIME, 60.0)
    print("pysolar not found — using χ = 60°")

# ---------------------------------------------------------------------------
# Step 5: Chapman production rate q(h, t)
# ---------------------------------------------------------------------------
print("Computing Chapman production rate …")
q_nt = production_rate(
    flux_nt37, bg.nn, bg.Tn, chi_deg, ALTS_KM
)  # (NTIME, nalt) m⁻³ s⁻¹
print(f"  q at 70 km, pre-flare:  {q_nt[IDX_PREFLARE, 10]:.2e} m⁻³ s⁻¹")
print(f"  q at 70 km, flare peak: {q_nt[IDX_PEAK,      10]:.2e} m⁻³ s⁻¹")

# ---------------------------------------------------------------------------
# Step 6: GPI 4-species ODE solver
# ---------------------------------------------------------------------------
print("Running GPI chemistry solver …")
t_eval = np.arange(NTIME) * 60.0  # seconds

solver = GPISolver(
    q_nt=q_nt,
    Ne_iri=bg.ne,
    Tn=bg.Tn,
    Te=bg.Te,
    nn=bg.nn,
    alts_km=ALTS_KM,
    t_eval=t_eval,
    ode_method="RK4",
)
gpi = solver.solve()

# Alias for readability
Ne = gpi.Ne  # (NTIME, nalt)
Nm = gpi.Nm
Np = gpi.Np
Nxp = gpi.Nxp

print(f"  Ne at 70 km, pre-flare:  {Ne[IDX_PREFLARE, 10]:.2e} m⁻³")
print(f"  Ne at 70 km, flare peak: {Ne[IDX_PEAK,      10]:.2e} m⁻³")

# ---------------------------------------------------------------------------
# Step 7: Magnetic field decomposition (same as swf.py lines 215-218)
# ---------------------------------------------------------------------------
B_L = bg.B_total * np.abs(np.sin(np.deg2rad(bg.B_incl)))  # field-aligned
B_T = bg.B_total * np.abs(np.cos(np.deg2rad(bg.B_incl)))  # perpendicular

# ---------------------------------------------------------------------------
# Step 8: Collision frequencies and absorption profiles at the two time points
# ---------------------------------------------------------------------------
results = {}
for label, idx in [("pre_flare", IDX_PREFLARE), ("peak", IDX_PEAK)]:
    ne_h = Ne[idx]
    col = compute_collision(Te=bg.Tn, Tn=bg.Tn, nn=bg.nn, ne=ne_h)

    k_sn, mu_sn = compute_ah(ne_h, col.nu_sn, B_T, B_L, FREQ_HZ)
    k_cc, mu_cc = compute_ah(ne_h, col.nu_av_cc, B_T, B_L, FREQ_HZ)
    k_mb, mu_mb = compute_ah(ne_h, col.nu_av_mb, B_T, B_L, FREQ_HZ)
    k_sw, mu_sw = compute_sw(ne_h, col.nu_ft, FREQ_HZ)

    results[label] = dict(
        ne=ne_h,
        nm=Nm[idx],
        np_=Np[idx],
        nxp=Nxp[idx],
        nu_sn=col.nu_sn,
        nu_ft=col.nu_ft,  # monoenergetic = ν_ME for Sen-Wyller
        nu_cc=col.nu_av_cc,
        nu_mb=col.nu_av_mb,
        kappa_sn=k_sn * 1e3,  # dB/m → dB/km
        kappa_cc=k_cc * 1e3,
        kappa_mb=k_mb * 1e3,
        kappa_sw=k_sw * 1e3,
    )


def _extrap1d(x: np.ndarray, y: np.ndarray, kind: str = "slinear"):
    """Match the legacy RAID extrapolator used in the backup code."""
    interpolator = interp1d(x, y, kind=kind)
    xs = interpolator.x
    ys = interpolator.y

    def pointwise(xv: float):
        if xv < xs[0]:
            return ys[0] + (xv - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
        if xv > xs[-1]:
            return ys[-1] + (xv - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return interpolator(xv)

    return lambda xs_new: np.array([pointwise(float(v)) for v in np.asarray(xs_new, dtype=float)])


def _extp(x: np.ndarray, y: np.ndarray, xlim: float, kind: str = "slinear", scale: str = "log"):
    """Extrapolate lower-altitude values using the legacy RAID rule."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if scale == "log":
        fn = _extrap1d(x[x > xlim], np.log10(np.maximum(y[x > xlim], 1e-30)), kind=kind)
        return np.concatenate((10.0 ** fn(x[x <= xlim]), y[x > xlim]))
    fn = _extrap1d(x[x > xlim], y[x > xlim], kind=kind)
    return np.concatenate((fn(x[x <= xlim]), y[x > xlim]))

# ---------------------------------------------------------------------------
# Step 9: Plot
# ---------------------------------------------------------------------------
try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
except ImportError:
    print("matplotlib not installed — skipping plot")
    raise SystemExit

# Paul Tol muted palette
C = {
    "sn": "#4477AA",
    "cc": "#228833",
    "mb": "#CCBB44",
    "sw": "#CC6677",
    "ne": "#4477AA",
    "nm": "#CC6677",
    "np": "#228833",
    "nxp": "#CCBB44",
}

fig, axes = plt.subplots(2, 3, figsize=(13, 9), constrained_layout=True)
fig.suptitle(
    "Figure 3 — OTT, 30 MHz, 2015-03-11 X2.1 flare\n"
    "Left: pre-flare (16:02 UT)  |  Right: flare peak (16:22 UT)",
    fontsize=12,
)

TIME_LABELS = ["Pre-flare (16:02 UT)", "Flare peak (16:22 UT)"]

for row, (label, time_label) in enumerate(zip(["pre_flare", "peak"], TIME_LABELS)):
    r = results[label]
    axd, axn, axb = axes[row]

    # ---- Panel a: density profiles ----
    y = _extp(ALTS_KM, r["ne"], 64)
    alt = ALTS_KM
    axd.semilogx(
        np.maximum(y, 1e1), alt, color=C["ne"], lw=1.8, label=r"$N_e$"
    )
    y = _extp(ALTS_KM, r["nm"], 64)
    axd.semilogx(
        np.maximum(y, 1e1),
        alt,
        color=C["nm"],
        lw=1.8,
        ls="--",
        label=r"$N_m$ (neg ions)",
    )
    y = _extp(ALTS_KM, r["np_"], 64)
    axd.semilogx(
        np.maximum(y, 1e1),
        alt,
        color=C["np"],
        lw=1.8,
        ls=":",
        label=r"$N_+$ (prim ions)",
    )
    y = _extp(ALTS_KM, r["nxp"], 64)
    axd.semilogx(
        np.maximum(y, 1e1),
        alt,
        color=C["nxp"],
        lw=1.8,
        ls="-.",
        label=r"$N_{x+}$ (cluster)",
    )
    axd.axhline(70, color="gray", lw=0.7, ls="--", alpha=0.6)
    axd.set_xlim(1e4, 1e13)
    axd.set_ylim(60, 120)
    axd.set_xlabel(r"Density [m$^{-3}$]", fontsize=10)
    axd.set_ylabel("Altitude [km]", fontsize=10)
    axd.set_title(f"(a{row+1}) Densities — {time_label}", fontsize=10)
    axd.legend(fontsize=8, loc="upper right")
    axd.grid(True, alpha=0.3, which="both")

    # ---- Panel b: collision frequency profiles ----
    y = _extp(ALTS_KM, r["nu_sn"], 68)
    alt = ALTS_KM
    axn.semilogx(
        np.maximum(y, 1), alt, color=C["sn"], lw=1.8, label=r"$\nu_{SN}$"
    )
    y = _extp(ALTS_KM, r["nu_ft"], 62)
    axn.semilogx(
        np.maximum(y, 1),
        alt,
        color=C["sw"],
        lw=1.8,
        ls="--",
        label=r"$\nu_{ME}$",
    )
    y = _extp(ALTS_KM, r["nu_cc"], 62)
    axn.semilogx(
        np.maximum(y, 1),
        alt,
        color=C["cc"],
        lw=1.8,
        ls=":",
        label=r"$\nu_{CC}$",
    )
    y = _extp(ALTS_KM, r["nu_mb"], 62)
    axn.semilogx(
        np.maximum(y, 1),
        alt,
        color=C["mb"],
        lw=1.8,
        ls="-.",
        label=r"$\nu_{MB}$",
    )
    axn.axhline(70, color="gray", lw=0.7, ls="--", alpha=0.6)
    axn.set_xlim(1e2, 1e9)
    axn.set_ylim(60, 120)
    axn.set_xlabel(r"Collision freq. $\nu$ [s$^{-1}$]", fontsize=10)
    axn.set_title(f"(b{row+1}) Collision freq. — {time_label}", fontsize=10)
    axn.legend(fontsize=8, loc="upper right")
    axn.grid(True, alpha=0.3, which="both")

    # ---- Panel c: absorption coefficient profiles ----
    y = _extp(ALTS_KM, r["kappa_sn"], 68)
    alt = ALTS_KM
    axb.plot(y, alt, color=C["sn"], lw=1.8, label="AH+SN")
    y = _extp(ALTS_KM, r["kappa_cc"], 64)
    axb.plot(y, alt, color=C["cc"], lw=1.8, ls="--", label="AH+CC")
    y = _extp(ALTS_KM, r["kappa_mb"], 64)
    axb.plot(y, alt, color=C["mb"], lw=1.8, ls=":", label="AH+MB")
    y = _extp(ALTS_KM, r["kappa_sw"], 64)
    axb.plot(y, alt, color=C["sw"], lw=1.8, ls="-.", label="SW+ME")
    axb.axhline(70, color="gray", lw=0.7, ls="--", alpha=0.6)
    axb.set_ylim(60, 120)
    axb.set_xlabel(r"Absorption $\beta$ [dB km$^{-1}$]", fontsize=10)
    axb.set_title(f"(c{row+1}) Absorption — {time_label}", fontsize=10)
    axb.legend(fontsize=8, loc="upper right")
    axb.grid(True, alpha=0.3, which="both")

# Shared ylabel for collision and absorption columns (already set on col 0)
axes[0][1].set_ylabel("Altitude [km]", fontsize=10)
axes[1][1].set_ylabel("Altitude [km]", fontsize=10)
axes[0][2].set_ylabel("Altitude [km]", fontsize=10)
axes[1][2].set_ylabel("Altitude [km]", fontsize=10)

outfile = "figure3_altitude_profiles.png"
outpath = Path(__file__).resolve().parents[1] / ".figures" / outfile
outpath.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(outpath, dpi=150, bbox_inches="tight")
print(f"\nFigure saved → {outpath}")
plt.show()
