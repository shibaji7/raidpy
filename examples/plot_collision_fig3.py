"""Reproduce Figure 3 panels (b) and (c): collision frequencies and HF absorption.

Two-panel figure for pre-flare quiet conditions (2015-03-11 16:02 UT):
  Left  — Collision frequency altitude profiles (ν_SN, ν_ME, ν_CC, ν_MB) [s⁻¹]
  Right — HF absorption coefficient profiles (β_AH+SN, β_AH+CC, β_AH+MB, β_SW+ME) [dB/km]

Event:   2015-03-11, pre-flare (16:02 UT)
Station: Ottawa (OTT), 45.4°N, −75.5°E
Freq:    30 MHz riometer

Expected from paper Figure 3b:
  ν at 70 km  ≈ 5×10⁶ – 2×10⁷ s⁻¹
  Ordering:  ν_CC > ν_SN > ν_MB > ν_ME

Neutral profiles source (in priority order):
  1. NRLMSIS 2.0 via pymsis (raidpy conda env) — accurate
  2. Analytical exponential approximation (base Python) — fallback
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Event configuration
# ---------------------------------------------------------------------------
LAT, LON = 45.4, -75.5
FREQ_HZ = 30.0e6
ALTS_KM = np.arange(60.0, 121.0, 1.0)  # 61 altitude levels
PRE_FLARE = datetime(2015, 3, 11, 16, 2, tzinfo=timezone.utc)

from raidpy.ionosphere.background import get_background
# ---------------------------------------------------------------------------
# Step 2: Background ionosphere — pre-flare Ne and B field
#         get_background requires PyIRI + pymsis + igrf (raidpy env)
# ---------------------------------------------------------------------------
print("Computing background ionosphere (IRI + IGRF) …")
bg = get_background(PRE_FLARE, lat=LAT, lon=LON, alts_km=ALTS_KM)
ne_preflare = np.maximum(bg.ne, 0.0)
B_L = bg.B_total * np.abs(np.sin(np.deg2rad(bg.B_incl)))
B_T = bg.B_total * np.abs(np.cos(np.deg2rad(bg.B_incl)))
_BG_AVAILABLE = True
print(f"  Ne at 70 km (pre-flare): {ne_preflare[10]:.2e} m⁻³")

# ---------------------------------------------------------------------------
# Step 3: Collision frequencies
# ---------------------------------------------------------------------------
from raidpy.absorption.collision import compute_collision

col = compute_collision(Te=bg.Tn, Tn=bg.Tn, nn=bg.nn, ne=bg.ne)

print("\nCollision frequencies at 70 km (index 10):")
print(f"  ν_FT  = {col.nu_ft[10]:.2e} s⁻¹")
print(f"  ν_SN  = {col.nu_sn[10]:.2e} s⁻¹")
print(f"  ν_CC  = {col.nu_av_cc[10]:.2e} s⁻¹")
print(f"  ν_MB  = {col.nu_av_mb[10]:.2e} s⁻¹")

# ---------------------------------------------------------------------------
# Step 4: HF absorption coefficient profiles [dB/km]
# ---------------------------------------------------------------------------
from raidpy.absorption.dispersion import compute_ah, compute_sw

k_sn, _ = compute_ah(ne_preflare, col.nu_sn, B_T, B_L, FREQ_HZ)
k_cc, _ = compute_ah(ne_preflare, col.nu_av_cc, B_T, B_L, FREQ_HZ)
k_mb, _ = compute_ah(ne_preflare, col.nu_av_mb, B_T, B_L, FREQ_HZ)
k_sw, _ = compute_sw(ne_preflare, col.nu_ft, FREQ_HZ)

# dB/m → dB/km
kappa_sn = k_sn * 1e3
kappa_cc = k_cc * 1e3
kappa_mb = k_mb * 1e3
kappa_sw = k_sw * 1e3

print("\nAbsorption coefficient at 70 km (index 10):")
print(f"  β_AH+SN = {kappa_sn[10]:.4f} dB/km")
print(f"  β_AH+CC = {kappa_cc[10]:.4f} dB/km")
print(f"  β_AH+MB = {kappa_mb[10]:.4f} dB/km")
print(f"  β_SW+ME = {kappa_sw[10]:.4f} dB/km")

C = {
    "sn": "#4477AA",  # blue
    "cc": "#228833",  # green
    "mb": "#CCBB44",  # yellow
    "sw": "#CC6677",  # red  (ν_ME / SW+ME)
}

fig, (ax_nu, ax_beta) = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
fig.suptitle(
    f"Figure 3 (b,c) — OTT 30 MHz, Pre-flare (16:02 UT, 2015-03-11)\n"
    f"Background: IRI-2020 + IGRF-13",
    fontsize=11,
)

# ---- Panel (b): collision frequencies ----
ax_nu.semilogx(
    col.nu_sn, ALTS_KM, color=C["sn"], lw=2.0, label=r"$\nu_{SN}$ (Schunk-Nagy)"
)
ax_nu.semilogx(
    col.nu_ft,
    ALTS_KM,
    color=C["sw"],
    lw=2.0,
    ls="--",
    label=r"$\nu_{ME}$ (Friedrich-Tonker)",
)
ax_nu.semilogx(
    col.nu_av_cc,
    ALTS_KM,
    color=C["cc"],
    lw=2.0,
    ls=":",
    label=r"$\nu_{CC}$ (Chapman-Cowling, 2.5×$\nu_{ME}$)",
)
ax_nu.semilogx(
    col.nu_av_mb,
    ALTS_KM,
    color=C["mb"],
    lw=2.0,
    ls="-.",
    label=r"$\nu_{MB}$ (Maxwell-Boltzmann, 1.5×$\nu_{ME}$)",
)

for alt in (70, 80, 90):
    ax_nu.axhline(alt, color="gray", lw=0.7, ls="--", alpha=0.5)
    ax_nu.text(1.1e2, alt + 0.7, f"{alt} km", fontsize=8, color="gray")

ax_nu.set_xlim(1e2, 1e9)
ax_nu.set_ylim(60, 120)
ax_nu.set_xlabel(r"Collision frequency $\nu$ [s$^{-1}$]", fontsize=12)
ax_nu.set_ylabel("Altitude [km]", fontsize=12)
ax_nu.set_title("(b) Collision frequencies", fontsize=11)
ax_nu.legend(fontsize=8, loc="upper right")
ax_nu.grid(True, alpha=0.3, which="both")

# ---- Panel (c): absorption coefficient profiles ----
ax_beta.plot(kappa_sn, ALTS_KM, color=C["sn"], lw=2.0, label="AH + SN")
ax_beta.plot(kappa_cc, ALTS_KM, color=C["cc"], lw=2.0, ls="--", label="AH + CC")
ax_beta.plot(kappa_mb, ALTS_KM, color=C["mb"], lw=2.0, ls=":", label="AH + MB")
ax_beta.plot(kappa_sw, ALTS_KM, color=C["sw"], lw=2.0, ls="-.", label="SW + ME")

for alt in (70, 80, 90):
    ax_beta.axhline(alt, color="gray", lw=0.7, ls="--", alpha=0.5)

ax_beta.set_ylim(60, 120)
ax_beta.set_xlabel(r"Absorption coeff. $\beta$ [dB km$^{-1}$]", fontsize=12)
ax_beta.set_title("(c) HF absorption coefficient", fontsize=11)
ax_beta.legend(fontsize=8, loc="upper right")
ax_beta.grid(True, alpha=0.3, which="both")
ax_beta.set_xlim(0, 0.01)

plt.tight_layout()
outfile = "collision_absorption_preflare_fig3bc.png"
outpath = Path(__file__).resolve().parents[1] / ".figures" / outfile
outpath.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(outpath, dpi=150, bbox_inches="tight")
print(f"\nFigure saved → {outpath}")
plt.show()
