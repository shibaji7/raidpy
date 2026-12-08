"""plot_collision_profiles.py — Altitude profiles of all four electron collision frequencies.

Produces a publication-quality figure showing ν_FT, ν_SN, ν_CC, ν_MB as
functions of altitude (60–120 km) under quiet D-region conditions, alongside
the ratio Z = ν/ω (collision parameter) at 30 MHz.

Figure layout
-------------
Left panel:  Log-scale altitude profile of all four ν(h) [s⁻¹]
Right panel: Z = ν/ω at 30 MHz — shows the strongly-collisional (Z >> 1) to
             weakly-collisional (Z << 1) transition through the D-region

Physical context
----------------
At 70 km: ν_FT ≈ 5×10⁶ s⁻¹,  ω = 2π × 30 MHz ≈ 1.9×10⁸ s⁻¹  →  Z ≈ 0.03
At 60 km: ν_FT ≈ 2×10⁷ s⁻¹                                    →  Z ≈ 0.1
The choice of collision model matters most at Z > 0.1 (< ~70 km).

Usage
-----
    python examples/plot_collision_profiles.py

Output: collision_profiles.png (300 dpi)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from raidpy.absorption.collision import compute_collision
from raidpy.plotter import (
    FS_ANNOT,
    FS_LABEL,
    FS_LEGEND,
    FS_SUPER,
    FS_TITLE,
    add_altitude_marker,
    get_collision_palette,
    save_figure,
)

# ---------------------------------------------------------------------------
# Neutral atmosphere
# ---------------------------------------------------------------------------

alts_km = np.arange(60.0, 121.0, 1.0)


def baro(n0, H_km):
    return n0 * np.exp(-alts_km / H_km)


nn_bg = {
    "N2": baro(1.5e23, 7.0),
    "O2": baro(4.0e22, 7.0),
    "O": baro(5.0e20, 15.0),
    "He": baro(5.0e15, 50.0),
    "H": baro(1.0e14, 100.0),
    "nn": baro(1.5e23 + 4e22, 7.0),
}

Te_bg = 200.0 + (1500.0 - 200.0) * (alts_km - 60.0) / 60.0
Tn_bg = np.maximum(250.0 - 50.0 * np.exp(-((alts_km - 85.0) ** 2) / 200.0), 150.0)

col = compute_collision(Te=Te_bg, Tn=Tn_bg, nn=nn_bg)

# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------

freq_hz = 30e6
omega = 2.0 * np.pi * freq_hz

Z_ft = col.nu_ft / omega
Z_sn = col.nu_sn / omega
Z_cc = col.nu_av_cc / omega
Z_mb = col.nu_av_mb / omega

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

pal = get_collision_palette()
lw = 2.0

fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
fig.suptitle(
    "D-region Electron Collision Frequencies\n"
    "Quiet conditions, Ottawa (45.4°N), 2015-03-11 16:00 UT",
    fontsize=FS_SUPER,
    fontweight="bold",
)

# --- Left panel: collision frequencies ---
ax = axes[0]
ax.semilogx(
    col.nu_ft,
    alts_km,
    color=pal["FT"],
    lw=lw,
    label=r"$\nu_\mathrm{FT}$ (Friedrich-Tonker)",
)
ax.semilogx(
    col.nu_sn,
    alts_km,
    color=pal["SN"],
    lw=lw,
    ls="--",
    label=r"$\nu_\mathrm{SN}$ (Schunk-Nagy)",
)
ax.semilogx(
    col.nu_av_cc,
    alts_km,
    color=pal["CC"],
    lw=lw,
    ls="-.",
    label=r"$\nu_\mathrm{CC} = 2.5\,\nu_\mathrm{FT}$",
)
ax.semilogx(
    col.nu_av_mb,
    alts_km,
    color=pal["MB"],
    lw=lw,
    ls=":",
    label=r"$\nu_\mathrm{MB} = 1.5\,\nu_\mathrm{FT}$",
)

ax.set_xlabel(r"Collision frequency $\nu$ [s$^{-1}$]", fontsize=FS_LABEL)
ax.set_ylabel("Altitude [km]", fontsize=FS_LABEL)
ax.set_ylim(60, 120)
ax.set_xlim(1e4, 1e9)
add_altitude_marker(ax, 70, text_x=1.5e4)
ax.legend(fontsize=FS_LEGEND + 1, loc="upper right")
ax.grid(True, which="both", alpha=0.3, lw=0.5)
ax.set_title("(a) Collision frequency profiles", fontsize=FS_TITLE)

# --- Right panel: Z = ν/ω ---
ax2 = axes[1]
ax2.semilogx(Z_ft, alts_km, color=pal["FT"], lw=lw, label=r"$Z_\mathrm{FT}$")
ax2.semilogx(Z_sn, alts_km, color=pal["SN"], lw=lw, ls="--", label=r"$Z_\mathrm{SN}$")
ax2.semilogx(Z_cc, alts_km, color=pal["CC"], lw=lw, ls="-.", label=r"$Z_\mathrm{CC}$")
ax2.semilogx(Z_mb, alts_km, color=pal["MB"], lw=lw, ls=":", label=r"$Z_\mathrm{MB}$")

ax2.axvline(1.0, color="black", lw=1.0, ls="--", alpha=0.5)
ax2.text(1.2, 62, "Strongly\ncollisional\n($Z > 1$)", fontsize=FS_ANNOT, va="bottom")
ax2.text(0.01, 62, "Weakly\ncollisional\n($Z < 1$)", fontsize=FS_ANNOT, va="bottom")

ax2.set_xlabel(r"Collision parameter $Z = \nu/\omega$ (f = 30 MHz)", fontsize=FS_LABEL)
ax2.set_xlim(1e-3, 10.0)
add_altitude_marker(ax2, 70, text_x=1.1e-3)
ax2.legend(fontsize=FS_LEGEND + 1, loc="upper right")
ax2.grid(True, which="both", alpha=0.3, lw=0.5)
ax2.set_title(r"(b) Collision parameter $Z = \nu/\omega$", fontsize=FS_TITLE)

save_figure(fig, "collision_profiles.png")
plt.show()
