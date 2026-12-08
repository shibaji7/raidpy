"""plot_ne_profiles.py — GPI electron density heatmap during the Ottawa X2.1 flare.

Simulates the D-region electron density Ne(h, t) evolution for the same
2015-03-11 Ottawa X2.1 event used by the SWF example.  Produces a 2-panel
figure:

Panel (a): Ne(h, t) heatmap [log₁₀ m⁻³] — altitude vs time
Panel (b): Vertical profiles at selected times (pre-flare, onset, peak, decay)

This uses the same background ionosphere, GOES forcing, and solar-zenith
geometry as the SWF example, so the vertical profiles are directly
comparable to `swf_ott_20150311.png`.

Usage
-----
    python examples/plot_ne_profiles.py

Output: ne_profiles.png (300 dpi)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from datetime import datetime, timedelta, timezone

from raidpy.chemistry.gpi import GPISolver
from raidpy.ionosphere.background import get_background
from raidpy.irradiance.chapman import production_rate
from raidpy.irradiance.euvac import Euvac
from raidpy.plotter import (
    FS_ANNOT,
    FS_LABEL,
    FS_LEGEND,
    FS_SUPER,
    FS_TITLE,
    add_altitude_marker,
    plot_altitude_time_heatmap,
    save_figure,
)

# ---------------------------------------------------------------------------
# Event setup
# ---------------------------------------------------------------------------

alts_km = np.arange(60.0, 121.0, 1.0)
nalt = len(alts_km)
START = datetime(2015, 3, 11, 16, 0, tzinfo=timezone.utc)
duration_hours = 3.0
dt_min = 1.0
ntime = int(duration_hours * 60 / dt_min) + 1
t_eval = np.arange(ntime) * 60.0
times_dt64 = np.array(
    [START + timedelta(minutes=float(m)) for m in t_eval / 60.0], dtype="datetime64[ns]"
)
t_min = t_eval / 60.0
t_peak = 22.0
lat, lon = 45.4, -75.5
f107d = 148.0
f107a = 134.0


def baro(n0, H_km):
    return n0 * np.exp(-alts_km / H_km)


nn_bg = {
    "N2": baro(1.5e23, 7.0),
    "O2": baro(4.0e22, 7.0),
    "O": baro(5.0e20, 15.0),
    "He": baro(5.0e15, 50.0),
    "H": baro(1.0e14, 100.0),
    "nn": baro(1.9e23, 7.0),
    "NO": np.full(nalt, 5e15),
}

# ---------------------------------------------------------------------------
# Background ionosphere
# ---------------------------------------------------------------------------
print("Computing background ionosphere …")
bg = get_background(START, lat=lat, lon=lon, alts_km=alts_km)
ne_iri = bg.ne
Tn_bg = bg.Tn
Te_bg = bg.Te
nn_bg = {k: bg.nn[k] for k in ("N2", "O2", "O", "He", "H", "NO", "nn")}

# ---------------------------------------------------------------------------
# GOES XRS forcing → EUVAC flux → Chapman q
# ---------------------------------------------------------------------------

bg_xrsb = 3.0e-8
bg_xrsa = bg_xrsb / 30.0
rise = np.exp(-0.5 * ((t_min - t_peak) / 3.0) ** 2)
decay = np.exp(-0.04 * np.maximum(t_min - t_peak, 0.0))

xrsb = bg_xrsb + (2.2e-4 - bg_xrsb) * np.where(t_min < t_peak, rise, decay * rise.max())
xrsa = bg_xrsa + (2.2e-4 / 30.0 - bg_xrsa) * np.where(
    t_min < t_peak, rise, decay * rise.max()
)

xrs_ds = xr.Dataset(
    {"xrsa_W_m2": ("time", xrsa), "xrsb_W_m2": ("time", xrsb)},
    coords={"time": times_dt64},
)
flux_nt37 = Euvac.from_goes_dataset(
    f107d=f107d, f107a=f107a, xrs_dataset=xrs_ds, times=times_dt64
)
try:
    from pysolar.solar import get_altitude

    chi_deg = np.empty(ntime)
    for i in range(ntime):
        ts = START + timedelta(minutes=float(i))
        chi_deg[i] = 90.0 - get_altitude(lat, lon, ts)
    print(f"SZA at flare peak ({int(t_peak)} min): {chi_deg[int(t_peak)]:.1f}°")
except ImportError:
    chi_deg = np.full(ntime, 60.0)
    print("pysolar not found — using χ = 60°")

q_nt = production_rate(flux_nt37, nn_bg, Tn_bg, chi_deg, alts_km)

# ---------------------------------------------------------------------------
# GPI solver
# ---------------------------------------------------------------------------

result = GPISolver(
    q_nt=q_nt,
    Ne_iri=ne_iri,
    Tn=Tn_bg,
    Te=Te_bg,
    nn=nn_bg,
    alts_km=alts_km,
    t_eval=t_eval,
    alt_min_km=60.0,
).solve()
Ne = result.Ne

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fig.suptitle(
    "GPI D-region Electron Density — Ottawa X2.1 Flare\n"
    "2015-03-11, f = 30 MHz, real background + GOES forcing",
    fontsize=FS_SUPER,
    fontweight="bold",
)

# --- Panel (a): Ne heatmap ---
ax = axes[0]
cbar = plot_altitude_time_heatmap(
    ax,
    t_min,
    alts_km,
    Ne,
    cmap="plasma",
    vmin=8,
    vmax=11.5,
    colorbar_label=r"$\log_{10}(N_e\,[\mathrm{m}^{-3}])$",
)
ax.axvline(t_peak, color="white", lw=1.5, ls="--", label="Flare peak")
ax.set_xlim(0, ntime - 1)
ax.set_ylim(60, 120)
ax.set_title("(a) $N_e(h, t)$ heatmap", fontsize=FS_TITLE)
ax.legend(fontsize=FS_LEGEND + 1, loc="upper right")

# --- Panel (b): vertical profiles ---
ax2 = axes[1]
selected_times = [0, 15, 22, 45, 90, 180]
colors = plt.cm.RdYlBu_r(np.linspace(0, 1, len(selected_times)))

for i, t_idx in enumerate(selected_times):
    label = f"t = {t_idx} min" + (" (peak)" if t_idx == int(t_peak) else "")
    ax2.semilogx(Ne[t_idx], alts_km, color=colors[i], lw=2.0, label=label)

ax2.semilogx(ne_iri, alts_km, "k--", lw=1.5, label="IRI background")

ax2.set_xlabel(r"$N_e$ [m$^{-3}$]", fontsize=FS_LABEL)
ax2.set_xlim(1e7, 1e12)
ax2.set_ylim(60, 120)
add_altitude_marker(ax2, 70, text_x=1.2e7)
ax2.legend(fontsize=FS_LEGEND, loc="upper right")
ax2.grid(True, which="both", alpha=0.3, lw=0.5)
ax2.set_title("(b) Vertical profiles at selected times", fontsize=FS_TITLE)

save_figure(fig, "ne_profiles.png")
plt.show()
