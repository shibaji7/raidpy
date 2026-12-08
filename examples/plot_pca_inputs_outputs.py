"""plot_pca_inputs_outputs.py — PCA inputs and outputs for the September 2017 SEP event.

This example shows the full polar-cap absorption workflow:

  Inputs
  ------
  (a) GOES P1–P7 proton flux time series
  (b) Derived ionisation rate q(h, t) from proton stopping power

  Outputs
  -------
  (c) PCA absorption time series from compute_pca()
  (d) Electron density Ne(t) at 70 km from the chemistry solver

Event used
----------
  Start: 2017-09-10 16:00 UTC
  End:   2017-09-10 20:00 UTC
  Path:  Sodankylä-style NVIS path at 67.4°N, 26.6°E, 30 MHz

The event window and path match ``examples/pca_example.py``.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from raidpy import Config, NVISPath, compute_pca
from raidpy.chemistry.polar_gpi import PolarGPISolver
from raidpy.goes.fetcher import fetch_proton
from raidpy.ionosphere.background import get_background
from raidpy.precipitation.ionization import ionisation_from_proton_spectrum
from raidpy.plotter import (
    FS_LABEL,
    FS_LEGEND,
    FS_TITLE,
    create_comparison_figure,
    get_collision_palette,
    get_chemistry_palette,
    save_figure,
)

# Keep SunPy and Matplotlib pointed at writable caches in this environment.
os.environ.setdefault("SUNPY_CONFIGDIR", "/tmp/sunpy")
Path(os.environ["SUNPY_CONFIGDIR"]).mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Event setup
# ---------------------------------------------------------------------------

START = datetime(2017, 9, 10, 16, 0)
END = datetime(2017, 9, 10, 20, 0)
LAT, LON = 67.4, 26.6
FREQ_HZ = 30.0e6
ALTS_KM = np.arange(60.0, 121.0, 1.0)
ENERGY_BINS_MEV = np.array([1.9, 6.5, 12.0, 27.5, 60.0, 120.0, 330.0])

path = NVISPath(lat=LAT, lon=LON, freq_hz=FREQ_HZ, alts_km=ALTS_KM)
cfg = Config()

def _synthetic_proton_dataset(times: np.ndarray) -> xr.Dataset:
    """Fallback GOES-like proton dataset used when live fetch is unavailable."""
    t_min = (times - times[0]) / np.timedelta64(1, "m")
    center = float(t_min[-1]) * 0.45
    width = max(float(t_min[-1]) * 0.18, 20.0)
    burst = np.exp(-0.5 * ((t_min - center) / width) ** 2)

    base = np.array([2.0, 1.2, 0.8, 0.35, 0.18, 0.06, 0.02])
    amp = np.array([80.0, 120.0, 260.0, 620.0, 900.0, 280.0, 90.0])
    series = base + burst[:, np.newaxis] * amp[np.newaxis, :]
    series += 0.03 * amp[np.newaxis, :] * np.sin(
        2.0 * np.pi * t_min[:, np.newaxis] / max(float(t_min[-1]), 1.0)
    )
    series = np.maximum(series, 0.0)

    data = {f"P{i+1}": ("time", series[:, i]) for i in range(series.shape[1])}
    return xr.Dataset(data, coords={"time": times}, attrs={"source": "synthetic fallback"})

print("Fetching GOES proton channels …")
try:
    proton_ds = fetch_proton(START, END, config=cfg)
    proton_source = "GOES proton data"
except Exception as exc:
    print(f"  fetch failed, using synthetic fallback: {exc}")
    n_min = int((END - START).total_seconds() / 60) + 1
    times_fallback = np.array(
        [START + timedelta(minutes=i) for i in range(n_min)],
        dtype="datetime64[ns]",
    )
    proton_ds = _synthetic_proton_dataset(times_fallback)
    proton_source = "synthetic proton fallback"

print("Computing background ionosphere …")
bg = get_background(START, lat=LAT, lon=LON, alts_km=ALTS_KM, config=cfg)

times = proton_ds.time.values
t_min = (times - times[0]) / np.timedelta64(1, "m")

channels = [f"P{i}" for i in range(1, len(ENERGY_BINS_MEV) + 1)]
j_Et = np.vstack([np.maximum(proton_ds[ch].values, 0.0) for ch in channels]).T

print("Computing proton ionisation rate q(h, t) …")
q_nt = ionisation_from_proton_spectrum(ALTS_KM, j_Et, ENERGY_BINS_MEV)

print("Running PCA pipeline …")
pca_result = compute_pca(
    proton_flux=proton_ds,
    energy_bins_MeV=ENERGY_BINS_MEV,
    background=bg,
    path=path,
    config=cfg,
)

print("Running PolarGPISolver for Ne output …")
polar_result = PolarGPISolver(
    q_nt=q_nt,
    Ne_iri=bg.ne,
    Tn=bg.Tn,
    Te=bg.Te,
    nn=bg.nn,
    alts_km=ALTS_KM,
    t_eval=np.arange(len(times)) * 60.0,
    mlat=LAT,
    polar_night=False,
).solve()

idx_70 = np.argmin(np.abs(ALTS_KM - 70.0))
coll_pal = get_collision_palette()
chem_pal = get_chemistry_palette()

fig, axes = create_comparison_figure(
    suptitle=(
        "PCA inputs and outputs\n"
        "2017-09-10 16:00–20:00 UTC | Sodankylä-style 30 MHz path"
    ),
)

# ---------------------------------------------------------------------------
# (a) Proton inputs
# ---------------------------------------------------------------------------

ax_a = axes[0, 0]
channel_colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(channels)))
for ch, color in zip(channels, channel_colors):
    ax_a.semilogy(
        times,
        np.maximum(proton_ds[ch].values, 1e-6),
        lw=1.6,
        color=color,
        label=ch,
    )
ax_a.set_ylabel(r"Flux [cm$^{-2}$ s$^{-1}$ sr$^{-1}$]", fontsize=FS_LABEL)
ax_a.set_xlabel("UTC", fontsize=FS_LABEL)
ax_a.set_title(f"(a) Proton input channels — {proton_source}", fontsize=FS_TITLE)
ax_a.grid(True, which="both", alpha=0.3, lw=0.5)
ax_a.legend(fontsize=FS_LEGEND, ncol=2, loc="upper left")
ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

# ---------------------------------------------------------------------------
# (b) q(h, t) input to chemistry
# ---------------------------------------------------------------------------

ax_b = axes[0, 1]
from raidpy.plotter import plot_altitude_time_heatmap

plot_altitude_time_heatmap(
    ax_b,
    t_min,
    ALTS_KM,
    q_nt,
    cmap="magma",
    floor=1.0,
    vmin=3.0,
    vmax=11.0,
    colorbar_label=r"$\log_{10}(q\ [\mathrm{m}^{-3}\,\mathrm{s}^{-1}])$",
)
ax_b.axhline(70.0, color="white", lw=1.0, ls="--", alpha=0.8)
ax_b.text(6.0, 71.0, "70 km", color="white", fontsize=FS_LEGEND)
ax_b.set_ylim(60, 120)
ax_b.set_xlabel("Minutes since 16:00 UTC", fontsize=FS_LABEL)
ax_b.set_title("(b) Ionisation rate q(h, t)", fontsize=FS_TITLE)

# ---------------------------------------------------------------------------
# (c) PCA absorption outputs
# ---------------------------------------------------------------------------

ax_c = axes[1, 0]
ax_c.plot(
    pca_result.time,
    pca_result.beta_ah_sn,
    color=coll_pal["SN"],
    lw=2.0,
    label="AH + SN",
)
ax_c.plot(
    pca_result.time,
    pca_result.beta_ah_cc,
    color=coll_pal["CC"],
    lw=2.0,
    label="AH + CC",
)
ax_c.plot(
    pca_result.time,
    pca_result.beta_ah_mb,
    color=coll_pal["MB"],
    lw=2.0,
    label="AH + MB",
)
ax_c.plot(
    pca_result.time,
    pca_result.beta_sw_me,
    color=coll_pal["FT"],
    lw=2.0,
    label="SW + ME",
)
ax_c.set_ylabel("Absorption [dB]", fontsize=FS_LABEL)
ax_c.set_xlabel("UTC", fontsize=FS_LABEL)
ax_c.set_title("(c) PCA absorption outputs", fontsize=FS_TITLE)
ax_c.grid(True, alpha=0.3, lw=0.5)
ax_c.legend(fontsize=FS_LEGEND, loc="upper right")
ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

# ---------------------------------------------------------------------------
# (d) Electron density output
# ---------------------------------------------------------------------------

ax_d = axes[1, 1]
ax_d.plot(
    pca_result.time,
    polar_result.Ne[:, idx_70],
    color=chem_pal["PolarGPI"],
    lw=2.0,
    label="PolarGPISolver Ne",
)
ax_d.axhline(bg.ne[idx_70], color="k", lw=1.0, ls="--", alpha=0.5, label="IRI background")
ax_d.set_ylabel(r"$N_e$ [m$^{-3}$] at 70 km", fontsize=FS_LABEL)
ax_d.set_xlabel("UTC", fontsize=FS_LABEL)
ax_d.set_title("(d) Chemistry output Ne(t)", fontsize=FS_TITLE)
ax_d.grid(True, alpha=0.3, lw=0.5)
ax_d.legend(fontsize=FS_LEGEND, loc="upper right")
ax_d.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

fig.autofmt_xdate()
save_figure(fig, "pca_inputs_outputs.png")
plt.show()
