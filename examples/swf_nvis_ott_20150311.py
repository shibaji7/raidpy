"""Reproduce Figure 4 of Chakraborty et al. (2021): X2.1 flare, OTT riometer.

Event:   2015-03-11 16:22 UT, GOES-15 X2.1 class flare
Station: Ottawa (OTT), 45.4°N, 284.5°E (= -75.5°W)
Freq:    30 MHz
Expected RMSEs (Table 3):
    AH+SN = 0.32 dB,  AH+CC = 0.31 dB,  AH+MB = 1.34 dB,  SW+ME = 0.28 dB
"""

from datetime import datetime
from pathlib import Path

import raidpy
from raidpy import Config, NVISPath, compute_swf

# --- Event and station setup ---
event = datetime(2015, 3, 11, 16, 0)  # 16:00 UT start (22 min before peak)
path = NVISPath(lat=45.4, lon=-75.5, freq_hz=30.0e6)
cfg = Config()

# --- Run SWF pipeline ---
print("Running SWF pipeline (X2.1 flare, OTT, 30 MHz) …")
result = compute_swf(
    date=event,
    path=path,
    f107d=148.0,  # F10.7 for 2015-03-11
    f107a=134.0,  # 81-day mean
    duration_hours=3.0,
    dt_min=1.0,
    config=cfg,
)

print(f"\nTime steps: {len(result.time)}")
print(f"Peak β_AH+SN  = {result.beta_ah_sn.max():.2f} dB")
print(f"Peak β_AH+CC  = {result.beta_ah_cc.max():.2f} dB")
print(f"Peak β_AH+MB  = {result.beta_ah_mb.max():.2f} dB")
print(f"Peak β_SW+ME  = {result.beta_sw_me.max():.2f} dB")
print(
    f"\nPeak φ_AH+SN  = {result.phi_ah_sn.min():.3f} rad  (negative excess phase expected)"
)

# --- Optional: plot ---
try:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import pandas as pd

    t = pd.to_datetime(result.time)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax1.plot(t, result.beta_ah_sn, label="AH+SN", lw=1.5)
    ax1.plot(t, result.beta_ah_cc, label="AH+CC", lw=1.5)
    ax1.plot(t, result.beta_ah_mb, label="AH+MB", lw=1.5, ls="--")
    ax1.plot(t, result.beta_sw_me, label="SW+ME", lw=1.5)
    ax1.set_ylabel("Absorption [dB]")
    ax1.legend(ncol=4, fontsize=9)
    ax1.set_title("OTT riometer  |  30 MHz  |  2015-03-11 X2.1 flare")

    ax2.plot(t, result.phi_ah_sn, label="AH+SN", lw=1.5)
    ax2.plot(t, result.phi_sw_me, label="SW+ME", lw=1.5)
    ax2.set_ylabel("Excess phase [rad]")
    ax2.set_xlabel("UTC")
    ax2.legend(ncol=2, fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    plt.tight_layout()
    outpath = Path(__file__).resolve().parents[1] / ".figures" / "swf_ott_20150311.png"
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=150)
    print(f"\nFigure saved → {outpath}")
    plt.show()
except ImportError:
    print("\n(matplotlib not installed; skipping plot)")
