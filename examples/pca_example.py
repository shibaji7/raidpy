"""PCA example: September 2017 solar energetic particle event.

Uses GOES-15 P1–P7 proton channels to compute Polar Cap Absorption
at a high-latitude riometer (e.g. Sodankylä: 67.4°N, 26.6°E).
"""

from datetime import datetime

import numpy as np

import raidpy
from raidpy import Config, NVISPath, compute_pca
from raidpy.goes.fetcher import PROTON_CHANNELS, fetch_proton
from raidpy.ionosphere.background import get_background

# --- Event setup ---
start = datetime(2017, 9, 10, 16, 0)
end = datetime(2017, 9, 10, 20, 0)
lat, lon = 67.4, 26.6
path = NVISPath(lat=lat, lon=lon, freq_hz=30.0e6)
cfg = Config()

# --- Fetch GOES proton data ---
print("Fetching GOES proton channels …")
proton_ds = fetch_proton(start, end, config=cfg)

# Energy bin centres (MeV) for P1–P7
energy_bins = np.array([1.9, 6.5, 12.0, 27.5, 60.0, 120.0, 330.0])

# --- Background ionosphere ---
print("Computing background ionosphere …")
bg = get_background(start, lat, lon, config=cfg)

# --- PCA ---
print("Running PCA pipeline …")
result = compute_pca(
    proton_flux=proton_ds,
    energy_bins_MeV=energy_bins,
    background=bg,
    path=path,
    config=cfg,
)

print(f"\nPeak PCA β_AH+SN = {result.beta_ah_sn.max():.2f} dB")
print(f"Peak PCA β_SW+ME = {result.beta_sw_me.max():.2f} dB")
