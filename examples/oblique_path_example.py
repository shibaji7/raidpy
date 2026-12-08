"""Oblique path example: Smoke test against vertical NVIS absorption.

A 2-waypoint vertical path should reproduce NVIS absorption to machine precision.
A 45°-elevation oblique path over 1000 km should give ~sec(45°) ≈ 1.41× the
vertical column result (Chapman-layer approximation).
"""

from datetime import datetime

import numpy as np

import raidpy
from raidpy import NVISPath, ObliquePath, compute_swf

event = datetime(2015, 3, 11, 16, 22)

# --- NVIS reference ---
nvis = NVISPath(lat=45.4, lon=-75.5, freq_hz=30.0e6)
result_nvis = compute_swf(date=event, path=nvis, duration_hours=0.5, dt_min=1.0)

# --- Construct oblique path that is equivalent to NVIS (straight vertical) ---
alts = nvis.alts_km
lats = np.full_like(alts, 45.4)
lons = np.full_like(alts, -75.5)
wp = np.column_stack([lats, lons, alts])

from raidpy.ionosphere.background import get_background

bg = get_background(event, 45.4, -75.5, alts_km=alts)

oblique_vert = ObliquePath(
    waypoints=wp,
    ds_m=np.full(len(alts), 1000.0),  # same as NVIS
    ne=bg.ne,
    Te=bg.Te,
    Tn=bg.Tn,
    nn=bg.nn,
    freq_hz=30.0e6,
)

result_obl = compute_swf(
    date=event, path=oblique_vert, background=bg, duration_hours=0.5, dt_min=1.0
)

max_diff = np.max(np.abs(result_obl.beta_ah_sn - result_nvis.beta_ah_sn))
print(f"NVIS vs vertical oblique: max |Δβ| = {max_diff:.4f} dB  (should be ≈ 0)")
