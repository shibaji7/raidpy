# raidpy — HF Absorption & Phase Modeling Framework

**Version:** 2.0.0 | **License:** MIT | **Python:** ≥ 3.10

Physics-based HF propagation framework for solar-flare-driven shortwave fadeout (SWF), polar cap absorption (PCA), and auroral absorption (AA). Implements all four Table-2 dispersion formulations from [Chakraborty et al. (2021)](https://doi.org/10.1029/2021RS007256) with ~40% skill score improvement over DRAP2.

---

## Features

- **GOES X-ray pipeline** — 3-tier fetch: local netCDF cache → SunPy Fido → SWPC JSON fallback
- **Background ionosphere** — IRI-2020 (`pyiri`), MSIS-2.0 (`pymsis`), IGRF-13 (`igrf`)
- **EUVAC+ irradiance** — 37-bin UV/EUV spectrum with GOES HXR/SXR injection
- **GPI D-region chemistry** — 4-species continuity ODE (Ne, Nm, Np, Nxp) via RK45
- **4 dispersion formulations:**
  - Appleton-Hartree + Schunk-Nagy (AH+SN)
  - Appleton-Hartree + Chapman-Cowling (AH+CC)
  - Appleton-Hartree + Maxwell-Boltzmann (AH+MB)
  - Sen-Wyller + monoenergetic (SW+ME) with Gauss-Laguerre C(p,y)
- **Dual path types:** NVIS (vertical, riometer/ionosonde) and oblique (user-supplied ray waypoints)
- **Phase output** — excess phase φ alongside absorption β for every formulation
- **Precipitation APIs** — `compute_pca()` (proton, NIST PSTAR) and `compute_aa()` (electron, NIST ESTAR)
- **Performance:** Numba `@njit` on inner loops + `multiprocessing.Pool` on (event × path) outer loop

---

## Installation

```bash
# From source (recommended for research)
git clone <repo>
cd raidpy
pip install -e ".[dev]"

# Or via conda environment
conda env create -f env.yml
conda activate raidpy
```

---

## Quick Start

### Solar Flare SWF (NVIS / Riometer)

```python
from datetime import datetime
import raidpy
from raidpy.path import NVISPath

path = NVISPath(lat=45.4, lon=-75.5, freq_hz=30e6)   # OTT riometer

result = raidpy.compute_swf(
    date=datetime(2015, 3, 11, 16, 22),
    path=path,
)

print(result.beta_ah_sn)   # absorption time series [dB]
print(result.phi_ah_sn)    # excess phase time series [rad]
```

### Oblique Path

```python
import numpy as np
from raidpy.path import ObliquePath

waypoints = np.column_stack([lats, lons, alts_km])   # (N, 3)
path = ObliquePath(
    waypoints=waypoints,
    ds_m=ds_m,          # arc-length elements [m]
    ne=ne,              # event-modified electron density [m⁻³]
    Te=Te, Tn=Tn,
    nn={"N2": nn_N2, "O2": nn_O2, "O": nn_O, ...},
    freq_hz=30e6,
)
result = raidpy.compute_swf(date=datetime(2015, 3, 11, 16, 22), path=path)
```

### Polar Cap Absorption

```python
from raidpy.precipitation import compute_pca

result = compute_pca(
    proton_flux=goes_proton_dataset,    # xr.Dataset, GOES P1–P7 channels
    energy_bins_MeV=energy_bins,
    background=background_profile,
    path=path,
)
```

### Batch Processing

```python
from raidpy.parallel import run_batch

results = run_batch(events=event_list, paths=station_paths, n_workers=8)
```

---

## Package Structure

```
raidpy/
├── config.py             # Config dataclass (paths, grids, tolerances)
├── goes/                 # GOES XRS + proton data pipeline
├── ionosphere/           # IRI-2020, MSIS-2.0, IGRF-13 wrappers
├── irradiance/           # EUVAC+ 37-bin model + Chapman production rate
├── chemistry/            # GPI D-region ODE solver (RK45)
├── path/                 # NVISPath, ObliquePath, AbsorptionResult
├── absorption/           # Collision frequencies + AH/SW dispersion
├── precipitation/        # PCA (PSTAR) + AA (ESTAR) stopping power
├── parallel/             # multiprocessing.Pool batch runner
└── validate/             # RMSE, skill score S_F, DRAP2/Sato baselines
```

---

## Validation (Chakraborty et al. 2021, Table 3)

X2.1 flare, 2015-03-11 16:22 UT — OTT station (45.4°N, 284.5°E) — f = 30 MHz:

| Formulation | RMSE [dB] |
|---|---|
| AH + Schunk-Nagy | 0.32 |
| AH + Chapman-Cowling | 0.31 |
| AH + Maxwell-Boltzmann | 1.34 |
| Sen-Wyller + monoenergetic | 0.28 |

---

## Citation

If you use raidpy in published work, please cite:

> Chakraborty, S., Baker, J. B. H., & Fiori, R. A. D. (2021). *Evaluation of HF absorption model for solar flare induced shortwave fadeout*. Radio Science, 56, e2021RS007256. https://doi.org/10.1029/2021RS007256
