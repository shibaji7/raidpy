"""raidpy — HF Absorption & Phase Modeling Framework (v2.0).

Overview
--------
raidpy is a physics-based Python library for computing high-frequency (HF)
radio-wave absorption and excess phase through the ionosphere.  It implements
the four dispersion-relation / collision-frequency formulations evaluated in
Chakraborty et al. (2021) and extends the original RAID code with:

* A clean, typed public API (``compute_swf``, ``compute_pca``, ``compute_aa``)
* Support for both **vertical** (NVIS, riometer) and **oblique** ray paths
* **Phase** output (φ [rad]) alongside absorption (β [dB]) for every model
* Modern ionospheric models: IRI-2020 (``pyiri``), MSIS-2.0 (``pymsis``),
  IGRF-13 (``igrf``)
* Adaptive RK45 GPI ODE solver replacing the legacy fixed-step Euler loop
* Numba-JIT inner loops and ``multiprocessing.Pool`` outer parallelism
* A precipitation API for Polar Cap Absorption (PCA) and Auroral Absorption
  (AA) driven by GOES proton / POES electron flux data

Physical models implemented
---------------------------
+------------------+----------------------------------------+
| Formulation      | Collision frequency                    |
+==================+========================================+
| AH + SN          | Appleton-Hartree + Schunk-Nagy         |
+------------------+----------------------------------------+
| AH + CC          | Appleton-Hartree + Chapman-Cowling     |
+------------------+----------------------------------------+
| AH + MB          | Appleton-Hartree + Maxwell-Boltzmann   |
+------------------+----------------------------------------+
| SW + ME          | Sen-Wyller + monoenergetic             |
+------------------+----------------------------------------+

Pipeline (SWF)
--------------
::

    GOES XRS fetch (3-tier)
        ↓
    Background ionosphere (IRI-2020 + MSIS-2.0 + IGRF-13)
        ↓
    EUVAC+ 37-bin solar irradiance + GOES bin-35/36 injection
        ↓
    Chapman production rate q(χ, h, t)   [Numba-JIT]
        ↓
    GPI 4-species D-region ODE (RK45)    → ne(h, t)
        ↓
    Collision frequencies (FT / SN / AV_CC / AV_MB)  [Numba-JIT]
        ↓
    AH + SW dispersion → κ(h,t), μ(h,t)
        ↓
    Path integral → β [dB],  φ [rad]

Quickstart
----------
::

    from datetime import datetime
    import raidpy

    result = raidpy.compute_swf(
        date=datetime(2015, 3, 11, 16, 22),
        path=raidpy.NVISPath(lat=45.4, lon=-75.5, freq_hz=30e6),
    )

    print(result.beta_ah_sn)   # absorption time series, dB
    print(result.phi_ah_sn)    # excess phase time series, rad

Reference
---------
Chakraborty, S., Baker, J. B. H., & Fiori, R. A. D. (2021).
Evaluation of HF absorption model for solar flare induced shortwave fadeout.
*Radio Science*, 56, e2021RS007256.
https://doi.org/10.1029/2021RS007256
"""

from importlib.metadata import PackageNotFoundError, version

# ---------------------------------------------------------------------------
# Version — read from package metadata installed via pyproject.toml.
# Falls back to the hardcoded string when running from an editable checkout
# before `pip install -e .` has been run.
# ---------------------------------------------------------------------------
try:
    __version__: str = version("raidpy")
except PackageNotFoundError:
    __version__ = "2.0.0"

# ---------------------------------------------------------------------------
# Public API — everything a user needs is importable directly from `raidpy`
# ---------------------------------------------------------------------------
from raidpy.config import Config  # configuration object
from raidpy.parallel.runner import run_batch  # parallelised batch runner
from raidpy.path.profile import (
    AbsorptionResult,  # path geometry + output
    NVISPath,
    ObliquePath,
)
from raidpy.precipitation.aa import compute_aa  # electron-driven AA
from raidpy.precipitation.pca import compute_pca  # proton-driven PCA
from raidpy.swf import compute_swf  # solar-flare SWF pipeline

try:
    from raidpy.plotter import (
        FS_ANNOT,  # optional: needs matplotlib
        FS_LABEL,
        FS_LEGEND,
        FS_SUPER,
        FS_TITLE,
        add_altitude_marker,
        create_comparison_figure,
        get_chemistry_palette,
        get_collision_palette,
        plot_altitude_profile,
        plot_altitude_time_heatmap,
        save_figure,
    )

    _PLOTTER_AVAILABLE = True
except ImportError:
    _PLOTTER_AVAILABLE = False

__all__ = [
    # Configuration
    "Config",
    # Path geometry
    "NVISPath",
    "ObliquePath",
    # Output container
    "AbsorptionResult",
    # Top-level compute functions
    "compute_swf",
    "compute_pca",
    "compute_aa",
    # Batch runner
    "run_batch",
    # Plotting utilities (optional — requires matplotlib)
    "create_comparison_figure",
    "plot_altitude_time_heatmap",
    "plot_altitude_profile",
    "add_altitude_marker",
    "get_chemistry_palette",
    "get_collision_palette",
    "save_figure",
    "FS_LABEL",
    "FS_TITLE",
    "FS_SUPER",
    "FS_LEGEND",
    "FS_ANNOT",
    # Package metadata
    "__version__",
]
