"""constants.py — Package-wide physical and model constants for raidpy.

Loads ``raidpy/config.toml`` at import time and exposes:

* Flat module-level names for physical constants (usable inside Numba @njit)
* Section dicts (``GPI``, ``SIX``, ``SIC``, ``PRECIP``, ``IRR``, ``MODEL``,
  ``COLL``, ``CHEM``) for structured access in pure-Python code

Numba note
----------
Numba ``@njit`` functions cannot look up Python dicts at call time, but they
CAN use module-level scalar constants that are baked in at compile time.
Always import the flat names (``kB``, ``q_e``, etc.) when you need a constant
inside a JIT kernel.  Use section dicts only in regular Python code.

Usage
-----
::

    # Inside a Numba @njit function — use flat names
    from raidpy.constants import kB, q_e, m_e

    # In regular Python — use section dicts
    from raidpy.constants import GPI, CHEM, PRECIP
    rtol = CHEM["rtol"]
    ad   = GPI["alpha_d"]
"""

from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomllib  # type: ignore[no-redef]
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ImportError as exc:
            raise ImportError(
                "raidpy requires tomllib (Python ≥ 3.11) or the 'tomli' "
                "back-port for Python 3.10.  Install with: pip install tomli"
            ) from exc

# ---------------------------------------------------------------------------
# Load the TOML file
# ---------------------------------------------------------------------------

_TOML_PATH = Path(__file__).parent / "config.toml"

with open(_TOML_PATH, "rb") as _fh:
    _cfg = tomllib.load(_fh)

# ---------------------------------------------------------------------------
# Physical constants (flat names — safe inside Numba @njit)
# ---------------------------------------------------------------------------

kB: float = _cfg["physical"]["kB"]
q_e: float = _cfg["physical"]["q_e"]
m_e: float = _cfg["physical"]["m_e"]
eps0: float = _cfg["physical"]["eps0"]
c: float = _cfg["physical"]["c"]
amu: float = _cfg["physical"]["amu"]
g0: float = _cfg["physical"]["g0"]
Re_m: float = _cfg["physical"]["Re_m"]
dB_per_Np: float = _cfg["physical"]["dB_per_Np"]

# ---------------------------------------------------------------------------
# Derived constants
# ---------------------------------------------------------------------------

#: Energy per ion pair in air [J]  (W_ion_eV × q_e)
W_ion_J: float = _cfg["precipitation"]["W_ion_eV"] * q_e

# ---------------------------------------------------------------------------
# Section dicts (for use in regular Python; NOT inside @njit)
# ---------------------------------------------------------------------------

#: Global model defaults (freq_hz, sw_gl_order)
MODEL: dict = _cfg["model"]

#: Collision frequency coefficients
COLL: dict = _cfg["collision"]

#: Chemistry ODE settings and altitude blend parameters
CHEM: dict = _cfg["chemistry"]

#: GPI 4-species rate constants and λ tables
GPI: dict = _cfg["chemistry"]["gpi"]

#: Six-species additional rate constants
SIX: dict = _cfg["chemistry"]["six"]

#: SIC-reduced additional rate constants
SIC: dict = _cfg["chemistry"]["sic"]

#: Energetic particle precipitation parameters
PRECIP: dict = _cfg["precipitation"]

#: Irradiance / Chapman species masses and SZA settings
IRR: dict = _cfg["irradiance"]
