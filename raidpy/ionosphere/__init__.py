"""raidpy.ionosphere — Background ionospheric state: IRI-2020, MSIS-2.0, IGRF-13.

Assembles the three standard empirical models into a single ``IonosphereProfile``
dataclass that carries all ionospheric and geomagnetic quantities needed for
absorption and phase calculations.

+---------+--------------------+------------------------------------------+
| Model   | Interface          | Quantities                               |
+=========+====================+==========================================+
| IRI-2020| ``pyiri``          | Ne [m⁻³], Te [K], Ti [K], ion fractions |
| MSIS-2.0| ``pymsis``         | Neutral densities N₂/O₂/O/He/H, Tn [K] |
| IGRF-13 | ``igrf``           | B_north, B_east, B_down, |B|, inclination|
+---------+--------------------+------------------------------------------+

Factory function
----------------
``get_background(date, lat, lon, alts_km, ...)``
    Calls all three models in order (IRI → MSIS → IGRF) and returns an
    ``IonosphereProfile``.  Override hooks (``ne_override``, ``Te_override``,
    ``nn_override``) allow injecting assimilated or physics-model data.

Examples
--------
::

    from datetime import datetime
    import numpy as np
    from raidpy.ionosphere import get_background

    bg = get_background(
        datetime(2015, 3, 11, 16, 22),
        lat=45.4, lon=-75.5,
        alts_km=np.arange(60., 121., 1.),
    )
    print(f"Peak Ne (background): {bg.ne.max():.2e} m⁻³")
"""

from raidpy.ionosphere.background import IonosphereProfile, get_background
from raidpy.ionosphere.igrf13 import IGRF2d
from raidpy.ionosphere.iri import IRI2d
from raidpy.ionosphere.msise import MSISE2d
from raidpy.ionosphere.sep_heating import sep_electron_heating

__all__ = [
    "IRI2d",
    "MSISE2d",
    "IGRF2d",
    "IonosphereProfile",
    "get_background",
    "sep_electron_heating",
]
