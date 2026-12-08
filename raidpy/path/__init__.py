"""raidpy.path — Path geometry and unified output dataclasses.

Defines three dataclasses that flow through the entire raidpy pipeline:

``NVISPath``
    Vertical (normal-incidence) propagation path for a riometer or ionosonde
    at a fixed geographic location.  The path integral reduces to a simple
    altitude integral (ds = 1 km per step) from 60 to 120 km.

``ObliquePath``
    Arbitrary oblique ray path supplied by the user.  Requires the full
    (lat, lon, alt_km) waypoint array, arc-length elements ds_m, and the
    event-modified ionospheric state (ne, Te, Tn, nn) along the ray.  IGRF-13
    is evaluated internally at each waypoint.

``AbsorptionResult``
    Unified output container returned by ``compute_swf``, ``compute_pca``,
    and ``compute_aa``.  Carries column-integrated absorption β [dB] and
    excess phase Φ [rad] for all four dispersion formulations:
    AH+SN, AH+CC, AH+MB, SW+ME.

Examples
--------
::

    import numpy as np
    from raidpy.path import NVISPath, ObliquePath, AbsorptionResult

    # Vertical riometer path at Ottawa
    path = NVISPath(lat=45.4, lon=-75.5, freq_hz=30e6)
    print(path.ds_m)   # constant 1000 m array

    # Oblique path at 45° elevation
    sin45 = np.sin(np.deg2rad(45.))
    alt   = np.arange(60., 121., 1.)
    ds_m  = np.full(len(alt), 1000. / sin45)   # longer arc per km altitude
    oblique = ObliquePath(
        waypoints=np.column_stack([np.full(len(alt), 45.4),
                                   np.full(len(alt), -75.5), alt]),
        ds_m=ds_m, ne=ne_event, Te=Te_bg, Tn=Tn_bg, nn=nn_bg, freq_hz=30e6,
    )
"""

from raidpy.path.profile import AbsorptionResult, NVISPath, ObliquePath

__all__ = ["NVISPath", "ObliquePath", "AbsorptionResult"]
