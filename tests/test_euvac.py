"""Tests for EUVAC+ solar irradiance model."""

import numpy as np

from raidpy.irradiance.euvac import REFERENCE, Euvac


def test_quiet_sun_spectrum_shape():
    e = Euvac(f107d=70.0, f107a=70.0)
    assert e.flux.shape == (37,)


def test_quiet_sun_below_f107_80():
    """F10.7 < 80 → flux = 0.8 × reference."""
    e = Euvac(f107d=70.0, f107a=70.0)
    np.testing.assert_allclose(e.flux, 0.8 * REFERENCE, rtol=1e-10)


def test_quiet_sun_f107_120():
    """F10.7 = 120 → flux > reference (enhanced)."""
    e = Euvac(f107d=120.0, f107a=120.0)
    assert np.all(e.flux >= REFERENCE)


def test_goes_injection_increases_bins_35_36():
    """Injecting high XRS flux should increase bins 35 and 36."""
    import xarray as xr

    times = np.array([np.datetime64("2015-03-11T16:22:00", "ns")])
    ds = xr.Dataset(
        {
            "xrsa_W_m2": ("time", np.array([5e-4])),  # X5 class
            "xrsb_W_m2": ("time", np.array([5e-3])),
        },
        coords={"time": times},
    )
    e_quiet = Euvac(f107d=148.0, f107a=134.0)
    e_goes = Euvac(f107d=148.0, f107a=134.0, xrs_dataset=ds)
    assert e_goes.flux[35] > e_quiet.flux[35]
    assert e_goes.flux[36] > e_quiet.flux[36]
