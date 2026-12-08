"""IRI temperature fallback must warn and give Te = Tn (not a synthetic ramp)."""
from datetime import datetime

import numpy as np
import pytest

PyIRI = pytest.importorskip("PyIRI")


def test_temperature_fallback_warns_and_uses_tn(monkeypatch):
    from raidpy.ionosphere.background import get_background

    def boom(*a, **k):
        raise AttributeError("forced failure")

    monkeypatch.setattr(PyIRI, "IRI", boom, raising=False)

    alts = np.arange(60.0, 121.0, 5.0)
    with pytest.warns(RuntimeWarning, match="IRI temperatures unavailable"):
        bg = get_background(datetime(2017, 9, 8, 14), 63.5, 180.0, alts)

    np.testing.assert_allclose(bg.Te, bg.Tn)
    np.testing.assert_allclose(bg.Ti, bg.Tn)
    # old behaviour was Te ~ 650 K at 90 km; Te must now be close to Tn there
    i = int(np.argmin(abs(alts - 90.0)))
    assert bg.Te[i] < 300.0


def test_te_override_still_wins_when_fallback_active(monkeypatch):
    from raidpy.ionosphere.background import get_background

    monkeypatch.setattr(PyIRI, "IRI", lambda *a, **k: 1 / 0, raising=False)
    alts = np.arange(60.0, 121.0, 5.0)
    te = np.full_like(alts, 777.0)
    with pytest.warns(RuntimeWarning):
        bg = get_background(datetime(2017, 9, 8, 14), 63.5, 180.0, alts, Te_override=te)
    np.testing.assert_allclose(bg.Te, 777.0)
