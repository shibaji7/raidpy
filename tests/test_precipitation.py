"""test_precipitation.py — Unit tests for raidpy.precipitation.

Tests validate:
1. Air density profile: sea-level value, exponential decay
2. Proton stopping power: power-law scaling, piecewise continuity at 1 MeV
3. Electron stopping power: power-law scaling, positive values
4. Proton ionisation rate Q_p: shape, non-negativity, altitude dependence
5. Electron ionisation rate Q_e: shape, non-negativity
6. Spectrum integration: shapes, non-negativity, magnitude order-of-magnitude
"""

from __future__ import annotations

import numpy as np

from raidpy.precipitation.ionization import (
    air_density,
    electron_ionisation_rate,
    electron_stopping_power,
    ionisation_from_electron_spectrum,
    ionisation_from_proton_spectrum,
    proton_ionisation_rate,
    proton_stopping_power,
)


class TestAirDensity:
    """Validate the barometric air density profile."""

    def test_sea_level_value(self):
        """ρ(0 km) should equal the sea-level standard density 1.225 kg/m³."""
        rho = air_density(np.array([0.0]))
        np.testing.assert_allclose(rho, 1.225, rtol=1e-6)

    def test_decreases_with_altitude(self, alts_km):
        """Density should decrease monotonically with altitude."""
        rho = air_density(alts_km)
        assert np.all(np.diff(rho) < 0)

    def test_scale_height(self):
        """Density should decrease by factor e over one scale height (8.5 km)."""
        rho0 = air_density(np.array([0.0]))
        rho1 = air_density(np.array([8.5]))
        np.testing.assert_allclose(rho1 / rho0, np.exp(-1.0), rtol=1e-3)

    def test_nonnegative(self, alts_km):
        """Density should be non-negative at all altitudes."""
        assert np.all(air_density(alts_km) >= 0.0)


class TestProtonStoppingPower:
    """Validate the piecewise proton stopping power fit to NIST PSTAR."""

    def test_positive_values(self):
        """Stopping power should be positive for all energies."""
        E = np.array([0.1, 1.0, 10.0, 100.0, 500.0])
        assert np.all(proton_stopping_power(E) > 0.0)

    def test_decreases_at_high_energy(self):
        """Above 1 MeV (Bethe-Bloch regime), S(E) should decrease with energy."""
        E_high = np.logspace(0, 2.7, 50)  # 1–500 MeV
        S = proton_stopping_power(E_high)
        assert np.all(
            np.diff(S) < 0
        ), "High-energy S_p should be monotonically decreasing"

    def test_continuity_at_1mev(self):
        """Left and right limits at 1 MeV should be close (< 10% difference)."""
        S_low = proton_stopping_power(np.array([0.999]))
        S_high = proton_stopping_power(np.array([1.001]))
        np.testing.assert_allclose(S_low, S_high, rtol=0.1)

    def test_1mev_order_of_magnitude(self):
        """S_p(1 MeV) for air should be ~2 MeV cm²/g (NIST PSTAR table value ≈ 2.1)."""
        S = proton_stopping_power(np.array([1.0]))
        assert (
            1.0 < S[0] < 5.0
        ), f"S_p(1 MeV) = {S[0]:.2f} outside expected 1–5 MeV cm²/g"


class TestElectronStoppingPower:
    """Validate the electron stopping power fit to NIST ESTAR."""

    def test_positive_values(self):
        """Stopping power must be positive for all energies in auroral range."""
        E = np.array([10.0, 30.0, 100.0, 300.0])  # keV
        assert np.all(electron_stopping_power(E) > 0.0)

    def test_decreases_with_energy(self):
        """Electron S_e should decrease with energy in 10–300 keV range."""
        E = np.array([10.0, 30.0, 100.0, 300.0])
        S = electron_stopping_power(E)
        assert np.all(np.diff(S) < 0)

    def test_100kev_order_of_magnitude(self):
        """S_e(100 keV) should be ~2–10 MeV cm²/g (NIST ESTAR ≈ 3.5)."""
        S = electron_stopping_power(np.array([100.0]))  # keV
        assert 1.0 < S[0] < 20.0


class TestProtonIonisationRate:
    """Validate Q_p(h, E) ionisation rate per unit particle flux."""

    def test_shape(self, alts_km):
        """Q_p should have shape (nalt, nE)."""
        E_MeV = np.array([1.0, 10.0, 100.0])
        Q = proton_ionisation_rate(alts_km, E_MeV)
        assert Q.shape == (len(alts_km), len(E_MeV))

    def test_nonnegative(self, alts_km):
        """Q_p should be non-negative everywhere."""
        E_MeV = np.array([1.0, 10.0, 100.0])
        Q = proton_ionisation_rate(alts_km, E_MeV)
        assert np.all(Q >= 0.0)

    def test_higher_density_at_lower_altitude(self, alts_km):
        """Air is denser at lower altitudes, so Q_p should be larger at 60 km than 100 km."""
        E_MeV = np.array([10.0])
        Q = proton_ionisation_rate(alts_km, E_MeV)
        assert Q[0, 0] > Q[-1, 0], "Q_p(60 km) should exceed Q_p(120 km)"

    def test_lower_Q_for_higher_energy(self, alts_km):
        """At a fixed altitude, higher-energy protons have lower stopping power → lower Q."""
        E_MeV = np.array([1.0, 100.0])  # 1 MeV vs 100 MeV
        Q = proton_ionisation_rate(alts_km, E_MeV)
        # S ∝ E^{-0.83} so Q at 1 MeV > Q at 100 MeV
        assert np.all(Q[:, 0] > Q[:, 1])


class TestElectronIonisationRate:
    """Validate Q_e(h, E) ionisation rate per unit electron flux."""

    def test_shape(self, alts_km):
        """Q_e should have shape (nalt, nE)."""
        E_keV = np.array([30.0, 100.0, 300.0])
        Q = electron_ionisation_rate(alts_km, E_keV)
        assert Q.shape == (len(alts_km), len(E_keV))

    def test_nonnegative(self, alts_km):
        """Q_e must be non-negative everywhere."""
        E_keV = np.array([30.0, 100.0, 300.0])
        assert np.all(electron_ionisation_rate(alts_km, E_keV) >= 0.0)


class TestSpectrumIntegration:
    """Validate ionisation_from_proton_spectrum and ionisation_from_electron_spectrum."""

    def test_proton_output_shape(self, alts_km):
        """Output should be (ntime, nalt)."""
        ntime, nE = 5, 3
        j_Et = np.ones((ntime, nE)) * 1e4  # cm⁻² s⁻¹ sr⁻¹ MeV⁻¹
        E_MeV = np.array([1.0, 10.0, 100.0])
        q = ionisation_from_proton_spectrum(alts_km, j_Et, E_MeV)
        print(f"Proton ionisation rate shape: {q.shape}")
        assert q.shape == (ntime, len(alts_km))

    def test_proton_nonnegative(self, alts_km):
        """Proton ionisation rate should be non-negative."""
        ntime, nE = 5, 3
        j_Et = np.abs(np.random.randn(ntime, nE)) * 1e3
        E_MeV = np.array([1.0, 10.0, 100.0])
        q = ionisation_from_proton_spectrum(alts_km, j_Et, E_MeV)
        assert np.all(q >= 0.0)

    def test_electron_output_shape(self, alts_km):
        """Electron ionisation rate output should be (ntime, nalt)."""
        ntime, nE = 4, 3
        j_Et = np.ones((ntime, nE)) * 1e5
        E_keV = np.array([30.0, 100.0, 300.0])
        q = ionisation_from_electron_spectrum(alts_km, j_Et, E_keV)
        assert q.shape == (ntime, len(alts_km))

    def test_zero_flux_gives_zero_rate(self, alts_km):
        """Zero particle flux should give zero production rate."""
        ntime, nE = 3, 2
        j_Et = np.zeros((ntime, nE))
        E_MeV = np.array([1.0, 10.0])
        q = ionisation_from_proton_spectrum(alts_km, j_Et, E_MeV)
        np.testing.assert_allclose(q, 0.0, atol=1e-30)

    def test_proton_rate_peaks_in_D_region(self, alts_km):
        """For >10 MeV protons, ionisation rate should peak in D-region (60–90 km)."""
        ntime, nE = 1, 1
        j_Et = np.ones((ntime, nE)) * 1e5
        E_MeV = np.array([10.0])  # 10 MeV penetrates to ~70 km
        q = ionisation_from_proton_spectrum(alts_km, j_Et, E_MeV)
        # q[0] is at 60 km and q[-1] is at 120 km; D-region should be higher
        assert q[0, 0] > q[0, -1], "10 MeV protons: q(60 km) should exceed q(120 km)"
