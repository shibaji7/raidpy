"""ionization_tables.py: NIST PSTAR/ESTAR reference tables for validation.

These are the actual digitised NIST values for air (dry, sea-level).
Used to verify the analytical fits in ionization.py.

Source: NIST Physical Reference Data
    PSTAR: https://physics.nist.gov/PhysRefData/Star/Text/PSTAR.html
    ESTAR: https://physics.nist.gov/PhysRefData/Star/Text/ESTAR.html
"""

import numpy as np

# ---------------------------------------------------------------------------
# NIST PSTAR — proton stopping power in air (dry), MeV cm²/g
# Selected kinetic energies (MeV)
# ---------------------------------------------------------------------------

PSTAR_E_MeV = np.array(
    [
        0.001,
        0.0015,
        0.002,
        0.003,
        0.004,
        0.005,
        0.006,
        0.008,
        0.010,
        0.015,
        0.020,
        0.030,
        0.040,
        0.050,
        0.060,
        0.080,
        0.100,
        0.150,
        0.200,
        0.300,
        0.400,
        0.500,
        0.600,
        0.800,
        1.000,
        1.500,
        2.000,
        3.000,
        4.000,
        5.000,
        6.000,
        8.000,
        10.00,
        15.00,
        20.00,
        30.00,
        40.00,
        50.00,
    ]
)

PSTAR_S_MeVcm2g = np.array(
    [
        259.5,
        193.5,
        157.2,
        114.8,
        90.21,
        74.33,
        63.23,
        48.80,
        39.39,
        24.66,
        17.00,
        9.677,
        6.481,
        4.883,
        3.921,
        2.812,
        2.208,
        1.468,
        1.117,
        0.750,
        0.570,
        0.462,
        0.390,
        0.299,
        0.249,
        0.183,
        0.149,
        0.117,
        0.0998,
        0.0877,
        0.0793,
        0.0681,
        0.0605,
        0.0490,
        0.0420,
        0.0335,
        0.0283,
        0.0248,
    ]
)

# ---------------------------------------------------------------------------
# NIST ESTAR — electron stopping power in air (dry), MeV cm²/g
# Selected kinetic energies (MeV = keV/1000)
# ---------------------------------------------------------------------------

ESTAR_E_MeV = np.array(
    [
        0.001,
        0.0015,
        0.002,
        0.003,
        0.004,
        0.005,
        0.006,
        0.008,
        0.010,
        0.015,
        0.020,
        0.030,
        0.040,
        0.050,
        0.060,
        0.080,
        0.100,
        0.150,
        0.200,
        0.300,
        0.400,
        0.500,
    ]
)

ESTAR_S_MeVcm2g = np.array(
    [
        23.77,
        17.21,
        13.43,
        9.258,
        7.099,
        5.749,
        4.841,
        3.638,
        2.914,
        1.987,
        1.533,
        1.042,
        0.7930,
        0.6439,
        0.5430,
        0.4084,
        0.3276,
        0.2208,
        0.1682,
        0.1144,
        0.0873,
        0.0715,
    ]
)
