"""How many threads the per-altitude ODE loops may use."""

from __future__ import annotations

import scipy

_SCIPY = tuple(int(x) for x in scipy.__version__.split(".")[:2])


def ode_n_jobs(method: str) -> int:
    """Number of joblib threads for solving altitudes with ``solve_ivp(method)``.

    LSODA wraps a Fortran solver with shared state; SciPy before 1.17 refuses to
    run it in several threads at once (``IntegratorConcurrencyError``), so those
    versions solve one altitude at a time.  Other methods are pure Python/NumPy.
    """
    if str(method).upper() == "LSODA" and _SCIPY < (1, 17):
        return 1
    return -1
