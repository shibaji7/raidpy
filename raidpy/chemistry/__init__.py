"""raidpy.chemistry — D-region ion chemistry solvers.

Three solvers are available, ordered by physical complexity.  All share the
same ``(q_nt, Ne_iri, Tn, Te, nn, alts_km, t_eval)`` constructor signature
and return a result object whose ``.to_gpi_result()`` method (or the result
itself for ``GPISolver``) is compatible with the downstream absorption pipeline.

Solver comparison
-----------------
+--------------------+----------+------------------------------------------+
| Class              | Species  | Best for                                 |
+====================+==========+==========================================+
| GPISolver          | 4        | Mid-lat SWF (|MLAT| < 50°)              |
+--------------------+----------+------------------------------------------+
| PolarGPISolver     | 4        | High-lat SWF and weak PCA (|MLAT| > 50°)|
+--------------------+----------+------------------------------------------+
| SixSpeciesSolver   | 6        | Moderate-to-strong SPE / PCA             |
+--------------------+----------+------------------------------------------+
| SICReducedSolver   | 10       | Strong SPE, multi-day events, NOx/HOx    |
+--------------------+----------+------------------------------------------+

The ``chemistry_solver`` keyword in ``compute_pca()`` and ``compute_aa()``
accepts the string ``"gpi"``, ``"polar_gpi"``, ``"six_species"``, or
``"sic_reduced"`` to select the solver at runtime.

Examples
--------
::

    from raidpy.chemistry import GPISolver, PolarGPISolver, SixSpeciesSolver

    # Mid-latitude SWF
    result = GPISolver(q_nt=q, Ne_iri=ne, Tn=Tn, Te=Te,
                       nn=nn, alts_km=alts, t_eval=t).solve()

    # Polar cap, daytime
    result = PolarGPISolver(q_nt=q, Ne_iri=ne, Tn=Tn, Te=Te,
                            nn=nn, alts_km=alts, t_eval=t,
                            mlat=72.0, polar_night=False).solve()

    # Strong SPE — 6-species
    six   = SixSpeciesSolver(q_nt=q, Ne_iri=ne, Tn=Tn, Te=Te,
                             nn=nn, alts_km=alts, t_eval=t,
                             daytime=True).solve()
    gpi_r = six.to_gpi_result()   # feed into absorption pipeline

    # Long-duration SPE — 10-species with NOx accumulation
    from raidpy.chemistry import SICReducedSolver
    sic   = SICReducedSolver(q_nt=q, Ne_iri=ne, Tn=Tn, Te=Te,
                             nn=nn, alts_km=alts, t_eval=t,
                             daytime=True, nox_bg=1e8).solve()
    gpi_r = sic.to_gpi_result()
"""

from raidpy.chemistry.gpi import GPIResult, GPISolver
from raidpy.chemistry.polar_gpi import PolarGPISolver
from raidpy.chemistry.sic_reduced import SICReducedSolver, SICResult
from raidpy.chemistry.six_species import SixSpeciesResult, SixSpeciesSolver

__all__ = [
    # Solvers
    "GPISolver",
    "PolarGPISolver",
    "SixSpeciesSolver",
    "SICReducedSolver",
    # Result dataclasses
    "GPIResult",
    "SixSpeciesResult",
    "SICResult",
]
