"""runner.py — multiprocessing.Pool batch runner for (event × path) combinations.

This module provides the outer parallelism layer for raidpy.  The Numba-JIT
kernels in ``dispersion.py`` and ``chapman.py`` provide intra-event speedups
(vectorised over the altitude grid); ``run_batch`` provides inter-event
parallelism via ``multiprocessing.Pool``.

Design
------
The batch runner follows a simple map-reduce pattern::

    args = [(fn, event, path, config) for event in events for path in paths]
    results = Pool(n_workers).map(_run_one, args)

where ``fn`` is any callable with the signature::

    fn(event: datetime, path: NVISPath | ObliquePath, *, config: Config)
        -> AbsorptionResult

The default is ``raidpy.compute_swf``.  Custom callables (e.g. ``compute_pca``
with extra arguments pre-bound via ``functools.partial``) are also supported.

Numba JIT warm-up
-----------------
Each worker process compiles the Numba JIT kernels on its first call
(``_collision_jit``, ``_production_jit``, ``_C_gauss_laguerre``).  This
warm-up takes ~2–5 s per worker.  The ``cache=True`` flag on all Numba
kernels ensures the compiled code is cached on disk between runs.

Pickling constraint
--------------------
The ``_run_one`` function is defined at module level (not as a lambda or
nested function) so that it is picklable by Python's ``multiprocessing``
module.  The ``fn`` argument must also be picklable — built-in functions
and module-level functions satisfy this; lambdas do not.

Failure isolation
-----------------
If a single worker fails (e.g. bad data for one event), it is logged via
``loguru`` and returns ``None`` without crashing the entire batch.  The
caller receives a list with ``None`` entries for failed tasks.

Performance targets (from Chakraborty et al. 2021 dataset)
-----------------------------------------------------------
* Single event × single NVIS station (30-MHz, 60–120 km, 60-min window):
  < 2 min on a 4-core laptop
* 21 X-class events × 28 riometer stations = 588 tasks:
  < 30 min with ``Pool(8)`` on an 8-core workstation

Usage
-----
::

    from datetime import datetime
    import numpy as np
    from raidpy.path.profile import NVISPath
    from raidpy.parallel.runner import run_batch

    events = [
        datetime(2015, 3, 11, 16, 0),
        datetime(2014, 10, 22, 14, 0),
    ]
    paths = [
        NVISPath(lat=45.4, lon=-75.5, freq_hz=30e6),   # Ottawa
        NVISPath(lat=67.4, lon=26.6,  freq_hz=30e6),   # Sodankylä
    ]

    # 2 events × 2 paths = 4 tasks, 2 workers
    results = run_batch(events, paths, n_workers=2)
    # results[0] → OTT event 1, results[1] → SOD event 1, etc.

    # Results are ordered: outer loop over events, inner over paths
    for i, ev in enumerate(events):
        for j, path in enumerate(paths):
            res = results[i * len(paths) + j]
            if res is not None:
                print(f"{ev.date()} {path.lat:.1f}°N: "
                      f"β_peak = {res.beta_ah_cc.max():.2f} dB")
"""

from __future__ import annotations

import traceback
from datetime import datetime
from multiprocessing import Pool, cpu_count
from typing import Callable, Sequence

from loguru import logger

from raidpy.config import Config
from raidpy.path.profile import AbsorptionResult, NVISPath, ObliquePath


def _run_one(args: tuple) -> "AbsorptionResult | None":
    """Top-level worker function for multiprocessing.Pool.

    Must be defined at module level (not nested or lambda) to be picklable
    by Python's ``multiprocessing`` backend.

    Parameters
    ----------
    args : tuple
        A 4-tuple ``(fn, event, path, config)`` where:

        * ``fn``     — callable(event, path, *, config) → AbsorptionResult
        * ``event``  — UTC event datetime
        * ``path``   — NVISPath or ObliquePath
        * ``config`` — raidpy Config instance

    Returns
    -------
    AbsorptionResult or None
        Returns *None* if the worker raises an exception, so that the
        calling ``Pool.map`` can continue processing remaining tasks.

    Notes
    -----
    On failure the full traceback is logged at ERROR level via ``loguru``.
    The exception is *not* re-raised, ensuring the Pool does not terminate
    other workers.
    """
    fn, event, path, config = args
    try:
        return fn(event, path, config=config)
    except Exception:
        logger.error(
            f"Worker failed for event={event}, path={type(path).__name__} "
            f"(lat={getattr(path, 'lat', '?'):.1f}, "
            f"lon={getattr(path, 'lon', '?'):.1f}):\n" + traceback.format_exc()
        )
        return None


def run_batch(
    events: Sequence[datetime],
    paths: Sequence["NVISPath | ObliquePath"],
    fn: Callable | None = None,
    config: Config = Config(),
    n_workers: int | None = None,
) -> list["AbsorptionResult | None"]:
    """Run a compute function over all (event × path) combinations in parallel.

    Constructs the full Cartesian product ``events × paths``, dispatches each
    (event, path) pair to a worker process, and collects the results.

    Parameters
    ----------
    events : list[datetime]
        UTC event datetimes.  Each event defines the time window for data
        fetching (GOES XRS, etc.) and the GPI simulation period.
    paths : list[NVISPath | ObliquePath]
        Propagation paths (riometer stations, ionosonde links, oblique paths).
        All paths are computed for every event.
    fn : callable or None, optional
        Compute function with signature
        ``fn(event: datetime, path: ..., *, config: Config) → AbsorptionResult``.
        Defaults to ``raidpy.compute_swf``.  Use ``functools.partial`` to
        pre-bind additional arguments (e.g. a pre-fetched ``background``).
    config : Config, optional
        Shared configuration passed to every worker.  Workers receive a copy
        (via pickle) so modifications in workers do not affect the main process.
    n_workers : int or None, optional
        Number of parallel worker processes.  Defaults to ``cpu_count()``.
        Set ``n_workers=1`` to run sequentially (useful for debugging or
        profiling without multiprocessing overhead).

    Returns
    -------
    list[AbsorptionResult | None]
        Results in row-major (C) order over the events × paths grid.
        Element at index ``i * len(paths) + j`` is the result for
        ``events[i]`` and ``paths[j]``.  Failed tasks return ``None``.

    Notes
    -----
    **Worker Numba JIT compile time**: The first task processed by each
    worker triggers Numba JIT compilation (~2–5 s per worker).  This is
    cached on disk (``~/.cache/numba/`` or the system Numba cache dir) so
    subsequent runs are fast.  For short batch jobs (< 10 tasks) it may be
    faster to use ``n_workers=1`` to avoid the per-process JIT overhead.

    **Memory**: Each worker holds one ``IonosphereProfile`` and one
    ``AbsorptionResult`` in memory simultaneously.  For 28 stations the peak
    memory per worker is ~ 50 MB.  A Pool of 8 workers uses ~400 MB total.

    **Progress monitoring**: ``loguru`` logs each failed task.  For
    successful tasks, progress can be monitored by setting ``loguru`` level
    to DEBUG (``logger.enable("raidpy")``).

    **Oblique paths**: For ``ObliquePath``, the user must pre-compute the
    event-modified densities along the ray before calling ``run_batch``.
    This is because oblique paths require external ray-tracing which raidpy
    does not perform.  In practice, pre-compute ``ne_event`` for each
    (event, path) and wrap in a partial function.

    Examples
    --------
    Basic SWF batch over 21 events × 28 stations::

        from datetime import datetime
        from raidpy.parallel.runner import run_batch
        from raidpy.path.profile import NVISPath

        events = [datetime(2015, 3, 11), datetime(2014, 10, 22), ...]
        paths  = [NVISPath(lat=45.4, lon=-75.5), ...]
        results = run_batch(events, paths, n_workers=8)

    Custom function with pre-bound GOES data::

        import functools
        from raidpy.swf import compute_swf
        from raidpy.goes.fetcher import fetch_xrs

        xrs = fetch_xrs(start, end)
        fn  = functools.partial(compute_swf, goes_dataset=xrs)
        results = run_batch(events, paths, fn=fn, n_workers=4)
    """
    if fn is None:
        # Late import to avoid circular dependency at module load time
        from raidpy import compute_swf

        fn = compute_swf

    nw = n_workers or cpu_count()
    args = [(fn, ev, path, config) for ev in events for path in paths]
    n_tasks = len(args)

    logger.info(
        f"Batch: {len(events)} events × {len(paths)} paths = {n_tasks} tasks, "
        f"workers={nw}"
    )

    if nw == 1:
        # Single-process path — useful for debugging without Pool overhead.
        # Also avoids the requirement for fn to be picklable (allows lambdas).
        results = [_run_one(a) for a in args]
    else:
        with Pool(processes=nw) as pool:
            results = pool.map(_run_one, args)

    n_ok = sum(1 for r in results if r is not None)
    n_err = n_tasks - n_ok
    logger.info(f"Batch complete: {n_ok}/{n_tasks} succeeded, {n_err} failed")
    return results
