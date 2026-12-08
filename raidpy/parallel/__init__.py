"""raidpy.parallel — Batch parallelism over (event × path) Cartesian products.

Provides ``run_batch``, which dispatches a compute function (default:
``compute_swf``) over all (event × path) pairs using ``multiprocessing.Pool``.

Numba JIT kernels are compiled on the first call in each worker process
(~2–5 s warm-up, then cached on disk).  For short batches (< 10 tasks),
``n_workers=1`` avoids Pool overhead while still using the same code path.

Performance targets
-------------------
* 1 event × 1 NVIS station: < 2 min (single core)
* 21 events × 28 stations (588 tasks): < 30 min with ``n_workers=8``

Examples
--------
::

    from raidpy.parallel import run_batch

    results = run_batch(events, paths, n_workers=8)
    successful = [r for r in results if r is not None]
    print(f"{len(successful)}/{len(results)} tasks succeeded")
"""

from raidpy.parallel.runner import run_batch

__all__ = ["run_batch"]
