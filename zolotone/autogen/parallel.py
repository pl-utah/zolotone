"""Ordered batches for LUT generation and exhaustive verification."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import multiprocessing as mp
import sys
import threading

from ..solver.parallel_verification import resolve_max_workers

_workers = ContextVar("autogen_workers", default=1)


@contextmanager
def parallel(num_workers: int):
    """Opt into Linux fork workers for LUT and ZFV loops in this scope."""
    token = _workers.set(resolve_max_workers(num_workers))
    try:
        yield
    finally:
        _workers.reset(token)


def _initialize(evaluate):
    # Fork inherits the compiled native evaluators, which cannot be pickled.
    global _evaluate
    _evaluate = evaluate
    _workers.set(1)


def _run_chunk(chunk):
    return _evaluate(chunk)


def map_ranges(evaluate, points: range):
    """Evaluate contiguous ranges in order, keeping small domains serial."""
    count = min(_workers.get(), len(points) // 256)
    # Avoid forking from a multithreaded Python host.
    if (count < 2 or sys.platform != "linux" or mp.current_process().daemon
            or threading.active_count() > 1):
        return [evaluate(points)]
    size = (len(points) + count - 1) // count
    chunks = (points[i:i + size] for i in range(0, len(points), size))
    with ProcessPoolExecutor(
        count, mp_context=mp.get_context("fork"), initializer=_initialize, initargs=(evaluate,),
    ) as pool:
        return list(pool.map(_run_chunk, chunks))
