"""Scoped worker count and ordered, worker-local evaluation."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
import multiprocessing as mp

from ..solver.parallel_verification import resolve_max_workers

_UNSET = object()
_workers = ContextVar("autogen_workers", default=1)


def _initialize(initialize, initargs):
    global _state, _error
    _error = None
    try:
        _state = initialize(*initargs)
    except Exception as exc:
        # An exception escaping a pool initializer becomes BrokenProcessPool.
        _error = exc


def _apply(function, item):
    if _error is not None:
        raise _error
    return function(_state, item)


class _Mapper:
    def __init__(self, count, initialize, initargs):
        self.count = count
        self.initialize = initialize
        self.initargs = initargs
        self.pool = None
        self.state = _UNSET

    def map(self, function, items):
        """Return one result per contiguous chunk, in input order."""
        length = len(items)
        if not length:
            return []

        count = min(self.count, length // 256)
        if count < 2:
            if self.initialize is None:
                return [function(items)]
            if self.state is _UNSET:
                self.state = self.initialize(*self.initargs)
            return [function(self.state, items)]

        # Allow uneven workloads to balance across up to four chunks per worker.
        size = (length + 4 * count - 1) // (4 * count)
        chunks = (items[i:i + size] for i in range(0, length, size))
        if self.pool is None:
            self.pool = ProcessPoolExecutor(
                count, mp_context=mp.get_context("spawn"),
                initializer=_initialize if self.initialize else None,
                initargs=(self.initialize, self.initargs),
            )
        evaluate = partial(_apply, function) if self.initialize else function
        return list(self.pool.map(evaluate, chunks))


@contextmanager
def parallel(num_workers=None, *, initialize=None, initargs=()):
    """Map a function over contiguous chunks of a list or range.

    Each worker initializes its state on first use. The callback receives
    (state, chunk) with an initializer or just (chunk) otherwise.

    Spawned workers need importable functions, picklable arguments and a
    guarded script entry point.
    """
    count = _workers.get() if num_workers is None else resolve_max_workers(num_workers)
    mapper = _Mapper(count, initialize, initargs)
    token = _workers.set(count)
    try:
        yield mapper
    finally:
        _workers.reset(token)
        if mapper.pool is not None:
            mapper.pool.shutdown()
        mapper.state = None
