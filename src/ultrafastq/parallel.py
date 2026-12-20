# SPDX-License-Identifier: MIT
"""Parallel ensembles and result caching.

:func:`map` is the library's one parallel map: ``fn`` over items with the back-end ``serial``, ``threads``,
``processes`` (the standard library: workers forked from a server process that imported the library, or new
interpreters where there is no fork), ``joblib`` or ``dask`` (a distributed scheduler when one is configured), the
results in the order of the items; with ``seed``, every item gets its own random stream, ``fn(item, rng)`` with
``rng = numpy.random.default_rng([seed, index])``, so that the results do not depend on the back-end, the number of
jobs or the chunking.  :func:`parallel_map` (the per-node responses of :func:`run_experiment` with ``n_jobs``) and
:func:`ultrafastq.parallel_distributed.distributed_map` run on it.

:class:`ResultCache` memoizes expensive responses keyed by a SHA-256 hash
of a canonical encoding of the function name and arguments (every value
with its type and length, arrays by dtype, shape and bytes), in memory and
optionally on disk as ``npz``; :func:`cached` decorates a function, and
:func:`configure_cache` enables or disables it globally (off by default so
that timing benchmarks are honest).  A call whose arguments have no stable
key, such as a lambda, runs without being memoized.
"""

from __future__ import annotations

import hashlib
import os
from functools import wraps
from typing import Callable, Optional, Sequence

import numpy as np

#: The back-ends of :func:`map`.
BACKENDS = ("serial", "threads", "processes", "joblib", "dask")


class _Seeded:
    """``fn(item, rng)`` with the item's own stream, as a picklable callable of ``(index, item)``."""

    def __init__(self, fn: Callable, seed: int):
        self.fn, self.seed = fn, int(seed)

    def __call__(self, pair):
        i, x = pair
        return self.fn(x, np.random.default_rng([self.seed, int(i)]))


def _context():
    import multiprocessing
    method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
    return multiprocessing.get_context(method)


def map(fn: Callable, items: Sequence, *, jobs: int = 1, backend: str = "auto", seed: Optional[int] = None,
        chunk: Optional[int] = None) -> list:  # noqa: A001  (``parallel.map``)
    """``fn`` over ``items`` in ``jobs`` workers, the results in the order of the items.

    ``backend``: ``"serial"``; ``"threads"``; ``"processes"`` (the standard library's process pool: forked from a
    server process on POSIX, new interpreters elsewhere; ``fn`` and the items must pickle, so ``fn`` is defined at
    module level); ``"joblib"`` (its process back-end, which pickles closures too); ``"dask"`` (``dask.bag``, on a
    distributed client when one is active); ``"auto"``: serial for one job or one item, joblib when installed, else
    processes.  ``jobs < 0`` uses every core.  ``seed``: ``fn(item, rng)`` with ``rng =
    numpy.random.default_rng([seed, index])``.  ``chunk``: items per task (processes, threads)."""
    items = list(items)
    call = fn if seed is None else _Seeded(fn, seed)
    work = items if seed is None else list(enumerate(items))
    n = (os.cpu_count() or 1) if jobs is None or jobs < 0 else int(jobs)
    n = max(1, min(n, len(items)))                    # never more workers than items
    if backend == "auto":
        if n == 1 or len(items) <= 1:
            backend = "serial"
        else:
            try:
                import joblib  # noqa: F401
                backend = "joblib"
            except ImportError:
                backend = "processes"
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BACKENDS)} or 'auto', not {backend!r}")
    if backend == "serial" or n == 1 or len(items) <= 1:
        return [call(x) for x in work]
    if backend == "threads":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=n) as ex:
            return list(ex.map(call, work))
    if backend == "processes":
        with _context().Pool(processes=n) as pool:
            return pool.map(call, work, chunksize=int(chunk) if chunk else 1)
    if backend == "joblib":
        from joblib import Parallel, delayed
        return list(Parallel(n_jobs=n, prefer="processes")(delayed(call)(x) for x in work))
    import dask.bag as db
    return list(db.from_sequence(work, npartitions=min(len(work), n)).map(call).compute())


def parallel_map(fn: Callable, items: Sequence, n_jobs: int = 1, backend: str = "auto") -> list:
    """:func:`map` with ``jobs=n_jobs`` (the per-node responses of :func:`ultrafastq.experiment.run_experiment`); a
    back-end that fails (an item or a function that does not pickle) falls back to the serial loop."""
    items = list(items)
    if n_jobs == 1 or len(items) <= 1:
        return [fn(x) for x in items]
    try:
        return map(fn, items, jobs=n_jobs, backend=backend)
    except ImportError:
        if backend == "joblib":
            raise
        return [fn(x) for x in items]
    except Exception:  # noqa: BLE001  (unpicklable work: the serial loop)
        return [fn(x) for x in items]


class _NoStableKey(TypeError):
    """An argument that has no description a cache key can be built from."""


def _hash_args(name: str, args, kwargs) -> str:
    """The cache key of a call: the SHA-256 of a canonical encoding of the function's name and its arguments.

    Every value enters with a tag of its type and the length of its encoding, and every container with the number of
    its elements, so that distinct arguments give distinct encodings: ``(1, 23)`` and ``(12, 3)``, ``([1, 2], [3])``
    and ``([1], [2, 3])``, ``1`` and ``1.0`` and ``"1"`` have different keys. Arrays enter by dtype, shape and bytes;
    an object by its class and all of its attributes; a function defined at module level by its module and name; a
    ``functools.partial`` and a bound method by their parts. A lambda, a function defined inside another function,
    a generator, a random generator and any other value without such a description have no stable key (the ``repr``
    of a function is a memory address that the interpreter reuses), and the call raises :class:`_NoStableKey`."""
    import functools
    import sys
    import types
    h = hashlib.sha256()

    def put(tag: str, payload: bytes = b"") -> None:
        h.update(tag.encode())
        h.update(len(payload).to_bytes(8, "little"))
        h.update(payload)

    def feed(x) -> None:
        if x is None:
            put("none")
        elif isinstance(x, (bool, np.bool_)):
            put("bool", b"1" if x else b"0")
        elif isinstance(x, (int, np.integer)):
            put("int", str(int(x)).encode())
        elif isinstance(x, (float, np.floating)):
            put("float", float(x).hex().encode())
        elif isinstance(x, (complex, np.complexfloating)):
            put("complex", (float(np.real(x)).hex() + "," + float(np.imag(x)).hex()).encode())
        elif isinstance(x, str):
            put("str", x.encode())
        elif isinstance(x, (bytes, bytearray)):
            put("bytes", bytes(x))
        elif isinstance(x, np.ndarray):
            if x.dtype.hasobject:
                raise _NoStableKey("an array of objects")
            put("ndarray", (str(x.dtype) + "|" + str(x.shape)).encode())
            put("data", np.ascontiguousarray(x).tobytes())
        elif isinstance(x, (list, tuple)):
            put("list" if isinstance(x, list) else "tuple", str(len(x)).encode())
            for y in x:
                feed(y)
        elif isinstance(x, (set, frozenset)):
            put("set", str(len(x)).encode())
            for y in sorted(x, key=lambda v: (type(v).__name__, repr(v))):
                feed(y)
        elif isinstance(x, dict):
            put("dict", str(len(x)).encode())
            for k in sorted(x, key=lambda v: (type(v).__name__, repr(v))):
                feed(k)
                feed(x[k])
        elif isinstance(x, functools.partial):
            put("partial")
            feed(x.func)
            feed(tuple(x.args))
            feed(dict(x.keywords))
        elif isinstance(x, types.MethodType):
            put("method", x.__func__.__qualname__.encode())
            feed(x.__self__)
        elif isinstance(x, (types.FunctionType, types.BuiltinFunctionType, type, np.ufunc)):
            module, qual = getattr(x, "__module__", None), getattr(x, "__qualname__", getattr(x, "__name__", ""))
            owner = sys.modules.get(module) if module else None
            for part in qual.split("."):
                owner = getattr(owner, part, None)
            if owner is not x:                             # a lambda, a closure, a local function: no name to find it by
                raise _NoStableKey(f"the function {qual!r}")
            put("function", f"{module}.{qual}".encode())
        elif hasattr(x, "__dict__") and not callable(x):
            put("object", f"{type(x).__module__}.{type(x).__qualname__}".encode())
            feed(dict(vars(x)))
        else:
            raise _NoStableKey(f"a value of type {type(x).__name__}")
    put("call", name.encode())
    feed(tuple(args))
    feed(dict(kwargs))
    return h.hexdigest()


class ResultCache:
    def __init__(self, directory: Optional[str] = None, enabled: bool = False):
        self.directory = directory
        self.enabled = enabled
        self.memory: dict = {}
        self.hits = 0
        self.misses = 0
        self.uncached = 0                  # calls whose arguments have no stable key: run, not memoized
        if directory:
            os.makedirs(directory, exist_ok=True)

    def get(self, key: str):
        if key in self.memory:
            self.hits += 1
            return self.memory[key]
        if self.directory:
            path = os.path.join(self.directory, key + ".npz")
            if os.path.exists(path):
                d = np.load(path, allow_pickle=False)
                out = {k: d[k] for k in d.files}
                self.memory[key] = out
                self.hits += 1
                return out
        self.misses += 1
        return None

    def put(self, key: str, value) -> None:
        self.memory[key] = value
        if self.directory and isinstance(value, dict) and all(isinstance(v, (np.ndarray, float, int)) or np.isscalar(v) for v in value.values()):
            np.savez(os.path.join(self.directory, key + ".npz"), **{k: np.asarray(v) for k, v in value.items()})


CACHE = ResultCache()


def configure_cache(enabled: bool = True, directory: Optional[str] = None) -> ResultCache:
    global CACHE
    CACHE = ResultCache(directory, enabled)
    return CACHE


def cached(fn: Callable) -> Callable:
    """Memoize ``fn`` through the global cache when it is enabled. A call with an argument that has no stable key (a
    lambda or a locally defined function, such as a field waveform; see :func:`_hash_args`) is not memoized: ``fn``
    runs, and the cache counts the call in ``uncached``."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not CACHE.enabled:
            return fn(*args, **kwargs)
        try:
            key = _hash_args(fn.__module__ + "." + fn.__qualname__, args, kwargs)
        except _NoStableKey:
            CACHE.uncached += 1
            return fn(*args, **kwargs)
        hit = CACHE.get(key)
        if hit is not None:
            return hit
        out = fn(*args, **kwargs)
        CACHE.put(key, out)
        return out
    return wrapper
