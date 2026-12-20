# SPDX-License-Identifier: MIT
"""Distributed execution with per-item seeding, checkpoint/resume and provenance (infrastructure).

Every work item derives its random stream from ``(base_seed, item_index)``, never from the worker, so a run at
one, two or eight workers gives bitwise-identical results; long runs checkpoint by chunk and resume to the same
result as an uninterrupted run: the checkpoint stores every result with its type (arrays with dtype and shape, NumPy
scalars, complex numbers, tuples, mappings; ``serialization``), and a resumed run restores them as they were returned.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path as _Path
from typing import Any, Callable, Optional, Sequence

import numpy as np


def item_seed(base_seed: int, index: int) -> np.random.Generator:
    return np.random.default_rng([int(base_seed), int(index)])


def _run_item(args):
    fn, item, index, base_seed = args
    return index, fn(item, item_seed(base_seed, index))


def distributed_map(fn: Callable[[Any, np.random.Generator], Any], items: Sequence[Any], *, workers: int = 1,
                    base_seed: int = 0, chunk: Optional[int] = None, checkpoint: Optional[str] = None) -> dict:
    """Map ``fn(item, rng)`` over items with per-item streams; results are returned in item order.

    ``checkpoint`` names a JSON file written after every chunk (to a temporary file that then replaces it). A run
    that finds the file restores the results it holds and computes the others; the results are plain data (numbers,
    strings, arrays, tuples, lists, mappings of these) and come back with the types they were returned with. A
    checkpoint of another run (another ``base_seed`` or number of items) is refused. The provenance records the
    executor, worker count, chunking, per-chunk timings and, as ``resumed``, the number of results restored from the
    checkpoint (0 for a run that started without one).
    """
    items = list(items)
    n = len(items)
    chunk = int(chunk) if chunk else n
    results: dict = {}
    timings = []
    if checkpoint and os.path.exists(checkpoint):
        saved = resume(checkpoint)
        if int(saved.get("base_seed", base_seed)) != int(base_seed) or int(saved.get("n_items", n)) != n:
            raise ValueError(f"the checkpoint {checkpoint} belongs to another run (base seed {saved.get('base_seed')}, "
                             f"{saved.get('n_items')} items; this run: base seed {int(base_seed)}, {n} items)")
        results = {i: v for i, v in saved["results"].items() if 0 <= i < n}
    restored = len(results)
    if workers > 1:
        import pickle
        try:
            pickle.dumps(fn)
        except Exception as exc:
            raise ValueError("distributed_map with workers > 1 needs a picklable (module-level) function") from exc
    for start in range(0, n, chunk):
        idx = [i for i in range(start, min(start + chunk, n)) if i not in results]
        if not idx:
            continue
        t0 = time.time()
        jobs = [(fn, items[i], i, base_seed) for i in idx]
        if workers > 1:                                  # the library's parallel map
            from .parallel import map as pmap
            for i, val in pmap(_run_item, jobs, jobs=int(workers), backend="processes"):
                results[i] = val
        else:
            for job in jobs:
                i, val = _run_item(job)
                results[i] = val
        timings.append(time.time() - t0)
        if checkpoint:
            _write_checkpoint(checkpoint, results, base_seed, n)
    ordered = [results[i] for i in range(n)]
    return {"results": ordered, "provenance": {"executor": "process" if workers > 1 else "serial", "workers": int(workers),
                                              "chunk": chunk, "base_seed": int(base_seed), "chunk_seconds": timings,
                                              "resumed": int(restored)}}


def _write_checkpoint(path: str, results: dict, base_seed: int, n_items: int) -> None:
    from .serialization import _encode
    text = json.dumps({"results": {str(k): _encode(v, f"the result of item {k}", numpy_scalars=True) for k, v in results.items()},
                       "base_seed": int(base_seed), "n_items": int(n_items)})
    tmp = f"{path}.tmp"
    _Path(tmp).write_text(text)
    os.replace(tmp, path)


def resume(checkpoint: str) -> Optional[dict]:
    """The content of a checkpoint, or ``None`` when the file does not exist: ``results`` (item index -> the result as
    it was returned), ``base_seed`` and ``n_items``."""
    if not os.path.exists(checkpoint):
        return None
    from .serialization import _decode
    saved = json.loads(_Path(checkpoint).read_text())
    saved["results"] = {int(k): _decode(v) for k, v in saved["results"].items()}
    return saved


__all__ = ["item_seed", "distributed_map", "resume"]
