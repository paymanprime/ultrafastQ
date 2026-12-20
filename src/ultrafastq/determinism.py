# SPDX-License-Identifier: MIT
"""Determinism: the rules that make a computation repeatable, and the check that it is.

* :func:`scan` reads the library's source.  It must never touch global random state (``np.random.seed``, the legacy
  ``np.random.<distribution>`` functions, the standard library's ``random``) and never compile a numba kernel with
  ``fastmath``.  Every place where a function draws from a fresh, unseeded generator when its caller passes none is
  named in :data:`UNSEEDED_DEFAULTS`: these are samplers, repeatable when the caller passes ``rng``, and the test
  suite asserts that the registry and the source agree.  Two forms count: ``default_rng()`` without an argument, and
  ``default_rng(x)`` where ``x`` is a parameter of the enclosing function whose default is ``None`` (NumPy seeds a
  generator built from ``None`` from the operating system).
* Every ARPACK eigensolver call (``eigsh``, ``eigs``, ``svds``) passes a start vector ``v0``: without one ARPACK draws
  a random start, and its eigenpairs repeat only to round-off.
* :data:`THREAD_VARIABLES` and :func:`pin_threads`: the thread counts of BLAS, OpenMP and numba, fixed for a
  reproduction run.  Results agree to round-off across thread counts and platforms, not bit for bit, so published
  numbers are compared within their tolerances.
* :func:`repeat_check` runs validation records in a fresh process and compares every computed value with a reference
  run (a pickled suite), bit for bit, returning the records that differ and by how much.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

__all__ = ["UNSEEDED_DEFAULTS", "ARPACK", "THREAD_VARIABLES", "scan", "pin_threads", "repeat_check"]

_SAMPLER = "a sampler: passing rng (or a seed) makes it repeatable"
#: Every function that draws from a generator without a seed (``np.random.default_rng()``, or ``default_rng(rng)``
#: with ``rng=None``) when its caller passes no generator: (module path relative to the package, qualified function
#: name) -> why.
UNSEEDED_DEFAULTS: dict = {
    ("applications/detector_calibration.py", "simulate_pair_clicks"): _SAMPLER,
    ("applications/detector_calibration.py", "simulate_twin_beam_currents"): _SAMPLER,
    ("bsv_source/depletion_spatial.py", "depleted_pdc_shots"): "the truncated-Wigner shots of the depleted source; pass rng",
    ("bsv_source/heavy_tail.py", "sample_pareto_photons"): _SAMPLER,
    ("bsv_source/source.py", "single_shot_pulse"): _SAMPLER,
    ("ensembles/estimators.py", "sample_intensities"): _SAMPLER,
    ("ensembles/estimators.py", "estimate_ensemble"): "the Monte Carlo estimators of an ensemble; pass rng",
    ("ensembles/estimators.py", "sample_waveform_coefficients"): _SAMPLER,
    ("expdata/statistics.py", "sample_streaking_counts"): _SAMPLER,
    ("fields/core.py", "FieldObject.sample"): _SAMPLER,
    ("experiment.py", "_run_experiment_core"): ("the Monte Carlo node schemes of run_experiment; pass rng, or use a "
                                                "quadrature scheme, which draws nothing"),
    ("measure/tomography.py", "kraken_signal"): _SAMPLER,
    ("media/quantum_material.py", "BicircularDriver.sample_amplitudes"): _SAMPLER,
    ("phasespace/gaussian.py", "GaussianState.sample"): _SAMPLER,
    ("phasespace/gaussian.py", "GaussianState.stratified_sample"): _SAMPLER,
    ("phasespace/gaussian.py", "GaussianState.importance_sample"): _SAMPLER,
    ("phasespace/gaussian.py", "GaussianState.sample_positive_p"): "the positive-P draws in either gauge; pass rng",
    ("propagation/macroscopic_bsv.py", "macroscopic_spectrum"): "the importance shots of the focal average; pass rng",
}
#: The ARPACK eigensolvers of SciPy, which start from a random vector unless they are given ``v0``.
ARPACK = ("eigsh", "eigs", "svds")
#: The thread counts a reproduction run fixes.
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
_LEGACY = {"seed", "rand", "randn", "randint", "random", "random_sample", "ranf", "sample", "choice", "shuffle",
           "permutation", "normal", "uniform", "poisson", "binomial", "exponential", "gamma", "beta", "standard_normal",
           "multivariate_normal", "lognormal", "geometric", "negative_binomial", "chisquare", "laplace", "rayleigh",
           "get_state", "set_state", "bytes"}


def _attr_chain(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def scan(package_dir=None) -> dict:
    """The determinism rules over the source: ``global_state`` (calls of the global random state), ``fastmath``
    (numba decorators with fastmath), ``unseeded`` (the functions that call ``np.random.default_rng()`` without a
    seed, or ``default_rng(x)`` with a parameter ``x`` of theirs whose default is ``None``), ``arpack`` (ARPACK calls
    without a start vector) and ``problems`` (global state, fastmath, ARPACK calls without ``v0``, and unseeded sites
    missing from or stale in :data:`UNSEEDED_DEFAULTS`)."""
    pkg = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    global_state, fastmath, arpack, unseeded = [], [], [], set()
    for f in sorted(pkg.rglob("*.py")):
        rel = f.relative_to(pkg).as_posix()
        tree = ast.parse(f.read_text(encoding="utf-8"))
        stack: list = []
        params: list = []                      # per enclosing function: (its parameters, those whose default is None)

        class Visitor(ast.NodeVisitor):
            def visit_FunctionDef(self, node):
                a = node.args
                pos = a.posonlyargs + a.args
                defaults = list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
                names = {x.arg for x in pos + a.kwonlyargs} | {x.arg for x in (a.vararg, a.kwarg) if x is not None}
                params.append((names, {x.arg for x, d in defaults if isinstance(d, ast.Constant) and d.value is None}))
                stack.append(node.name)
                self.generic_visit(node)
                stack.pop()
                params.pop()
            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_ClassDef(self, node):
                stack.append(node.name)
                self.generic_visit(node)
                stack.pop()

            def visit_Import(self, node):
                if any(a.name == "random" for a in node.names):
                    global_state.append(f"{rel}:{node.lineno}: import random")
                self.generic_visit(node)

            def visit_ImportFrom(self, node):
                if node.module == "random" or (node.module in ("numpy.random", "np.random") and
                                               any(a.name in _LEGACY for a in node.names)):
                    global_state.append(f"{rel}:{node.lineno}: from {node.module} import ...")
                self.generic_visit(node)

            def visit_Call(self, node):
                chain = _attr_chain(node.func)
                parts = chain.split(".")
                if len(parts) == 3 and parts[0] in ("np", "numpy") and parts[1] == "random" and parts[2] in _LEGACY:
                    global_state.append(f"{rel}:{node.lineno}: {chain}()")
                if parts[-1] == "default_rng":
                    seeds = list(node.args) + [kw.value for kw in node.keywords if kw.arg == "seed"]
                    from_none = False
                    if len(seeds) == 1 and isinstance(seeds[0], ast.Name):
                        # the innermost enclosing function that has the name as a parameter decides
                        owner = next((ps for ps in reversed(params) if seeds[0].id in ps[0]), None)
                        from_none = owner is not None and seeds[0].id in owner[1]
                    if (not node.args and not node.keywords) or from_none:
                        unseeded.add((rel, ".".join(stack) or "<module>"))
                if parts[-1] in ARPACK and not any(kw.arg == "v0" for kw in node.keywords):
                    arpack.append(f"{rel}:{node.lineno}: {chain}() without v0")
                for kw in node.keywords:
                    if kw.arg == "fastmath" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                        fastmath.append(f"{rel}:{node.lineno}: {chain}(fastmath=...)")
                self.generic_visit(node)
        Visitor().visit(tree)
    problems = [f"global random state: {g}" for g in global_state] + [f"fastmath: {x}" for x in fastmath]
    problems += [f"ARPACK without a start vector: {a}" for a in arpack]
    problems += [f"unseeded generator not in UNSEEDED_DEFAULTS: {m} {fn}" for m, fn in sorted(unseeded - set(UNSEEDED_DEFAULTS))]
    problems += [f"UNSEEDED_DEFAULTS names {m} {fn}, which does not draw unseeded" for m, fn in sorted(set(UNSEEDED_DEFAULTS) - unseeded)]
    return {"global_state": global_state, "fastmath": fastmath, "arpack": arpack, "unseeded": sorted(unseeded),
            "problems": problems}


def pin_threads(n: int = 1, environ=None) -> dict:
    """Set every variable of :data:`THREAD_VARIABLES` to ``n`` in ``environ`` (the process environment by default);
    returns the previous values.  Takes effect for libraries loaded afterwards, so call it first, or pass the
    environment of a subprocess."""
    env = os.environ if environ is None else environ
    old = {k: env.get(k) for k in THREAD_VARIABLES}
    for k in THREAD_VARIABLES:
        env[k] = str(int(n))
    return old


_RUN = """
import json, math, pickle, sys
from ultrafastq.benchmarks import validation as V
from ultrafastq.benchmarks.limits import split
stored = pickle.load(open(sys.argv[1], "rb"))                 # the checks, and the limits reported beside them
ref = {(r.benchmark, r.check): r for r in [*stored["results"], *stored.get("limits", [])]}
out, fresh, fresh_limits = {}, [], []
for key in json.loads(sys.argv[2]):
    try:
        checks, limits = split([V._apply_meta(r) for r in V._VALIDATORS[key]()])
    except Exception as e:  # noqa: BLE001
        out[key] = {"error": f"{type(e).__name__}: {e}"}
        continue
    res = checks + limits
    fresh += checks
    fresh_limits += limits
    diffs, n = [], 0
    for r in res:
        o = ref.get((r.benchmark, r.check))
        n += 1
        if o is None:
            diffs.append([r.check, "not in the reference", None])
            continue
        a, b = o.computed, r.computed
        same = (a == b) or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
        if not same or o.passed != r.passed:
            try:
                rel = abs(float(a) - float(b)) / max(abs(float(a)), abs(float(b)), 1e-300)
            except (TypeError, ValueError):
                rel = None
            diffs.append([f"{r.benchmark}/{r.check}", "passed changed" if o.passed != r.passed else "value", rel])
    out[key] = {"checks": n, "diffs": diffs}
if len(sys.argv) > 3:                                         # the fresh results, a reference for a second run
    pickle.dump({"results": fresh, "limits": fresh_limits}, open(sys.argv[3], "wb"))
print(json.dumps(out))
"""


def repeat_check(reference: str, keys: Optional[Sequence[str]] = None, *, threads: int = 1,
                 python: Optional[str] = None, src: Optional[str] = None, reference_version: Optional[str] = None,
                 save: Optional[str] = None) -> dict:
    """Rerun validation records (all by default) in a fresh process with pinned threads and compare every computed
    value with the pickled ``reference`` suite, bit for bit.  Returns, per record, the checks and the differences
    (relative size, or a changed pass); ``identical`` lists the records that reproduce exactly.  The report names the
    library version that reran the records and, when given, the version that computed the reference.  ``save``
    pickles the fresh results, so that a second run can be compared with the first (which separates a change of the
    code since the reference from a run that does not repeat)."""
    from . import __version__
    from .benchmarks import validation as V
    keys = list(keys) if keys is not None else list(V._VALIDATORS)
    env = dict(os.environ)
    pin_threads(threads, env)
    if src:
        env["PYTHONPATH"] = src
    r = subprocess.run([python or sys.executable, "-c", _RUN, reference, json.dumps(keys)] + ([save] if save else []),
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    out = json.loads(r.stdout.strip().splitlines()[-1])
    return {"library_version": __version__, "reference": str(reference), "reference_version": reference_version,
            "threads": threads, "records": out,
            "identical": sorted(k for k, v in out.items() if "diffs" in v and not v["diffs"]),
            "differ": sorted(k for k, v in out.items() if v.get("diffs")),
            "errors": sorted(k for k, v in out.items() if "error" in v)}
