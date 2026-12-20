# SPDX-License-Identifier: MIT
"""Performance and scaling of the library's main kernels.

:func:`scaling_report` times each kernel at several problem sizes, fits the
power-law exponent of the wall-clock time versus size, and names the
bottleneck.  Timings are machine dependent; the exponents and the ranking
of the bottlenecks are not.  The kernels and their expected scalings:

* ``sfa_dipole``: the Lewenstein dipole with the vectorized (t, t′) double
  sum, O(n_t²) in the number of time-grid points;
* ``gaussian_core``: symplectic eigenvalues / log-negativity of an N-mode
  Gaussian state, O(N³) dense linear algebra on 2N×2N matrices;
* ``bloch_messiah``: Euler decomposition of a 2N×2N symplectic, O(N³);
* ``lcog_wigner``: Wigner evaluation of a K-component LCoG on a fixed
  grid, O(K);
* ``ensemble_nodes``: the intensity ensemble at fixed grid, O(n_nodes);
* ``fock_oracle``: two-mode squeezer exponential in a truncated Fock space
  of dimension N per mode (QuTiP), O(N⁶) for the dense N²×N² exponential
  — the steepest scaling in the library, which is why the oracle is used
  for validation at small N only.

Performance tracking: :func:`measure_kernels` times the tracked kernels (best of repeats, with
the machine and the thread counts), :data:`BASELINES` stores the release's measurement,
:func:`compare_to_baseline` flags every kernel more than :data:`SLOWDOWN` slower than its baseline on the same
machine, and :func:`performance_section` writes the measured section of ``docs/performance.md``
(``ultrafastq perf run|update``).
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np


def _fit_exponent(sizes, times) -> float:
    x, y = np.log(np.asarray(sizes, float)), np.log(np.maximum(np.asarray(times, float), 1e-9))
    return float(np.polyfit(x, y, 1)[0])


def _asymptotic_exponent(sizes, times) -> float:
    """Slope between the two largest sizes (the regime where the kernel,
    not the Python overhead, dominates)."""
    s, t = np.asarray(sizes, float), np.maximum(np.asarray(times, float), 1e-9)
    return float(np.log(t[-1] / t[-2]) / np.log(s[-1] / s[-2]))


def _time(fn, repeat: int = 1) -> float:
    """The best of ``repeat`` wall-clock times of ``fn()``, with the garbage collector off while it runs (as ``timeit``
    does): a collection of garbage left by earlier work is not the kernel's time."""
    import gc
    best = float("inf")
    was_on = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t0)
    finally:
        if was_on:
            gc.enable()
    return best


def scaling_report(quick: bool = False, fmt: str = "rows", include_fock: bool = True) -> object:
    """Time the main kernels versus problem size and fit the exponents.

    Parameters
    ----------
    quick : bool
        Smaller size ranges (for tests).
    fmt : {"rows", "text", "latex"}
    include_fock : bool
        Include the QuTiP Fock-oracle timing (skipped if QuTiP is absent).

    Returns
    -------
    rows: one dict per kernel with ``sizes``, ``times``, ``exponent``,
    ``expected``, ``bottleneck`` and ``note``; or a rendered table.
    """
    from ..bsv_source import bogoliubov_evolve
    from ..gaussian_multimode import bloch_messiah, symplectic_eigenvalues
    from ..gaussian_multimode.core import two_mode_squeezer_symplectic
    from ..nongaussian import SumOfGaussians
    from ..semiclassical import sfa_dipole_spectrum
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

    rng = np.random.default_rng(0)
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.5e14)
    rows = []

    # --- SFA: time vs number of grid points (fixed 6 cycles)
    pts = (50, 100, 200, 400) if quick else (60, 120, 240, 480)
    sizes = [int(6 * p) for p in pts]
    sfa_dipole_spectrum(E0, w, 0.5, n_cycles=6, pts_per_cycle=pts[0])        # one-off costs (kernel cache, imports) first
    times = [_time(lambda p=p: sfa_dipole_spectrum(E0, w, 0.5, n_cycles=6, pts_per_cycle=p), repeat=2) for p in pts]
    rows.append({"kernel": "sfa_dipole", "size": "time-grid points n_t", "sizes": sizes, "times": times,
                 "exponent": _fit_exponent(sizes, times), "exponent_asymptotic": _asymptotic_exponent(sizes, times), "expected": 2.0,
                 "bottleneck": "vectorized (t, t') double sum, O(n_t^2); a saddle-point (quantum-orbit) "
                               "evaluation would reduce it to O(n_t)"})

    # --- Gaussian core: N-mode log-negativity via symplectic eigenvalues
    Ns = (4, 8, 16, 32) if quick else (8, 16, 32, 64, 128)
    times = []
    for N in Ns:
        r = rng.uniform(0.2, 0.8, N // 2)
        st = bogoliubov_evolve(r, "twin_beam")
        cov = st.cov
        times.append(_time(lambda c=cov: symplectic_eigenvalues(c), repeat=3))
    rows.append({"kernel": "gaussian_core", "size": "modes N (2N x 2N covariance)", "sizes": list(Ns),
                 "times": times, "exponent": _fit_exponent(Ns, times), "exponent_asymptotic": _asymptotic_exponent(Ns, times), "expected": 3.0,
                 "bottleneck": "dense eigendecomposition of iΩΣ, O(N^3); fine up to ~10^3 modes"})

    # --- Bloch-Messiah
    times = []
    for N in Ns:
        S = two_mode_squeezer_symplectic(N, 0, 1, 0.7)
        times.append(_time(lambda S=S: bloch_messiah(S), repeat=2))
    rows.append({"kernel": "bloch_messiah", "size": "modes N", "sizes": list(Ns), "times": times,
                 "exponent": _fit_exponent(Ns, times), "exponent_asymptotic": _asymptotic_exponent(Ns, times), "expected": 3.0,
                 "bottleneck": "polar decomposition + eigh, O(N^3)"})

    # --- LCoG Wigner evaluation vs components
    Ks = (4, 16, 64) if quick else (4, 16, 64, 256)
    grid = np.linspace(-4, 4, 121)
    times = []
    for K in Ks:
        amps = 0.8 * (rng.normal(size=K // 2) + 1j * rng.normal(size=K // 2))
        st = SumOfGaussians.coherent_superposition(amps, np.ones(K // 2))
        times.append(_time(lambda s=st: s.wigner(grid, grid), repeat=2))
    comps = [int((K // 2) ** 2) for K in Ks]
    rows.append({"kernel": "lcog_wigner", "size": "components (|alpha_i><alpha_j| terms) on a 121x121 grid",
                 "sizes": comps, "times": times, "exponent": _fit_exponent(comps, times), "exponent_asymptotic": _asymptotic_exponent(comps, times), "expected": 1.0,
                 "bottleneck": "one Gaussian evaluation per component, O(K); components scale as the "
                               "square of the number of coherent amplitudes"})

    # --- ensemble nodes
    from ..drivers import BSVDriver
    from ..experiment import run_experiment
    from ..media import GasJet
    nodes = (4, 8, 16) if quick else (4, 8, 16, 32)
    run_experiment(BSVDriver(1), GasJet(0.5), E0, w, n_samples=nodes[0], n_cycles=6, pts_per_cycle=100)   # one-off costs first
    times = [_time(lambda n=n: run_experiment(BSVDriver(1), GasJet(0.5), E0, w, n_samples=n,
                                                n_cycles=6, pts_per_cycle=100), repeat=3) for n in nodes]
    rows.append({"kernel": "ensemble_nodes", "size": "ensemble nodes (6 cycles, 100 pts/cycle)",
                 "sizes": list(nodes), "times": times, "exponent": _fit_exponent(nodes, times), "exponent_asymptotic": _asymptotic_exponent(nodes, times), "expected": 1.0,
                 "bottleneck": "one SFA evaluation per node (plus one classical reference), O(n_nodes n_t^2)"})

    # --- Fock oracle
    if include_fock:
        try:
            import qutip as qt
            dims = (6, 8, 12) if quick else (6, 8, 12, 16)
            times = []
            for N in dims:
                a = qt.tensor(qt.destroy(N), qt.qeye(N))
                b = qt.tensor(qt.qeye(N), qt.destroy(N))
                times.append(_time(lambda a=a, b=b: (0.5 * (a.dag() * b.dag() - a * b)).expm()))
            rows.append({"kernel": "fock_oracle", "size": "Fock dimension N per mode (two modes)",
                         "sizes": list(dims), "times": times, "exponent": _fit_exponent(dims, times),
                         "exponent_asymptotic": _asymptotic_exponent(dims, times), "expected": 6.0,
                         "bottleneck": "dense N^2 x N^2 matrix exponential, O(N^6): the steepest kernel; "
                                       "used for validation at small N only"})
        except ImportError:
            pass
    if fmt == "rows":
        return rows

    def fmt_t(t):
        return f"{t*1e3:.1f} ms" if t < 1 else f"{t:.2f} s"
    if fmt == "text":
        lines = []
        for r in rows:
            lines.append(f"{r['kernel']:15s} {r['size']:45s} sizes {r['sizes']} times "
                         f"{[fmt_t(t) for t in r['times']]} exponent {r['exponent']:.2f} "
                         f"(asymptotic {r['exponent_asymptotic']:.2f}, expected {r['expected']:.0f})")
        return "\n".join(lines)
    if fmt == "latex":
        def esc(x):
            return (str(x).replace("_", "\\_").replace("^", "\\^{}").replace("<", "$<$").replace(">", "$>$")
                                 .replace("|", "$|$").replace("Ω", "$\\Omega$").replace("Σ", "$\\Sigma$"))
        return "\n".join(
            f"{esc(r['kernel'])} & {esc(r['size'])} & {', '.join(str(s) for s in r['sizes'])} & "
            f"{', '.join(fmt_t(t) for t in r['times'])} & {r['exponent']:.2f} / {r['exponent_asymptotic']:.2f} & {r['expected']:.0f} & {esc(r['bottleneck'])} \\\\"
            for r in rows)
    raise ValueError("fmt must be rows, text or latex")


def parallel_timing_table(n_samples: int = 8, n_jobs: int = 4) -> dict:
    """Serial versus parallel ensemble timing for three media of very
    different per-node cost (SFA gas, 1D TDSE, 1D SBE), with the CPU count
    of the machine: the process pool pays only when the per-node cost
    exceeds the ~2 s start-up and when cores are available."""
    import os
    import time as _time

    from ..drivers import BSVDriver
    from ..experiment import run_experiment
    from ..media import GasJet, SBEMedium, TDSEAtom1D, rice_mele_chain
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.0e14)
    media = (("SFA gas (GasJet)", GasJet(0.5), dict(n_cycles=6, pts_per_cycle=100)),
             ("1D TDSE (TDSEAtom1D)", TDSEAtom1D(x_max=150.0, n_x=1024, dt=0.1), dict(n_cycles=4, pts_per_cycle=80)),
             ("1D SBE (Rice-Mele, 60 k)", SBEMedium(rice_mele_chain(), n_k=60, T2=100.0, dt_max=0.2), dict(n_cycles=3, pts_per_cycle=60)))
    rows = []
    for name, med, kw in media:
        t = {}
        for nj in (1, n_jobs):
            t0 = _time.time()
            run_experiment(BSVDriver(1), med, E0, w, n_samples=n_samples, n_jobs=nj, **kw)
            t[nj] = _time.time() - t0
        rows.append({"medium": name, "serial_s": t[1], "parallel_s": t[n_jobs], "speedup": t[1] / max(t[n_jobs], 1e-9),
                     "per_node_s": t[1] / n_samples})
    return {"rows": rows, "cpu_count": os.cpu_count(), "n_jobs": n_jobs, "n_samples": n_samples}


# ------------------------------------------------------------------------------------- performance tracking
#: The baselines of the tracked kernels, measured for the release (relative to the checkout).
BASELINES = "docs/data/performance_baselines.json"
#: A kernel slower than its baseline by more than this factor, on the same machine, is a regression.
SLOWDOWN = 1.2


def _machine() -> dict:
    import os
    import platform
    try:
        import numba
        threads = int(numba.config.NUMBA_NUM_THREADS)
    except ImportError:
        threads = None
    return {"machine": platform.machine(), "processor": platform.processor() or platform.machine(),
            "system": platform.system(), "python": platform.python_version(), "cpus": os.cpu_count(),
            "numba_threads": threads}


def _best(fn, repeats: int) -> float:
    return _time(fn, repeat=max(1, int(repeats)))


def measure_kernels(quick: bool = False, repeats: int = 3) -> dict:
    """The tracked kernels, each timed best of ``repeats``: the SFA dipole of one shot (8 cycles); the 24-node BSV
    ensemble with the gas jet, its nodes one after the other and batched (one thread, and every thread numba has); the
    overhead of the ensemble layer (the ensemble against the time of its responses alone); the 8-node ensemble of the 1D
    TDSE atom, one after the other and batched; the first Moyal correction against the classical average it corrects
    (single-mode BSV, the SFA gas jet); the parallel map over SFA shots (serial and every core); the
    dense Gaussian core (64 modes); and, with matplotlib, three kernels of the visual layer: a setup of eight elements
    to compact SVG, the mechanism view ``three_step`` to SVG, and the explanation of the preset argon-bsv cold (its
    observable's cache cleared, so that it is computed). Returns ``{"machine", "kernels": {name: {"seconds", "what",
    ...}}}``."""
    import os

    from ..drivers import BSVDriver
    from ..experiment import run_experiment
    from ..gaussian_multimode import symplectic_eigenvalues
    from ..media import GasJet, TDSEAtom1D
    from ..parallel import map as pmap
    from ..semiclassical.sfa import sfa_dipole_response, sfa_dipole_response_batch
    from ..utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.5e14)
    ppc = 100 if quick else 160
    nodes = 8 if quick else 24
    k: dict = {}
    sfa_dipole_response(E0, w, 0.5, n_cycles=2, pts_per_cycle=40, depletion=True)            # compile
    sfa_dipole_response_batch([E0, 0.9 * E0], w, 0.5, n_cycles=2, pts_per_cycle=40, depletion=True)
    k["sfa_shot"] = {"seconds": _best(lambda: sfa_dipole_response(E0, w, 0.5, n_cycles=8, pts_per_cycle=ppc, depletion=True),
                                      repeats), "what": f"one SFA shot with depletion, 8 cycles, {ppc} points per cycle"}
    amps = list(E0 * np.linspace(0.6, 1.4, nodes))
    k["sfa_ensemble_loop"] = {"seconds": _best(lambda: [sfa_dipole_response(a, w, 0.5, n_cycles=8, pts_per_cycle=ppc,
                                                                            depletion=True) for a in amps], repeats),
                              "what": f"{nodes} SFA shots one after the other"}
    threads = _machine()["numba_threads"] or 1
    try:
        import numba
        numba.set_num_threads(1)
        one = _best(lambda: sfa_dipole_response_batch(amps, w, 0.5, n_cycles=8, pts_per_cycle=ppc, depletion=True), repeats)
        numba.set_num_threads(threads)
        many = _best(lambda: sfa_dipole_response_batch(amps, w, 0.5, n_cycles=8, pts_per_cycle=ppc, depletion=True), repeats)
    except ImportError:
        one = many = float("nan")
    k["sfa_ensemble_batch_1"] = {"seconds": one, "what": f"{nodes} SFA shots batched, one thread"}
    k["sfa_ensemble_batch"] = {"seconds": many, "what": f"{nodes} SFA shots batched, {threads} threads", "threads": threads}
    g = GasJet(0.5)
    # the ensemble computes its node responses and the coherent reference at the mean field: its overhead is its time
    # beyond those responses batched. The two are timed in alternation, and the overhead is the median of the paired
    # ratios: a difference of a few per cent between two runs of about a second each is below the drift of separate
    # best-of timings on a shared machine.
    ens_kw = dict(n_samples=nodes, mode="intensity", n_cycles=8, pts_per_cycle=ppc)
    own = [float(a) for a in run_experiment(BSVDriver(1), g, E0, w, **ens_kw)["amplitude_nodes"]] + [float(E0)]   # its responses
    pairs = []
    for _ in range(max(9, 3 * repeats)):
        try:
            t0 = time.perf_counter()
            sfa_dipole_response_batch(own, w, 0.5, n_cycles=8, pts_per_cycle=ppc, depletion=True)
            t_ref = time.perf_counter() - t0
        except ImportError:
            t_ref = float("nan")
        t0 = time.perf_counter()
        run_experiment(BSVDriver(1), g, E0, w, **ens_kw)
        pairs.append((t_ref, time.perf_counter() - t0))
    ref, ens = min(p[0] for p in pairs), min(p[1] for p in pairs)
    k["sfa_ensemble_batch_reference"] = {"seconds": ref, "what": f"the {nodes} nodes of that ensemble and its mean-field shot, batched, "
                                                                f"{threads} threads", "threads": threads}
    k["ensemble_layer"] = {"seconds": ens, "what": f"the {nodes}-node BSV ensemble of the gas jet (run_experiment), "
                                                   f"batched, {threads} threads",
                           "overhead": float(np.median([e / r for r, e in pairs])) - 1.0 if ref == ref and ref > 0 else None,
                           "overhead_over_the_nodes": ens / many - 1.0 if many == many and many > 0 else None,
                           "pairs": len(pairs)}
    # the first Moyal correction: the Laplacian stencil at the samples of the classical (Wigner) average, which it
    # reuses, against that average; one level on every sample and two on 1/8 of them
    from ..qo_core.adapters import MediumResponse, amplitude_functional
    from ..theory.expansion import DerivativeSpec, mode_laplacian
    n_m, cyc = (32, 4.0) if quick else (64, 8.0)            # the configuration of docs/normal_order_correction_cost.py (not quick)
    st = BSVDriver(1).phase_space(E0, w, n_cycles=cyc, nbar=1e12)
    F = amplitude_functional(MediumResponse(g, w, n_cycles=cyc, pts_per_cycle=ppc, orders=list(range(11, 22, 2))), st.field_map,
                             "harmonic_intensities")
    pts = st.sample("W", n_m, np.random.default_rng(0))
    spec = DerivativeSpec(richardson_fraction=0.125)
    h, sub = spec.steps(pts, float(np.sqrt(np.sum(st.nbar) + 0.5))), spec.richardson_subset(n_m)
    f0 = F(pts)
    cl = _best(lambda: F(pts), min(repeats, 2))
    corr = _best(lambda: mode_laplacian(F, pts, h, spec.levels, f0=f0, subset=sub), min(repeats, 2))
    k["moyal_classical"] = {"seconds": cl, "what": f"the Wigner average of the H11-H21 intensities of the SFA gas jet over {n_m} "
                                                  f"samples of single-mode BSV ({cyc:g} cycles)"}
    k["moyal_first_correction"] = {"seconds": corr, "what": "its first Moyal correction: the Laplacian at the same samples, one "
                                                            "Richardson level and two on 1/8 of them",
                                   "ratio": round(corr / cl, 3), "target": 5.0,
                                   "evaluations_per_sample": 4 * (1 + (0 if sub is None else sub.size) / n_m)}
    atom = TDSEAtom1D(x_max=100.0, n_x=512, dt=0.1)
    tamps = list(E0 * np.linspace(0.6, 1.4, 4 if quick else 8))
    k["tdse1d_ensemble_loop"] = {"seconds": _best(lambda: [atom.response(a, w, n_cycles=2, pts_per_cycle=60) for a in tamps],
                                                  repeats), "what": f"{len(tamps)} shots of the 1D TDSE atom (512 points) one "
                                                                    "after the other"}
    k["tdse1d_ensemble_batch"] = {"seconds": _best(lambda: atom.response_batch(tamps, w, n_cycles=2, pts_per_cycle=60),
                                                   repeats), "what": f"{len(tamps)} shots of the 1D TDSE atom batched"}
    cores = os.cpu_count() or 1
    shots = [(a, w) for a in amps[:max(2, cores * 2)]]
    k["pmap_serial"] = {"seconds": _best(lambda: pmap(_sfa_shot, shots, jobs=1), 1), "what": f"{len(shots)} SFA shots, "
                                                                                             "parallel.map serial"}
    procs = min(cores, len(shots))                       # parallel.map starts no more workers than items
    k["pmap_processes"] = {"seconds": _best(lambda: pmap(_sfa_shot, shots, jobs=cores, backend="processes"), 1),
                           "what": f"{len(shots)} SFA shots, parallel.map on {procs} processes", "jobs": procs}
    r = np.random.default_rng(0)
    from ..bsv_source import bogoliubov_evolve
    cov = bogoliubov_evolve(r.uniform(0.2, 0.8, 32), "twin_beam").cov
    k["gaussian_core"] = {"seconds": _best(lambda: symplectic_eigenvalues(cov), max(repeats, 5)),
                          "what": "symplectic eigenvalues of a 64-mode Gaussian state"}
    k.update(_viz_kernels(repeats))
    for v in k.values():
        v["seconds"] = round(float(v["seconds"]), 5)
    return {"machine": _machine(), "quick": bool(quick), "repeats": int(repeats), "kernels": k}


def _viz_kernels(repeats: int) -> dict:
    """The three kernels of the visual layer, the times the gallery's quality report records but does not gate: a setup
    of eight elements drawn to compact SVG, the mechanism view ``three_step`` at its defaults to SVG, and the
    explanation of the preset argon-bsv cold, its observable computed with the scenario's own model (the cache cleared
    before each run). Without matplotlib, none."""
    try:
        import matplotlib
    except ImportError:
        return {}
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .. import viz
    from ..drivers import BSVDriver
    from ..measure import Spectrometer
    from ..media import GasJet
    from ..scenario import Scenario
    from ..viz.explain import clear_cache
    setup = viz.setup(BSVDriver(n_modes=2), viz.optics.half_wave_plate(angle=22.5), viz.optics.focus(f_mm=500),
                      GasJet(Ip=0.579), viz.optics.iris(), viz.optics.filter("Al", blocks=("driver",)),
                      viz.optics.grating(), Spectrometer(resolution_sigma=0.2))

    def setup_svg() -> None:
        viz.to_svg(setup.scene(), compact=True)
        plt.close("all")

    def mechanism_svg() -> None:
        viz.to_svg(viz.mechanism_scene(None, "three_step"), compact=True)
        plt.close("all")

    def explain_cold() -> None:
        clear_cache()
        viz.explain(Scenario.preset("argon-bsv"))
        plt.close("all")

    setup_svg()
    mechanism_svg()                                          # the first draws pay for matplotlib's imports and fonts
    return {"viz_setup_svg": {"seconds": _best(setup_svg, max(repeats, 5)),
                              "what": "a setup of eight elements (viz.setup) drawn to compact SVG"},
            "viz_mechanism_svg": {"seconds": _best(mechanism_svg, max(repeats, 3)),
                                  "what": "the mechanism view three_step at its defaults drawn to SVG"},
            "viz_explain_cold": {"seconds": _best(explain_cold, min(repeats, 2)),
                                 "what": "viz.explain of the preset argon-bsv, its observable computed (cold)"}}


def _sfa_shot(job):
    from ..semiclassical.sfa import sfa_dipole_response
    a, w = job
    return float(sfa_dipole_response(a, w, 0.5, n_cycles=8, pts_per_cycle=120, depletion=True)["ionization_fraction"])


def compare_to_baseline(current: dict, baseline: dict, slowdown: float = SLOWDOWN) -> dict:
    """Every tracked kernel against its baseline: the ratio of the times, and the regressions (slower by more than
    ``slowdown``).  Measurements on another machine (processor, cores, threads) or of another size (``quick``) are
    not compared."""
    keys = ("processor", "cpus", "numba_threads")
    same = all(current["machine"].get(k) == baseline["machine"].get(k) for k in keys) and current.get("quick") == baseline.get("quick")
    rows, regressions = {}, []
    for name, b in baseline["kernels"].items():
        c = current["kernels"].get(name)
        if c is None or not (b["seconds"] > 0 and c["seconds"] > 0):
            continue
        ratio = c["seconds"] / b["seconds"]
        rows[name] = {"baseline": b["seconds"], "now": c["seconds"], "ratio": round(ratio, 3)}
        if same and ratio > slowdown:
            regressions.append(name)
    return {"comparable": same, "kernels": rows, "regressions": regressions, "slowdown": slowdown}


def performance_section(measurement: dict) -> str:
    """The measured section of ``docs/performance.md``: the tracked kernels, their times on the machine of the
    release, and the speed-ups they show."""
    m, k = measurement["machine"], measurement["kernels"]

    def sec(x):
        return f"{x * 1e3:.1f} ms" if x < 1 else f"{x:.2f} s"
    lines = [f"Measured for the release on {m['cpus']} cores ({m['processor']}, {m['system']}, Python {m['python']}, "
             f"{m['numba_threads']} numba threads), best of {measurement['repeats']} (`ultrafastq perf run`; the baselines "
             f"are `{BASELINES}`, and a kernel more than {round((SLOWDOWN - 1) * 100)} % slower on the same machine is a "
             "regression).", "", "| Kernel | What | Time |", "|---|---|---|"]
    lines += [f"| `{n}` | {v['what']} | {sec(v['seconds'])} |" for n, v in k.items()]
    sp = []
    if k.get("sfa_ensemble_batch", {}).get("seconds"):
        sp.append(f"the batched SFA ensemble is {k['sfa_ensemble_loop']['seconds'] / k['sfa_ensemble_batch']['seconds']:.2f} "
                  f"times faster than its shots one after the other ({k['sfa_ensemble_batch'].get('threads')} threads; "
                  f"{k['sfa_ensemble_loop']['seconds'] / k['sfa_ensemble_batch_1']['seconds']:.2f} on one)")
    if k.get("ensemble_layer", {}).get("overhead") is not None:
        sp.append(f"the ensemble layer adds {100 * k['ensemble_layer']['overhead']:.1f} % to the time of its responses")
    sp.append(f"the batched 1D TDSE ensemble is {k['tdse1d_ensemble_loop']['seconds'] / k['tdse1d_ensemble_batch']['seconds']:.2f} "
              "times faster than its shots one after the other")
    if k.get("moyal_first_correction", {}).get("ratio") is not None:
        mc = k["moyal_first_correction"]
        sp.append(f"the first Moyal correction costs {mc['ratio']:.2f} times the classical average it corrects "
                  f"({mc['evaluations_per_sample']:g} responses per sample; target {mc['target']:g})")
    serial, procs = k["pmap_serial"]["seconds"], k["pmap_processes"]["seconds"]
    if serial >= procs:
        sp.append(f"`parallel.map` on {k['pmap_processes'].get('jobs')} processes is {serial / procs:.2f} times faster than "
                  "serial")
    else:                                                    # the items are shorter than the start of the workers
        sp.append(f"`parallel.map` on {k['pmap_processes'].get('jobs')} processes takes {sec(procs)} for items that take "
                  f"{sec(serial)} serially: starting the workers costs more than such short items, so processes pay for "
                  "items of seconds or more, and the threads of the batched kernels serve the short ones")
    lines += ["", "Speed-ups: " + "; ".join(sp) + "."]
    return "\n".join(lines) + "\n"



# ---------------------------------------------------------------------------------------------- engine harness
def _peak_mb(fn) -> tuple:
    """Run ``fn`` under tracemalloc: its result and the peak of the Python-allocated memory (MB)."""
    import tracemalloc
    tracemalloc.start()
    try:
        out = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return out, peak / 2**20


def _engine_cases(quick: bool, include_jax: bool = False) -> dict:
    """Per engine: the sizes and a factory size -> step, whose call is one time step (or one solve); with
    ``include_jax`` also the two engines that run on JAX's default device (the GPU of the cluster's CUDA image)."""
    from ..atto_interferometry.fano import FanoHelium, FanoResonance, dressed_kernel_fano
    from ..atto_interferometry.transient_absorption import HeliumModel
    from ..media.tdse1d import TDSEAtom1D
    from ..numerics.propagators import lanczos_expm
    from ..sources.atomic import dipole_kernel
    from ..tdse3d.continuum import scattering_state
    from ..tdse3d.fedvr import FEDVRGrid, graded_elements
    from ..tdse3d.potentials import TongLin
    w, E0 = 0.057, float(np.sqrt(1e14 / 3.50944758e16))

    def tdse1d(n, scheme):
        at = TDSEAtom1D(x_max=0.1953125 * n / 2, n_x=n, dt=0.05)
        t = np.linspace(0.0, 2 * np.pi / w / 20, 3)                    # two field intervals of 0.27 a.u.
        f = E0 * np.cos(w * t)
        if scheme == "split":
            return lambda: at.propagate(f, t, record_flux=False)
        return lambda: at.propagate_magnus(f, t, scheme, krylov_tol=1e-10, dt=0.27)

    def continuum(n):
        g = FEDVRGrid(graded_elements(float(n), h_outer=1.0), 10)
        return lambda: scattering_state(TongLin("Ar"), 1.0, 2, grid=g)

    def kernel(n):
        at = TDSEAtom1D(x_max=50.0, n_x=256, dt=0.05, mask_fraction=0.0)
        t = np.linspace(0.0, 0.05 * n, n + 1)
        return lambda: dipole_kernel(at, np.zeros_like(t), t, dt=0.05, stride=1)

    def fano(n):
        base = HeliumModel.build(n_max=n, l_max=2)
        m = FanoHelium.build(base, continuum=False, background=False,
                             resonances=[FanoResonance("sp2+", 60.15 / 27.211386245988, 0.036 / 27.211386245988, -2.77)])
        return lambda: dressed_kernel_fano(m, np.array([15.0]) * 0.057, np.array([0.0]), np.array([0.8]), omega_ir=0.057,
                                           xuv_fwhm=100.0, ir_fwhm=100.0, dt=1.0)

    def lanczos(n):
        rng = np.random.default_rng(0)
        d = rng.standard_normal(n)
        e = rng.standard_normal(n - 1)
        v = rng.standard_normal(n) + 0j

        def mv(x):
            out = d * x
            out[:-1] += e * x[1:]
            out[1:] += e * x[:-1]
            return out
        return lambda: lanczos_expm(mv, v, 1.0, tol=1e-10)
    big = not quick
    cases = {
        "tdse1d_split_step": ([256, 512, 1024, 2048] + ([4096] if big else []), lambda n: tdse1d(n, "split"),
                              "the 1D TDSE, split operator, two field intervals (11 sub-steps of 0.05 a.u.) against the grid points"),
        "tdse1d_cfm4_step": ([256, 512, 1024] + ([2048] if big else []), lambda n: tdse1d(n, "cfm4"),
                             "the 1D TDSE, CFM4 with Lanczos exponentials, two steps of 0.27 a.u. against the grid points"),
        "continuum_solve": ([60, 120, 240] + ([480] if big else []), continuum,
                            "one scattering state (banded solve and Coulomb matching) against the radius of the grid (a.u.)"),
        "kernel_source": ([50, 100, 200] + ([400] if big else []), kernel,
                          "the connected dipole kernel of the 1D atom (256 points) against the number of source times"),
        "fano_kernel": ([3, 5, 7], fano, "the transient-absorption kernel with a resonance, 1 tooth, 1 delay, against n_max"),
        "lanczos_expm": ([1000, 10000, 100000] + ([1000000] if big else []), lanczos,
                         "one Krylov exponential (tolerance 1e-10) of a random tridiagonal matrix against its dimension"),
    }
    if include_jax:
        cases.update(_jax_engine_cases(big))
    return cases


def _jax_engine_cases(big: bool) -> dict:
    """The engines of the harness that run on JAX (double precision, JAX's default device): the fixed-size Krylov
    exponential compiled with ``jax.jit``, and the batched 3D TDSE (``tdse3d.batch.run_batch_jax``) of one
    driver cycle against the number of pulses in the batch.  Each step waits for the device (``block_until_ready``)."""
    import jax
    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call, unused-ignore]  # untyped in JAX itself
    import jax.numpy as jnp

    from ..numerics.propagators import lanczos_expm_fixed
    from ..tdse3d.batch import run_batch_jax
    from ..tdse3d.pulses import LibraryPulse
    from ..tdse3d.solver import TDSE3D

    def krylov(n):
        rng = np.random.default_rng(0)
        d, e = jnp.asarray(rng.standard_normal(n)), jnp.asarray(rng.standard_normal(n - 1))
        v = jnp.asarray(rng.standard_normal(n) + 0j)

        def mv(x):
            return (d * x).at[:-1].add(e * x[1:]).at[1:].add(e * x[:-1])
        f = jax.jit(lambda x: lanczos_expm_fixed(mv, x, 1.0, 20, xp=jnp))
        return lambda: f(v).block_until_ready()

    solver = TDSE3D(l_max=8, dr=0.2, r_abs=30.0, width=15.0, n_bound=3, l_bound=2)

    def batch(n):
        pulses = [LibraryPulse(0.03 + 0.06 * k / max(n - 1, 1), 0.114, 1) for k in range(n)]
        return lambda: run_batch_jax(solver, pulses, dt=0.05, pts_per_cycle=40)
    return {
        "krylov_fixed_jax": ([1000, 10000, 100000] + ([1000000] if big else []), krylov,
                             "one fixed-size Krylov exponential (m = 20) under jax.jit against the dimension"),
        "tdse3d_batch_jax": ([1, 4, 16] + ([64] if big else []), batch,
                             "the batched 3D TDSE on JAX (l_max 8, 30 a.u.), one cycle at 0.114 a.u., against the pulses in the batch"),
    }


def engine_harness(quick: bool = False, repeats: int = 2, engines: Optional[list] = None,
                   include_jax: Optional[bool] = None) -> dict:
    """The engine harness: for every engine, the time of one step (best of ``repeats``) and the peak of the
    Python-allocated memory against the problem size, with the fitted exponent of the time. The NumPy engines run on the
    CPU; the JAX engines (``include_jax``, by default when JAX is installed) on JAX's default device, named in
    ``jax_device``: the CPU here, the GPU on the cluster's CUDA image, where the same call gives the GPU timings. Here
    it gives the CPU baseline (``docs/engine_numbers_sfa.py harness`` -> ``docs/data/engine_harness_cpu.json``)."""
    from ..numerics import current_backend
    from ..tdse3d.batch import JAX_AVAILABLE
    use_jax = JAX_AVAILABLE if include_jax is None else bool(include_jax)
    cases = _engine_cases(quick, include_jax=use_jax)
    names = list(cases) if engines is None else [e for e in engines if e in cases]
    out = {}
    for name in names:
        sizes, factory, what = cases[name]
        secs, mem = [], []
        for n in sizes:
            step = factory(n)
            step()                                                         # compile and warm caches
            _, peak = _peak_mb(step)
            secs.append(_best(step, repeats))
            mem.append(round(float(peak), 3))
        out[name] = {"sizes": list(map(int, sizes)), "seconds": [round(float(s), 6) for s in secs], "peak_mb": mem,
                     "exponent": round(_fit_exponent(sizes, secs), 3), "asymptotic_exponent": round(_asymptotic_exponent(sizes, secs), 3),
                     "what": what}
    res = {"machine": _machine(), "backend": str(current_backend()), "quick": bool(quick), "repeats": int(repeats), "engines": out}
    if use_jax:
        import jax
        dev = jax.devices()[0]
        res["jax_device"] = {"platform": str(dev.platform), "kind": str(getattr(dev, "device_kind", "")), "jax": str(jax.__version__)}
    return res
