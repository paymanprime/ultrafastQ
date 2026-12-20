# SPDX-License-Identifier: MIT
"""The sources protocol: what an emission source exports, a check of the protocol on any source, the route to the
harmonic state chosen from a source's capability, and the agreement of the routes where their domains overlap.

**Exports.**  An emission source (:class:`ultrafastq.correlations.EmissionSource`) carries its harmonic modes, its
coupling g, the order n of its cumulant ladder, ``cumulants(order)`` (contractions of its connected correlation
functions with mode functions) and ``capability()``.  :func:`kernel_export` returns, for every source, its mean dipole
<d(t)>, its connected two-time kernel K(t, t') = <d(t) d(t')> - <d(t)><d(t')> on its source times and, at order 3, its
three-point providers.  A :class:`~ultrafastq.sources.KernelSource` holds them as attributes.  A source that holds only
its contractions (the Lindblad regression source, a collective source) is read through them: with the mode functions
E_kj = delta_kj / w_j (w the trapezoid weights of the contraction grid) the first contraction is -i g <d(t_k)>, the
normal second contraction g^2 K(t_k, t_j) and the pair contraction -g^2 times the time-ordered kernel, exact up to the
rounding of (1/w) w.

**Checks** (:func:`check_source`; tolerances relative to the natural scale s = max_t <d(t)^2>, the equal-time second
moment that bounds every entry of K):

* ``interface``: the runtime protocol, and ``capability()`` returns a :class:`~ultrafastq.capability.Capability`;
* ``modes_and_coupling``: a non-empty tuple of distinct modes with finite positive centres on the carrier the capability
  requires, and a finite positive coupling;
* ``declared_order``: the order n is 2 or more (the source exports a connected kernel), the capability declares
  ``source:n``, no higher ``source:``/``cumulants:`` entry, and the representation the order reaches (``state:G`` at 2,
  ``state:L`` at 3);
* ``ladder``: ``cumulants(k)`` for k = 1..n returns the cumulants of order n with the source's modes and coupling, the
  same moments at every k (the ladder is nested), and order n + 1 is refused; an order-2 source declares no third
  cumulant and refuses ``third()``;
* ``time_grid``: finite and increasing, the source's own ``t`` when it has one, and every mode below the Nyquist
  frequency pi / max(dt) of the contraction grid;
* ``mean``: the exported mean is finite and real within 1e-12 s^(1/2) (the expectation of a Hermitian operator);
* ``kernel_export``: the exported mean and kernel are the ones the contractions use (on up to 24 source times), and the
  pair contraction is the time-ordered kernel, within 1e-12 s;
* ``kernel_hermitian`` within 1e-12 s, and ``kernel_positive_semidefinite``: smallest eigenvalue at least -1e-9 times the
  larger of the largest eigenvalue and s (the criterion of record engines_source);
* ``gaussian_state_physical``: the Gaussian state of the modes is physical to the order of the truncation, its smallest
  symplectic eigenvalue at least 1/2 - ||M||^2 - 1e-12 (the second order drops terms of order |M|^2; a kernel of low
  rank, such as that of the two-site Hubbard ring, leaves N singular and a violation of that order, scaling as g^4);
* ``in_declared_regime``: the quantities of the capability's regime that a source determines (``n_emitted``, the largest
  connected photon number N_qq, as :func:`ultrafastq.router.solve` reads it) lie inside it;
* ``contraction_homogeneity``: the k-th contraction is homogeneous of degree k in the mode functions (N and kappa_21
  sesquilinear) within 1e-12 of its l1 scale (g sum_k w_k)^k s^(k/2);
* ``third_order`` (order 3): kappa_3 and kappa_21 finite for every mode, ``state:L`` declared only with the mixed
  provider (the Edgeworth rung needs kappa_21), and the cube and mixed providers agree at equal times,
  <T d_k d_k d_k> = <d_k d_k d_k>, within 1e-12 s^(3/2); ``three_point_off_diagonal`` (informational) records whether
  the cube provider is the symmetric trilinear form off the diagonal (the ladder contracts it on (p, p, p) only);
* ``exact_joint``: ``exact_joint`` and ``state:H`` are declared together and exactly when ``exact_joint()`` returns a
  state; that state is normalized within 1e-10, its field moments are finite and its top Fock level holds at most 1e-6.

**Route chooser** (:func:`route_recommendation_for_source`).  The flags of
:func:`ultrafastq.qhhg.hierarchy.route_recommendation` follow from the source: ``mean_field`` (the exported mean dipole
is non-zero, above 1e-8 s^(1/2)), ``correlated_medium`` (the capability provides ``source:2`` and the connected kernel
is non-zero, above 1e-12 s), the exact joint route (capability ``exact_joint``, or an exact engine the caller names for
the same problem) and the third order (capability ``cumulants:3``).  The capability then decides which routes the
source can serve:

=====================  ===============================================================================================
route                  served by the source when
=====================  ===============================================================================================
ensemble               the coherent emission of the mean dipole (one member for a classical driver); for the traced
                       spectrum and the harmonic statistics only while the connected kernel carries at most 1 % of every
                       mode's photons (the tolerance of cell atomic-source-qed-fock)
gaussian_expansion     never: it expands in the driver's quantum fluctuations through the medium's response derivatives
linearized             (qhhg.fluctuation_operator), which a source at a fixed classical driver does not carry
current_correlation    ``source:2`` (the kernel; a vanishing kernel gives the coherent limit exactly); for the harmonic
                       statistics only with ``cumulants:3`` and a Gaussianity deficit |kappa_3| / |kappa_2|^(3/2) of at
                       most 1e-2 in every mode (:func:`ultrafastq.correlations.anti_bunching_condition`)
fock_exact,            ``exact_joint`` (``state:H``), with route_recommendation's truncation test on the emitted photon
conditioning           number
=====================  ===============================================================================================

The recommendation is the first route of route_recommendation's preference order that the source serves (the harmonic
statistics take ``current_correlation`` after ``fock_exact``).  :func:`route_table_for_source` reads the source once for
every observable.

**Route agreement.**  :func:`atomic_route_agreement` computes the photon numbers and coherent amplitudes of two harmonic
modes of the 1D model atom (the setting of cell atomic-source-qed-fock: neon soft Coulomb well, 400 nm, 1e14 W/cm^2, two cycles, cavity length
1e10 a.u.) by the kernel route (the source's cumulants), the classical route of a coherent driver (one member: the
coherent emission of the dipole of the library's 1D TDSE solver, :meth:`ultrafastq.media.tdse1d.TDSEAtom1D.propagate`)
and the exact two-mode QED route (``qed-fock``: :class:`ultrafastq.qedhhg.HarmonicModeQED`).  The tolerances are stated
in :data:`ATOMIC_TOLERANCES` before the computation: the coherent parts of the kernel and classical routes are the same
expression of the same dipole, so they agree to round-off when both propagate with the same split step (the kernel at
second order); the kernel route at Yoshida's fourth order (the QED engine's integrator) meets the exact photon numbers
and amplitudes within the 1 % of cell atomic-source-qed-fock.  :func:`two_level_route_agreement` compares the two-level emitter's kernel route (order
3) with its exact joint route (:class:`ultrafastq.hybrid.TwoLevelEmitterSource`) and its Lindblad regression route
without dissipation (:data:`TWO_LEVEL_TOLERANCES`).

``tests/test_sources_protocol.py`` checks every registered source, the refusals of sources that break the protocol, the
chooser against route_recommendation and the capability, and both agreements.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..capability import Capability, UnsupportedCapability

__all__ = ["ATOMIC_TOLERANCES", "EXAMPLES", "TOL_IDENTITY", "TOL_PSD", "TWO_LEVEL_TOLERANCES", "atomic_route_agreement",
           "check_source", "example_source", "kernel_export", "protocol_report", "route_recommendation_for_source",
           "route_table_for_source", "two_level_route_agreement"]

#: Round-off tolerance of the identities of the protocol, relative to the natural scale of the compared quantity.
TOL_IDENTITY = 1e-12
#: Smallest eigenvalue of a kernel over the larger of its largest eigenvalue and max_t <d(t)^2> (record engines_source).
TOL_PSD = 1e-9

#: Tolerances of :func:`atomic_route_agreement`, stated before the computation. ``coherent_kernel_vs_classical`` is
#: relative to the l1 scale X_q = c_q sum_k w_k f_k |d(t_k)| of the first contraction (round-off of one expression of
#: one dipole computed by two codes with the same split step); the others are relative and are cell
#: atomic-source-qed-fock's 1 %.
ATOMIC_TOLERANCES = {"coherent_kernel_vs_classical": 1e-12, "photons_kernel_vs_exact": 0.01,
                     "coherent_kernel_vs_exact": 0.01, "coherent_classical_vs_exact": 0.01}

#: Tolerances of :func:`two_level_route_agreement`, stated before the computation: the second-order moments and the photon
#: number within the 1 % of cell atomic-source-qed-fock, the third cumulants within 5e-3 (the tolerance of the mixed cumulant against the exact joint
#: state, tests/test_mixed_cumulants_lowrank_backend.py), the squeezing coefficient within 5 % (correlations.validity_scan), and the
#: regression route without dissipation equal to the kernel route to round-off (relative 1e-12).
TWO_LEVEL_TOLERANCES = {"moments_kernel_vs_exact": 0.01, "third_kernel_vs_exact": 5e-3,
                        "squeezing_kernel_vs_exact": 0.05, "regression_vs_kernel": 1e-12}

_TINY = 1e-300
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
_SM = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)          # |e> = (1, 0) -> |g> = (0, 1)


# ------------------------------------------------------------------------------------------------ helpers
def _entry(passed: bool, value: Optional[float], criterion: str, detail: str = "", required: bool = True) -> dict:
    """One check: its verdict, its value (None when not computed or not finite), the criterion and the values."""
    v = None if value is None or not np.isfinite(float(value)) else float(value)
    return {"passed": bool(passed), "value": v, "criterion": criterion, "detail": detail, "required": bool(required)}


def _declared(cap: Capability, prefix: str) -> list:
    out = []
    for p in cap.provides:
        head, _, tail = str(p).partition(":")
        if head == prefix and tail.isdigit():
            out.append(int(tail))
    return sorted(out)


def _probe(n: int, k: int) -> np.ndarray:
    """Up to k indices spread evenly over 0..n-1, the ends included."""
    return np.unique(np.round(np.linspace(0, n - 1, min(int(k), n))).astype(int))


def _scale(mean: np.ndarray, kernel: Optional[np.ndarray]) -> float:
    """s = max_t <d(t)^2> = max_t [K(t, t) + |<d(t)>|^2], the scale of every entry of the kernel."""
    m2 = np.abs(np.asarray(mean)) ** 2
    if kernel is not None:
        m2 = m2 + np.abs(np.real(np.diag(np.asarray(kernel))))
    return float(max(np.max(m2) if m2.size else 0.0, _TINY))


def _complex_list(z: Any) -> list:
    return [[float(np.real(x)), float(np.imag(x))] for x in np.atleast_1d(np.asarray(z, complex))]


# ------------------------------------------------------------------------------------------------ exports
def kernel_export(source: Any, *, times: Optional[Sequence[int]] = None, via: str = "auto",
                  cumulants: Any = None) -> dict:
    """The mean dipole, the connected two-time kernel and the three-point providers a source exports (module docstring).

    ``via``: ``"attributes"`` (``t``, ``d_mean``, ``kernel`` of a :class:`~ultrafastq.sources.KernelSource`),
    ``"contractions"`` (read through the contractions with the mode functions delta_kj / w_j) or ``"auto"`` (the
    attributes when the source has them).  ``times``: indices of the source times to export (default all).
    ``cumulants``: the source's cumulants of order 2 or more when already computed (a regression source recomputes its
    kernel at every call).  Returns ``t``, ``mean``, ``kernel`` (None below order 2), ``time_ordered`` (the kernel the
    pair contraction uses; through the contractions only), ``indices``, ``how``, ``order``, ``coupling``,
    ``three_point`` and ``three_point_mixed`` (the providers, None when absent)."""
    order = int(source.order)
    attrs = all(hasattr(source, a) for a in ("t", "d_mean", "kernel"))
    if via not in ("auto", "attributes", "contractions"):
        raise ValueError("via must be 'auto', 'attributes' or 'contractions'")
    if via == "attributes" and not attrs:
        raise UnsupportedCapability(f"{type(source).__name__} holds no t, d_mean and kernel attributes")
    out: dict = {"order": order, "coupling": float(source.coupling), "three_point": getattr(source, "three_point", None),
                 "three_point_mixed": getattr(source, "three_point_mixed", None)}
    if attrs and via != "contractions":
        t = np.asarray(source.t, float)
        idx = np.arange(t.size) if times is None else np.asarray(times, int)
        K = np.asarray(source.kernel, complex)
        out.update({"t": t[idx], "mean": np.asarray(source.d_mean, complex)[idx], "kernel": K[np.ix_(idx, idx)],
                    "time_ordered": None, "indices": idx, "how": "attributes"})
        return out
    from ..numerics import quadrature
    cum = cumulants if cumulants is not None else source.cumulants(2 if order >= 2 else 1)
    t = np.asarray(cum.grid, float)
    idx = np.arange(t.size) if times is None else np.asarray(times, int)
    w = quadrature.weights(t)
    E = np.zeros((idx.size, t.size), complex)
    E[np.arange(idx.size), idx] = 1.0 / w[idx]
    g = float(cum.coupling)
    mean = 1j * np.asarray(cum.contract(1, E), complex) / g
    K = KT = None
    if order >= 2:
        N, M = cum.contract(2, E)
        K = np.asarray(N, complex) / g**2
        KT = -np.asarray(M, complex) / g**2
    out.update({"t": t[idx], "mean": mean, "kernel": K, "time_ordered": KT, "indices": idx, "how": "contractions"})
    return out


# ------------------------------------------------------------------------------------------------ the check
def check_source(source: Any, *, tol: float = TOL_IDENTITY, psd_tol: float = TOL_PSD, run_exact_joint: bool = True,
                 n_probe: int = 24) -> dict:
    """Check the sources protocol on ``source`` (module docstring, "Checks").

    ``tol`` is the round-off tolerance of the identities (relative to their natural scale), ``psd_tol`` that of the
    smallest eigenvalue of the kernel; ``run_exact_joint`` runs the exact joint route when the capability declares it;
    ``n_probe`` source times enter the export and equal-time checks.  Returns ``passed`` (every required check),
    ``failed`` (their names), ``checks`` (name -> passed, value, criterion, detail, required), ``engine``, ``name``,
    ``order``, ``n_modes``, ``n_times`` and ``export`` (``"attributes"`` or ``"contractions"``)."""
    from ..correlations import Cumulants, is_emission_source, reachable_representation
    from ..modes import Mode
    checks: dict = {}
    cap, err = None, ""
    try:
        cap = source.capability()
    except Exception as exc:  # noqa: BLE001 - the failure is the check's finding
        err = f"capability() raised {type(exc).__name__}: {exc}"
    ok = bool(is_emission_source(source)) and isinstance(cap, Capability)
    checks["interface"] = _entry(ok, float(ok), "the source satisfies correlations.EmissionSource (modes, order, coupling, "
                                 "cumulants(order), capability()) and capability() returns a capability.Capability",
                                 err or f"capability {getattr(cap, 'engine', None)!r}")
    base = {"engine": getattr(cap, "engine", None), "name": getattr(source, "name", type(source).__name__)}
    if not ok:
        return {**base, "passed": False, "failed": ["interface"], "checks": checks, "order": None, "n_modes": None,
                "n_times": None, "export": None}
    order = int(source.order)
    provides = set(cap.provides)
    # ---- modes and coupling
    modes = tuple(source.modes)
    centers = np.array([float(getattr(m, "center", np.nan)) for m in modes], float)
    carriers = {getattr(m, "carrier", None) for m in modes}
    wanted = {str(p).partition(":")[2] for p in cap.requires if str(p).startswith("carrier:")}
    g = float(source.coupling)
    keys = [(getattr(m, "carrier", None), getattr(m, "label", None), float(getattr(m, "center", np.nan))) for m in modes]
    ok = (len(modes) > 0 and all(isinstance(m, Mode) for m in modes) and bool(np.all(np.isfinite(centers)))
          and bool(np.all(centers > 0)) and len(set(keys)) == len(keys) and (not wanted or carriers <= wanted)
          and math.isfinite(g) and g > 0)
    checks["modes_and_coupling"] = _entry(ok, float(len(modes)), "a non-empty tuple of distinct modes.Mode with finite "
                                          "positive centres on the carrier the capability requires; a finite positive "
                                          "coupling", f"{len(modes)} modes at {[round(float(c), 6) for c in centers]} a.u., "
                                          f"carriers {sorted(map(str, carriers))}, coupling {g:.3g}")
    # ---- declared order
    src_orders, cum_orders = _declared(cap, "source"), _declared(cap, "cumulants")
    declared = max(src_orders + cum_orders) if (src_orders or cum_orders) else None
    rep = f"state:{reachable_representation(order)}"
    ok = order >= 2 and f"source:{order}" in provides and declared == order and rep in provides
    checks["declared_order"] = _entry(ok, float(declared) if declared is not None else None,
                                      f"the source's order is 2 or more (it exports a connected kernel); the capability "
                                      f"declares source:{order}, no higher source:/cumulants: entry, and {rep} (the "
                                      f"representation order {order} reaches)", f"order {order}; provides {sorted(provides)}")
    # ---- the ladder
    cums: dict = {}
    moms: dict = {}
    problems = []
    for k in range(1, order + 1):
        try:
            c = source.cumulants(k)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"cumulants({k}) raised {type(exc).__name__}: {exc}")
            continue
        if not isinstance(c, Cumulants):
            problems.append(f"cumulants({k}) is no correlations.Cumulants")
            continue
        if c.order != order or tuple(c.modes) != modes or float(c.coupling) != g:
            problems.append(f"cumulants({k}) has order {c.order}, {len(tuple(c.modes))} modes, coupling {c.coupling}")
        cums[k] = c
        try:
            moms[k] = c.moments()
        except Exception as exc:  # noqa: BLE001
            problems.append(f"the moments of cumulants({k}) raised {type(exc).__name__}: {exc}")
    if moms:
        ref = moms[max(moms)]
        for k, m in moms.items():
            if not (np.array_equal(m.alpha, ref.alpha) and np.array_equal(m.normal, ref.normal)
                    and np.array_equal(m.pair, ref.pair)):
                problems.append(f"the moments of cumulants({k}) differ from those of cumulants({max(moms)})")
    try:
        source.cumulants(order + 1)
        problems.append(f"cumulants({order + 1}) was served above the declared order")
    except UnsupportedCapability:
        pass
    except Exception as exc:  # noqa: BLE001
        problems.append(f"cumulants({order + 1}) raised {type(exc).__name__}, not UnsupportedCapability")
    if order == 2:
        if provides & {"cumulants:3", "third_cumulant", "state:L"}:
            problems.append("an order-2 source declares a third cumulant")
        if 2 in cums:
            try:
                cums[2].third(0)
                problems.append("the order-2 cumulants served a third cumulant")
            except UnsupportedCapability:
                pass
    ok = not problems and len(cums) == order
    checks["ladder"] = _entry(ok, float(len(cums)), f"cumulants(k), k = 1..{order}, are the order-{order} cumulants with "
                              "the source's modes and coupling and the same moments; order "
                              f"{order + 1} is refused (UnsupportedCapability)",
                              "; ".join(problems) or f"orders 1-{order} served, the moments identical, {order + 1} refused")
    if order not in cums or order < 2 or min(2, order) not in moms:
        failed = [k for k, v in checks.items() if v["required"] and not v["passed"]]
        return {**base, "passed": False, "failed": failed, "checks": checks, "order": order, "n_modes": len(modes),
                "n_times": None, "export": None}
    cum = cums[order]
    # ---- the time grid
    t = np.asarray(cum.grid, float)
    grid_ok = t.ndim == 1 and t.size >= 2 and bool(np.all(np.isfinite(t))) and bool(np.all(np.diff(t) > 0))
    own = getattr(source, "t", None)
    same = own is None or (np.shape(own) == t.shape and np.array_equal(np.asarray(own, float), t))
    nyq = float(np.max(centers) * np.max(np.diff(t)) / np.pi) if grid_ok and centers.size else float("inf")
    checks["time_grid"] = _entry(grid_ok and same and nyq < 1.0, nyq, "the contraction grid is finite and increasing, the "
                                 "source's own t, and every mode lies below its Nyquist frequency: max_q omega_q max(dt) "
                                 "/ pi < 1", f"{t.size} source times over {float(t[-1] - t[0]):.4g} a.u., largest step "
                                 f"{float(np.max(np.diff(t))):.4g} a.u.; max omega dt / pi = {nyq:.3g}")
    # ---- the export
    exp = kernel_export(source, cumulants=cums.get(2))
    d, K = exp["mean"], exp["kernel"]
    s = _scale(d, K)
    finite = bool(np.all(np.isfinite(d))) and (K is None or bool(np.all(np.isfinite(K))))
    imag = float(np.max(np.abs(np.imag(d))) / math.sqrt(s)) if finite else float("inf")
    checks["mean"] = _entry(finite and imag <= tol, imag, f"the exported mean is finite and real within {tol:g} s^(1/2) "
                            "(the expectation of a Hermitian operator; s = max_t <d(t)^2>)",
                            f"max |<d>| = {float(np.max(np.abs(d))):.4g}, max |Im <d>| / s^(1/2) = {imag:.1e} "
                            f"({exp['how']})")
    idx = _probe(t.size, n_probe)
    via = kernel_export(source, times=idx, via="contractions", cumulants=cums.get(2))
    dev_mean = float(np.max(np.abs(d[idx] - via["mean"])) / math.sqrt(s))
    dev_k = dev_t = 0.0
    if K is not None and via["kernel"] is not None:
        dev_k = float(np.max(np.abs(K[np.ix_(idx, idx)] - via["kernel"])) / s)
        hi, lo = np.maximum.outer(idx, idx), np.minimum.outer(idx, idx)
        dev_t = float(np.max(np.abs(via["time_ordered"] - K[hi, lo])) / s)
    worst = max(dev_mean, dev_k, dev_t)
    checks["kernel_export"] = _entry(worst <= tol, worst, f"the exported mean and kernel are those the contractions use "
                                     f"(mode functions delta_kj / w_j on {idx.size} source times), and the pair "
                                     f"contraction is the time-ordered kernel, within {tol:g} of s",
                                     f"mean {dev_mean:.1e}, kernel {dev_k:.1e}, time-ordered {dev_t:.1e} "
                                     f"(export through the {exp['how']})")
    if K is not None:
        herm = float(np.max(np.abs(K - K.conj().T)) / s)
        checks["kernel_hermitian"] = _entry(herm <= tol, herm, f"max |K - K^H| <= {tol:g} s",
                                            f"{herm:.1e}; s = {s:.4g}")
        ev = np.linalg.eigvalsh(0.5 * (K + K.conj().T))
        psd = float(ev[0] / max(float(ev[-1]), s))
        checks["kernel_positive_semidefinite"] = _entry(psd >= -psd_tol, psd, f"smallest eigenvalue of K at least "
                                                        f"-{psd_tol:g} times max(largest eigenvalue, s)",
                                                        f"smallest {float(ev[0]):.3e}, largest {float(ev[-1]):.3e} "
                                                        f"({t.size} source times)")
    # ---- the Gaussian state
    from .atomic import gaussian_covariance
    m2 = moms[min(2, order)]
    nu = gaussian_covariance(m2)["symplectic_eigenvalues"]
    nu_min = float(np.min(nu) - 0.5)
    m4 = float(np.linalg.norm(np.asarray(m2.pair), 2) ** 2)
    checks["gaussian_state_physical"] = _entry(nu_min >= -(m4 + tol), nu_min, "the Gaussian state of the modes is physical "
                                               "to the order of the truncation: smallest symplectic eigenvalue at least "
                                               f"1/2 - ||M||^2 - {tol:g} (the second order drops terms of order |M|^2, "
                                               "which a kernel of low rank leaves as a violation)",
                                               "nu - 1/2 = " + ", ".join(f"{float(x - 0.5):.3e}" for x in nu)
                                               + f"; ||M||^2 = {m4:.3e}; "
                                               + ("strictly physical" if nu_min >= -tol else "physical to fourth order only"))
    # ---- the declared regime
    n_emitted = float(np.max(np.real(np.diag(m2.normal))))
    present = {k: v for k, v in {"n_emitted": n_emitted}.items() if k in cap.regime}
    if present:
        in_reg, why = cap.in_regime(**present)
        hi_b = float(cap.regime["n_emitted"][1])
        checks["in_declared_regime"] = _entry(in_reg, n_emitted / hi_b if hi_b > 0 else None,
                                              "the quantities of the capability's regime that the source determines lie "
                                              "inside it (n_emitted = max_q N_qq; computed: n_emitted over its bound)",
                                              f"n_emitted = {n_emitted:.3e} against {tuple(cap.regime['n_emitted'])}"
                                              + ("" if in_reg else "; " + "; ".join(why)))
    else:
        checks["in_declared_regime"] = _entry(True, None, "the quantities of the capability's regime that the source "
                                              "determines lie inside it", f"the regime keys {sorted(cap.regime)} are not "
                                              "determined by the source's moments (its engine enforces them)")
    # ---- homogeneity of the contractions
    from ..numerics import quadrature
    E = cum.phases()
    c = 0.8 * np.exp(0.3j)
    l1 = g * float(np.sum(quadrature.weights(t)))
    devs = {}
    a1, a2 = np.asarray(cum.contract(1, E)), np.asarray(cum.contract(1, c * E))
    devs["1"] = float(np.max(np.abs(a2 - c * a1)) / (l1 * math.sqrt(s)))
    if order >= 2:
        N1, M1 = cum.contract(2, E)
        N2, M2 = cum.contract(2, c * E)
        devs["2"] = float(max(np.max(np.abs(N2 - abs(c) ** 2 * N1)), np.max(np.abs(M2 - c**2 * M1))) / (l1**2 * s))
    if order >= 3:
        k31, k32 = np.asarray(cum.contract(3, E)), np.asarray(cum.contract(3, c * E))
        devs["3"] = float(np.max(np.abs(k32 - c**3 * k31)) / (l1**3 * s**1.5))
        if cum.meta.get("mixed_third"):
            q1, q2 = np.asarray(cum.contract(-3, E)), np.asarray(cum.contract(-3, c * E))
            devs["-3"] = float(np.max(np.abs(q2 - np.conj(c) * c**2 * q1)) / (l1**3 * s**1.5))
    hom = max(devs.values())
    checks["contraction_homogeneity"] = _entry(hom <= tol, hom, f"the k-th contraction is homogeneous of degree k in the "
                                               f"mode functions (N and kappa_21 sesquilinear) within {tol:g} of its l1 "
                                               "scale (g sum_k w_k)^k s^(k/2)",
                                               ", ".join(f"order {k}: {v:.1e}" for k, v in devs.items()))
    # ---- the third order
    tp, tpm = exp["three_point"], exp["three_point_mixed"]
    if order >= 3:
        probs = []
        k3 = np.array([cum.third(q) for q in range(len(modes))])
        mixed = bool(cum.meta.get("mixed_third"))
        k21 = np.array([cum.third_mixed(q) for q in range(len(modes))]) if mixed else np.zeros(0)
        if not (np.all(np.isfinite(k3)) and np.all(np.isfinite(k21))):
            probs.append("a third cumulant is not finite")
        if "state:L" in provides and not mixed:
            probs.append("state:L is declared without the mixed provider (the Edgeworth rung needs kappa_21)")
        if not {"cumulants:3", "third_cumulant"} <= provides:
            probs.append("an order-3 source does not declare cumulants:3 and third_cumulant")
        eq = 0.0
        if tp is not None and tpm is not None:
            for k in _probe(t.size, min(n_probe, 16)):
                e = np.zeros(t.size)
                e[k] = 1.0
                eq = max(eq, abs(complex(tp(e, e, e)) - complex(tpm(e))) / s**1.5)
        if eq > tol:
            probs.append(f"the cube and mixed providers differ at equal times by {eq:.1e} s^(3/2)")
        checks["third_order"] = _entry(not probs, eq, "kappa_3 and kappa_21 finite for every mode; state:L only with the "
                                       "mixed provider; the cube and mixed providers agree at equal times "
                                       f"(<T d_k d_k d_k> = <d_k d_k d_k>) within {tol:g} s^(3/2)",
                                       "; ".join(probs) or f"|kappa_3| = {', '.join(f'{abs(x):.3e}' for x in k3)}; "
                                       + (f"|kappa_21| = {', '.join(f'{abs(x):.3e}' for x in k21)}; " if mixed else
                                          "no mixed provider; ") + f"equal times {eq:.1e}")
        if tp is not None:
            rng = np.random.default_rng(0)
            wq = quadrature.weights(t)
            pa, pb, pc = [(rng.standard_normal(t.size) + 1j * rng.standard_normal(t.size)) * wq for _ in range(3)]
            ref = complex(tp(pa, pb, pc))
            perms = ((pa, pc, pb), (pb, pa, pc), (pb, pc, pa), (pc, pa, pb), (pc, pb, pa))
            sym = max(abs(complex(tp(*p)) - ref) for p in perms) / max(abs(ref), _TINY)
            checks["three_point_off_diagonal"] = _entry(sym <= tol, sym, "informational: the cube provider is the symmetric "
                                                        "trilinear form off the diagonal (the ladder contracts it on "
                                                        "(p, p, p) only)", f"largest relative change under a permutation "
                                                        f"of three distinct arguments {sym:.2e}", required=False)
    else:
        checks["third_order"] = _entry(True, None, "order 3 only", f"order {order}: the ladder refuses the third cumulant "
                                       "(see ladder)")
    # ---- the exact joint route
    declares, declares_h = "exact_joint" in provides, "state:H" in provides
    fn = getattr(source, "exact_joint", None)
    probs, offered = [], False
    if declares_h != declares:
        probs.append("exact_joint and state:H are not declared together")
    if declares:
        if not callable(fn):
            probs.append("exact_joint is declared but the source has no exact_joint()")
        elif run_exact_joint:
            try:
                st = fn()
                offered = True
                tr = float(st.trace())
                fm = st.field_moments()
                top = float(st.diagnostics.field_top_population)
                if abs(tr - 1.0) > 1e-10:
                    probs.append(f"the exact joint state has trace {tr:.12f}")
                if not all(bool(np.all(np.isfinite(x))) for x in (fm.alpha, fm.normal, fm.pair)):
                    probs.append("the exact joint field moments are not finite")
                if top > 1e-6:
                    probs.append(f"the top Fock level of the exact joint state holds {top:.1e}")
            except Exception as exc:  # noqa: BLE001
                probs.append(f"exact_joint() raised {type(exc).__name__}: {exc}")
        else:
            offered = True
    elif callable(fn):
        try:
            fn()
            offered = True
            probs.append("exact_joint() returned a state without the capability declaring it")
        except UnsupportedCapability:
            pass
        except Exception as exc:  # noqa: BLE001
            probs.append(f"exact_joint() raised {type(exc).__name__}, not UnsupportedCapability")
    checks["exact_joint"] = _entry(not probs, float(offered), "exact_joint and state:H are declared together and exactly "
                                   "when exact_joint() returns a state; that state normalized within 1e-10, its field "
                                   "moments finite, its top Fock level at most 1e-6",
                                   "; ".join(probs) or ("offered and declared" if declares else "neither declared nor "
                                                        "offered (refused with UnsupportedCapability)"))
    failed = [k for k, v in checks.items() if v["required"] and not v["passed"]]
    return {**base, "passed": not failed, "failed": failed, "checks": checks, "order": order, "n_modes": len(modes),
            "n_times": int(t.size), "export": exp["how"]}


# ------------------------------------------------------------------------------------------------ examples
def _example_two_level(**kw: Any) -> Any:
    from . import two_level_source
    return two_level_source(**{"g": 0.0025, **kw})


def _example_hubbard(**kw: Any) -> Any:
    from ..theory.hubbard_hhg import HubbardHHG
    from . import hubbard_source
    model = HubbardHHG(**{"L": 2, "t0": 0.026, "U": 0.26, **{k: kw.pop(k) for k in ("L", "t0", "U", "lattice_a", "V")
                                                              if k in kw}})
    args = {"E0": 0.008, "omega": 0.005, "orders": (3, 5), "coupling": 1e-4, "n_cycles": 3.0, "omega_max": 0.025, **kw}
    return hubbard_source(model, args.pop("E0"), args.pop("omega"), list(args.pop("orders")), **args)


def _example_lindblad(*, rate: float = 0.05, pts_per_cycle: int = 60, g: float = 0.0025, delta: float = 1.2,
                      rabi: float = 0.5, n_cycles: float = 6.0) -> Any:
    from ..modes import Mode
    from ..open_systems import LindbladGenerator, decay
    from . import lindblad_source
    T = float(n_cycles) * 2 * np.pi

    def h(t: float) -> np.ndarray:
        return 0.5 * delta * _SZ + rabi * np.sin(np.pi * t / T) ** 2 * np.cos(t) * _SX
    t = np.linspace(0.0, T, int(n_cycles * pts_per_cycle) + 1)
    c_ops = (decay(rate, _SM),) if rate > 0 else ()
    return lindblad_source(LindbladGenerator(h, c_ops), np.diag([0.0, 1.0]).astype(complex), _SX, t,
                           (Mode("frequency", 0, center=1.0),), g)


def _example_intraband(**kw: Any) -> Any:
    from .intraband import IntrabandBand, intraband_source
    band = IntrabandBand(hopping=kw.pop("hopping", 0.05), lattice=kw.pop("lattice", 1.0))
    args = {"E0": 0.02, "omega": 0.0125, "orders": (1, 3, 5), "coupling": 1e-3, "thermal_spread": 0.3, **kw}
    return intraband_source(band, args.pop("E0"), args.pop("omega"), list(args.pop("orders")), **args)


def _example_tdse_atomic(**kw: Any) -> Any:
    from ..media.tdse1d import TDSEAtom1D
    from ..qedhhg.harmonic_modes import field_from_intensity
    from .atomic import tdse_source
    atom = TDSEAtom1D(x_max=kw.pop("x_max", 60.0), n_x=kw.pop("n_x", 256), dt=0.05, mask_fraction=kw.pop("mask_fraction", 0.2))
    w, cycles, n_t = float(kw.pop("omega", 0.114)), float(kw.pop("cycles", 2.0)), int(kw.pop("n_t", 221))
    E0 = field_from_intensity(kw.pop("intensity_w_cm2", 1e14))
    t = np.linspace(0.0, cycles * 2 * np.pi / w, n_t)
    field = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(w * t)
    return tdse_source(atom, field, t, omega=w, **{"orders": (3, 5), "coupling": 1e-3, "stride": 4, **kw})


def _example_tdse3d_atomic(**kw: Any) -> Any:
    from ..tdse3d.pulses import LibraryPulse
    from ..tdse3d.solver import TDSE3D
    from .atomic3d import tdse3d_source
    solver = TDSE3D(l_max=kw.pop("l_max", 4), dr=kw.pop("dr", 0.25), r_abs=kw.pop("r_abs", 15.0), width=kw.pop("width", 10.0),
                    n_bound=2, l_bound=1)
    pulse = LibraryPulse(kw.pop("E0", 0.1), kw.pop("omega", 0.114), kw.pop("n_cycles", 1))
    return tdse3d_source(solver, pulse, None, **{"orders": (3, 5), "coupling": 1e-3, "stride": 3, "pts_per_cycle": 40, **kw})


#: The small instance of every registered source: name -> (factory, description).
EXAMPLES: dict = {
    "two_level": (_example_two_level, "the driven two-level emitter of the identity registry's oracle (g = 0.0025, six "
                  "cycles, 120 points per cycle): order 3 with the mixed provider and the exact joint route"),
    "hubbard": (_example_hubbard, "a half-filled Hubbard ring of two sites (t0 = 0.026, U = 0.26) at 0.008 a.u. and "
                "omega = 0.005, three cycles, H3 and H5, g = 1e-4: the exact connected current correlation"),
    "lindblad": (_example_lindblad, "the oracle's emitter with radiative decay at rate 0.05 through the regression theorem "
                 "(60 points per cycle, g = 0.0025)"),
    "intraband": (_example_intraband, "a Bloch wavepacket of thermal spread 0.3 in a band of hopping 0.05 (E0 = 0.02, "
                  "omega = 0.0125), H1, H3 and H5, g = 1e-3"),
    "tdse_atomic": (_example_tdse_atomic, "the soft-core 1D atom (120 a.u. box, 256 points, absorbing mask) at 400 nm and "
                    "1e14 W/cm^2, two cycles, H3 and H5, 56 source times, g = 1e-3"),
    "tdse3d_atomic": (_example_tdse3d_atomic, "hydrogen (l_max 4, dr 0.25, absorber from 15 a.u.) in one cycle of 400 nm at "
                      "3.5e14 W/cm^2, H3 and H5, 14 source times, g = 1e-3"),
}


def example_source(name: str, **kw: Any) -> Any:
    """A small instance (seconds at most) of the registered source ``name`` (:data:`EXAMPLES`); ``kw`` overrides its
    parameters.  A source registered without an example (a plugin's) is built by calling its factory without arguments;
    one that needs arguments is refused (UnsupportedCapability)."""
    if name in EXAMPLES:
        return EXAMPLES[name][0](**kw)
    from . import SOURCES
    if name not in SOURCES:
        raise UnsupportedCapability(f"no source named {name!r}; registered: {sorted(SOURCES)}")
    try:
        return SOURCES[name](**kw)
    except TypeError as exc:
        raise UnsupportedCapability(f"source {name!r} has no example instance and its factory needs arguments: {exc}") from exc


def protocol_report(names: Optional[Sequence[str]] = None, *, sources: Optional[Mapping[str, Any]] = None,
                    tol: float = TOL_IDENTITY, psd_tol: float = TOL_PSD, run_exact_joint: bool = True) -> dict:
    """:func:`check_source` on an instance of every registered source (``names``, default all of
    :data:`ultrafastq.sources.SOURCES`, sorted): the instances of ``sources`` where given, the examples otherwise.
    Returns ``sources`` (name -> the check, with the example's description, or ``error`` when no instance could be
    built), ``names``, ``all_passed``, ``failed`` and ``n_sources``."""
    from . import SOURCES
    names = sorted(SOURCES) if names is None else list(names)
    out: dict = {}
    for name in names:
        try:
            src = sources[name] if sources is not None and name in sources else example_source(name)
            rep = check_source(src, tol=tol, psd_tol=psd_tol, run_exact_joint=run_exact_joint)
        except Exception as exc:  # noqa: BLE001 - a source that cannot be checked fails the report
            rep = {"passed": False, "failed": ["instance"], "checks": {}, "error": f"{type(exc).__name__}: {exc}"}
        rep["example"] = (EXAMPLES[name][1] if name in EXAMPLES and not (sources and name in sources)
                          else "the instance given" if sources and name in sources else "the factory without arguments")
        out[name] = rep
    failed = [n for n in names if not out[n]["passed"]]
    return {"sources": out, "names": names, "all_passed": not failed, "failed": failed, "n_sources": len(names)}


# ------------------------------------------------------------------------------------------------ the route chooser
def _preference(observable: str, mean_field: bool, correlated_medium: bool) -> list:
    """The preference order of :func:`ultrafastq.qhhg.hierarchy.route_recommendation` (tests check the two agree)."""
    order = {"joint_driver_harmonic": ["fock_exact"],
             "harmonic_covariance": ["current_correlation", "linearized", "gaussian_expansion"],
             "conditioned_state": ["conditioning", "fock_exact"],
             "harmonic_statistics": ["gaussian_expansion", "fock_exact", "ensemble"],
             "traced_spectrum": ["gaussian_expansion", "ensemble", "fock_exact", "current_correlation"]}[observable]
    if correlated_medium and observable in ("traced_spectrum", "harmonic_covariance"):
        order = ["current_correlation"] + [r for r in order if r != "current_correlation"]
    if not mean_field and observable in ("traced_spectrum", "harmonic_statistics"):
        order = [r for r in order if r != "gaussian_expansion"]
        order = ["ensemble"] + [r for r in order if r != "ensemble"]
    return order


def _source_evidence(source: Any, mean_tolerance: float = 1e-8) -> dict:
    """What the chooser reads from a source: its capability, the size of its mean and of its kernel, the photons of its
    modes and the share of them the connected kernel carries, its exact joint route and its third order."""
    from ..correlations import anti_bunching_condition
    cap = source.capability()
    provides = set(cap.provides)
    order = int(source.order)
    cum = source.cumulants(2)
    exp = kernel_export(source, cumulants=cum)
    d, K = exp["mean"], exp["kernel"]
    s = _scale(d, K)
    mean_ratio = float(np.max(np.abs(d)) / math.sqrt(s)) if d.size else 0.0
    kernel_ratio = float(np.max(np.abs(np.real(np.diag(K)))) / s) if K is not None else 0.0
    has_kernel = K is not None and any(f"source:{n}" in provides for n in range(2, order + 1))
    m = cum.moments()
    coherent = np.abs(np.asarray(m.alpha)) ** 2
    connected = np.real(np.diag(m.normal))
    photons = coherent + connected
    share = np.where(photons > 0, connected / np.where(photons > 0, photons, 1.0), 0.0)
    third = bool(provides & {"cumulants:3", "third_cumulant"}) and order >= 3
    edgeworth, deficit = False, None
    if third:
        c3 = cum if cum.order >= 3 else source.cumulants(3)
        edgeworth = bool(c3.meta.get("mixed_third"))
        deficit = max(float(anti_bunching_condition(c3, q)["deficit"]) for q in range(len(source.modes)))
    return {"engine": cap.engine, "provides": provides, "order": order, "mean_ratio": mean_ratio,
            "kernel_ratio": kernel_ratio, "has_kernel": bool(has_kernel), "mean_field": bool(mean_ratio > mean_tolerance),
            "correlated": bool(has_kernel and kernel_ratio > TOL_IDENTITY), "photons": photons, "share": share,
            "joint": "exact_joint" in provides, "third": third, "edgeworth": edgeworth, "deficit": deficit}


def _choose(ev: dict, observable: str, exact_joint: Optional[str], connected_tolerance: float, deficit_tolerance: float,
            kw: Mapping[str, Any]) -> dict:
    """The decision of :func:`route_recommendation_for_source` from the evidence of :func:`_source_evidence`."""
    from ..qhhg.hierarchy import OBSERVABLES, ROUTES, route_recommendation
    if observable not in OBSERVABLES:
        raise ValueError(f"observable must be one of {OBSERVABLES}")
    share, photons = ev["share"], ev["photons"]
    q_share = int(np.argmax(share))
    joint_cap = ev["joint"]
    joint = joint_cap or bool(exact_joint)
    correlated, third, deficit = ev["correlated"], ev["third"], ev["deficit"]
    rest = dict(kw)
    nbar = float(rest.pop("nbar", float(np.max(photons))))
    rec = route_recommendation(observable, nbar=nbar, mean_field=ev["mean_field"], correlated_medium=correlated, **rest)
    table = set(rec["applicable"]) | set(rec["excluded"])
    if observable == "harmonic_statistics":
        table.add("current_correlation")
    no_response = ("needs the driver's quantum fluctuations and the medium's response derivatives "
                   "(qhhg.fluctuation_operator); a source carries correlation functions at a fixed classical driver")
    routes: dict = {}
    for r in ROUTES:
        if r not in table:
            routes[r] = {"applicable": False, "capability": "", "reason": f"not a route to {observable}"}
            continue
        if r == "ensemble":
            if r in rec["excluded"]:
                routes[r] = {"applicable": False, "capability": "mean dipole", "reason": rec["excluded"][r]}
            elif observable in ("traced_spectrum", "harmonic_statistics") and float(share[q_share]) > connected_tolerance:
                routes[r] = {"applicable": False, "capability": "source:2 (connected kernel)",
                             "reason": f"the connected kernel carries {100 * float(share[q_share]):.1f} % of the photons of "
                                       f"mode {q_share} (above {100 * connected_tolerance:g} %); the ensemble keeps only "
                                       "the coherent emission of the mean dipole"}
            else:
                routes[r] = {"applicable": True, "capability": "mean dipole (cumulants order 1)",
                             "reason": "the coherent emission of the mean dipole; the connected kernel carries at most "
                                       f"{100 * float(np.max(share)):.2g} % of a mode's photons"}
        elif r in ("gaussian_expansion", "linearized"):
            routes[r] = {"applicable": False, "capability": "no driver response", "reason": no_response}
        elif r == "current_correlation":
            if not ev["has_kernel"]:
                routes[r] = {"applicable": False, "capability": "no source:2",
                             "reason": "the capability provides no connected kernel (source:2)"}
            elif observable == "harmonic_statistics":
                if not third:
                    routes[r] = {"applicable": False, "capability": "source:2 without cumulants:3",
                                 "reason": "second order only: the Gaussian state of the kernel, whose photon statistics "
                                           "the source cannot judge without its third cumulant"}
                elif deficit is not None and deficit > deficit_tolerance:
                    routes[r] = {"applicable": False, "capability": "cumulants:3",
                                 "reason": f"the Gaussianity deficit |kappa_3| / |kappa_2|^(3/2) = {deficit:.3g} exceeds "
                                           f"{deficit_tolerance:g}: the photon statistics need the non-Gaussian rung"}
                else:
                    routes[r] = {"applicable": True, "capability": "cumulants:3",
                                 "reason": f"the Gaussianity deficit {deficit:.3g} is at most {deficit_tolerance:g}: the "
                                           "Gaussian state of the kernel carries the photon statistics"}
            else:
                routes[r] = {"applicable": True, "capability": "source:2 (connected kernel)",
                             "reason": "the source's cumulant ladder" + ("" if correlated else
                                                                          "; the kernel vanishes, so the route returns the "
                                                                          "coherent limit exactly")}
        else:                                                         # fock_exact, conditioning
            if not joint:
                routes[r] = {"applicable": False, "capability": "no exact_joint",
                             "reason": "the capability provides no exact joint matter-field route (exact_joint, state:H)"}
            elif r in rec["excluded"]:
                routes[r] = {"applicable": False, "capability": "exact_joint", "reason": rec["excluded"][r]}
            else:
                routes[r] = {"applicable": True,
                             "capability": "exact_joint (state:H)" if joint_cap else f"external engine {exact_joint}",
                             "reason": "the exact joint state" + ("" if joint_cap else f" of {exact_joint}, an engine of "
                                                                  "the same problem outside the source")}
    pref = _preference(observable, ev["mean_field"], correlated)
    if observable == "harmonic_statistics":
        i = pref.index("fock_exact") + 1 if "fock_exact" in pref else len(pref)
        pref = pref[:i] + ["current_correlation"] + pref[i:]
    applicable = [r for r in pref if routes[r]["applicable"]]
    return {"observable": observable, "recommended": applicable[0] if applicable else None, "applicable": applicable,
            "excluded": {r: v["reason"] for r, v in routes.items() if not v["applicable"] and v["capability"]},
            "routes": routes,
            "flags": {"mean_field": ev["mean_field"], "correlated_medium": correlated, "exact_joint": bool(joint),
                      "external_exact_joint": exact_joint if (exact_joint and not joint_cap) else None,
                      "third_order": third, "edgeworth": ev["edgeworth"]},
            "evidence": {"engine": ev["engine"], "order": ev["order"], "mean_ratio": ev["mean_ratio"],
                         "kernel_ratio": ev["kernel_ratio"], "photons": [float(x) for x in photons],
                         "connected_share": [float(x) for x in share], "deficit": deficit, "nbar": nbar},
            "route_recommendation": rec,
            "scope": "the flags of qhhg.hierarchy.route_recommendation derived from the source; the capability decides "
                     "which routes the source serves; the recommendation is the first of route_recommendation's "
                     "preference order the source serves"}


def route_recommendation_for_source(source: Any, observable: str = "traced_spectrum", *, exact_joint: Optional[str] = None,
                                    connected_tolerance: float = 0.01, deficit_tolerance: float = 1e-2,
                                    mean_tolerance: float = 1e-8, **kw: Any) -> dict:
    """The route to ``observable`` for a source, from its capability and its mean (module docstring, "Route chooser").

    The flags of :func:`ultrafastq.qhhg.hierarchy.route_recommendation` are derived from the source (``mean_field``,
    ``correlated_medium``; ``nbar`` defaults to the largest emitted photon number of the source's modes) and the rest of
    ``kw`` (``relative_fluctuation``, ``n_emitters``, ``n_max``) is passed on.  ``exact_joint`` names an exact engine of
    the same problem outside the source (e.g. ``"qed-fock"`` for the 1D model atom), which then serves ``fock_exact``
    and ``conditioning``.  ``connected_tolerance`` bounds the share of a mode's photons carried by the connected kernel
    for the ensemble route, ``deficit_tolerance`` the Gaussianity deficit for the harmonic statistics of the kernel
    route, ``mean_tolerance`` the mean dipole (over s^(1/2)) below which the source has no mean field.  Returns
    ``recommended``, ``applicable`` (in the order of preference), ``excluded`` (route -> reason), ``routes`` (route ->
    applicable, the capability that enabled or excluded it, the reason), ``flags``, ``evidence`` and the raw
    ``route_recommendation``."""
    return _choose(_source_evidence(source, mean_tolerance), observable, exact_joint, connected_tolerance,
                   deficit_tolerance, kw)


def route_table_for_source(source: Any, observables: Optional[Sequence[str]] = None, *, exact_joint: Optional[str] = None,
                           connected_tolerance: float = 0.01, deficit_tolerance: float = 1e-2, mean_tolerance: float = 1e-8,
                           **kw: Any) -> dict:
    """:func:`route_recommendation_for_source` for several observables (default all of
    :data:`ultrafastq.qhhg.hierarchy.OBSERVABLES`), the source read once: observable -> recommendation."""
    from ..qhhg.hierarchy import OBSERVABLES
    ev = _source_evidence(source, mean_tolerance)
    return {obs: _choose(ev, obs, exact_joint, connected_tolerance, deficit_tolerance, kw)
            for obs in (OBSERVABLES if observables is None else observables)}


# ------------------------------------------------------------------------------------------------ route agreement
def _qed_amplitudes(rdm: np.ndarray) -> np.ndarray:
    """<a_1> and <a_2> of a two-mode photon density matrix rho[i, j, k, l] (row i, j; column k, l)."""
    m = rdm.shape[0]
    a1 = sum(np.sqrt(k) * rdm[k, l, k - 1, l] for k in range(1, m) for l in range(m))
    a2 = sum(np.sqrt(l) * rdm[k, l, k, l - 1] for k in range(m) for l in range(1, m))
    return np.array([a1, a2], complex)


def atomic_route_agreement(*, cavity_length: float = 1e10, omega: float = 0.114, orders: Sequence[int] = (3, 5),
                           intensity_w_cm2: float = 1e14, cycles: float = 2.0, box: float = 80.0, spacing: float = 0.4,
                           dt: float = 0.05, stride: int = 4, fock_cutoff: int = 1, potential: str = "neon",
                           tolerances: Optional[Mapping[str, float]] = None) -> dict:
    """The photon numbers and coherent amplitudes of two harmonic modes of the 1D model atom by every route whose domain
    covers the problem (module docstring, "Route agreement"), with the pairwise deviations against
    :data:`ATOMIC_TOLERANCES` (``tolerances`` overrides them).

    The atom is a :class:`~ultrafastq.qedhhg.ModelAtom` (``potential``, a ``box`` a.u. long at ``spacing``, no absorber,
    coupling lambda = sqrt(8 pi / ``cavity_length``)), driven by ``intensity_w_cm2`` at ``omega`` for ``cycles`` cycles
    with the sin^2 envelope that also switches the coupling; the field is sampled on a grid of spacing about ``dt``
    (linear between samples).  Routes: ``current_correlation`` (:func:`~ultrafastq.sources.atomic.tdse_source` with
    source times every ``stride`` samples, at Yoshida's fourth order and at second order), ``ensemble`` (one member of a
    coherent driver: the dipole of :meth:`~ultrafastq.media.tdse1d.TDSEAtom1D.propagate` on the same grid, potential and
    initial state, radiated into the modes on the same source times), ``fock_exact`` (the registered route ``qed-fock``,
    :class:`~ultrafastq.qedhhg.HarmonicModeQED` with ``fock_cutoff``).  Amplitudes are in the interaction picture (the
    exact route's <a_q>(t_F) times exp(i omega_q t_F)).  The photon numbers of the ensemble route are its coherent part
    only: outside its domain when the connected kernel carries the photons, as the chooser
    (:func:`route_recommendation_for_source`, with the exact engine named) states.  Of the six routes of
    :data:`ultrafastq.qhhg.hierarchy.ROUTES`, ``gaussian_expansion`` and ``linearized`` expand in the driver's quantum
    fluctuations, which a classical driver does not have, and ``conditioning`` is a route to conditioned states
    (``domains``).  Returns ``setup``, ``tolerances``, ``routes``, ``domains``, ``deviations``, ``passed``, ``agree``,
    ``information`` and ``chooser``."""
    from ..media.tdse1d import TDSEAtom1D
    from ..numerics import quadrature
    from ..qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom
    from ..qhhg.routes import run_route
    from .atomic import grid_atom, tdse_source
    if len(tuple(orders)) != 2:
        raise ValueError("the exact route (qedhhg.HarmonicModeQED) carries two harmonic modes")
    tolv = {**ATOMIC_TOLERANCES, **dict(tolerances or {})}
    lam = math.sqrt(8 * math.pi / float(cavity_length))
    atom = ModelAtom(ElectronGrid(length=float(box), spacing=float(spacing)), potential=potential, coupling=lam,
                     absorber_width=0.0)
    qed = HarmonicModeQED(atom=atom, omega=float(omega), orders=tuple(int(q) for q in orders),
                          intensity_w_cm2=float(intensity_w_cm2), fock_cutoff=int(fock_cutoff), dt=float(dt),
                          cycles=float(cycles))
    T = qed.duration()
    t = np.linspace(0.0, T, int(round(T / float(dt))) + 1)
    env = qed.envelope(t)
    F = qed.field * env * np.cos(float(omega) * t)
    c = qed.mode_couplings()
    wq = qed.mode_frequencies()
    # the kernel route: the exact route's integrator (order 4) and the classical route's split step (order 2)
    kern = {}
    for o in (4, 2):
        src = tdse_source(atom, F, t, omega=float(omega), orders=list(orders), coupling=1.0, stride=int(stride), dt=float(dt),
                          envelope=env, order=o)
        mo = src.cumulants(2).moments()
        kern[o] = {"source": src, "coherent": c * np.asarray(mo.alpha),
                   "photons": c**2 * (np.abs(np.asarray(mo.alpha)) ** 2 + np.real(np.diag(mo.normal)))}
    # the classical route: one member of the coherent driver's P function, the library's 1D TDSE on the same problem
    G = grid_atom(atom)
    solver = TDSEAtom1D(x_max=0.5 * float(box), n_x=G.x.size, dt=float(dt), mask_fraction=0.0)
    solver.x, solver.dx, solver.V, solver.mask, solver.psi0 = G.x, G.dx, G.V, G.mask, G.psi0
    solver.k = 2 * np.pi * np.fft.fftfreq(G.x.size, d=G.dx)
    run = solver.propagate(F, t, record_flux=False)
    d_cl = np.empty(t.size)
    d_cl[0] = float(np.real(np.vdot(G.psi0, G.x * G.psi0)) * G.dx)
    d_cl[1:] = np.asarray(run["dipole"])[:-1]                        # record i follows the interval [t_i, t_i+1]
    keep = np.arange(0, t.size, int(stride))
    ts = t[keep]
    P = np.exp(1j * np.outer(wq, ts)) * (quadrature.weights(ts) * env[keep])[None, :]
    a_cl = -1j * c * (P @ d_cl[keep])
    X = c * (np.abs(P) @ np.abs(d_cl[keep]))                          # l1 scale of the first contraction
    Pf = np.exp(1j * np.outer(wq, t)) * (quadrature.weights(t) * env)[None, :]
    a_cl_full = -1j * c * (Pf @ d_cl)
    # the exact route
    res = run_route("qed-fock", qed)
    n_ex = np.asarray(res.value, float)
    tF = float(np.asarray(res.extra["native"]["t"])[-1])
    a_ex = _qed_amplitudes(np.asarray(res.extra["photon_rdm"])) * np.exp(1j * wq * tF)
    k4, k2 = kern[4], kern[2]
    dev = {"coherent_kernel_vs_classical": float(np.max(np.abs(k2["coherent"] - a_cl) / X)),
           "photons_kernel_vs_exact": float(np.max(np.abs(k4["photons"] / n_ex - 1.0))),
           "coherent_kernel_vs_exact": float(np.max(np.abs(k4["coherent"] - a_ex) / np.abs(a_ex))),
           "coherent_classical_vs_exact": float(np.max(np.abs(a_cl - a_ex) / np.abs(a_ex)))}
    passed = {k: bool(v <= tolv[k]) for k, v in dev.items()}
    info = {"coherent_kernel_vs_classical_relative": float(np.max(np.abs(k2["coherent"] - a_cl) / np.abs(a_cl))),
            "photons_kernel_order2_vs_exact": float(np.max(np.abs(k2["photons"] / n_ex - 1.0))),
            "photons_kernel_order2_vs_order4": float(np.max(np.abs(k2["photons"] / k4["photons"] - 1.0))),
            "classical_quadrature_of_the_source_times": float(np.max(np.abs(a_cl - a_cl_full) / np.abs(a_cl_full))),
            "ensemble_photons_over_exact": [float(x) for x in np.abs(a_cl) ** 2 / n_ex],
            "connected_share": [float(x) for x in 1.0 - np.abs(k4["coherent"]) ** 2 / k4["photons"]],
            "mean_kernel_vs_classical": float(np.max(np.abs(np.real(k2["source"].d_mean) - env[keep] * d_cl[keep]))
                                              / np.max(np.abs(d_cl)))}
    ch = route_recommendation_for_source(k4["source"], "traced_spectrum", exact_joint="qed-fock")
    excluded_fail = all(abs(info["ensemble_photons_over_exact"][q] - 1.0) > tolv["photons_kernel_vs_exact"]
                        for q in range(2)) if "ensemble" not in ch["applicable"] else True
    chooser = {"applicable": ch["applicable"], "recommended": ch["recommended"], "excluded": ch["excluded"],
               "flags": ch["flags"], "connected_share": ch["evidence"]["connected_share"],
               "consistent": bool(set(ch["applicable"]) == {"current_correlation", "fock_exact"} and excluded_fail
                                  and passed["photons_kernel_vs_exact"])}
    return {"setup": {"atom": f"{potential} model atom (qedhhg.ModelAtom), {box:g} a.u. box at {spacing:g} a.u., no absorber",
                      "cavity_length": float(cavity_length), "coupling": lam, "mode_couplings": [float(x) for x in c],
                      "omega": float(omega), "orders": [int(q) for q in orders], "intensity_w_cm2": float(intensity_w_cm2),
                      "cycles": float(cycles), "dt": float(t[1] - t[0]), "n_samples": int(t.size), "stride": int(stride),
                      "n_source_times": int(keep.size), "fock_cutoff": int(fock_cutoff), "final_time": tF},
            "tolerances": tolv,
            "routes": {"current_correlation": {"photons": [float(x) for x in k4["photons"]],
                                               "coherent": _complex_list(k4["coherent"]),
                                               "photons_order2": [float(x) for x in k2["photons"]],
                                               "coherent_order2": _complex_list(k2["coherent"])},
                       "ensemble": {"coherent": _complex_list(a_cl), "coherent_full_grid": _complex_list(a_cl_full),
                                    "photons": [float(x) for x in np.abs(a_cl) ** 2], "l1_scale": [float(x) for x in X]},
                       "fock_exact": {"photons": [float(x) for x in n_ex], "coherent": _complex_list(a_ex),
                                      "absorbed_norm": float(res.extra["absorbed_norm"]),
                                      "truncation_scale": float(res.budget.contributions[0].high)
                                      if res.budget is not None and res.budget.contributions else None}},
            "domains": {"current_correlation": "computed: photon numbers and coherent amplitudes (the source's cumulants)",
                        "ensemble": "computed: coherent amplitudes; its photon numbers are the coherent part only, "
                                    f"{100 * min(info['ensemble_photons_over_exact']):.2g}-"
                                    f"{100 * max(info['ensemble_photons_over_exact']):.2g} % of the exact ones (outside "
                                    "its domain: the connected kernel carries the rest)",
                        "fock_exact": "computed: photon numbers and coherent amplitudes (route qed-fock)",
                        "gaussian_expansion": "not computed: it expands in the driver's quantum fluctuations, which a "
                                              "classical driver does not have",
                        "linearized": "not computed: the input-output transfer of the driver's quantum fluctuations, "
                                      "which a classical driver does not have",
                        "conditioning": "not computed: a route to conditioned states, not to photon numbers or "
                                        "amplitudes"},
            "deviations": dev, "passed": passed, "agree": all(passed.values()), "information": info, "chooser": chooser}


def two_level_route_agreement(*, g: float = 0.0025, n_fock: int = 24, source: Any = None,
                              tolerances: Optional[Mapping[str, float]] = None, **oracle_kw: Any) -> dict:
    """The driven two-level emitter by its kernel route (order 3), its exact joint route and its Lindblad regression
    route without dissipation, with the deviations against :data:`TWO_LEVEL_TOLERANCES` (``tolerances`` overrides them).

    ``source``: a :func:`~ultrafastq.sources.two_level_source` built with ``oracle_kw`` (default: built here with
    ``g``); its grid must be that of the exact route with the same ``oracle_kw`` (the exact joint route of a source is
    built from its coupling and mode only).  Returns the moments of the three routes (alpha, N, M, the photon number,
    kappa_3, kappa_21, the squeezing coefficient), ``deviations``, ``passed``, ``agree`` and the Gaussianity
    ``deficit``."""
    from ..correlations import anti_bunching_condition
    from ..hybrid import TwoLevelEmitterSource
    from ..open_systems import LindbladGenerator
    from . import lindblad_source, two_level_source
    tolv = {**TWO_LEVEL_TOLERANCES, **dict(tolerances or {})}
    src = source if source is not None else two_level_source(g=float(g), **oracle_kw)
    g = float(src.coupling)
    osc = TwoLevelEmitterSource(g=g, omega_c=float(src.modes[0].center), n_fock=int(n_fock), **oracle_kw)
    if not np.array_equal(osc.grid(), np.asarray(src.t, float)):
        raise ValueError("the source's grid is not that of the exact route: pass the oracle keywords it was built with")
    cum = src.cumulants(3)
    mk = cum.moments()
    st = osc.exact_joint()
    me = st.field_moments()
    T = float(osc.n_cycles) * 2 * np.pi

    def h(t: float) -> np.ndarray:
        return 0.5 * osc.delta * _SZ + osc.rabi * np.sin(np.pi * t / T) ** 2 * np.cos(t) * _SX
    ml = lindblad_source(LindbladGenerator(h, ()), np.diag([0.0, 1.0]).astype(complex), _SX, src.t, src.modes,
                         g).cumulants(2).moments()

    def summary(m: Any, third: Optional[tuple] = None) -> dict:
        a, N, M = complex(m.alpha[0]), float(np.real(m.normal[0, 0])), complex(m.pair[0, 0])
        out = {"alpha": [a.real, a.imag], "normal": N, "pair": [M.real, M.imag], "photons": abs(a) ** 2 + N,
               "squeezing": float(abs(M) - N)}
        if third is not None:
            out["kappa3"] = [complex(third[0]).real, complex(third[0]).imag]
            out["kappa21"] = [complex(third[1]).real, complex(third[1]).imag]
        return out
    kr = summary(mk, (cum.third(0), cum.third_mixed(0)))
    ex = summary(me, (st.third_cumulant(), st.third_cumulant_mixed()))

    def rel(a: Any, b: Any) -> float:
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.ndim:
            return float(np.hypot(*(a - b)) / max(float(np.hypot(*b)), _TINY))
        return float(abs(a - b) / max(abs(float(b)), _TINY))
    dev = {k: rel(kr[k], ex[k]) for k in ("alpha", "normal", "pair", "photons", "kappa3", "kappa21", "squeezing")}
    regr = max(abs(complex(ml.alpha[0]) - complex(mk.alpha[0])) / abs(complex(mk.alpha[0])),
               abs(complex(ml.normal[0, 0]) - complex(mk.normal[0, 0])) / abs(complex(mk.normal[0, 0])),
               abs(complex(ml.pair[0, 0]) - complex(mk.pair[0, 0])) / abs(complex(mk.pair[0, 0])))
    groups = {"moments_kernel_vs_exact": max(dev[k] for k in ("alpha", "normal", "pair", "photons")),
              "third_kernel_vs_exact": max(dev["kappa3"], dev["kappa21"]),
              "squeezing_kernel_vs_exact": dev["squeezing"], "regression_vs_kernel": float(regr)}
    passed = {k: bool(v <= tolv[k]) for k, v in groups.items()}
    return {"coupling": g, "n_fock": int(n_fock), "n_times": int(np.asarray(src.t).size), "kernel": kr, "exact": ex,
            "regression": summary(ml),
            "deviations": dev, "grouped": groups, "tolerances": tolv, "passed": passed, "agree": all(passed.values()),
            "deficit": float(anti_bunching_condition(cum, 0)["deficit"]),
            "top_fock_population": float(st.diagnostics.field_top_population)}

