# SPDX-License-Identifier: MIT
"""Which route to the harmonic quantum state, and what the next-best one costs.

The library carries six ways of obtaining the quantum state of the
harmonics, each exact in a different corner:

``ensemble``
    the photon-statistics average over classical driver samples — exact
    for traced observables of a P-representable driver, wrong for joint
    driver–harmonic quantities;
``gaussian_expansion``
    the mean-plus-fluctuation expansion of the dipole correlation — needs
    a bright mean field and relative fluctuations small enough that the
    second order, which the first-order spectrum neglects, is a correction;
``linearized``
    the input–output transfer with minimal added noise — the cheapest
    route to a harmonic covariance, flagged as provisional;
``current_correlation``
    the connected current correlations of a many-electron state — the
    route for correlated media and finite chains, second order in the
    coupling;
``fock_exact``
    the conditional-displacement solution in a truncated Fock space —
    the only route to the joint distribution, limited to mean photon
    numbers the truncation can hold;
``conditioning``
    exact Fock conditioning of a joint state, for heralded and cat-state
    preparation.

Each carries a scope string; what has been missing is a single statement
of which applies to a given problem.  :func:`route_recommendation` encodes
the decision as data, :func:`hierarchy_report` runs every applicable route
on one problem and tabulates the deviations, and
:func:`markov_state_photonic` supplies the closed-form photonic state of
the Markov (short-memory) approximation together with its deviation from
the non-Markovian result — the analogue for the photonic state of the
approximation ladders of Lange and Madsen (Phys. Rev. A 111, 013113
(2025)) and of the multi-trajectory-Ehrenfest benchmark of Rivera-Dean
*et al.* (J. Chem. Theory Comput. 21, 283 (2025)).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

ROUTES = ("ensemble", "gaussian_expansion", "linearized", "current_correlation", "fock_exact", "conditioning")

OBSERVABLES = ("traced_spectrum", "harmonic_statistics", "joint_driver_harmonic", "harmonic_covariance",
               "conditioned_state")

#: Which routes can address which observable, before any parameter test.
_CAPABILITY = {
    "traced_spectrum": ("ensemble", "gaussian_expansion", "current_correlation", "fock_exact"),
    "harmonic_statistics": ("ensemble", "gaussian_expansion", "fock_exact"),
    "joint_driver_harmonic": ("fock_exact",),
    "harmonic_covariance": ("linearized", "current_correlation", "gaussian_expansion"),
    "conditioned_state": ("conditioning", "fock_exact"),
}


def route_recommendation(observable: str = "traced_spectrum", nbar: Optional[float] = None,
                         relative_fluctuation: Optional[float] = None, mean_field: bool = True,
                         correlated_medium: bool = False, n_emitters: int = 1,
                         n_max: int = 200) -> dict:
    """Recommended route for one problem, with the reasons the others fail.

    ``relative_fluctuation`` is the expansion ratio reported by
    :func:`hhg_spectrum_fluctuation`; ``mean_field`` is False for a
    zero-mean driver such as bright squeezed vacuum; ``n_max`` is the Fock
    truncation the caller can afford."""
    if observable not in OBSERVABLES:
        raise ValueError(f"observable must be one of {OBSERVABLES}")
    reasons, applicable = {}, []
    for r in _CAPABILITY[observable]:
        why = None
        if r == "gaussian_expansion":
            if not mean_field:
                why = "the expansion is around a mean field, which vanishes for this driver"
            elif relative_fluctuation is not None and relative_fluctuation > 0.3:
                why = f"the expansion ratio {relative_fluctuation:.2f} exceeds 0.3, so the neglected second order is not a correction"
        elif r == "fock_exact":
            if nbar is not None and nbar > 0.6 * n_max:
                why = f"a mean photon number of {nbar:.0f} does not fit a Fock truncation at {n_max}"
        elif r == "ensemble":
            if observable == "joint_driver_harmonic":
                why = "the ensemble treats the driver as a classical sample and factorizes the joint state"
        elif r == "current_correlation":
            if not correlated_medium:
                why = "the connected-correlation route is for a many-electron medium; for a single active electron it reduces to the coherent limit"
        if why is None:
            applicable.append(r)
        else:
            reasons[r] = why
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
    rec = next((r for r in order if r in applicable), None)
    return {"observable": observable, "recommended": rec, "applicable": applicable, "excluded": reasons,
            "n_emitters": int(n_emitters),
            "scale_with_emitters": bool(n_emitters > 1),
            "note": ("apply propagation.n_emitter_scaling to the single-emitter result; the coherence law governs the "
                     "photon statistics and must not be applied to the squeezing" if n_emitters > 1 else ""),
            "scope": "capability table plus parameter tests; the recommendation is the cheapest applicable route in the preference order"}


def _all_recommendations(**kw) -> dict:
    return {o: route_recommendation(o, **kw) for o in OBSERVABLES}


def decision_table(**kw) -> dict:
    """Recommended route for every observable under one set of conditions."""
    r = _all_recommendations(**kw)
    return {"rows": [{"observable": o, "recommended": v["recommended"], "applicable": v["applicable"],
                      "n_excluded": len(v["excluded"])} for o, v in r.items()],
            "complete": bool(all(v["recommended"] is not None for v in r.values())),
            "conditions": dict(kw)}


def hierarchy_report(medium, omega: float, orders: Sequence[int], E0: float, nbar: float = 25.0,
                     coupling: Optional[float] = None, n_max: int = 140, n_cycles: float = 4.0,
                     pts_per_cycle: int = 80, n_samples: int = 24) -> dict:
    """Run every route that applies to a bright coherent driver on one
    problem and tabulate the traced photon number per order.

    The pairwise deviations are the cross-check: routes that are all valid
    must agree inside the tolerance each documents."""
    from ..media import GasJet  # noqa: F401  (medium is passed in; import kept for the type hint in docs)
    from .fluctuation_operator import response_derivatives
    from .fock_sfa import driver_fock_vector
    orders = [int(q) for q in orders]
    d = response_derivatives(medium, E0, omega, orders, n_cycles=n_cycles, pts_per_cycle=pts_per_cycle)
    g = float(coupling) if coupling is not None else 1.0 / abs(d["alpha0"][0])
    drv = driver_fock_vector("coherent", nbar, n_max=n_max)
    rows = {}
    from .routes import run_route  # the routes run through the registry (qhhg.routes)
    exact = run_route("fock-sfa", d, drv, g, len(orders)).value
    rows["fock_exact"] = exact
    from ..states import GaussianState
    st = GaussianState.coherent(np.sqrt(nbar))
    ge = run_route("fluctuation-operator", medium, st, omega, orders, E0=E0,
                   n_cycles=n_cycles, pts_per_cycle=pts_per_cycle).extra["native"]
    rows["gaussian_expansion"] = g**2 * np.asarray(ge["spectrum"])
    en = run_route("ensemble-fixed-amplitude", medium, st, omega, orders, E0=E0, n_samples=n_samples,
                   n_cycles=n_cycles, pts_per_cycle=pts_per_cycle).extra["native"]
    rows["ensemble"] = g**2 * np.asarray(en["spectrum"])
    ref = rows["fock_exact"]
    dev = {k: float(np.max(np.abs(v / np.maximum(ref, 1e-300) - 1.0))) for k, v in rows.items()}
    return {"orders": orders, "photons": rows, "deviation_from_exact": dev, "nbar": float(nbar),
            "expansion_ratio": float(ge["expansion_ratio"]), "coupling": g,
            "consistent": bool(max(dev.values()) < 0.3),
            "recommendation": route_recommendation("traced_spectrum", nbar=nbar,
                                                   relative_fluctuation=ge["expansion_ratio"], n_max=n_max),
            "scope": "bright coherent driver; the three routes that apply are run on the same problem and referred to the exact one"}


def markov_state_photonic(coupling: float = 1.0, correlation_time: float = 0.0, omega: float = 1.0,
                          duration: float = 1.0, amplitude: float = 1.0) -> dict:
    """Photonic state of the Markov (short-memory) approximation and its
    deviation from the non-Markovian result.

    For an emitter whose current correlation decays exponentially,
    ``C(t,t') = A e^{−|t−t'|/τ}``, the emitted photon number at frequency
    ``Ω`` is ``n = g² A T · 2τ/(1 + Ω²τ²)``, while replacing the
    correlation by white noise of the same area (``Γ = 2Aτ`` with
    ``τ → 0``) gives ``n_M = g² Γ T``.  The ratio is therefore the closed
    form ``1/(1 + Ω²τ²)``: the Markov state is exact in the short-memory
    limit and overestimates the emission once the memory time reaches the
    inverse emitted frequency."""
    g, tau, T, A = float(coupling), float(correlation_time), float(duration), float(amplitude)
    n_markov = g**2 * (2.0 * A * tau) * T
    n_full = g**2 * A * T * 2.0 * tau / (1.0 + (float(omega) * tau) ** 2)
    ratio = float(1.0 / (1.0 + (float(omega) * tau) ** 2))
    return {"photons_markov": float(n_markov), "photons_full": float(n_full), "ratio": ratio,
            "closed_form_ratio": ratio, "memory_parameter": float(float(omega) * tau),
            "markov_valid": bool(float(omega) * tau < 0.1), "correlation_time": tau, "omega": float(omega),
            "scope": "exponentially correlated emitter current; the Markov limit keeps the area of the correlation and discards its width"}


def markov_scan(taus: Sequence[float], omega: float = 1.0, **kw) -> dict:
    """Markov deviation against the memory time."""
    rows = [markov_state_photonic(correlation_time=float(t), omega=omega, **kw) for t in taus]
    return {"correlation_time": np.asarray(taus, float), "ratio": np.array([r["ratio"] for r in rows]),
            "memory_parameter": np.array([r["memory_parameter"] for r in rows]),
            "monotonic": bool(np.all(np.diff([r["ratio"] for r in rows]) < 0))}
