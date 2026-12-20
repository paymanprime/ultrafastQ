# SPDX-License-Identifier: MIT
"""Questions on the quantum state of the harmonics.

Every question builds the :class:`ultrafastq.qhhg.harmonic_state.HarmonicState` of the scenario. Its inputs:
* the single-emitter response of the scenario's atom (SFA or 1D TDSE);
* the driver's phase-space state with ``photons_per_pulse`` photons (a scenario condition);
* the electron-harmonic ``coupling`` (an input). It sets the photon numbers; g2 of coherent components does not depend
  on it, but squeezing and entanglement do.

The questions then read one figure from that state.

**Routes.**
* ``harmonic-state-P``: the driver's P function, for coherent and thermal drivers. Every component is the coherent
  harmonic state of a classical driving field, which is exact at first order in the coupling.
* ``harmonic-state-W``: the Wigner function with the local normal-ordering correction, for squeezed drivers. It is the
  first Moyal term of each component's linearization; its remainder falls as 1/n^2 where the response is smooth over a
  vacuum cell of the driver.

**Uncertainty.**
* **statistical:** the central bootstrap interval of the figure over resampled mixture components. It is zero when
  every component is the same, as for a coherent driver.
* **numerical** (W route): the change of the figure when the finite-difference step of the local Jacobians is doubled.

**Validity.**
* The total state of the orders asked for must be physical: its covariance satisfies V + i Omega/2 >= 0. Locally
  corrected components need not be physical one by one (like a P function), only their mixture.
* The photon numbers of the orders asked for must be positive.
* A failed linearization makes the answer invalid instead of raising.
* The number of components: 16 on the W route, one on the P route (each component is exact there).

**Scope.** The linearized model does not deplete the driver, so it has no back-action. Conditioning the driver on a
harmonic therefore reweights a classical mixture; the quantum cat of the driver needs the back-action questions. The 3D TDSE enters through
the long runs (record ``quantum_driver_bunching``: the 3D TDSE of argon at 120 and 400 output samples per cycle).
"""
from __future__ import annotations

import math

import numpy as np

from ..scenario import Param
from ..uq import Contribution
from .core import Question, QuestionRoute, register_question, register_question_route, requirement

__all__ = ["harmonic_statistics_question", "harmonic_squeezing_question", "harmonic_entanglement_question",
           "conditioned_harmonic_state_question"]

_ROUTES = ("harmonic-state-P", "harmonic-state-W")
_DRIVERS = ("coherent", "thermal", "bsv", "bsv_schmidt", "amplitude_squeezed", "phase_squeezed")


def _choose_route(sc, vals, model):
    if sc.driver.kind in ("coherent", "thermal"):
        return ("harmonic-state-P", "the driver has a positive P function: coherent harmonic components, exact at first order in the coupling")
    return ("harmonic-state-W", "a squeezed driver has no positive P function: Wigner samples with the local normal-ordering correction")


def _build(sc, vals, orders, route, *, include_driver=False, rel_step=None):
    from ..qhhg.harmonic_state import HarmonicState
    from ..theory.expansion import DerivativeSpec
    dec = "P" if route.endswith("P") else "W"
    return HarmonicState.from_scenario(sc, tuple(orders), coupling=vals["coupling"], n=vals["n_samples"], method=vals["method"],
                                       rng=np.random.default_rng(vals["seed"]), decomposition=dec, pts_per_cycle=vals["pts_per_cycle"],
                                       include_driver=include_driver, spec=DerivativeSpec(rel_step=rel_step or 0.01))


def _subset(hs, idx):
    from ..qhhg.harmonic_state import HarmonicState
    from ..theory.harmonic_state import HarmonicMixture
    mx = hs.mixture
    w = mx.weights[idx]
    mix = HarmonicMixture(mx.orders, w / w.sum(), mx.means[idx], mx.covs[idx], dict(mx.meta))
    return HarmonicState(hs.orders, "mixture", mixture=mix, meta=dict(hs.meta))


def _bootstrap(hs, fn, vals):
    S = hs.mixture.weights.size
    rng = np.random.default_rng(vals["seed"] + 7919)
    reps = []
    for _ in range(int(vals["n_boot"])):
        try:
            v = float(fn(_subset(hs, rng.integers(0, S, S))))
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
            continue
        if np.isfinite(v):
            reps.append(v)
    if len(reps) < 10:
        return None
    a = 0.5 * (1 - vals["coverage"])
    return float(np.quantile(reps, a)), float(np.quantile(reps, 1 - a))


def _evaluate(sc, vals, route, orders, fn, *, include_driver=False, label=""):
    """The figure fn(state) with its budget, diagnostics and provenance (shared by the harmonic-state questions)."""
    hs = _build(sc, vals, orders, route, include_driver=include_driver)
    n = hs.photon_numbers()
    idx = [hs.orders.index(q) for q in orders]
    positive = bool(np.all(n[idx] > 0))
    blk = [k for i in idx for k in (2 * i, 2 * i + 1)]
    V = hs.mixture.total_covariance()[np.ix_(blk, blk)]
    Om = np.kron(np.eye(len(idx)), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    lam = float(np.linalg.eigvalsh(V + 0.5j * Om).min())
    physical = lam >= -1e-9 * max(1.0, float(np.trace(V)))
    unphys = int(hs.mixture.meta.get("unphysical_components", 0) or 0)
    # the W route asks for 16 components of the driver's Wigner function; a P-route mixture of coherent components is
    # exact at first order with any number (its sampling error is the bootstrap's), so its threshold is one component
    need = 1 if route.endswith("P") else 16
    diagnostics = {"physical_state": (lam, ">= 0 (V + i Omega/2)", bool(physical)),
                   "positive_photon_numbers": (float(np.min(n[idx])), "> 0", positive),
                   "components": (int(hs.mixture.weights.size), need, hs.mixture.weights.size >= need)}
    if not positive or not physical:
        return {"value": float("nan"), "contributions": (), "diagnostics": diagnostics, "verdict": "invalid",
                "validity_note": "the linearized state is not a physical state (non-positive photon numbers or a covariance violating the "
                                 "uncertainty relation): the response is not smooth over a vacuum cell of the driver at this photon number "
                                 "(raise photons_per_pulse or use orders with a smoother response)",
                "extra": {"photon_numbers": dict(zip(hs.orders, n.tolist()))}, "provenance": {"route": route}}
    value = float(fn(hs))
    contributions = []
    ci = _bootstrap(hs, fn, vals)
    if ci is not None:
        contributions.append(Contribution("mixture sampling", "statistical", max(value - ci[0], 0.0), max(ci[1] - value, 0.0),
                                          note=f"central {100 * vals['coverage']:.0f} % bootstrap interval over resampled components"))
    if route.endswith("W"):
        try:
            v2 = float(fn(_build(sc, vals, orders, route, include_driver=include_driver, rel_step=0.02)))
            if np.isfinite(v2):
                contributions.append(Contribution.symmetric("finite-difference step of the local Jacobians", "numerical", abs(v2 - value),
                                                            note="the figure with the step doubled (0.01 to 0.02 relative)"))
        except ValueError:
            pass
    note = ("the locally corrected components are not physical states one by one (like a P function), only their mixture is; "
            "the total state is physical" if route.endswith("W") else "")
    return {"value": value, "contributions": tuple(contributions), "diagnostics": diagnostics, "verdict": None, "validity_note": note,
            "extra": {"photon_numbers": dict(zip(hs.orders, n.tolist())), "decomposition": hs.meta.get("decomposition"), "state": hs,
                      "components_with_negative_covariance": unphys},
            "provenance": {"route": route, "n_samples": vals["n_samples"], "method": vals["method"], "seed": vals["seed"],
                           "pts_per_cycle": vals["pts_per_cycle"], "coupling": vals["coupling"], "figure": label}}


_COMMON = {
    "coupling": Param(float, None, bounds=(0.0, None), doc="electron-harmonic coupling (sets the photon numbers)"),
    "n_samples": Param(int, 64, bounds=(1, None)), "method": Param(str, "stratified", choices=("stratified", "mc", "quadrature")),
    "seed": Param(int, 0, bounds=(0, None)), "n_boot": Param(int, 200, bounds=(20, None)),
    "coverage": Param(float, 0.68, bounds=(0.5, 0.99)), "pts_per_cycle": Param(int, 200, bounds=(40, None)),
}
_REQ = (
    requirement("atomic target", lambda sc: sc.target.kind == "atom", "the harmonic state is built from a single-emitter atomic response"),
    requirement("single emitter", lambda sc: sc.medium is None, "a macroscopic medium needs the collective questions"),
    requirement("phase-space driver", lambda sc: sc.driver.kind in _DRIVERS,
                f"the driver needs a phase-space state ({', '.join(_DRIVERS)})"),
    requirement("photon number", lambda sc: sc.condition("photons_per_pulse") is not None,
                "state the driver's photon number as the scenario condition 'photons_per_pulse'"),
)
_MODELS = ("atom/sfa", "atom/tdse1d")
_EVIDENCE = ("harmonic_state", "liu2026", "spasibko2017")


def _stats_answer(sc, vals, route, model):
    q, other = vals["order"], vals["other_order"]
    orders = (q,) if other is None else (q, other)
    parts = _evaluate(sc, vals, route, orders, lambda h: h.g2(h.orders.index(q)), include_driver=vals["include_driver"], label="g2")
    if np.isfinite(parts["value"]):
        h = parts["extra"]["state"]
        i = h.orders.index(q)
        parts["extra"].update({"mandel_q": h.mandel_q(i), "photon_number": float(h.photon_numbers()[i])})
        if other is not None:
            parts["extra"]["g2_cross"] = h.g2(i, h.orders.index(other))
            parts["extra"]["cauchy_schwarz_ratio"] = h.cauchy_schwarz_ratio(i, h.orders.index(other))
        if vals["include_driver"]:
            parts["extra"]["g2_with_driver"] = h.g2(h.orders.index("driver"), i)
    parts["extra"].pop("state", None)
    return parts


def _detection(sc, vals):
    eff, ov, eps = vals["efficiency"], vals["mode_overlap"], vals["excess_noise"]
    if sc.detector is not None and sc.detector.kind == "homodyne":
        eff, ov, eps = sc.detector.param("efficiency"), sc.detector.param("mode_overlap"), sc.detector.param("excess_noise")
    return eff, ov, eps


def _squeezing_answer(sc, vals, route, model):
    q = vals["order"]
    eff, ov, eps = _detection(sc, vals)
    eta = eff * ov**2

    def recorded(h):
        i = h.orders.index(q)
        V = h.apply_loss(eta, [i]).quadrature_covariance(i) if eta < 1.0 else h.quadrature_covariance(i)
        return 10 * math.log10((np.linalg.eigvalsh(V).min() + 0.5 * eps) / 0.5)
    parts = _evaluate(sc, vals, route, (q,), recorded, label="recorded squeezing")
    if np.isfinite(parts["value"]):
        h = parts["extra"]["state"]
        V = h.quadrature_covariance(0)
        lam, U = np.linalg.eigh(V)
        parts["extra"].update({"ideal_squeezing_db": float(10 * math.log10(lam[0] / 0.5)), "antisqueezing_db": float(10 * math.log10(lam[1] / 0.5)),
                               "squeezed_quadrature_angle": float(math.atan2(U[1, 0], U[0, 0])), "effective_efficiency": eta,
                               "excess_noise": eps})
    parts["extra"].pop("state", None)
    return parts


def _entanglement_answer(sc, vals, route, model):
    q, other = vals["order"], vals["other_order"]
    eta = vals["efficiency"]

    def logneg(h):
        hh = h.apply_loss(eta) if eta < 1.0 else h
        return hh.entanglement(0, 1)["log_negativity_gaussian_reference"]
    parts = _evaluate(sc, vals, route, (q, other), logneg, label="log-negativity (Gaussian reference)")
    if np.isfinite(parts["value"]):
        h = parts["extra"]["state"]
        e = (h.apply_loss(eta) if eta < 1.0 else h).entanglement(0, 1)
        parts["extra"].update({"ppt_symplectic_eigenvalue": e["ppt_symplectic_eigenvalue"], "entangled_by_covariance": e["entangled_by_covariance"]})
        scope = "the covariance PPT criterion is sufficient, not necessary; the log-negativity is that of the Gaussian state with the same covariance"
        parts["validity_note"] = f"{parts['validity_note']}; {scope}" if parts.get("validity_note") else scope
    parts["extra"].pop("state", None)
    return parts


def _conditioned_answer(sc, vals, route, model):
    q, herald = vals["order"], vals["herald_order"]
    if q == herald:
        raise ValueError("the heralding order must differ from the order asked about")

    def condition(h):
        j = h.orders.index(herald)
        if vals["measurement"] == "homodyne":
            st, p = h.condition_on_quadrature(j, vals["outcome"], vals["theta"])
        elif vals["measurement"] == "vacuum":
            st, p = h.condition_on_vacuum(j, efficiency=vals["herald_efficiency"])
        else:
            st, p = h.condition_on_click(j, efficiency=vals["herald_efficiency"])
        return st, p

    def figure(h):
        st, _ = condition(h)
        i = st.orders.index(q)
        f = vals["figure"]
        if f == "g2":
            return st.g2(i)
        if f == "photon_number":
            return float(st.photon_numbers()[i])
        if f == "squeezing_db":
            return st.squeezing_db(i)
        return st.wigner_negativity(i)
    parts = _evaluate(sc, vals, route, (q, herald), figure, label=f"conditioned {vals['figure']}")
    if np.isfinite(parts["value"]):
        h = parts["extra"]["state"]
        st, p = condition(h)
        i = h.orders.index(q)
        unc = {"g2": h.g2(i), "photon_number": float(h.photon_numbers()[i]), "squeezing_db": h.squeezing_db(i)}.get(vals["figure"])
        parts["extra"].update({"herald_probability" if vals["measurement"] != "homodyne" else "outcome_density": p,
                               "unconditioned_value": unc, "measurement": vals["measurement"]})
        if vals["measurement"] == "click":
            # the click state is the signed mixture (rho - P0 rho|vacuum)/(1 - P0): its relative precision is ~1e-16/P_click
            prec = abs(parts["value"]) * 1e-15 / max(p, 1e-300)
            parts["contributions"] = tuple(parts["contributions"]) + (
                Contribution.symmetric("signed-mixture cancellation", "numerical", prec,
                                       note=f"(rho - P0 rho|vac)/(1 - P0) at herald probability {p:.2e}: relative precision 1e-15/P_click"),)
            parts["diagnostics"]["herald_probability"] = (p, ">= 1e-9", bool(p >= 1e-9))
    parts["extra"].pop("state", None)
    return parts


def _stats_certify(sc, vals, route, model, parts):
    """Convergence in the number of Wigner samples: g2 at half the samples within 5 % of the answer."""
    from ..uq.core import Certificate
    n = int(vals["n_samples"])
    half = _stats_answer(sc, {**vals, "n_samples": max(n // 2, 1)}, route, model)["value"]
    v = float(parts["value"])
    tol = 0.05 * abs(v)
    return (Certificate("n_samples", (max(n // 2, 1), n), (float(half), v), tol, bool(abs(v - half) <= tol)),), ()


harmonic_statistics_question = register_question(Question(
    name="harmonic_statistics", direction="harmonic_state",
    summary="photon statistics of a harmonic order (g2, Mandel Q; optionally across orders and with the driver)",
    answer=_stats_answer, certify=_stats_certify, choose_route=_choose_route, routes=_ROUTES, models=_MODELS, requires=_REQ,
    inputs={**_COMMON, "order": Param(int, None, bounds=(1, None)), "other_order": Param(int, None, optional=True, bounds=(1, None)),
            "include_driver": Param(bool, False)},
    evidence=_EVIDENCE, output="normally ordered g2 of the order (extras: Mandel Q, photon number, cross g2, Cauchy-Schwarz ratio, g2 with the driver)",
    units=""))

harmonic_squeezing_question = register_question(Question(
    name="harmonic_squeezing", direction="harmonic_state",
    summary="quadrature squeezing of a harmonic order as a homodyne detector records it",
    answer=_squeezing_answer, choose_route=_choose_route, routes=_ROUTES, models=_MODELS,
    requires=_REQ + (requirement("homodyne or ideal detection", lambda sc: sc.detector is None or sc.detector.kind == "homodyne",
                                 "squeezing is recorded by homodyne detection"),),
    inputs={**_COMMON, "order": Param(int, None, bounds=(1, None)), "efficiency": Param(float, 1.0, bounds=(1e-6, 1.0)),
            "mode_overlap": Param(float, 1.0, bounds=(1e-6, 1.0)), "excess_noise": Param(float, 0.0, bounds=(0.0, None))},
    evidence=_EVIDENCE, output="smallest recorded quadrature variance over the vacuum (dB; negative below the vacuum)", units="dB"))

harmonic_entanglement_question = register_question(Question(
    name="harmonic_entanglement", direction="harmonic_state",
    summary="entanglement between two harmonic orders (covariance PPT and the Gaussian-reference log-negativity)",
    answer=_entanglement_answer, choose_route=_choose_route, routes=_ROUTES, models=_MODELS, requires=_REQ,
    inputs={**_COMMON, "order": Param(int, None, bounds=(1, None)), "other_order": Param(int, None, bounds=(1, None)),
            "efficiency": Param(float, 1.0, bounds=(1e-6, 1.0))},
    evidence=_EVIDENCE, output="log-negativity of the Gaussian state with the two orders' covariance (natural log)", units="nats"))

conditioned_harmonic_state_question = register_question(Question(
    name="conditioned_harmonic_state", direction="harmonic_state",
    summary="a harmonic order conditioned on a measurement of another (click, vacuum or homodyne)",
    answer=_conditioned_answer, choose_route=_choose_route, routes=_ROUTES, models=_MODELS, requires=_REQ,
    inputs={**_COMMON, "order": Param(int, None, bounds=(1, None)), "herald_order": Param(int, None, bounds=(1, None)),
            "measurement": Param(str, "click", choices=("click", "vacuum", "homodyne")), "outcome": Param(float, 0.0),
            "theta": Param(float, 0.0), "herald_efficiency": Param(float, 1.0, bounds=(1e-6, 1.0)),
            "figure": Param(str, "g2", choices=("g2", "photon_number", "squeezing_db", "wigner_negativity"))},
    evidence=_EVIDENCE, output="the chosen figure of the conditioned order (extras: herald probability, unconditioned value)", units=""))


# ------------------------------------------------------------------------------------------- routes
_HARMONIC_STATE_ASSUMPTIONS = ("the coupling is linearized: the driver is not depleted, so there is no back-action and conditioning reweights a "
                   "classical mixture (the driver's quantum cat needs the back-action questions)",)
register_question_route(QuestionRoute(
    "harmonic-state-P", "the joint harmonic state from the driver's positive P function: coherent components, exact at first order in "
    "the coupling", drivers=("coherent", "thermal"), average="mixture", assumptions=_HARMONIC_STATE_ASSUMPTIONS,
    checks=("harmonic_state", "independent_codes")))
register_question_route(QuestionRoute(
    "harmonic-state-W", "the joint harmonic state from Wigner samples of the driver with the local normal-ordering correction "
    "(theory.expansion)", drivers=_DRIVERS, average="mixture", assumptions=_HARMONIC_STATE_ASSUMPTIONS,
    checks=("harmonic_state", "liu2026", "theory_core", "quantum_driver_bunching")))

