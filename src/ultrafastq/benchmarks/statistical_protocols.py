# SPDX-License-Identifier: MIT
"""Statistical protocols of the validation (plan, section 9).

**Multiplicity.**  A suite holds many statistical tests: the pulls of the reproductions of measured data, the
chi-squared criteria of their reproduction protocols, and the scores of registered predictions.  One threshold per test
lets a pattern of small p-values pass unnoticed, and a family of tests at 5 % each rejects some true models by chance.
:func:`suite_tests` collects the tests, each p-value with its assumption class (rule G16, :mod:`ultrafastq.expdata.pvalues`);
:func:`benjamini_hochberg` controls the false-discovery rate of a family and :func:`holm` its family-wise error rate;
:func:`multiplicity_report` applies Benjamini--Hochberg within each record and across the suite, and Holm to the
headline family (the goodness-of-fit and out-of-sample criteria of the protocols and the scored predictions).

**Coverage.**  An uncertainty the library reports is tested where the truth is known.  Each family below runs synthetic
experiments and compares the fraction of 68.3 and 95.4 % intervals that cover the truth with the nominal rate, within
three binomial standard errors (:func:`binomial_band`):

* :func:`coverage_prediction_scores`: the scoring rule of predictions, |pull| <= 1 and <= 2, with asymmetric budgets;
* :func:`coverage_bootstrap_spectrum`: the bootstrap interval of an ensemble spectrum against the exact moments of the
  intensity law, for independent (plain and importance) shots, and the stratified design the bootstrap cannot serve;
* :func:`coverage_node_certificate`: the premise of the node certificate of driver ensembles, on a clamped synthetic
  spectrum whose exact ensemble end is computed by quadrature;
* :func:`coverage_trajectory_errors`: the standard error of quantum-jump trajectories against the exact master equation.

The library record ``statistical_protocols`` runs them (:func:`coverage_tests`).

**Amendments.** :func:`amendment_log` lists the amendments of every reproduction protocol: the release, the change, the
reason, and whether the data had been seen. :func:`statistics_markdown` renders the multiplicity control, the amendment
log and the coverage families (``docs/statistical_protocols.md``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np

__all__ = ["StatTest", "benjamini_hochberg", "holm", "suite_tests", "multiplicity_report", "amendment_log", "binomial_band",
           "coverage_prediction_scores", "coverage_bootstrap_spectrum", "coverage_node_certificate",
           "coverage_trajectory_errors", "coverage_tests", "statistics_markdown", "COVERAGE_LEVELS"]

COVERAGE_LEVELS = (0.6827, 0.9545)


# ------------------------------------------------------------------------------------------------------ multiplicity
def benjamini_hochberg(p: Sequence[float], q: float = 0.05) -> dict:
    """Benjamini--Hochberg step-up procedure: the adjusted p-values (q-values) and the rejections at false-discovery
    rate ``q`` (valid for independent or positively dependent tests)."""
    p = np.asarray(p, float)
    m = p.size
    if m == 0:
        return {"adjusted": np.array([]), "rejected": np.array([], bool), "q": q}
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return {"adjusted": adj, "rejected": adj <= q, "q": q}


def holm(p: Sequence[float], alpha: float = 0.05) -> dict:
    """Holm's step-down procedure: adjusted p-values and rejections at family-wise error rate ``alpha`` (valid under any
    dependence between the tests)."""
    p = np.asarray(p, float)
    m = p.size
    if m == 0:
        return {"adjusted": np.array([]), "rejected": np.array([], bool), "alpha": alpha}
    order = np.argsort(p)
    stepped = np.minimum(p[order] * (m - np.arange(m)), 1.0)
    adj = np.empty(m)
    adj[order] = np.maximum.accumulate(stepped)
    return {"adjusted": adj, "rejected": adj <= alpha, "alpha": alpha}


@dataclass(frozen=True)
class StatTest:
    id: str                    # "record/check" or "prediction:<id8>"
    record: str
    kind: str                  # "pull" | "chi2" | "prediction"
    statistic: float           # the pull or the chi-squared value
    dof: Optional[int]
    p: object                  # expdata.pvalues.PValue
    headline: bool             # in the headline family (Holm)
    note: str = ""


def _two_sided(z: float) -> float:
    return float(math.erfc(abs(float(z)) / math.sqrt(2.0)))


def suite_tests(suite: Mapping, registry=None) -> list:
    """Every statistical test of a suite: the pulls of the reproductions of measured data (two-sided Gaussian p), the
    chi-squared criteria of the reproduction protocols (p from the chi-squared law with the criterion's degrees of
    freedom), and the scores of the registered predictions with a probabilistic budget (two-sided Gaussian p of the
    pull). A criterion without a p-value (a stated rule, such as an rms residual in decades) is not a test here, nor is
    the score of a prediction whose budget holds systematic or definition ranges alone: its rule compares the difference
    with those ranges, and the pull against the measurement's own uncertainty is no p-value of the prediction."""
    from scipy import stats

    from ..expdata.pvalues import PValue
    from .dashboard import evidence_class
    from .predictions import _sides, project_registry
    from .protocols import protocol_for_check
    out = []
    for r in suite["results"]:
        if evidence_class(r) != "RD":
            continue
        key = f"{r.benchmark}/{r.check}"
        prot = protocol_for_check(r.benchmark, r.check)
        crit = prot.criterion(r.check) if prot is not None else None
        if r.pull is not None and math.isfinite(float(r.pull)):
            out.append(StatTest(key, r.benchmark, "pull", float(r.pull), None,
                                PValue(_two_sided(r.pull), "iid_asymptotic", "Gaussian measurement errors"),
                                bool(crit is not None and crit.out_of_sample), crit.rule if crit is not None else ""))
        elif crit is not None and crit.kind in ("chi2", "p_value") and crit.dof:
            x = float(r.computed)
            out.append(StatTest(key, r.benchmark, "chi2", x, int(crit.dof),
                                PValue(float(stats.chi2.sf(x, int(crit.dof))), "iid_asymptotic",
                                       f"chi-squared law with {int(crit.dof)} degrees of freedom"),
                                bool(crit.goodness_of_fit or crit.out_of_sample), crit.rule))
    reg = registry if registry is not None else project_registry()
    for e in reg.entries():
        if not any(_sides(e["registration"].get("budget") or {})[:2]):         # ranges alone: no p-value
            continue
        for s in e.get("scores") or []:
            pull = s.get("pull")
            if pull is None or not math.isfinite(float(pull)):
                continue
            out.append(StatTest(f"prediction:{e['id'][:8]}", f"prediction:{e['registration']['question']}", "prediction", float(pull),
                                None, PValue(_two_sided(pull), "iid_asymptotic", "Gaussian budget and measurement errors"), True,
                                s.get("outcome", "")))
    return out


def multiplicity_report(suite: Mapping, q: float = 0.05, alpha: float = 0.05, registry=None) -> dict:
    """Benjamini--Hochberg within each record (its pulls) and across all tests of the suite, and Holm on the headline
    family; each with the adjusted p-values, the rejections and the smallest adjusted value."""
    tests = suite_tests(suite, registry)
    pv = np.array([t.p.value for t in tests])
    rep = {"n_tests": len(tests), "q": q, "alpha": alpha, "tests": tests}
    bh = benjamini_hochberg(pv, q)
    rep["suite"] = {"adjusted": {t.id: float(a) for t, a in zip(tests, bh["adjusted"])},
                    "discoveries": [t.id for t, rj in zip(tests, bh["rejected"]) if rj]}
    rep["by_record"] = {}
    for rec in sorted({t.record for t in tests if t.kind == "pull"}):
        sub = [t for t in tests if t.record == rec and t.kind == "pull"]
        b = benjamini_hochberg([t.p.value for t in sub], q)
        rep["by_record"][rec] = {"n": len(sub), "min_p": float(min(t.p.value for t in sub)), "min_adjusted": float(b["adjusted"].min()),
                                 "discoveries": [t.id for t, rj in zip(sub, b["rejected"]) if rj]}
    head = [t for t in tests if t.headline]
    h = holm([t.p.value for t in head], alpha)
    rep["headline"] = {"tests": [t.id for t in head], "adjusted": {t.id: float(a) for t, a in zip(head, h["adjusted"])},
                       "rejected": [t.id for t, rj in zip(head, h["rejected"]) if rj]}
    rep["min_p"] = float(pv.min()) if pv.size else float("nan")
    rep["min_suite_adjusted"] = float(bh["adjusted"].min()) if pv.size else float("nan")
    rep["min_headline_adjusted"] = float(h["adjusted"].min()) if head else float("nan")
    return rep


def amendment_log() -> list:
    """Every amendment of every reproduction protocol: protocol, release, change, reason, data seen."""
    from .protocols import PROTOCOLS
    return [{"protocol": name, "date": a.date, "change": a.change, "reason": a.reason, "data_seen": bool(a.data_seen)}
            for name, p in PROTOCOLS.items() for a in p.amendments]


# ------------------------------------------------------------------------------------------------------ coverage
def binomial_band(nominal: float, n: int, k: float = 3.0) -> float:
    """k binomial standard errors of an observed coverage around ``nominal`` with n trials."""
    return float(k * math.sqrt(nominal * (1.0 - nominal) / n))


def _verdict(hits, levels=COVERAGE_LEVELS, k: float = 3.0) -> dict:
    hits = np.asarray(hits, bool)                      # (n_trials, n_levels)
    n = hits.shape[0]
    obs = hits.mean(axis=0)
    rows = [{"nominal": float(c), "observed": float(o), "band": binomial_band(c, n, k), "within": bool(abs(o - c) <= binomial_band(c, n, k))}
            for c, o in zip(levels, obs)]
    return {"n_trials": int(n), "levels": rows, "passed": all(r["within"] for r in rows),
            "worst_deviation": float(max(abs(r["observed"] - r["nominal"]) for r in rows))}


def coverage_prediction_scores(budgets: Sequence[tuple] = ((1.0, 1.0, 1.0), (0.5, 1.5, 0.5), (0.3, 0.9, 1.0), (1.0, 1.0, 0.1)),
                               n_trials: int = 20000, seed: int = 0) -> dict:
    """The scoring rule of predictions (``predictions.score``) on synthetic outcomes: the truth lies off the prediction by
    a split-normal error with the budget's low and high statistical sides, and the measurement off the truth by a
    Gaussian error; |pull| <= 1 and <= 2 should hold at 68.3 and 95.4 %.  ``budgets``: (sigma_low, sigma_high,
    sigma_measurement)."""
    from .predictions import Measurement, score
    rng = np.random.default_rng(seed)
    out = {"cases": []}
    for sl, sh, sm in budgets:
        u = rng.uniform(size=n_trials)
        z = np.abs(rng.standard_normal(n_trials))
        e = np.where(u < sl / (sl + sh), -sl * z, sh * z)                 # split normal: sl below, sh above
        meas = e + sm * rng.standard_normal(n_trials)
        budget = {"contributions": [{"name": "sampling", "kind": "statistical", "low": sl, "high": sh}]}
        pulls = np.array([score(0.0, budget, Measurement(float(m), sm, sm, source="synthetic"))["pull"] for m in meas])
        v = _verdict(np.column_stack([np.abs(pulls) <= 1.0, np.abs(pulls) <= 2.0]))
        out["cases"].append({"sigma_low": sl, "sigma_high": sh, "sigma_measurement": sm, **v})
    out["passed"] = all(c["passed"] for c in out["cases"])
    out["worst_deviation"] = max(c["worst_deviation"] for c in out["cases"])
    return out


def coverage_bootstrap_spectrum(powers: Sequence[float] = (2.0, 6.0, 10.0),
                                designs: Sequence[tuple] = (("importance", "optimal"), ("importance", 3.0), ("plain", None), ("stratified", None)),
                                n_shots: int = 64, n_trials: int = 400, n_boot: int = 200, n_modes: float = 1.0, seed: int = 0) -> dict:
    """The bootstrap interval of an ensemble spectrum (``ensembles.estimators.estimate_spectrum``) on synthetic ensembles
    whose truth is exact: shots of a Gamma intensity law (single-mode BSV by default) and a shot 'spectrum' I^p, whose
    ensemble value is the law's moment E[I^p].  For each design (``designs``: method and importance scale, "optimal" for
    the variance-optimal scale of the highest power) the central 68.3 and 95.4 % bootstrap intervals are checked
    against the moment.  The pass criterion is the optimal importance design; the others are reported: the stratified
    design is run with the bootstrap forced (``design="iid"``) to show why it is refused."""
    from ..ensembles.estimators import GammaIntensityLaw, estimate_spectrum, optimal_kappa, sample_intensities
    law = GammaIntensityLaw(1.0, n_modes)
    p = np.asarray(powers, float)
    truth = law.moment(p)
    rng = np.random.default_rng(seed)
    out = {"cases": []}
    for method, scale in designs:
        kappa = optimal_kappa(law, float(p.max())) if scale == "optimal" else float(scale or 2.0)
        hits = []
        for _ in range(int(n_trials)):
            sh = sample_intensities(law, n_shots, method, rng=rng, kappa=kappa)
            S = sh.intensities[:, None] ** p[None, :]
            _, reps = estimate_spectrum(S, sh.weights, n_boot=n_boot, rng=rng, design="iid")
            hits.append([(np.quantile(reps, (1 - c) / 2, axis=0) <= truth) & (truth <= np.quantile(reps, (1 + c) / 2, axis=0))
                         for c in COVERAGE_LEVELS])
        hits = np.array(hits)                                # (trials, levels, powers)
        for j, pp in enumerate(p):
            out["cases"].append({"method": method, "scale": scale, "power": float(pp), "kappa": float(kappa), **_verdict(hits[:, :, j])})
    indep = [c for c in out["cases"] if c["method"] == "importance" and c["scale"] == "optimal"]
    out["passed"] = all(c["passed"] for c in indep)
    out["worst_deviation"] = max(c["worst_deviation"] for c in indep)
    return out


def _clamped_model(cap: float, span: float, fall: float):
    """A clamped synthetic single-shot spectrum: a flat plateau from H11 to the cutoff N_c(I) = 11 + span (1 - e^(-I/cap))
    (the cutoff saturates, as ground-state depletion clamps it) and a fall of ``fall`` dB per order beyond it."""
    def nc(I):
        return 11.0 + span * (1.0 - np.exp(-np.asarray(I, float) / cap))

    def inv(N):                                       # the intensity whose cutoff is N (N in (11, 11 + span))
        return -cap * np.log(1.0 - (np.asarray(N, float) - 11.0) / span)
    return nc, inv


def _ensemble_end(q, nodes, weights, nc, fall, threshold_db=-25.0) -> float:
    S = np.asarray(weights) @ (10.0 ** (np.where(q[None, :] <= nc(nodes)[:, None], 0.0, -fall * (q[None, :] - nc(nodes)[:, None])) / 10.0))
    db = 10.0 * np.log10(np.maximum(S / S.max(), 1e-300))
    return float(q[np.nonzero(db >= threshold_db)[0][-1]])


def _exact_end(q, law, nc, inv, span, fall, threshold_db=-25.0, n_u: int = 400) -> float:
    """The exact ensemble end: S(q) = P(N_c >= q) plus the fall of the shots whose cutoff lies within 30 orders below q,
    integrated in the probability variable (midpoint rule in u, no singularity at I = 0)."""
    S = np.empty(q.size)
    top = 11.0 + span
    for k, qq in enumerate(q):
        hi = inv(min(qq, top - 1e-9)) if qq > 11.0 else 0.0
        tail = float(law.sf(hi)) if qq < top else 0.0
        lo_n = min(max(qq - 150.0 / fall, 11.0), top - 1e-9)
        lo = inv(lo_n) if lo_n > 11.0 else 0.0
        u0, u1 = float(law.cdf(lo)), float(law.cdf(hi))
        if u1 > u0:
            u = u0 + (np.arange(n_u) + 0.5) / n_u * (u1 - u0)
            I = law.ppf(u)
            S[k] = tail + (u1 - u0) * float(np.mean(10.0 ** (-fall * np.maximum(qq - nc(I), 0.0) / 10.0)))
        else:
            S[k] = tail
    db = 10.0 * np.log10(np.maximum(S / S.max(), 1e-300))
    return float(q[np.nonzero(db >= threshold_db)[0][-1]])


def coverage_node_certificate(models: Sequence[tuple] = ((2.0, 100.0, 5.0), (1.0, 60.0, 2.0), (3.0, 120.0, 10.0)),
                              n_modes: Sequence[float] = (1.0, 2.0, 4.0), node_counts: Sequence[int] = (16, 24, 36, 54, 81, 122, 182, 273, 410, 615),
                              tolerance: float = 1.0) -> dict:
    """The premise of the node certificate of driver ensembles (``certificate_policy``: the -25 dB end moves by at most
    one order from n to 1.5n stratified nodes): on clamped synthetic spectra (``models``: cutoff scale, span, fall in
    dB per order) under Gamma intensity laws, with the exact ensemble end from quadrature, (i) does the change from n to
    1.5n nodes bound the error of the finer sum, and (ii) at the first refinement that meets the policy, is the remaining
    error within the policy's tolerance?  Nodes are the stratified quantiles (i + 1/2)/n of the law."""
    from ..ensembles.estimators import GammaIntensityLaw
    q = np.arange(11.0, 220.0, 0.05)
    rows, at_policy = [], []
    for cap, span, fall in models:
        nc, inv = _clamped_model(cap, span, fall)
        for M in n_modes:
            law = GammaIntensityLaw(1.0, M)
            exact = _exact_end(q, law, nc, inv, span, fall)
            ends = [_ensemble_end(q, law.ppf((np.arange(n) + 0.5) / n), np.full(n, 1.0 / n), nc, fall) for n in node_counts]
            first = None
            for a, b, n in zip(ends, ends[1:], node_counts[1:]):
                r = {"model": (cap, span, fall), "n_modes": M, "nodes": int(n), "end": b, "exact": exact, "change": abs(b - a),
                     "error": abs(b - exact)}
                r["bounded"] = r["error"] <= r["change"]
                rows.append(r)
                if first is None and r["change"] <= tolerance:
                    first = r
            at_policy.append(first if first is not None else {"model": (cap, span, fall), "n_modes": M, "nodes": None,
                                                               "change": float("nan"), "error": float("nan")})
    met = [r for r in at_policy if r["nodes"] is not None]
    frac = float(np.mean([r["bounded"] for r in rows]))
    worst = max((r["error"] for r in met), default=float("nan"))
    # a case that never meets the policy within the node range is reported as not converged, which is the policy working;
    # the premise fails only when a certificate is issued (the change met the tolerance) while the error exceeds it
    return {"steps": rows, "at_policy": at_policy, "fraction_bounded": frac, "worst_error_at_policy": float(worst),
            "n_met": len(met), "n_cases": len(at_policy), "tolerance": tolerance,
            "passed": bool(met and worst <= tolerance)}


def coverage_trajectory_errors(n_seeds: int = 40, n_trajectories: int = 100, dt: float = 0.0125, t_max: float = 2.0) -> dict:
    """The standard error of quantum-jump trajectories (``open_systems.evolve_trajectories``) against the exact master
    equation of a driven, decaying two-level atom (the library's superoperator propagation): mean +- 1 and 2 standard
    errors should cover the excited population at 68.3 and 95.4 %, over independent seeds and four times; the
    first-order time-step bias of the jump scheme is part of what is tested."""
    from ..open_systems import LindbladGenerator, decay, evolve, evolve_trajectories
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], complex)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], complex)
    sz = np.diag([1.0, -1.0]).astype(complex)
    pe = np.diag([1.0, 0.0]).astype(complex)
    gen = LindbladGenerator(0.25 * sz + 1.0 * sx, (decay(1.0, sm),))
    t = np.arange(0.0, t_max + 1e-12, dt)
    psi0 = np.array([1.0, 0.0], complex)
    exact = np.real(evolve(gen, np.outer(psi0, psi0.conj()), t, backend="superoperator", observables={"pe": pe}).expect["pe"])
    times = (0.5, 1.0, 1.5, 2.0)
    idx = [int(round(x / dt)) for x in times]
    hits = []
    for s in range(int(n_seeds)):
        mc = evolve_trajectories(gen, psi0, t, n_trajectories=n_trajectories, observables={"pe": pe}, seed=1000 + s)
        m = np.real(mc.expect["pe"])[idx]
        se = np.real(mc.sampling_error["standard_error"]["pe"])[idx]
        hits += [[abs(m[j] - exact[i]) <= se[j], abs(m[j] - exact[i]) <= 2 * se[j]] for j, i in enumerate(idx)]
    return {**_verdict(np.array(hits)), "times": list(times), "n_seeds": int(n_seeds), "n_trajectories": int(n_trajectories), "dt": dt}


def coverage_tests(fast: bool = False) -> dict:
    """Every coverage family; ``fast`` runs a quarter of the trials (for tests)."""
    k = 0.25 if fast else 1.0
    return {"prediction_scores": coverage_prediction_scores(n_trials=int(20000 * k)),
            "bootstrap_spectrum": coverage_bootstrap_spectrum(n_trials=int(400 * k)),
            "node_certificate": coverage_node_certificate(),
            "trajectory_errors": coverage_trajectory_errors(n_seeds=max(int(40 * k), 10))}


def statistics_markdown(suite: Mapping) -> str:
    """``docs/statistical_protocols.md``: the multiplicity control of the suite, the amendment log of the reproduction
    protocols, and the coverage checks of the record ``statistical_protocols`` as the suite ran them."""
    rep = multiplicity_report(suite)
    lines = ["# Statistical protocols", "",
             "Generated by `ultrafastq.benchmarks.statistical_protocols.statistics_markdown` from the validation suite, the "
             "reproduction protocols and the prediction registry; do not edit.", "",
             "## Multiplicity", "",
             f"{rep['n_tests']} statistical tests: the pulls of the reproductions of measured data, the chi-squared criteria of their "
             f"protocols and the scored predictions. Benjamini-Hochberg at q = {rep['q']:g} across the suite: "
             f"{len(rep['suite']['discoveries'])} discoveries (smallest adjusted p {rep['min_suite_adjusted']:.3f}; smallest p "
             f"{rep['min_p']:.3f}). Holm at alpha = {rep['alpha']:g} on the headline family ({len(rep['headline']['tests'])} tests): "
             f"{len(rep['headline']['rejected'])} rejections (smallest adjusted p {rep['min_headline_adjusted']:.3f}).", "",
             "| Test | Kind | Statistic | p | BH-adjusted | Headline (Holm-adjusted) |", "|---|---|---|---|---|---|"]
    for t in rep["tests"]:
        stat = f"{t.statistic:+.2f}" if t.kind != "chi2" else f"{t.statistic:.2f} ({t.dof} dof)"
        hl = f"{rep['headline']['adjusted'][t.id]:.3f}" if t.id in rep["headline"]["adjusted"] else "—"
        lines.append(f"| `{t.id}` | {t.kind} | {stat} | {t.p.value:.3f} | {rep['suite']['adjusted'][t.id]:.3f} | {hl} |")
    lines += ["", "Within each record (Benjamini-Hochberg over its pulls):", ""]
    lines += [f"- `{rec}`: {v['n']} pulls, smallest p {v['min_p']:.3f}, smallest adjusted {v['min_adjusted']:.3f}, "
              f"{len(v['discoveries'])} discoveries" for rec, v in rep["by_record"].items()]
    lines += ["", "## Amendments of the reproduction protocols", "", "| Protocol | Release | Change | Reason | Data seen |", "|---|---|---|---|---|"]
    lines += [f"| {a['protocol']} | {a['date']} | {a['change']} | {a['reason']} | {'yes' if a['data_seen'] else 'no'} |" for a in amendment_log()]
    cov = [r for r in suite["results"] if r.benchmark == "statistical_protocols"]
    if cov:
        lines += ["", "## Coverage of the library's uncertainties", "",
                  "Synthetic experiments with an exact truth (the record `statistical_protocols`).", ""]
        for r in cov:
            lines += [f"### `{r.check}`: {'passed' if r.passed else 'not passed'}", "", f"- Criterion: {r.expected}.",
                      f"- Value: {r.computed:.4g}.", f"- Detail: {r.detail}.", ""]
    return "\n".join(lines).rstrip("\n") + "\n"
