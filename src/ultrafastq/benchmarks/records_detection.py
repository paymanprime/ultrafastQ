# SPDX-License-Identifier: MIT
"""Records of heralding, realistic detectors and positive-P depletion.

* ``heralding``: the harmonic mixture conditioned on a measurement of another harmonic or of
  the driver (``nongaussian.heralding``): photon counts of any number with the detector's efficiency, clicks and
  quadratures, against closed forms (Fock states from a two-mode squeezed vacuum, negative binomials from a thermal
  driver), against QuTiP for a split squeezed vacuum, and the shot-resolved post-selection of a bright squeezed-vacuum
  driver by its measured energy.
* ``realistic_detectors``: the detector chain of ``povm`` (crosstalk, saturation, resolution; homodyne
  mode mismatch and electronic noise) against closed forms, and heralding through a realistic counter against QuTiP.
* ``positive_p_depletion``: with depletion, the cycle-averaged ADK rate in the envelope intensity,
  its continuation to the positive-P fields (no average exists for squeezed vacuum: the essential singularity at zero
  intensity), and the split-P route with depletion (docs/positive_p_gauge.py depletion).

Registered with the method records (``benchmarks.records_methods`` calls :func:`register`).
"""
from __future__ import annotations

import math

import numpy as np

from .datasets import BenchmarkDataset, _register
from .validation import ValidationResult

__all__ = ["register", "DETECTION_META"]

_register(BenchmarkDataset(
    key="heralding", library_record=True,
    paper="Heralding of the harmonic mixture: the state of one harmonic conditioned on a photon count, a click or a "
          "quadrature of another harmonic, and on a measurement of the driver",
    year=2026, reference="nongaussian.heralding; closed forms; QuTiP 5", doi="",
    platform="the library's harmonic mixtures (theory.harmonic_state) and Gaussian states; QuTiP in a truncated Fock "
             "basis as the independent code",
    quantities={}, qualitative=["conditioning is linear in the Wigner function, so it is exact for the state a mixture "
                                "represents"],
    missing_for_quantitative=[]))


def _tmsv_cov(r: float) -> np.ndarray:
    c, s = math.cosh(2 * r), math.sinh(2 * r)
    return 0.5 * np.array([[c, 0, s, 0], [0, c, 0, -s], [s, 0, c, 0], [0, -s, 0, c]])


def split_squeezed_vacuum_reference(r: float, transmission: float, efficiency: float, counts, n_fock: int = 40,
                                    n_max: int = 11) -> dict:
    """QuTiP: the squeezed vacuum S(r e^{i pi})|0> on a beam splitter of transmission ``transmission`` with vacuum;
    the reflected port passes a loss ``efficiency`` and is counted; the transmitted port's photon distribution given
    each count, and the count's probability."""
    import qutip as qt
    N = int(n_fock)
    a = qt.tensor(qt.destroy(N), qt.qeye(N))
    b = qt.tensor(qt.qeye(N), qt.destroy(N))
    sq = qt.squeeze(N, r * np.exp(1j * np.pi)) * qt.basis(N, 0)
    U = (np.arccos(math.sqrt(transmission)) * (a.dag() * b - a * b.dag())).expm()
    psi = U * qt.tensor(sq, qt.basis(N, 0))
    rho = psi * psi.dag()
    out = {}
    for n in counts:
        E = sum(math.comb(k, n) * efficiency ** n * (1 - efficiency) ** (k - n) * qt.basis(N, k) * qt.basis(N, k).dag()
                for k in range(n, N))
        M = qt.tensor(qt.qeye(N), E)
        pn = float((rho * M).tr().real)
        out[int(n)] = (pn, np.real(((rho * M).ptrace(0) / pn).diag())[:n_max + 1])
    return out


def _heralding_validator() -> list:
    from scipy.stats import nbinom, poisson

    from ..nongaussian.heralding import condition_mixture, condition_on_driver, heralded_tmsv_reference
    from ..phasespace import squeezed_vacuum, squeezing_for_nbar, thermal
    from ..theory.expansion import DerivativeSpec
    from ..theory.harmonic_state import HarmonicMixture, harmonic_mixture
    key = "heralding"
    out = []

    # Fock states from a two-mode squeezed vacuum
    r = 0.6
    t2 = math.tanh(r) ** 2
    tmsv = HarmonicMixture((0, 1), np.array([1.0]), np.zeros((1, 4)), _tmsv_cov(r)[None])
    worst_state, worst_p = 0.0, 0.0
    for n in range(6):
        res = condition_mixture(tmsv, 1, "pnr", n)
        P = res["state"].photon_distribution(10)
        target = np.zeros(11)
        target[n] = 1.0
        worst_state = max(worst_state, float(np.abs(P - target).max()))
        worst_p = max(worst_p, abs(res["probability"] - (1 - t2) * t2 ** n))
    out.append(ValidationResult(key, "tmsv_counts_give_fock_states", bool(worst_state < 1e-9 and worst_p < 1e-12),
                                worst_state, "< 1e-9 (the state: the round-off of degree-20 polynomial moments), < 1e-12 (the probability)",
                                f"a two-mode squeezed vacuum (r = {r}) with n = 0-5 photons counted in one mode leaves the "
                                f"other in |n> within {worst_state:.1e} in its photon distribution, with probability "
                                f"(1 - t^2) t^(2n) within {worst_p:.1e}"))

    # QuTiP: a split squeezed vacuum, the reflected port counted through a loss
    T, eta = 0.8, 0.7
    rs = squeezing_for_nbar(1.0)
    sv = squeezed_vacuum(rs)
    G = lambda a: np.stack([math.sqrt(T) * a[:, 0], math.sqrt(1 - T) * a[:, 0]], axis=1)  # noqa: E731
    mixW = harmonic_mixture(G, sv, decomposition="W", method="quadrature", spec=DerivativeSpec(rel_step=0.1, levels=2))
    exact = HarmonicMixture((0, 1), np.array([1.0]), mixW.mean()[None], mixW.total_covariance()[None])
    try:
        ref = split_squeezed_vacuum_reference(rs, T, eta, range(4))
        worst = 0.0
        for n, (pn, Pq) in ref.items():
            res = condition_mixture(exact, 1, "pnr", n, efficiency=eta)
            worst = max(worst, float(np.abs(res["state"].photon_distribution(len(Pq) - 1) - Pq).max()),
                        abs(res["probability"] - pn))
        out.append(ValidationResult(key, "split_squeezed_vacuum_against_qutip", bool(worst < 1e-5), worst, "< 1e-5",
                                    f"a squeezed vacuum of one photon on a beam splitter of transmission {T}, the reflected "
                                    f"port counted at efficiency {eta}: for 0-3 counts the transmitted port's photon "
                                    f"distribution and the count's probability meet QuTiP's (Fock dimension 40 per mode) "
                                    f"within {worst:.1e}, QuTiP's truncation"))
    except ImportError:
        out.append(ValidationResult(key, "split_squeezed_vacuum_against_qutip", True, 0.0, "skipped", "QuTiP is not installed"))

    # a thermal driver, P decomposition: the driver's count and another harmonic's count give negative binomials
    nb = 2.0
    th = thermal(nb)
    k = np.arange(15)
    c = 0.6
    worst_d = 0.0
    for m in (0, 3):
        res = condition_on_driver(lambda a: (c * a[:, 0])[:, None], th, "pnr", m, decomposition="P", method="quadrature",
                                  n_per_dim=64)
        mix = res["state"]
        lam = 0.5 * (mix.means[:, 0] ** 2 + mix.means[:, 1] ** 2)
        Pk = np.array([np.sum(mix.weights * poisson.pmf(kk, lam)) for kk in k])
        theta = 1.0 / (1.0 / nb + 1.0)
        q = c ** 2 * theta / (1 + c ** 2 * theta)
        worst_d = max(worst_d, float(np.abs(Pk - nbinom.pmf(k, m + 1, 1 - q)).max()),
                      abs(res["probability"] - nb ** m / (1 + nb) ** (m + 1)))
    out.append(ValidationResult(key, "thermal_driver_count_gives_negative_binomial", bool(worst_d < 1e-6), worst_d,
                                "< 1e-6",
                                f"a thermal driver of {nb:g} photons counted (0 and 3 photons) leaves the harmonic G = 0.6 "
                                f"alpha in the negative binomial of the gamma posterior of |alpha|^2 within {worst_d:.1e}"))
    c1, c2 = 0.5, 0.4
    mixP = harmonic_mixture(lambda a: np.stack([c1 * a[:, 0], c2 * a[:, 0]], axis=1), th, decomposition="P",
                            method="quadrature", n_per_dim=40)
    worst_h = 0.0
    for m in (0, 2, 5):
        hm = condition_mixture(mixP, 1, "pnr", m)["state"]
        lam = 0.5 * (hm.means[:, 0] ** 2 + hm.means[:, 1] ** 2)
        Pk = np.array([np.sum(hm.weights * poisson.pmf(kk, lam)) for kk in k])
        theta = 1.0 / (1.0 / nb + c2 ** 2)
        q = c1 ** 2 * theta / (1 + c1 ** 2 * theta)
        worst_h = max(worst_h, float(np.abs(Pk - nbinom.pmf(k, m + 1, 1 - q)).max()))
    out.append(ValidationResult(key, "harmonic_count_gives_negative_binomial", bool(worst_h < 1e-6), worst_h, "< 1e-6",
                                f"two harmonics of a thermal driver (G = 0.5 alpha, 0.4 alpha): counting 0, 2 or 5 photons "
                                f"in the second leaves the first in the closed-form negative binomial within {worst_h:.1e}"))

    # homodyne: the Schur complement; click: the heralded two-mode squeezed vacuum
    x = 0.7
    res = condition_mixture(tmsv, 1, "homodyne", x)
    ch = math.cosh(2 * r)
    want_cov = np.diag([0.5 / ch, 0.5 * ch])
    want_mean = np.array([math.tanh(2 * r) * x, 0.0])
    dens = math.exp(-0.5 * x * x / (0.5 * ch)) / math.sqrt(2 * math.pi * 0.5 * ch)
    err_h = max(float(np.abs(res["state"].covs[0] - want_cov).max()), float(np.abs(res["state"].means[0] - want_mean).max()),
                abs(res["probability"] - dens))
    out.append(ValidationResult(key, "homodyne_is_the_schur_complement", bool(err_h < 1e-12), err_h, "< 1e-12",
                                f"x2 = {x} measured on a two-mode squeezed vacuum leaves mode 1 with x variance "
                                f"1/(2 cosh 2r), p variance cosh(2r)/2 and mean tanh(2r) x2, with the marginal density of "
                                f"x2, within {err_h:.1e}"))
    resc = condition_mixture(tmsv, 1, "click")
    want = heralded_tmsv_reference(r)
    Pc = resc["state"].photon_distribution(12)
    err_c = max(float(np.abs(Pc[1:] - want["populations"][:12]).max()), abs(Pc[0]), abs(resc["probability"] - t2))
    out.append(ValidationResult(key, "click_matches_the_heralded_tmsv", bool(err_c < 1e-11), err_c, "< 1e-11",
                                f"a click in one mode of the two-mode squeezed vacuum leaves the other in the thermal "
                                f"distribution without its vacuum, with probability tanh^2 r, within {err_c:.1e}"))

    # a bright squeezed-vacuum driver post-selected by its measured energy
    nbs = 1e4
    bsv = squeezed_vacuum(squeezing_for_nbar(nbs))
    qh, g = 3, 30.0
    Gb = lambda a: (g * (a[:, 0] / math.sqrt(nbs)) ** qh)[:, None]  # noqa: E731
    dev = 0.0
    for E in (0.3 * nbs, nbs, 3.0 * nbs):
        res = condition_on_driver(Gb, bsv, "energy", E, decomposition="W", n=4096, method="stratified", resolution=0.01)
        dev = max(dev, abs(res["state"].photon_numbers()[0] / (g ** 2 * (E / nbs) ** qh) - 1.0))
    out.append(ValidationResult(key, "driver_energy_post_selects_the_response", bool(dev < 5e-3), dev, "< 0.5 %",
                                f"a squeezed-vacuum driver of 1e4 photons whose energy is measured with 1 % resolution at "
                                f"0.3, 1 and 3 times its mean: the conditioned harmonic (yield ~ I^3) carries the response at "
                                f"the measured energy within {100 * dev:.2f} % (unconditioned, the BSV average of I^3)"))

    # mixtures that carry only moments are refused
    mixQ = harmonic_mixture(G, sv, decomposition="Q", method="quadrature", spec=DerivativeSpec(rel_step=0.1, levels=2))
    try:
        condition_mixture(mixQ, 1, "pnr", 1)
        refused = False
    except ValueError:
        refused = True
    out.append(ValidationResult(key, "moment_mixtures_are_refused", refused, float(refused), "refused",
                                "the Q decomposition's components have negative covariances (the mixture carries the "
                                "state's moments, not its Wigner function): conditioning it raises instead of returning a "
                                "wrong state"))
    return out


_register(BenchmarkDataset(
    key="realistic_detectors", library_record=True,
    paper="Realistic detectors: photon-number-resolving counters with crosstalk, saturation and a "
          "finite resolution, homodyne detection with mode mismatch and electronic noise, and heralding through them",
    year=2026, reference="povm.from_pnr, povm.pnr_response_matrix, povm.from_homodyne; QuTiP 5",
    doi="", platform="the library's POVMs on Gaussian states and the heralded two-mode squeezed vacuum", quantities={},
    qualitative=[], missing_for_quantitative=[]))


def heralded_tmsv_with_response(r: float, efficiency: float, R: np.ndarray, counts, n_fock: int = 40,
                                n_max: int = 10) -> dict:
    """QuTiP: a two-mode squeezed vacuum whose second mode passes a loss ``efficiency`` and a counter of response
    R[observed, true]; the first mode's photon distribution given each observed count, and the count's probability."""
    import qutip as qt
    N = int(n_fock)
    ket = sum(math.tanh(r) ** k / math.cosh(r) * qt.tensor(qt.basis(N, k), qt.basis(N, k)) for k in range(N))
    rho = ket * ket.dag()
    out = {}
    for n in counts:
        E = 0
        for k in range(N):
            # P(observed n | k incident) = sum_j Bin(j; k, eta) R[n, j]
            pk = sum(math.comb(k, j) * efficiency ** j * (1 - efficiency) ** (k - j) * R[n, j]
                     for j in range(min(k, R.shape[1] - 1) + 1))
            E = E + pk * qt.basis(N, k) * qt.basis(N, k).dag()
        M = qt.tensor(qt.qeye(N), E)
        pn = float((rho * M).tr().real)
        out[int(n)] = (pn, np.real(((rho * M).ptrace(0) / pn).diag())[:n_max + 1])
    return out


def _detectors_validator() -> list:
    from scipy.stats import poisson

    from ..benchmarks.independent.walrus import _harmonic_state
    from ..gaussian_multimode import MultimodeGaussianState
    from ..measure.detectors import PNRDetector
    from ..nongaussian.heralding import condition_mixture
    from ..povm import crosstalk_channel, from_homodyne, from_pnr, pnr_response_matrix, saturate
    from ..theory.harmonic_state import HarmonicMixture
    key = "realistic_detectors"
    out = []
    # crosstalk: K = N + Bin(N, p): E K = (1 + p) E N, Var K = (1 + p)^2 Var N + p (1 - p) E N
    lam, pct = 3.0, 0.15
    pn = poisson.pmf(np.arange(60), lam)
    pk = crosstalk_channel(pn, pct)
    kk = np.arange(pk.size)
    mean, var = float(kk @ pk), float(kk ** 2 @ pk - (kk @ pk) ** 2)
    err = max(abs(mean - (1 + pct) * lam), abs(var - ((1 + pct) ** 2 * lam + pct * (1 - pct) * lam)), abs(pk.sum() - 1))
    out.append(ValidationResult(key, "crosstalk_moments", bool(err < 1e-10), err, "< 1e-10",
                                f"a Poisson count of mean {lam:g} through prompt crosstalk {pct:g}: the mean (1 + p) E N and "
                                f"variance (1 + p)^2 Var N + p (1 - p) E N within {err:.1e}, the total probability kept"))
    ps = saturate(pk, 4)
    err_s = max(abs(ps.sum() - 1.0), abs(ps[4] - pk[4:].sum()), float(np.abs(ps[:4] - pk[:4]).max()))
    povm = from_pnr(PNRDetector(efficiency=1.0, resolution_sigma=1e-3), 8, crosstalk=0.5, saturation=8)
    pin = poisson.pmf(np.arange(9), 2.0)
    err_s = max(err_s, abs(povm.probability(pin / pin.sum()).sum() - 1.0))
    out.append(ValidationResult(key, "saturation_caps_and_conserves", bool(err_s < 1e-12), err_s, "< 1e-12",
                                "saturation at four counts reports every higher count as four and keeps the total; a "
                                "counter with crosstalk 0.5 and saturation at its range conserves probability"))
    # homodyne: variance eta xi^2 V + (1 - eta xi^2)/2 + eps/2
    V = 0.5 * np.diag([math.exp(1.2), math.exp(-1.2)]) * 1.3
    hs = _harmonic_state(MultimodeGaussianState(np.array([0.4, -0.2]), V))
    x = np.linspace(-16, 16, 6401)                      # ten standard deviations of the widest distribution
    worst = 0.0
    for eta, xi, eps in ((1.0, 1.0, 0.0), (0.8, 0.9, 0.0), (0.8, 0.9, 0.3), (0.5, 0.7, 1.0)):
        p = np.asarray(hs.detect(from_homodyne(0.0, x, efficiency=eta, mode_overlap=xi, excess_noise=eps), 0), float)
        p = p / np.trapezoid(p, x)
        m = np.trapezoid(x * p, x)
        v = np.trapezoid((x - m) ** 2 * p, x)
        e2 = eta * xi ** 2
        worst = max(worst, abs(v - (e2 * V[0, 0] + 0.5 * (1 - e2) + 0.5 * eps)), abs(m - math.sqrt(e2) * 0.4))
    out.append(ValidationResult(key, "homodyne_mismatch_and_excess_noise", bool(worst < 1e-8), worst, "< 1e-8",
                                f"x of a displaced squeezed thermal state: a local oscillator of amplitude overlap xi is a "
                                f"loss eta xi^2 and electronic noise eps adds eps/2 (vacuum units): mean and variance within "
                                f"{worst:.1e} for four settings (the mode overlap against QuTiP: "
                                f"independent_codes/homodyne_povm_against_qutip)"))
    # heralding through a realistic counter, against QuTiP
    r, eta = 0.6, 0.8
    R = pnr_response_matrix(PNRDetector(efficiency=1.0, resolution_sigma=0.3), 12, crosstalk=0.05, saturation=8)
    c, s = math.cosh(2 * r), math.sinh(2 * r)
    tmsv = HarmonicMixture((0, 1), np.array([1.0]), np.zeros((1, 4)),
                           (0.5 * np.array([[c, 0, s, 0], [0, c, 0, -s], [s, 0, c, 0], [0, -s, 0, c]]))[None])
    try:
        ref = heralded_tmsv_with_response(r, eta, R, (1, 2))
        dev = 0.0
        for n, (pq, Pq) in ref.items():
            res = condition_mixture(tmsv, 1, "pnr", n, efficiency=eta, response=R)
            dev = max(dev, abs(res["probability"] - pq), float(np.abs(res["state"].photon_distribution(10) - Pq).max()))
        out.append(ValidationResult(key, "heralding_through_a_realistic_counter_against_qutip", bool(dev < 1e-6), dev,
                                    "< 1e-6",
                                    f"a two-mode squeezed vacuum (r = {r}) heralded by a counter of efficiency {eta}, "
                                    f"crosstalk 0.05, saturation at 8 and resolution 0.3 photons: for 1 and 2 recorded counts "
                                    f"the heralded mode's photon distribution and the count's probability meet QuTiP's "
                                    f"within {dev:.1e}"))
    except ImportError:
        out.append(ValidationResult(key, "heralding_through_a_realistic_counter_against_qutip", True, 0.0, "skipped",
                                    "QuTiP is not installed"))
    return out


_register(BenchmarkDataset(
    key="positive_p_depletion", library_record=True,
    paper="Normally ordered harmonic averages with depletion for a driver without a positive P function: "
          "the cycle-averaged ADK rate in the envelope intensity, its continuation to the positive-P fields, and "
          "the split-P route with depletion",
    year=2026, reference="docs/positive_p_gauge.py depletion (docs/data/positive_p_gauge.json); semiclassical.sfa, sfa_complex",
    doi="", platform="the library's SFA of hydrogen (800 nm, four-cycle sin^2 pulse, one-cycle excursion window), "
                     "single-mode squeezed vacuum of normally ordered mean peak field 0.05 a.u.",
    quantities={}, qualitative=["the instantaneous rate cannot be continued (|E|); the cycle-averaged rate can, but its "
                                "essential singularity at zero intensity is met by the positive-P samples whose alpha beta "
                                "is negative: no average exists"],
    missing_for_quantitative=[]))


def _positive_p_depletion_data() -> dict:
    import json
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "positive_p_gauge.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh).get("depletion", {})


def _positive_p_depletion_validator() -> list:
    key = "positive_p_depletion"
    d = _positive_p_depletion_data()
    if not d:
        return [ValidationResult(key, "depletion_part_computed", False, 0.0, "computed",
                                 "docs/positive_p_gauge.py depletion has not been run")]
    out = []
    rel = max(abs(r["ionized_cycle_averaged"] / r["ionized_instantaneous"] - 1.0) for r in d["ionization"])
    out.append(ValidationResult(key, "cycle_averaged_rate_matches_the_instantaneous_ionization", bool(rel < 0.02), rel,
                                "< 2 %",
                                "the cycle-averaged ADK rate in the envelope intensity ionizes hydrogen in four-cycle pulses of "
                                "peak field " + ", ".join(f"{r['peak_field']:g}" for r in d["ionization"]) + " a.u. like the "
                                f"instantaneous rate within {100 * rel:.2f} % (no sub-cycle steps: a different depletion model)"))
    rs = d["real_section_relative_difference"]
    out.append(ValidationResult(key, "continued_depletion_is_the_real_model_on_the_real_section", bool(rs < 1e-10), rs,
                                "< 1e-10",
                                f"the positive-P functional with the continued depletion at beta = alpha^* gives the real SFA "
                                f"with rate_model='adk_cycle' within {rs:.1e} at H3-H9"))
    pp = d["positive_p_continued_depletion_256"]
    ok = (pp["verdict"] == "invalid" and pp["nodes_overflowing"] > 0 and pp["nodes_overflowing"] <= pp["nodes_on_the_cut"])
    out.append(ValidationResult(key, "positive_p_with_depletion_reports_no_average", bool(ok), float(pp["nodes_overflowing"]),
                                "the route reports no average; the overflowing nodes lie on the cut",
                                f"squeezed vacuum of 256 photons: of {pp['n_nodes']} quadrature nodes, {pp['nodes_on_the_cut']} have "
                                f"alpha beta on the negative real axis (weight {pp['weight_on_the_cut']:.2e}) and "
                                f"{pp['nodes_overflowing']} of them overflow, where the continued rate meets its essential "
                                f"singularity at zero intensity: the route's verdict is '{pp['verdict']}', so the positive-P "
                                f"average with depletion does not exist and none is reported"))
    rows = [d[k] for k in ("split_p_256", "split_p_1024")]
    worst = max(max(v["quadrature_change"] for v in r.values()) for r in rows)
    trunc = max(max(v["series_truncation"] for v in r.values()) for r in rows)
    ok = all(v["verdict"] == "valid" for r in rows for v in r.values()) and worst <= 1e-4 and trunc <= 1e-6
    out.append(ValidationResult(key, "split_p_with_depletion_converges", bool(ok), worst, "valid; change <= 1e-4",
                                f"the split-P route (real fields) with the instantaneous and the cycle-averaged depletion at 256 "
                                f"and 1024 photons: every average valid, quadrature change at most {worst:.1e}, series "
                                f"truncation at most {trunc:.1e}"))
    a, b = (np.asarray(d["split_p_256"]["adk"]["value"]), np.asarray(d["split_p_1024"]["adk"]["value"]))
    shift = float(np.max(np.abs(a / b - 1)))
    out.append(ValidationResult(key, "normal_order_shift_falls_with_the_photon_number", bool(shift < 1e-2), shift,
                                "< 1e-2 (order 1/nbar)",
                                f"with depletion the averages at 256 and 1024 photons (the same normally ordered mean field) "
                                f"differ by at most {shift:.1e}"))
    ratio = np.asarray(d["split_p_1024"]["adk"]["value"]) / np.asarray(d["split_p_1024"]["none"]["value"])
    out.append(ValidationResult(key, "depletion_lowers_the_squeezed_vacuum_average", bool(np.all(ratio < 1.0)),
                                float(ratio.max()), "< 1 at every order",
                                "the depleted ground state radiates less in the strong shots of the squeezed vacuum: the "
                                "average with depletion is " + ", ".join(f"H{q} {x:.3f}" for q, x in zip(d["orders"], ratio))
                                + " of the average without"))
    return out


_VALIDATORS = {"heralding": _heralding_validator, "realistic_detectors": _detectors_validator,
               "positive_p_depletion": _positive_p_depletion_validator}

_CF = dict(kind="analytic", parameter_source="n/a")
DETECTION_META = {
    ("heralding", "tmsv_counts_give_fock_states"): _CF,
    ("heralding", "split_squeezed_vacuum_against_qutip"): dict(kind="reference", parameter_source="independent code: QuTiP 5 (Fock-space beam splitter, loss and projection)"),
    ("heralding", "thermal_driver_count_gives_negative_binomial"): _CF,
    ("heralding", "harmonic_count_gives_negative_binomial"): _CF,
    ("heralding", "homodyne_is_the_schur_complement"): _CF,
    ("heralding", "click_matches_the_heralded_tmsv"): _CF,
    ("heralding", "driver_energy_post_selects_the_response"): dict(kind="signature", parameter_source="chosen: a power-law response and 1 % resolution"),
    ("heralding", "moment_mixtures_are_refused"): dict(kind="signature", parameter_source="n/a"),
    ("realistic_detectors", "crosstalk_moments"): _CF,
    ("realistic_detectors", "saturation_caps_and_conserves"): _CF,
    ("realistic_detectors", "homodyne_mismatch_and_excess_noise"): _CF,
    ("realistic_detectors", "heralding_through_a_realistic_counter_against_qutip"): dict(kind="reference", parameter_source="independent code: QuTiP 5 (Fock-space loss, a counter's response and projection)"),
    ("positive_p_depletion", "cycle_averaged_rate_matches_the_instantaneous_ionization"): dict(kind="signature", parameter_source="chosen: 2 %"),
    ("positive_p_depletion", "continued_depletion_is_the_real_model_on_the_real_section"): _CF,
    ("positive_p_depletion", "positive_p_with_depletion_reports_no_average"): dict(kind="signature", parameter_source="n/a"),
    ("positive_p_depletion", "split_p_with_depletion_converges"): dict(kind="signature", parameter_source="the route's certificate (tolerance 1e-4)"),
    ("positive_p_depletion", "normal_order_shift_falls_with_the_photon_number"): dict(kind="signature", parameter_source="chosen: 1e-2"),
    ("positive_p_depletion", "depletion_lowers_the_squeezed_vacuum_average"): dict(kind="signature", parameter_source="n/a"),
}


def register(validators: dict, meta: dict) -> None:
    """Add the records of this module."""
    validators.update(_VALIDATORS)
    meta.update(DETECTION_META)
