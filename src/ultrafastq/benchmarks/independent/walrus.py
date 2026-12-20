# SPDX-License-Identifier: MIT
"""Independent-code (IC) comparisons with The Walrus: multimode Gaussian photon statistics of the library's engines.

``benchmarks/external.py`` already compares the Gaussian core (symplectic eigenvalues, mean photon numbers,
log-negativity, the loss channel, single-mode photon-number probabilities) with The Walrus. This module compares the
library's OTHER engines that produce multimode Gaussian-state photon or click statistics, each against The Walrus (Gupt,
Izaac & Quesada, JOSS 4, 1705 (2019)):

1. ``compare_twin_beam_heralding`` -- joint photon-number probabilities of lossy twin beams.  Library:
   ``hhg_click_statistics.heralded_interorder_stats`` (binomially thinned TMSV ladder) and the QSHHG route
   ``qshhg_sidebands.projective_state_engineering(..., "fock_herald")`` on a ``sideband_modes`` network.  The Walrus:
   ``thewalrus.quantum.probabilities`` (hafnians of the mixed two-mode state).
2. ``compare_click_probabilities`` -- threshold (click) detection.  Library: joint click patterns of the 4-mode
   resonant-HHG combs by the ``qhhg.HarmonicState`` measurement chain (``condition_on_click`` /
   ``condition_on_vacuum`` with detector efficiency, ``vacuum_probability``), and the click-number distribution of a
   4-detector multiplexed array (``povm.from_click_detector`` through ``HarmonicState.detect``, and
   ``hhg_click_statistics.click_histogram``).  The Walrus: ``thewalrus.threshold_detection_prob`` (loop Torontonian).
3. ``compare_photon_number_moments`` -- photon-number covariance and g2.  Library:
   ``gaussian_multimode.intensity_covariance`` and ``cross_g2``, ``HarmonicState.g2_matrix`` (Wick fourth moments),
   ``hhg_click_statistics.gaussian_photon_statistics`` and ``gaussian_counting_statistics``, and
   ``bsv_source.g2_and_modenumber`` on ``bogoliubov_evolve`` states.  The Walrus: ``photon_number_covmat``,
   ``photon_number_mean_vector``, ``photon_number_moment``.
4. ``compare_fock_conditioning`` -- displaced states conditioned on photon numbers or clicks (loop hafnians).
   Library: ``qed.harmonic_conditioning.condition_on_harmonic`` (Fock projection n = 0, 1),
   ``nongaussian.heralding.herald_click`` (bucket click on several idlers), read out by
   ``nongaussian.witnesses.photon_number_distribution``; ``HarmonicState.condition_on_vacuum`` /
   ``condition_on_click`` read out by ``HarmonicState.photon_distribution``.  The Walrus: ``probabilities`` and
   ``density_matrix_element`` (loop hafnians).

The library has no hafnian or Torontonian of its own: every library number here comes from its closed forms,
Gaussian conditioning (Schur complements, signed Gaussian mixtures), Wigner-overlap quadrature or Fock conversion of
single-mode Gaussians, so the comparisons are between independent algorithms.  Where a library routine returns a
conditional quantity, the joint probability is formed as (outcome probability returned by the library) x
(conditional distribution returned by the library); a joint click pattern is the product of the outcome probabilities
the library returns for successive measurements (the chain rule).  No photon-counting or click formula is written
here on the library side.

States (all built by the library):

* resonant comb -- ``resonant_hhg_entangler.entangled_harmonic_state`` (orders 11-17, coupling_pair 0.6,
  coupling_coherent 0.8): pure, displaced, rank-one pair matrix (one squeezed supermode), mean photon numbers
  0.55 / 0.44 / 0.23 / 0.07;
* multipath comb -- ``multipath_harmonic_state`` (3 time slices, chirp 5e-6, coupling_pair 0.8, coupling_coherent 0.8):
  rank-3 pair matrix (Takagi values 1.10 / 0.19 / 0.017), displaced by the diagonal-channel amplitudes alpha_q of the
  base model (``multipath_harmonic_state`` uses ``coupling_coherent``);
* Mollow-pair comb -- ``mollow_pair_state`` (twin-beam comb, zero mean); seeded lossy SU(1,1) output --
  ``su11_interferometer.seeded_su11_state``; BSV -- ``bsv_source.bogoliubov_evolve`` of a ``schmidt_spectrum``;
  twin beams; the driver-harmonic state ``qed.joint_driver_harmonic_state``; QSHHG ``sideband_modes`` networks.

Convention mapping (verified by every comparison below; a deliberately mis-ordered conversion is reported as a
control in ``compare_photon_number_moments``): the library orders quadratures (x1, p1, x2, p2, ...) with
a = (x + i p)/sqrt2 and vacuum covariance 1/2; The Walrus orders (x1, x2, ..., p1, p2, ...) with hbar = 2,
a = (x + i p)/(2 sqrt(hbar/2)) and vacuum covariance 1.  Hence mu_W = sqrt2 P mu, V_W = 2 P V P^T with P the
xpxp -> xxpp permutation (``benchmarks.external.xpxp_to_walrus``), and every call passes hbar=2.  Photon-number and
click statistics are invariant under the global conjugation p -> -p, so these comparisons fix the ordering and the
scalings but not the sign of p.  Detector efficiency eta is the pure-loss channel on the detected mode on both sides
(library: ``efficiency`` arguments, ``apply_loss``, binomial thinning; The Walrus: ``symplectic.loss``).

The Walrus compiles its numba kernels on first use: the loop Torontonian (``numba_ltor``, compiled with parallel=True)
takes about 12-20 s, once per process (:func:`warm_up_thewalrus` times it).  The validator of the library record
``independent_codes`` runs every comparison of :data:`CHECKS` (``benchmarks.independent``).
"""
from __future__ import annotations

import itertools
import time

import numpy as np

COMB_ORDERS = (11, 13, 15, 17)

__all__ = ["CHECKS", "compare_twin_beam_heralding", "compare_click_probabilities", "compare_photon_number_moments",
           "compare_fock_conditioning", "resonant_comb", "multipath_comb", "warm_up_thewalrus"]


# ------------------------------------------------------------------------------------------------ helpers


def _walrus():
    """(thewalrus, thewalrus.quantum, thewalrus.symplectic), or None when The Walrus is not installed."""
    try:
        import thewalrus
        import thewalrus.quantum as twq
        import thewalrus.symplectic as tws
    except ImportError:
        return None
    return thewalrus, twq, tws


def _to_walrus(state):
    """Library MultimodeGaussianState -> (mu, cov) in The Walrus convention (xxpp, hbar = 2)."""
    from ultrafastq.benchmarks.external import xpxp_to_walrus
    return xpxp_to_walrus(state.mean, state.cov)


def _harmonic_state(state, orders=None):
    """The library's ``qhhg.HarmonicState`` holding one Gaussian component equal to ``state`` (both representations
    use interleaved quadratures with vacuum covariance 1/2, so mean and covariance are copied unchanged)."""
    from ultrafastq.qhhg.harmonic_state import HarmonicState
    from ultrafastq.theory.harmonic_state import HarmonicMixture
    orders = tuple(range(state.n_modes)) if orders is None else tuple(orders)
    mix = HarmonicMixture(orders, np.ones(1), np.asarray(state.mean, float)[None, :].copy(),
                          np.asarray(state.cov, float)[None, :, :].copy(), {"source": "MultimodeGaussianState"})
    return HarmonicState.from_mixture(mix)


def _lossy(mu, cov, etas, tws):
    """The Walrus pure-loss channel with transmissivity etas[k] on mode k."""
    for k, eta in enumerate(etas):
        if eta < 1.0:
            mu, cov = tws.loss(mu, cov, float(eta), k, hbar=2)
    return mu, cov


def resonant_comb(coupling_pair: float = 0.6, coupling_coherent: float = 0.8):
    """The 4-mode resonant-HHG comb (orders 11-17) of ``entangled_harmonic_state``: pure, displaced, rank-one."""
    from ultrafastq.resonant_hhg_entangler import entangled_harmonic_state
    return entangled_harmonic_state(COMB_ORDERS, coupling_pair=coupling_pair, coupling_coherent=coupling_coherent)["state"]


def multipath_comb(n_time_slices: int = 3, chirp: float = 5e-6, coupling_pair: float = 0.8,
                   coupling_coherent: float = 0.8):
    """The rank-3 multipath comb of ``multipath_harmonic_state``, displaced by its diagonal channel
    (``coupling_coherent``, the amplitudes of ``entangled_harmonic_state`` at the same pump).  Returns (state, Takagi
    values of the pair matrix)."""
    from ultrafastq.resonant_hhg_entangler import multipath_harmonic_state
    mp = multipath_harmonic_state(COMB_ORDERS, n_time_slices=n_time_slices, chirp=chirp, coupling_pair=coupling_pair,
                                  coupling_coherent=coupling_coherent)
    return mp["state"], np.asarray(mp["rank"]["takagi_values"], float)


def warm_up_thewalrus() -> dict:
    """Trigger The Walrus's numba compilation (loop Torontonian, hafnian recursions) on a 2-mode state, timed."""
    tw = _walrus()
    if tw is None:
        return {"available": False}
    thewalrus, twq, tws = tw
    s = tws.two_mode_squeezing(0.3, 0.0)
    mu, cov = np.array([0.2, 0.1, -0.1, 0.3]), s @ s.T
    t0 = time.perf_counter()
    thewalrus.threshold_detection_prob(mu, cov, np.array([1, 0]), hbar=2)
    t1 = time.perf_counter()
    twq.probabilities(mu, cov, 3, hbar=2)
    twq.density_matrix_element(mu, cov, [1, 0], [1, 0], hbar=2)
    t2 = time.perf_counter()
    return {"available": True, "loop_torontonian_s": t1 - t0, "hafnians_s": t2 - t1}


# ------------------------------------------------------------------------------- 1. twin-beam heralding


def compare_twin_beam_heralding(cases=((0.6, 1.0, 1.0), (0.6, 0.7, 0.5), (0.9, 0.55, 0.8)), heralds=(0, 1, 2, 3, 4),
                                cutoff: int = 12, sideband_gain: float = 0.5, sideband_eta: float = 0.8,
                                sideband_cutoff: int = 20) -> dict:
    """Joint photon-number probabilities P(n_A, n_B = h) of lossy twin beams.

    Library: ``heralded_interorder_stats(r, h, eta_a, eta_b)`` returns the herald probability P(n_B = h) and the
    conditional distribution P(n_A | h) of a TMSV with binomial losses (closed-form ladder, n_max = 60, truncation
    weight tanh^(2*61) r < 1e-18); the joint is their product.  The Walrus: the lossy TMSV built with its own
    ``symplectic.two_mode_squeezing`` and ``loss``, and ``quantum.probabilities`` (hafnians of the mixed state).

    QSHHG: ``projective_state_engineering(net, "fock_herald")`` on a vacuum-seed network with ONE lower sideband
    (seed--sideband pair an exact TMSV, the documented scope) against The Walrus on the network's own state
    (``sideband_modes(...)["state"]``, loss ``sideband_eta`` on the seed, reduced to seed and sideband).

    Deviations (absolute; probabilities are <= 1):
    * ``joint_probability``: max over cases, h in ``heralds`` and n_A < ``cutoff`` of |P_lib(n_A, h) - P_TW(n_A, h)|;
    * ``herald_probability``: max over cases and h of |P_lib(n_B = h) - P_TW(n_B = h)| (The Walrus marginal of B);
    * ``qshhg_single_sideband_joint`` / ``qshhg_single_sideband_herald``: the same for the QSHHG route.

    ``control_swapped_arm_losses`` (not a criterion): the joint-probability deviation when The Walrus applies the two
    losses to the wrong arms, the size of error a mislabelled arm would produce.

    ``refuses_three_lower_sidebands`` (part of the pass criterion): the default three-lower-sideband network, where the
    seed is also amplified by the other two sidebands, is not a TMSV pair, and the route must refuse it.
    ``three_lower_sidebands`` reports the network's heralded seed mean from The Walrus against its closed form, and the
    ladder's mean the route returned."""
    tw = _walrus()
    if tw is None:
        return {"available": False}
    _, twq, tws = tw
    from ultrafastq.hhg_click_statistics import heralded_interorder_stats
    from ultrafastq.qshhg_sidebands import projective_state_engineering, sideband_modes
    t0 = time.perf_counter()
    dev_joint = dev_herald = 0.0
    control = None
    for r, eta_a, eta_b in cases:
        s = tws.two_mode_squeezing(float(r), 0.0)
        mu, cov = _lossy(np.zeros(4), s @ s.T, (eta_a, eta_b), tws)
        p_ab = np.real(twq.probabilities(mu, cov, cutoff, hbar=2))                   # p_ab[n_A, n_B]
        p_b = np.real(twq.probabilities(*twq.reduced_gaussian(mu, cov, [1]), cutoff, hbar=2))
        p_swap = None
        if eta_a != eta_b:          # control: the losses applied to the wrong arms
            p_swap = np.real(twq.probabilities(*_lossy(np.zeros(4), s @ s.T, (eta_b, eta_a), tws), cutoff, hbar=2))
            control = 0.0 if control is None else control
        for h in heralds:
            o = heralded_interorder_stats(float(r), int(h), eta_a=float(eta_a), eta_b=float(eta_b), n_max=60)
            joint = np.asarray(o["p_conditional"])[:cutoff] * o["herald_probability"]
            dev_joint = max(dev_joint, float(np.max(np.abs(joint - p_ab[:, h]))))
            dev_herald = max(dev_herald, abs(float(o["herald_probability"]) - float(p_b[h])))
            if p_swap is not None:
                control = max(control, float(np.max(np.abs(joint - p_swap[:, h]))))

    def qshhg_rows(net):
        mu, cov = _to_walrus(net["state"])
        mu, cov = tws.loss(mu, cov, float(sideband_eta), 0, hbar=2)                  # detector efficiency on the seed
        p_sb = np.real(twq.probabilities(*twq.reduced_gaussian(mu, cov, [0, 1]), sideband_cutoff, hbar=2))
        p_b = np.real(twq.probabilities(*twq.reduced_gaussian(mu, cov, [1]), sideband_cutoff, hbar=2))
        n = np.arange(sideband_cutoff)
        rows = []
        for h in heralds:
            o = projective_state_engineering(net, "fock_herald", herald_sideband=1, herald_n=int(h),
                                             eta=float(sideband_eta), n_max=60)
            cond_lib = np.asarray(o["seed_p_conditional"])
            cond_ref = p_sb[:, h] / p_b[h]
            rows.append({"h": int(h),
                         "joint_dev": float(np.max(np.abs(cond_lib[:sideband_cutoff] * o["herald_probability"] - p_sb[:, h]))),
                         "herald_dev": abs(float(o["herald_probability"]) - float(p_b[h])),
                         "tv_conditional": float(0.5 * np.sum(np.abs(cond_lib[:sideband_cutoff] - cond_ref))),
                         "seed_mean_library": float(np.sum(np.arange(cond_lib.size) * cond_lib)),
                         "seed_mean_thewalrus": float(np.sum(n * cond_ref)),
                         "thewalrus_mass_below_cutoff": float(np.sum(cond_ref))})
        return rows

    single = qshhg_rows(sideband_modes(float(sideband_gain), orders=(13,), kinds=["lower"]))
    net3 = sideband_modes(float(sideband_gain), orders=(11, 13, 15))                 # the default: three lower sidebands
    try:
        projective_state_engineering(net3, "fock_herald", herald_sideband=1, herald_n=1, eta=float(sideband_eta), n_max=60)
        refused = False
    except ValueError:
        refused = True
    mu3, cov3 = _to_walrus(net3["state"])
    mu3, cov3 = tws.loss(mu3, cov3, float(sideband_eta), 0, hbar=2)
    p3 = np.real(twq.probabilities(*twq.reduced_gaussian(mu3, cov3, [0, 1]), sideband_cutoff, hbar=2))
    gain = float(np.prod(np.cosh(np.asarray(net3["couplings"])[1:]) ** 2))
    n = np.arange(sideband_cutoff)
    three = [{"h": int(h), "seed_mean_thewalrus": float(np.sum(n * p3[:, h]) / np.sum(p3[:, h])),
              "seed_mean_closed_form": float(sideband_eta * (gain * (h + 1) - 1.0)),      # |h> amplified by gain G, then loss
              "seed_mean_tmsv_ladder": float(sideband_eta * h)}                           # without the gain: the error it guards against
             for h in heralds]
    dev = {"joint_probability": dev_joint, "herald_probability": dev_herald,
           "qshhg_single_sideband_joint": max(r["joint_dev"] for r in single),
           "qshhg_single_sideband_herald": max(r["herald_dev"] for r in single)}
    tol = 1e-12
    return {"available": True, **dev, "max": float(max(dev.values())), "tolerance": tol,
            "passed": bool(max(dev.values()) < tol and refused), "control_swapped_arm_losses": control,
            "refuses_three_lower_sidebands": refused,
            "three_lower_sidebands": {
                "rows": three,
                "summary": ("in a network with other sidebands coupled to the seed, the heralded seed is further amplified "
                            "(The Walrus agrees with the closed form eta (G (h + 1) - 1)), so the TMSV ladder (mean eta h) is "
                            "wrong at O(1); projective_state_engineering('fock_herald') refuses such networks")},
            "definitions": {"joint_probability": "max |P_lib(n_A, h) - P_TW(n_A, h)|, n_A < cutoff, h in heralds",
                            "herald_probability": "max |P_lib(n_B = h) - P_TW(n_B = h)|",
                            "qshhg_single_sideband_*": "the same for projective_state_engineering('fock_herald') on a "
                                                       "one-lower-sideband sideband_modes network"},
            "parameters": {"cases (r, eta_A, eta_B)": [tuple(map(float, c)) for c in cases], "heralds": list(heralds),
                           "cutoff": cutoff, "library n_max": 60, "sideband_gain": sideband_gain,
                           "sideband_eta (seed detector)": sideband_eta, "sideband_cutoff": sideband_cutoff,
                           "refused network": "sideband_modes(gain, orders=(11, 13, 15)): three lower sidebands"},
            "wall_time_s": time.perf_counter() - t0}


# ------------------------------------------------------------------------------- 2. click probabilities


def _click_chain(hs, pattern, eta: float) -> float:
    """P(click pattern) from the library's sequential measurements: each mode in turn is measured (click or no
    click, detector efficiency eta) by ``condition_on_click`` / ``condition_on_vacuum``, which return the conditioned
    rest and the outcome probability; the last mode by ``apply_loss`` and ``vacuum_probability``."""
    p, cur = 1.0, hs
    for c in pattern[:-1]:
        cur, pk = cur.condition_on_click(0, efficiency=eta) if c else cur.condition_on_vacuum(0, efficiency=eta)
        p *= pk
    last = cur.apply_loss(eta, [0]) if eta < 1.0 else cur
    p0 = last.vacuum_probability([0])
    return p * ((1.0 - p0) if pattern[-1] else p0)


def _multiplexed_reference(mu1, cov1, n_detectors: int, eta: float, thewalrus, tws) -> np.ndarray:
    """The Walrus: one mode (mu1, cov1) and n_detectors - 1 vacua, loss eta on the signal, a balanced DFT
    n_detectors-port, then threshold_detection_prob of every pattern summed by its number of clicks."""
    n = int(n_detectors)
    mu, cov = np.zeros(2 * n), np.eye(2 * n)
    mu[[0, n]] = mu1
    cov[np.ix_([0, n], [0, n])] = cov1
    mu, cov = tws.loss(mu, cov, float(eta), 0, hbar=2)
    j = np.arange(n)
    s = tws.interferometer(np.exp(2j * np.pi * np.outer(j, j) / n) / np.sqrt(n))
    mu, cov = s @ mu, s @ cov @ s.T
    pk = np.zeros(n + 1)
    for pat in itertools.product((0, 1), repeat=n):
        pk[sum(pat)] += float(np.real(thewalrus.threshold_detection_prob(mu, cov, np.array(pat), hbar=2)))
    return pk


def compare_click_probabilities(comb_etas=(1.0, 0.6), multipath_eta: float = 0.8, n_detectors: int = 4,
                                multiplexed_eta: float = 0.7, multiplexed_modes=(0, 2), n_max_histogram: int = 60) -> dict:
    """Threshold-detector (click) probabilities against The Walrus's loop Torontonian.

    (a) Joint click patterns of the 4-mode resonant comb (detector efficiencies ``comb_etas``) and of the displaced
    rank-3 multipath comb (``multipath_eta``), all 16 patterns.  Library: ``_click_chain`` on the comb's
    ``HarmonicState``.  The Walrus: loss eta on every mode, ``threshold_detection_prob``.
    (b) Click-number distribution P(k), k = 0..4, of one comb mode split onto ``n_detectors`` on/off detectors.
    Library: ``HarmonicState.detect(povm.from_click_detector(ClickDetector(efficiency=eta), 4), mode)`` (Fock
    distribution of the mode by ``gaussian_to_fock``, binomial thinning, ``measure.multiplexed_clicks``) and
    ``hhg_click_statistics.click_histogram(P(n), 4, efficiency=eta)`` with P(n) from
    ``HarmonicState.photon_distribution(mode, n_max_histogram)``.  The Walrus: ``_multiplexed_reference`` (balanced
    4-port, 16 Torontonians); its input P(n), n <= 40, from ``probabilities`` of the mode is also compared.

    Truncation of (b): both library routes act on P(n) truncated at a finite photon number.  ``detect`` raises its
    cutoff until the dropped weight w is <= 1e-10 and returns sum_k P(k) = 1 - w (the dropped photons are missing,
    mostly from the all-click bin); ``click_histogram`` renormalizes.  Either way |P_lib(k) - P_true(k)| <= w/(1 - w),
    so (b) is tested on the excess over the dropped weight, which is reported per mode.

    Deviations (absolute): ``comb_patterns`` and ``multipath_patterns`` = max over patterns |P_lib - P_TW| (and the
    relative ``*_relative`` = max |P_lib / P_TW - 1|); ``multiplexed_povm`` and ``multiplexed_histogram`` = max over k
    and modes |P_lib(k) - P_TW(k)| (raw), ``*_excess`` = the same minus w/(1 - w) of that route and mode (criterion);
    ``multiplexed_input_photon_distribution`` = max over n <= 40 |P_lib(n) - P_TW(n)| of the detected modes."""
    tw = _walrus()
    if tw is None:
        return {"available": False}
    thewalrus, twq, tws = tw
    from ultrafastq.hhg_click_statistics import click_histogram
    from ultrafastq.measure import ClickDetector
    from ultrafastq.povm.adapters import from_click_detector
    t0 = time.perf_counter()
    comb = resonant_comb()
    mpath, takagi = multipath_comb()
    patterns = list(itertools.product((0, 1), repeat=comb.n_modes))
    dev, sums = {}, {}

    def patterns_dev(state, eta, key):
        hs = _harmonic_state(state, COMB_ORDERS)
        mu, cov = _lossy(*_to_walrus(state), [eta] * state.n_modes, tws)
        lib = np.array([_click_chain(hs, p, eta) for p in patterns])
        ref = np.array([float(np.real(thewalrus.threshold_detection_prob(mu, cov, np.array(p), hbar=2))) for p in patterns])
        dev[key] = max(dev.get(key, 0.0), float(np.max(np.abs(lib - ref))))
        dev[key + "_relative"] = max(dev.get(key + "_relative", 0.0), float(np.max(np.abs(lib / ref - 1.0))))
        sums[f"{key}_eta{eta}"] = {"library": float(lib.sum()), "thewalrus": float(ref.sum()),
                                   "smallest_probability": float(ref.min())}

    for eta in comb_etas:
        patterns_dev(comb, float(eta), "comb_patterns")
    patterns_dev(mpath, float(multipath_eta), "multipath_patterns")

    povm = from_click_detector(ClickDetector(efficiency=float(multiplexed_eta)), int(n_detectors))
    for key in ("multiplexed_povm", "multiplexed_povm_excess", "multiplexed_histogram", "multiplexed_histogram_excess",
                "multiplexed_input_photon_distribution"):
        dev[key] = 0.0
    dropped = {}
    for name, state in (("resonant", comb), ("multipath", mpath)):
        hs = _harmonic_state(state, COMB_ORDERS)
        mu, cov = _to_walrus(state)
        for m in multiplexed_modes:
            mu1, cov1 = twq.reduced_gaussian(mu, cov, [m])
            ref = _multiplexed_reference(mu1, cov1, n_detectors, multiplexed_eta, thewalrus, tws)
            p_povm = np.asarray(hs.detect(povm, m), float)
            w_povm = max(1.0 - float(np.sum(p_povm)), 0.0)                 # weight dropped by detect's truncation
            pn, w_hist = hs.photon_distribution(m, int(n_max_histogram))
            p_hist = np.asarray(click_histogram(pn, int(n_detectors), efficiency=float(multiplexed_eta))["pk"], float)
            d_povm, d_hist = float(np.max(np.abs(p_povm - ref))), float(np.max(np.abs(p_hist - ref)))
            dev["multiplexed_povm"] = max(dev["multiplexed_povm"], d_povm)
            dev["multiplexed_histogram"] = max(dev["multiplexed_histogram"], d_hist)
            dev["multiplexed_povm_excess"] = max(dev["multiplexed_povm_excess"], d_povm - w_povm / (1.0 - w_povm))
            dev["multiplexed_histogram_excess"] = max(dev["multiplexed_histogram_excess"], d_hist - w_hist / (1.0 - w_hist))
            p_ref_n = np.real(twq.probabilities(mu1, cov1, 41, hbar=2))
            dev["multiplexed_input_photon_distribution"] = max(dev["multiplexed_input_photon_distribution"], float(
                np.max(np.abs(hs.photon_distribution(m, 40)[0] - p_ref_n))))
            dropped[f"{name}_mode{m}"] = {"detect": w_povm, "click_histogram": float(w_hist)}
    criteria = ("comb_patterns", "multipath_patterns", "multiplexed_povm_excess", "multiplexed_histogram_excess",
                "multiplexed_input_photon_distribution")
    worst = float(max(dev[k] for k in criteria))
    w_max = max(max(v.values()) for v in dropped.values())
    tol = 1e-12
    return {"available": True, **dev, "max": worst, "tolerance": tol,
            "passed": bool(worst < tol and w_max <= 1e-10), "normalization": sums,
            "dropped_photon_weight": dropped,
            "definitions": {"comb_patterns / multipath_patterns": "max over the 16 patterns |P_lib - P_TW| (absolute); "
                                                                "*_relative: max |P_lib / P_TW - 1|",
                            "multiplexed_povm / multiplexed_histogram": "max over k = 0..4 and modes |P_lib(k) - P_TW(k)| "
                                                                        "(raw, includes the truncation)",
                            "multiplexed_*_excess": "raw deviation minus w/(1 - w), w the photon-number weight that "
                                                    "route dropped for that mode (criterion; w <= 1e-10 required)",
                            "multiplexed_input_photon_distribution": "max over n <= 40 |P_lib(n) - P_TW(n)| "
                                                                     "(HarmonicState.photon_distribution)"},
            "parameters": {"comb": "entangled_harmonic_state(orders 11-17, coupling_pair 0.6, coupling_coherent 0.8)",
                           "comb_etas": list(map(float, comb_etas)),
                           "multipath": "multipath_harmonic_state(3 slices, chirp 5e-6, coupling_pair 0.8) displaced by "
                                        "the entangled_harmonic_state amplitudes (coupling_coherent 0.8)",
                           "multipath_takagi_values": takagi.tolist(), "multipath_eta": multipath_eta,
                           "n_detectors": n_detectors, "multiplexed_eta": multiplexed_eta,
                           "multiplexed_modes": list(multiplexed_modes), "n_max_histogram": n_max_histogram},
            "wall_time_s": time.perf_counter() - t0}


# ------------------------------------------------------------------------------- 3. photon-number moments


def compare_photon_number_moments(bsv_gain: float = 1.2, bsv_modes: int = 5) -> dict:
    """Photon-number covariance Cov(n_i, n_j) and normalized correlations g2(i, j) of library sources.

    States: the resonant comb after unequal detection losses (0.7, 0.75, 0.8, 0.85; displaced, mixed), the displaced
    multipath comb, the seeded lossy SU(1,1) output (r1 0.6, phi 0.4, seed 0.8+0.3i, unbalance 1.4, internal 0.85,
    detection 0.7) and the Mollow-pair comb (orders 11, 13; coupling_pair 0.6).  Library: ``intensity_covariance``,
    ``cross_g2`` (all pairs and autos), ``HarmonicState.g2_matrix`` (Wick fourth moments), per-mode
    ``gaussian_photon_statistics`` and ``gaussian_counting_statistics`` (variance and g2).  Total-beam g2 of BSV:
    ``g2_and_modenumber(n_k, convention)`` against the ``bogoliubov_evolve`` state of the same ``schmidt_spectrum``
    (degenerate beam; one arm of the twin beam).

    The Walrus: ``photon_number_covmat``, ``photon_number_mean_vector`` and ``photon_number_moment``:
    g2(i, j) = <n_i n_j>/(<n_i><n_j>) for i != j and (<n_i^2> - <n_i>)/<n_i>^2 for i = j; total-beam
    g2 = (<N^2> - <N>)/<N>^2 with <N^2> = sum_ij Cov(n_i, n_j) + <N>^2.

    Deviations (relative): ``covariance`` = max |C_lib - C_TW| / max |C_TW| per state; ``g2_*`` = max |g2_lib / g2_TW - 1|;
    ``single_mode_variance`` = max |Var_lib / Var_TW - 1|.  ``control_unpermuted_ordering`` (not a criterion): the
    covariance deviation when The Walrus is given the library state scaled to hbar = 2 but without the xpxp -> xxpp
    permutation -- the size of error a convention slip would produce."""
    tw = _walrus()
    if tw is None:
        return {"available": False}
    _, twq, _tws = tw
    from ultrafastq.bsv_source.source import bogoliubov_evolve, g2_and_modenumber, schmidt_spectrum
    from ultrafastq.gaussian_multimode import cross_g2, intensity_covariance
    from ultrafastq.hhg_click_statistics import gaussian_counting_statistics, gaussian_photon_statistics
    from ultrafastq.resonant_hhg_entangler import mollow_pair_state
    from ultrafastq.su11_interferometer.advanced import seeded_su11_state
    t0 = time.perf_counter()
    states = {"resonant_comb_lossy": resonant_comb().loss([0.7, 0.75, 0.8, 0.85]),
              "multipath_comb": multipath_comb()[0],
              "seeded_su11": seeded_su11_state(0.6, 0.4, seed=0.8 + 0.3j, unbalance=1.4, eta_internal=0.85,
                                               eta_detection=0.7),
              "mollow_pair_comb": mollow_pair_state((11, 13), coupling_pair=0.6)["state"]}
    keys = ("covariance", "g2_cross_g2", "g2_harmonic_state", "single_mode_variance", "single_mode_g2")
    dev = {k: 0.0 for k in keys}
    per_state, control = {}, 0.0
    for name, st in states.items():
        n = st.n_modes
        mu, cov = _to_walrus(st)
        c_ref = np.asarray(twq.photon_number_covmat(mu, cov, hbar=2), float)
        nbar = np.asarray(twq.photon_number_mean_vector(mu, cov, hbar=2), float)
        second = np.array([[float(np.real(twq.photon_number_moment(mu, cov, {i: 1, j: 1} if i != j else {i: 2}, hbar=2)))
                            for j in range(n)] for i in range(n)])
        g2_ref = (second - np.diag(nbar)) / np.outer(nbar, nbar)
        c_lib = intensity_covariance(st)
        g2_lib = np.array([[cross_g2(st, i, j)["g2_cross"] for j in range(n)] for i in range(n)])
        g2_hs = _harmonic_state(st).g2_matrix()
        var_gps, var_gcs, g2_gps, g2_gcs = [], [], [], []
        for i in range(n):
            g = gaussian_photon_statistics(st.reduced_single(i))
            red = st.reduced([i])
            c = gaussian_counting_statistics({"cov": red.cov, "alpha": complex(red.mean[0], red.mean[1]) / np.sqrt(2.0)})
            var_gps.append(g["var_n"]), var_gcs.append(c["variance"]), g2_gps.append(g["g2"]), g2_gcs.append(c["g2"])
        d = {"covariance": float(np.max(np.abs(c_lib - c_ref)) / np.max(np.abs(c_ref))),
             "g2_cross_g2": float(np.max(np.abs(g2_lib / g2_ref - 1.0))),
             "g2_harmonic_state": float(np.max(np.abs(g2_hs / g2_ref - 1.0))),
             "single_mode_variance": float(max(np.max(np.abs(np.array(var_gps) / np.diag(c_ref) - 1.0)),
                                               np.max(np.abs(np.array(var_gcs) / np.diag(c_ref) - 1.0)))),
             "single_mode_g2": float(max(np.max(np.abs(np.array(g2_gps) / np.diag(g2_ref) - 1.0)),
                                         np.max(np.abs(np.array(g2_gcs) / np.diag(g2_ref) - 1.0))))}
        for k in keys:
            dev[k] = max(dev[k], d[k])
        per_state[name] = {**d, "mean_photon_numbers": nbar.tolist(), "g2_thewalrus": g2_ref.tolist()}
        # control: the hbar = 2 scaling without the xpxp -> xxpp permutation
        c_bad = np.asarray(twq.photon_number_covmat(np.sqrt(2.0) * st.mean, 2.0 * st.cov, hbar=2), float)
        control = max(control, float(np.max(np.abs(c_lib - c_bad)) / np.max(np.abs(c_ref))))
    sp = schmidt_spectrum(float(bsv_gain), pump_sigma=1.0, phasematch_sigma=0.4, n_modes=int(bsv_modes))
    bsv = {}
    dev["bsv_total_g2"] = 0.0
    for conv in ("degenerate", "twin_beam"):
        st = bogoliubov_evolve(sp["r_k"], kind=conv)
        if conv == "twin_beam":
            st = st.reduced(list(range(0, st.n_modes, 2)))            # one arm: the signal of every Schmidt pair
        mu, cov = _to_walrus(st)
        c = np.asarray(twq.photon_number_covmat(mu, cov, hbar=2), float)
        n_tot = float(np.sum(twq.photon_number_mean_vector(mu, cov, hbar=2)))
        g2_ref = (c.sum() + n_tot**2 - n_tot) / n_tot**2
        lib = g2_and_modenumber(sp["n_k"], conv)
        bsv[conv] = {"g2_library": lib["g2"], "g2_thewalrus": float(g2_ref), "n_total_library": lib["n_total"],
                     "n_total_thewalrus": n_tot}
        dev["bsv_total_g2"] = max(dev["bsv_total_g2"], abs(lib["g2"] / g2_ref - 1.0), abs(lib["n_total"] / n_tot - 1.0))
    tol = 1e-12
    return {"available": True, **dev, "max": float(max(dev.values())), "tolerance": tol,
            "passed": bool(max(dev.values()) < tol), "control_unpermuted_ordering": control,
            "per_state": per_state, "bsv": bsv,
            "definitions": {"covariance": "max_ij |C_lib - C_TW| / max |C_TW| (Cov(n_i, n_j) with shot noise)",
                            "g2_*": "max_ij |g2_lib / g2_TW - 1|", "single_mode_*": "max_i |lib / TW - 1|",
                            "bsv_total_g2": "|g2_lib / g2_TW - 1| and |N_lib / N_TW - 1| of the total beam"},
            "parameters": {"states": list(states), "losses on the resonant comb": [0.7, 0.75, 0.8, 0.85],
                           "seeded_su11": {"r1": 0.6, "phi": 0.4, "seed": "0.8+0.3j", "unbalance": 1.4,
                                           "eta_internal": 0.85, "eta_detection": 0.7},
                           "bsv": {"gain": bsv_gain, "pump_sigma": 1.0, "phasematch_sigma": 0.4, "n_modes": bsv_modes,
                                   "n_k": np.asarray(sp["n_k"]).tolist()}},
            "wall_time_s": time.perf_counter() - t0}


# ------------------------------------------------------------------------------- 4. Fock conditioning


def compare_fock_conditioning(n_max: int = 8, herald_eta: float = 0.7, n_grid: int = 601) -> dict:
    """Displaced Gaussian states conditioned on photon numbers or clicks: joint probabilities by loop hafnians.

    (a) ``condition_on_harmonic(joint, n, mode=1)``, n = 0, 1, on ``joint_driver_harmonic_state`` (driver: squeezed
    thermal, symplectic eigenvalue 0.6, r 0.5 at angle 0.3, mean 0.8 + 0.3i; L = 0.6 R(0.4); harmonic mean
    0.1 - 0.2i): P(n) and the conditioned driver read out by ``photon_number_distribution`` (Laguerre-Wigner overlap
    on an ``n_grid`` grid); joint P(m, n) = P(n) P(m | n).  The Walrus: ``probabilities`` of the two-mode state.
    (b) ``herald_click(multipath comb, signal [0], idler [1, 2, 3], efficiency herald_eta)`` (bucket click on three
    idlers): P(click) and the heralded signal read out by ``photon_number_distribution``.  The Walrus:
    P(m, click) = P(m) - P(m, 0, 0, 0) from ``probabilities`` of the signal marginal and ``density_matrix_element``
    of the state with loss on the idlers.
    (c) ``HarmonicState.condition_on_vacuum(2, efficiency)`` and ``condition_on_click(2, efficiency)`` on the multipath
    comb, read out by ``photon_distribution(0, n_max)`` (Fock conversion of every signed component).  The Walrus:
    P(m_0, n_2 = 0) by ``density_matrix_element`` and P(m_0) - P(m_0, n_2 = 0).

    Deviations (absolute, m <= n_max): ``*_joint`` = max |P_lib - P_TW| of the joint probabilities, ``*_outcome`` the
    outcome probabilities P(n), P(click), P(vacuum).  ``grid_refinement`` (library self-consistency, not compared with
    The Walrus): max change of the (a) and (b) distributions from ``n_grid`` to ``n_grid + 200`` points."""
    tw = _walrus()
    if tw is None:
        return {"available": False}
    _, twq, tws = tw
    from ultrafastq.nongaussian.heralding import herald_click
    from ultrafastq.nongaussian.witnesses import photon_number_distribution
    from ultrafastq.qed.harmonic_conditioning import condition_on_harmonic, joint_driver_harmonic_state
    t0 = time.perf_counter()
    m = np.arange(n_max + 1)
    dev = {}
    refine = 0.0

    def rot(a):
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    # (a) Fock projection of the harmonic mode
    r, nu = 0.5, 0.6
    driver_cov = rot(0.3) @ np.diag([nu * np.exp(-2 * r), nu * np.exp(2 * r)]) @ rot(0.3).T
    joint = joint_driver_harmonic_state(driver_cov, 0.6 * rot(0.4), mean_driver=0.8 + 0.3j, mean_harmonic=0.1 - 0.2j)
    mu, cov = _to_walrus(joint)
    p_dh = np.real(twq.probabilities(mu, cov, n_max + 1, hbar=2))                    # p_dh[m_driver, n_harmonic]
    p_h = np.real(twq.probabilities(*twq.reduced_gaussian(mu, cov, [1]), 2, hbar=2))
    dev["fock_projection_joint"] = dev["fock_projection_outcome"] = 0.0
    for n in (0, 1):
        out = condition_on_harmonic(joint, n=n, mode=1)
        pm = np.asarray(photon_number_distribution(out["state"], n_max=n_max, n_grid=n_grid))
        pm2 = np.asarray(photon_number_distribution(out["state"], n_max=n_max, n_grid=n_grid + 200))
        refine = max(refine, float(np.max(np.abs(pm - pm2))))
        dev["fock_projection_joint"] = max(dev["fock_projection_joint"],
                                           float(np.max(np.abs(out["probability"] * pm - p_dh[:, n]))))
        dev["fock_projection_outcome"] = max(dev["fock_projection_outcome"], abs(out["probability"] - float(p_h[n])))

    # (b) bucket click on three idlers of the multipath comb
    mpath, _ = multipath_comb()
    mu, cov = _lossy(*_to_walrus(mpath), (1.0, herald_eta, herald_eta, herald_eta), tws)
    p_s = np.real(twq.probabilities(*twq.reduced_gaussian(mu, cov, [0]), n_max + 1, hbar=2))
    p_s0 = np.array([float(np.real(twq.density_matrix_element(mu, cov, [k, 0, 0, 0], [k, 0, 0, 0], hbar=2))) for k in m])
    p_idle = float(np.real(twq.density_matrix_element(*twq.reduced_gaussian(mu, cov, [1, 2, 3]), [0, 0, 0], [0, 0, 0], hbar=2)))
    h = herald_click(mpath, [0], [1, 2, 3], efficiency=float(herald_eta))
    pm = np.asarray(photon_number_distribution(h["state"], n_max=n_max, n_grid=n_grid))
    pm2 = np.asarray(photon_number_distribution(h["state"], n_max=n_max, n_grid=n_grid + 200))
    refine = max(refine, float(np.max(np.abs(pm - pm2))))
    dev["bucket_click_joint"] = float(np.max(np.abs(h["herald_probability"] * pm - (p_s - p_s0))))
    dev["bucket_click_outcome"] = abs(float(h["herald_probability"]) - (1.0 - p_idle))

    # (c) HarmonicState conditioning on mode 2 (no click / click), Fock readout of mode 0
    hs = _harmonic_state(mpath, COMB_ORDERS)
    mu, cov = _lossy(*_to_walrus(mpath), (1.0, 1.0, herald_eta, 1.0), tws)
    m02, c02 = twq.reduced_gaussian(mu, cov, [0, 2])
    p_0 = np.real(twq.probabilities(*twq.reduced_gaussian(mu, cov, [0]), n_max + 1, hbar=2))
    p_00 = np.array([float(np.real(twq.density_matrix_element(m02, c02, [k, 0], [k, 0], hbar=2))) for k in m])
    p_vac2 = float(np.real(twq.density_matrix_element(*twq.reduced_gaussian(mu, cov, [2]), [0], [0], hbar=2)))
    vac, pv = hs.condition_on_vacuum(2, efficiency=float(herald_eta))
    clk, pc = hs.condition_on_click(2, efficiency=float(herald_eta))
    pd_v, _ = vac.photon_distribution(0, n_max)          # P(m) for m <= n_max (the weight above is not used)
    pd_c, _ = clk.photon_distribution(0, n_max)
    dev["harmonic_state_joint"] = float(max(np.max(np.abs(pv * pd_v - p_00)), np.max(np.abs(pc * pd_c - (p_0 - p_00)))))
    dev["harmonic_state_outcome"] = float(max(abs(pv - p_vac2), abs(pc - (1.0 - p_vac2))))
    tol = 1e-12
    return {"available": True, **dev, "max": float(max(dev.values())), "tolerance": tol,
            "passed": bool(max(dev.values()) < tol), "grid_refinement": refine,
            "outcome_probabilities": {"P(n_h = 0), P(n_h = 1)": p_h.tolist(), "P(bucket click)": 1.0 - p_idle,
                                      "P(no click on mode 2)": p_vac2},
            "definitions": {"*_joint": "max over m <= n_max |P_lib(m, outcome) - P_TW(m, outcome)|",
                            "*_outcome": "|P_lib(outcome) - P_TW(outcome)|",
                            "grid_refinement": "max |P(m) at n_grid - P(m) at n_grid + 200| (library only)"},
            "parameters": {"n_max": n_max, "herald_eta": herald_eta, "n_grid": n_grid,
                           "driver": {"r": r, "symplectic_eigenvalue": nu, "angle": 0.3, "mean": "0.8+0.3j"},
                           "transfer": "L = 0.6 R(0.4)", "harmonic_mean": "0.1-0.2j",
                           "comb": "displaced multipath comb (see multipath_comb)"},
            "wall_time_s": time.perf_counter() - t0}


# ------------------------------------------------------------------------------- the checks

CHECKS = [
    {"check": "twin_beam_heralding_agrees_with_the_walrus_hafnians",
     "code": "thewalrus",
     "value": "max",
     "function": "compare_twin_beam_heralding",
     "kind": "reference",
     "parameter_source": "independent code: The Walrus (photon-number probabilities of mixed two-mode Gaussian states "
                         "by hafnians, thewalrus.quantum.probabilities)",
     "expected": "max |P_lib(n_A, n_B = h) - P_TW| < 1e-12 for n_A < 12, h <= 4 (three lossy twin beams) and for the "
                 "one-lower-sideband QSHHG network (n_A < 20); herald probabilities within 1e-12; the QSHHG route "
                 "refuses the three-lower-sideband network",
     "observables": ["joint photon-number probability P(n_A, n_B = h) of lossy twin beams "
                     "(hhg_click_statistics.heralded_interorder_stats)",
                     "herald probability P(n_B = h)",
                     "heralded seed distribution x herald probability of the QSHHG Fock herald "
                     "(qshhg_sidebands.projective_state_engineering('fock_herald')) on a one-lower-sideband network"],
     "justification": "Both sides are exact: the library's binomial ladder truncates at 60 photons (weight "
                      "tanh^122(0.9) < 1e-18) and The Walrus's hafnian recursion is exact up to round-off; the "
                      "observed agreement is ~4e-16, so 1e-12 leaves three orders of headroom for round-off and still "
                      "fails any convention or model error (losses applied to the wrong arms move the joint "
                      "probabilities by 4e-2 to 7e-2, reported as control_swapped_arm_losses).  On the "
                      "three-lower-sideband QSHHG network the TMSV ladder is wrong at O(1) (the heralded seed is "
                      "further amplified); the route must refuse the "
                      "network."},
    {"check": "click_probabilities_agree_with_the_walrus_torontonian",
     "code": "thewalrus",
     "value": "max",
     "function": "compare_click_probabilities",
     "kind": "reference",
     "parameter_source": "independent code: The Walrus (threshold-detection probabilities of displaced Gaussian "
                         "states by the loop Torontonian, thewalrus.threshold_detection_prob)",
     "expected": "max |P_lib - P_TW| < 1e-12 for all 16 click patterns of the resonant comb (eta = 1, 0.6) and of "
                 "the displaced multipath comb (eta = 0.8); for the 4-detector multiplexed click distribution "
                 "(POVM route and click_histogram, eta = 0.7) max_k |P_lib(k) - P_TW(k)| - w/(1 - w) < 1e-12 with "
                 "w <= 1e-10 the photon-number weight the library's Fock truncation drops (reported); input P(n), "
                 "n <= 40, within 1e-12",
     "observables": ["joint click-pattern probabilities of the 4-mode resonant-HHG comb "
                     "(qhhg.HarmonicState.condition_on_click / condition_on_vacuum / vacuum_probability)",
                     "joint click-pattern probabilities of the displaced rank-3 multipath comb",
                     "click-number distribution of a 4-detector multiplexed array "
                     "(povm.from_click_detector via HarmonicState.detect; hhg_click_statistics.click_histogram)"],
     "justification": "Both sides are exact linear algebra on the same Gaussian state (Gaussian conditioning on "
                      "vacuum projections vs inclusion-exclusion over vacuum probabilities inside the Torontonian); "
                      "observed agreement ~1e-15 absolute, ~1.5e-13 relative on pattern probabilities >= 1e-3, so "
                      "1e-12 absolute covers round-off with margin.  The multiplexed routes act on P(n) truncated at a "
                      "finite photon number: HarmonicState.detect stops once the dropped weight w is <= 1e-10 and "
                      "returns probabilities summing to 1 - w, which bounds |P_lib(k) - P(k)| by w (observed: raw "
                      "deviation 1.9e-12 against w = 2.0e-12 for the resonant comb's mode 2; with P(n) to 100 photons "
                      "the same POVM agrees to 1.4e-15), so these routes are held to 1e-12 beyond w rather than to a "
                      "looser absolute tolerance."},
    {"check": "photon_number_moments_agree_with_the_walrus",
     "code": "thewalrus",
     "value": "max",
     "function": "compare_photon_number_moments",
     "kind": "reference",
     "parameter_source": "independent code: The Walrus (photon-number covariance and moments of Gaussian states, "
                         "thewalrus.quantum.photon_number_covmat / photon_number_moment)",
     "expected": "relative deviation < 1e-12 of Cov(n_i, n_j), g2(i, j), single-mode variances and g2, and the "
                 "total-beam g2 of BSV, over the lossy resonant comb, the multipath comb, the seeded lossy SU(1,1) "
                 "output, the Mollow-pair comb and two BSV beams",
     "observables": ["photon-number covariance Cov(n_i, n_j) (gaussian_multimode.intensity_covariance)",
                     "g2(i, j) (gaussian_multimode.cross_g2; qhhg.HarmonicState.g2_matrix)",
                     "single-mode variance and g2 (hhg_click_statistics.gaussian_photon_statistics, "
                     "gaussian_counting_statistics)",
                     "total-beam g2 and photon number of BSV (bsv_source.g2_and_modenumber on bogoliubov_evolve)"],
     "justification": "Closed-form Gaussian moments (Wick/Isserlis) on both sides; the observed deviation is ~5e-15 "
                      "relative (round-off, amplified in g2 by the division by <n_i><n_j>, with <n> down to 0.06).  "
                      "1e-12 keeps two orders of headroom; the unpermuted-ordering control moves the covariance by "
                      "0.9 relative."},
    {"check": "fock_conditioned_statistics_agree_with_the_walrus_loop_hafnians",
     "code": "thewalrus",
     "value": "max",
     "function": "compare_fock_conditioning",
     "kind": "reference",
     "parameter_source": "independent code: The Walrus (Fock-basis probabilities of displaced Gaussian states by loop "
                         "hafnians, thewalrus.quantum.probabilities / density_matrix_element)",
     "expected": "max |P_lib(m, outcome) - P_TW(m, outcome)| < 1e-12 for m <= 8 and outcome probabilities within "
                 "1e-12: Fock projection n = 0, 1 of the driver-harmonic state, bucket click on three idlers of the "
                 "multipath comb, vacuum/click conditioning of a comb mode",
     "observables": ["P(n_h = n) and joint P(m_driver, n_h = n), n = 0, 1 (qed.harmonic_conditioning."
                     "condition_on_harmonic + nongaussian.photon_number_distribution)",
                     "P(click) and joint P(m_signal, click) for a bucket click on three idlers "
                     "(nongaussian.heralding.herald_click)",
                     "P(no click / click) and joint P(m_0, outcome) of a comb mode conditioned on another "
                     "(qhhg.HarmonicState.condition_on_vacuum / condition_on_click + photon_distribution)"],
     "justification": "Both sides are exact up to quadrature/round-off: the library's Laguerre-Wigner overlap on a "
                      "601-point grid is spectrally accurate for these widths (refinement to 801 points changes P(m) "
                      "by < 1e-15, reported as grid_refinement) and its Fock conversion of single-mode Gaussians "
                      "works in an enlarged basis; observed agreement <= 2e-15 absolute.  1e-12 covers round-off and "
                      "the grid error with margin."},
]

