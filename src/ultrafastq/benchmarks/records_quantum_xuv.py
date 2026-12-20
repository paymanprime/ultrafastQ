# SPDX-License-Identifier: MIT
"""Records of quantum-fluctuating attosecond light from weak fields perturbing high-harmonic
generation, and its transient absorption.

* ``shonfeld2026`` — *Attosecond correlation interferometry* (arXiv:2609.37838, PREPRINT): the grid expansion of
  :mod:`ultrafastq.semiclassical.perturbed_hhg` against the direct periodic SFA, the edge-safe orbit partition and
  the stationary-phase train, and the signatures of the preprint reproduced by
  :mod:`ultrafastq.atto_interferometry.correlation_interferometry` (TMBSV statistics of the harmonic families, the
  even harmonics as the phase-sensitive probe, the signal-idler covariance, the joint suppression of the
  fluctuations) against the independent thermal control.
* ``mor2026`` — *Attosecond transient quantum fluctuations* (Research Square rs-9463610/v1, PREPRINT): the dressed
  helium kernel of :mod:`ultrafastq.atto_interferometry.transient_absorption` against linear response, and the
  analysis chain of the preprint (mean decomposition, quadrature covariance, the deterministic coefficient, the ratio
  relation, the histogram collapse, the retrieval and the time-domain reconstruction) against the true fields of the
  simulation.

Registered with the survey records (``benchmarks.records_survey`` calls :func:`register`).  Every check is computed in
the run (about a minute in all).
"""
from __future__ import annotations

import numpy as np

from .datasets import BenchmarkDataset, _register
from .validation import ValidationResult

__all__ = ["register", "QXUV_META"]

_register(BenchmarkDataset(
    key="shonfeld2026",
    paper="Shonfeld, Deutsch, Yaffe, Birk, Even Tzur, Dayan, Cohen, Dudovich and Mor, Attosecond correlation interferometry",
    year=2026, reference="arXiv:2609.37838 -- PREPRINT", doi="10.48550/arXiv.2609.37838",
    platform="gas-phase HHG (the library's defaults: Kr, 800 nm, 1e14 W/cm^2) perturbed by two-mode bright squeezed vacuum "
             "(signal 0.9 eV, idler at energy conservation with the driver); the line amplitudes of the Lewenstein dipole "
             "expanded in the weak fields; shots in coherence cells",
    quantities={},
    qualitative=["the signal and idler transfer their shot-to-shot fluctuations to two families of harmonics",
                 "the even harmonics are a phase-sensitive probe through two indistinguishable pathways",
                 "shot-resolved covariance reveals the signal-idler amplitude correlation",
                 "the joint reconstruction of the two trains suppresses the fluctuations that each train alone shows"],
    missing_for_quantitative=["the experiment's parameters and measured g2, covariance and delay scans (the preprint's text "
                              "was not machine-readable here)"]))

_register(BenchmarkDataset(
    key="mor2026",
    paper="Mor, Yaffe, Shonfeld, Deutsch, Even Tzur and Dudovich, Attosecond transient quantum fluctuations",
    year=2026, reference="Research Square rs-9463610/v1 (2026) -- PREPRINT", doi="10.21203/rs.3.rs-9463610/v1",
    platform="BSV-perturbed HHG in xenon (800 nm, BSV at 1600 nm) as the XUV comb; attosecond transient absorption in "
             "helium dressed by a phase-locked 800 nm field: NIST singlet levels, single-active-electron dipoles, the XUV at "
             "first order and the IR to all orders",
    quantities={},
    qualitative=["for the zero-mean half-integer harmonics the oscillation of the mean signal is the field-field covariance",
                 "the generated field is a deterministic multiple of the input on every shot",
                 "the normalized histograms are the same at every delay",
                 "the generated field is retrieved from DC and the 2 omega_IR oscillation and reconstructed in time"],
    missing_for_quantitative=["the measured spectra, delays and statistics (the preprint's data are not public)"]))


# ----------------------------------------------------------------------------------------------- shonfeld2026
def _kr800():
    from ..semiclassical.perturbed_hhg import AU_EV
    from ..semiclassical.sfa import orbit_partition
    E0 = float(np.sqrt(1e14 / 3.50944758e16))
    w = 1.5498 / AU_EV
    return E0, w, orbit_partition(w, Ip=0.5145, E0=E0)


def _shonfeld2026_validator() -> list:
    from ..atto_interferometry.correlation_interferometry import (
        CorrelationSetup,
        correlation_response,
        delay_oscillation,
        g2_laws,
        joint_suppression,
        line_statistics,
        pathway_ratios,
        simulate_shots,
        tmbsv_amplitudes,
    )
    from ..semiclassical.perturbed_hhg import (
        AU_EV,
        line_amplitudes,
        orbit_response,
        periodic_response,
        periodic_sfa_lines,
        periodic_train_lines,
        response_lines,
        track_orbits,
    )
    from ..semiclassical.sfa import orbit_partition
    key, out = "shonfeld2026", []
    Ip = 0.5145
    # (1) the grid expansion against the direct periodic SFA (commensurate weak fields: 0.6 and 0.4 of the driver)
    E0, w, part = _kr800()
    ws, wi = 0.6 * w, 0.4 * w
    kw = {"excursion_weight": part["short"], "tau_max": part["tau_max_short"]}
    eps = np.array([[1e-4 * np.exp(0.3j), 0.8e-4 * np.exp(-1.1j)]])

    def errors(K, terms="full"):
        lines = response_lines(periodic_response(E0, w, Ip, [ws, wi], max_order=K, terms=terms, **kw), 14.9, 19.1, names=["s", "i"])
        la = line_amplitudes(lines, [ws, wi], eps)
        ref = periodic_sfa_lines(E0, w, Ip, [(eps[0, 0], ws), (eps[0, 1], wi)], 5, la["q"], **kw)
        return la, np.abs(la["amplitudes"][0, 0] / ref - 1)
    la3, e3 = errors(3)
    first = la3["orders"] == 1
    worst3 = float(e3[first].max())
    out.append(ValidationResult(key, "grid_expansion_is_exact_to_the_kept_order", bool(worst3 < 1e-3), worst3,
                                "the third-order expansion reproduces the first-order lines of the direct periodic SFA within 1e-3 "
                                "(|eps| = 1e-4 a.u.)",
                                detail=f"{int(first.sum())} first-order lines of Kr, 800 nm, 1e14 W/cm^2, weak fields at 0.6 and 0.4 "
                                       f"of the driver; worst {worst3:.1e}"))
    lae, ee = errors(2, "eikonal")
    fe = np.array([g in ("s", "i") for g in lae["groups"]])
    eik = float(ee[fe].min())
    out.append(ValidationResult(key, "action_alone_misses_the_lines", bool(eik > 0.03), eik,
                                "the action-only (eikonal, perturbative-orbit) expansion misses every first-order line by more than 3 %",
                                detail=f"first-order lines off by {ee[fe].min():.1%} to {ee[fe].max():.1%}; the momentum shifts in the "
                                       "matrix elements, the birth field and the second-order action make up the rest"))
    # (2) the edge-safe partition: the grid's emission times follow the orbits' recombination times (1200 nm)
    w12 = 1239.84193 / 1200 / AU_EV
    T2 = np.pi / w12
    orders = [26, 32, 38]
    trec = np.array([o["t_rec"].real for o in track_orbits(E0, w12, Ip, orders, "short")])

    def miss(p, tau_max):
        pr = periodic_response(E0, w12, Ip, [0.3 * w12], max_order=0, excursion_weight=p["short"], tau_max=tau_max,
                               pts_per_cycle=512, n_tau=2400)
        c = {ln["n"]: ln["coef"] for ln in response_lines(pr, 20.0, 45.0)}
        gd = np.array([np.angle(c[n + 1] / c[n - 1]) / (2 * w12) for n in orders])
        return float(np.abs(np.mod(gd - trec + T2 / 2, T2) - T2 / 2).max() * 24.18884326585747)
    new = orbit_partition(w12, Ip=Ip, E0=E0)
    m_new, m_old = miss(new, new["tau_max_short"]), miss(orbit_partition(w12), None)
    out.append(ValidationResult(key, "edge_safe_partition_follows_the_orbits", bool(m_new < 60 and m_old > 300), m_new,
                                "with the error-function partition the grid's group delays follow the short orbits' recombination "
                                "times within 60 as, where the fixed-width tanh partition misses them by more than 300 as",
                                detail=f"Kr, 1200 nm, 1e14 W/cm^2, H26-H38: {m_new:.0f} as (erf, width {new['width']:.3f} T) against "
                                       f"{m_old:.0f} as (tanh, 0.03 T): its edge outweighs the tunnelling-suppressed orbits"))
    # (3) the stationary-phase train where the saddles are isolated (1600 nm)
    w16 = 1239.84193 / 1600 / AU_EV
    p16 = orbit_partition(w16, Ip=Ip, E0=E0)
    e2 = np.array([1e-4 * np.exp(0.3j), 0.8e-4 * np.exp(-1.1j)])
    pr = periodic_response(E0, w16, Ip, [0.6 * w16, 0.4 * w16], max_order=1, terms="eikonal", excursion_weight=p16["short"],
                           tau_max=p16["tau_max_short"], pts_per_cycle=256, n_tau=2000)
    la = line_amplitudes(response_lines(pr, 40.9, 45.1, names=["s", "i"]), [0.6 * w16, 0.4 * w16], e2[None, :], max_order=1)
    r = periodic_train_lines(orbit_response(E0, w16, Ip, la["q"], [0.6 * w16, 0.4 * w16]), e2, 5) / la["amplitudes"][0, 0]
    odd = np.array([g == "odd" for g in la["groups"]])
    ok = bool(np.all(np.abs(np.abs(r[odd]) - 1) < 0.06) and np.all(np.abs(np.angle(r[odd])) < 0.02)
              and np.all(np.abs(np.abs(r[~odd]) - 1) < 0.2) and np.all(np.abs(np.angle(r[~odd])) < 0.1))
    out.append(ValidationResult(key, "stationary_phase_train_where_saddles_isolate", ok, float(np.abs(np.abs(r[~odd]) - 1).max()),
                                "the perturbed quantum-orbit train reproduces the action-only grid lines at 1600 nm: odd harmonics to "
                                "6 % and 0.02 rad, sidebands to 20 % and 0.1 rad",
                                detail=f"odd {np.abs(np.abs(r[odd]) - 1).max():.1%}/{np.abs(np.angle(r[odd])).max():.3f} rad, sidebands "
                                       f"{np.abs(np.abs(r[~odd]) - 1).max():.1%}/{np.abs(np.angle(r[~odd])).max():.3f} rad (U_p/omega = 31)"))
    # (4) the TMBSV sampler
    rr = np.arcsinh(2.0)
    a_s, a_i = tmbsv_amplitudes(200000, 4.0, pump_phase=0.7, rng=np.random.default_rng(3))
    m = np.mean(a_s * a_i)
    dev = max(abs(np.mean(np.abs(a_s) ** 2) / (np.sinh(rr) ** 2 + 0.5) - 1), abs(abs(m) / (np.sinh(rr) * np.cosh(rr)) - 1),
              abs(np.angle(m) - 0.7))
    out.append(ValidationResult(key, "tmbsv_samples_have_the_squeezed_moments", bool(dev < 0.02), float(dev),
                                "Wigner samples of two-mode squeezed vacuum: <|a|^2> = sinh^2 r + 1/2 and <a_s a_i> = e^{i phi} sinh r "
                                "cosh r within 2 % (2e5 samples)", detail="the squeezer of gaussian_multimode applied to vacuum samples"))
    # (5) the g2 laws of the families in the perturbative limit
    from dataclasses import replace
    weak = correlation_response(replace(CorrelationSetup(), bsv_intensity=1e8, max_order=2))
    worst = 0.0
    for M in (1, 2):
        for corr in (True, False):
            sh = simulate_shots(weak, 100000, n_cells=M, correlated=corr, rng=np.random.default_rng(11))
            st = line_statistics(sh["intensities"][:, 0, :])
            g = sh["bins"]["groups"]
            fo = [k for k, x in enumerate(g) if x in ("s+", "s-", "i+", "i-")]
            ev = [k for k, x in enumerate(g) if x == "even"]
            N = [int(round(sh["bins"]["centers"][k])) for k in ev]
            laws = np.array([g2_laws(M, correlated=corr, pathway_ratio=p)["pair_cells"] for p in pathway_ratios(weak, N)])
            worst = max(worst, float(np.max(np.abs(st["g2"][fo] / g2_laws(M)["first_order"] - 1))),
                        float(np.max(np.abs(st["g2"][ev] / laws - 1))))
    out.append(ValidationResult(key, "family_g2_follow_the_cell_laws", bool(worst < 0.05), worst,
                                "g2 of the first-order lines 1 + 1/M and of the even lines (M + 5)/M (TMBSV) or the two-pathway law "
                                "(independent arms) within 5 % (1e5 shots, M = 1, 2)",
                                detail="perturbative limit: second order, 1e8 W/cm^2 per arm"))
    # (6)-(8) the signatures of the preprint, against the independent thermal control
    full = correlation_response(CorrelationSetup())
    wsum = full["weak_omegas"][0] + full["weak_omegas"][1]
    delays = np.linspace(0, 2 * np.pi / full["omega"], 16, endpoint=False)
    vis = {}
    for corr in (True, False):
        sh = simulate_shots(weak, 4000, delays=delays, correlated=corr)
        osc = delay_oscillation(delays, sh["intensities"].mean(axis=0), 2 * wsum)
        g = sh["bins"]["groups"]
        vis[corr] = (osc["visibility"][[k for k, x in enumerate(g) if x == "even"]],
                     osc["visibility"][[k for k, x in enumerate(g) if x in ("s+", "s-", "i+", "i-")]])
    ok = bool(vis[True][0].min() > 0.7 and vis[False][0].max() < 0.05 and vis[True][1].max() < 0.05)
    out.append(ValidationResult(key, "even_harmonics_are_the_phase_sensitive_probe", ok, float(vis[True][0].min()),
                                "the even harmonics oscillate with the BSV delay at 2(omega_s + omega_i) with visibility above 0.7 for "
                                "TMBSV and below 0.05 for independent arms; the first-order lines stay flat",
                                detail=f"visibility {vis[True][0].min():.2f}-{vis[True][0].max():.2f} (TMBSV) against "
                                       f"{vis[False][0].max():.3f} (independent); first-order lines {vis[True][1].max():.3f}"))
    pear = {}
    for corr in (True, False):
        sh = simulate_shots(full, 6000, correlated=corr)
        P = line_statistics(sh["intensities"][:, 0, :])["pearson"]
        g = sh["bins"]["groups"]
        s_ = [k for k, x in enumerate(g) if x.startswith("s")]
        i_ = [k for k, x in enumerate(g) if x.startswith("i")]
        o_ = [k for k, x in enumerate(g) if x == "odd"]
        pear[corr] = (float(P[np.ix_(s_, i_)].mean()), float(P[np.ix_(s_, o_)].mean()))
    ok = bool(pear[True][0] > 0.95 and abs(pear[False][0]) < 0.05 and pear[True][1] < -0.3)
    out.append(ValidationResult(key, "signal_idler_amplitude_correlation", ok, pear[True][0],
                                "the shot-resolved Pearson correlation of the signal and idler families exceeds 0.95 for TMBSV and "
                                "vanishes (|r| < 0.05) for independent arms; the odd harmonics anticorrelate",
                                detail=f"signal-idler {pear[True][0]:.3f} against {pear[False][0]:+.3f}; signal-odd {pear[True][1]:+.2f}"))
    T = 2 * np.pi / full["omega"]
    t = np.linspace(-T / 2, T / 2, 801)
    js = joint_suppression(full, simulate_shots(full, 3000, keep_amplitudes=True), t)
    ind = joint_suppression(full, simulate_shots(full, 3000, correlated=False, keep_amplitudes=True), t)
    jp = joint_suppression(full, simulate_shots(full, 3000, pump_phase=np.pi, keep_amplitudes=True), t)
    shift = abs(t[np.argmin(jp["R"])] - t[np.argmin(js["R"])])
    shift = min(shift, T - shift)
    ok = bool(js["R_min"] < 0.3 and js["R_max"] > 1.6 and np.all(np.abs(ind["R"] - 1) < 0.1) and abs(shift - T / 2) < 0.1 * T)
    out.append(ValidationResult(key, "joint_reconstruction_suppresses_fluctuations", ok, js["R_min"],
                                "R = F_joint/(F_s + F_i) falls below 0.3 in one half cycle and rises above 1.6 in the next for TMBSV, "
                                "stays within 0.1 of 1 for independent arms, and the pump phase pi moves the silent half cycle by T/2",
                                detail=f"TMBSV R {js['R_min']:.2f}-{js['R_max']:.2f}; independent {ind['R'].min():.2f}-{ind['R'].max():.2f}; "
                                       f"shift {shift / T:.2f} T; the joint profile falls by {js['joint']['ratio']:.0f}x"))
    return out


# ----------------------------------------------------------------------------------------------- mor2026
def _mor2026_validator() -> list:
    from ..atto_interferometry.quantum_noise import stochastic_ata
    from ..atto_interferometry.transient_absorption import (
        AU_EV,
        HELIUM_SINGLET_EV,
        HeliumModel,
        alpha_components,
        ata_shots,
        ata_statistics,
        bsv_comb,
        covariance_quadratures,
        delay_analysis,
        dressed_kernel,
        generated_power,
        histogram_collapse,
        ratio_from_correlation,
        reconstruct_time_domain,
        retrieve_generated,
        squeezed_vacuum_amplitudes,
    )
    key, out = "mor2026", []
    he = HeliumModel.build(n_max=7, l_max=2)
    w_ir = 1239.84193 / 800 / AU_EV
    f = he.oscillator_strengths()
    sae = (he.sae_energies - he.sae_energies[0]) * AU_EV
    dsae = float(np.max(np.abs(sae - he.energies * AU_EV)[1:]))
    ok = bool(abs(f["1s2p"] - 0.2761647) < 1e-6 and dsae < 0.45
              and np.allclose(he.energies * AU_EV, [HELIUM_SINGLET_EV[k] for k in he.labels]))
    out.append(ValidationResult(key, "helium_levels_and_dipoles", ok, dsae,
                                "NIST singlet energies; single-active-electron levels within 0.45 eV of them; the ground-state dipoles "
                                "rescaled to Drake's 1s2-1s2p oscillator strength 0.27616",
                                detail=f"model 1s2p f = {f['1s2p']:.4f}, 1s3p {f['1s3p']:.4f}, 1s4p {f['1s4p']:.4f}; worst model level "
                                       f"{dsae:.2f} eV (1s2s)"))
    omega0 = np.linspace(19.0, 26.0, 281) / AU_EV
    K0 = dressed_kernel(he, np.array([13.5, 14.5]) * w_ir, [0.0], omega0, omega_ir=w_ir, ir_intensity=1e2)
    zg, E = he.z[0, 1:], he.energies[1:]
    lin = ((zg**2)[:, None, None] * K0["E_in"][None] / (omega0[None, None, :] - E[:, None, None] + 0.5j * he.gamma)).sum(0)
    dlin = float(np.abs(K0["d"][:, 0, :] - lin).max() / np.abs(lin).max())
    out.append(ValidationResult(key, "dressed_kernel_is_linear_response_without_ir", bool(dlin < 1e-3), dlin,
                                "without the IR the propagated dipole equals the closed-form linear response within 1e-3",
                                detail="Strang splitting at 0.5 a.u., the free decay summed in closed form"))
    qs = np.array([12.5, 13.0, 14.5, 15.0, 16.5])
    P2 = np.pi / w_ir
    delays = np.linspace(-2.5 * P2, 2.5 * P2, 60, endpoint=False)
    omega = np.linspace(19.0, 26.5, 301) / AU_EV
    K = dressed_kernel(he, qs * w_ir, delays, omega, omega_ir=w_ir, ir_intensity=2e12)
    comb = bsv_comb(teeth=qs)
    a = comb["amplitudes"](squeezed_vacuum_amplitudes(2000, rng=np.random.default_rng(4))[:, 0])
    a = a / np.sqrt((np.abs(a) ** 2).mean(axis=0).max())
    st = ata_statistics(K, a, density_length=0.2)
    om = omega * AU_EV
    win = lambda q, h=0.06: np.abs(om - q * w_ir * AU_EV) < h                                   # noqa: E731
    tot = st["input"] + st["generated"] + st["mean_mean"] + st["covariance"]
    ident = float(np.max(np.abs(tot - st["mean_I"]) / np.maximum(st["mean_I"], 1e-300)))
    sh_ = {}
    for q in (14.5, 15.0):
        mm, cv = np.abs(st["mean_mean"][:, win(q)]).mean(), np.abs(st["covariance"][:, win(q)]).mean()
        sh_[q] = float(cv / (mm + cv))
    ok = bool(ident < 1e-10 and sh_[14.5] > 0.98 and sh_[15.0] < 0.01)
    out.append(ValidationResult(key, "mean_signal_is_the_covariance_for_half_integer_harmonics", ok, sh_[14.5],
                                "<I> = <|E_in|^2> + <|E_gen|^2> + 2Re<E_in><E_gen>* + 2Re Cov holds to 1e-10; the covariance carries the "
                                "interference of H14.5 (> 98 %) and the mean-mean term that of H15 (> 99 %)",
                                detail=f"identity {ident:.0e}; covariance share {sh_[14.5]:.4f} (H14.5) and {sh_[15.0]:.4f} (H15)"))
    sh = ata_shots(K, a, density_length=0.2, delay_indices=[7])
    cq = covariance_quadratures(sh["E_in"], sh["E_gen"][:, 0, :])
    dq = float(np.max(np.abs(cq["re_cov"] - cq["quadratures"])) / np.max(np.abs(cq["re_cov"])))
    out.append(ValidationResult(key, "covariance_is_the_sum_of_quadrature_covariances", bool(dq < 1e-10), dq,
                                "Re Cov(E_in, E_gen) = <dX dX> + <dP dP> to 1e-10", detail="2000 shots, one delay"))
    w14 = win(14.5)
    ares = float(st["alpha_residual"][:, w14].max())
    r = ratio_from_correlation(st["C"][:, w14])
    drat = float(np.max(np.abs(r / np.abs(st["alpha"][:, w14]) - 1)))
    out.append(ValidationResult(key, "generated_field_is_a_deterministic_multiple_of_the_input", bool(ares < 5e-3 and drat < 3e-3), ares,
                                "E_gen = alpha E_in on every shot to 5e-3 of the generated power at H14.5, and the root of C r^2 - r + C = 0 "
                                "returns |alpha| within 3e-3",
                                detail=f"residual {ares:.1e}; ratio relation {drat:.1e}"))
    shc = ata_shots(K, a, density_length=0.2, delay_indices=range(0, 60, 6))
    k0 = int(np.argmin(np.abs(om - 14.5 * w_ir * AU_EV)))
    hc = histogram_collapse(shc["I"][:, :, k0])
    ok = bool(hc["ks_max"] < 0.01 and np.all(np.abs(hc["g2"] - 3.0) < 0.3))
    out.append(ValidationResult(key, "normalized_histograms_collapse_over_delay", ok, hc["ks_max"],
                                "the histograms of I/<I> at H14.5 agree at all delays (Kolmogorov-Smirnov < 0.01) with the single-mode "
                                "BSV g2 near 3", detail=f"KS {hc['ks_max']:.4f}; g2 {hc['g2'].min():.2f}-{hc['g2'].max():.2f}"))
    da = delay_analysis(delays, st["mean_I"][:, w14], w_ir)
    ret = retrieve_generated(da["DC"], da["A"])
    comps = alpha_components(st["alpha"][:, w14], delays, w_ir)
    gp = generated_power(st["input"][0, w14], comps)
    mid = slice(15, 45)
    rat = ret["mean_gen_sq"][mid].mean(axis=0) / gp["effective"]
    rtot = ret["mean_gen_sq"][mid].mean(axis=0) / gp["total"]
    ok = bool(np.all(np.abs(rat - 1) < 0.06) and np.any(np.abs(rtot - 1) > 0.2))
    out.append(ValidationResult(key, "retrieval_returns_the_interfering_component", ok, float(np.abs(rat - 1).max()),
                                "1/2[DC - sqrt(DC^2 - A^2)] equals P|alpha_+2 + alpha_-2*|^2 within 6 %, not the total oscillating power "
                                "P(|alpha_+2|^2 + |alpha_-2|^2) when both mixing directions feed the harmonic",
                                detail=f"retrieved/effective {rat.min():.3f}-{rat.max():.3f}; retrieved/total {rtot.min():.2f}-{rtot.max():.2f}"))
    w = win(14.5, 0.12)
    d0 = 30
    da2 = delay_analysis(delays, st["mean_I"][:, w], w_ir)
    s1 = ata_shots(K, a, density_length=0.2, delay_indices=[d0])
    ret2 = retrieve_generated(da2["DC"][d0], da2["A"][d0], da2["Phi"][d0], s1["I"][:, 0, w])
    comps2 = alpha_components(st["alpha"][:, w], delays, w_ir)
    truth = np.sqrt(generated_power(np.ones(w.sum()), comps2)["effective"])[None, :] * np.abs(s1["E_in"][:, w])
    dev = np.abs(ret2["shot_amplitudes"] / truth - 1).max(axis=1)
    phase = np.angle((s1["E_gen"][:, 0, w] * np.conj(s1["E_in"][:, w])).mean(axis=0))
    tt = np.linspace(-400, 400, 81)
    rec = reconstruct_time_domain(om[w] / AU_EV, ret2["shot_amplitudes"], phase, tt)
    tru = reconstruct_time_domain(om[w] / AU_EV, truth, phase, tt)
    corr = float(np.abs(np.vdot(rec.ravel(), tru.ravel())) / (np.linalg.norm(rec) * np.linalg.norm(tru)))
    ok = bool(np.percentile(dev, 90) < 0.08 and corr > 0.99)
    out.append(ValidationResult(key, "shot_amplitudes_and_time_domain_reconstruction", ok, float(np.percentile(dev, 90)),
                                "the shot amplitudes of the generated field are retrieved within 8 % for 90 % of the shots, and the "
                                "reconstructed fields correlate with the true ones above 0.99",
                                detail=f"90th percentile {np.percentile(dev, 90):.3f}; time-domain correlation {corr:.4f}; the few shots "
                                       "with a nearly vanishing half-integer field are dominated by the coherent leak of the odd harmonics"))
    toy = stochastic_ata(np.linspace(0, 300, 600), 0.057, alpha0=0.2, power_in=1.7)
    dtoy = abs(toy["e_gen_power_retrieved"] / toy["e_gen_power_true"] - 1)
    out.append(ValidationResult(key, "toy_limit_retrieval_from_fitted_amplitudes", bool(dtoy < 1e-9), dtoy,
                                "the analytic limit (one alpha per frequency, quantum_noise.stochastic_ata): the retrieval from the "
                                "fitted DC and 2 omega amplitude is exact", detail="four-wave mixing only"))
    return out


_ANALYTIC, _NA = "analytic", "n/a"
_KR = "chosen: Kr, 800 nm, 1e14 W/cm^2, signal 0.9 eV, BSV 1e9 W/cm^2 per arm (the preprint's parameters were not machine-readable)"
_HE = "chosen: Xe comb (800 nm, 1e14 W/cm^2, BSV 1e9 W/cm^2), He dressed at 2e12 W/cm^2, linewidth 20 meV, N L = 0.2 a.u."
QXUV_META = {
    ("shonfeld2026", "grid_expansion_is_exact_to_the_kept_order"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("shonfeld2026", "action_alone_misses_the_lines"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("shonfeld2026", "edge_safe_partition_follows_the_orbits"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("shonfeld2026", "stationary_phase_train_where_saddles_isolate"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("shonfeld2026", "tmbsv_samples_have_the_squeezed_moments"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("shonfeld2026", "family_g2_follow_the_cell_laws"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("shonfeld2026", "even_harmonics_are_the_phase_sensitive_probe"): dict(kind="signature", parameter_source=_KR),
    ("shonfeld2026", "signal_idler_amplitude_correlation"): dict(kind="signature", parameter_source=_KR),
    ("shonfeld2026", "joint_reconstruction_suppresses_fluctuations"): dict(kind="signature", parameter_source=_KR),
    ("mor2026", "helium_levels_and_dipoles"): dict(
        kind="reference", parameter_source="published: NIST ASD He I singlet levels; Drake's 1s2-1s2p oscillator strength 0.2761647"),
    ("mor2026", "dressed_kernel_is_linear_response_without_ir"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("mor2026", "mean_signal_is_the_covariance_for_half_integer_harmonics"): dict(kind="signature", parameter_source=_HE),
    ("mor2026", "covariance_is_the_sum_of_quadrature_covariances"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("mor2026", "generated_field_is_a_deterministic_multiple_of_the_input"): dict(kind="signature", parameter_source=_HE),
    ("mor2026", "normalized_histograms_collapse_over_delay"): dict(kind="signature", parameter_source=_HE),
    ("mor2026", "retrieval_returns_the_interfering_component"): dict(kind="signature", parameter_source=_HE),
    ("mor2026", "shot_amplitudes_and_time_domain_reconstruction"): dict(kind="signature", parameter_source=_HE),
    ("mor2026", "toy_limit_retrieval_from_fitted_amplitudes"): dict(kind=_ANALYTIC, parameter_source=_NA),
}


def register(validators: dict, meta: dict) -> None:
    """Add the records of this module."""
    validators["shonfeld2026"] = _shonfeld2026_validator
    validators["mor2026"] = _mor2026_validator
    meta.update(QXUV_META)
