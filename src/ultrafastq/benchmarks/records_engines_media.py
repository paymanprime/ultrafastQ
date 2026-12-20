# SPDX-License-Identifier: MIT
"""Records of the atom and medium engines: drivers, media, propagation and solids.

* ``engines_sampling``  -- one sampler for the driver's representations: orderings, strata uniform in the logarithm
  of the intensity, control variates, the Rao-Wu bootstrap, and cell drive-gamma-law.
* ``engines_response_table``  -- response tables: exact-frequency coefficients, interpolation with its error, focal
  averages, and cells response-table-thin-target and response-table-sfa-direct.
* ``engines_sources_protocol``  -- the sources protocol: every registered source, the route chooser that reads a
  source's capability, and the harmonic-state routes on the atomic source.
* ``engines_uppe``  -- the UPPE: Sellmeier refractivities, beams, dispersion, Kerr, plasma, the energy theorem, and
  cell uppe-envelope-limit against the envelope model of (r, z, t).
* ``engines_thick_crystals``  -- thick crystals: slabs against Fresnel, perfectly matched layers, second and third
  harmonics against their phase matching, and cell maxwell-thick-film-limit against the film model.
* ``engines_dephasing`` and ``engines_excitonic``  -- dephasing reduced in near-degenerate subspaces, distance-
  dependent dephasing, phonon ensembles and cell sbe-dephasing-houston; the exchange self-energy, the Wannier equation and cell excitonic-sbe-identity.
* ``engines_stochastic``  -- Tikhonov regularization and the L-curve, ghost and transfer spectroscopy, synthetic
  SASE shots, and ghost transient absorption (cells ata-ghost-local and ata-ghost-dressed).
* ``engines_adapters``  -- the readers of the stored outputs of RMT, tRecX, eTraj.jl and Luna.jl, and the
  registration of external runs.

Registered with the method records (``benchmarks.records_methods`` calls :func:`register`).  The long computations are
the parts of docs/engine_numbers_atoms_media.py, whose results ship in benchmarks/data/engines/<part>.json; the checks that read
them recompute a piece live.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .datasets import BenchmarkDataset, _register
from .validation import ValidationResult

__all__ = ["register", "ENGINES_MEDIA_META"]

AU_EV = 27.211386245988
AU_FS = 0.02418884326585747
_COMMON = dict(year=2026, doi="", quantities={})
_ANALYTIC, _NA = "analytic", "n/a"
_CHOSEN = "chosen: representative parameters stated in the check"


def _engine_data(key: str) -> dict:
    """The shipped results of a part of docs/engine_numbers_atoms_media.py (benchmarks/data/engines/<key>.json), {} if absent."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "engines", f"{key}.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------------------------ sampling
_register(BenchmarkDataset(
    key="engines_sampling", library_record=True,
    paper="ultrafastq: one sampler for the driver's phase-space representations",
    reference="drivers.sampling; Cahill and Glauber, Phys. Rev. 177, 1857 (1969); Drummond and Gardiner, J. Phys. A 13, 2353 "
              "(1980); Deuar and Drummond, Phys. Rev. A 66, 033812 (2002); Rao and Wu, J. Am. Stat. Assoc. 83, 231 (1988)",
    platform="closed forms (the moments of Gaussian states, the Gamma laws of the shot energies and the variances of stratified "
             "designs from incomplete Gamma functions) against the sampler's quadratures and seeded Monte Carlo runs, and the "
             "library's own samplers (GaussianState.sample, GaussianState.sample_positive_p, "
             "ensemble_sampling.sample_mode_coefficients), computed in the run",
    missing_for_quantitative=["none: closed forms and the library's own samplers"], **_COMMON))


def _sampling_strata_variance(edges, sizes, p, a, th) -> tuple:
    """(variance, per-stratum terms) of the stratified estimate of <I^p> under Gamma(a, th): sum_h W_h^2 Var(I^p | h) / n_h,
    from the regularized incomplete Gamma functions (the upper ones in the tail)."""
    from scipy.special import gammainc, gammaincc, gammaln
    e = np.asarray(edges, float)

    def seg(k):
        c = np.exp(k * np.log(th) + gammaln(a + k) - gammaln(a))
        lo, hi = e[:-1] / th, e[1:] / th
        return c * np.where(lo > a + k, gammaincc(a + k, lo) - gammaincc(a + k, hi), gammainc(a + k, hi) - gammainc(a + k, lo))
    W, m1, m2 = seg(0.0), seg(float(p)), seg(2.0 * p)
    Wp = np.maximum(W, 1e-300)
    terms = W**2 * np.maximum(m2 / Wp - (m1 / Wp) ** 2, 0.0) / np.asarray(sizes, float)
    return float(terms.sum()), terms


def _sampling_cell_rows() -> list:
    """Cell drive-gamma-law: <E^p> of the temporal-mode BSVDriver(M) by log-strata (n = 4000, seed 600 + M) against
    GammaIntensityLaw(1, M).moment(p) for p = 2, 3, 4 and M = 1, 2, 4."""
    from ..drivers import BSVDriver
    from ..drivers.sampling import estimate, sample_drive
    from ..ensembles.estimators import GammaIntensityLaw
    rows = []
    ps = np.array([2.0, 3.0, 4.0])
    for M in (1, 2, 4):
        s = sample_drive(BSVDriver(M), "temporal-mode", 4000, method="log-strata", rng=600 + M)
        e = estimate(s, s.intensities[:, None] ** ps[None, :])
        exact = np.asarray(GammaIntensityLaw(1.0, float(M)).moment(ps), float)
        for i, p in enumerate(ps):
            rows.append({"M": M, "p": float(p), "estimate": float(e.value[i]), "se": float(e.standard_error[i]),
                         "exact": float(exact[i]), "z": float((e.value[i] - exact[i]) / e.standard_error[i])})
    return rows


def _sampling_validator() -> list:
    from scipy import stats
    from scipy.special import gammaln

    from ..drivers import AmplitudeSqueezedDriver, BSVDriver, CoherentDriver, HeavyTailDriver, ThermalDriver
    from ..drivers.ensemble_sampling import sample_mode_coefficients
    from ..drivers.sampling import estimate, normal_order_moment, sample_drive
    from ..gaussian_multimode import MultimodeGaussianState
    from ..phasespace import coherent, displaced_squeezed, squeezed_vacuum, squeezing_for_nbar, thermal
    from ..phasespace.gaussian import GaussianState as PhaseSpaceState
    from ..states import GaussianState as QuadratureState
    key, out = "engines_sampling", []
    states = (coherent(1.2 + 0.5j), thermal(2.0), squeezed_vacuum(squeezing_for_nbar(3.0)), displaced_squeezed(0.8 - 0.4j, 0.6, 1.1))
    reps = (("wigner", "minimal"), ("husimi", "minimal"), ("positive-p", "minimal"), ("positive-p", "canonical"))
    # (d) 1: the orderings at quadrature
    worst, n_cmp = 0.0, 0
    for st in states:
        for rep, gauge in ((("P", "minimal"),) if st.is_positive("P") else ()) + reps:
            s = sample_drive(st, rep, 6, method="quadrature", gauge=gauge)
            for p, q in ((1, 1), (0, 2), (1, 2), (2, 2), (3, 3)):
                ref = complex(st.normal_moment(p, q))
                worst = max(worst, abs(complex(normal_order_moment(s, p, q).value) - ref) / max(1.0, abs(ref)))
                n_cmp += 1
    out.append(ValidationResult(key, "drive_orderings_exact", bool(worst < 1e-12), float(worst),
                                "<a^dag^p a^q> for (p, q) = (1,1), (0,2), (1,2), (2,2), (3,3) of a coherent, a thermal, a "
                                "squeezed-vacuum and a displaced squeezed state from the P (where positive), Wigner, Husimi and "
                                "positive-P (minimal and canonical gauge) quadratures of drivers.sampling (6 Gauss-Hermite nodes "
                                "per direction; the Wigner and Husimi ordering terms applied exactly) equal "
                                "GaussianState.normal_moment within 1e-12 relative",
                                detail=f"largest relative difference {worst:.1e} over {n_cmp} comparisons"))
    # (d) 2: the vacuum of the conventions
    worst = 0.0
    for st in states:
        mu, N, Mm = complex(st.mu[0]), st.N[0, 0], st.Mm[0, 0]
        pc = 0.5 * np.array([[np.real(N + Mm), np.imag(N + Mm)], [np.imag(N + Mm), np.real(N - Mm)]])
        for rep, add in (("P", 0.0), ("wigner", 0.25), ("husimi", 0.5)):
            if rep == "P" and not st.is_positive("P"):
                continue
            s = sample_drive(st, rep, 6, method="quadrature")
            xy = np.stack([s.points[:, 0].real - mu.real, s.points[:, 0].imag - mu.imag], axis=1)
            worst = max(worst, float(np.abs((xy * s.weights[:, None]).T @ xy - pc - add * np.eye(2)).max()))
    for qs in (QuadratureState.squeezed_vacuum(0.7, 0.4), QuadratureState.coherent(0.9 - 0.3j), QuadratureState(cov=1.7 * np.eye(2))):
        for rep, add in (("wigner", 0.0), ("husimi", 0.5)):
            s = sample_drive(qs, rep, 6, method="quadrature")
            xp = np.sqrt(2.0) * np.stack([s.points[:, 0].real, s.points[:, 0].imag], axis=1)
            m = s.weights @ xp
            cov = ((xp - m) * s.weights[:, None]).T @ (xp - m)
            worst = max(worst, float(np.abs(m - qs.mean).max()), float(np.abs(cov - qs.cov - add * np.eye(2)).max()),
                        abs(complex(normal_order_moment(s, 1, 1).value) - qs.mean_photon_number))
    r = 0.6
    tms = MultimodeGaussianState.two_mode_squeezed(r)
    s = sample_drive(tms, "wigner", 4, method="quadrature")
    a = s.points
    xp = np.sqrt(2.0) * np.stack([a[:, 0].real, a[:, 0].imag, a[:, 1].real, a[:, 1].imag], axis=1)
    worst = max(worst, float(np.abs((xp * s.weights[:, None]).T @ xp - tms.cov).max()),
                abs(complex(normal_order_moment(s, 1, 1).value) - np.sinh(r) ** 2),
                abs(abs(complex(normal_order_moment(s, [0, 0], [1, 1]).value)) - np.sinh(r) * np.cosh(r)))
    out.append(ValidationResult(key, "drive_vacuum_convention", bool(worst < 1e-12), float(worst),
                                "the Wigner and Husimi draws carry the vacuum of the library's conventions within 1e-12 at "
                                "quadrature: in photon units the covariance of (Re alpha, Im alpha) is the P covariance plus 1/4 "
                                "(W) or 1/2 (Q) per real component; in the quadrature units of states.GaussianState (vacuum 1/2) "
                                "the Wigner covariance is the state's own and the Husimi one adds 1/2; the two-mode squeezed vacuum "
                                "of gaussian_multimode (r = 0.6) has its 4 x 4 covariance as Wigner covariance, <a_1^dag a_1> = "
                                "sinh^2 r and |<a_1 a_2>| = sinh r cosh r",
                                detail=f"largest difference {worst:.1e}"))
    # (d) 3: plain draws are the library's samplers
    diff = 0.0
    sv, dsq = states[2], states[3]
    disp_th = PhaseSpaceState([0.8 - 0.2j], [[1.5]], [[0.0]])
    for st, rep, code in ((disp_th, "P", "P"), (dsq, "wigner", "W"), (dsq, "husimi", "Q"), (sv, "W", "W")):
        s = sample_drive(st, rep, 500, rng=np.random.default_rng(7))
        diff = max(diff, float(np.abs(s.points - st.sample(code, 500, np.random.default_rng(7))).max()))
    for gauge in ("minimal", "canonical"):
        s = sample_drive(dsq, "positive-p", 500, rng=np.random.default_rng(7), gauge=gauge)
        al, be, xi = dsq.sample_positive_p(500, np.random.default_rng(7), gauge)
        diff = max(diff, float(np.abs(s.points - al).max()), float(np.abs(s.conjugate - be).max()), float(np.abs(s.noise - xi).max()))
    for drv, M in ((BSVDriver(3), 3), (BSVDriver(2, statistics="twin_beam"), 2), (ThermalDriver(), 1), (CoherentDriver(), 1),
                   (AmplitudeSqueezedDriver(r=0.5, nbar=1e4), 1), (HeavyTailDriver(exponent=3.5), 1)):
        s = sample_drive(drv, "temporal-mode", 300, rng=np.random.default_rng(5))
        ref = sample_mode_coefficients(drv, 300, M, np.random.default_rng(5), stratified=False)
        diff = max(diff, float(np.abs(s.points - ref).max()))
    out.append(ValidationResult(key, "drive_plain_is_library_samplers", bool(diff == 0.0), float(diff),
                                "plain draws are the library's samplers bit for bit from the same seed: GaussianState.sample (P, W, "
                                "Q), GaussianState.sample_positive_p (both gauges, with the noise) and "
                                "ensemble_sampling.sample_mode_coefficients(stratified=False) for degenerate and twin-beam BSV, "
                                "thermal, coherent, amplitude-squeezed and heavy-tailed drivers",
                                detail=f"largest difference {diff:.1e} over 16 comparisons"))
    # (d) 4: log-strata on the k = 1/2 law
    a_, th, n, R = 0.5, 2.0, 400, 300
    ps = np.array([1.0, 2.0, 4.0, 6.0])
    exact = np.exp(ps * np.log(th) + gammaln(a_ + ps) - gammaln(a_))
    est, se2, plain = [], [], []
    for k in range(R):
        s = sample_drive(BSVDriver(1), "temporal-mode", n, method="log-strata", rng=k)
        e = estimate(s, s.intensities[:, None] ** ps[None, :])
        est.append(e.value)
        se2.append(e.standard_error ** 2)
        sp = sample_drive(BSVDriver(1), "temporal-mode", n, rng=10_000 + k)
        plain.append(float(sp.weights @ sp.intensities))
    est, se2 = np.array(est), np.array(se2)
    edges, sizes = s.meta["strata_edges"], np.bincount(s.strata)
    ok, rows = bool(s.meta["n_strata"] == 200 and np.all(sizes == 2)), []
    for i, p in enumerate(ps):
        v_log, terms = _sampling_strata_variance(edges, sizes, p, a_, th)
        v_plain = (np.exp(2 * p * np.log(th) + gammaln(a_ + 2 * p) - gammaln(a_)) - exact[i] ** 2) / n
        row = {"z": float((est[:, i].mean() - exact[i]) / (est[:, i].std(ddof=1) / np.sqrt(R))),
               "var": float(est[:, i].var(ddof=1) / v_log), "se2": float(se2[:, i].mean() / v_log),
               "h_eff": float(terms.sum() ** 2 / np.sum(terms**2)), "gain": float(v_plain / v_log)}
        ok = ok and abs(row["z"]) <= 4 and abs(row["var"] - 1) < 0.35 and abs(row["se2"] - 1) < 0.15 and row["h_eff"] >= 10 \
            and row["gain"] > 100
        rows.append(row)
    pv = float(np.var(plain, ddof=1) / (2.0 / n))
    ok = ok and abs(pv - 1) < 0.35
    worst = max(abs(x["var"] - 1) for x in rows)

    def fmt(name, f):
        return ", ".join(format(x[name], f) for x in rows)
    out.append(ValidationResult(key, "log_strata_k_half", bool(ok), float(worst),
                                "single-mode BSV (k = 1/2: X = c^2 ~ Gamma(1/2, 2)), n = 400 draws in 200 log-strata of two points, "
                                "300 seeded runs, <X^p> for p = 1, 2, 4, 6: unbiased within 4 sd/sqrt(300); the variance of the runs "
                                "equals the design's closed form (incomplete Gamma functions over its strata) within 35 % and the "
                                "mean analytic SE^2 within 15 % (with at least ten strata carrying it); the closed form lies more than "
                                "100 times below plain draws; plain runs of <X> have the variance 2/n within 35 %",
                                detail=f"p = 1, 2, 4, 6: bias {fmt('z', '+.2f')} sd/sqrt(R); variance over the closed form "
                                       f"{fmt('var', '.3f')}; <SE^2> over it {fmt('se2', '.3f')}; strata carrying it {fmt('h_eff', '.0f')}; "
                                       f"variance of plain draws over it {fmt('gain', '.3g')}; plain variance over 2/n {pv:.3f}"))
    # (d) 5: the Gamma law of the shot energies
    laws = ((BSVDriver(1), 0.5, 2.0), (BSVDriver(2), 1.0, 1.0), (BSVDriver(5), 2.5, 0.4),
            (BSVDriver(3, statistics="twin_beam"), 3.0, 1 / 3), (ThermalDriver(), 1.0, 1.0))
    ks, excess = [], []
    for i, (drv, ka, kt) in enumerate(laws):
        X = sample_drive(drv, "temporal-mode", 4000, rng=200 + i).intensities
        ks.append(float(np.sqrt(X.size) * stats.kstest(X, "gamma", args=(ka, 0, kt)).statistic))
        for method in ("stratified", "log-strata"):
            s = sample_drive(drv, "temporal-mode", 400, method=method, rng=300 + i)
            o = np.argsort(s.intensities)
            F = stats.gamma.cdf(s.intensities[o], ka, scale=kt)
            c = np.cumsum(s.weights[o])
            D = max(float(np.abs(c - F).max()), float(np.abs(c - s.weights[o] - F).max()))
            excess.append(D - float(s.meta["stratum_probabilities"].max()))
    out.append(ValidationResult(key, "temporal_mode_gamma_law", bool(max(ks) < 1.95 and max(excess) <= 1e-12), float(max(ks)),
                                "the relative pulse energies of the temporal-mode drive follow Gamma(M/2, 2/M) for M = 1, 2, 5 "
                                "degenerate BSV modes (ensemble_sampling's k = M/2), Gamma(3, 1/3) for one arm of a three-mode twin "
                                "beam and Gamma(1, 1) for thermal light: plain draws (n = 4000) have sqrt(n) D_n below 1.95 (the "
                                "0.1 % point of Kolmogorov's law), and strata (n = 400) obey |F_hat - F| <= max_h W_h everywhere",
                                detail="sqrt(n) D_n " + ", ".join(f"{x:.2f}" for x in ks)
                                       + f"; largest excess of |F_hat - F| over the bound {max(excess):.1e}"))
    # (d) 6: a tail-dominated moment
    ex = float(sv.normal_moment(4, 4).real)
    cover, vals = {}, []
    for method in ("log-strata", "stratified"):
        hits = 0
        for k in range(100):
            e = normal_order_moment(sample_drive(sv, "wigner", 2000, method=method, rng=500 + k), 4, 4)
            hits += bool(abs(e.value.real - ex) <= 2 * e.standard_error)
            if method == "log-strata":
                vals.append(float(e.value.real))
        cover[method] = hits / 100
    zt = float((np.mean(vals) - ex) / (np.std(vals, ddof=1) / 10.0))
    out.append(ValidationResult(key, "tail_moment_coverage",
                                bool(abs(zt) <= 4 and cover["log-strata"] >= 0.87 and cover["stratified"] < 0.87),
                                float(cover["log-strata"]),
                                "<a^dag^4 a^4> of squeezed vacuum (nbar = 3) from Wigner draws, n = 2000, 100 seeded runs: log-strata "
                                "are unbiased (4 sd/sqrt(100)) and their interval of two standard errors covers the exact value in at "
                                "least 87 % of the runs (nominal 95.4 %; 87 % is four binomial SD below); strata of equal probability, "
                                "whose last stratum holds 21 % of the moment with two points, fall below 87 % (the documented failure)",
                                detail=f"coverage: log-strata {cover['log-strata']:.2f}, equal probability {cover['stratified']:.2f}; "
                                       f"log-strata bias {zt:+.2f} sd/sqrt(R)"))
    # (d) 7: the control variate
    fp, fc, sc2, cp, cc = [], [], [], [], []
    for k in range(400):
        s = sample_drive(BSVDriver(1), "temporal-mode", 200, rng=k)
        c = s.points[:, 0].real
        e = estimate(s, c**2, control=(np.abs(c), np.sqrt(2 / np.pi)))
        fp.append(float(estimate(s, c**2).value))
        fc.append(float(e.value))
        sc2.append(float(e.standard_error) ** 2)
        cp.append(float(estimate(s, c).value))
        cc.append(float(estimate(s, c, control=(c**2, 1.0)).value))
    target = 1 - 1 / (np.pi - 2)
    ratio = float(np.var(fc, ddof=1) / np.var(fp, ddof=1))
    zc = float((np.mean(fc) - 1) / (np.std(fc, ddof=1) / 20.0))
    sr = float(np.mean(sc2) / np.var(fc, ddof=1))
    un = float(np.var(cc, ddof=1) / np.var(cp, ddof=1))
    out.append(ValidationResult(key, "control_variate_factor",
                                bool(abs(ratio / target - 1) < 0.4 and abs(zc) <= 4 and abs(sr - 1) < 0.35 and abs(un - 1) < 0.2),
                                ratio,
                                "single-mode BSV, plain draws (n = 200, 400 seeded runs): the relative energy X = c^2 with the control "
                                "|c| (exact mean sqrt(2/pi); rho^2 = 1/(pi - 2)) has its variance cut to 1 - rho^2 = 0.1240 within 40 %, "
                                "stays unbiased (4 sd/sqrt(400)), and its analytic SE^2 averages to its variance within 35 %; a control "
                                "that does not correlate (c against X) leaves the variance within 20 %",
                                detail=f"variance ratio {ratio:.4f} (closed form {target:.4f}); bias {zc:+.2f} sd/sqrt(R); <SE^2> over "
                                       f"the variance {sr:.3f}; without correlation {un:.4f}"))
    # (d) 8: the Rao-Wu bootstrap
    worst = 0.0
    for i, method in enumerate(("plain", "stratified", "log-strata", "importance")):
        s = sample_drive(sv, "husimi", 400, method=method, rng=70 + i)
        f = np.abs(s.points[:, 0]) ** 2
        worst = max(worst, abs(estimate(s, f, n_boot=2000, rng=1).standard_error / estimate(s, f).standard_error - 1))
    s = sample_drive(BSVDriver(1), "temporal-mode", 401, method="log-strata", rng=12)
    f = s.intensities**2
    var = 0.0
    for h in np.unique(s.strata):
        sel = s.strata == h
        fh = s.weights[sel] @ f[sel] / s.weights[sel].sum()
        var += sel.sum() / (sel.sum() - 1) * np.sum(s.weights[sel] ** 2 * (f[sel] - fh) ** 2)
    formula = abs(estimate(s, f).standard_error / np.sqrt(var) - 1)
    one = sample_drive(thermal(2.0), "wigner", 100, method="stratified", per_stratum=1, rng=0)
    nan_one = bool(np.isnan(estimate(one, one.intensities).standard_error))
    out.append(ValidationResult(key, "rao_wu_bootstrap", bool(worst < 0.08 and formula < 1e-12 and nan_one), float(worst),
                                "the bootstrap standard error (2000 replicas) of <|alpha|^2> of squeezed vacuum in the Husimi "
                                "representation (n = 400) equals the analytic one within 8 % for plain, stratified, log-strata and "
                                "importance draws (Rao-Wu replicas of n_h - 1 of the n_h points of a stratum); the analytic error is "
                                "sum_h n_h/(n_h - 1) sum w_i^2 (f_i - fbar_h)^2 written out stratum by stratum within 1e-12 (n = 401: "
                                "one stratum of three); one point per stratum gives no error (NaN)",
                                detail=f"largest |bootstrap / analytic - 1| {worst:.4f}; formula {formula:.1e}; NaN for one point per "
                                       f"stratum: {nan_one}"))
    # the check of cell drive-gamma-law
    cell = _sampling_cell_rows()
    zmax = max(abs(x["z"]) for x in cell)
    out.append(ValidationResult(key, "drive_gamma_law_cell", bool(zmax <= 4.0), float(zmax),
                                "cell drive-gamma-law: <E^p> of the temporal-mode BSVDriver(M) by log-strata (n = 4000 seeded draws) "
                                "equals GammaIntensityLaw(1, M).moment(p) for p = 2, 3, 4 and M = 1, 2, 4 within 4 standard errors",
                                detail="deviation / SE " + ", ".join(f"M={x['M']} p={x['p']:.0f}: {x['z']:+.2f}" for x in cell)))
    return out


META_SAMPLING = {
    ("engines_sampling", "drive_orderings_exact"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sampling", "drive_vacuum_convention"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sampling", "drive_plain_is_library_samplers"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_sampling", "log_strata_k_half"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sampling", "temporal_mode_gamma_law"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sampling", "tail_moment_coverage"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sampling", "control_variate_factor"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sampling", "rao_wu_bootstrap"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sampling", "drive_gamma_law_cell"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
}

VALIDATORS_SAMPLING = {"engines_sampling": _sampling_validator}


# ------------------------------------------------------------------------------ response_table
_register(BenchmarkDataset(
    key="engines_response_table", library_record=True,
    paper="ultrafastq: single-atom response tables with their interpolation error",
    reference="media.response_table; Lewenstein, Balcou, Ivanov, L'Huillier and Corkum, PRA 49, 2117 (1994); Itoh, Appl. "
              "Opt. 21, 2470 (1982); Hall and Meyer, J. Approx. Theory 16, 105 (1976); Rippa, Adv. Comput. Math. 11, 193 "
              "(1999)",
    platform="argon's SFA and its short orbits at 800 nm and the single-atom grid of the thin-target model, computed in the "
             "run; the cells at production settings (8-cycle pulses) from benchmarks/data/engines/response_table.json, "
             "recomputed live from the stored table and checked by a live SFA run",
    missing_for_quantitative=["none: identities and the library's own models"], **_COMMON))

_response_table_stored = "stored: benchmarks/data/engines/response_table.json (docs/engine_numbers_atoms_media.py response_table)"


def _response_table_roundoff(t, x, Om, t_c, power):
    """The round-off bound of a windowed transform at the frequencies Om: eps (1 + max|Om (t - t_c)|) Om^power dt
    sum|x| (the phase argument's own error times the l1 norm of the windowed signal, with the derivative factor)."""
    return np.finfo(float).eps * (1 + Om * np.max(np.abs(t - t_c))) * Om**power * (t[1] - t[0]) * np.sum(np.abs(x))


def _response_table_thin_target_live(t: dict) -> dict:
    """Cell response-table-thin-target from the stored inputs: the table rebuilt from the stored band amplitudes, its
    focal average and error estimate computed live, against the stored thin-target focal integral."""
    from ..media.response_table import ResponseTable, focal_average, interpolation_error
    s = t["settings"]
    tab = ResponseTable(t["orders"], t["intensities"], np.asarray(t["band_amplitudes"], float)[:, :, None, None])
    err = interpolation_error(tab, intensity_kind=s["intensity_kind"])
    fa = focal_average(tab, s["peak"], "thin", s["focal_nodes"], i_min_fraction=s["i_min_fraction"], error=err,
                       intensity_kind=s["intensity_kind"])
    rel = fa["yield"] / np.asarray(t["Y_ref"], float) - 1
    est = fa["error"] / fa["yield"]
    return {"ratio": float(np.max(np.abs(rel) / est)), "rel": rel, "estimate": est}


def _response_table_sfa_direct_live(t: dict) -> dict:
    """Cell response-table-sfa-direct from the stored inputs: the table rebuilt from the stored amplitudes, its focal
    averages and their bounds computed live, against the stored direct SFA sums at the same focal nodes."""
    from ..media.response_table import ResponseTable, focal_average, interpolation_error
    s = t["settings"]
    D = np.asarray(t["D_re"], float) + 1j * np.asarray(t["D_im"], float)
    tab = ResponseTable(t["orders"], t["intensities"], D[:, :, None, None])
    err = interpolation_error(tab)
    worst, rel = 0.0, 0.0
    for peak, yd in zip(s["peaks"], t["Y_direct"]):
        fa = focal_average(tab, peak, "thin", s["focal_nodes"], i_min_fraction=s["i_min_fraction"], error=err)
        yd = np.asarray(yd, float)
        worst = max(worst, float(np.max(np.abs(fa["yield"] - yd) / fa["error"])))
        rel = max(rel, float(np.max(np.abs(fa["yield"] / yd - 1))))
    return {"ratio": worst, "rel": rel}


def _response_table_validator() -> list:
    from ..ensembles.core import focal_volume
    from ..media.response_table import ResponseTable, focal_average, interpolation_error, sfa_response
    from ..propagation.harmonic_rz import _band_yields
    from ..propagation.macroscopic_bsv import single_atom_grid
    from ..semiclassical.sfa import sfa_dipole_response
    key, out = "engines_response_table", []
    Ip, w = 0.5792, 45.563352529 / 800.0
    orders = np.arange(11.0, 40.0, 2.0)
    fast = sfa_response(Ip, 4, pts_per_cycle=128)
    # the exact coefficient: the SFA's amplitude at its samples, the transform padded to 8 periods at the orders
    t_c = 0.5 * 4 * 2 * np.pi / w
    r = sfa_dipole_response(np.sqrt(2e14 / 3.50944758e16), w, Ip, n_cycles=4, pts_per_cycle=128, depletion=True,
                            cep=0.7 - w * t_c)
    axis, vals, _ = fast(2e14, 0.7, 800.0)
    t, x = np.asarray(r["t"]), np.asarray(r["dipole"]) * np.hanning(len(r["t"]))
    integer = np.abs(axis - np.rint(axis)) < 1e-9
    h = np.asarray(r["harmonics"])
    k = np.searchsorted(h, axis[~integer])
    e1 = float(np.max(np.abs(vals[~integer] - np.conj(np.asarray(r["amplitude"])[k]) * np.exp(-1j * h[k] * w * t_c))
                      / _response_table_roundoff(t, x, h[k] * w, t_c, 2)))
    q = axis[integer]
    X = np.fft.rfft(x, 8 * (t.size - 1) // 4) * (t[1] - t[0])
    pad = -(q * w) ** 2 * np.conj(X[(8 * q).astype(int)]) * np.exp(-1j * q * w * t_c)
    e2 = float(np.max(np.abs(vals[integer] - pad) / _response_table_roundoff(t, x, q * w, t_c, 2)))
    out.append(ValidationResult(key, "exact_coefficient_is_the_sfa_amplitude", bool(max(e1, e2) <= 1.0), max(e1, e2),
                                "the stored D_q = dt sum a w exp(i q omega (t - t_c)) equals the SFA's own amplitude at its "
                                "sampling frequencies and the transform zero-padded to 8 periods at the integer orders, within "
                                "the round-off bound eps (1 + max|Omega (t - t_c)|) Omega^2 dt sum|d w| (argon, 4 cycles, 2e14 "
                                "W/cm^2, CEP 0.7)", detail=f"samples {e1:.3f}, orders {e2:.3f} of the bound"))
    # the nodes of an intensity-CEP-wavelength table and the CEP antiperiodicity of the SFA
    tab = ResponseTable.build(fast, np.geomspace(1e14, 3e14, 3), np.linspace(0, 2 * np.pi, 4, endpoint=False),
                              (790.0, 810.0), orders)
    I, C, L = tab.intensities, tab.ceps, tab.wavelengths
    ii, jj, kk = (g.ravel() for g in np.meshgrid(np.arange(I.size), np.arange(C.size), np.arange(L.size), indexing="ij"))
    scale = np.abs(tab.D).reshape(tab.D.shape[0], -1).max(axis=1)
    en = max(float(np.max(np.abs(tab(I[ii], C[jj], L[kk], mode=m) - tab.D[:, ii, jj, kk].T) / scale))
             for m in ("logphase", "complex"))
    ea = float(np.max(np.abs(tab.D[:, :, 2:] + tab.D[:, :, :2])) / np.max(np.abs(tab.D)))
    out.append(ValidationResult(key, "nodes_reproduced_and_cep_antiperiodic", bool(en < 1e-12 and ea < 1e-11), en,
                                "the table reproduces every node of an intensity-CEP-wavelength grid in both modes (1e-12 of each "
                                "order's largest amplitude), and the SFA's inversion symmetry D(phi + pi) = -D(phi) holds at the "
                                "nodes (1e-11)", detail=f"nodes {en:.1e}; antiperiodicity {ea:.1e}"))
    # held-out intensities of the short orbits within the leave-one-out estimate; the focal average within its bound
    short = sfa_response(Ip, 4, pts_per_cycle=128, trajectories="short")
    so = np.arange(13.0, 36.0, 2.0)
    ts = ResponseTable.build(short, np.geomspace(1e14, 3e14, 17), orders=so)
    mid = np.sqrt(ts.intensities[1:] * ts.intensities[:-1])
    direct = ResponseTable.build(short, mid, orders=so).D[:, :, 0, 0].T
    err = interpolation_error(ts)
    ratio = np.abs(ts(mid) - direct) / ts.error_at(err, mid)
    rh = float(np.max(ratio))
    out.append(ValidationResult(key, "held_out_intensities_within_the_estimate", bool(rh <= 1.0), rh,
                                "argon's short orbits (4 cycles, 800 nm) at the 16 geometric midpoints of 17 nodes from 1e14 to "
                                "3e14 W/cm^2 (H13-H35) differ from the table by at most its leave-one-out estimate (factor 1)",
                                detail=f"largest ratio {rh:.3f}, median {float(np.median(ratio)):.3f}"))
    fa = focal_average(ts, 3e14, "thin", 6, i_min_fraction=1.0 / 3.0, error=err, response=short)
    rf = float(np.max(np.abs(fa["yield"] - fa["direct"]) / fa["error"]))
    nodes = np.array([m["intensity"] for m in focal_volume(6, peak=3e14, geometry="thin", i_min_fraction=1.0 / 3.0).members])
    tn = ResponseTable.build(fast, nodes, orders=orders)
    fn = focal_average(tn, 3e14, "thin", 6, i_min_fraction=1.0 / 3.0)
    en2 = float(np.max(np.abs(fn["yield"] / np.einsum("k,qk->q", fn["weights"], np.abs(tn.D[:, :, 0, 0]) ** 2) - 1)))
    out.append(ValidationResult(key, "focal_average_is_the_direct_sum", bool(en2 < 1e-12 and rf <= 1.0), rf,
                                "the focal average of a table whose nodes are the focal nodes is the direct sum (1e-12); between "
                                "the nodes the table's average differs from the direct SFA sum by at most its bound "
                                "sum w (2|D| e + e^2) (factor 1)",
                                detail=f"at the nodes {en2:.1e}; between them {rf:.3f} of the bound"))
    # the grid of harmonic_rz: round trip and band yields
    grid = single_atom_grid(np.geomspace(1e14, 3e14, 3), Ip=Ip, omega=0.057, n_cycles=2, pts_per_cycle=64)
    tg = ResponseTable.from_grid(grid)
    back = tg.to_grid()
    same = list(back) == list(grid) and all(
        (back[k2].tobytes() == v.tobytes()) if isinstance(v, np.ndarray) else back[k2] == v for k2, v in grid.items())
    qb = np.arange(11, 21, 2)
    B = _band_yields(grid, qb)
    eb = float(np.max(np.abs(np.abs(tg.D[np.searchsorted(tg.orders, qb), :, 0, 0].T) ** 2 - B) / B.max()))
    out.append(ValidationResult(key, "grid_round_trip_and_band_yields", bool(same and eb < 1e-14), eb,
                                "single_atom_grid -> ResponseTable.from_grid -> to_grid returns the grid bit for bit, and "
                                "|D_q|^2 are harmonic_rz's band yields (1e-14)",
                                detail=f"round trip {'exact' if same else 'differs'}; band yields {eb:.1e}"))
    # the two cells, recomputed live from the stored inputs, each with a live SFA run against the stored data
    d = _engine_data("response_table")
    tt = d.get("thin_target")
    if tt:
        live = _response_table_thin_target_live(tt)
        s = tt["settings"]
        kq = int(tt["regression_index"])
        g1 = single_atom_grid([tt["intensities"][kq]], Ip=s["Ip"], omega=s["omega"], n_cycles=s["n_cycles"],
                              pts_per_cycle=s["pts_per_cycle"], rate_model=s["rate_model"])
        b1 = np.sqrt(np.maximum(_band_yields(g1, np.asarray(tt["orders"], float))[0], 0.0))
        ref = np.asarray(tt["band_amplitudes"], float)[:, kq]
        reg = float(np.max(np.abs(b1 - ref)) / np.max(ref))
        drift = abs(live["ratio"] - float(tt["difference"])) / max(1.0, float(tt["difference"]))
        val, ok = live["ratio"], bool(live["ratio"] <= float(tt["tolerance"]) and reg <= 1e-9 and drift <= 1e-9)
        detail = (f"largest |Y_table/Y_ref - 1| over the estimate {val:.3f} (tolerance {float(tt['tolerance']):g}); "
                  f"|Y_table/Y_ref - 1| up to {float(np.max(np.abs(live['rel']))):.3f}, estimate "
                  f"{float(np.min(live['estimate'])):.2f}-{float(np.max(live['estimate'])):.2f}; live grid row against the "
                  f"stored one {reg:.1e}")
    else:
        val, ok, detail = -1.0, False, "no stored data (run docs/engine_numbers_atoms_media.py response_table)"
    out.append(ValidationResult(key, "thin_target_cell", ok, val,
                                "cell response-table-thin-target: from the single-atom grid of the thin-target model (argon, "
                                "ppt_p, 8 cycles, 60 intensities 1e13-1e15 W/cm^2), the table's focal average (linear in ln I) "
                                "meets the thin-target focal integral (macroscopic_spectrum, 384 shells at 2e14 W/cm^2) within "
                                "its own error estimate for H15-H45: the largest per-order |Y_table/Y_ref - 1| over the "
                                "relative estimate at most 1, stated before; recomputed live from the stored table, a live grid "
                                "row equal to the stored one within 1e-9", detail=detail))
    sd = d.get("sfa_direct")
    if sd:
        live = _response_table_sfa_direct_live(sd)
        s, rg = sd["settings"], sd["regression"]
        resp = sfa_response(s["Ip"], s["n_cycles"], pts_per_cycle=s["pts_per_cycle"], rate_model=s["rate_model"],
                            trajectories=s["trajectories"])
        one = ResponseTable.build(resp, [rg["intensity"]], orders=sd["orders"]).D[:, 0, 0, 0]
        ref = np.asarray(rg["D_re"], float) + 1j * np.asarray(rg["D_im"], float)
        reg = float(np.max(np.abs(one - ref)) / np.max(np.abs(ref)))
        drift = abs(live["ratio"] - float(sd["difference"])) / max(1.0, float(sd["difference"]))
        val, ok = live["ratio"], bool(live["ratio"] <= float(sd["tolerance"]) and reg <= 1e-9 and drift <= 1e-9)
        detail = (f"largest |Y - Y_direct| over the bound {val:.3f} (tolerance {float(sd['tolerance']):g}); "
                  f"|Y/Y_direct - 1| up to {live['rel']:.4f}; live direct SFA node against the stored one {reg:.1e}")
    else:
        val, ok, detail = -1.0, False, "no stored data (run docs/engine_numbers_atoms_media.py response_table)"
    out.append(ValidationResult(key, "sfa_direct_cell", ok, val,
                                "cell response-table-sfa-direct: argon's short orbits (8 cycles, 220 samples per cycle, 800 nm, "
                                "ppt_p) tabulated on 77 intensities from 1e13 to 4e14 W/cm^2; the table's focal averages of "
                                "|D_q|^2 (H11-H41; 32 thin-target shells from 0.1 of the peak at peaks 1e14, 2e14 and 4e14 "
                                "W/cm^2) differ from the direct SFA sums at the same nodes by at most their bound "
                                "sum w (2|D| e + e^2), stated before; recomputed live from the stored table, a live direct node "
                                "equal to the stored one within 1e-9", detail=detail))
    return out


META_RESPONSE_TABLE = {
    ("engines_response_table", "exact_coefficient_is_the_sfa_amplitude"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_response_table", "nodes_reproduced_and_cep_antiperiodic"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_response_table", "held_out_intensities_within_the_estimate"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_response_table", "focal_average_is_the_direct_sum"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_response_table", "grid_round_trip_and_band_yields"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_response_table", "thin_target_cell"): dict(kind="reference", parameter_source=_response_table_stored),
    ("engines_response_table", "sfa_direct_cell"): dict(kind="reference", parameter_source=_response_table_stored),
}

VALIDATORS_RESPONSE_TABLE = {"engines_response_table": _response_table_validator}


# ---------------------------------------------------------------------------- sources_protocol
_register(BenchmarkDataset(
    key="engines_sources_protocol", library_record=True,
    paper="ultrafastq: the sources protocol, the route chooser read from a source's "
          "capability, and the agreement of the harmonic-state routes where their domains overlap",
    reference="sources.protocol; qhhg.hierarchy.route_recommendation; cell atomic-source-qed-fock (sources.atomic against "
              "qedhhg.HarmonicModeQED); hybrid.TwoLevelEmitterSource; open_systems.cumulants_from_lindblad; "
              "Stammer et al., PRX Quantum 5, 010316 (2024)",
    platform="the six registered sources as small instances (the two-level oracle, a two-site Hubbard ring, a Lindblad "
             "emitter, an intraband wavepacket, the 1D and the 3D atom), sources built to break the protocol, the neon "
             "model atom in the setting of cell atomic-source-qed-fock (400 nm, 1e14 W/cm^2, two cycles, cavity length 1e10 a.u.) by the kernel, classical "
             "and exact two-mode QED routes, and the two-level emitter by its kernel, exact joint and regression routes, "
             "computed in the run",
    missing_for_quantitative=["an exact joint reference for the 3D atom (the electron and two quantized modes in 3D), to "
                              "carry the route agreement from the 1D atom to the 3D source"], **_COMMON))

_sources_protocol_built_in = ("hubbard", "intraband", "lindblad", "tdse3d_atomic", "tdse_atomic", "two_level")
# the recommended route per observable (traced_spectrum, harmonic_statistics, joint_driver_harmonic, harmonic_covariance,
# conditioned_state), stated from each source's capability before the run: an exact joint route only for the two-level
# emitter; a connected kernel above 1 % of the photons for all but the intraband wavepacket and the two variants with a
# vanishing kernel; a Gaussianity deficit above 1e-2 for the two-level emitter
_sources_protocol_expected = {
    "two_level": ("current_correlation", "fock_exact", "fock_exact", "current_correlation", "conditioning"),
    "hubbard": ("current_correlation", None, None, "current_correlation", None),
    "lindblad": ("current_correlation", None, None, "current_correlation", None),
    "tdse_atomic": ("current_correlation", None, None, "current_correlation", None),
    "tdse3d_atomic": ("current_correlation", None, None, "current_correlation", None),
    "intraband": ("current_correlation", "ensemble", None, "current_correlation", None),
    "hubbard, closed shell (U = 0)": ("ensemble", "ensemble", None, "current_correlation", None),
    "intraband, one crystal momentum": ("ensemble", "ensemble", None, "current_correlation", None),
}


def _sources_protocol_validator() -> list:
    from ..modes import harmonic_spec
    from ..qhhg.hierarchy import OBSERVABLES
    from ..sources import SOURCES, KernelSource
    from ..sources.collective import CollectiveSource
    from ..sources.protocol import (
        TOL_IDENTITY,
        TOL_PSD,
        atomic_route_agreement,
        check_source,
        example_source,
        protocol_report,
        route_table_for_source,
        two_level_route_agreement,
    )
    key, out = "engines_sources_protocol", []
    names = sorted(SOURCES)
    inst = {n: example_source(n) for n in names}
    rep = protocol_report(names, sources=inst)
    src = rep["sources"]
    ident = ("mean", "kernel_export", "kernel_hermitian", "contraction_homogeneity", "third_order")
    worst = max(float(r["checks"][c]["value"] or 0.0) for r in src.values() for c in ident if c in r["checks"])
    psd = min(float(r["checks"]["kernel_positive_semidefinite"]["value"]) for r in src.values())
    n_pass = sum(1 for n in names if src[n]["passed"])
    ok = bool(rep["all_passed"] and set(_sources_protocol_built_in) <= set(names))
    out.append(ValidationResult(key, "every_registered_source_satisfies_the_protocol", ok, float(n_pass),
                                "every registered source of sources.SOURCES, as its example instance, passes every required "
                                "check of sources.protocol.check_source: the exported mean and kernel are those its "
                                f"contractions use, the kernel Hermitian (within {TOL_IDENTITY:g} of s = max <d^2>) and "
                                f"positive semidefinite (smallest eigenvalue at least -{TOL_PSD:g} of max(largest, s)), the "
                                "ladder serves the declared order and refuses the next, the modes below the Nyquist "
                                "frequency, the Gaussian state physical to the order of the truncation, the declared regime "
                                "held, and exact_joint offered exactly when declared (computed: the number of sources "
                                "that pass)",
                                detail="; ".join(f"{n}: order {r['order']}, {r['n_times']} source times, through the "
                                                 f"{r['export']}" + ("" if r["passed"] else f", FAILED {r['failed']}")
                                                 for n, r in src.items())
                                       + f"; worst identity {worst:.1e} of its scale, smallest eigenvalue ratio {psd:.1e}"))
    base = example_source("two_level", pts_per_cycle=40)
    cases = (("a collective source declaring the exact joint route of its emitter", CollectiveSource(base, 2, 0.2),
              {"exact_joint"}),
             ("state:L without the mixed provider", KernelSource(base.d_mean, base.kernel, base.t, base.modes, base.coupling,
                                                                 "plain3", base.three_point), {"third_order"}),
             ("a kernel that is not a covariance", KernelSource(base.d_mean, -base.kernel, base.t, base.modes, base.coupling,
                                                                "negative"), {"kernel_positive_semidefinite"}),
             ("a mode above the Nyquist frequency", KernelSource(base.d_mean, base.kernel, base.t, harmonic_spec(1.0, [25]),
                                                                 base.coupling, "fast"), {"time_grid"}))
    control = check_source(base, run_exact_joint=False)["passed"]
    found = []
    for name, s, expect in cases:
        r = check_source(s, run_exact_joint=False)
        found.append((name, bool(not r["passed"] and expect <= set(r["failed"])), r["failed"]))
    n_ref = sum(1 for _, hit, _ in found if hit)
    out.append(ValidationResult(key, "the_check_refuses_sources_that_break_the_protocol", bool(control and n_ref == len(cases)),
                                float(n_ref), "the protocol check fails each of four sources built to break the protocol on "
                                "the check that names the violation, while the unaltered emitter passes (computed: the "
                                "violations found)",
                                detail="; ".join(f"{n}: {'refused' if hit else 'MISSED'} ({', '.join(f)})" for n, hit, f in found)
                                       + f"; the two-level emitter on 241 source times {'passes' if control else 'FAILS'}"))
    variants = {n: inst[n] for n in _sources_protocol_built_in}
    variants["hubbard, closed shell (U = 0)"] = example_source("hubbard", U=0.0)
    variants["intraband, one crystal momentum"] = example_source("intraband", thermal_spread=0.0)
    match, total, bad = 0, 0, []
    for name, s in variants.items():
        table = route_table_for_source(s)
        joint = "exact_joint" in s.capability().provides
        for obs, want in zip(OBSERVABLES, _sources_protocol_expected[name]):
            r = table[obs]
            ok = r["recommended"] == want and not ({"gaussian_expansion", "linearized"} & set(r["applicable"]))
            if obs in ("joint_driver_harmonic", "conditioned_state"):
                ok = ok and bool(r["applicable"]) == joint
            if obs in ("traced_spectrum", "harmonic_statistics"):
                ok = ok and ("ensemble" in r["applicable"]) == (max(r["evidence"]["connected_share"]) <= 0.01)
            pick = r["route_recommendation"]["recommended"]
            ok = ok and not (pick in r["applicable"] and pick != r["recommended"])
            total += 1
            match += int(ok)
            if not ok:
                bad.append(f"{name}/{obs}: {r['recommended']}")
    out.append(ValidationResult(key, "the_route_chooser_follows_the_capability", bool(match == total), float(match),
                                "for the six registered sources and two with a vanishing kernel, the route that "
                                "sources.protocol.route_recommendation_for_source recommends for each of the five "
                                "observables is the one stated from the capability before the run: fock_exact and "
                                "conditioning exactly with exact_joint, the ensemble exactly while the connected kernel "
                                "carries at most 1 % of every mode's photons, never the two routes of the driver's "
                                "fluctuations, and route_recommendation's own pick wherever the source serves it "
                                f"(computed: the cases that hold, of {total})",
                                detail=("all hold" if not bad else "differ: " + "; ".join(bad))
                                       + "; recommended for the traced spectrum: "
                                       + ", ".join(f"{n} {_sources_protocol_expected[n][0]}" for n in variants)))
    a = atomic_route_agreement()
    dv, tl, info, ch = a["deviations"], a["tolerances"], a["information"], a["chooser"]
    r_cc, r_ex = a["routes"]["current_correlation"], a["routes"]["fock_exact"]
    out.append(ValidationResult(key, "coherent_part_of_the_kernel_route_is_the_classical_emission",
                                bool(dv["coherent_kernel_vs_classical"] <= tl["coherent_kernel_vs_classical"]),
                                float(dv["coherent_kernel_vs_classical"]),
                                "the coherent amplitudes of the kernel route (the source's first cumulant) and of the "
                                "classical route of a coherent driver (the dipole of media.tdse1d.TDSEAtom1D.propagate on "
                                "the same grid, potential and initial state, radiated into the modes) agree to round-off: "
                                f"within {tl['coherent_kernel_vs_classical']:g} of the l1 scale c_q sum_k w_k f_k |d(t_k)| "
                                "(the same split step in both codes)",
                                detail=f"the setting of cell atomic-source-qed-fock (neon model atom, 400 nm, 1e14 W/cm^2, two cycles, cavity length "
                                       f"1e10 a.u.), H3 and H5, {a['setup']['n_source_times']} source times: "
                                       f"{dv['coherent_kernel_vs_classical']:.1e} of the scale "
                                       f"({info['coherent_kernel_vs_classical_relative']:.1e} relative); the kernel run's mean "
                                       f"is the classical dipole within {info['mean_kernel_vs_classical']:.1e}"))
    ok = all(dv[k] <= tl[k] for k in ("photons_kernel_vs_exact", "coherent_kernel_vs_exact", "coherent_classical_vs_exact"))
    out.append(ValidationResult(key, "kernel_and_exact_routes_agree_on_the_atom", bool(ok), float(dv["photons_kernel_vs_exact"]),
                                "in cell atomic-source-qed-fock's setting the photon numbers of the kernel route (Yoshida steps, the exact "
                                "route's integrator) and of the exact two-mode QED route (qed-fock, Fock cutoff 1) agree "
                                f"within {tl['photons_kernel_vs_exact']:g} relative, and the coherent amplitudes of the "
                                "kernel and of the classical route agree with the exact ones within "
                                f"{tl['coherent_kernel_vs_exact']:g} (the tolerance of cell atomic-source-qed-fock; computed: the largest photon "
                                "deviation)",
                                detail=f"photons H3 {r_cc['photons'][0]:.4e} against {r_ex['photons'][0]:.4e}, H5 "
                                       f"{r_cc['photons'][1]:.4e} against {r_ex['photons'][1]:.4e}; amplitudes: kernel "
                                       f"{dv['coherent_kernel_vs_exact']:.1e}, classical {dv['coherent_classical_vs_exact']:.1e}; "
                                       f"the kernel at second order misses the photons by "
                                       f"{100 * info['photons_kernel_order2_vs_exact']:.1f} %"))
    share = info["connected_share"]
    ens = info["ensemble_photons_over_exact"]
    # the ensemble route's domain: the connected kernel carries at most 1 % of every mode's photons (the chooser's
    # connected tolerance).  From the stationary ground state the connected kernel carries 10-19 %, ten times the
    # ensemble's bound
    ok = bool(ch["consistent"] and "ensemble" in ch["excluded"] and min(share) > 0.01
              and all(abs(x - 1.0) > tl["photons_kernel_vs_exact"] for x in ens))
    out.append(ValidationResult(key, "ensemble_route_is_outside_its_domain_for_the_atoms_photons", ok, float(min(share)),
                                "the connected kernel carries more than the 1 % of every mode's photons that the ensemble "
                                "route allows (the chooser's connected tolerance): the chooser (given the exact engine "
                                "qed-fock) enables exactly the kernel and exact routes for the traced spectrum and excludes "
                                "the ensemble, whose photon numbers (the coherent emission of the mean dipole) miss the exact "
                                "ones by more than the 1 % of cell atomic-source-qed-fock (computed: the smallest connected share)",
                                detail=f"connected share {100 * share[0]:.1f} % (H3) and {100 * share[1]:.1f} % (H5); the "
                                       f"ensemble gives {100 * ens[0]:.2f} % and {100 * ens[1]:.2f} % of the exact photon "
                                       f"numbers; applicable {ch['applicable']}"))
    t2 = two_level_route_agreement(source=inst["two_level"])
    gp, tt = t2["grouped"], t2["tolerances"]
    ok = all(t2["passed"][k] for k in ("moments_kernel_vs_exact", "third_kernel_vs_exact", "squeezing_kernel_vs_exact"))
    out.append(ValidationResult(key, "two_level_kernel_route_agrees_with_its_exact_joint_route", bool(ok),
                                float(gp["moments_kernel_vs_exact"]),
                                "the two-level emitter at g = 0.0025: alpha, N, M and the photon number of the kernel route "
                                f"within {tt['moments_kernel_vs_exact']:g} of the exact joint state's, kappa_3 and kappa_21 "
                                f"within {tt['third_kernel_vs_exact']:g}, the squeezing coefficient within "
                                f"{tt['squeezing_kernel_vs_exact']:g} (computed: the largest moment deviation)",
                                detail=", ".join(f"{k} {v:.2e}" for k, v in t2["deviations"].items())
                                       + f"; Gaussianity deficit {t2['deficit']:.2f}; top Fock level {t2['top_fock_population']:.0e}"))
    out.append(ValidationResult(key, "regression_route_is_the_kernel_route", bool(t2["passed"]["regression_vs_kernel"]),
                                float(gp["regression_vs_kernel"]),
                                "the Lindblad regression route without dissipation (sources.lindblad_source) gives the "
                                "two-level emitter's alpha, N and M of the kernel route within "
                                f"{tt['regression_vs_kernel']:g} relative (the same kernel by the regression theorem)",
                                detail=f"{gp['regression_vs_kernel']:.1e} on {t2['n_times']} source times"))
    return out


META_SOURCES_PROTOCOL = {
    ("engines_sources_protocol", "every_registered_source_satisfies_the_protocol"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sources_protocol", "the_check_refuses_sources_that_break_the_protocol"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sources_protocol", "the_route_chooser_follows_the_capability"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sources_protocol", "coherent_part_of_the_kernel_route_is_the_classical_emission"): dict(kind=_ANALYTIC,
                                                                                                    parameter_source=_CHOSEN),
    ("engines_sources_protocol", "kernel_and_exact_routes_agree_on_the_atom"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_sources_protocol", "ensemble_route_is_outside_its_domain_for_the_atoms_photons"): dict(kind=_ANALYTIC,
                                                                                                   parameter_source=_CHOSEN),
    ("engines_sources_protocol", "two_level_kernel_route_agrees_with_its_exact_joint_route"): dict(kind=_ANALYTIC,
                                                                                                 parameter_source=_CHOSEN),
    ("engines_sources_protocol", "regression_route_is_the_kernel_route"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
}
VALIDATORS_SOURCES_PROTOCOL = {"engines_sources_protocol": _sources_protocol_validator}


# ---------------------------------------------------------------------------------------- uppe
_register(BenchmarkDataset(
    key="engines_uppe", library_record=True,
    paper="ultrafastq: carrier-resolved driver propagation in gases with the unidirectional "
          "pulse propagation equation",
    reference="propagation.uppe; Kolesik and Moloney, PRE 70, 036604 (2004); Couairon, Brambilla, Corti, Majus, de J. "
              "Ramirez-Gongora and Kolesik, Eur. Phys. J. Special Topics 199, 5 (2011); Borzsonyi, Heiner, Kalashnikov, "
              "Kovacs and Osvay, Appl. Opt. 47, 4856 (2008); Rosen, Phys. Rev. 139, A539 (1965)",
    platform="closed forms (the angular spectrum of a focused Gaussian beam, the Taylor coefficients of the Sellmeier index, "
             "the steepened carrier of a Kerr plane wave, the first-order plasma blue shift, the transfer function of a "
             "collisional plasma, the energy theorem and the drift energy of electrons born at rest), computed in the run; "
             "cell uppe-envelope-limit against propagation.driver_rzt at production settings from "
             "benchmarks/data/engines/uppe.json, its first segment recomputed live",
    missing_for_quantitative=["an independent UPPE code (MMA, or Luna.jl) on the cases of the cell",
                              "measured energies, spectra and electron densities of a gas cell"], **_COMMON))

_uppe_stored = "stored: benchmarks/data/engines/uppe.json (docs/engine_numbers_atoms_media.py uppe)"
_uppe_borzsonyi = "published: Borzsonyi et al., Appl. Opt. 47, 4856 (2008)"


def _uppe_bessel01(x):
    """J0(x) and J1(x) from their power series (|x| < 1: twelve terms are exact to round-off)."""
    j0 = sum((-1) ** k * (x / 2) ** (2 * k) / math.factorial(k) ** 2 for k in range(12))
    j1 = sum((-1) ** k * (x / 2) ** (2 * k + 1) / (math.factorial(k) * math.factorial(k + 1)) for k in range(12))
    return j0, j1


def _uppe_inst_freq(uppe, E, t, band=None):
    """-d arg E_a / dt and |E_a| of a real field from its analytic field (spectral derivative)."""
    om = 2 * np.pi * np.fft.rfftfreq(t.size, t[1] - t[0])
    Ea = uppe.analytic_signal(E, t, band)
    dEa = uppe.analytic_signal(np.fft.irfft(np.fft.rfft(E) * (1j * om), n=t.size), t, band)
    a2 = np.abs(Ea) ** 2
    return -np.imag(np.conj(Ea) * dEa) / np.where(a2 > 0, a2, 1.0), np.abs(Ea)


def _uppe_peak(y):
    """The maximum of a sampled, locally Gaussian peak: the parabola through ln y at the largest sample."""
    i = int(np.argmax(y))
    lm, l0, lp = np.log(y[i - 1]), np.log(y[i]), np.log(y[i + 1])
    return float(np.exp(l0 - (lp - lm) ** 2 / (8 * (lp - 2 * l0 + lm))))


def _uppe_beam():
    """A Gaussian beam (w0 = 50 um, 800 nm, 10 fs) through +-2 z_R in vacuum: the on-axis amplitude of three frequencies
    of the pulse against the exact (non-paraxial) angular-spectrum integral and the paraxial q(z0)/q(z), the rms width
    against the paraxial w(z), and the energy."""
    from ..propagation import uppe
    from ..propagation.driver_rzt import C, Gas, radial_weights
    from ..propagation.hankel import QDHT
    from ..propagation.harmonic_rz import gaussian_driver
    lam, w0 = 800e-9, 50e-6
    k0, zR = 2 * np.pi / lam, np.pi * w0**2 / lam
    z0 = -2 * zR
    q = QDHT(64, 6 * w0 * np.sqrt(5))
    t = (np.arange(1024) - 512) * lam / C / 16
    A = 1e9 * gaussian_driver(q.r, z0, w0, 2 * zR)[:, None] * np.exp(-t**2 / (2 * (10e-15) ** 2))[None, :]
    zs = z0 + np.arange(5) * zR
    r = uppe.propagate_uppe(uppe.field_from_envelope(A, t, lam), t, q, zs, Gas(n2=0.0, rho_nt=0.0, plasma=False, losses=False),
                            species=None, kerr=False, record_fields=True)
    a = 1 / (w0**2 * (1 + 1j * z0 / zR))                      # the input profile exp(-a r^2) / (1 + i z0/zR)
    xg, wg = np.polynomial.legendre.leggauss(24)
    edges = np.linspace(0.0, 12 / (np.pi * w0), 301)
    nu = 0.5 * (edges[1:, None] - edges[:-1, None]) * (xg[None, :] + 1) + edges[:-1, None]
    ww = 0.5 * (edges[1:, None] - edges[:-1, None]) * wg[None, :]
    F = (np.pi / a) * np.exp(-np.pi**2 * nu**2 / a)
    om_all = 2 * np.pi * np.fft.rfftfreq(t.size, t[1] - t[0])
    wts = radial_weights(q)
    ex, par, wid, bound, gouy = 0.0, 0.0, 0.0, np.inf, (0.0, 0.0)
    for f in (0.97, 1.0, 1.03):                                  # within the pulse spectrum (1/T0 = 0.04 omega0)
        m = int(np.argmin(np.abs(r["omega"] - f * k0 * C)))
        k = float(r["omega"][m] / C)
        ratio = r["axis_amplitude"][:, m] / r["axis_amplitude"][0, m]
        exact = np.array([np.sum(ww * 2 * np.pi * F * np.exp(1j * (np.sqrt(k**2 - 4 * np.pi**2 * nu**2) - k) * dz) * nu)
                          for dz in zs - z0])
        qz0 = (k / k0) * (z0 - 1j * zR)                         # the profile is a Gaussian beam of q = (k/k0)(z - i zR)
        mt = int(np.argmin(np.abs(om_all - r["omega"][m])))
        prof = np.abs(np.array([np.fft.rfft(fl, axis=1)[:, mt] for fl in r["fields"]])) ** 2
        w_rms = np.sqrt(2 * np.sum(wts * q.r**2 * prof, axis=1) / np.sum(wts * prof, axis=1))
        w_par = np.sqrt(2 * np.abs(qz0 + zs - z0) ** 2 / (k * (k / k0) * zR))
        ex = max(ex, float(np.max(np.abs(ratio - exact / exact[0]))))
        par = max(par, float(np.max(np.abs(ratio - qz0 / (qz0 + zs - z0)))))
        wid = max(wid, float(np.max(np.abs(w_rms / w_par - 1))))
        bound = min(bound, 40 / (k * w0) ** 2)
        if f == 1.0:
            gouy = (float(np.angle(ratio[-1])), float(np.angle(qz0 / (qz0 + zs[-1] - z0))))
    return {"exact": ex, "paraxial": par, "width": wid, "bound": float(bound), "gouy_uppe": gouy[0], "gouy_paraxial": gouy[1],
            "energy": float(np.max(np.abs(r["energy"] / r["energy"][0] - 1))), "kw0": float(k0 * w0)}


def _uppe_dispersion():
    """A 6 fs pulse (field half-width at 1/e) through 10 cm of argon at 5 bar in the frame moving at c: the centroid delay,
    the time-frequency covariance and the variance growth against the closed-form Taylor coefficients of the Sellmeier
    index, with tolerances of ten times the first neglected terms."""
    from ..propagation import uppe
    from ..propagation.driver_rzt import C, Gas
    lam = 800e-9
    rho, L, T0 = 5 * uppe.BORZSONYI_DENSITY, 0.1, 6e-15
    t = (np.arange(8192) - 2048) * lam / C / 16
    E0 = 1e9 * np.exp(-t**2 / (2 * T0**2)) * np.cos(2 * np.pi * C / lam * t)
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], Gas(n2=0.0, rho_nt=rho, plasma=False, losses=False), species="Ar",
                            kerr=False, frame_velocity=C)
    k = uppe.dispersion_coefficients("Ar", rho, lam, order=7)["k"]
    W2, W4, W6 = 1 / (2 * T0**2), 3 / (4 * T0**4), 15 / (8 * T0**6)
    delay = (k[1] - 1 / C) * L + k[3] * L / 2 * W2 + k[5] * L / 24 * W4
    cov = k[2] * L * W2 + k[4] * L / 6 * W4
    dvar = (k[2] * L) ** 2 * W2 + (k[3] * L / 2) ** 2 * (W4 - W2**2) + 2 * (k[2] * L) * (k[4] * L / 6) * W4
    tol_delay = 10 * abs(k[7] * L / 720 * W6) + 1e-12 * delay
    tol_cov = 10 * abs(k[6] * L / 120 * W6)
    tol_var = 10 * (abs(k[4] * L / 6) ** 2 * W6 + 2 * abs(k[2] * L * k[6] * L / 120) * W6 + 2 * abs(k[3] * L / 2 * k[5] * L / 24) * W6)
    mom = []
    for E in (E0, r["E"]):
        wi, amp = _uppe_inst_freq(uppe, E, t)
        p = amp**2 / np.sum(amp**2)
        tm, wm = np.sum(t * p), np.sum(wi * p)
        mom.append((tm, np.sum((t - tm) ** 2 * p), np.sum((t - tm) * (wi - wm) * p)))
    (m0, v0, c0), (m1, v1, c1) = mom
    fs = 1e15
    return {"delay_fs": float(delay * fs), "delay_err_fs": float((m1 - m0 - delay) * fs), "delay_tol_fs": float(tol_delay * fs),
            "cov": float(cov), "cov_err": float(c1 - c0 - cov), "cov_tol": float(tol_cov),
            "dvar_fs2": float(dvar * fs**2), "dvar_err_fs2": float((v1 - v0 - dvar) * fs**2), "dvar_tol_fs2": float(tol_var * fs**2),
            "gdd_fs2": float(k[2] * L * fs**2), "var0_err": float(abs(v0 - T0**2 / 2) / T0**2), "T0_fs": T0 * fs,
            "bar": rho / uppe.BORZSONYI_DENSITY, "L_cm": L * 100}


def _uppe_kerr():
    """Kerr only, in vacuum, plane wave (1e14 W/cm^2, 30 fs, n2 = 1e-23 m^2/W, k0 n2 I L = 0.02): the field against the
    exact steepened carrier E0(tau - 2 eps0 n2 E^2 L) (Newton per sample), the energy, and the fundamental's phase at the
    peak against the CW closed form x - atan(J1(x)/J0(x)) and against k0 n2 I L."""
    from ..propagation import uppe
    from ..propagation.driver_rzt import EPS0, C, Gas
    lam, n2, I0, phi = 800e-9, 1e-23, 1e18, 0.02
    w0c = 2 * np.pi * C / lam
    k0 = w0c / C
    L = phi / (k0 * n2 * I0)
    T0 = 30e-15 / (2 * np.sqrt(np.log(2)))
    t = (np.arange(8192) - 4096) * lam / C / 64
    amp = np.sqrt(2 * I0 / (EPS0 * C))

    def pulse(s):
        return amp * np.exp(-s**2 / (2 * T0**2)) * np.cos(w0c * s)
    E0 = pulse(t)
    beta = 2 * EPS0 * n2
    Ex = E0.copy()
    for _ in range(50):
        s = t - beta * L * Ex**2
        dE0 = amp * np.exp(-s**2 / (2 * T0**2)) * (-s / T0**2 * np.cos(w0c * s) - w0c * np.sin(w0c * s))
        step = (Ex - pulse(s)) / (1 + dE0 * 2 * beta * L * Ex)
        Ex = Ex - step
        if np.max(np.abs(step)) < 1e-14 * amp:
            break
    oob = float(2 * np.sum(np.abs(np.fft.rfft(Ex))[t.size // 4:]) / t.size / amp)
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], Gas(n2=n2, rho_nt=0.0, plasma=False, losses=False), species=None, rtol=1e-10)
    band = (0.0, 2 * w0c)
    Ain = uppe.envelope_from_field(E0, t, lam, band)
    Aout = uppe.envelope_from_field(r["E"], t, lam, band)
    i = int(np.argmax(np.abs(Ain)))
    ph = float(np.angle(Aout[i] / Ain[i]))
    x = 2 * k0 * n2 * I0 * L
    j0, j1 = _uppe_bessel01(x)
    cw = x - math.atan(j1 / j0)
    tol = 1 / (w0c * T0) ** 2
    return {"field": float(np.max(np.abs(r["E"] - Ex)) / amp), "field_tol": 3 * oob + 1e-8, "out_of_band": oob,
            "energy": float(abs(r["energy"][1] / r["energy"][0] - 1)), "kerr_work": float(abs(r["kerr_work"][1]) / r["energy"][0]),
            "phase_cw": ph / cw - 1, "phase_spm": ph / (k0 * n2 * I0 * L) - 1, "tol_cw": tol, "tol_spm": tol + phi**2 / 6,
            "phi": phi, "cw_over_spm": cw / (k0 * n2 * I0 * L) - 1}


def _uppe_blue():
    """Ionization (ADK, argon) and the free-electron current only, plane wave in vacuum (2e14 W/cm^2, 60 fs, 0.1 bar):
    the fundamental's instantaneous-frequency shift against (k0 / 2 rho_c) d/dtau int rho_bar dz (rho_bar: the density
    low-passed below omega0), tolerance (omega0 sigma)^-2 + phi_max / (omega0 sigma) of the largest shift."""
    from ..propagation import uppe
    from ..propagation.driver_rzt import AU_INTENSITY_WM2, EPS0, ME, QE, C, Gas
    lam, I0, fwhm, phi_max, Ip = 800e-9, 2e18, 60e-15, 0.05, 0.5792
    w0c = 2 * np.pi * C / lam
    k0 = w0c / C
    rho_c = EPS0 * ME * w0c**2 / QE**2
    T0 = fwhm / (2 * np.sqrt(np.log(2)))
    t = (np.arange(8192) - 4096) * lam / C / 32
    E0 = np.sqrt(2 * I0 / (EPS0 * C)) * np.exp(-t**2 / (2 * T0**2)) * np.cos(w0c * t)
    gas = Gas(n2=0.0, rho_nt=2.5e24, Ip=Ip, rate_model="adk", plasma=True, losses=False)
    rho_end = float(uppe.propagate_uppe(E0, t, None, [0.0, 1e-9], gas, species=None, kerr=False)["rho_axis"][0, -1])
    L = phi_max * 2 * rho_c / (k0 * rho_end)
    zs = np.linspace(0.0, L, 9)
    r = uppe.propagate_uppe(E0, t, None, zs, gas, species=None, kerr=False, rtol=1e-9)
    band = (0.5 * w0c, 1.5 * w0c)
    w_in, a_in = _uppe_inst_freq(uppe, E0, t, band)
    w_out, _ = _uppe_inst_freq(uppe, r["E"], t, band)
    dt = t[1] - t[0]
    rho = r["rho_axis"]
    drho = np.zeros_like(rho)
    drho[:, 1:-1] = (rho[:, 2:] - rho[:, :-2]) / (2 * dt)
    X = np.fft.rfft(drho, axis=1)
    X[:, 2 * np.pi * np.fft.rfftfreq(t.size, dt) >= w0c] = 0.0
    simpson = np.array([1, 4, 2, 4, 2, 4, 2, 4, 1]) * (zs[1] - zs[0]) / 3
    shift = k0 / (2 * rho_c) * np.einsum("z,zt->t", simpson, np.fft.irfft(X, n=t.size, axis=1))
    F0 = np.sqrt(I0 / AU_INTENSITY_WM2)
    sigma = T0 * np.sqrt(3 * F0 / (2 * (2 * Ip) ** 1.5))
    sel = a_in > 0.1 * a_in.max()
    big = float(np.max(np.abs(shift[sel])))
    return {"rel": float(np.max(np.abs(w_out - w_in - shift)[sel]) / big), "tol": 1 / (w0c * sigma) ** 2 + phi_max / (w0c * sigma),
            "shift_over_w0": float(np.max(shift[sel]) / w0c), "guard": float(np.max(shift[sel]) / (0.5 * phi_max / (np.sqrt(2 * np.pi) * sigma))),
            "ionization": rho_end / 2.5e24, "L_um": L * 1e6, "sigma_fs": sigma * 1e15}


def _uppe_drude():
    """A uniform pre-formed plasma (1e24 m^-3) with Drude collisions (100 fs), plane wave in vacuum, 1 mm: every frequency
    against exp(-(omega_p^2 L / 2c) / (nu_c - i omega)); without collisions the energy."""
    from ..propagation import uppe
    from ..propagation.driver_rzt import EPS0, ME, QE, C, Gas
    lam = 800e-9
    w0c = 2 * np.pi * C / lam
    t = (np.arange(2048) - 1024) * lam / C / 16
    E0 = 1e9 * np.exp(-t**2 / (2 * (20e-15) ** 2)) * np.cos(w0c * t)
    rho0, tau_c, L = 1e24, 100e-15, 1e-3
    gas = Gas(n2=0.0, rho_nt=2.5e25, plasma=True, losses=False)
    r = uppe.propagate_uppe(E0, t, None, [0.0, L], gas, species=None, kerr=False, ionization=False, electron_density0=rho0,
                            collision_time=tau_c, rtol=1e-10)
    wp2 = QE**2 * rho0 / (EPS0 * ME)
    exact = np.exp(-(wp2 * L / (2 * C)) / (1 / tau_c - 1j * r["omega"]))
    a0 = r["axis_amplitude"][0]
    sel = np.abs(a0) > 1e-3 * np.abs(a0).max()
    r2 = uppe.propagate_uppe(E0, t, None, [0.0, L], gas, species=None, kerr=False, ionization=False, electron_density0=rho0,
                             rtol=1e-10)
    m = int(np.argmin(np.abs(r["omega"] - w0c)))
    return {"transfer": float(np.max(np.abs(r["axis_amplitude"][1] / a0 - exact)[sel])),
            "energy": float(abs(r2["energy"][1] / r2["energy"][0] - 1)), "phase_w0": float(-np.angle(exact[m])),
            "absorption_w0": float(1 - abs(exact[m]))}


def _uppe_energy():
    """The energy theorem dU/dz = -int int E (dP/dt + J): a focused beam in argon (Kerr, Sellmeier index, pre-formed
    plasma; conserved), a plane wave with Kerr, ionization, plasma and losses (the works), the ionization energy I_p per
    electron, and the work of the free-electron current over a thin slab against the drift energy of electrons born at
    rest."""
    from ..propagation import uppe
    from ..propagation.driver_rzt import EPS0, HARTREE_J, ME, QE, C, Gas
    from ..propagation.hankel import QDHT
    from ..propagation.harmonic_rz import gaussian_driver
    from ..semiclassical.sfa import adk_rate_absolute
    lam, Ip = 800e-9, 0.5792
    w0c = 2 * np.pi * C / lam
    w0 = 40e-6
    zR = np.pi * w0**2 / lam
    q = QDHT(32, 5 * w0 * np.sqrt(2))
    t = (np.arange(512) - 256) * lam / C / 16
    A = np.sqrt(3e17) * gaussian_driver(q.r, -zR, w0, 2 * zR)[:, None] * np.exp(-t**2 / (2 * (10e-15) ** 2))[None, :]
    r = uppe.propagate_uppe(uppe.field_from_envelope(A, t, lam), t, q, [0.0, zR, 2 * zR], Gas(n2=1e-23, rho_nt=2.5e25, plasma=True,
                            losses=False), species="Ar", ionization=False, electron_density0=1e23, rtol=1e-9)
    focused = float(np.max(np.abs(r["energy"] / r["energy"][0] - 1)))
    peak_ratio = float(r["peak_intensity"][1] / r["peak_intensity"][0])
    T0 = 30e-15 / (2 * np.sqrt(np.log(2)))
    t = (np.arange(4096) - 2048) * lam / C / 32
    E0 = np.sqrt(2 * 2e18 / (EPS0 * C)) * np.exp(-t**2 / (2 * T0**2)) * np.cos(w0c * t)
    L = 2e-4
    r = uppe.propagate_uppe(E0, t, None, [0.0, L / 2, L], Gas(n2=1e-24, rho_nt=2.5e24, Ip=Ip, rate_model="adk", plasma=True,
                            losses=True), species="Ar", rtol=1e-9)
    works = r["kerr_work"] + r["ionization_energy"] + r["plasma_work"]
    theorem = float(np.max(np.abs(r["energy"][0] - r["energy"] - works)) / r["energy"][0])
    ion = float(abs(Ip * HARTREE_J * r["electrons"][-1] / r["ionization_energy"][-1] - 1))
    dz = 1e-9
    s = uppe.propagate_uppe(E0, t, None, [0.0, dz], Gas(n2=0.0, rho_nt=2.5e24, Ip=Ip, rate_model="adk", plasma=True, losses=False),
                            species=None, kerr=False, rtol=1e-12)
    w = adk_rate_absolute(np.abs(E0) / uppe.E_AU, Ip) / 2.4188843265857e-17
    om = 2 * np.pi * np.fft.rfftfreq(t.size, t[1] - t[0])
    G = np.zeros(om.size, complex)
    G[1:] = np.fft.rfft(E0)[1:] / (1j * om[1:])
    G[-1] = 0.0
    prim = np.fft.irfft(G, n=t.size)
    drift = QE**2 / (2 * ME) * np.sum(w * (2.5e24 - s["rho_axis"][0]) * (prim[-1] - prim) ** 2) * (t[1] - t[0])
    return {"focused": focused, "peak_ratio": peak_ratio, "theorem": theorem, "ion_per_electron": ion,
            "drift": float(abs(s["plasma_work"][1] / dz / drift - 1)), "ion_over_U": float(r["ionization_energy"][-1] / r["energy"][0]),
            "plasma_over_U": float(r["plasma_work"][-1] / r["energy"][0])}


def _uppe_sellmeier():
    """The Borzsonyi index at its own conditions (1 bar, 273.15 K) against the library's refractivities at 800 nm, and
    argon's group-velocity dispersion there."""
    from ..propagation import uppe
    from ..propagation.driver_rzt import C
    from ..propagation.phasematching import GAS_DELTA_N_800
    w0c = 2 * np.pi * C / 800e-9
    rel = {g: float((uppe.gas_index(w0c, g, uppe.BORZSONYI_DENSITY) - 1) / GAS_DELTA_N_800[g] - 1) for g in ("He", "Ne", "Ar", "Kr")}
    k2 = float(uppe.dispersion_coefficients("Ar", uppe.BORZSONYI_DENSITY, 800e-9)["k"][2])
    return {"rel": rel, "worst": max(abs(v) for v in rel.values()), "k2_ar_fs2_per_m": k2 * 1e30,
            "n_minus_1_ar": float(uppe.gas_index(w0c, "Ar", uppe.BORZSONYI_DENSITY) - 1)}


def _uppe_envelope_case(fwhm, rho_nt, upto=4, n_r=48, nz=200):
    """One duration of cell uppe-envelope-limit: a focused argon jet (2 cm, w0 = 100 um focused at its middle, 1.2e14
    W/cm^2, Kerr n2 = 1e-24 m^2/W, k'' = 2e-30 s^2/m, ADK, plasma and losses) through the UPPE in the driver band with the
    envelope model's dispersion, and through propagate_driver; the on-axis (first radial point) peak intensities (the
    parabola through ln I), energies and works at the output positions up to index ``upto`` of five."""
    from ..propagation import uppe
    from ..propagation.driver_rzt import EPS0, ME, QE, C, Gas, propagate_driver
    from ..propagation.hankel import QDHT
    from ..propagation.harmonic_rz import gaussian_driver
    lam, w0, L, I0 = 800e-9, 100e-6, 0.02, 1.2e18
    w0c = 2 * np.pi * C / lam
    period = lam / C
    T0 = fwhm / (2 * np.sqrt(np.log(2)))
    zR = np.pi * w0**2 / lam
    q = QDHT(n_r, 3.5 * w0 * np.sqrt(1 + (L / 2 / zR) ** 2))
    gas = Gas(n2=1e-24, k2=2e-30, rho_nt=rho_nt, Ip=0.5792, rate_model="adk", plasma=True, losses=True)
    nt = int(2 ** np.ceil(np.log2(12 * T0 / (period / 16))))
    t = (np.arange(nt) - nt // 2) * period / 16
    prof = np.sqrt(I0) * gaussian_driver(q.r, -L / 2, w0, 2 * zR)
    zo = -L / 2 + np.linspace(0, L, 5)
    u = uppe.propagate_uppe(uppe.field_from_envelope(prof[:, None] * np.exp(-t**2 / (2 * T0**2))[None, :], t, lam), t, q,
                            zo[: upto + 1], gas, dispersion="gvd", omega_window=(0.25 * w0c, 1.75 * w0c), rtol=1e-7,
                            record_fields=True)
    Iu = [_uppe_peak(np.abs(uppe.envelope_from_field(f[0], t, lam)) ** 2) for f in u["fields"]]
    td = (np.arange(nt // 2) - nt // 4) * 2 * (t[1] - t[0])
    zd = np.linspace(-L / 2, L / 2, nz + 1)
    d = propagate_driver(prof[:, None] * np.exp(-td**2 / (2 * T0**2))[None, :], td, q, zd[: upto * (nz // 4) + 1], gas,
                         wavelength=lam, record_every=nz // 4, record_fields="full")
    Id = [_uppe_peak(np.abs(a[0]) ** 2) for a in d["A_full"]]
    k0, rho_c = w0c / C, EPS0 * ME * w0c**2 / QE**2
    return {"fwhm_fs": fwhm * 1e15, "rho_nt": rho_nt, "wT": float(w0c * T0), "z": [float(v) for v in zo[: upto + 1]],
            "I_uppe": Iu, "I_env": Id, "U_uppe": [float(v) for v in u["energy"]], "U_env": [float(v) for v in d["energy"]],
            "plasma_work": [float(v) for v in u["plasma_work"]], "ion_uppe": [float(v) for v in u["ionization_energy"]],
            "ion_env": [float(v) for v in d["ionization_energy"]], "rho_max_env": [float(v) for v in d["rho_max"]],
            "phases": float(k0 * L * np.max(d["rho_max"]) / (2 * rho_c) + k0 * gas.n2 * I0 * L), "steps": int(u["steps"]),
            "n_r": n_r, "nt": nt, "nz": nz, "I0": I0, "I_vacuum_focus": float(I0 * np.exp(-2 * q.r[0] ** 2 / w0**2))}


def _uppe_c10_summary(rows):
    """The cell's numbers from the three durations: the largest |I_uppe/I_env - 1| along z, the bound (phi_pl + phi_K) /
    (omega0 T0), the energy residual max |dU_uppe - dU_env + W_plasma| / U0 and its bound U_ion / (omega0 T0 U0), the
    ionization energies, and the halving ratio."""
    out = []
    for r in rows:
        Iu, Id = np.array(r["I_uppe"]), np.array(r["I_env"])
        Uu, Ue = np.array(r["U_uppe"]), np.array(r["U_env"])
        U0 = Uu[0]
        dU = (Uu - Uu[0]) - (Ue - Ue[0]) * U0 / Ue[0]
        res = float(np.max(np.abs(dU + np.array(r["plasma_work"]))) / U0)
        out.append({"fwhm_fs": r["fwhm_fs"], "wT": r["wT"], "dI": float(np.max(np.abs(Iu / Id - 1))), "bound": r["phases"] / r["wT"],
                    "energy_residual": res, "energy_tol": r["ion_uppe"][-1] / r["wT"] / U0,
                    "energy_difference": float(-dU[-1] / U0), "plasma_work": r["plasma_work"][-1] / U0,
                    "ion_rel": r["ion_uppe"][-1] / (r["ion_env"][-1] * U0 / Ue[0]) - 1, "ion_tol": 1 / r["wT"],
                    "focus_vs_vacuum": float(Iu[2] / r["I_vacuum_focus"] - 1)})
    return out


def _uppe_validator() -> list:
    key, out = "engines_uppe", []
    s = _uppe_sellmeier()
    out.append(ValidationResult(key, "sellmeier_refractivity_at_800nm", bool(s["worst"] < 0.05), s["worst"],
                                "the two-term Sellmeier index of Borzsonyi et al. at its own conditions (1 bar, 273.15 K) "
                                "meets the library's refractivities at 800 nm (phasematching.GAS_DELTA_N_800) within the 5 % "
                                "of the record borzsonyi2008 for He, Ne, Ar and Kr",
                                detail="n - 1 over the library's value - 1: " + ", ".join(f"{g} {v:+.4f}" for g, v in s["rel"].items())
                                       + f"; argon: n - 1 = {s['n_minus_1_ar']:.4e}, k'' = {s['k2_ar_fs2_per_m']:.2f} fs^2/m"))
    b = _uppe_beam()
    ok = bool(b["exact"] < 1e-8 and b["paraxial"] < b["bound"] and b["width"] < b["bound"] and b["energy"] < 1e-13)
    out.append(ValidationResult(key, "gaussian_beam_follows_the_angular_spectrum", ok, b["exact"],
                                "a Gaussian beam (w0 = 50 um, 800 nm, 10 fs) focused through +-2 z_R in vacuum: at 0.97, 1 "
                                "and 1.03 omega0 the on-axis amplitude follows the exact angular-spectrum integral within 1e-8 "
                                "(the QDHT is orthogonal to 2e-9 at 64 points), and the paraxial q(z0)/q(z) and width w(z) "
                                "within the first-order non-paraxial bound 40/(k w0)^2; the energy within 1e-13",
                                detail=f"angular spectrum {b['exact']:.1e}; paraxial {b['paraxial']:.1e} and width {b['width']:.1e} "
                                       f"against the bound {b['bound']:.1e} (k w0 = {b['kw0']:.0f}); Gouy phase over 4 z_R at omega0 "
                                       f"{b['gouy_uppe']:.6f} rad (paraxial {b['gouy_paraxial']:.6f}); energy {b['energy']:.1e}"))
    p = _uppe_dispersion()
    ok = bool(abs(p["delay_err_fs"]) < p["delay_tol_fs"] and abs(p["cov_err"]) < p["cov_tol"]
              and abs(p["dvar_err_fs2"]) < p["dvar_tol_fs2"] and p["var0_err"] < 1e-12)
    out.append(ValidationResult(key, "group_delay_and_chirp_in_argon", ok, p["delay_err_fs"],
                                "a 6 fs pulse through 10 cm of argon at 5 bar in the frame moving at c: the centroid delay "
                                "(k' - 1/c) L + k''' L <W^2>/2 + k^(5) L <W^4>/24 (fs), the time-frequency covariance "
                                "k'' L <W^2> + k'''' L <W^4>/6 and the variance growth, from the closed-form Sellmeier "
                                "derivatives, each within ten times its first neglected Taylor term",
                                detail=f"delay {p['delay_fs']:.4f} fs, error {p['delay_err_fs']:.1e} fs (tolerance {p['delay_tol_fs']:.1e}); "
                                       f"covariance {p['cov']:.5f} (GDD {p['gdd_fs2']:.3f} fs^2), error {p['cov_err']:.1e} "
                                       f"({p['cov_tol']:.1e}); variance growth {p['dvar_fs2']:.4f} fs^2, error {p['dvar_err_fs2']:.1e} "
                                       f"({p['dvar_tol_fs2']:.1e})"))
    k = _uppe_kerr()
    ok = bool(k["field"] < k["field_tol"] and k["energy"] < 1e-9 and k["kerr_work"] < 1e-12 and abs(k["phase_cw"]) < k["tol_cw"]
              and abs(k["phase_spm"]) < k["tol_spm"])
    out.append(ValidationResult(key, "kerr_plane_wave_is_the_steepened_carrier", ok, k["field"],
                                "Kerr only, plane wave in vacuum (1e14 W/cm^2, 30 fs, k0 n2 I L = 0.02): the field equals the "
                                "exact solution E0(tau - 2 eps0 n2 E^2 L) within three times its own amplitude beyond the "
                                "propagated band plus 1e-8; energy within 1e-9; the fundamental's phase at the peak is "
                                "x - atan(J1(x)/J0(x)), x = 2 k0 n2 I L, within (omega0 T0)^-2 and k0 n2 I L within that plus "
                                "phi^2/6",
                                detail=f"field {k['field']:.1e} of the amplitude (tolerance {k['field_tol']:.1e}); energy {k['energy']:.1e}; "
                                       f"phase against the CW form {k['phase_cw']:+.1e} ({k['tol_cw']:.1e}), against k0 n2 I L "
                                       f"{k['phase_spm']:+.1e} ({k['tol_spm']:.1e})"))
    u = _uppe_blue()
    out.append(ValidationResult(key, "plasma_blue_shift", bool(u["rel"] < u["tol"] and u["guard"] > 1.0), u["rel"],
                                "ionization (ADK) and the free-electron current, plane wave in vacuum (argon, 2.5e24 m^-3, "
                                "2e14 W/cm^2, 60 fs): the fundamental's instantaneous-frequency shift is (k0 / 2 rho_c) d/dtau "
                                "int rho_bar dz (rho_bar: the density below omega0) within (omega0 sigma)^-2 + phi_max / "
                                "(omega0 sigma) of its largest value, sigma = T0 (3 F0 / 2 kappa^3)^(1/2)",
                                detail=f"largest deviation {u['rel']:.1e} of the largest shift {u['shift_over_w0']:.2e} omega0 "
                                       f"(tolerance {u['tol']:.1e}, sigma = {u['sigma_fs']:.1f} fs); ionization {u['ionization']:.3f}, "
                                       f"L = {u['L_um']:.1f} um"))
    q = _uppe_drude()
    out.append(ValidationResult(key, "collisional_plasma_transfer_function", bool(q["transfer"] < 1e-8 and q["energy"] < 1e-9),
                                q["transfer"],
                                "a uniform pre-formed plasma (1e24 m^-3, collision time 100 fs, 1 mm), plane wave in vacuum: "
                                "every frequency of the pulse is multiplied by exp(-(omega_p^2 L / 2c) / (nu_c - i omega)) within "
                                "1e-8 (rtol 1e-10); without collisions the energy within 1e-9",
                                detail=f"transfer {q['transfer']:.1e} (phase {q['phase_w0']:.3f} rad and absorption {q['absorption_w0']:.4f} "
                                       f"at omega0); collisionless energy {q['energy']:.1e}"))
    e = _uppe_energy()
    ok = bool(e["focused"] < 1e-8 and e["peak_ratio"] > 1.5 and e["theorem"] < 1e-8 and e["ion_per_electron"] < 1e-8
              and e["drift"] < 1e-4 and e["ion_over_U"] > 1e-4)
    out.append(ValidationResult(key, "energy_theorem_and_drift_energy", ok, e["theorem"],
                                "dU/dz = -int int E (dP/dt + J): a beam focused through argon (Kerr, Sellmeier, pre-formed "
                                "plasma) keeps its energy within 1e-8; a plane wave with Kerr, ionization, plasma and losses "
                                "loses the works of the sources within 1e-8 and I_p per electron within 1e-8; the work of the "
                                "free-electron current over a thin slab is the drift energy (e^2/2m) int rho' (int_tau^inf E)^2 of "
                                "electrons born at rest within 1e-4",
                                detail=f"focused {e['focused']:.1e} (focal gain {e['peak_ratio']:.2f}); theorem {e['theorem']:.1e} "
                                       f"(ionization {e['ion_over_U']:.2e} and drift {e['plasma_over_U']:.2e} of the energy); I_p per "
                                       f"electron {e['ion_per_electron']:.1e}; drift energy {e['drift']:.1e}"))
    d = _engine_data("uppe").get("c10")
    if d:
        rows, rg = d["rows"], d["regression"]
        cases = _uppe_c10_summary(rows)
        ratio = cases[1]["dI"] / cases[0]["dI"]
        diff = abs(ratio - 0.5)
        drift = abs(diff - float(d["difference"]))
        live = _uppe_envelope_case(rg["fwhm_fs"] * 1e-15, rg["rho_nt"], upto=1, n_r=rg["n_r"], nz=rg["nz"])
        reg = max(abs(live["I_uppe"][1] / rg["I_uppe"] - 1), abs(live["I_env"][1] / rg["I_env"] - 1),
                  abs(live["U_uppe"][1] / rg["U_uppe"] - 1), abs(live["plasma_work"][1] / rg["plasma_work"] - 1))
        crit = all(c["dI"] <= c["bound"] and c["energy_residual"] <= c["energy_tol"] and abs(c["ion_rel"]) <= c["ion_tol"]
                   for c in cases)
        tol = float(d["tolerance"])
        val, ok = diff, bool(diff <= tol and crit and drift <= 1e-12 and reg <= 1e-9)
        detail = ("largest |I_uppe/I_rzt - 1| on axis along z: " + ", ".join(f"{c['dI']:.2e} at {c['fwhm_fs']:.0f} fs" for c in cases)
                  + f"; ratios {ratio:.3f} (40/20 fs) and {cases[2]['dI'] / cases[1]['dI']:.3f} (80/40 fs); a-priori bounds "
                  + ", ".join(f"{c['bound']:.1e}" for c in cases) + "; energy differences "
                  + ", ".join(f"{c['energy_difference']:.2e}" for c in cases) + " of U0 against the drift work "
                  + ", ".join(f"{c['plasma_work']:.2e}" for c in cases) + " (residuals "
                  + ", ".join(f"{c['energy_residual']:.1e}" for c in cases) + "); ionization energies within "
                  + f"{max(abs(c['ion_rel']) for c in cases):.1e}; live first segment against the stored one {reg:.1e}")
    else:
        val, ok, detail = -1.0, False, "no stored data (run docs/engine_numbers_atoms_media.py uppe)"
    out.append(ValidationResult(key, "envelope_limit_cell", ok, val,
                                "cell uppe-envelope-limit (the UPPE against the (r, z, t) level): a 2 cm argon jet (w0 = 100 um focused at its "
                                "middle, 1.2e14 W/cm^2, Kerr, plasma, losses) through propagate_driver and through the UPPE in "
                                "the driver band with the envelope model's dispersion, at 20, 40 and 80 fs with rho_nt T fixed: "
                                "the largest on-axis peak-intensity difference dI falls as 1/(omega0 T), |dI(40)/dI(20) - 1/2| "
                                "at most 0.15, stated before; dI below (phi_pl + phi_K)/(omega0 T0), the energies differing by "
                                "the UPPE's free-electron work within U_ion/(omega0 T0), the ionization energies within "
                                "1/(omega0 T0); recomputed from the stored runs, their first segment equal to a live run "
                                "within 1e-9", detail=detail))
    return out


META_UPPE = {
    ("engines_uppe", "sellmeier_refractivity_at_800nm"): dict(kind="reference", parameter_source=_uppe_borzsonyi),
    ("engines_uppe", "gaussian_beam_follows_the_angular_spectrum"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_uppe", "group_delay_and_chirp_in_argon"): dict(kind=_ANALYTIC, parameter_source=_uppe_borzsonyi),
    ("engines_uppe", "kerr_plane_wave_is_the_steepened_carrier"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_uppe", "plasma_blue_shift"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_uppe", "collisional_plasma_transfer_function"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_uppe", "energy_theorem_and_drift_energy"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_uppe", "envelope_limit_cell"): dict(kind="reference", parameter_source=_uppe_stored),
}

VALIDATORS_UPPE = {"engines_uppe": _uppe_validator}


# --------------------------------------------------------------------------------------- thick
_register(BenchmarkDataset(
    key="engines_thick_crystals", library_record=True,
    paper="ultrafastq: Maxwell propagation through thick crystals with multi-pole Sellmeier "
          "dispersion, instantaneous chi2 and chi3, perfectly matched layers and batched SBE cells",
    reference="solids.maxwell_thick, solids.sellmeier; Zelmon, Small and Jundt, J. Opt. Soc. Am. B 14, 3319 (1997); Kato, "
              "Tanno and Umemura, Appl. Opt. 52, 2325 (2013); Shoji, Kondo, Kitamoto, Shirane and Ito, J. Opt. Soc. Am. B 14, "
              "2268 (1997); Roden and Gedney, Microw. Opt. Technol. Lett. 27, 334 (2000); Jellison and Modine, Appl. Phys. "
              "Lett. 69, 371 (1996), erratum 69, 2137 (1996)",
    platform="closed forms (the Fabry-Perot slab, the scheme's dielectric function and grid wavenumber, the grid's exact "
             "undepleted harmonic as a discrete Green sum and against a direct solve, L^2 sinc^2(Delta k L / 2), the "
             "Kramers-Kronig transform of the Tauc-Lorentz form, the energy balance) and two routes of the library (cell "
             "maxwell-thick-film-limit against maxwell_film.propagate_film), all computed in the run; the cell's stored "
             "difference from benchmarks/data/engines/thick.json must be consistent",
    missing_for_quantitative=["measured second- and third-harmonic yields of LiNbO3 or GaSe against the crystal length "
                              "(Maker fringes) with the beam and pulse parameters",
                              "an independent FDTD code (e.g. Meep) on the slab and harmonic cases",
                              "a thick-crystal SBE run against a published propagation study of solid HHG"], **_COMMON))

_thick_zelmon = "published: Zelmon, Small and Jundt, J. Opt. Soc. Am. B 14, 3319 (1997)"
_thick_shoji = ("published: Zelmon, Small and Jundt, J. Opt. Soc. Am. B 14, 3319 (1997) (index); Shoji, Kondo, Kitamoto, "
                "Shirane and Ito, J. Opt. Soc. Am. B 14, 2268 (1997), Table 6 (d33)")
_thick_sets = ("published: Zelmon, Small and Jundt, J. Opt. Soc. Am. B 14, 3319 (1997); Kato, Tanno and Umemura, Appl. "
               "Opt. 52, 2325 (2013)")


def _thick_slab():
    """Sellmeier slabs against the closed-form slab (maxwell_thick.slab_vs_fresnel): 0.5 um of LiNbO3 (e ray, the three
    poles of Zelmon et al.) with a pulse at 1.5 um on grids of 150 and 75 bohr; 1 um of GaSe (o ray, Kato et al.: two
    poles on eps_inf, the D update) with a pulse at 3 um on a grid of 300 bohr."""
    from ..solids.maxwell_thick import slab_vs_fresnel
    from ..solids.sellmeier import GASE_O_KATO, LINBO3_E_ZELMON

    def keep(r):
        return {"error": float(r["error"]), "phase_error": float(r["phase_error"]), "balance": float(r["balance"]),
                "n_freq": int(r["n_freq"]), "band_um": [float(x) for x in r["band_um"]], "dz": float(r["dz"]),
                "thickness_bohr": float(r["thickness_bohr"]), "transmitted": float(r["transmitted"]),
                "reflected": float(r["reflected"])}
    ln = [keep(slab_vs_fresnel(LINBO3_E_ZELMON, 1.5, 0.5, dz)) for dz in (150.0, 75.0)]
    ga = keep(slab_vs_fresnel(GASE_O_KATO, 3.0, 1.0, 300.0, tau=600.0, t0=2600.0, t_end=8000.0))
    return {"linbo3": ln, "gase": ga, "ratio": ln[0]["error"] / ln[1]["error"], "thickness_um": 0.5, "wavelength_um": 1.5,
            "gase_thickness_um": 1.0, "gase_wavelength_um": 3.0, "gase_eps_inf": float(GASE_O_KATO.A)}


def _thick_pml():
    """The CPML (cubic grading, design reflection 1e-8) against a single-cycle pulse (spectrum 0.01-0.25 a.u.) on a grid of
    40 bohr: 20 cells, 20 cells with the complex-frequency-shifted stretching (kappa_max = 2, alpha_max = 0.01), 40 cells,
    and the first-order Mur end of maxwell_film; the energy balance of a semi-infinite LiNbO3 crystal that runs into the
    layer (the Poynting flux inside it), on grids of 150 and 75 bohr."""
    from ..solids.maxwell_thick import LorentzPoleMedium, pml_reflection, propagate_thick
    from ..solids.sellmeier import BOHR_PER_MICRON, LINBO3_E_ZELMON, omega_from_wavelength

    def single_cycle(t):
        x = (np.asarray(t, float) - 80.0) / 12.0
        return 0.01 * (-x) * np.exp(-0.5 * x * x)
    out = {}
    for name, kw in (("r20", {"pml_cells": 20}), ("cfs", {"pml_cells": 20, "pml_kappa": 2.0, "pml_alpha": 0.01}),
                     ("r40", {"pml_cells": 40}), ("mur", {"boundary": "mur"})):
        out[name] = float(pml_reflection(single_cycle, 260.0, dz=40.0, **kw)["max_relative"])
    w1 = float(omega_from_wavelength(1.5))

    def pulse(t):
        t = np.asarray(t, float)
        return 0.01 * np.exp(-((t - 1300.0) / 300.0) ** 2) * np.sin(w1 * (t - 1300.0))
    bal = []
    for dz in (150.0, 75.0):
        fl = propagate_thick(LorentzPoleMedium(LINBO3_E_ZELMON), pulse, 3000.0, thickness=0.5 * BOHR_PER_MICRON, dz=dz,
                             back="medium")["fluence"]
        bal.append(float(abs(fl["incident"] - fl["transmitted"] - fl["reflected"] - fl["work_on_medium"]) / fl["incident"]))
    out.update({"semi_infinite": bal, "semi_infinite_ratio": bal[0] / bal[1], "cells": 20, "design_reflection": 1e-8,
                "dz": 40.0})
    return out


def _thick_dk(q, wavelength_um, ppw):
    """The grid's phase mismatch k_grid(q w) - q k_grid(w) of harmonic q in LiNbO3 (e ray) over the Sellmeier one, minus
    1, with ``ppw`` points per harmonic wavelength in the crystal and S = 1/2 (closed forms of maxwell_thick)."""
    from ..solids.maxwell_film import C_AU
    from ..solids.maxwell_thick import discrete_epsilon, grid_wavenumber
    from ..solids.sellmeier import LINBO3_E_ZELMON, omega_from_wavelength
    poles = LINBO3_E_ZELMON.poles()
    w = float(omega_from_wavelength(wavelength_um))
    dz = 2 * np.pi * C_AU / (q * w) / float(np.sqrt(poles.epsilon(q * w).real)) / float(ppw)
    dt = 0.5 * dz / C_AU
    grid = float(grid_wavenumber(discrete_epsilon(poles, q * w, dt), q * w, dz, dt)
                 - q * grid_wavenumber(discrete_epsilon(poles, w, dt), w, dz, dt))
    medium = q * w / C_AU * float(np.sqrt(poles.epsilon(q * w).real) - np.sqrt(poles.epsilon(w).real))
    return grid / medium - 1.0


def _thick_green(q, wavelength_um):
    """The closed form of maxwell_thick.harmonic_steady_state (with the vacuum face) against a direct solve of the grid's
    harmonic equation E_{n+1} - 2 E_n + E_{n-1} + 4 sin^2(q w dt / 2) eps_d / S^2 E_n = P_n on a finite grid (40 vacuum
    nodes, 700 crystal nodes, a nonlinear region of 500 nodes ending in a cos^2 taper of 100, outgoing waves at both
    ends; LiNbO3, 18 points per harmonic wavelength), relative to the largest amplitude."""
    from ..solids.maxwell_film import C_AU
    from ..solids.maxwell_thick import discrete_epsilon, grid_wavenumber, harmonic_steady_state
    from ..solids.sellmeier import LINBO3_E_ZELMON, omega_from_wavelength
    poles = LINBO3_E_ZELMON.poles()
    S, w = 0.5, float(omega_from_wavelength(wavelength_um))
    dz = 2 * np.pi * C_AU / (q * w) / float(np.sqrt(poles.epsilon(q * w).real)) / 18.0
    dt = S * dz / C_AU
    eps_q = complex(discrete_epsilon(poles, q * w, dt))
    k, k0 = complex(grid_wavenumber(eps_q, q * w, dz, dt)), complex(grid_wavenumber(1.0, q * w, dz, dt))
    k1 = complex(grid_wavenumber(discrete_epsilon(poles, w, dt), w, dz, dt))
    idx = np.arange(-40, 700)
    prof = np.where(idx < 0, 0.0, np.cos(0.5 * np.pi * np.clip((idx - 400) / 100.0, 0, 1)) ** 2) * (idx < 500)
    A = np.diag(-2.0 + 4 * np.sin(0.5 * q * w * dt) ** 2 / S**2 * np.where(idx < 0, 1.0, eps_q))
    A += np.diag(np.ones(idx.size - 1), 1) + np.diag(np.ones(idx.size - 1), -1)
    A[0, 0] += np.exp(1j * k0 * dz)                                   # outgoing into the vacuum
    A[-1, -1] += np.exp(1j * k * dz)                                  # outgoing into the crystal
    E = np.linalg.solve(A, prof * np.exp(1j * q * k1 * idx * dz))
    nodes = np.arange(0, 700, 7)
    F = harmonic_steady_state(q, k1, k, prof[40:], nodes, dz, k_front=k0)
    return float(np.max(np.abs(F - E[40 + nodes])) / np.max(np.abs(E[40 + nodes])))


def _thick_harmonic(q):
    """Harmonic q of a plane wave in LiNbO3 (e ray), undepleted, at 41 depths over 3.3 coherence lengths of the grid with
    18 points per harmonic wavelength (maxwell_thick.harmonic_vs_closed_form): q = 2 at 1.064 um with chi2 from d33 =
    25.2 pm/V (Shoji et al.) and E0 = 2e-5 a.u.; q = 3 at 2.0 um with an illustrative chi3 = 0.5 a.u. and E0 = 1e-4 a.u.;
    with the closed form against a direct solve and the grid's phase mismatch against the Sellmeier one at 18 and 36
    points per wavelength."""
    from ..solids.maxwell_thick import harmonic_vs_closed_form
    from ..solids.sellmeier import LINBO3_D_SHOJI, chi2_from_d
    lam, chi, E0 = (1.064, float(chi2_from_d(LINBO3_D_SHOJI["d33"][1.064])), 2e-5) if q == 2 else (2.0, 0.5, 1e-4)
    r = harmonic_vs_closed_form(q, lam, chi, E0)
    out = {k: float(r[k]) for k in ("exact", "law", "law_medium", "harmonic_over_pump", "dk_grid", "dk_medium",
                                    "coherence_length_grid_um", "coherence_length_medium_um", "dz", "ppw", "span")}
    rel = [_thick_dk(q, lam, p) for p in (18.0, 36.0)]
    out.update({"n_max": int(r["n_max"]), "n_probes": int(len(r["depth_um"])), "steps": int(r["steps"]),
                "newton_iterations": int(r["newton_iterations"]), "wavelength_um": lam, "chi": chi, "E0": E0,
                "green": _thick_green(q, lam), "dk_rel": rel, "dk_ratio": rel[0] / rel[1]})
    return out


def _thick_film_limit():
    """Cell maxwell-thick-film-limit (maxwell_thick.film_limit): a film of one node of 40 bohr driven by 0.003 a.u. at
    0.057 a.u. (tau 60 a.u.), as maxwell_film's Lorentz medium and as the SBE of the Rice-Mele chain (8 k points, T2 =
    200 a.u., 1e-4 cells per bohr^3), through maxwell_film.propagate_film and through propagate_thick with the film's
    grid and Mur ends (the SBE as BatchedSBEMedium), then with the CPML ends."""
    from ..solids.maxwell_thick import film_limit
    r = {k: float(v) for k, v in film_limit().items()}
    r.update({"dz": 40.0, "n_k": 8, "T2": 200.0, "omega": 0.057, "tau": 60.0, "cell_density": 1e-4})
    return r


def _thick_nonlinear():
    """A 1.5 um pulse (0.005 a.u.) through 0.5 um of LiNbO3 (e ray) on a grid of 150 bohr with chi2 from d33 = 25.2 pm/V
    and an illustrative chi3 = 100 a.u.: the energy balance, the work left in the lossless medium and the share of the
    transmitted energy at 1.5-2.5 omega."""
    from ..solids.maxwell_thick import slab_vs_fresnel
    from ..solids.sellmeier import LINBO3_D_SHOJI, LINBO3_E_ZELMON, chi2_from_d
    r = slab_vs_fresnel(LINBO3_E_ZELMON, 1.5, 0.5, 150.0, E0=0.005, chi2=float(chi2_from_d(LINBO3_D_SHOJI["d33"][1.064])),
                        chi3=100.0)
    out = {k: float(r[k]) for k in ("balance", "work", "share_2w", "share_3w", "transmitted", "reflected")}
    out.update({"newton_iterations": int(r["newton_iterations"]), "chi3": 100.0, "E0": 0.005})
    return out


def _thick_identities():
    """The four published Sellmeier sets against their poles (away from the infrared poles), Kato's form A + sum B /
    (lambda^2 - C) against its exact map, the closed Tauc-Lorentz eps_1 (illustrative parameters) against the numerical
    Kramers-Kronig transform of its eps_2, and an exactly two-pole dielectric function fitted back."""
    from ..solids.sellmeier import (
        GASE_O_KATO,
        LorentzPoles,
        TaucLorentz,
        fit_lorentz_poles,
        omega_from_wavelength,
        published_sellmeier,
    )
    sets = published_sellmeier()
    poles = 0.0
    for name in sorted(sets):
        s = sets[name]
        lo, hi = s.wavelength_range_um
        lam = np.linspace(lo, min(hi, 20.0), 300)
        lam = lam[np.min(np.abs(lam[:, None] ** 2 - np.asarray(s.C)[None, :]), axis=1) > 1.0]
        n2 = s.n_squared(lam)
        poles = max(poles, float(np.max(np.abs(s.poles().epsilon(omega_from_wavelength(lam)) - n2) / np.abs(n2))))
    lam = np.linspace(0.8, 20.0, 200)
    kato = 10.6409 + 0.3788 / (lam**2 - 0.1232) + 7090.7 / (lam**2 - 2216.3)
    inverse = float(np.max(np.abs(GASE_O_KATO.n_squared(lam) / kato - 1)))
    tl = TaucLorentz(A=100.0, E0=3.5, C=2.5, Eg=1.3, eps_inf=1.2)
    E = np.array([0.3, 1.0, 1.29, 1.31, 2.0, 3.5, 6.0, 12.0])
    kk = float(np.max(np.abs(tl.epsilon1(E) - tl.epsilon1_kramers_kronig(E))))
    true = LorentzPoles(1.5, (0.1, 0.3), (2.0, 1.0), (0.01, 0.05))
    w = np.linspace(0.02, 0.2, 120)
    fit = fit_lorentz_poles(true.epsilon(w), w, 2)
    p = fit["poles"]
    order = np.argsort(p.omega0)
    par = max(float(np.max(np.abs(np.asarray(g)[order] / np.asarray(t) - 1)))
              for g, t in ((p.omega0, true.omega0), (p.strength, true.strength), (p.gamma, true.gamma)))
    return {"poles": poles, "n_sets": len(sets), "inverse": inverse, "tauc_lorentz": kk, "fit": float(fit["max_abs_error"]),
            "fit_parameters": par, "fit_eps_inf": float(abs(p.eps_inf - 1.5))}


def _thick_validator() -> list:
    key, out = "engines_thick_crystals", []
    s = _thick_slab()
    ln, ga = s["linbo3"], s["gase"]
    ok = bool(all(r["error"] < 2 * r["phase_error"] and r["balance"] < 1e-4 for r in ln + [ga]) and 3.0 < s["ratio"] < 5.0
              and ln[0]["n_freq"] >= 10 and ln[0]["band_um"][0] < 1.085 and ln[0]["band_um"][1] > 2.53)
    out.append(ValidationResult(key, "thick_slab_matches_fresnel", ok, ln[1]["error"],
                                "a 0.5 um LiNbO3 slab (e ray, the three Sellmeier poles of Zelmon et al.) on grids of 150 and "
                                "75 bohr and a 1 um GaSe slab (o ray, Kato et al.: two poles on eps_inf) on 300 bohr transmit a "
                                "pulse as the closed-form Fabry-Perot slab of the continuum dielectric function at every "
                                "frequency where the incident spectrum exceeds 1e-2 of its peak (LiNbO3: at least 10 frequencies "
                                "covering 1.085-2.53 um), within twice the grid's phase error max |k_grid - k| d; the error "
                                "falls at second order (ratio 4 +- 1 on halving dz); the energy balance closes within 1e-4",
                                detail=f"LiNbO3: max |t - t_slab| {ln[0]['error']:.3e} and {ln[1]['error']:.3e} at dz = 150 and 75 "
                                       f"bohr against the phase errors {ln[0]['phase_error']:.3e} and {ln[1]['phase_error']:.3e} "
                                       f"(ratio {s['ratio']:.2f}), {ln[1]['n_freq']} frequencies over {ln[1]['band_um'][0]:.2f}-"
                                       f"{ln[1]['band_um'][1]:.2f} um, balance {ln[0]['balance']:.1e} and {ln[1]['balance']:.1e}; "
                                       f"GaSe (eps_inf = {s['gase_eps_inf']:.4f}): {ga['error']:.3e} against {ga['phase_error']:.3e}, "
                                       f"balance {ga['balance']:.1e}"))
    p = _thick_pml()
    ok = bool(p["r20"] < 1e-5 and p["cfs"] < 1e-5 and p["r20"] < p["mur"] / 10 and p["r40"] < p["r20"] / 4
              and 3.0 < p["semi_infinite_ratio"] < 5.0)
    out.append(ValidationResult(key, "pml_reflects_below_minus_100_db", ok, p["r20"],
                                "a single-cycle pulse (spectrum 0.01-0.25 a.u., grid 40 bohr) against the 20-cell CPML (cubic "
                                "grading, design reflection 1e-8): the reflected field below 1e-5 of the incident peak (-100 "
                                "dB), also with the complex-frequency-shifted stretching (kappa_max = 2, alpha_max = 0.01), at "
                                "least ten times below the first-order Mur end of maxwell_film, and a 40-cell layer at least "
                                "four times below the 20-cell one; a semi-infinite LiNbO3 crystal running into the layer closes "
                                "its energy balance (the Poynting flux inside) at second order (ratio 4 +- 1 on halving dz)",
                                detail=f"20 cells {p['r20']:.2e}, CFS {p['cfs']:.2e}, 40 cells {p['r40']:.2e}, Mur end "
                                       f"{p['mur']:.2e} of the incident peak; semi-infinite crystal: balance {p['semi_infinite'][0]:.2e} "
                                       f"and {p['semi_infinite'][1]:.2e} at dz = 150 and 75 bohr (ratio {p['semi_infinite_ratio']:.2f})"))
    for q, name in ((2, "shg_lithium_niobate_phase_matching"), (3, "thg_phase_matching")):
        h = _thick_harmonic(q)
        ok = bool(h["exact"] < 1e-4 and h["law"] < 1e-3 and h["harmonic_over_pump"] < 1e-2 and h["green"] < 1e-11
                  and (q == 3 or abs(h["dk_ratio"] - 4.0) < 0.5))
        what = ("the second harmonic of 1.064 um in LiNbO3 (e ray, chi2 from d33 = 25.2 pm/V of Shoji et al.)" if q == 2 else
                "the third harmonic of 2.0 um in LiNbO3 (e ray, an illustrative chi3 = 0.5 a.u.)")
        dk = ("; the grid's Delta k converges to the Sellmeier one at second order (ratio 4 +- 0.5 from 18 to 36 points per "
              "harmonic wavelength)" if q == 2 else "")
        out.append(ValidationResult(key, name, ok, h["exact"],
                                    f"{what}, plane wave, undepleted, at {h['n_probes']} depths over {h['span']:.1f} coherence "
                                    f"lengths of the grid ({h['ppw']:.0f} points per harmonic wavelength): the steady-state "
                                    "complex amplitudes equal the grid's exact undepleted solution (the discrete Green sum with "
                                    "the vacuum face) within 1e-4 of their largest value; the intensity follows L^2 sinc^2(Delta "
                                    "k L / 2) with the grid's Delta k within 1e-3 of its maximum (the law's own corrections are "
                                    "about 3e-4); the harmonic stays below 1e-2 of the pump; the Green sum equals a direct solve "
                                    f"of the grid's harmonic equation within 1e-11{dk}",
                                    detail=f"exact solution {h['exact']:.2e}; law with the grid's Delta k {h['law']:.2e} (with "
                                           f"the Sellmeier Delta k {h['law_medium']:.2e}); harmonic over pump "
                                           f"{h['harmonic_over_pump']:.2e}; direct solve {h['green']:.1e}; coherence length "
                                           f"{h['coherence_length_grid_um']:.3f} um on the grid ({h['coherence_length_medium_um']:.3f} "
                                           f"um Sellmeier), Delta k_grid / Delta k - 1 = {h['dk_rel'][0]:+.4f} and "
                                           f"{h['dk_rel'][1]:+.4f} at 18 and 36 points (ratio {h['dk_ratio']:.2f}); "
                                           f"{h['n_max'] + 1} nodes, at most {h['newton_iterations']} Newton iterations"))
    c = _thick_film_limit()
    stored = _engine_data("thick").get("c11")
    ok = bool(c["lorentz"] < 1e-16 and c["fields"] < 1e-15 and c["currents"] < 1e-10
              and abs(c["pml_difference"] / c["mur_error"] - 1) < 0.1)
    if stored:
        ok = bool(ok and float(stored["fields"]) <= float(stored["tolerance"]))
        cell = f"; the stored cell difference {float(stored['fields']):.1e} (tolerance {float(stored['tolerance']):.0e})"
    else:
        cell = "; no stored cell data (run docs/engine_numbers_atoms_media.py thick)"
    out.append(ValidationResult(key, "thick_equals_film", ok, c["fields"],
                                "cell maxwell-thick-film-limit: a film of one node (40 bohr, L / lambda = 3e-3) with "
                                "maxwell_film's Mur ends and grid gives the transmitted and reflected fields of "
                                "maxwell_film.propagate_film to round-off, for the film's Lorentz medium (1e-16 a.u.) and for "
                                "SBE cells advanced as one batch against the film's node-by-node SBE (1e-15 a.u. against an "
                                "incident 3e-3; layer currents 1e-10 relative); with the thick solver's CPML ends the "
                                "transmitted field differs by the film's Mur error measured on the vacuum runs (within 10 %); "
                                "the stored cell difference, when present, within its tolerance",
                                detail=f"fields {c['fields']:.1e} a.u. (Lorentz {c['lorentz']:.1e}), currents {c['currents']:.1e} "
                                       f"relative; CPML ends {c['pml_difference']:.4e} against the Mur error {c['mur_error']:.4e} "
                                       f"(ratio {c['pml_difference'] / c['mur_error']:.3f}); radiated field {c['radiated']:.1e}{cell}"))
    n = _thick_nonlinear()
    ok = bool(n["share_2w"] > 5e-4 and n["balance"] < 1e-4 and abs(n["work"]) < 1e-4)
    out.append(ValidationResult(key, "nonlinear_energy_balance", ok, n["balance"],
                                "a 1.5 um pulse (0.005 a.u.) through 0.5 um of LiNbO3 (e ray, 150 bohr) with chi2 from d33 = "
                                "25.2 pm/V and an illustrative chi3 = 100 a.u. (the D update with Newton's method): the second "
                                "harmonic carries more than 5e-4 of the transmitted energy, incident = transmitted + reflected "
                                "+ work within 1e-4 of the incident energy, and the work left in the lossless medium below 1e-4",
                                detail=f"balance {n['balance']:.1e}, work {n['work']:+.1e}; second harmonic {n['share_2w']:.2e} "
                                       f"and third {n['share_3w']:.1e} of the transmitted energy; transmitted {n['transmitted']:.4f}, "
                                       f"reflected {n['reflected']:.4f}; at most {n['newton_iterations']} Newton iterations"))
    d = _thick_identities()
    ok = bool(d["poles"] < 1e-13 and d["n_sets"] == 4 and d["inverse"] < 1e-13 and d["tauc_lorentz"] < 1e-9
              and d["fit"] < 1e-8 and d["fit_parameters"] < 1e-6 and d["fit_eps_inf"] < 1e-6)
    out.append(ValidationResult(key, "dielectric_identities", ok, d["poles"],
                                "the four published Sellmeier sets (LiNbO3 e and o of Zelmon et al., GaSe o and e of Kato et "
                                "al.) equal their Lorentz poles B w0^2 / (w0^2 - w^2), w0 = 2 pi c / sqrt(C), within 1e-13 "
                                "relative, and Kato's form A + sum B / (lambda^2 - C) its exact map within 1e-13; the closed "
                                "Tauc-Lorentz eps_1 (Jellison and Modine with the erratum; illustrative parameters) equals the "
                                "numerical Kramers-Kronig transform of eps_2 within 1e-9; an exactly two-pole dielectric "
                                "function is fitted back within 1e-8 with its parameters within 1e-6",
                                detail=f"poles {d['poles']:.1e}, inverse form {d['inverse']:.1e}, Tauc-Lorentz {d['tauc_lorentz']:.1e}, "
                                       f"two-pole fit {d['fit']:.1e} (parameters {d['fit_parameters']:.1e}, eps_inf {d['fit_eps_inf']:.1e})"))
    return out


META_THICK = {
    ("engines_thick_crystals", "thick_slab_matches_fresnel"): dict(kind=_ANALYTIC, parameter_source=_thick_sets),
    ("engines_thick_crystals", "pml_reflects_below_minus_100_db"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_thick_crystals", "shg_lithium_niobate_phase_matching"): dict(kind=_ANALYTIC, parameter_source=_thick_shoji),
    ("engines_thick_crystals", "thg_phase_matching"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_thick_crystals", "thick_equals_film"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_thick_crystals", "nonlinear_energy_balance"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_thick_crystals", "dielectric_identities"): dict(kind=_ANALYTIC, parameter_source=_thick_sets),
}

VALIDATORS_THICK = {"engines_thick_crystals": _thick_validator}


# ------------------------------------------------------------------------------------------ dephasing_excitonic
_register(BenchmarkDataset(
    key="engines_dephasing", library_record=True,
    paper="ultrafastq: microscopic dephasing of the velocity-gauge SBE -- relaxation reduced "
          "inside near-degenerate subspaces, distance-dependent dephasing in the Wannier basis, frozen-phonon ensembles",
    reference="solids.dephasing; Thuemmler, Lettau, Croy, Peschel and Graefe, Comput. Phys. Commun. 320, 109958 (2026); Brown, "
              "Jimenez-Galan, Silva and Ivanov, Phys. Rev. Research 6, 043005 (2024); Cardenas, Purschke, Brown, San-Jose, Silva "
              "and Jimenez-Galan, arXiv:2512.01712 (2025)",
    platform="closed forms (the coherent limit of every operator, the uniform limit of the distance-dependent operator, the "
             "Gaussian dephasing of an inhomogeneous two-level ensemble) and two routes of the library (cell "
             "sbe-dephasing-houston: the Wannier propagator against the Houston-gauge band solver solids.sbe_bands), with the "
             "floor of a narrow avoided crossing measured, all computed in the run; the cell's stored difference from "
             "benchmarks/data/engines/dephasing_excitonic.json must be consistent",
    missing_for_quantitative=["the Wannier-gauge SBE code of Thuemmler et al. (github.com/mathunje/sbewh) on a shared Wannier90 "
                              "model with its constant and soothed dephasing operators",
                              "a CUED run with a k-row through the Dirac point (its stored tests stay 0.27 eV from it)",
                              "per-site (uncorrelated) phonon jitter in a supercell, as in Cardenas et al."], **_COMMON))
_register(BenchmarkDataset(
    key="engines_excitonic", library_record=True,
    paper="ultrafastq: the excitonic SBE -- the screened exchange self-energy of point orbitals "
          "in the velocity gauge, the Wannier equation, and 1D and 2D model interactions",
    reference="solids.excitonic; Haug and Koch, Quantum Theory of the Optical and Electronic Properties of Semiconductors, 5th "
              "ed. (World Scientific, 2009); Molinero, Amorim, Malakhov, Cistaro, Jimenez-Galan, Picon, San-Jose, Ivanov and "
              "Silva, Sci. Adv. 10, eadn6985 (2024); Lyness, Math. Comp. 30, 1 (1976); Yang, Guo, Chan, Wong and Ching, Phys. "
              "Rev. A 43, 1186 (1991)",
    platform="closed forms (the 2D hydrogen series E_n = E_g - Ry*/(n - 1/2)^2, the corrected trapezoidal rule of a 1/q "
             "singularity) and two routes of the library (cell excitonic-sbe-identity: the excitonic SBE without interaction "
             "against sbe_velocity_gauge; the weak-field line of the SBE against the linearized eigenproblem on the same "
             "grid), computed in the run; the cell's stored difference from benchmarks/data/engines/dephasing_excitonic.json must be consistent",
    missing_for_quantitative=["the Hartree (local-field) term and dynamical screening",
                              "an independent BSE or SBE code with Coulomb terms on a shared model (e.g. hBN with the "
                              "Rytova-Keldysh potential)",
                              "published exciton binding energies with the model parameters that produce them"], **_COMMON))


def _dephasing_excitonic_pulse(E0, n_cycles, w=0.014):
    """A sin^2 pulse E0 sin^2(pi t / T) cos(w t) of n_cycles cycles and its duration T (a.u.)."""
    T = n_cycles * 2 * np.pi / w

    def f(t):
        t = np.asarray(t, float)
        return E0 * np.sin(np.pi * t / T) ** 2 * np.cos(w * t)
    return f, T


def _sbe_dephasing_houston():
    """Cell sbe-dephasing-houston (sbe-dephasing-houston): the Wannier (velocity-gauge, orbital-basis) propagator with the smooth operator
    (25 meV) against the Houston-gauge band solver solids.sbe_bands at T2 = 200 a.u.: the Rice-Mele chain (t1 = 0.05,
    t2 = 0.03, delta = 0.06 hartree, a = 8 bohr) on the band solver's 16 k points, a 2-cycle sin^2 pulse of 0.004 a.u. at
    0.014 a.u., 150 and 300 steps per cycle; the difference relative to max |j| and the step-halving errors
    |j(dt) - j(dt/2)| / 3 of both solvers."""
    from ..solids.band_models import BandModel
    from ..solids.dephasing import sbe_velocity_gauge_dephasing
    from ..solids.sbe_bands import sbe_band_basis
    from ..solids.tight_binding import rice_mele
    m = rice_mele()
    f, T = _dephasing_excitonic_pulse(0.004, 2)
    bm = BandModel.from_tight_binding(m, n_tab=2048)
    K = -0.5 * bm.period + bm.period * np.arange(16) / 16
    res = {}
    for ppc in (150, 300):
        t = np.linspace(0.0, T, 2 * ppc + 1)
        rec = ppc // 150
        jh = -np.asarray(sbe_band_basis(bm, f, t, n_k=16, T2=200.0, record_every=rec)["j_total"]) / bm.period
        jw = np.asarray(sbe_velocity_gauge_dephasing(m, f, t, k_points=K[:, None], dephasing="smooth", T2=200.0,
                                                     record_every=rec)["current"])
        res[ppc] = (jh, jw)
    sc = float(np.max(np.abs(res[300][0])))
    d1 = float(np.max(np.abs(res[150][1] - res[150][0]))) / sc
    d2 = float(np.max(np.abs(res[300][1] - res[300][0]))) / sc
    ew = float(np.max(np.abs(res[150][1] - res[300][1]))) / 3 / sc
    eh = float(np.max(np.abs(res[150][0] - res[300][0]))) / 3 / sc
    return {"difference": d2, "difference_coarse": d1, "ratio": d1 / d2, "error_wannier": ew, "error_houston": eh,
            "tolerance": ew + eh, "n_k": 16, "T2": 200.0, "width_mev": 25.0, "E0": 0.004, "omega": 0.014, "n_cycles": 2,
            "steps_per_cycle": [150, 300], "n_tab": 2048}


def _dephasing_excitonic_floor(spectra=False):
    """The SSH chain with an avoided crossing of 4 eps = 1e-4 hartree (2.7 meV) at the zone edge (t1 = 0.05 + eps,
    t2 = 0.05 - eps, delta = 0, a = 8 bohr), 16 k points, a 2-cycle sin^2 pulse of 0.003 a.u. at 0.014 a.u., T2 = 200 a.u.:
    the mean of |omega j(omega)|^2 (Hann window) over harmonic orders 40-80 relative to the spectrum's largest value
    (dephasing.high_order_floor), for the plain, smooth and subspace operators (25 meV) and the coherent run at 400 steps
    per cycle with every step recorded (no aliasing below order 200), and for the smooth operator at 800 steps per cycle
    (every second step recorded); also over orders 100-150 and 150-195.  With ``spectra``, the four spectra at 400 steps
    per cycle up to order 200: every point up to order 20, block means of four points (two orders) above."""
    from ..solids.dephasing import high_order_floor, sbe_velocity_gauge_dephasing
    from ..solids.sbe import harmonic_spectrum
    from ..solids.tight_binding import rice_mele
    eps, w = 2.5e-5, 0.014
    m = rice_mele(t1=0.05 + eps, t2=0.05 - eps, delta=0.0)
    f, T = _dephasing_excitonic_pulse(0.003, 2)
    out = {"floors": {}, "high_orders": {}, "gap_mev": 4 * eps * AU_EV * 1e3, "T2": 200.0, "width_mev": 25.0, "n_k": 16,
           "E0": 0.003, "omega": w, "n_cycles": 2, "orders": [40.0, 80.0]}
    curves = {}
    for name, ppc, rec in (("plain", 400, 1), ("smooth", 400, 1), ("subspace", 400, 1), ("coherent", 400, 1),
                           ("smooth_half_step", 800, 2)):
        kind = {"coherent": "plain", "smooth_half_step": "smooth"}.get(name, name)
        r = sbe_velocity_gauge_dephasing(m, f, np.linspace(0.0, T, 2 * ppc + 1), n_k=16, dephasing=kind,
                                         T2=None if name == "coherent" else 200.0, record_every=rec)
        tt, jj = np.asarray(r["t"], float), np.asarray(r["current"], float)
        out["floors"][name] = float(high_order_floor(tt, jj, w, orders=(40.0, 80.0))["mean"])
        out["high_orders"][name] = [float(high_order_floor(tt, jj, w, orders=o)["mean"]) for o in ((100.0, 150.0), (150.0, 195.0))]
        if spectra and ppc == 400:
            q, S = harmonic_spectrum(tt, jj, w)
            S = S / float(np.max(S[q >= 0.5]))
            lo = q <= 20.0 + 1e-9
            hi_q, hi_S = q[~lo & (q <= 200.0 + 1e-9)], S[~lo & (q <= 200.0 + 1e-9)]
            nb = hi_q.size // 4
            qb = np.r_[q[lo], hi_q[: 4 * nb].reshape(nb, 4).mean(axis=1)]
            Sb = np.r_[S[lo], hi_S[: 4 * nb].reshape(nb, 4).mean(axis=1)]
            curves[name] = [float(f"{x:.4g}") for x in Sb]
            curves["orders"] = [float(f"{x:.6g}") for x in qb]
    fl = out["floors"]
    out["ratio_smooth"] = fl["plain"] / fl["smooth"]
    out["ratio_subspace"] = fl["plain"] / fl["subspace"]
    out["half_step_ratio"] = fl["smooth_half_step"] / fl["smooth"]
    if spectra:
        out["spectra"] = dict(curves, window=[40.0, 80.0], gap_mev=out["gap_mev"], T2=200.0, width_mev=25.0)
    return out


def _dephasing_excitonic_distance():
    """gamma(d) = 1/150 a.u. for every separation: the equilibrium form against the band-basis operator with
    T1 = T2 = 150 a.u., the interband form against T2 = 150 a.u. alone (Rice-Mele with B displaced by 2 bohr, 8 k points,
    a 1-cycle sin^2 pulse of 0.004 a.u. at 0.014 a.u., 240 steps), relative to max |j|; the trace with the rate
    2.4e-3 (d - 16)/8 beyond 16 bohr (two lattice constants), zero inside."""
    from ..solids.dephasing import sbe_velocity_gauge_dephasing
    from ..solids.sbe import sbe_velocity_gauge
    from ..solids.tight_binding import rice_mele
    m = rice_mele(separation=2.0)
    f, T = _dephasing_excitonic_pulse(0.004, 1)
    t = np.linspace(0.0, T, 241)

    def rel(a, b):
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))
    eq = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="distance", rate=lambda d: 0.0 * d + 1 / 150.0)["current"]
    ib = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="distance", rate=lambda d: 0.0 * d + 1 / 150.0,
                                      target="interband")["current"]
    cut = sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="distance",
                                       rate=lambda d: np.where(d >= 16.0, 2.4e-3 * (d - 16.0) / 8.0, 0.0))
    return {"equilibrium": rel(eq, sbe_velocity_gauge(m, f, t, n_k=8, T2=150.0, T1=150.0)["current"]),
            "interband": rel(ib, sbe_velocity_gauge(m, f, t, n_k=8, T2=150.0)["current"]),
            "trace": float(np.max(np.abs(np.asarray(cut["trace"]) - 1))), "rate": 1 / 150.0, "n_k": 8}


def _dephasing_excitonic_limits():
    """T2 = inf (rate 0 for the distance forms) against the coherent run for every variant, relative to max |j|, and the
    deviation of the smooth operator at T2 = 1e5 and 1e6 a.u. (Rice-Mele with B displaced by 2 bohr, 8 k points, a 1-cycle
    sin^2 pulse of 0.004 a.u. at 0.014 a.u., 240 steps)."""
    from ..solids.dephasing import sbe_velocity_gauge_dephasing
    from ..solids.sbe import sbe_velocity_gauge
    from ..solids.tight_binding import rice_mele
    m = rice_mele(separation=2.0)
    f, T = _dephasing_excitonic_pulse(0.004, 1)
    t = np.linspace(0.0, T, 241)
    coh = np.asarray(sbe_velocity_gauge(m, f, t, n_k=8)["current"])
    scale = float(np.max(np.abs(coh)))
    variants = (("plain", dict(dephasing="plain", T2=np.inf)), ("subspace", dict(dephasing="subspace", T2=np.inf, T1=np.inf)),
                ("smooth", dict(dephasing="smooth", T2=np.inf)), ("distance_equilibrium", dict(dephasing="distance", rate=lambda d: 0.0 * d)),
                ("distance_interband", dict(dephasing="distance", rate=lambda d: 0.0 * d, target="interband")))
    dev = {name: float(np.max(np.abs(np.asarray(sbe_velocity_gauge_dephasing(m, f, t, n_k=8, **kw)["current"]) - coh))) / scale
           for name, kw in variants}
    lin = [float(np.max(np.abs(np.asarray(sbe_velocity_gauge_dephasing(m, f, t, n_k=8, dephasing="smooth", T2=T2)["current"])
                               - coh))) / scale for T2 in (1e5, 1e6)]
    return {"variants": dev, "max": max(dev.values()), "deviation_1e5": lin[0], "deviation_1e6": lin[1], "ratio": lin[0] / lin[1]}


def _dephasing_excitonic_jitter():
    """A crystal of isolated dimers (Rice-Mele with t2 = 0: flat bands, one two-level system per cell; t1 = 0.03,
    delta = 0.06 hartree, B displaced by 2 bohr) with the upper band shifted by sigma u, sigma = 0.015 hartree, u ~ N(0, 1)
    at 12 Gauss-Hermite nodes (dephasing.phonon_jitter_ensemble, kind "bands"), a Gaussian pulse of 1e-5 a.u. at the
    transition (tau = 15 a.u., centre 100 a.u.), dt = 1 a.u.: the coherent average of the currents against the closed-form
    linear response 2 |mu|^2 int E(t') S'(t - t') dt', S(tau) = sin(w0 tau) exp(-sigma^2 tau^2 / 2), up to sigma tau = 3,
    relative to its largest value; the central shot at dt = 1 and 1/2 gives the step error (4/3 of the difference).  The
    velocity of BandShifted (Rice-Mele, B displaced by 1.5 bohr, shifts 0.002 and -0.003 hartree) against central
    differences of its Hamiltonian."""
    from ..solids.dephasing import BandShifted, phonon_jitter_ensemble, sbe_velocity_gauge_dephasing
    from ..solids.tight_binding import rice_mele
    sh = BandShifted(rice_mele(separation=1.5), [0.002, -0.003])
    kq = np.array([[0.11], [0.31]])
    fd = float(np.max(np.abs(sh.grad_H(kq)[:, 0] - (sh.H(kq + 1e-6) - sh.H(kq - 1e-6)) / 2e-6)))
    Delta, J, s, sig = 0.06, 0.03, 2.0, 0.015
    m = rice_mele(t1=J, t2=0.0, delta=Delta, separation=s)
    w0 = float(np.sqrt(Delta**2 + 4 * J**2))
    E0, tc, tau = 1e-5, 100.0, 15.0

    def field(t):
        t = np.asarray(t, float)
        return E0 * np.exp(-((t - tc) ** 2) / (2 * tau**2)) * np.cos(w0 * (t - tc))
    t = np.arange(0.0, tc + 3.0 / sig + 0.5, 1.0)
    kp = np.array([[0.0]])
    ens = phonon_jitter_ensemble(m, field, t, shifts=[0.0, sig], kind="bands", n_shots=12, k_points=kp, record_every=2)
    E, V = m.bands(kp)
    mu = s * np.conj(V[0, 1, 1]) * V[0, 1, 0]
    tq = np.arange(0.0, t[-1] + 1e-9, 0.05)
    Eq = field(tq)
    jan = np.zeros(len(ens["t"]))
    for i, ti in enumerate(ens["t"]):
        n = int(round(ti / 0.05)) + 1
        x = ti - tq[:n]
        Sp = (w0 * np.cos(w0 * x) - sig**2 * x * np.sin(w0 * x)) * np.exp(-0.5 * sig**2 * x**2)
        jan[i] = 2 * abs(mu) ** 2 * np.trapezoid(Eq[:n] * Sp, tq[:n])
    scale = float(np.max(np.abs(jan)))
    err = float(np.max(np.abs(np.asarray(ens["current"]) - jan))) / scale
    one = [np.asarray(sbe_velocity_gauge_dephasing(m, field, np.arange(0.0, t[-1] + 0.25, dt), k_points=kp, record_every=rec)["current"])
           for dt, rec in ((1.0, 2), (0.5, 4))]
    step = float(np.max(np.abs(one[0] - one[1]))) * 4 / 3 / scale
    return {"error": err, "step_error": step, "bound": 1.5 * step + 1e-4, "velocity_fd": fd, "sigma": sig, "w0": w0,
            "n_shots": 12, "sigma_tau_max": 3.0}


def _excitonic_sbe_identity():
    """Cell excitonic-sbe-identity (excitonic-sbe-identity): the soft-Coulomb kernel (s = 0.3, a = 8 bohr, lambda = 100
    bohr) scaled by zero through the full predictor-corrector of excitonic.sbe_excitonic against sbe.sbe_velocity_gauge:
    Rice-Mele with B displaced by 2 bohr, 8 k points, a 1.5-cycle sin^2 pulse of 0.004 a.u. at 0.014 a.u., 300 steps,
    coherent and with T2 = 200, T1 = 1000 a.u.; the smooth operator against dephasing.sbe_velocity_gauge_dephasing; the
    parabolic two-band model (E_g = 0.1 hartree, m_e = 0.5, m_h = 0.8, dipole 2 bohr) in the mixed gauge on a 1D box
    grid of 16 points (half-width 0.6 bohr^-1), driven at 0.05 a.u.; with the interaction the trace."""
    from ..solids.dephasing import sbe_velocity_gauge_dephasing
    from ..solids.excitonic import BoxKernel, ParabolicTwoBand, box_grid, sbe_excitonic, soft_coulomb_1d
    from ..solids.sbe import sbe_velocity_gauge
    from ..solids.tight_binding import rice_mele
    m = rice_mele(separation=2.0)
    f, T = _dephasing_excitonic_pulse(0.004, 1.5)
    t = np.linspace(0.0, T, 301)
    zero = soft_coulomb_1d(0.3, 8.0, 100.0).scaled(0.0)
    cases = {}

    def compare(name, a, b):
        cases[name] = {"current": float(np.max(np.abs(np.asarray(a["current"]) - np.asarray(b["current"])))),
                       "population": float(np.max(np.abs(np.asarray(a["conduction_population"]) - np.asarray(b["conduction_population"])))),
                       "identical": bool(np.array_equal(a["current"], b["current"])
                                         and np.array_equal(a["conduction_population"], b["conduction_population"]))}
    compare("coherent", sbe_excitonic(m, f, t, interaction=zero, n_k=8), sbe_velocity_gauge(m, f, t, n_k=8))
    compare("T2_T1", sbe_excitonic(m, f, t, interaction=zero, n_k=8, T2=200.0, T1=1000.0),
            sbe_velocity_gauge(m, f, t, n_k=8, T2=200.0, T1=1000.0))
    compare("smooth", sbe_excitonic(m, f, t, interaction=zero, n_k=8, T2=200.0, dephasing="smooth"),
            sbe_velocity_gauge_dephasing(m, f, t, n_k=8, T2=200.0, dephasing="smooth"))
    pb = ParabolicTwoBand(gap=0.1, mass_e=0.5, mass_h=0.8, dipole=2.0, dim=1)
    V1 = soft_coulomb_1d(0.5, 2.0, 10.0)
    BK = BoxKernel(V1.scaled(0.0), box_grid(0.6, 16, 1))
    f2, T2_ = _dephasing_excitonic_pulse(0.002, 1, w=0.05)
    t2 = np.linspace(0.0, T2_, 301)
    compare("mixed_gauge", sbe_excitonic(pb, f2, t2, kernel=BK), sbe_velocity_gauge(pb, f2, t2, k_points=BK.k))
    rv = sbe_excitonic(pb, f2, t2, kernel=BoxKernel(V1, box_grid(0.6, 16, 1)))
    return {"cases": cases, "max_difference": max(max(c["current"], c["population"]) for c in cases.values()),
            "identical": all(c["identical"] for c in cases.values()), "n_cases": len(cases),
            "trace_with_interaction": float(np.max(np.abs(np.asarray(rv["trace"]) - 1))),
            "sigma_max_with_interaction": float(np.max(rv["sigma_max"]))}


def _dephasing_excitonic_line():
    """The weak-field line of the excitonic SBE (Rice-Mele, soft Coulomb s = 0.5, a = 8 bohr, lambda = 100 bohr, 16 k
    points; E = -dA/dt of a Gaussian vector potential of 1e-5 a.u. at 0.04 a.u., tau = 20 a.u., centre 120 a.u.; the
    current sampled every 4 a.u., Blackman-Harris window over 250-1850 a.u.) at dt = 2 and 1 a.u. against the lowest
    eigenvalue of the full linearized problem on the same grid (excitonic.wannier_equation), with the Richardson value
    (4 w(1) - w(2)) / 3 and the Tamm-Dancoff eigenvalue."""
    from ..solids import excitonic
    from ..solids.tight_binding import rice_mele
    m = rice_mele()
    K = excitonic.LatticeKernel(m, excitonic.soft_coulomb_1d(0.5, 8.0, 100.0), 16)
    full = excitonic.wannier_equation(m, K)
    tda = excitonic.wannier_equation(m, K, tda=True)
    ex = float(full["energies"][0])
    A0, tc, tau, wc = 1e-5, 120.0, 20.0, 0.04

    def field(t):
        t = np.asarray(t, float)
        g = np.exp(-((t - tc) ** 2) / (2 * tau**2))
        return -A0 * g * (wc * np.cos(wc * (t - tc)) - (t - tc) / tau**2 * np.sin(wc * (t - tc)))
    om, hw = {}, 0.0
    for dt in (2.0, 1.0):
        t = np.arange(0.0, 1850.0 + dt / 2, dt)
        r = excitonic.sbe_excitonic(m, field, t, kernel=K, record_every=int(round(4.0 / dt)))
        pk = excitonic.peak_frequency(r["t"], r["current"], (0.02, 0.05), t_start=250.0)
        om[dt], hw = float(pk["omega"]), float(pk["half_width"])
    osc = np.asarray(full["oscillator"], float)
    rich = (4 * om[1.0] - om[2.0]) / 3
    return {"full": ex, "tda": float(tda["energies"][0]), "tda_shift": float(tda["energies"][0]) - ex,
            "binding": float(full["binding"][0]), "edge": float(full["transition_min"]), "imag_max": float(full["imag_max"]),
            "lowest_brightest": bool(osc[0] >= osc[:3].max()), "omega_dt2": om[2.0], "omega_dt1": om[1.0],
            "offset_dt2": om[2.0] - ex, "offset_dt1": om[1.0] - ex, "ratio": (om[2.0] - ex) / (om[1.0] - ex),
            "richardson": rich - ex, "richardson_tda": rich - float(tda["energies"][0]), "half_width": hw, "n_k": 16}


def _dephasing_excitonic_coulomb2d(extended=False):
    """The 2D two-band parabolic model (m_e = m_h = 2: mu = 1; eps = 1: Ry* = 1/2 hartree; E_g = 1 hartree) with
    V = 1/r on cell-centred box grids of spacing 0.5 and half-widths 8, 16 and 32 bohr^-1 (excitonic.wannier_equation,
    sparse: LOBPCG with the corrected weight -Z(1/2) h at q = 0): the 1s binding E_g - E_1 in Ry*, the 1/L^2 extrapolation
    from L = 16 and 32; the corrected trapezoidal rule for int exp(-q^2)/q d^2q = pi^(3/2) at h = 0.5, 0.25 and 0.125;
    Z(1/2) of the square lattice by Ewald summation at two splittings.  With ``extended``, also L = 64 and the spacings
    0.25 and 0.125 at L = 8."""
    from ..solids import excitonic
    pm = excitonic.ParabolicTwoBand(gap=1.0, mass_e=2.0, mass_h=2.0, dim=2)
    V = excitonic.coulomb_2d(1.0)

    def binding(L, n):
        r = excitonic.wannier_equation(pm, excitonic.BoxKernel(V, excitonic.box_grid(L, n, 2)), tda=True, method="sparse",
                                       n_states=1)
        return (1.0 - float(r["energies"][0])) / 0.5
    rows = [{"L": L, "n": int(4 * L), "h": 0.5, "binding": binding(L, int(4 * L))} for L in (8.0, 16.0, 32.0)]
    eb = {r["L"]: r["binding"] for r in rows}
    Z = excitonic.epstein_zeta_half(np.eye(2))
    errs = []
    for h in (0.5, 0.25, 0.125):
        ax = h * np.arange(-int(7 / h), int(7 / h) + 1)
        X, Y = np.meshgrid(ax, ax, indexing="ij")
        q = np.hypot(X, Y)
        s = float(np.sum(np.where(q > 0, np.exp(-(q**2)) / np.where(q > 0, q, 1.0), 0.0))) * h * h - h * Z
        errs.append(abs(s - np.pi**1.5))
    out = {"rows": rows, "monotone": bool(eb[8.0] < eb[16.0] < eb[32.0] < 4.0),
           "truncation_ratio": (4 - eb[16.0]) / (4 - eb[32.0]), "extrapolated": (4 * eb[32.0] - eb[16.0]) / 3,
           "zeta": Z, "zeta_other_splitting": excitonic.epstein_zeta_half(np.eye(2), alpha=0.7),
           "quadrature_errors": errs, "quadrature_ratios": [errs[0] / errs[1], errs[1] / errs[2]]}
    if extended:
        out["extended"] = [{"L": 64.0, "n": 256, "h": 0.5, "binding": binding(64.0, 256)}] + [
            {"L": 8.0, "n": n, "h": 16.0 / n, "binding": binding(8.0, n)} for n in (64, 128)]
    return out


def _dephasing_excitonic_dephasing_validator() -> list:
    key, out = "engines_dephasing", []
    c = _sbe_dephasing_houston()
    stored = _engine_data("dephasing_excitonic").get("c13")
    ok = bool(c["difference"] <= c["tolerance"] and 3.0 < c["ratio"] < 5.5)
    if stored:
        ok = bool(ok and float(stored["difference"]) <= float(stored["tolerance"]))
        cell = f"; the stored cell difference {float(stored['difference']):.3e} (tolerance {float(stored['tolerance']):.3e})"
    else:
        cell = "; no stored cell data (run docs/engine_numbers_atoms_media.py dephasing_excitonic)"
    out.append(ValidationResult(key, "wannier_dephasing_agrees_with_the_houston_gauge", ok, c["difference"],
                                "cell sbe-dephasing-houston: the Wannier (velocity-gauge, orbital-basis) propagator with "
                                "the smooth operator (25 meV) and the Houston-gauge band solver solids.sbe_bands, at T2 = 200 "
                                "a.u. on the same 16 k points of the Rice-Mele chain (2-cycle pulse of 0.004 a.u. at 0.014 "
                                "a.u.), agree at 300 steps per cycle within the sum of their step-halving errors |j(dt) - "
                                "j(dt/2)| / 3, relative to max |j|, and their difference falls at second order (ratio 3 to 5.5 "
                                "from 150 to 300 steps per cycle); the stored cell difference, when present, within its "
                                "tolerance",
                                detail=f"difference {c['difference']:.3e} at 300 and {c['difference_coarse']:.3e} at 150 steps per "
                                       f"cycle (ratio {c['ratio']:.2f}); step-halving errors {c['error_wannier']:.3e} (Wannier) "
                                       f"and {c['error_houston']:.3e} (Houston), sum {c['tolerance']:.3e}{cell}"))
    fl = _dephasing_excitonic_floor()
    f = fl["floors"]
    ok = bool(fl["ratio_smooth"] > 10 and fl["ratio_subspace"] > 10 and abs(fl["half_step_ratio"] - 1) < 0.25)
    out.append(ValidationResult(key, "reduced_operator_removes_the_crossing_floor", ok, fl["ratio_smooth"],
                                "an SSH chain with an avoided crossing of 2.7 meV at the zone edge (16 k points, 2-cycle pulse "
                                "of 0.003 a.u. at 0.014 a.u., T2 = 200 a.u., every step recorded at 400 steps per cycle): the "
                                "plain band-basis operator raises the mean of |omega j|^2 over harmonic orders 40-80 more than "
                                "ten times above the smooth and the subspace operators (25 meV), and the smooth floor changes "
                                "by less than 25 % at 800 steps per cycle",
                                detail=f"floors relative to the spectrum's peak: plain {f['plain']:.2e}, smooth {f['smooth']:.2e}, "
                                       f"subspace {f['subspace']:.2e}, coherent {f['coherent']:.2e} (ratios "
                                       f"{fl['ratio_smooth']:.1f} and {fl['ratio_subspace']:.1f}); smooth at 800 steps per "
                                       f"cycle {f['smooth_half_step']:.2e} (ratio {fl['half_step_ratio']:.3f}); orders 150-195: "
                                       f"plain {fl['high_orders']['plain'][1]:.2e}, smooth {fl['high_orders']['smooth'][1]:.2e}"))
    d = _dephasing_excitonic_distance()
    ok = bool(d["equilibrium"] < 1e-12 and d["interband"] < 1e-12 and d["trace"] < 1e-12)
    out.append(ValidationResult(key, "distance_dephasing_constant_rate_is_the_uniform_operator", ok,
                                max(d["equilibrium"], d["interband"]),
                                "with gamma(d) = 1/150 a.u. for every separation the distance-dependent dephasing of the "
                                "orbital-basis density matrix (one FFT pair over the Born-von Karman supercell) is the "
                                "band-basis operator: the equilibrium form (Cardenas et al.) with T1 = T2 = 150 a.u., the "
                                "interband form (Brown et al.) with T2 = 150 a.u. alone, within 1e-12 of max |j|; with a rate "
                                "that grows beyond two lattice constants the trace stays 1 within 1e-12",
                                detail=f"equilibrium form {d['equilibrium']:.1e}, interband form {d['interband']:.1e}; trace "
                                       f"{d['trace']:.1e} (Rice-Mele, B displaced by 2 bohr, 8 k points)"))
    lim = _dephasing_excitonic_limits()
    v = lim["variants"]
    ok = bool(lim["max"] < 1e-12 and 9.5 < lim["ratio"] < 10.5)
    out.append(ValidationResult(key, "every_variant_has_the_coherent_limit", ok, lim["max"],
                                "T2 = inf (rate 0 for the distance forms): the plain, subspace and smooth operators and both "
                                "distance-dependent forms give the coherent SBE within 1e-12 of max |j|; the deviation of the "
                                "smooth operator is linear in 1/T2 (ratio 10 +- 0.5 from T2 = 1e5 to 1e6 a.u.)",
                                detail=f"plain {v['plain']:.1e}, subspace {v['subspace']:.1e}, smooth {v['smooth']:.1e}, "
                                       f"distance (equilibrium) {v['distance_equilibrium']:.1e}, distance (interband) "
                                       f"{v['distance_interband']:.1e}; deviations {lim['deviation_1e5']:.3e} and "
                                       f"{lim['deviation_1e6']:.3e} (ratio {lim['ratio']:.4f})"))
    j = _dephasing_excitonic_jitter()
    ok = bool(j["error"] < j["bound"] and j["velocity_fd"] < 1e-7)
    out.append(ValidationResult(key, "jitter_ensemble_is_inhomogeneous_dephasing", ok, j["error"],
                                "a crystal of isolated dimers (one two-level system per cell) with the upper band shifted by "
                                "sigma u, sigma = 0.015 hartree, u ~ N(0, 1) at 12 Gauss-Hermite nodes: the coherent average "
                                "of the currents equals the closed-form Gaussian-dephased linear response up to sigma tau = 3 "
                                "within 1.5 times the step error of the central shot plus 1e-4 (the nodes' error), relative "
                                "to the largest current; the velocity of the shifted bands is the derivative of their "
                                "Hamiltonian within 1e-7",
                                detail=f"ensemble against the closed form {j['error']:.3e}; step error {j['step_error']:.3e} "
                                       f"(bound {j['bound']:.3e}); velocity against central differences {j['velocity_fd']:.1e}"))
    return out


def _dephasing_excitonic_excitonic_validator() -> list:
    key, out = "engines_excitonic", []
    c = _excitonic_sbe_identity()
    stored = _engine_data("dephasing_excitonic").get("c14")
    ok = bool(c["identical"] and c["max_difference"] == 0.0 and c["trace_with_interaction"] < 1e-12)
    if stored:
        ok = bool(ok and float(stored["max_difference"]) <= 0.0)
        cell = f"; the stored cell difference {float(stored['max_difference']):.1e} (tolerance 0)"
    else:
        cell = "; no stored cell data (run docs/engine_numbers_atoms_media.py dephasing_excitonic)"
    cs = c["cases"]
    out.append(ValidationResult(key, "excitonic_without_interaction_is_the_sbe", ok, c["max_difference"],
                                "cell excitonic-sbe-identity: with the soft-Coulomb kernel scaled by zero, through the "
                                "full predictor-corrector, the excitonic SBE gives the current and the conduction population "
                                "of sbe_velocity_gauge bit for bit, coherent and with T2 = 200, T1 = 1000 a.u. (Rice-Mele, 8 k "
                                "points), with the smooth operator those of sbe_velocity_gauge_dephasing, and for the "
                                "parabolic two-band model in the mixed gauge on a box grid; with the interaction the trace "
                                "stays 1 within 1e-12; the stored cell difference, when present, zero",
                                detail="largest differences: " + ", ".join(f"{k} {max(x['current'], x['population']):.1e}"
                                                                          for k, x in sorted(cs.items()))
                                       + f"; trace with the interaction {c['trace_with_interaction']:.1e} (largest |Sigma| "
                                         f"{c['sigma_max_with_interaction']:.2e} hartree){cell}"))
    ln = _dephasing_excitonic_line()
    ok = bool(3.0 < ln["ratio"] < 5.0 and abs(ln["richardson"]) < 2e-6 and ln["lowest_brightest"] and ln["binding"] > 0.03)
    out.append(ValidationResult(key, "exciton_line_is_the_linearized_eigenvalue", ok, ln["richardson"],
                                "the weak-field line of the excitonic SBE below the gap (Rice-Mele, soft Coulomb s = 0.5, a = 8 "
                                "bohr, lambda = 100 bohr, 16 k points; the lowest and brightest exciton, bound by more than "
                                "0.03 hartree) converges at second order in dt (offset ratio 3 to 5 from dt = 2 to 1 a.u.) to "
                                "the lowest eigenvalue of the full linearized problem on the same grid with the same V; the "
                                "Richardson value lies within 2e-6 hartree of it (window leakage about 1e-8, O(dt^4) about "
                                "1e-7)",
                                detail=f"eigenvalue {ln['full']:.7f} hartree (binding {ln['binding']:.4f} below the grid's edge "
                                       f"{ln['edge']:.5f}); line offsets {ln['offset_dt2']:+.3e} and {ln['offset_dt1']:+.3e} "
                                       f"(ratio {ln['ratio']:.2f}); Richardson {ln['richardson']:+.1e}; the Tamm-Dancoff "
                                       f"eigenvalue lies {ln['tda_shift']:+.2e} away ({ln['richardson_tda']:+.2e} from the "
                                       f"Richardson value)"))
    g = _dephasing_excitonic_coulomb2d()
    eb = {r["L"]: r["binding"] for r in g["rows"]}
    qr = g["quadrature_ratios"]
    ok = bool(g["monotone"] and 3.0 < g["truncation_ratio"] < 5.0 and abs(g["extrapolated"] - 4.0) < 0.02
              and all(7.0 < x < 9.0 for x in qr) and abs(g["zeta"] - g["zeta_other_splitting"]) < 1e-12)
    out.append(ValidationResult(key, "two_dimensional_1s_binding_is_four_rydberg", ok, g["extrapolated"],
                                "the 2D two-band parabolic model with V = 1/(eps r) (mu = 1, eps = 1) on box grids of spacing "
                                "0.5 and half-widths 8, 16 and 32 bohr^-1 binds the 1s exciton by E_g - E_1 rising towards the "
                                "closed form 4 Ry*, with the truncation error falling as 1/L^2 (ratio 3 to 5 from L = 16 to "
                                "32) and the 1/L^2 extrapolation within 0.02 Ry* of 4; the corrected weight -Z(1/2) h at q = 0 "
                                "makes the rule for int exp(-q^2)/q d^2q = pi^(3/2) third order (error ratios 8 +- 1), with "
                                "Z(1/2) independent of the Ewald splitting within 1e-12",
                                detail=f"E_b / Ry* = {eb[8.0]:.5f}, {eb[16.0]:.5f}, {eb[32.0]:.5f} at L = 8, 16, 32 (truncation "
                                       f"ratio {g['truncation_ratio']:.2f}); extrapolated {g['extrapolated']:.5f}; quadrature "
                                       f"errors {g['quadrature_errors'][0]:.2e}, {g['quadrature_errors'][1]:.2e}, "
                                       f"{g['quadrature_errors'][2]:.2e} (ratios {qr[0]:.2f}, {qr[1]:.2f}); Z(1/2) = "
                                       f"{g['zeta']:.12f}"))
    return out


META_P9 = {
    ("engines_dephasing", "wannier_dephasing_agrees_with_the_houston_gauge"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_dephasing", "reduced_operator_removes_the_crossing_floor"): dict(kind="signature", parameter_source=_CHOSEN),
    ("engines_dephasing", "distance_dephasing_constant_rate_is_the_uniform_operator"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_dephasing", "every_variant_has_the_coherent_limit"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_dephasing", "jitter_ensemble_is_inhomogeneous_dephasing"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_excitonic", "excitonic_without_interaction_is_the_sbe"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_excitonic", "exciton_line_is_the_linearized_eigenvalue"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_excitonic", "two_dimensional_1s_binding_is_four_rydberg"): dict(kind=_ANALYTIC, parameter_source=_NA),
}

VALIDATORS_P9 = {"engines_dephasing": _dephasing_excitonic_dephasing_validator, "engines_excitonic": _dephasing_excitonic_excitonic_validator}


# --------------------------------------------------------------------------------- stochastic
_register(BenchmarkDataset(
    key="engines_stochastic", library_record=True,
    paper="ultrafastq: stochastic-inversion spectroscopy -- Tikhonov regularization with the "
          "L-curve, ghost and response-matrix inversions of shot-resolved spectra, ghost transient absorption",
    reference="expdata.stochastic_spectroscopy; Kayser et al., Nat. Commun. 10, 4761 (2019); Driver et al., Phys. Chem. "
              "Chem. Phys. 22, 2704 (2020); Hansen, SIAM Rev. 34, 561 (1992); Hansen and O'Leary, SIAM J. Sci. Comput. 14, "
              "1487 (1993); Frasinski et al., PRL 111, 073002 (2013); Saldin, Schneidmiller and Yurkov, New J. Phys. 12, "
              "035010 (2010)",
    platform="closed forms of Tikhonov regularization and of the L-curve's curvature, exact inversions of noise-free "
             "synthetic SASE data, partial covariance against expdata.covariance_mapping, the statistics of chaotic light, "
             "and the multimode-BSV transient-absorption shots of helium (atto_interferometry.transient_absorption) against "
             "their resolved transmission, computed in the run",
    missing_for_quantitative=["measured shot-resolved incident spectra with buckets or low-resolution transmitted spectra "
                              "of the same shots (SASE or BSV-driven harmonics)"], **_COMMON))

def _stochastic_grid():
    """The incident grid of the synthetic checks (81 points, spacing 0.125), its mean spectrum (FWHM 6) and its
    trapezoid weights."""
    om = np.linspace(-5.0, 5.0, 81)
    return om, np.exp(-4 * np.log(2) * om**2 / 36.0), 0.125 * np.r_[0.5, np.ones(79), 0.5]


def _stochastic_lorentz(x, a, x0, f, c):
    return c + a / (1 + (2 * (x - x0) / f) ** 2)


def _stochastic_fwhm(x, od, f0, half):
    """The FWHM of a Lorentzian plus constant fitted to an absorbance within half of 0.3."""
    from scipy.optimize import curve_fit
    sel = np.abs(x - 0.3) < half
    p, _ = curve_fit(_stochastic_lorentz, x[sel], od[sel], p0=[1.0, 0.3, f0, 0.1], maxfev=5000)
    return abs(float(p[2]))


def _stochastic_conditioned(m, n, cond, rng):
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (U * np.geomspace(1.0, 1.0 / cond, n)) @ V.T


def _stochastic_helium():
    """Helium (n <= 5, l <= 2, linewidth 0.05 eV) under 12 BSV sub-teeth of a 10 fs XUV around H14.5 of 800 nm (spaced
    by 0.6 of their width, independent squeezed-vacuum amplitudes, 2000 shots); the IR (2e12 W/cm^2, 10 fs) at -2000 a.u.
    (before the XUV) and at 0; NL = 0.2; noise-free buckets of the whole window."""
    from ..atto_interferometry.transient_absorption import HeliumModel, dressed_kernel, squeezed_vacuum_amplitudes
    from ..expdata.stochastic_spectroscopy import ata_ghost
    w_ir = 1239.84193 / 800 / AU_EV
    c, xuv, m = 14.5 * w_ir, 10.0 / AU_FS, 12
    teeth = c + (np.arange(m) - (m - 1) / 2) * 0.6 * 4 * np.log(2) / xuv
    om = np.linspace(c - 0.8 / AU_EV, c + 0.8 / AU_EV, 81)
    K = dressed_kernel(HeliumModel.build(n_max=5, l_max=2, linewidth_ev=0.05), teeth, [-2000.0, 0.0], om, omega_ir=w_ir,
                       ir_intensity=2e12, xuv_fwhm=xuv, ir_fwhm=10.0 / AU_FS, dt=1.0)
    a = squeezed_vacuum_amplitudes(2000, n_modes=m, rng=np.random.default_rng(5))
    return ata_ghost(K, a / np.sqrt((np.abs(a) ** 2).mean()), (om[0], om[-1]), density_length=0.2, delay_indices=[0, 1]), m


def _stochastic_validator() -> list:
    from ..expdata.covariance_mapping import partial_covariance_map
    from ..expdata.stochastic_spectroscopy import (
        difference_operator,
        ghost_absorption,
        l_curve,
        response_matrix,
        sase_modes,
        stochastic_transfer,
        synthetic_sase,
        tikhonov,
    )
    key, out = "engines_stochastic", []
    eps = float(np.finfo(float).eps)
    om, sbar, w = _stochastic_grid()
    # 1 -- Tikhonov against its closed form
    rng = np.random.default_rng(11)
    A = _stochastic_conditioned(60, 20, 100.0, rng)
    b = rng.standard_normal(60)
    square = np.eye(20) + 0.3 * rng.standard_normal((20, 20)) / np.sqrt(20)
    worst = 0.0
    for L, Lm in ((None, np.eye(20)), ("first", difference_operator(20, 1)), ("second", difference_operator(20, 2)),
                  (square, square)):
        for lam in (1e-3, 0.1, 1.0):
            xc = np.linalg.solve(A.T @ A + lam**2 * Lm.T @ Lm, A.T @ b)
            worst = max(worst, float(np.linalg.norm(tikhonov(A, b, lam, L) - xc) / np.linalg.norm(xc)),
                        float(np.linalg.norm(l_curve(A, b, [lam], L)["solutions"][0] - xc) / np.linalg.norm(xc)))
    out.append(ValidationResult(key, "tikhonov_matches_its_closed_form", bool(worst < 1e-9), worst,
                                "x = (A^T A + lam^2 L^T L)^-1 A^T b by the stacked least-squares solver and by the standard-form "
                                "scan (A-weighted generalized inverse of L, one SVD) for L = I, first and second differences and a "
                                "square matrix, lam = 1e-3, 0.1, 1, cond(A) = 100: within 1e-9 relative (the normal matrix has "
                                "cond <= 2e5)",
                                detail=f"largest relative deviation {worst:.1e} over 12 cases and both solvers"))
    # 2 -- the closed-form curvature of the L-curve against finite differences
    rng = np.random.default_rng(2)
    U, _ = np.linalg.qr(rng.standard_normal((80, 40)))
    V, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    s = np.logspace(0, -6, 40)
    A = (U * s) @ V.T
    b = A @ (V @ (np.sqrt(s) * rng.standard_normal(40))) + 1e-4 * rng.standard_normal(80)
    h, worst, found = 1e-3, 0.0, True
    for L in (None, "first", "second"):
        lc = l_curve(A, b, None, L)
        found = found and lc["corner_found"]
        i = np.arange(10, 90, 8)
        u = np.log(lc["lams"][i])
        cs = [l_curve(A, b, np.exp(u + dd), L) for dd in (-h, 0.0, h)]
        x = [np.log(c["residual_norm"]) for c in cs]
        y = [np.log(c["solution_norm"]) for c in cs]
        x1, y1 = (x[2] - x[0]) / (2 * h), (y[2] - y[0]) / (2 * h)
        x2, y2 = (x[2] - 2 * x[1] + x[0]) / h**2, (y[2] - 2 * y[1] + y[0]) / h**2
        kfd = (x1 * y2 - x2 * y1) / (x1**2 + y1**2) ** 1.5
        worst = max(worst, float(np.max(np.abs(kfd - lc["curvature"][i])) / np.max(np.abs(lc["curvature"]))))
    out.append(ValidationResult(key, "l_curve_curvature_is_the_closed_form", bool(worst < 1e-4 and found), worst,
                                "the curvature of (log ||A x - b||, log ||L x||) from rho, eta and d eta / d lam alone (rho' = "
                                "-lam^2 eta') equals central differences in log lam (h = 1e-3) within 1e-4 of max |kappa| on an "
                                "ill-posed problem (singular values 1 to 1e-6, noise 1e-4) for L = I, first and second "
                                "differences, each with a corner",
                                detail=f"largest deviation {worst:.1e} of max |kappa|; corners found: {found}"))
    # 3 -- noise-free full-rank data
    T4 = np.exp(-_stochastic_lorentz(om, 1.0, 0.3, 0.4, 0.1))
    S = synthetic_sase(400, om, sbar, 40.0, rng=1)
    r = ghost_absorption(S, S @ (w * T4), omega=om, lam=0.0, n_boot=0)
    e_g, t_g = float(np.max(np.abs(r["response"] - T4)) / T4.max()), 100 * r["condition"] * eps
    K = response_matrix(om, np.arange(-4.5, 4.51, 0.5), 1.0)
    Y = S @ (K * T4[None, :]).T
    rq = stochastic_transfer(S, Y, K, lam=0.0, n_boot=0, method="qr")
    rg = stochastic_transfer(S, Y, K, lam=0.0, n_boot=0, method="gram")
    e_q, t_q = float(np.max(np.abs(rq["response"] - T4)) / T4.max()), 100 * rq["condition"] * eps
    e_r, t_r = float(np.max(np.abs(rg["response"] - T4)) / T4.max()), 100 * rg["condition"] ** 2 * eps
    ok = bool(r["rank"] == om.size and e_g < t_g and e_q < t_q and e_r < t_r)
    out.append(ValidationResult(key, "noise_free_inversion_is_exact", ok, e_g,
                                "consistent data of 400 SASE shots on 81 channels (pulses of 40 units): the unregularized bucket "
                                "inversion (QR) and the response-matrix transfer (19 channels of resolution 1.0) by QR return the "
                                "transmission within 100 cond eps, the transfer by the Gram matrix within 100 cond^2 eps",
                                detail=f"bucket {e_g:.1e} (bound {t_g:.1e}, rank {r['rank']}), transfer QR {e_q:.1e} (bound "
                                       f"{t_q:.1e}), transfer Gram {e_r:.1e} (bound {t_r:.1e})"))
    # 4 -- the L-curve corner against the lam of least true error
    T2 = np.exp(-(0.1 + _stochastic_lorentz(om, 1.0, 0.5, 0.8, 0.0) + _stochastic_lorentz(om, 0.5, -2.0, 1.2, 0.0)))
    ratios, inside = [], True
    for seed in range(5):
        S = synthetic_sase(1500, om, sbar, 10.0, rng=seed)
        y0 = S @ (w * T2)
        y = y0 + 0.02 * y0.mean() * np.random.default_rng(100 + seed).standard_normal(y0.size)
        r = ghost_absorption(S, y, omega=om, n_boot=0)
        lc = r["l_curve"]
        k = int(np.argmin(np.linalg.norm(lc["solutions"] - T2[None], axis=1)))
        inside = inside and lc["corner_found"] and 0 < k < lc["lams"].size - 1
        ratios.append(float(r["lam"] / lc["lams"][k]))
    dec = float(np.max(np.abs(np.log10(ratios))))
    out.append(ValidationResult(key, "l_curve_within_a_decade_of_the_optimum", bool(dec <= 1.0 and inside), dec,
                                "SASE ghost data with 2 % bucket noise (1500 shots, spikes of FWHM 0.39 on a band of FWHM 6, "
                                "two lines), five seeds: the L-curve corner lies within one decade of the lam that minimizes "
                                "the true error on the same scan, and that optimum lies inside the scan",
                                detail="lam_L / lam_opt = " + ", ".join(f"{x:.3f}" for x in ratios)))
    # 5 -- partial covariance removes a background linear in the pulse energy
    T6 = np.exp(-_stochastic_lorentz(om, 1.0, 0.3, 0.6, 0.1))
    inten = np.random.default_rng(6).lognormal(0.0, 0.3, 600)
    S = synthetic_sase(600, om, sbar, 40.0, rng=5) * inten[:, None]
    y = S @ (w * T6) + 0.7 * (S @ (w * T6)).mean() * inten / inten.mean()
    r = ghost_absorption(S, y, omega=om, lam=0.0, nuisance=inten, intercept=True, n_boot=0)
    e_p, t_p = float(np.max(np.abs(r["response"] - T6)) / T6.max()), 100 * r["condition"] * eps
    biased = float(np.max(np.abs(ghost_absorption(S, y, omega=om, lam=0.0, intercept=True, n_boot=0)["response"] - T6)))
    pc = partial_covariance_map(np.column_stack([S * w[None, :], y]), inten)
    e_m = float(np.max(np.abs(np.linalg.solve(pc[:-1, :-1], pc[:-1, -1]) - r["response"])) / T6.max())
    t_m = 100 * r["condition"] ** 2 * eps
    out.append(ValidationResult(key, "partial_covariance_removes_the_pulse_energy_background",
                                bool(e_p < t_p and biased > 0.1 and e_m < t_m), e_p,
                                "600 shots with a log-normal common-mode intensity (30 %) and a bucket background proportional to "
                                "it (Driver et al. 2020, Eq. 2): projecting the intensity and a constant out returns the "
                                "transmission within 100 cond eps, ignoring the intensity errs by more than 0.1, and the result "
                                "solves the partial covariance maps of covariance_mapping within 100 cond^2 eps",
                                detail=f"projected {e_p:.1e} (bound {t_p:.1e}); unprojected {biased:.2f}; against "
                                       f"partial_covariance_map {e_m:.1e} (bound {t_m:.1e})"))
    # 6 -- thermal statistics of the SASE shots and the closed forms of a Gaussian band
    om6 = np.linspace(-4.0, 4.0, 61)
    sb6 = np.exp(-4 * np.log(2) * om6**2 / 25.0)
    N = 20000
    I6 = synthetic_sase(N, om6, sb6, 20.0, rng=3)
    m_dev = float(np.max(np.abs(I6.mean(axis=0) / sb6 - 1)))
    g_dev = float(np.max(np.abs((I6**2).mean(axis=0) / I6.mean(axis=0) ** 2 - 2)))
    E6 = I6 @ ((om6[1] - om6[0]) * np.r_[0.5, np.ones(59), 0.5])
    M6 = sase_modes(om6, sb6, 20.0)["modes"]
    v_dev = float(E6.var(ddof=1) / E6.mean() ** 2 * M6 - 1)
    wide = np.linspace(-12.0, 12.0, 481)
    sig = 5.0 / (2 * np.sqrt(2 * np.log(2)))
    mw = sase_modes(wide, np.exp(-0.5 * (wide / sig) ** 2), 20.0)
    cf = max(abs(mw["coherence_time"] * sig / np.sqrt(np.pi) - 1),
             abs(mw["modes"] / np.sqrt(1 + sig**2 * 400.0 / (2 * np.log(2))) - 1))
    ok = bool(m_dev < 5 / np.sqrt(N) and g_dev < 10 / np.sqrt(N) and abs(v_dev) < 5 * np.sqrt(8 / N) and cf < 1e-6)
    out.append(ValidationResult(key, "sase_shots_are_thermal", ok, float(cf),
                                "synthetic_sase (20000 shots, 61 channels, pulses of 20 units): every channel's mean within "
                                "5/sqrt(N) of the mean spectrum, g2 = 2 within 10/sqrt(N), the shot energy's relative variance "
                                "1/M within 5 sqrt(8/N); for a Gaussian band of rms sigma sase_modes gives tau_c = sqrt(pi)/sigma "
                                "(Saldin et al. 2010) and M = sqrt(1 + sigma^2 T^2/(2 ln 2)) within 1e-6",
                                detail=f"mean {m_dev:.4f} (bound {5 / np.sqrt(N):.4f}), g2 {g_dev:.4f} (bound "
                                       f"{10 / np.sqrt(N):.4f}), energy variance x M - 1 = {v_dev:.4f} (bound "
                                       f"{5 * np.sqrt(8 / N):.3f}, M = {M6:.2f}); closed forms {cf:.1e}"))
    # 7 -- the transfer resolves a line below the second spectrometer's resolution
    centers = np.arange(-4.5, 4.51, 0.5)
    K = response_matrix(om, centers, 1.0)
    S = synthetic_sase(1500, om, sbar, 40.0, rng=2)
    Y0 = S @ (K * T4[None, :]).T
    Y = Y0 + 0.01 * Y0.mean() * np.random.default_rng(3).standard_normal(Y0.shape)
    r = stochastic_transfer(S, Y, K, n_boot=0)
    wr = _stochastic_fwhm(om, r["absorbance"], 0.4, 1.5)
    wl = _stochastic_fwhm(centers, -np.log(r["low_resolution"]), 1.0, 2.5)
    out.append(ValidationResult(key, "transfer_resolves_below_the_instrument", bool(abs(wr / 0.4 - 1) < 0.1 and wl > 0.8),
                                float(abs(wr / 0.4 - 1)),
                                "a line of FWHM 0.4 seen by a second spectrometer of resolution 1.0 (Gaussian, channels every "
                                "0.5; 1500 shots, 1 % noise per channel): the stochastic transfer at the L-curve corner returns "
                                "the width within 10 %, while the directly measured low-resolution line is broader than twice "
                                "the true width (a Voigt profile of FWHM about 1.23)",
                                detail=f"reconstructed FWHM {wr:.4f}, low-resolution FWHM {wl:.3f}, true 0.4"))
    # 8 -- ghost transient absorption of helium against the resolved transmission (cells ata-ghost-local and -dressed)
    g, m = _stochastic_helium()
    ident, tols = [], []
    for d in range(2):
        lam = float(g["lam"][d])
        xdy = ghost_absorption(g["incident"], g["nonlocal_bucket"][:, d], omega=g["omega"], lam=lam, prior=None,
                               n_boot=0)["response"]
        ident.append(float(np.max(np.abs(g["transmission"][d] - g["direct_blurred"][d] - xdy))))
        tols.append(100 * eps * float(g["ghost"]["singular_values"][0]) / lam * float(np.max(np.abs(g["transmission"][d]))))
    dev, nl = [float(x) for x in g["deviation"]], [float(x) for x in g["nonlocality"]]
    stored = _engine_data("stochastic").get("cells")
    ok = bool(g["rank"] == 2 * m - 1 and ident[0] < tols[0] and ident[1] < tols[1] and dev[0] <= 1e-4 and nl[0] < 3e-3
              and nl[1] > nl[0])
    if stored:
        same = max(abs(stored["local"]["deviation"] / dev[0] - 1), abs(stored["dressed"]["deviation"] / dev[1] - 1))
        ok = bool(ok and same < 1e-6 and stored["local"]["deviation"] <= stored["tolerance"])
        cell = f"; the stored cell values equal the live ones within {same:.1e}"
    else:
        cell = "; no stored cell data (run docs/engine_numbers_atoms_media.py stochastic)"
    out.append(ValidationResult(key, "ata_ghost_matches_the_resolved_transmission", ok, dev[0],
                                "cells ata-ghost-local and ata-ghost-dressed: helium (n <= 5, l <= 2, 0.05 eV) under 12 BSV "
                                "sub-teeth of a 10 fs XUV around H14.5 of 800 nm, 2000 shots, NL = 0.2: the incident spectra have "
                                "rank 2M - 1 = 23; T_ghost - [x_p + Res (T_direct - x_p)] = X_lam dy within 100 eps s_max / lam "
                                "of the largest transmission at both delays; with the IR (2e12 W/cm^2, 10 fs) 48 fs before the XUV "
                                "the response is local within 3e-3 and the bucket route meets the resolved transmission through "
                                "the resolution matrix within 1e-4 (consistent cell); with the IR overlapping the response is less "
                                "local and the difference is documented; the stored cell values, when present, equal the live "
                                "ones within 1e-6",
                                detail=f"rank {g['rank']}; identity {ident[0]:.1e} and {ident[1]:.1e} (bounds {tols[0]:.1e}, "
                                       f"{tols[1]:.1e}); IR before: deviation {dev[0]:.2e}, non-locality {nl[0]:.2e}; IR "
                                       f"overlapping: deviation {dev[1]:.3e}, non-locality {nl[1]:.3e}{cell}"))
    return out


META_STOCHASTIC = {
    ("engines_stochastic", "tikhonov_matches_its_closed_form"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_stochastic", "l_curve_curvature_is_the_closed_form"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_stochastic", "noise_free_inversion_is_exact"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_stochastic", "l_curve_within_a_decade_of_the_optimum"): dict(kind="synthetic", parameter_source=_CHOSEN),
    ("engines_stochastic", "partial_covariance_removes_the_pulse_energy_background"): dict(kind=_ANALYTIC,
                                                                                          parameter_source=_CHOSEN),
    ("engines_stochastic", "sase_shots_are_thermal"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_stochastic", "transfer_resolves_below_the_instrument"): dict(kind="synthetic", parameter_source=_CHOSEN),
    ("engines_stochastic", "ata_ghost_matches_the_resolved_transmission"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
}

VALIDATORS_STOCHASTIC = {"engines_stochastic": _stochastic_validator}


# ----------------------------------------------------------------------------------- adapters
_register(BenchmarkDataset(
    key="engines_adapters", library_record=True,
    paper="ultrafastq: stored-output readers of the independent codes of the long runs",
    reference="benchmarks.independent.external_outputs; Brown et al., Comput. Phys. Commun. 250, 107062 (2020) (RMT); "
              "Scrinzi, Comput. Phys. Commun. 270, 108146 (2022) (tRecX); Zhu, Ni and Wu, Comput. Phys. Commun. 311, 109549 "
              "(2025) (eTraj.jl); Brahms and Travers, Luna.jl, Zenodo 10.5281/zenodo.18326014",
    platform="synthetic outputs written in the run in each code's format as its sources and documentation state it, read "
             "back, converted to the library's conventions and compared with closed forms (the harmonic amplitudes of dipole "
             "series, a Gaussian pulse under group-velocity dispersion, a Gaussian beam in Hankel space, eTraj.jl's binning "
             "rule), and registered as stored references in a temporary checkout",
    missing_for_quantitative=["the long runs of RMT and tRecX, eTraj.jl (cell coulomb-orbits-sfa-identity) and Luna.jl (cell uppe-envelope-limit)",
                              "the sign of RMT's dipole operator and the columns of tRecX's expec and spectrum files, which "
                              "the sources read do not state (explicit arguments of the conversions)"], **_COMMON))

_adapters_tolerance = 1e-12


def _adapters_validator() -> list:
    from .independent.external_outputs import format_checks
    key, out = "engines_adapters", []
    r = format_checks()
    tol = _adapters_tolerance
    rm, tr = r["rmt"], r["trecx"]
    out.append(ValidationResult(key, "rmt_outputs_read_back_bit_for_bit", bool(rm["round_trip"] == 0.0 and rm["layout_ok"]),
                                float(rm["round_trip"]),
                                "RMT's EField (3N + 1 columns, no header), expec_z_all and expec_v_all (headings 0001_x ...; a "
                                "column in Fortran's three-digit-exponent form) and pop_all files of two solutions, with the "
                                "suffix from input.conf, are read back bit for bit and assigned to solutions and components",
                                detail=f"largest deviation {rm['round_trip']:.1e} over {rm['files']} files of {rm['points']} "
                                       f"samples and {rm['solutions']} solutions"))
    dev = max(rm["spectrum_length"], rm["spectrum_velocity"])
    out.append(ValidationResult(key, "rmt_harmonic_amplitudes_meet_closed_forms", bool(dev < tol), float(dev),
                                f"the library's harmonic amplitudes of the length and velocity forms read from RMT's files "
                                f"(-Omega^2 d(Omega) and i Omega v(Omega), sin^2 window) equal the closed-form geometric "
                                f"sums of the written sinusoids within {tol:.0e} of the largest",
                                detail=f"length form {rm['spectrum_length']:.1e}, velocity form {rm['spectrum_velocity']:.1e}"))
    out.append(ValidationResult(key, "trecx_tables_read_back_bit_for_bit", bool(tr["round_trip"] == 0.0 and tr["grammar_ok"]),
                                float(tr["round_trip"]),
                                "tRecX's run directory SomeName/0000 with tables in the grammar of its plotting tools (axis "
                                "names before ':', column names after '=', comma or blank separators, two-axis blocks), linp "
                                "and the input copy is read back bit for bit",
                                detail=f"largest deviation {tr['round_trip']:.1e} over {tr['files']} files"))
    dev = max(tr["dipole_spectrum"], tr["energy_spectrum"])
    out.append(ValidationResult(key, "trecx_conversions_meet_closed_forms", bool(dev < tol), float(dev),
                                f"a dipole column in optical cycles converted to the library's harmonic amplitude, and dP/dk "
                                f"converted to dP/dE, equal their closed forms within {tol:.0e} of the largest",
                                detail=f"harmonic amplitude {tr['dipole_spectrum']:.1e}; dP/dE {tr['energy_spectrum']:.1e} "
                                       f"({tr['points']} samples)"))
    if not r["h5py"]:                                                     # pragma: no cover - the io extra
        for name in ("etraj_outputs_read_back_in_julia_order", "etraj_bins_keep_the_collected_probability",
                     "etraj_stored_axis_lies_below_the_bins", "luna_outputs_read_back_bit_for_bit",
                     "luna_dispersed_pulse_meets_the_closed_form", "luna_radial_field_meets_the_hankel_pair"):
            out.append(ValidationResult(key, name, True, float("nan"), "skipped: h5py (the io extra) is not installed",
                                        detail="the HDF5 and JLD2 outputs of eTraj.jl and Luna.jl need h5py"))
    else:
        et, lu = r["etraj"], r["luna"]
        out.append(ValidationResult(key, "etraj_outputs_read_back_in_julia_order",
                                    bool(et["round_trip"] == 0.0 and et["formats_ok"]), float(et["round_trip"]),
                                    "eTraj.jl's outputs (HDF5, and JLD2 with its 512-byte header) are read back bit for bit, "
                                    "momentum_spec in Julia's [px, py(, pz)] order from the reversed dimensions of the file",
                                    detail=f"largest deviation {et['round_trip']:.1e}; a 2D CTMC and a 3D QTMC map, {et['files']} files"))
        ok = bool(et["probability"] < tol and et["bin_rule"] <= 1.0 + 1e-12)
        out.append(ValidationResult(key, "etraj_bins_keep_the_collected_probability", ok, float(et["probability"]),
                                    f"on the bin centres of eTraj.jl's rule every electron lies within half a bin of its bin, "
                                    f"and densities, energy spectra and (E, cos theta) maps keep the collected probability "
                                    f"within {tol:.0e}",
                                    detail=f"probability {et['probability']:.1e}; largest distance of an electron from its "
                                           f"centre {et['bin_rule']:.6f} half bins"))
        out.append(ValidationResult(key, "etraj_stored_axis_lies_below_the_bins", bool(abs(et["axis_offset_bins"] - 1.0) < 1e-9),
                                    float(et["axis_offset_bins"]),
                                    "eTraj.jl stores px = range(-p_max, p_max, length = N) but fills bin i with "
                                    "round((p + p_max)/(2 p_max/N)) = i: the stored axis lies one bin below the bin centre "
                                    "at -p_max and on it at +p_max",
                                    detail=f"largest offset {et['axis_offset_bins']:.12f} bins"))
        out.append(ValidationResult(key, "luna_outputs_read_back_bit_for_bit", bool(lu["round_trip"] == 0.0 and lu["radial_ok"]),
                                    float(lu["round_trip"]),
                                    "Luna.jl's HDF5 outputs (Eω as (r, i) compounds with reversed dimensions, z, grid, "
                                    "simulation_type, stats, meta) are read back bit for bit, with N and R of a radial run "
                                    "from the transform's description",
                                    detail=f"largest deviation {lu['round_trip']:.1e}; a mode-averaged and a radial run"))
        dev = max(lu["gvd"], lu["library_propagation"], lu["energy"])
        out.append(ValidationResult(key, "luna_dispersed_pulse_meets_the_closed_form", bool(dev < tol), float(dev),
                                    f"a Gaussian pulse propagated by Luna's linear step -i (beta - beta_1 omega) with beta_2 "
                                    f"only reads back as the closed-form chirped pulse, its library spectrum conj(E_omega) "
                                    f"evolves as exp(+i (beta - beta_1 omega) z) and its energies agree, within {tol:.0e}",
                                    detail=f"field {lu['gvd']:.1e}, library propagation {lu['library_propagation']:.1e}, "
                                           f"energies {lu['energy']:.1e}, over {lu['dispersion_lengths']:.0f} dispersion lengths"))
        dev = max(lu["radial"], lu["radial_energy"])
        out.append(ValidationResult(key, "luna_radial_field_meets_the_hankel_pair", bool(dev < tol), float(dev),
                                    f"a Gaussian beam stored in Hankel space (int E J0(k r) r dr) is transformed back by "
                                    f"Hankel.jl's QDHT to its profile and energy within {tol:.0e}",
                                    detail=f"field {lu['radial']:.1e}, energy {lu['radial_energy']:.1e}"))
    rg = r["registration"]
    out.append(ValidationResult(key, "registered_runs_verify", bool(rg["ok"] and rg["change_found"]), float(rg["files"]),
                                "register_external_run writes for every run directory a reference in the format of "
                                "references.json that verify_reference accepts, and a changed byte is found",
                                detail=f"{rg['references']} references, {rg['files']} files hashed; changed byte found: "
                                       f"{rg['change_found']}"))
    return out


META_ADAPTERS = {
    ("engines_adapters", "rmt_outputs_read_back_bit_for_bit"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_adapters", "rmt_harmonic_amplitudes_meet_closed_forms"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_adapters", "trecx_tables_read_back_bit_for_bit"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_adapters", "trecx_conversions_meet_closed_forms"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_adapters", "etraj_outputs_read_back_in_julia_order"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_adapters", "etraj_bins_keep_the_collected_probability"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_adapters", "etraj_stored_axis_lies_below_the_bins"): dict(
        kind=_ANALYTIC, parameter_source="published: eTraj.jl, src/TrajectorySimulation.jl (master, read 2026-10-13)"),
    ("engines_adapters", "luna_outputs_read_back_bit_for_bit"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_adapters", "luna_dispersed_pulse_meets_the_closed_form"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_adapters", "luna_radial_field_meets_the_hankel_pair"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_adapters", "registered_runs_verify"): dict(kind=_ANALYTIC, parameter_source=_NA),
}

VALIDATORS_ADAPTERS = {"engines_adapters": _adapters_validator}


ENGINES_MEDIA_META = {**META_SAMPLING, **META_RESPONSE_TABLE, **META_SOURCES_PROTOCOL, **META_UPPE, **META_THICK, **META_P9, **META_STOCHASTIC, **META_ADAPTERS}
_VALIDATORS = {**VALIDATORS_SAMPLING, **VALIDATORS_RESPONSE_TABLE, **VALIDATORS_SOURCES_PROTOCOL, **VALIDATORS_UPPE, **VALIDATORS_THICK, **VALIDATORS_P9, **VALIDATORS_STOCHASTIC, **VALIDATORS_ADAPTERS}


def register(validators: dict, meta: dict) -> None:
    """Add the records of the atom and medium engines: drivers, media, propagation and solids."""
    validators.update(_VALIDATORS)
    meta.update(ENGINES_MEDIA_META)
