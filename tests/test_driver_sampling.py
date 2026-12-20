"""One sampler for the driver's phase-space representations (drivers.sampling).

Every check is a closed form, an exact identity or a statistical comparison whose tolerance is stated in its docstring:
"z SE" means |estimate - exact| <= z times the standard error that ``estimate`` reports (4.5 SE: a two-sided false-alarm
probability of 7e-6 per comparison for a Gaussian estimate)."""
import numpy as np
import pytest
from scipy import stats
from scipy.special import gammainc, gammaincc, gammaln

from ultrafastq.drivers import (
    AmplitudeSqueezedDriver,
    BSVDriver,
    CoherentDriver,
    HeavyTailDriver,
    PumpProbeDriver,
    ThermalDriver,
)
from ultrafastq.drivers.ensemble_sampling import sample_mode_coefficients, sample_waveforms
from ultrafastq.drivers.sampling import (
    METHODS,
    estimate,
    normal_order_moment,
    normal_order_values,
    sample_drive,
)
from ultrafastq.ensembles import Ensemble
from ultrafastq.phasespace import coherent, displaced_squeezed, squeezed_vacuum, squeezing_for_nbar, thermal
from ultrafastq.phasespace.gaussian import GaussianState

Z = 4.5
SAMPLED = ("plain", "stratified", "log-strata", "importance")
COH = coherent(1.2 + 0.5j)
TH = thermal(2.0)
SV = squeezed_vacuum(squeezing_for_nbar(3.0))
DSQ = displaced_squeezed(0.8 - 0.4j, 0.6, 1.1)
SIGMA = {"P": 0.0, "wigner": 0.5, "husimi": 1.0}
CODE = {"P": "P", "wigner": "W", "husimi": "Q"}


def _reps(st):
    """(representation, gauge) pairs that exist for the state: P only where it is a positive density."""
    out = [("wigner", None), ("husimi", None), ("positive-p", "minimal"), ("positive-p", "canonical")]
    return ([("P", None)] if st.is_positive("P") else []) + out


def _p_cov(st):
    """The P covariance of (x, y), alpha = x + i y, from the normally ordered moments (phasespace's convention)."""
    N, Mm = st.N[0, 0], st.Mm[0, 0]
    xx, yy, xy = 0.5 * np.real(N + Mm), 0.5 * np.real(N - Mm), 0.5 * np.imag(N + Mm)
    return np.array([[xx, xy], [xy, yy]])


# ------------------------------------------------------------------------------------------------ exact identities
def test_plain_draws_are_the_library_samplers():
    """Exact identity (bit for bit, same seed): plain draws of one Gaussian state are GaussianState.sample (P, W, Q)
    and GaussianState.sample_positive_p (both gauges, with their noise); plain temporal-mode draws are
    ensemble_sampling.sample_mode_coefficients(stratified=False) for every driver statistics."""
    disp_th = GaussianState([0.8 - 0.2j], [[1.5]], [[0.0]])
    for st, rep, code in ((disp_th, "P", "P"), (DSQ, "wigner", "W"), (DSQ, "husimi", "Q"), (SV, "W", "W")):
        s = sample_drive(st, rep, 500, rng=np.random.default_rng(7))
        assert np.array_equal(s.points, st.sample(code, 500, np.random.default_rng(7)))
    for gauge in ("minimal", "canonical"):
        s = sample_drive(DSQ, "positive-p", 500, rng=np.random.default_rng(7), gauge=gauge)
        a, b, xi = DSQ.sample_positive_p(500, np.random.default_rng(7), gauge)
        assert np.array_equal(s.points, a) and np.array_equal(s.conjugate, b) and np.array_equal(s.noise, xi)
    drivers = ((BSVDriver(3), 3), (BSVDriver(2, statistics="twin_beam"), 2), (ThermalDriver(), 1), (CoherentDriver(), 1),
               (AmplitudeSqueezedDriver(r=0.5, nbar=1e4), 1), (HeavyTailDriver(exponent=3.5), 1))
    for drv, M in drivers:
        s = sample_drive(drv, "temporal-mode", 300, rng=np.random.default_rng(5))
        assert np.array_equal(s.points, sample_mode_coefficients(drv, 300, M, np.random.default_rng(5), stratified=False))


def test_seeded_runs_are_reproducible():
    """Exact identity: the same seed (an int or a Generator) gives the same draws, weights and bootstrap error for every
    representation and method; another seed gives other draws."""
    cases = [(TH, "P"), (SV, "wigner"), (SV, "husimi"), (SV, "positive-p"), (BSVDriver(2), "temporal-mode")]
    for st, rep in cases:
        for method in SAMPLED:
            s1 = sample_drive(st, rep, 64, method=method, rng=3)
            s2 = sample_drive(st, rep, 64, method=method, rng=np.random.default_rng(3))
            s3 = sample_drive(st, rep, 64, method=method, rng=4)
            assert np.array_equal(s1.points, s2.points) and np.array_equal(s1.weights, s2.weights)
            assert not np.array_equal(s1.points, s3.points)
            e1 = estimate(s1, s1.intensities, n_boot=50, rng=11)
            e2 = estimate(s2, s2.intensities, n_boot=50, rng=11)
            assert e1.value == e2.value and e1.standard_error == e2.standard_error


def test_quadrature_reproduces_moments_and_orderings_exactly():
    """Closed form to round-off (1e-12, relative to max(1, |exact|)): with 6 Gauss-Hermite nodes per noise direction
    (exact below degree 12) every representation of a coherent, a thermal, a squeezed-vacuum and a displaced squeezed
    state gives <alpha> = mu, <alpha^2> = <a^2> and the covariance of (x, y) of phasespace's convention: the P covariance
    plus 1/4 (W) or 1/2 (Q) per real component; normal_order_moment gives <a^dag a> = nbar and the exact normally
    ordered moments (0,2), (1,2), (2,2), (3,3) of GaussianState.normal_moment from every representation."""
    for st in (COH, TH, SV, DSQ):
        mu = complex(st.mu[0])
        for rep, gauge in _reps(st):
            s = sample_drive(st, rep, 6, method="quadrature", gauge=gauge or "minimal")
            assert s.design == "quadrature" and abs(s.weights.sum() - 1) < 1e-14
            w, a = s.weights, s.points[:, 0]
            assert abs(w @ a - mu) < 1e-12 * max(1.0, abs(mu))
            if rep == "positive-p":
                b = s.conjugate[:, 0]
                assert abs(w @ b - np.conj(mu)) < 1e-12 * max(1.0, abs(mu))
                assert abs(w @ (a * a) - st.normal_moment(0, 2)) < 1e-12 * max(1.0, abs(st.normal_moment(0, 2)))
            else:
                xy = np.stack([a.real - mu.real, a.imag - mu.imag], axis=1)
                cov = (xy * w[:, None]).T @ xy
                exact = _p_cov(st) + 0.5 * SIGMA[rep] * np.eye(2)
                assert np.abs(cov - exact).max() < 1e-12 * max(1.0, np.abs(exact).max())
                assert np.abs(exact - st.cov_real(CODE[rep])).max() < 1e-14 * max(1.0, np.abs(exact).max())
            for p, q in ((1, 1), (0, 2), (1, 2), (2, 2), (3, 3)):
                ref = st.normal_moment(p, q)
                got = normal_order_moment(s, p, q).value
                assert abs(got - ref) < 1e-12 * max(1.0, abs(ref)), (rep, gauge, p, q, got, ref)
            assert abs(normal_order_moment(s, 1, 1).value - st.nbar[0]) < 1e-12 * max(1.0, st.nbar[0])


def test_quadrature_convention_states_and_multimode():
    """Closed form to round-off (1e-12): states.GaussianState (x = (a + a^dag)/sqrt2, vacuum variance 1/2) has its own
    covariance as the Wigner covariance of (sqrt2 Re alpha, sqrt2 Im alpha), plus 1/2 per quadrature for Husimi, and
    nbar = mean_photon_number; the two-mode squeezed vacuum of gaussian_multimode has its 4 x 4 covariance as the
    Wigner covariance, <a_1^dag a_1> = sinh^2 r and the multimode moment <a_1 a_2> = sinh r cosh r."""
    from ultrafastq.gaussian_multimode import MultimodeGaussianState
    from ultrafastq.states import GaussianState as QState
    for qs in (QState.squeezed_vacuum(0.7, 0.4), QState.coherent(0.9 - 0.3j), QState(cov=1.7 * np.eye(2))):
        for rep, add in (("wigner", 0.0), ("husimi", 0.5)):
            s = sample_drive(qs, rep, 6, method="quadrature")
            xp = np.sqrt(2.0) * np.stack([s.points[:, 0].real, s.points[:, 0].imag], axis=1)
            m = s.weights @ xp
            cov = ((xp - m) * s.weights[:, None]).T @ (xp - m)
            assert np.abs(m - qs.mean).max() < 1e-12 and np.abs(cov - qs.cov - add * np.eye(2)).max() < 1e-12
            assert abs(normal_order_moment(s, 1, 1).value - qs.mean_photon_number) < 1e-12
    r = 0.6
    tms = MultimodeGaussianState.two_mode_squeezed(r)
    s = sample_drive(tms, "wigner", 4, method="quadrature")
    xp = np.sqrt(2.0) * np.stack([s.points[:, 0].real, s.points[:, 0].imag, s.points[:, 1].real, s.points[:, 1].imag], axis=1)
    assert np.abs(((xp * s.weights[:, None]).T @ xp) - tms.cov).max() < 1e-12
    assert abs(normal_order_moment(s, 1, 1).value - np.sinh(r) ** 2) < 1e-12
    assert abs(abs(normal_order_moment(s, [0, 0], [1, 1]).value) - np.sinh(r) * np.cosh(r)) < 1e-12


def test_temporal_mode_quadrature_moments():
    """Closed form to round-off (1e-12): relative coefficients of degenerate BSV (M = 1: E c^2 = 1, E c^4 = 3; M = 3:
    E X = 1, E X^2 = a (a + 1) theta^2 = 5/3 for X ~ Gamma(3/2, 2/3)), of thermal light (E|c|^2 = 1, E|c|^4 = 2) and of
    a coherent driver (c = 1)."""
    s = sample_drive(BSVDriver(1), "temporal-mode", 6, method="quadrature")
    assert abs(normal_order_moment(s, 1, 1).value - 1) < 1e-12 and abs(normal_order_moment(s, 2, 2).value - 3) < 1e-12
    s = sample_drive(BSVDriver(3), "temporal-mode", 6, method="quadrature")
    assert abs(estimate(s, s.intensities).value - 1) < 1e-12 and abs(estimate(s, s.intensities**2).value - 5 / 3) < 1e-12
    s = sample_drive(ThermalDriver(), "temporal-mode", 6, method="quadrature")
    assert abs(normal_order_moment(s, 1, 1).value - 1) < 1e-12 and abs(normal_order_moment(s, 2, 2).value - 2) < 1e-12
    s = sample_drive(CoherentDriver(), "temporal-mode", 6, method="quadrature")
    assert s.n == 1 and s.points[0, 0] == 1 and abs(normal_order_moment(s, 1, 1).value - 1) < 1e-12


# ------------------------------------------------------------------------------------------------ statistical checks
@pytest.mark.parametrize("method", SAMPLED)
def test_sampled_moments_within_their_error(method):
    """Every representation and design reproduces the exact first and second moments within 4.5 SE (n = 4000):
    <alpha> = mu, <alpha^2> = <a^2>, <|alpha|^2> = nbar + sigma (sigma = 0, 1/2, 1 for P, W, Q), the positive-P
    <beta alpha> = nbar and <beta^2> = <a^dag^2>; normal_order_moment(1, 1) gives nbar within 4.5 SE.  The weights sum
    to one; zero-variance draws (the P function of a coherent state) are exact to 1e-12."""
    for k, st in enumerate((COH, TH, SV)):
        mu, nbar, a2 = complex(st.mu[0]), float(st.nbar[0]), complex(st.normal_moment(0, 2))
        for j, (rep, gauge) in enumerate(_reps(st)):
            s = sample_drive(st, rep, 4000, method=method, rng=1000 * k + j, gauge=gauge or "minimal")
            assert abs(s.weights.sum() - 1) < 1e-12 and s.weights.min() >= 0
            checks = [(lambda a, b=None: a[:, 0], mu), (lambda a, b=None: a[:, 0] ** 2, a2)]
            if rep == "positive-p":
                checks += [(lambda a, b: b[:, 0] * a[:, 0], nbar), (lambda a, b: b[:, 0] ** 2, np.conj(a2))]
            else:
                checks += [(lambda a: np.abs(a[:, 0]) ** 2, nbar + SIGMA[rep])]
            for f, exact in checks:
                e = estimate(s, f)
                assert abs(e.value - exact) <= Z * e.standard_error + 1e-12 * max(1.0, abs(exact)), (rep, gauge, method)
            e = normal_order_moment(s, 1, 1)
            assert abs(e.value - nbar) <= Z * e.standard_error + 1e-12 * max(1.0, nbar), (rep, gauge, method)


@pytest.mark.parametrize("method", SAMPLED)
def test_temporal_mode_moments_within_their_error(method):
    """The relative coefficients of ensemble_sampling's conventions within 4.5 SE (n = 4000): degenerate BSV E c = 0,
    E c^2 = E|c|^2 = 1; thermal and one arm of a twin beam E c^2 = 0, E|c|^2 = 1; amplitude-squeezed light
    E c = 1, E c^2 = 1 + s_a^2 - s_p^2, E|c|^2 = 1 + s_a^2 + s_p^2 with s_a = e^-r/(2 sqrt nbar), s_p = e^r/(2 sqrt nbar);
    the coherent driver c = 1 (no variance: to 1e-12)."""
    sa, sp = np.exp(-0.5) / (2 * np.sqrt(100.0)), np.exp(0.5) / (2 * np.sqrt(100.0))
    cases = [(BSVDriver(1), 0.0, 1.0, 1.0), (ThermalDriver(), 0.0, 0.0, 1.0), (BSVDriver(1, statistics="twin_beam"), 0.0, 0.0, 1.0),
             (AmplitudeSqueezedDriver(r=0.5, nbar=100.0), 1.0, 1 + sa**2 - sp**2, 1 + sa**2 + sp**2), (CoherentDriver(), 1.0, 1.0, 1.0)]
    for i, (drv, m1, m2, m11) in enumerate(cases):
        s = sample_drive(drv, "temporal-mode", 4000, method=method, rng=50 + i)
        for vals, exact in ((s.points[:, 0], m1), (s.points[:, 0] ** 2, m2), (s.intensities, m11)):
            e = estimate(s, vals)
            assert abs(e.value - exact) <= Z * e.standard_error + 1e-12, (drv.name, method, exact)


def test_temporal_mode_energies_follow_the_gamma_law():
    """The relative pulse energies follow Gamma(M/2, 2/M) for M degenerate BSV modes (ensemble_sampling's k = M/2), and
    Gamma(M, 1/M) for one arm of a twin beam and for thermal light (M = 1).  Plain draws (n = 4000): the Kolmogorov
    statistic sqrt(n) D_n stays below 1.95 (the 0.1 % critical value).  Strata (n = 400): the weighted empirical CDF
    obeys the deterministic bound |F_hat(x) - F(x)| <= max_h W_h (+ 1e-12) at every x."""
    laws = [(BSVDriver(1), 0.5, 2.0), (BSVDriver(2), 1.0, 1.0), (BSVDriver(5), 2.5, 0.4),
            (BSVDriver(3, statistics="twin_beam"), 3.0, 1 / 3), (ThermalDriver(), 1.0, 1.0)]
    for i, (drv, a, th) in enumerate(laws):
        X = sample_drive(drv, "temporal-mode", 4000, rng=200 + i).intensities
        assert np.sqrt(X.size) * stats.kstest(X, "gamma", args=(a, 0, th)).statistic < 1.95, drv
        for method in ("stratified", "log-strata"):
            s = sample_drive(drv, "temporal-mode", 400, method=method, rng=300 + i)
            o = np.argsort(s.intensities)
            F = stats.gamma.cdf(s.intensities[o], a, scale=th)
            c = np.cumsum(s.weights[o])
            D = max(np.abs(c - F).max(), np.abs(c - s.weights[o] - F).max())
            assert D <= s.meta["stratum_probabilities"].max() + 1e-12, (drv, method, D)


def _segment_moment(k, lo, hi, a, th):
    """int_lo^hi I^k Gamma(a, th)(I) dI, from the regularized incomplete Gamma functions (upper ones in the tail)."""
    c = np.exp(k * np.log(th) + gammaln(a + k) - gammaln(a))
    lo_, hi_ = np.asarray(lo) / th, np.asarray(hi) / th
    return c * np.where(lo_ > a + k, gammaincc(a + k, lo_) - gammaincc(a + k, hi_), gammainc(a + k, hi_) - gammainc(a + k, lo_))


def _strata_variance(edges, sizes, p, a, th):
    """The exact variance of the stratified estimate of <I^p>: sum_h W_h^2 Var(I^p | h) / n_h, and the per-stratum
    terms."""
    W = _segment_moment(0, edges[:-1], edges[1:], a, th)
    m1 = _segment_moment(p, edges[:-1], edges[1:], a, th)
    m2 = _segment_moment(2 * p, edges[:-1], edges[1:], a, th)
    Wp = np.maximum(W, 1e-300)
    terms = W**2 * np.maximum(m2 / Wp - (m1 / Wp) ** 2, 0.0) / sizes
    return float(terms.sum()), terms


def test_log_strata_on_the_k_half_law():
    """Single-mode BSV (k = 1/2, X = c^2 ~ Gamma(1/2, 2), mean 1), n = 400 (200 log-strata of two points), R = 300
    seeded replicas, <X^p> for p = 1, 2, 4, 6.  The closed form of the design's variance V_log (incomplete Gamma
    functions over its strata) and of plain Monte Carlo V_plain = Var(X^p)/n are the references:
    (a) unbiased: |mean - E X^p| <= 4 sd/sqrt(R);
    (b) the replicas' variance equals V_log within 35 % (a sample variance of 300 near-Gaussian replicas has a relative
        error of sqrt(2/299) = 8 %);
    (c) the analytic standard error is unbiased: <SE^2> = V_log within 15 % (asserting first that at least ten strata
        carry the variance, H_eff >= 10, so the average of 300 SE^2 fluctuates by at most 4 sqrt(2/(10 R)) = 10 %);
    (d) the variance reduction V_plain/V_log exceeds 100 for every p; plain replicas of <X> have the variance V_plain
        within 35 %."""
    a, th, n, R = 0.5, 2.0, 400, 300
    ps = np.array([1.0, 2.0, 4.0, 6.0])
    exact = np.exp(ps * np.log(th) + gammaln(a + ps) - gammaln(a))
    est, se2, plain = [], [], []
    for r in range(R):
        s = sample_drive(BSVDriver(1), "temporal-mode", n, method="log-strata", rng=r)
        e = estimate(s, s.intensities[:, None] ** ps[None, :])
        est.append(e.value)
        se2.append(e.standard_error**2)
        sp = sample_drive(BSVDriver(1), "temporal-mode", n, rng=10_000 + r)
        plain.append(sp.weights @ sp.intensities)
    est, se2 = np.array(est), np.array(se2)
    edges = s.meta["strata_edges"]
    sizes = np.bincount(s.strata)
    assert s.meta["n_strata"] == 200 and np.all(sizes == 2)
    for i, p in enumerate(ps):
        v_log, terms = _strata_variance(edges, sizes, p, a, th)
        v_plain = (np.exp(2 * p * np.log(th) + gammaln(a + 2 * p) - gammaln(a)) - exact[i] ** 2) / n
        assert terms.sum() ** 2 / np.sum(terms**2) >= 10
        assert abs(est[:, i].mean() - exact[i]) <= 4 * est[:, i].std(ddof=1) / np.sqrt(R)
        assert abs(est[:, i].var(ddof=1) / v_log - 1) < 0.35, (p, est[:, i].var(ddof=1), v_log)
        assert abs(se2[:, i].mean() / v_log - 1) < 0.15, (p, se2[:, i].mean(), v_log)
        assert v_plain / v_log > 100, (p, v_plain / v_log)
    assert abs(np.var(plain, ddof=1) / (2.0 / n) - 1) < 0.35


def test_tail_dominated_moment_needs_log_strata():
    """<a^dag^4 a^4> of squeezed vacuum (nbar = 3, exact from GaussianState.normal_moment) from Wigner draws, n = 2000,
    R = 100 seeded runs.  Log-strata: unbiased (|mean - exact| <= 4 sd/sqrt(R)) and the interval of two standard errors
    covers the exact value in at least 87 % of the runs (nominal 95.4 %; the binomial SD at R = 100 is 2.1 %, so 87 % is
    4 SD below).  Strata of equal probability: the documented failure, coverage below 87 % (their last stratum, of
    probability 1/H, holds 21 % of the moment with two points: P(chi^2_9 > isf_chi^2_1(1/H)))."""
    exact = SV.normal_moment(4, 4).real
    R = 100
    cover, est = {}, []
    for method in ("log-strata", "stratified"):
        hits = 0
        for r in range(R):
            e = normal_order_moment(sample_drive(SV, "wigner", 2000, method=method, rng=500 + r), 4, 4)
            hits += abs(e.value.real - exact) <= 2 * e.standard_error
            if method == "log-strata":
                est.append(e.value.real)
        cover[method] = hits / R
    assert abs(np.mean(est) - exact) <= 4 * np.std(est, ddof=1) / np.sqrt(R)
    assert cover["log-strata"] >= 0.87 and cover["stratified"] < 0.87, cover


def test_control_variate_reduces_the_variance():
    """Single-mode BSV, plain draws (n = 200, R = 400 replicas).  The relative energy X = c^2 with the control |c|
    (exact mean sqrt(2/pi)): rho^2 = (2/pi) / (2 (1 - 2/pi)) = 1/(pi - 2), so the variance falls to
    1 - rho^2 = 0.1240; the ratio of the replicas' variances equals it within 40 % (each sample variance is good to
    about 7 %), the controlled estimate is unbiased (4 sd/sqrt(R)) and its analytic SE^2 averages to its variance within
    35 %.  A control that does not correlate (c against X: E c^3 = 0) leaves the variance within 20 %."""
    n, R = 200, 400
    f_plain, f_cv, se2, c_plain, c_cv = [], [], [], [], []
    for r in range(R):
        s = sample_drive(BSVDriver(1), "temporal-mode", n, rng=r)
        c = s.points[:, 0].real
        e = estimate(s, c**2, control=(np.abs(c), np.sqrt(2 / np.pi)))
        f_plain.append(estimate(s, c**2).value)
        f_cv.append(e.value)
        se2.append(e.standard_error**2)
        c_plain.append(estimate(s, c).value)
        c_cv.append(estimate(s, c, control=(c**2, 1.0)).value)
    target = 1 - 1 / (np.pi - 2)
    ratio = np.var(f_cv, ddof=1) / np.var(f_plain, ddof=1)
    assert abs(ratio / target - 1) < 0.4, ratio
    assert abs(np.mean(f_cv) - 1) <= 4 * np.std(f_cv, ddof=1) / np.sqrt(R)
    assert abs(np.mean(se2) / np.var(f_cv, ddof=1) - 1) < 0.35
    assert abs(np.var(c_cv, ddof=1) / np.var(c_plain, ddof=1) - 1) < 0.2
    assert e.meta["control"]["variance_reduction"] < 0.5


def test_bootstrap_agrees_with_the_analytic_error():
    """The bootstrap standard error (n_boot = 2000) equals the analytic one within 8 %: for independent draws (plain,
    importance) both estimate the delta-method variance, for strata (stratified, log-strata) the Rao-Wu replicas
    (n_h - 1 of n_h points) have the analytic variance as their exact expectation; the Monte Carlo error of a standard
    deviation from 2000 replicas is about 2 %.  One point per stratum has no error (NaN).  Exact identity (1e-12): with
    an odd n (one stratum of three points) the analytic error is sum_h n_h/(n_h - 1) sum_{i in h} w_i^2 (f_i - fbar_h)^2
    written out stratum by stratum."""
    s = sample_drive(BSVDriver(1), "temporal-mode", 401, method="log-strata", rng=12)
    f = s.intensities**2
    var = 0.0
    for h in np.unique(s.strata):
        i = s.strata == h
        fh = s.weights[i] @ f[i] / s.weights[i].sum()
        var += i.sum() / (i.sum() - 1) * np.sum(s.weights[i] ** 2 * (f[i] - fh) ** 2)
    assert sorted(set(np.bincount(s.strata))) == [2, 3]
    assert abs(estimate(s, f).standard_error / np.sqrt(var) - 1) < 1e-12
    for i, method in enumerate(SAMPLED):
        s = sample_drive(SV, "husimi", 400, method=method, rng=70 + i)
        f = np.abs(s.points[:, 0]) ** 2
        an = estimate(s, f)
        bs = estimate(s, f, n_boot=2000, rng=1)
        assert an.error_method == "analytic" and bs.error_method == "bootstrap"
        assert abs(bs.standard_error / an.standard_error - 1) < 0.08, (method, bs.standard_error, an.standard_error)
    one = sample_drive(TH, "wigner", 100, method="stratified", per_stratum=1, rng=0)
    assert np.isnan(estimate(one, one.intensities).standard_error)


def test_heavy_tail_driver_log_strata():
    """The heavy-tailed driver (beta = 3.5: finite mean and variance) as the tabulated law its sampler inverts (a
    piecewise-linear CDF on the amplitude grid, so a piecewise-constant density): every design gives the exact
    <c^2> = sum_j dF_j (E_j^2 + E_j E_j+1 + E_j+1^2)/3 within 4.5 SE (n = 4000), and log-strata (uniform in the logarithm
    of the amplitude across the range) have an analytic error below that of plain draws."""
    drv = HeavyTailDriver(exponent=3.5)
    E, P = drv.amplitude_distribution(1.0)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(E))])
    dF = np.diff(cdf / cdf[-1])
    exact = float(np.sum(dF * (E[:-1] ** 2 + E[:-1] * E[1:] + E[1:] ** 2) / 3))
    se = {}
    for i, method in enumerate(("plain", "stratified", "log-strata")):
        s = sample_drive(drv, "temporal-mode", 4000, method=method, rng=90 + i)
        e = estimate(s, s.intensities)
        assert abs(e.value - exact) <= Z * e.standard_error, (method, e.value, exact)
        se[method] = e.standard_error
    assert se["log-strata"] < se["plain"]


def test_mixtures_of_coherent_and_thermal_states():
    """A mixture (ensembles.Ensemble of states) is the weighted mixture of the members' representations.  Quadrature,
    to round-off (1e-12): the P function of 0.3 |alpha_1><alpha_1| + 0.7 rho_th(alpha_2, nbar = 0.8) gives
    <a^dag a> = sum_j w_j (|alpha_j|^2 + nbar_j) and <a> = sum_j w_j alpha_j; W and Q add 1/2 and 1 to <|alpha|^2> and
    give the same <a^dag a>; positive-P pairs give it too.  Plain P draws: within 4.5 SE (n = 4000)."""
    a1, a2, nb = 1.0 + 0.5j, -0.4 + 1.1j, 0.8
    mix = Ensemble(np.array([0.3, 0.7]), (coherent(a1), GaussianState([a2], [[nb]], [[0.0]])), "state")
    n_exact = 0.3 * abs(a1) ** 2 + 0.7 * (abs(a2) ** 2 + nb)
    mean = 0.3 * a1 + 0.7 * a2
    for rep in ("P", "wigner", "husimi", "positive-p"):
        s = sample_drive(mix, rep, 6, method="quadrature")
        assert abs(normal_order_moment(s, 1, 1).value - n_exact) < 1e-12 and abs(s.weights @ s.points[:, 0] - mean) < 1e-12
        if rep != "positive-p":
            assert abs(s.weights @ np.abs(s.points[:, 0]) ** 2 - n_exact - SIGMA[rep]) < 1e-12
    s = sample_drive(mix, "P", 4000, rng=8)
    e = normal_order_moment(s, 1, 1)
    assert abs(e.value - n_exact) <= Z * e.standard_error


def test_waveforms_are_the_library_waveforms():
    """Exact identity (1e-12 of the peak field): temporal-mode waveforms are those of ensemble_sampling.sample_waveforms
    for the same draws (stratified=False, same seed); phase-space draws of a driver give FieldMap.field_fn, and
    positive-P pairs FieldMap.complex_field_fn."""
    omega, E0, cyc = 0.057, 0.05, 8.0
    t = np.linspace(0.0, cyc * 2 * np.pi / omega, 801)
    s = sample_drive(BSVDriver(3), "temporal-mode", 5, rng=9, mean_E0=E0, omega=omega, n_cycles=cyc)
    ref = np.array([fn(t) for fn in sample_waveforms(BSVDriver(3), 5, E0, omega, cyc * 2 * np.pi / omega,
                                                     np.random.default_rng(9), stratified=False)])
    wf = s.waveforms(t)
    scale = np.abs(ref).max()
    assert np.abs(wf - ref).max() < 1e-12 * scale
    assert np.abs(np.array([fn(t) for fn in s.field_fns()]) - ref).max() < 1e-12 * scale
    for rep in ("wigner", "positive-p"):
        s = sample_drive(CoherentDriver(), rep, 3, rng=2, mean_E0=E0, omega=omega, nbar=1e6, gauge="canonical")
        fm = s.meta["field_map"]
        ref = np.array([fm.field_fn(a)(t) if rep == "wigner" else fm.complex_field_fn(a, b)(t)
                        for a, b in zip(s.points, s.points.conj() if rep == "wigner" else s.conjugate)])
        assert np.abs(s.waveforms(t) - ref).max() < 1e-12 * np.abs(ref).max()


def test_normal_order_values_and_refusals():
    """The per-draw normally ordered values of W and Q are the corrected monomials (|alpha|^2 - sigma for p = q = 1,
    exactly); the samplers refuse what has no representation: the P function of squeezed light, temporal modes of a
    Gaussian state, importance sampling without a Gamma law, kappa <= 1, an unknown representation or method, and a
    complex control."""
    s = sample_drive(TH, "husimi", 50, rng=0)
    assert np.abs(normal_order_values(s, 1, 1) - (np.abs(s.points[:, 0]) ** 2 - 1.0)).max() < 1e-12
    with pytest.raises(ValueError):
        sample_drive(SV, "P", 10)
    with pytest.raises(TypeError):
        sample_drive(SV, "temporal-mode", 10)
    with pytest.raises(ValueError):
        sample_drive(HeavyTailDriver(exponent=3.5), "temporal-mode", 10, method="importance")
    with pytest.raises(ValueError):
        sample_drive(TH, "wigner", 10, method="importance", kappa=1.0)
    with pytest.raises(ValueError):
        sample_drive(TH, "glauber", 10)
    with pytest.raises(ValueError):
        sample_drive(TH, "wigner", 10, method="sobol")
    with pytest.raises(ValueError):
        estimate(s, s.intensities, control=(s.points[:, 0], 0.0))
    assert set(METHODS) == {"plain", "stratified", "log-strata", "importance", "quadrature"}


def test_pump_probe_waveforms_follow_the_base():
    """Regression: PumpProbeDriver.sample_waveforms draws the statistics of its base. A coherent base gives the relative
    energy 1 on every shot (the inherited sampler read the driver as degenerate BSV: 0.016-0.41 for these draws); a
    thermal base gives the thermal driver's own coefficients bit for bit, which are also the plain temporal-mode draws
    of drivers.sampling."""
    T = 8 * 2 * np.pi / 0.057
    fns = PumpProbeDriver(base=CoherentDriver()).sample_waveforms(5, 0.05, 0.057, T, rng=np.random.default_rng(0),
                                                                 stratified=False)
    assert [f.relative_energy for f in fns] == [1.0] * 5
    drv = PumpProbeDriver(ratio=0.3, base=ThermalDriver())
    a = drv.sample_waveforms(40, 0.05, 0.057, T, rng=np.random.default_rng(3), stratified=False)
    b = ThermalDriver().sample_waveforms(40, 0.05, 0.057, T, rng=np.random.default_rng(3), stratified=False)
    assert all(np.array_equal(x.coefficients, y.coefficients) for x, y in zip(a, b))
    s = sample_drive(drv, "temporal-mode", 40, rng=np.random.default_rng(3))
    assert np.array_equal(s.points, np.array([f.coefficients for f in a]))


def test_positive_p_quadrature_of_a_rank_zero_factor():
    """Regression: a coherent state has no positive-P noise in the minimal gauge (a factor without columns), and its
    quadrature is the one node (mu, mu^*) of weight one (it raised before); the quadrature of the positive-P route
    (qhhg.routes) then gives <a^dag a> = |mu|^2 within 1e-14 with a valid verdict."""
    from ultrafastq.qhhg.routes import run_route
    st = coherent(1.2 + 0.5j)
    a, b, w, xi = st.positive_p_quadrature(6, "minimal")
    assert a.shape == (1, 1) and a[0, 0] == st.mu[0] and b[0, 0] == np.conj(st.mu[0])
    assert w.tolist() == [1.0] and xi.shape == (1, 0)

    def F(alpha, beta):
        return (np.asarray(beta) * np.asarray(alpha)).reshape(np.shape(alpha)[0], -1)
    F.capabilities = frozenset({"complex_field"})
    r = run_route("positive-p", F, st, method="quadrature", n_per_dim=6)
    assert abs(r.value[0] - abs(st.mu[0]) ** 2) < 1e-14 and r.validity.verdict == "valid"


def test_fractional_mode_number_at_every_level():
    """"""
    from ultrafastq.ensembles.estimators import sample_waveform_coefficients
    d = BSVDriver(n_modes=1.5)
    E, P = d.amplitude_distribution(1.0)
    intensity = E**2
    assert abs(np.trapezoid(intensity**2 * P, E) / np.trapezoid(intensity * P, E) ** 2 - (1 + 2 / 1.5)) < 2e-3
    a = d.sample_amplitudes(200000, 1.0, rng=np.random.default_rng(1))
    X = np.abs(a) ** 2
    assert abs(X.mean() - 1) < 1e-3 and abs(np.mean(X**2) / X.mean() ** 2 - (1 + 2 / 1.5)) < 5e-3
    assert np.allclose(np.abs(np.sin(np.angle(a))), 0.0, atol=1e-12)               # degenerate: a sign, no phase
    t = BSVDriver(n_modes=1.5, statistics="twin_beam").sample_amplitudes(200000, 1.0, rng=np.random.default_rng(1), stratified=False)
    Xt = np.abs(t) ** 2
    assert abs(np.mean(Xt**2) / Xt.mean() ** 2 - (1 + 1 / 1.5)) < 0.02
    with pytest.raises(ValueError):
        d.sample_waveforms(4, 1.0, 0.057, 800.0)
    with pytest.raises(ValueError):
        sample_drive(d, "wigner", 10, mean_E0=0.05, omega=0.057)
    with pytest.raises(ValueError):
        d.phase_space(0.05, 0.057, mode_weights=[0.9, 0.1])                         # participation number 1.22
    st = BSVDriver(n_modes=1 / (0.8**2 + 0.2**2)).phase_space(0.05, 0.057, mode_weights=[0.8, 0.2])
    assert st.n_modes == 2 and abs(st.meta["participation_number"] - 1 / 0.68) < 1e-12
    with pytest.raises(ValueError):
        sample_waveform_coefficients(10, 1.5)
    assert sample_waveform_coefficients(10, 2.0, rng=np.random.default_rng(0))[0].shape == (10, 2)


def test_gaussian_state_follows_the_statistics():
    """"""
    for statistics, g2_expected in (("twin_beam", 2.0), ("degenerate", 3.0 + 1.0 / 50.0)):
        drv = BSVDriver(1, statistics=statistics)
        st = drv.gaussian_state(np.sqrt(50.0))
        n = st.mean_photon_number
        var = 0.5 * np.trace(st.cov @ st.cov) - 0.25                               # zero-mean single-mode Gaussian state
        p = drv.photon_distribution(50.0, 4000)
        k = np.arange(p.size)
        g2_law = np.sum(k * (k - 1) * p) / np.sum(k * p) ** 2
        assert np.isclose(n, 50.0) and np.isclose(1 + (var - n) / n**2, g2_expected) and np.isclose(g2_law, g2_expected, rtol=1e-3)
    assert np.allclose(BSVDriver(1, statistics="twin_beam").gaussian_state(np.sqrt(50.0)).cov, 50.5 * np.eye(2))
