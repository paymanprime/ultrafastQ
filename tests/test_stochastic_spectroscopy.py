"""

Every tolerance is stated in the test's docstring from the arithmetic or the statistics of the check."""
import numpy as np
import pytest
from scipy.optimize import curve_fit

from ultrafastq.atto_interferometry.transient_absorption import HeliumModel, dressed_kernel, squeezed_vacuum_amplitudes
from ultrafastq.expdata.covariance_mapping import partial_covariance_map
from ultrafastq.expdata.stochastic_spectroscopy import (
    ata_ghost,
    difference_operator,
    ghost_absorption,
    l_curve,
    response_matrix,
    sase_modes,
    stochastic_transfer,
    synthetic_sase,
    tikhonov,
)

EPS = np.finfo(float).eps
OM = np.linspace(-5.0, 5.0, 81)                                   # incident grid (arbitrary units, spacing 0.125)
SBAR = np.exp(-4 * np.log(2) * OM**2 / 6.0**2)                    # mean spectrum, FWHM 6
W = 0.125 * np.r_[0.5, np.ones(79), 0.5]                          # trapezoid weights of OM


def _lorentz(x, a, x0, f, c):
    return c + a / (1 + (2 * (x - x0) / f) ** 2)


def _transmission(f0):
    """exp(-OD) of a line of FWHM f0 and peak OD 1 at 0.3 on an OD baseline of 0.1."""
    return np.exp(-_lorentz(OM, 1.0, 0.3, f0, 0.1))


def _fit_width(x, od, f0, half):
    sel = np.abs(x - 0.3) < half
    p, _ = curve_fit(_lorentz, x[sel], od[sel], p0=[1.0, 0.3, f0, 0.1])
    return abs(p[2])


def _conditioned(m, n, cond, rng):
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (U * np.geomspace(1.0, 1.0 / cond, n)) @ V.T


def test_tikhonov_matches_its_closed_form():
    """x = (A^T A + lam^2 L^T L)^{-1} A^T b for the identity, first and second differences and a square operator; the
    stacked solver and the standard-form scan of l_curve agree with it.  cond(A) = 100 and lam <= 1 keep the normal
    matrix's condition number below 2e5, so the closed form itself carries at most 2e5 eps = 4e-11: tolerance 1e-9."""
    rng = np.random.default_rng(11)
    A = _conditioned(60, 20, 100.0, rng)
    b = rng.standard_normal(60)
    square = np.eye(20) + 0.3 * rng.standard_normal((20, 20)) / np.sqrt(20)
    for L, Lm in ((None, np.eye(20)), ("first", difference_operator(20, 1)), ("second", difference_operator(20, 2)),
                  (square, square)):
        for lam in (1e-3, 0.1, 1.0):
            xc = np.linalg.solve(A.T @ A + lam**2 * Lm.T @ Lm, A.T @ b)
            x = tikhonov(A, b, lam, L)
            xs = l_curve(A, b, [lam], L)["solutions"][0]
            assert np.linalg.norm(x - xc) / np.linalg.norm(xc) < 1e-9
            assert np.linalg.norm(xs - xc) / np.linalg.norm(xc) < 1e-9
    assert np.allclose(tikhonov(A, b, 0.0), np.linalg.lstsq(A, b, rcond=None)[0], rtol=0, atol=1e-12)


def test_l_curve_curvature_against_finite_differences():
    """The closed-form curvature (first derivatives only, with rho' = -lam^2 eta') equals the curvature of the curve
    (log ||A x - b||, log ||L x||) by central differences in log lam (step h = 1e-3: truncation ~ h^2 = 1e-6 times
    O(10) derivatives, round-off eps / h^2 ~ 2e-10): tolerance 1e-4 of max |kappa|, on an ill-posed problem
    (singular values 1 to 1e-6, smooth solution, noise 1e-4)."""
    rng = np.random.default_rng(2)
    U, _ = np.linalg.qr(rng.standard_normal((80, 40)))
    V, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    s = np.logspace(0, -6, 40)
    A = (U * s) @ V.T
    b = A @ (V @ (np.sqrt(s) * rng.standard_normal(40))) + 1e-4 * rng.standard_normal(80)
    h = 1e-3
    for L in (None, "first", "second"):
        lc = l_curve(A, b, None, L)
        assert lc["corner_found"]
        i = np.arange(10, 90, 8)
        u = np.log(lc["lams"][i])
        curves = [l_curve(A, b, np.exp(u + d), L) for d in (-h, 0.0, h)]
        x = [np.log(c["residual_norm"]) for c in curves]
        y = [np.log(c["solution_norm"]) for c in curves]
        x1, y1 = (x[2] - x[0]) / (2 * h), (y[2] - y[0]) / (2 * h)
        x2, y2 = (x[2] - 2 * x[1] + x[0]) / h**2, (y[2] - 2 * y[1] + y[0]) / h**2
        kfd = (x1 * y2 - x2 * y1) / (x1**2 + y1**2) ** 1.5
        assert np.max(np.abs(kfd - lc["curvature"][i])) < 1e-4 * np.max(np.abs(lc["curvature"]))


def test_noise_free_full_rank_data_recover_the_response_to_round_off():
    """Consistent data and a full-rank design: the unregularized inversion returns the true response with the forward
    error of a backward-stable least-squares solve, below 100 cond eps (QR reductions) and 100 cond^2 eps (the Gram
    route of the transfer, which squares the condition number)."""
    T = _transmission(0.4)
    S = synthetic_sase(400, OM, SBAR, 40.0, rng=1)
    r = ghost_absorption(S, S @ (W * T), omega=OM, lam=0.0, n_boot=0)
    assert r["rank"] == OM.size
    assert np.max(np.abs(r["response"] - T)) / T.max() < 100 * r["condition"] * EPS
    K = response_matrix(OM, np.arange(-4.5, 4.51, 0.5), 1.0)
    Y = S @ (K * T[None, :]).T
    for method, power in (("qr", 1), ("gram", 2)):
        rt = stochastic_transfer(S, Y, K, lam=0.0, n_boot=0, method=method)
        assert np.max(np.abs(rt["response"] - T)) / T.max() < 100 * rt["condition"] ** power * EPS


def test_l_curve_lambda_is_within_a_factor_10_of_the_optimal():
    """SASE ghost data with 2 % bucket noise (1500 shots, spikes of FWHM 0.39 on a band of FWHM 6, two lines): for every
    seed the L-curve corner lies within one decade of the lam that minimizes the true error ||x_lam - T|| on the same
    scan (the corner balances the regularization and perturbation errors under the discrete Picard condition; Hansen
    1992, Hansen and O'Leary 1993), and that optimum lies inside the scan."""
    T = np.exp(-(0.1 + _lorentz(OM, 1.0, 0.5, 0.8, 0.0) + _lorentz(OM, 0.5, -2.0, 1.2, 0.0)))
    for seed in range(5):
        S = synthetic_sase(1500, OM, SBAR, 10.0, rng=seed)
        y0 = S @ (W * T)
        y = y0 + 0.02 * y0.mean() * np.random.default_rng(100 + seed).standard_normal(y0.size)
        r = ghost_absorption(S, y, omega=OM, n_boot=0)
        lc = r["l_curve"]
        err = np.linalg.norm(lc["solutions"] - T[None], axis=1)
        k = int(np.argmin(err))
        assert lc["corner_found"] and 0 < k < lc["lams"].size - 1
        assert abs(np.log10(r["lam"] / lc["lams"][k])) <= 1.0


def test_narrow_line_width_converges_with_the_number_of_shots():
    """A line of FWHM 0.6 (ten bands of the incident grid, six times the spike width 0.098 of 40-unit pulses) on a band
    of FWHM 6, 2 % bucket noise, L-curve regularization: the rms relative error of the fitted width (Lorentzian fit to
    the reconstructed absorbance, eight seeds) falls at every quadrupling of the shots and by at least 2 from 250 to
    4000 shots (statistical convergence predicts N^-1/2, a factor 4; the factor 2 allows for the scatter of an rms over
    eight seeds)."""
    T = _transmission(0.6)
    rms = []
    for N in (250, 1000, 4000):
        rel = []
        for seed in range(8):
            S = synthetic_sase(N, OM, SBAR, 40.0, rng=seed)
            y0 = S @ (W * T)
            y = y0 + 0.02 * y0.mean() * np.random.default_rng(1000 + seed).standard_normal(N)
            r = ghost_absorption(S, y, omega=OM, n_boot=0)
            rel.append(_fit_width(OM, r["absorbance"], 0.6, 1.8) / 0.6 - 1)
        rms.append(float(np.sqrt(np.mean(np.square(rel)))))
    assert rms[0] > rms[1] > rms[2]
    assert rms[0] / rms[2] >= 2.0


def test_partial_covariance_removes_a_common_mode_background_exactly():
    """Shots with a common-mode intensity I_i (log-normal, 30 %) and a bucket with a background proportional to it,
    y = A T + 0.7 <A T> I_i / <I> (Driver et al. 2020, Eq. 2): projecting I and a constant out of the shots returns T to
    round-off (100 cond eps), ignoring I gives an error above 0.1, and the result is the solution of the partial
    covariance maps of covariance_mapping (normal equations: 100 cond^2 eps)."""
    T = _transmission(0.6)
    S0 = synthetic_sase(600, OM, SBAR, 40.0, rng=5)
    inten = np.random.default_rng(6).lognormal(0.0, 0.3, 600)
    S = S0 * inten[:, None]
    y = S @ (W * T) + 0.7 * (S @ (W * T)).mean() * inten / inten.mean()
    r = ghost_absorption(S, y, omega=OM, lam=0.0, nuisance=inten, intercept=True, n_boot=0)
    assert np.max(np.abs(r["response"] - T)) / T.max() < 100 * r["condition"] * EPS
    biased = ghost_absorption(S, y, omega=OM, lam=0.0, intercept=True, n_boot=0)
    assert np.max(np.abs(biased["response"] - T)) > 0.1
    pc = partial_covariance_map(np.column_stack([S * W[None, :], y]), inten)
    xp = np.linalg.solve(pc[:-1, :-1], pc[:-1, -1])
    assert np.max(np.abs(xp - r["response"])) / T.max() < 100 * r["condition"] ** 2 * EPS


def test_bootstrap_error_agrees_with_least_squares_propagation():
    """Least squares (lam = 0) of 2000 shots on 31 channels with homoscedastic bucket noise (5 %): the bootstrap
    standard deviation (100 replicas) against sigma_hat sqrt(diag (A^T A)^-1).  A standard deviation from B = 100
    replicas has a relative standard error 1/sqrt(2 (B - 1)) = 7 %, the design's own sampling adds O(n/N) = 2 %: the
    median ratio over the channels lies within 10 % of one and every channel within 30 % (4 standard errors)."""
    om = np.linspace(-3.0, 3.0, 31)
    w = 0.2 * np.r_[0.5, np.ones(29), 0.5]
    T = np.exp(-(0.2 + 0.5 * np.exp(-om**2)))
    S = synthetic_sase(2000, om, np.exp(-4 * np.log(2) * om**2 / 8.0**2), 60.0, rng=7)
    y0 = S @ (w * T)
    y = y0 + 0.05 * y0.mean() * np.random.default_rng(8).standard_normal(y0.size)
    r = ghost_absorption(S, y, omega=om, lam=0.0, n_boot=100, rng=9)
    A = S * w[None, :]
    res = y - A @ r["response"]
    analytic = np.sqrt(res @ res / (y.size - om.size) * np.diag(np.linalg.inv(A.T @ A)))
    ratio = r["error"] / analytic
    assert abs(np.median(ratio) - 1) < 0.1
    assert np.all(np.abs(ratio - 1) < 0.3)


def test_synthetic_sase_has_thermal_statistics():
    """20000 shots on 61 channels, pulses of 20 units: the mean of every channel is Sbar within 5 sigma (the exponential
    distribution's standard deviation equals its mean: 5 / sqrt(N)); g2 = <I^2>/<I>^2 = 2 in every channel within
    5 sigma (delta method: sigma(g2) = 2 / sqrt(N)); the relative variance of the shot energy is 1/M of sase_modes
    within 5 sigma of a sample variance (relative standard error at most sqrt(8 / N) for a sum of exponentials).
    For a Gaussian band of rms sigma (sampled finely and widely enough that the sums are the integrals within 1e-8)
    sase_modes gives the closed forms tau_c = sqrt(pi) / sigma (Saldin et al. 2010) and
    M = sqrt(1 + sigma^2 T^2 / (2 ln 2)) (the average of the intensity correlation over the band) within 1e-6."""
    om = np.linspace(-4.0, 4.0, 61)
    sb = np.exp(-4 * np.log(2) * om**2 / 5.0**2)
    N = 20000
    S = synthetic_sase(N, om, sb, 20.0, rng=3)
    assert np.max(np.abs(S.mean(axis=0) / sb - 1)) < 5 / np.sqrt(N)
    g2 = (S**2).mean(axis=0) / S.mean(axis=0) ** 2
    assert np.max(np.abs(g2 - 2)) < 10 / np.sqrt(N)
    w = (om[1] - om[0]) * np.r_[0.5, np.ones(59), 0.5]
    E = S @ w
    m = sase_modes(om, sb, 20.0)
    assert abs(E.var(ddof=1) / E.mean() ** 2 * m["modes"] - 1) < 5 * np.sqrt(8 / N)
    wide = np.linspace(-12.0, 12.0, 481)
    sig = 5.0 / (2 * np.sqrt(2 * np.log(2)))
    mw = sase_modes(wide, np.exp(-0.5 * (wide / sig) ** 2), 20.0)
    assert abs(mw["coherence_time"] * sig / np.sqrt(np.pi) - 1) < 1e-6
    assert abs(mw["modes"] / np.sqrt(1 + sig**2 * 20.0**2 / (2 * np.log(2))) - 1) < 1e-6


def test_transfer_resolves_a_line_below_the_second_spectrometers_resolution():
    """A line of FWHM 0.4 seen by a second spectrometer of resolution 1.0 (Gaussian, channels every 0.5): the directly
    measured low-resolution line is broader than twice the true width (a Voigt profile of FWHM about 1.23), while the
    stochastic transfer (1500 shots, 1 % noise per channel, L-curve) returns the width within 10 %."""
    T = _transmission(0.4)
    centers = np.arange(-4.5, 4.51, 0.5)
    K = response_matrix(OM, centers, 1.0)
    S = synthetic_sase(1500, OM, SBAR, 40.0, rng=2)
    Y0 = S @ (K * T[None, :]).T
    Y = Y0 + 0.01 * Y0.mean() * np.random.default_rng(3).standard_normal(Y0.shape)
    r = stochastic_transfer(S, Y, K, n_boot=0)
    assert abs(_fit_width(OM, r["absorbance"], 0.4, 1.5) / 0.4 - 1) < 0.1
    low = -np.log(r["low_resolution"])
    sel = np.abs(centers - 0.3) < 2.5
    p, _ = curve_fit(_lorentz, centers[sel], low[sel], p0=[0.5, 0.3, 1.0, 0.1])
    assert abs(p[2]) > 2 * 0.4


# ------------------------------------------------------------------------------------------- ghost transient absorption
AU_EV = 27.211386245988
AU_FS = 0.02418884326585747
W_IR = 1239.84193 / 800 / AU_EV
M_SUB = 12


@pytest.fixture(scope="module")
def helium_ghost():
    """Helium (n <= 5, l <= 2, linewidth 0.05 eV) driven by a multimode BSV harmonic: 12 sub-teeth of a 10 fs XUV around
    H14.5 of 800 nm (spaced by 0.6 of their width) with independent squeezed-vacuum amplitudes; the IR (2e12 W/cm^2,
    10 fs) at -2000 a.u. (it has passed before the XUV: the model does not dress the ground state) and at 0."""
    he = HeliumModel.build(n_max=5, l_max=2, linewidth_ev=0.05)
    c = 14.5 * W_IR
    xuv = 10.0 / AU_FS
    teeth = c + (np.arange(M_SUB) - (M_SUB - 1) / 2) * 0.6 * 4 * np.log(2) / xuv
    om = np.linspace(c - 0.8 / AU_EV, c + 0.8 / AU_EV, 81)
    K = dressed_kernel(he, teeth, [-2000.0, 0.0], om, omega_ir=W_IR, ir_intensity=2e12, xuv_fwhm=xuv,
                       ir_fwhm=10.0 / AU_FS, dt=1.0)
    a = squeezed_vacuum_amplitudes(2000, n_modes=M_SUB, rng=np.random.default_rng(5))
    a = a / np.sqrt((np.abs(a) ** 2).mean())
    return {"K": K, "a": a, "window": (om[0], om[-1]), "res": ata_ghost(K, a, (om[0], om[-1]), density_length=0.2,
                                                                          delay_indices=[0, 1])}


def test_ghost_transient_absorption_of_helium(helium_ghost):
    """The incident spectra of M Gaussian sub-teeth span the 2M - 1 Gaussians at their midpoints (rank 23); the bucket
    reconstruction minus the resolved transmission seen through the resolution matrix is the reconstruction of the
    non-local bucket, T_ghost - [x_p + Res (T_direct - x_p)] = X_lam dy, to round-off (100 eps s_max / lam of the
    largest transmission: the regularized inverse amplifies round-off at most by s_max / lam); without the IR the
    response is local within 3e-3 (the kernel reproduces linear response to 1e-3 of its maximum,
    test_transient_absorption, and the generated field is below the input), and the IR makes it less local."""
    r = helium_ghost["res"]
    assert r["rank"] == 2 * M_SUB - 1
    om = r["omega"]
    for d in range(2):
        lam = float(r["lam"][d])
        xdy = ghost_absorption(r["incident"], r["nonlocal_bucket"][:, d], omega=om, lam=lam, prior=None,
                               n_boot=0)["response"]
        smax = r["ghost"]["singular_values"][0]
        tol = 100 * EPS * smax / lam * np.max(np.abs(r["transmission"][d]))
        assert np.max(np.abs(r["transmission"][d] - r["direct_blurred"][d] - xdy)) < tol
    assert r["nonlocality"][0] < 3e-3
    assert r["nonlocality"][1] > r["nonlocality"][0]


def test_seeded_reproducibility(helium_ghost):
    """The same seed gives the same shots, bootstrap errors and noisy buckets bit for bit; another seed does not."""
    a1 = synthetic_sase(50, OM, SBAR, 10.0, rng=7)
    assert np.array_equal(a1, synthetic_sase(50, OM, SBAR, 10.0, rng=7))
    assert not np.array_equal(a1, synthetic_sase(50, OM, SBAR, 10.0, rng=8))
    S = synthetic_sase(300, OM, SBAR, 40.0, rng=1)
    y = S @ (W * _transmission(0.6)) * (1 + 0.02 * np.random.default_rng(2).standard_normal(300))
    e1 = ghost_absorption(S, y, omega=OM, n_boot=20, rng=3)["error"]
    assert np.array_equal(e1, ghost_absorption(S, y, omega=OM, n_boot=20, rng=3)["error"])
    assert not np.array_equal(e1, ghost_absorption(S, y, omega=OM, n_boot=20, rng=4)["error"])
    g = helium_ghost
    t1 = ata_ghost(g["K"], g["a"], g["window"], density_length=0.2, noise=0.01, rng=5)["transmission"]
    t2 = ata_ghost(g["K"], g["a"], g["window"], density_length=0.2, noise=0.01, rng=5)["transmission"]
    t3 = ata_ghost(g["K"], g["a"], g["window"], density_length=0.2, noise=0.01, rng=6)["transmission"]
    assert np.array_equal(t1, t2) and not np.array_equal(t1, t3)
