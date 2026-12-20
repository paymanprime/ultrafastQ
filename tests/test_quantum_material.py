"""Quantum materials under structured quantum light: bicircular driver,
helicity-resolved spectra, selection rule on the lattice grid and the
forbidden-harmonic observables."""

import numpy as np

from ultrafastq.applications import fluctuation_response_linear, forbidden_harmonic_spectrum
from ultrafastq.media import BicircularDriver, SBEMedium, gapped_graphene, helicity_spectrum, vector_response
from ultrafastq.results import HelicitySpectrum

W = 0.057
T = 2 * np.pi / W


def test_classical_bicircular_field_has_the_dynamical_symmetry_exactly():
    d = BicircularDriver(0.01, 0.005, W, phi_rel=0.4, ramp_cycles=0.0)
    t = np.linspace(0, 6 * T, 6 * 120, endpoint=False)
    E = d.classical_field(t, 6)
    Et = d.classical_field(t + T / 3, 6)                                # time shift by T/3 ...
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    R = np.array([[c, -s], [s, c]])
    inner = slice(1, len(t) - 120)                                        # away from the flat-top ends
    assert np.allclose(Et[inner], (R @ E[inner].T).T, atol=1e-12)       # ... equals a rotation by 2π/3
    assert np.allclose(d.jones(), [1.0, 0.0]) and np.isclose(np.linalg.norm(BicircularDriver(1, 1, W, quantum_polarization="circular+").jones()), 1.0)


def test_husimi_samples_and_jones_polarizations():
    d = BicircularDriver(0.01, 0.01, W, quantum_frequency=2, quantum_polarization="linear_y", sigma_max=0.002, sigma_min=0.0005, theta=0.3)
    rng = np.random.default_rng(0)
    a = d.sample_amplitudes(20000, rng)
    rot = a * np.exp(-1j * 0.3)
    assert np.isclose(np.std(rot.real), 0.002, rtol=0.05) and np.isclose(np.std(rot.imag), 0.0005, rtol=0.05)
    t = np.linspace(0, 4 * T, 200, endpoint=False)
    f = d.field(t, 4, delta=0.003) - d.classical_field(t, 4)
    assert np.allclose(f[:, 0], 0.0) and np.max(np.abs(f[:, 1])) > 0.002                 # fluctuation only along y
    assert BicircularDriver(1, 1, W).quantum_component is None and d.quantum_component == "2w"


def test_circular_labels_of_the_quantum_mode_name_one_helicity_at_both_frequencies():
    """"circular+" is sigma+ of helicity_spectrum at w and at 2w, "circular-" is sigma-, and a complex Jones pair
    follows the same convention. The mode with the helicity of the classical colour of its frequency keeps the
    three-fold dynamical symmetry E(t + T/3) = R(2 pi/3) E(t); the other helicity and a linear mode break it."""
    t = np.linspace(0, 8 * T, 8 * 60, endpoint=False)
    for m in (1, 2):
        for label, sign in (("circular+", +1), ("circular-", -1)):
            d = BicircularDriver(0.0, 0.0, W, quantum_frequency=m, quantum_polarization=label, ramp_cycles=0.0)
            F = d.field(t, 8, delta=0.7 - 0.2j)
            assert sign * helicity_spectrum(F[:, 0], F[:, 1], t, W, [m])["helicity_contrast"][m] > 0.999
            pair = BicircularDriver(0.0, 0.0, W, quantum_frequency=m, quantum_polarization=(1.0, sign * 1j), ramp_cycles=0.0)
            assert np.allclose(pair.field(t, 8, delta=0.7 - 0.2j), F, atol=1e-14)
    for colour, own in ((1, +1), (2, -1)):                          # the classical colours: + at w, - at 2w
        F = BicircularDriver(1.0 * (colour == 1), 1.0 * (colour == 2), W, ramp_cycles=0.0).classical_field(t, 8)
        assert own * helicity_spectrum(F[:, 0], F[:, 1], t, W, [colour])["helicity_contrast"][colour] > 0.999

    def defect(m, label):
        F = BicircularDriver(0.012, 0.012, W, quantum_frequency=m, quantum_polarization=label, ramp_cycles=0.0).field(t, 8, delta=0.004)
        z = F[:, 0] + 1j * F[:, 1]
        return float(np.max(np.abs(z[200:260] - np.exp(2j * np.pi / 3) * z[180:240])) / np.max(np.abs(z)))

    assert defect(1, "circular+") < 1e-12 and defect(2, "circular-") < 1e-12
    assert min(defect(1, "circular-"), defect(2, "circular+"), defect(1, "linear_x"), defect(2, "linear_y")) > 0.05
    # a linear mode is the sum of its two circular parts, at either frequency
    for m in (1, 2):
        base = BicircularDriver(0.0, 0.0, W, quantum_frequency=m, ramp_cycles=0.0)
        parts = [BicircularDriver(0.0, 0.0, W, quantum_frequency=m, quantum_polarization=p, ramp_cycles=0.0).field(t, 8, delta=0.3 + 0.1j)
                 for p in ("circular+", "circular-")]
        assert np.allclose(base.field(t, 8, delta=0.3 + 0.1j), (parts[0] + parts[1]) / np.sqrt(2), atol=1e-14)


def test_helicity_spectrum_of_synthetic_circular_currents():
    t = np.linspace(0, 8 * T, 8 * 80, endpoint=False)
    Jx, Jy = np.cos(3 * W * t), np.sin(3 * W * t)                       # σ+ at 3ω
    h = helicity_spectrum(Jx, Jy, t, W, orders=(2, 3, 4))
    assert h["helicity_contrast"][3] > 0.99 and h["yield"][3] > 100 * h["yield"][2]
    h2 = helicity_spectrum(np.cos(2 * W * t), -np.sin(2 * W * t), t, W, orders=(2,))    # σ− at 2ω
    assert h2["helicity_contrast"][2] < -0.99


def test_vector_propagator_reduces_to_scalar_for_a_linear_field():
    med = SBEMedium(gapped_graphene(m=0.03), n_k=6, T2=100.0, dt_max=0.5, grid="lattice", direction=(1.0, 0.0))
    t = np.linspace(0, 3 * T, 3 * 30, endpoint=False)
    E = 0.005 * np.sin(np.pi * t / (3 * T)) ** 2 * np.cos(W * t)
    sc = med.propagate(E, t)["current"]
    vec = med.propagate_vector(np.column_stack([E, np.zeros_like(E)]), t)
    assert np.allclose(vec["current_x"], sc, rtol=1e-6, atol=1e-12) and np.max(np.abs(vec["current_y"])) < 1e-6 * np.max(np.abs(sc)) + 1e-14


def test_a_two_dimensional_medium_is_sampled_on_a_period_cell_of_its_hamiltonian():
    """The default grid of a two-dimensional medium is the reciprocal-lattice cell of its Hamiltonian: the filled band
    of gapped graphene carries no current, without a field and with the zone displaced by a vector potential (the sum
    of an analytic band's group velocity over a period cell; with the Dirac cones of graphene the displaced sum
    converges with the grid, and the undisplaced one vanishes), and the current of the inversion-symmetric crystal is
    odd in the field. The square [-pi/a, pi/a)^2, which is not a period cell of the honeycomb, is refused; a
    two-dimensional Hamiltonian without lattice vectors needs grid='cartesian'."""
    import pytest
    med = SBEMedium(gapped_graphene(m=0.0), n_k=12, T2=100.0, direction=(1.0, 0.0), dt_max=0.5)
    assert med.grid == "lattice"
    gapped = SBEMedium(gapped_graphene(m=0.3), n_k=12, T2=100.0, direction=(1.0, 0.0), dt_max=0.5)
    for A in (0.0, 0.1, 0.3):
        _, _, v = gapped._band_data(gapped.k0 + A * gapped.e[None, :])
        assert abs(np.real(v[:, 0, 0]).mean()) < 1e-10 * np.max(np.abs(v[:, 0, 0]))      # sum of the group velocity over a zone
    _, _, v = med._band_data(med.k0)
    assert abs(np.real(v[:, 0, 0]).mean()) < 1e-10 * np.max(np.abs(v[:, 0, 0]))
    t = np.linspace(0, 3 * T, 3 * 40, endpoint=False)
    E = 0.005 * np.sin(np.pi * t / (3 * T)) ** 2 * np.cos(W * t)
    Jp, Jm = med.propagate(E, t)["current"], med.propagate(-E, t)["current"]
    assert abs(Jp[0]) < 1e-12 * np.max(np.abs(Jp)) and np.max(np.abs(Jp + Jm)) < 1e-9 * np.max(np.abs(Jp))
    broken = SBEMedium(gapped_graphene(m=0.03), n_k=12, T2=100.0, direction=(1.0, 0.0), dt_max=0.5)
    Bp, Bm = broken.propagate(E, t)["current"], broken.propagate(-E, t)["current"]
    assert np.max(np.abs(Bp + Bm)) > 0.02 * np.max(np.abs(Bp))                            # the mass term breaks inversion
    with pytest.raises(ValueError, match="not a period cell"):
        SBEMedium(gapped_graphene(m=0.0), n_k=8, grid="cartesian")
    with pytest.raises(ValueError, match="grid must be"):
        SBEMedium(gapped_graphene(m=0.0), n_k=8, grid="square")

    def square(k):                                     # H = -2t (cos kx a + cos ky a) on a square lattice of constant a = 1
        k = np.asarray(k, float)
        return (-0.2 * (np.cos(k[..., 0]) + np.cos(k[..., 1])))[..., None, None] * np.ones((1, 1))
    square.dim, square.a = 2, 1.0
    with pytest.raises(ValueError, match="lattice vectors"):
        SBEMedium(square, n_k=8)
    sq = SBEMedium(square, n_k=8, grid="cartesian")
    assert sq.k0.shape == (64, 2) and abs(sq.k0.min() + np.pi) < 1e-12
    square.lattice_vectors = np.eye(2)
    assert np.allclose(np.sort(SBEMedium(square, n_k=8).k0, axis=0), np.sort(SBEMedium(square, n_k=8, grid="cartesian").k0, axis=0))


def test_lattice_grid_is_point_group_symmetric():
    med = SBEMedium(gapped_graphene(m=0.0), n_k=12, grid="lattice")
    B = med.reciprocal_vectors
    k = med.k0
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    kr = (np.array([[c, -s], [s, c]]) @ k.T).T
    frac = np.linalg.solve(B.T, kr.T).T                                    # fractional coordinates of the rotated grid
    assert np.allclose(frac * 12, np.round(frac * 12), atol=1e-8)          # rotation maps grid points onto grid points


def test_selection_rule_helicity_and_activation_on_the_lattice_grid():
    med = SBEMedium(gapped_graphene(m=0.03), n_k=12, T2=100.0, dt_max=0.25, grid="lattice")
    coh = forbidden_harmonic_spectrum(BicircularDriver(0.012, 0.012, W), med, orders=range(1, 8), n_cycles=6, pts_per_cycle=50, typed=True)
    assert isinstance(coh, HelicitySpectrum) and coh.forbidden_orders == (3, 6)
    assert coh.forbidden_ratio[3]["photon_counting"] < 2e-2 and coh.forbidden_ratio[6]["photon_counting"] < 5e-2
    c = coh.helicity_contrast
    assert c[1] > 0.9 and c[2] < -0.9 and c[4] > 0.8 and c[5] < -0.5
    d = BicircularDriver(0.012, 0.012, W, quantum_frequency=2, quantum_polarization="linear_x")
    t = np.linspace(0.0, 6 * T, 6 * 50, endpoint=False)
    adm = vector_response(med, d.field(t, 6, delta=0.006), t, W, range(1, 8))
    ratio = adm["yield"][6] / max(adm["yield"][5], adm["yield"][7])
    assert ratio > 2.0 * coh.forbidden_ratio[6]["photon_counting"]          # a different polarization profile activates H6


def test_linear_response_route_and_g2_anchor():
    """The route on gapped graphene (H6 under a linear-x 2 omega squeezed mode, sigma_max = 0.001, where the expansion
    holds): the slopes are the sigma^2 coefficients of the mean yield, including the interference of the second-order
    response with the classical floor; against a seven-node Gauss-Hermite average of the SBE yield along the
    anti-squeezed quadrature the mean is within 0.1 % and g2_activated within 0.01 (3.72): the floor's interference
    raises it above the chi-square(1) value 3."""
    med = SBEMedium(gapped_graphene(m=0.03), n_k=12, T2=100.0, dt_max=0.25, grid="lattice")
    d = BicircularDriver(0.012, 0.012, W, quantum_frequency=2, quantum_polarization="linear_x", sigma_max=0.001, sigma_min=0.0001)
    lr = fluctuation_response_linear(d, med, order=6, n_cycles=6, pts_per_cycle=50, n_mc=20000)
    s2 = np.array([d.sigma_max, d.sigma_min]) ** 2
    assert lr["yield_slope_q"] == lr["linear_slope_q"] + lr["interference_slope_q"] and lr["response_q"] == lr["yield_slope_q"]
    assert np.isclose(lr["linear_slope_q"], np.sum(np.abs(lr["dJ_dq"]) ** 2), rtol=1e-12)
    assert 0.2 < lr["interference_slope_q"] / lr["linear_slope_q"] < 0.3
    series = lr["floor_yield_masked"] + lr["yield_slope_q"] * s2[0] + lr["yield_slope_p"] * s2[1] + 3 * lr["fourth_order_q"] * s2[0] ** 2
    assert abs(lr["predicted_yield"] - series) < 0.01 * (lr["predicted_yield"] - lr["floor_yield_masked"])
    assert lr["floor_yield"] + lr["yield_slope_q"] ** 2 * s2[0] > 10 * lr["predicted_yield"]   # the squared-again value is not the yield
    assert lr["expansion_valid"] and lr["expansion_residual"] < 0.05 and lr["linearity_residual"] < 0.1
    assert abs((lr["predicted_yield"] - lr["floor_yield_masked"]) / 4.0790e-3 - 1) < 2e-3          # Gauss-Hermite reference
    assert 1.0 < lr["g2_total_predicted"] < lr["g2_activated_exact"] and abs(lr["g2_activated_exact"] - 3.719) < 0.02
    assert lr["g2_activated_part"] == lr["g2_activated_exact"] and not lr["one_quadrature_limit_valid"]
    assert abs(lr["mc_check"]["g2_activated"] / lr["g2_activated_exact"] - 1) < 0.05 and abs(lr["mc_check"]["mean_yield"] / lr["predicted_yield"] - 1) < 0.01


class _CubicMedium:
    """An instantaneous cubic response j = E + kappa conj(E)^2 + lam |E|^2 E (complex notation j = j_x + i j_y)."""

    def __init__(self, kappa: float, lam: float) -> None:
        self.kappa, self.lam = kappa, lam

    def propagate_vector(self, field_xy, t):
        E = field_xy[:, 0] + 1j * field_xy[:, 1]
        j = E + self.kappa * np.conj(E) ** 2 + self.lam * np.abs(E) ** 2 * E
        return {"current_x": j.real, "current_y": j.imag}


def test_linear_response_route_is_exact_for_a_polynomial_amplitude():
    """Its H6 has an envelope floor J0 and a second-order response J2, whose interference 2 Re J0*.J2 sigma^2 a linear
    amplitude leaves out; theta rotates the quadratures."""
    med = _CubicMedium(30.0, 3000.0)
    t = np.linspace(0.0, 6 * T, 6 * 50, endpoint=False)
    x, wt = np.polynomial.hermite.hermgauss(40)
    for smax in (0.001, 0.002):
        d = BicircularDriver(0.012, 0.012, W, quantum_frequency=2, quantum_polarization="linear_x", sigma_max=smax, sigma_min=0.0, theta=0.3)
        lr = fluctuation_response_linear(d, med, order=6, n_cycles=6, pts_per_cycle=50, n_mc=0)
        Y = np.array([vector_response(med, d.field(t, 6, delta=np.sqrt(2) * smax * xi * np.exp(0.3j)), t, W, (5, 6, 7))["yield"][6] for xi in x])
        mean = wt @ Y / np.sqrt(np.pi)
        var = wt @ Y**2 / np.sqrt(np.pi) - mean**2
        Y0 = lr["floor_yield_masked"]
        assert abs(lr["predicted_yield"] / mean - 1) < 1e-8 and abs((lr["var_interference"] + lr["var_quadratic"]) / var - 1) < 1e-8
        assert abs(lr["g2_activated_exact"] / (1 + var / (mean - Y0) ** 2) - 1) < 1e-8 and lr["expansion_valid"]
        assert lr["yield_slope_q"] == lr["linear_slope_q"] + lr["interference_slope_q"] and lr["interference_slope_q"] > 0.02 * lr["linear_slope_q"]
        linear_only = lr["linear_slope_q"] * smax**2                  # the activated mean of the linear amplitude alone
        assert linear_only < 0.95 * (mean - Y0)


class _SaturatingMedium:
    """j = E + lam |E|^2 E / (1 + |E|^2 / Es^2): an amplitude that is no polynomial in the fluctuation."""

    def __init__(self, lam: float, Es: float) -> None:
        self.lam, self.Es = lam, Es

    def propagate_vector(self, field_xy, t):
        E = field_xy[:, 0] + 1j * field_xy[:, 1]
        j = E + self.lam * np.abs(E) ** 2 * E / (1 + np.abs(E) ** 2 / self.Es**2)
        return {"current_x": j.real, "current_y": j.imag}


def test_linear_response_route_flags_where_its_expansion_fails():
    """"""
    med = _SaturatingMedium(3000.0, 0.02)
    t = np.linspace(0.0, 6 * T, 6 * 50, endpoint=False)
    x, wt = np.polynomial.hermite.hermgauss(60)
    out = {}
    for smax in (0.001, 0.004):
        d = BicircularDriver(0.012, 0.012, W, quantum_frequency=2, quantum_polarization="linear_x", sigma_max=smax, sigma_min=0.0)
        lr = fluctuation_response_linear(d, med, order=6, n_cycles=6, pts_per_cycle=50, n_mc=0)
        Y = np.array([vector_response(med, d.field(t, 6, delta=np.sqrt(2) * smax * xi), t, W, (5, 6, 7))["yield"][6] for xi in x])
        mean, var = wt @ Y / np.sqrt(np.pi), wt @ Y**2 / np.sqrt(np.pi) - (wt @ Y / np.sqrt(np.pi)) ** 2
        out[smax] = (lr, abs((lr["var_interference"] + lr["var_quadratic"]) / var - 1), abs(lr["predicted_yield"] / mean - 1))
    lr, dv, dm = out[0.001]
    assert lr["expansion_valid"] and dv < 1e-2 and dm < 1e-3
    lr, dv, dm = out[0.004]
    assert not lr["expansion_valid"] and dv > 0.05


def test_gaussian_yield_moments_against_monte_carlo():
    """Exact Isserlis moments of the quadratic yield Y = sum |J0 + qA + pB|^2 for
    rank-one, rank-two and interference-dominated response matrices."""
    import numpy as np

    from ultrafastq.applications import gaussian_yield_moments
    rng = np.random.default_rng(3)
    n = 7
    A = rng.normal(size=n) + 1j * rng.normal(size=n)
    for label, J0, B, sq, sp in (("rank-1", np.zeros(n), np.zeros(n), 1e-2, 0.0),
                                 ("rank-2", np.zeros(n), rng.normal(size=n) + 1j * rng.normal(size=n), 1e-2, 7e-3),
                                 ("interference", 0.3 * A, 0.5 * A[::-1], 1e-2, 2e-3)):
        mom = gaussian_yield_moments(J0, A, B, sq, sp, n_samples=400000, rng=np.random.default_rng(1))
        mc = mom["mc"]
        assert abs(mc["mean_yield"] / mom["mean_yield"] - 1) < 5e-3, label
        assert abs(mc["g2_total"] - mom["g2_total"]) < 0.02 * mom["g2_total"], label
        assert abs(mc["var_yield"] / mom["var_yield"] - 1) < 0.03, label
        if label != "interference":       # there the activated mean is tiny and its ratio is not a stable Monte-Carlo estimand
            assert abs(mc["g2_activated"] - mom["g2_activated"]) < 0.03 * mom["g2_activated"], label
        if label == "rank-1":
            assert np.isclose(mom["g2_activated"], 3.0) and mom["one_quadrature_limit_valid"] and mom["var_interference"] == 0.0
        if label == "interference":
            assert mom["var_interference"] > 0 and not np.isclose(mom["g2_activated"], 3.0, atol=0.05)
