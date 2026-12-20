"""Structured light, certification and the frontier watch-list."""
import numpy as np
import pytest

from ultrafastq.applications import quantum_illumination
from ultrafastq.benchmarks import WATCHLIST, promotion_rules, watchlist, watchlist_table
from ultrafastq.modes import Mode, carrier_rule, separable_mode, spatiotemporal_overlap, stov_mode, stov_schmidt
from ultrafastq.open_systems import LindbladGenerator, dissipative_preparation
from ultrafastq.povm import from_mode_sorter
from ultrafastq.structured_light import (
    angular_fisher_information,
    certified_dimension,
    cglmp_value,
    chsh_value,
    enantiosensitive_signal,
    self_torque,
    synthetic_chiral_field,
    vortex_hhg_oam,
)


def test_cglmp_reproduces_collins_values():
    for d, ref in ((2, 2.8284), (3, 2.8729), (4, 2.8962), (8, 2.9324)):
        assert abs(cglmp_value(np.eye(d))["I_d"] - ref) < 2e-4
    assert abs(cglmp_value(np.outer([1, 0, 0], [1, 0, 0]))["I_d"]) < 1e-12
    assert abs(cglmp_value(np.eye(2))["I_d"] - chsh_value(np.array([[0, 1.0], [1.0, 0]]) / np.sqrt(2))) < 1e-9


def _two_basis_coincidences(rho, d):
    """Coincidences of a two-qudit state in the computational basis and in the Fourier bases of certified_dimension."""
    m = np.arange(d)
    four = np.exp(2j * np.pi * np.outer(m, m) / d) / np.sqrt(d)           # column j: |j~> = sum_m e^{2 pi i jm/d}|m>/sqrt d
    P = np.real(np.diag(rho)).reshape(d, d)
    U = np.kron(four, np.conj(four))                                        # signal |j~>, idler |j'~*>
    Q = np.real(np.diag(U.conj().T @ rho @ U)).reshape(d, d)
    return P, Q


def _maximally_entangled(d):
    phi = np.eye(d).reshape(-1) / np.sqrt(d)
    return np.outer(phi, phi.conj())


def test_certified_dimension_is_conservative():
    # computational-basis coincidences alone certify nothing
    assert certified_dimension(np.eye(5) * 0.18 + 0.002)["certified_schmidt_number"] == 1
    assert certified_dimension(np.ones((5, 5)))["certified_schmidt_number"] == 1
    r = certified_dimension(np.eye(4))
    assert r["certified_schmidt_number"] == 1 and not r["certifiable"] and r["fidelity_lower_bound"] <= 0.25
    # with the Fourier-basis coincidences the maximally entangled state certifies its full dimension
    for d in (2, 3, 4, 5):
        P, Q = _two_basis_coincidences(_maximally_entangled(d), d)
        out = certified_dimension(P, fourier_coincidences=Q)
        assert abs(out["fidelity_lower_bound"] - 1) < 1e-12 and out["certified_schmidt_number"] == d
    # white noise: F >= p + (1 - p)(2 - d)/d certifies d = 5 at p = 0.9
    d, p = 5, 0.9
    rho = p * _maximally_entangled(d) + (1 - p) * np.eye(d * d) / d**2
    P, Q = _two_basis_coincidences(rho, d)
    out = certified_dimension(P, fourier_coincidences=Q)
    assert abs(out["fidelity_lower_bound"] - (p + (1 - p) * (2 - d) / d)) < 1e-12 and out["certified_schmidt_number"] == 5
    assert out["fidelity_lower_bound"] <= np.real(np.trace(rho @ _maximally_entangled(d))) + 1e-12
    with pytest.raises(ValueError):
        certified_dimension(np.eye(4), d=5)


def test_certified_dimension_never_certifies_a_separable_mixture():
    """Regression: the classically correlated mixture sum_l |l,l><l,l|/d gave perfectly diagonal coincidences, which the
    computational-basis bound turned into a certified Schmidt number d."""
    for d in (3, 5):
        mix = sum(np.outer(np.eye(d * d)[l * d + l], np.eye(d * d)[l * d + l]) for l in range(d)) / d
        P, Q = _two_basis_coincidences(mix, d)
        assert np.allclose(P, np.eye(d) / d) and np.allclose(Q, np.ones((d, d)) / d**2)
        assert certified_dimension(P)["certified_schmidt_number"] == 1
        out = certified_dimension(P, fourier_coincidences=Q)
        assert abs(out["fidelity_lower_bound"] - 1 / d) < 1e-12 and out["certified_schmidt_number"] == 1
    # random separable mixtures never pass F > 1/d, and states of Schmidt rank 2 never certify more than 2
    rng = np.random.default_rng(7)
    d = 4

    def ket(n):
        v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        return v / np.linalg.norm(v)
    for _ in range(20):
        products = [np.kron(ket(d), ket(d)) for _ in range(6)]
        rho = sum(w * np.outer(v, v.conj()) for w, v in zip(rng.dirichlet(np.ones(6)), products))
        P, Q = _two_basis_coincidences(rho, d)
        assert certified_dimension(P, fourier_coincidences=Q)["certified_schmidt_number"] == 1
        psi = np.zeros((d, d), complex)
        psi[:2, :2] = np.diag(rng.uniform(0.3, 1.0, 2)) * np.exp(1j * rng.uniform(0, 0.2, 2))
        psi = (psi / np.linalg.norm(psi)).reshape(-1)
        P, Q = _two_basis_coincidences(np.outer(psi, psi.conj()), d)
        assert certified_dimension(P, fourier_coincidences=Q)["certified_schmidt_number"] <= 2


def test_cglmp_value_reports_an_amplitude_off_the_diagonal():
    """The settings assume the correlations on the diagonal. The amplitude of an OAM pair (l_s + l_i fixed, two
    ascending grids) lies on the anti-diagonal: there the value is zero and a warning names the ordering; with the
    idler modes listed in descending order the same state violates the bound."""
    from ultrafastq.structured_light import oam_pair_state
    amp = oam_pair_state(1, 0, l_max=1, spiral_width=50.0)["amplitude"]
    with pytest.warns(UserWarning, match="descending"):
        off = cglmp_value(amp)
    assert off["diagonal_share"] < 0.4 and abs(off["I_d"]) < 1e-9 and not off["violates"]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        on = cglmp_value(amp[:, ::-1])
    assert on["diagonal_share"] > 0.999 and on["violates"] and abs(on["I_d"] - 2.8728) < 1e-3


def test_self_torque_limits():
    """The OAM runs from q l1 to q l2 (on a time grid long enough for the limits), a single driver conserves q l, and
    the torque is odd under the exchange of the charges."""
    st = self_torque(17, 1, 2, delay=0.8, t=np.linspace(-20.0, 20.0, 8001))
    assert abs(st["oam_early"] - 17) < 1e-3 and abs(st["oam_late"] - 34) < 1e-3 and st["self_torque"] > 0
    assert np.all(np.diff(st["oam"]) >= 0)
    assert self_torque(17, 1, 1, delay=0.8)["oam_late"] == vortex_hhg_oam(17, 1)
    assert abs(self_torque(17, 2, 1, delay=0.8)["self_torque"] + self_torque(17, 1, 2, delay=0.8)["self_torque"]) < 1e-9


def test_self_torque_weighs_the_vortices_by_their_amplitudes():
    """Rego et al., Eq. 2: l_q = q [(1 - eta) l1 + eta l2] with eta = U2/(U1 + U2), the relative field amplitude of the
    second driver. Where the second pulse has a quarter of the first one's intensity (half its amplitude) eta = 1/3;
    the slope at the crossing is q (l2 - l1) t_d/(4 tau^2); and the harmonic's own OAM comb (harmonic_oam_spectrum of
    the two vortices with the amplitudes of that instant) has this mean within 0.3 |l2 - l1| and 2q/(2q - 1) times
    its slope at the crossing."""
    from ultrafastq.structured_light import coherent_vortex_state, harmonic_oam_spectrum
    q, l1, l2, d, tau = 17, 1, 2, 1.0, 1.3
    t0 = np.log(0.25) * tau**2 / (2 * d)                          # I2/I1 = exp(2 t t_d/tau^2) = 1/4
    st = self_torque(q, l1, l2, d, duration=tau, t=np.array([t0 - 1e-3, t0, t0 + 1e-3]))
    assert np.isclose(st["oam"][1], q * (2 * l1 + l2) / 3, rtol=1e-12)
    assert np.isclose(self_torque(q, l1, l2, d, duration=tau)["self_torque"], q * (l2 - l1) * d / (4 * tau**2), rtol=1e-5)

    def comb_mean(t):
        u1, u2 = np.exp(-0.5 * ((t + d / 2) / tau) ** 2), np.exp(-0.5 * ((t - d / 2) / tau) ** 2)
        return harmonic_oam_spectrum(coherent_vortex_state([20 * u1, 20 * u2]), (1, -1), q, ordering="normal")["mean_L"]

    def law(t, h=1e-3):
        return self_torque(q, 1, -1, d, duration=tau, t=np.array([t - h, t, t + h]))

    h = 1e-3
    assert np.isclose((comb_mean(h) - comb_mean(-h)) / (2 * h) / law(0.0)["self_torque"], 2 * q / (2 * q - 1), rtol=1e-5)
    for t in (-2.5, -1.5, -0.4, 0.3, 1.1, 2.8):
        assert abs(comb_mean(t) - law(t)["oam"][1]) < 0.3 * 2


def test_synthetic_chiral_handedness_and_dissymmetry():
    eps = 1 / np.sqrt(3)
    f = synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 2)
    h = f["chiral_correlation"]
    assert abs(h - 2j * eps * (1 - eps**2) * 0.5 * np.exp(1j * np.pi / 2)) < 1e-15 and f["handedness"] == 1
    # the mirror image (the omega ellipticity reversed, y -> -y) carries -h and the opposite handedness, as does phi + pi
    m = synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 2, ellipticity=-eps)
    assert abs(m["chiral_correlation"] + h) < 1e-15 and m["handedness"] == -1
    assert abs(synthetic_chiral_field(1.0, 1.0, 0.5, 3 * np.pi / 2)["chiral_correlation"] + h) < 1e-15
    # the two-colour phase turns h, not its size: the field is chiral at phi = 0 too
    assert all(abs(abs(synthetic_chiral_field(1.0, 1.0, 0.5, p)["chiral_correlation"]) - abs(h)) < 1e-15 for p in (0.0, 1.0, np.pi))
    for kw in (dict(ellipticity=0.0), dict(ellipticity=1.0)):          # a planar field, a circular omega: achiral
        a = synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 2, **kw)
        assert a["chiral_correlation"] == 0 and a["handedness"] == 0
    assert synthetic_chiral_field(1.0, 1.0, 0.0, np.pi / 2)["handedness"] == 0
    g = enantiosensitive_signal(lambda x: abs(1.0 + 0.1 * x) ** 2, f)["dissymmetry"]
    assert abs(g - 0.4 * h.real / (1 + 0.01 * abs(h) ** 2)) < 1e-12 and g < 0
    with pytest.raises(ValueError):                                     # a "signal" that is not real is refused
        enantiosensitive_signal(lambda x: 1.0 + 0.1 * x, synthetic_chiral_field(1.0, 1.0, 0.5, 0.0))


def test_synthetic_chiral_field_has_no_improper_symmetry_and_its_mirror_image_flips_h():
    """Regression: the field was planar (omega along x, 2 omega along z), hence achiral, yet carried a non-zero
    pseudoscalar e1^2 e2 sin(phi)."""
    from ultrafastq.symmetry import dynamical_symmetry_group
    f = synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 3)
    (m1, f1), (m2, f2) = f["fourier_components"]
    t = f["t"]
    assert np.allclose(f["field"], np.real(np.outer(np.exp(-1j * m1 * t), f1) + np.outer(np.exp(-2j * t), f2)), atol=1e-14)
    group = dynamical_symmetry_group(f["fourier_components"])
    assert len(group) == 2 and all(g["proper"] for g in group)       # identity and C2 about z with T/2: chiral
    planar = synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 3, ellipticity=0.0)
    assert any(not g["proper"] for g in dynamical_symmetry_group(planar["fourier_components"]))

    def h5(a, b):                                                      # the chiral correlation of Ayuso et al. (2019)
        return np.dot(np.conj(b), np.cross(np.conj(a), a)) * np.dot(a, a)
    assert abs(h5(f1, f2) - f["chiral_correlation"]) < 1e-15
    for mirror in (np.diag([1.0, 1, -1]), np.diag([1.0, -1, 1]), np.diag([-1.0, 1, 1]), -np.eye(3)):
        assert abs(h5(mirror @ f1, mirror @ f2) + f["chiral_correlation"]) < 1e-15
    c, s = np.cos(0.7), np.sin(0.7)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    assert abs(h5(rot @ f1, rot @ f2) - f["chiral_correlation"]) < 1e-14


def test_spatiotemporal_carrier_and_stov():
    assert carrier_rule("spatiotemporal")["overlap"] == "separable_product"
    x = np.linspace(-4, 4, 81)
    ks = stov_schmidt([stov_mode(x, x, transverse_oam=l) for l in (0, 1, 2)])["schmidt_numbers"]
    assert abs(ks[0] - 1) < 1e-9 and abs(ks[1] - 2) < 1e-6 and ks[2] > 2.5
    a = separable_mode(np.exp(-x**2 / 2), np.exp(-x**2 / 2))
    b = separable_mode(x * np.exp(-x**2 / 2), np.exp(-x**2 / 2))
    assert abs(spatiotemporal_overlap(a, b)) < 1e-12          # odd x even
    assert abs(spatiotemporal_overlap(stov_mode(x, x, transverse_oam=1), stov_mode(x, x, transverse_oam=-1))) < 1e-9


def test_mode_sorter_povm_and_angular_fisher():
    ports = tuple(Mode("oam", l) for l in range(-2, 3))
    p = from_mode_sorter(ports, efficiency=0.8, crosstalk=0.1).kernel(np.array([0, 0, 0, 1.0, 0]))
    assert abs(p[3] - 0.736) < 1e-9 and abs(p.sum() - 0.8) < 1e-9
    assert angular_fisher_information(5, 3)["fisher"] == 300.0


def test_quantum_illumination_six_db():
    q = quantum_illumination(0.01, 20.0, 0.1)
    assert abs(q["advantage_db"] - 6.0206) < 1e-3 and q["regime_valid"]


def test_dissipative_preparation_and_steady_state_phase_regression():
    rng = np.random.default_rng(1)
    psi = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi /= np.linalg.norm(psi)
    rho = dissipative_preparation(psi, rate=1.5).steady_state()
    assert abs(np.real(psi.conj() @ rho @ psi) - 1.0) < 1e-8
    assert np.all(np.linalg.eigvalsh(rho) > -1e-10)
    # regression: a generator whose null vector comes out with an arbitrary complex phase still gives a valid state
    L = np.array([[0, 1.0], [0, 0]], complex)
    ss = LindbladGenerator(np.zeros((2, 2), complex), (L,), dims=(2,)).steady_state()
    assert abs(np.trace(ss) - 1) < 1e-12 and abs(ss[0, 0] - 1.0) < 1e-12


def test_watchlist_every_provisional_item_has_a_rule():
    for w in watchlist(status="provisional"):
        assert w.promotion_rule.strip()
    assert all(w.promoted_to for w in watchlist(status="promoted"))
    assert set(promotion_rules()) == {w.key for w in WATCHLIST}
    assert "self_torque" in watchlist_table("latex") or "self\\_torque" in watchlist_table("latex")


def test_positive_p_plugin_if_installed():
    pytest.importorskip("ultrafastq_positivep")
    from ultrafastq_positivep import register

    from ultrafastq.capability import CAPABILITIES, Request, UnsupportedCapability, plan
    info = register()
    assert "no_squeezing_claims" in CAPABILITIES[info["capability"]].flags
    # the planner refuses to route a squeezing query to the plugin and says why
    with pytest.raises(UnsupportedCapability, match="no_squeezing_claims"):
        plan(Request("squeezing_coefficient", available=frozenset({"state:positive_p", "carrier:frequency"})))
