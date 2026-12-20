"""Heimerl (Nat. Phys. 20, 945), Rasputnyi (Nat. Phys. 20, 1960) and Arend (Nat. Phys. 21, 1855)."""
import numpy as np
import pytest

from ultrafastq.expdata import (
    electron_distribution,
    electron_statistics,
    imprinted_g2,
    mode_tailoring,
    poisson_log10_tail,
    tail_probability,
)
from ultrafastq.hybrid import (
    coincidence_to_accidental,
    coupling_from_mean_photons,
    electron_photon_correlation,
    electron_photon_joint,
    hbt_simulation,
    heralded_distribution,
    klyshko_efficiency,
    loss_distribution,
    measured_g2,
    photon_statistics,
    unheralded_statistics,
)
from ultrafastq.qhhg import (
    bsv_husimi_average,
    damage_statistics,
    effective_exponent,
    enhancement_factor,
    joint_photon_distribution,
    photon_number_span,
    recover_exponent,
    superbunching,
    thermal_bunching,
)


def test_heimerl_extreme_events():
    assert abs(poisson_log10_tail(0.27, 65) + 128.0) < 0.5
    assert poisson_log10_tail(0.27, 30) < -49
    d = electron_distribution(0.27, order=3, n_modes=1, n_max=2000, n_grid=20001)
    st = electron_statistics(d)
    assert abs(st["mean"] - 0.27) < 5e-3
    assert abs(st["g2"] / imprinted_g2(3) - 1) < 0.02
    assert tail_probability(d, 30) > 1e-4
    mt = mode_tailoring(threshold=30, modes=(1, 4, 16))
    assert mt["tail"][0] > mt["tail"][1] > mt["tail"][2] > mt["poisson_tail"]
    assert abs(imprinted_g2(1, 1) - 3.0) < 1e-12          # g2 of single-mode BSV itself


def test_rasputnyi_superbunching():
    for n in (2, 3, 4, 5):
        assert abs(superbunching(n) - float(np.prod(np.arange(1, 2 * n, 2)))) < 1e-9
        assert abs(thermal_bunching(n) - float(np.prod(np.arange(1, n + 1)))) < 1e-9
    assert abs(bsv_husimi_average(lambda i: i**5, 1.0) / enhancement_factor(5) - 1) < 1e-6
    for p in (3.0, 4.5):
        assert abs(effective_exponent(p) - p) < 1e-5
    assert effective_exponent(5.0, saturation_intensity=2.0, mean_intensities=(1.0, 2.0, 4.0)) < 5.0
    assert photon_number_span("coherent")["relative_width"] < 1e-6
    assert abs(recover_exponent(joint_photon_distribution(4.0)) - 4.0) < 1e-3
    d = damage_statistics()
    assert 0.01 < d["fraction_above_reach"] < 0.1 and d["shots_between"] > 1


def test_arend_heralded_light():
    r = coupling_from_mean_photons(0.05)
    assert abs(r - np.sqrt(0.05)) < 1e-15
    j = electron_photon_joint(r, 10)
    assert np.max(np.abs(j - np.diag(np.diag(j)))) < 1e-15
    for n, g in ((1, 0.0), (2, 0.5), (4, 0.75)):
        assert abs(photon_statistics(heralded_distribution(r, n, 12))["g2"] - g) < 1e-12
    assert abs(unheralded_statistics(r, 40)["g2"] - 1) < 1e-6
    d1 = heralded_distribution(r, 1, 12)
    assert measured_g2(d1, efficiency=0.1) < 1e-12 < measured_g2(d1, efficiency=0.1, background=0.02)
    assert abs(hbt_simulation(d1, efficiency=0.3, background=0.05, n_shots=100000, seed=2)["g2"]
               - measured_g2(d1, efficiency=0.3, background=0.05)) < 0.06
    c = electron_photon_correlation(r, 40)
    assert abs(c["g2_cross"] - c["expected"]) < 1e-6 and abs(c["expected"] - 21) < 1e-6
    assert abs(c["classical_bound"] - 1) < 1e-6 and c["cauchy_schwarz_violation"]
    assert abs(coincidence_to_accidental(r, 1, 40) - np.exp(0.05) / 0.05) < 1e-9
    assert abs(klyshko_efficiency(1, 0.42) - 0.42) < 1e-12
    assert np.allclose(loss_distribution(1.0, 5, driven=True), loss_distribution(1.0, 5, driven=True)[::-1])


def test_arend_joint_state_is_poisson_not_two_mode_squeezed():
    """Regression: the joint state was the two-mode squeezed vacuum, whose unheralded light is thermal; one electron
    crossing an empty mode gives Poisson statistics."""
    from scipy.stats import poisson
    r = coupling_from_mean_photons(0.09)
    assert abs(unheralded_statistics(r, 30)["g2"] - 1) < 1e-9                 # was 2.0
    assert np.allclose(loss_distribution(r, 8)[:4], poisson.pmf(np.arange(4), 0.09), rtol=0, atol=1e-12)  # was [0.917, 0.0758, ...]
    with pytest.raises(ValueError, match="n_max >= 5"):
        loss_distribution(r, 3)                                               # drops 2.5e-6 of the Poisson weight
    c = electron_photon_correlation(r, 30)
    assert abs(c["g2_cross"] - (1 + 1 / 0.09)) < 1e-9                       # was 2 + 1/<n>
    with pytest.raises(ValueError, match="n_max >= 21"):
        loss_distribution(2.0, 12)                                            # drops 2.7e-4 of the Poisson weight
    with pytest.raises(ValueError):
        coupling_from_mean_photons(-0.1)


def test_arend_flags_need_a_margin_and_moments_a_deeper_cut():
    """Regression: "antibunched" was a strict g2 < 1, which round-off decided for Poisson light
    (unheralded_statistics(sqrt(0.05), 40) was antibunched at g2 = 1 - 6e-16), and the truncation guard bounded only the
    dropped probability, so n_max = 6 at |g|^2 = 0.09 returned g2 = 1 - 4.4e-8."""
    from scipy.stats import poisson
    un = unheralded_statistics(np.sqrt(0.05), 40)
    assert abs(un["g2"] - 1) < 1e-12 and not un["antibunched"]
    for lam in (0.01, 0.05, 0.09, 0.3, 1.0, 2.0):                            # 0.05 and 2.0 were antibunched by round-off
        p = poisson.pmf(np.arange(60), lam)
        assert not photon_statistics(p / p.sum())["antibunched"]
    assert photon_statistics(heralded_distribution(np.sqrt(0.05), 2, 12))["antibunched"]       # g2 = 1/2
    assert photon_statistics([0.0, 1.0], tol=0.0)["antibunched"]
    r = coupling_from_mean_photons(0.09)
    with pytest.raises(ValueError, match=r"n\(n-1\)>.*n_max >= 8"):
        unheralded_statistics(r, 6)                                           # was g2 = 1 - 4.4e-8
    with pytest.raises(ValueError, match=r"n\(n-1\)>.*n_max >= 8"):
        electron_photon_correlation(r, 6)                                     # was g2_cross 3.7e-8 low
    assert abs(unheralded_statistics(r, 8)["g2"] - 1) < 1e-10
    c = electron_photon_correlation(r, 8)
    assert abs(c["g2_cross"] - (1 + 1 / 0.09)) < 1e-8 and c["cauchy_schwarz_violation"]
    assert loss_distribution(r, 6).size == 7                                  # a probability needs less: P(n > 6) = 9e-12


def test_arend_joint_state_against_the_exact_engines():
    """The module's closed form against hybrid.PINEMSource (Krylov propagation of g b†a + g* b a†) and
    dynamics.QPinemInteraction (the exponential of g b†a − g* b a†) started from vacuum."""
    qt = pytest.importorskip("qutip")
    from ultrafastq.dynamics import QPinemInteraction
    from ultrafastq.hybrid import PINEMSource, heralded_photon_statistics, joint_amplitudes
    g, ns, nf = 0.6 * np.exp(0.3j), 16, 17
    st = PINEMSource(g_quantum=g, n_sidebands=ns, n_fock=nf).exact_joint(n_steps=20)
    T = st.tensor()                                                           # rows: electron index, ns = zero loss
    amp = np.array([T[ns - n, n] for n in range(ns + 1)])
    assert np.max(np.abs(amp - np.diag(joint_amplitudes(-1j * np.conj(g), ns)))) < 1e-10
    J = np.abs(T[ns::-1, :ns + 1]) ** 2                                       # rows: quanta lost
    assert np.max(np.abs(J - electron_photon_joint(g, ns))) < 1e-12
    pn = np.real(np.diag(st.reduced_field_dm()))
    k = np.arange(nf)
    assert abs((pn @ (k * (k - 1))) / (pn @ k) ** 2 - unheralded_statistics(g, ns)["g2"]) < 1e-9
    her = heralded_photon_statistics(st, 1, ns, nf)
    assert abs(her["car"] / coincidence_to_accidental(g, 1, ns) - 1) < 1e-10
    k = np.arange(ns + 1)
    cross = np.sum(J * np.outer(k, k)) / ((J.sum(1) @ k) * (J.sum(0) @ k))
    assert abs(cross - electron_photon_correlation(g, ns)["g2_cross"]) < 1e-9
    gq, ne, nph = 0.5 - 0.3j, 16, 18
    q = QPinemInteraction(gq, n_electron=ne, n_photon=nph)
    vac = qt.basis(nph, 0)
    P = q.sideband_probabilities(vac)                                         # k = -ne..ne, losses at k < 0
    assert np.max(np.abs(P[ne::-1] - loss_distribution(gq, ne))) < 1e-12 and P[ne + 1:].sum() < 1e-14
    out = q.scatter(vac).full().ravel().reshape(2 * ne + 1, nph)
    amp = np.array([out[ne - n, n] for n in range(ne + 1)])
    assert np.max(np.abs(amp - np.diag(joint_amplitudes(-np.conj(gq), ne)))) < 1e-10
    h = q.heralded_photon_state(vac, -2)
    assert abs(qt.expect(qt.num(nph), h) - 2) < 1e-10                        # the heralded Fock state |2>
