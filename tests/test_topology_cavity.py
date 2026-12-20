"""Photon-counting readout of band topology, and the one-sided cavity fed by
current fluctuations."""

import numpy as np
import pytest

from ultrafastq.hhg_click_statistics import (
    gaussian_counting_statistics,
    topological_photon_statistics,
    topology_counting_scan,
)
from ultrafastq.media import SSHChain
from ultrafastq.qed import gaussian_state_from_moments
from ultrafastq.theory import (
    HubbardHHG,
    cavity_kernel,
    cavity_purcell_scan,
    cavity_ull_state,
    hubbard_current_correlation,
    hubbard_quantum_state,
)

GRID = np.linspace(0.01, 0.3, 60)
KW = dict(coupling=1e-3, n_cycles=6, pts_per_cycle=80, gauge="length")


def test_counting_estimator_closed_forms():
    assert np.isclose(gaussian_counting_statistics(gaussian_state_from_moments(2.0 + 0j, 0.0, 0.0))["g2"], 1.0, atol=1e-12)
    for nb in (0.5, 2.0, 8.0):
        t = gaussian_counting_statistics(gaussian_state_from_moments(0.0, nb, 0.0))
        assert np.isclose(t["g2"], 2.0, atol=1e-9) and np.isclose(t["mandel_q"], nb, rtol=1e-9)
    for r in (0.4, 0.8):
        n = float(np.sinh(r) ** 2)
        s = gaussian_counting_statistics(gaussian_state_from_moments(0.0, n, float(np.sinh(r) * np.cosh(r))))
        assert np.isclose(s["g2"], 3.0 + 1.0 / n, rtol=1e-9)           # diverges as the mode darkens


def test_readout_carries_the_topological_invariant():
    topo = topological_photon_statistics(SSHChain(n_cells=6, v=0.06, w=0.10), 0.002, 0.02, GRID, **KW)
    triv = topological_photon_statistics(SSHChain(n_cells=6, v=0.10, w=0.06), 0.002, 0.02, GRID, **KW)
    assert topo["winding_number"] == 1 and triv["winding_number"] == 0
    assert topo["topological"] and not triv["topological"]
    assert np.isclose(abs(topo["zak_phase"]), np.pi) and np.isclose(triv["zak_phase"], 0.0)
    assert topo["photons_near_gap"] < 1e-4 and np.isfinite(topo["g2_near_gap"])   # dim modes: see the scan's scope


def test_counting_scan_is_a_flagged_diagnostic():
    sc = topology_counting_scan((6, 12), 0.002, 0.02, GRID, **KW)
    assert len(sc["rows"]) == 2 and "no claim" not in sc["scope"].lower()
    assert "window convention" in sc["scope"] and "coupling regime" in sc["scope"]
    for r in sc["rows"]:
        assert r["winding_topological"] == 1 and r["winding_trivial"] == 0
        assert isinstance(r["physical"], bool)
    assert sc["min_photons"] < 1e-4                                    # both phases are far below one photon here


def test_cavity_closed_limit_and_coherent_limit():
    m = HubbardHHG(L=4, t0=0.026, U=0.26)
    c = hubbard_current_correlation(m, 0.008, 0.005, n_cycles=3.0, omega_max=5 * 0.005)   # grid resolves Omega = 5 w
    Om = 5 * 0.005
    free = hubbard_quantum_state(m, 0.008, 0.005, np.array([Om]), coupling=1e-3, corr=c)
    cav = cavity_ull_state(c, Om, kappa=0.0, coupling=1e-3)
    assert cav["free_space"] and abs(free["n"][0] - cav["n"]) < 1e-12
    assert abs(free["min_variance"][0] - cav["min_variance"]) < 1e-12
    assert np.allclose(cavity_kernel(np.asarray(c["t"]), 0.0), 1.0)
    zero = dict(c)
    zero["C"] = np.zeros_like(np.asarray(c["C"]))
    z = cavity_ull_state(zero, Om, kappa=0.5, coupling=1e-3)
    assert abs(z["n"]) < 1e-15 and abs(z["m"]) < 1e-15 and np.isclose(z["min_variance"], 0.5)
    assert not z["squeezed"]                                            # squeezing comes from the material


def test_output_coupling_trade():
    """The trade is read on a grid that resolves the cavity memory 2/kappa: the
    frequency guard alone does not ensure it, and an unresolved kernel is
    excluded from the trends and reported through ``all_resolved``."""
    m = HubbardHHG(L=4, t0=0.026, U=0.26)
    c = hubbard_current_correlation(m, 0.008, 0.005, n_cycles=3.0, pts_per_cycle=120, omega_max=5 * 0.005)
    sc = cavity_purcell_scan(c, 5 * 0.005, (0.002, 0.004, 0.008, 0.016), coupling=1e-3)
    assert sc["all_resolved"] and np.all(sc["kernel_points"] >= 4.0)
    assert sc["monotone_decreasing"] and sc["flux_increasing"]
    assert np.all(sc["kappa"] * sc["intracavity_photons"] == pytest.approx(sc["output_flux"], rel=1e-12))
    coarse = cavity_purcell_scan(c, 5 * 0.005, (0.004, 0.25), coupling=1e-3)
    assert not coarse["all_resolved"] and coarse["n_resolved"] == 1 and not coarse["resolved"][-1]


def test_circular_selection_rule_and_helicity_zero_channel():
    """Single-colour circular quantum light: the classical rule q = nN +- 1, the helicity assignment, and the orders
    the fluctuations open, q = 3j: 3 and 9 on the hexagonal crystal, whose 6n orders and even orders stay dark."""
    from ultrafastq.chiral_qhhg import CIRCULAR_SELECTION_ORDER, circular_quantum_lines
    gr = circular_quantum_lines(q_max=14, rotational_order=CIRCULAR_SELECTION_ORDER["graphene"], variance=0.0)
    mo = circular_quantum_lines(q_max=14, rotational_order=CIRCULAR_SELECTION_ORDER["mos2"], variance=0.0)
    assert gr["allowed_classical"].tolist() == [1, 5, 7, 11, 13]
    assert mo["allowed_classical"].tolist() == [1, 2, 4, 5, 7, 8, 10, 11, 13, 14]
    assert gr["classical_limit_dark"] and mo["classical_limit_dark"]
    assert np.asarray(gr["helicity"])[np.asarray(gr["allowed"])].tolist() == [1, -1, 1, -1, 1]
    for v in (0.01, 0.04):
        d = circular_quantum_lines(q_max=14, rotational_order=6, variance=v)
        assert d["opened_orders"].tolist() == [3, 9] and np.array_equal(d["opened_line"], d["helicity_zero_line"])
        assert np.isclose(d["activated_intensity"], 2.0 * v)          # the two opened lines below q = 14
        assert np.all(d["intensity"][d["orders"] % 2 == 0] == 0.0)   # 6, 12 and every even order stay dark
        assert not d["classical_limit_dark"]
    assert circular_quantum_lines(q_max=14, rotational_order=3, variance=0.1)["opened_orders"].tolist() == [3, 6, 9, 12]
    with pytest.raises(ValueError):
        circular_quantum_lines(rotational_order=1)
    with pytest.raises(ValueError):
        circular_quantum_lines(variance=-0.1)


def test_circular_lines_follow_the_symmetry_engine_for_every_rotational_order():
    """The allowed and the opened lines are those of the photon-number lattice: one photon of the orthogonal circular
    polarization away from an allowed line, q = 3 (mod N) with the driver's helicity and q = -3 (mod N) with the
    opposite one; a two-fold crystal allows both helicities at every odd order, and no line opens for N = 2 or 4."""
    from ultrafastq.chiral_qhhg import circular_quantum_lines
    from ultrafastq.symmetry import FieldComponent, symmetry_from_field
    for N in range(2, 13):
        lines = circular_quantum_lines(q_max=30, rotational_order=N, variance=0.2)
        engine = symmetry_from_field([FieldComponent(1, +1)], crystal_order=N).allowed_orders(30)
        assert lines["allowed_classical"].tolist() == sorted(engine)
        for q, h, a, o in zip(lines["orders"].tolist(), lines["helicity"].tolist(), lines["allowed"], lines["opened_line"]):
            if a:
                assert h == (engine[q] or 0)                         # None (both helicities) is reported as 0
            elif o:
                plus, minus = q % N == 3 % N, q % N == (-3) % N
                assert (plus or minus) and h == (0 if plus and minus else (1 if plus else -1))
            else:
                assert h == 0 and q % N not in (3 % N, (-3) % N)
    assert np.all(circular_quantum_lines(8, rotational_order=2)["helicity"] == 0)
    assert not circular_quantum_lines(30, rotational_order=2, variance=0.2)["opened_line"].any()
    assert not circular_quantum_lines(30, rotational_order=4, variance=0.2)["opened_line"].any()
    five = circular_quantum_lines(10, rotational_order=5, variance=0.2)
    assert dict(zip(five["opened_orders"].tolist(), five["helicity"][five["opened_line"]].tolist())) == {2: -1, 3: 1, 7: -1, 8: 1}


def test_circular_lines_of_a_response_with_the_symmetry_of_a_hexagonal_crystal():
    """A response invariant under the rotation by 60 degrees, j = E + a |E|^2 E + b (E*)^5 + c E^7 + d E^8 E* + e (E*)^11
    in E = E_x + i E_y, under a circular field with a counter-rotating part delta: at delta = 0 it emits 1, 5, 7 and 11
    with the helicities of the rule; the part linear in delta adds the orders 3 and 9 with both helicities; no even
    order appears at any delta."""
    from ultrafastq.chiral_qhhg import circular_quantum_lines
    n = 128
    wt = 2 * np.pi * np.arange(n) / n

    def amplitude(delta):
        E = np.exp(1j * wt) + delta * np.exp(-1j * wt)
        j = (E + (0.7 - 0.2j) * np.abs(E) ** 2 * E + (0.3 + 0.5j) * np.conj(E) ** 5 + (0.2 - 0.4j) * E**7
             + (0.1 + 0.3j) * E**8 * np.conj(E) + (0.2 + 0.1j) * np.conj(E) ** 11)
        return np.fft.fft(j) / n                                  # e^{ikwt}: helicity +1 at k = q, -1 at k = -q

    def lines(a):
        return {(q, s) for q in range(1, 13) for s in (+1, -1) if abs(a[(s * q) % n]) > 1e-7}

    eps = 1e-5
    first = (np.abs(amplitude(eps) - amplitude(-eps)) + np.abs(amplitude(1j * eps) - amplitude(-1j * eps))) / (2 * eps)
    assert lines(amplitude(0.0)) == {(1, 1), (5, -1), (7, 1), (11, -1)}
    assert {q for q, _ in lines(first)} - {1, 5, 7, 11} == {3, 9}
    assert {(3, 1), (3, -1), (9, 1), (9, -1)} <= lines(first)
    assert all(q % 2 for q, _ in lines(amplitude(0.3 + 0.2j)))
    rule = circular_quantum_lines(q_max=12, rotational_order=6, variance=0.1)
    assert rule["allowed_classical"].tolist() == [1, 5, 7, 11] and rule["opened_orders"].tolist() == [3, 9]
    assert rule["helicity"][[2, 8]].tolist() == [0, 0]            # both helicities at the opened orders


def test_gaussian_builder_restores_uncertainty_with_exact_minimal_noise():
    """An indefinite second-order covariance (|m| > n + 1/2) is repaired with
    the exact minimal isotropic noise, never returned with a negative variance;
    a physical pair of moments is left untouched; the perturbative flag marks
    the regime in which V_min = 1/2 − g²(|m| − n) holds."""
    import numpy as np

    from ultrafastq.qed.current_correlation import gaussian_state_from_moments
    bad = gaussian_state_from_moments(0.0, 0.657, 7.676)
    assert bad["min_variance"] > 0 and not bad["physical_without_noise"] and bad["added_noise"] > 0
    lam = np.linalg.eigvalsh(bad["cov"])
    assert np.isclose(lam[0] * lam[1], 0.25, rtol=1e-9)            # exactly on the uncertainty bound
    good = gaussian_state_from_moments(0.3 + 0.1j, 0.02, 0.05)
    assert good["physical_without_noise"] and good["added_noise"] == 0.0 and good["second_order_small"]
    assert np.isclose(good["min_variance"], 0.5 + 0.02 - 0.05)
    assert not bad["second_order_small"]
