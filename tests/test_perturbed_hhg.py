"""Weak fields perturbing high-harmonic generation: the grid expansion of
:mod:`ultrafastq.semiclassical.perturbed_hhg` against the direct periodic SFA, the inversion selection rule, the
spectrometer model, the edge-safe orbit partition and the stationary-phase train."""
import numpy as np
import pytest

from ultrafastq.semiclassical.perturbed_hhg import (
    AU_EV,
    binned_intensities,
    line_amplitudes,
    orbit_response,
    periodic_response,
    periodic_sfa_lines,
    periodic_train_lines,
    response_lines,
    track_orbits,
)
from ultrafastq.semiclassical.sfa import orbit_partition, periodic_sfa_amplitudes

AU_AS = 24.18884326585747
IP_KR = 0.5145


def _kr800():
    E0 = np.sqrt(1e14 / 3.50944758e16)
    w = 1.5498 / AU_EV
    part = orbit_partition(w, Ip=IP_KR, E0=E0)
    return E0, w, part


@pytest.fixture(scope="module")
def commensurate():
    """Kr, 800 nm, 1e14 W/cm^2, weak fields at 0.6 and 0.4 of the driver (the field repeats after five cycles)."""
    E0, w, part = _kr800()
    ws, wi = 0.6 * w, 0.4 * w
    kw = {"excursion_weight": part["short"], "tau_max": part["tau_max_short"]}
    out = {"E0": E0, "w": w, "ws": ws, "wi": wi, "kw": kw}
    for K in (2, 3):
        pr = periodic_response(E0, w, IP_KR, [ws, wi], max_order=K, **kw)
        out[K] = response_lines(pr, 14.9, 19.1, names=["s", "i"])
    out["eikonal"] = response_lines(periodic_response(E0, w, IP_KR, [ws, wi], max_order=2, terms="eikonal", **kw),
                                    14.9, 19.1, names=["s", "i"])
    return out


def _errors(c, lines, amp, max_order=None):
    eps = np.array([[amp * np.exp(0.3j), 0.8 * amp * np.exp(-1.1j)]])
    la = line_amplitudes(lines, [c["ws"], c["wi"]], eps, max_order=max_order)
    ref = periodic_sfa_lines(c["E0"], c["w"], IP_KR, [(eps[0, 0], c["ws"]), (eps[0, 1], c["wi"])], 5, la["q"], **c["kw"])
    return la, np.abs(la["amplitudes"][0, 0] / ref - 1)


def test_zero_field_lines_equal_the_periodic_sfa():
    E0, w, part = _kr800()
    kw = {"excursion_weight": part["short"], "tau_max": part["tau_max_short"]}
    pr = periodic_response(E0, w, IP_KR, [0.3 * w], max_order=0, **kw)
    lines = [ln for ln in response_lines(pr, 14.5, 19.5) if ln["order"] == 0]
    ref = periodic_sfa_amplitudes(E0, w, IP_KR, [ln["n"] for ln in lines], pts_per_cycle=256, **kw)
    assert np.max(np.abs(np.array([ln["coef"] for ln in lines]) / ref - 1)) < 1e-10


def test_expansion_is_exact_to_the_kept_order(commensurate):
    """Third order: the first-order lines agree with the direct SFA to the fifth order (2e-4 at |eps| = 1e-4); second
    order: every line to the next order, the error scaling as |eps|^2."""
    la, err3 = _errors(commensurate, commensurate[3], 1e-4)
    first = la["orders"] == 1
    assert first.sum() >= 8 and err3[first].max() < 1e-3
    la2, e1 = _errors(commensurate, commensurate[2], 1e-4)
    _, e2 = _errors(commensurate, commensurate[2], 2e-4)
    keep = np.array([o in (1, 2) for o in la2["orders"]]) & np.array(["pair" in g or g in ("s", "i") for g in la2["groups"]])
    assert e1[keep].max() < 2e-2
    ratio = e2[keep] / e1[keep]
    assert np.all((ratio > 3.0) & (ratio < 5.0))          # the residual is the next order: |eps|^2


def test_the_action_alone_misses_the_lines(commensurate):
    """The eikonal (action-only) expansion: several per cent on the first-order lines (the momentum shifts in the
    matrix elements are most of the difference)."""
    la, err = _errors(commensurate, commensurate["eikonal"], 1e-4)
    first = np.array([g in ("s", "i") for g in la["groups"]])
    assert err[first].min() > 0.03


def test_selection_rule_and_groups():
    E0, w, part = _kr800()
    pr = periodic_response(E0, w, IP_KR, [0.6 * w, 0.4 * w], max_order=2, excursion_weight=part["short"],
                           tau_max=part["tau_max_short"])
    allowed = response_lines(pr, 14.9, 19.1, names=["s", "i"])
    every = response_lines(pr, 14.9, 19.1, names=["s", "i"], selection=False)
    big = max(abs(ln["coef"]) for ln in allowed if ln["order"] == 1)
    forbidden = [ln for ln in every if (ln["n"] + ln["order"]) % 2 == 0]
    assert forbidden and max(abs(ln["coef"]) for ln in forbidden) < 1e-9 * big
    pairs = [ln for ln in allowed if ln["group"] == "pair"]
    assert pairs and all(abs(ln["q"] - round(ln["q"])) < 1e-9 and round(ln["q"]) % 2 == 0 for ln in pairs)


def test_binned_intensities_interfere_by_overlap():
    q = np.array([1.0, 1.0, 1.5, 3.0])
    a = np.array([[1.0, 1j, 1.0, 2.0]])
    np.testing.assert_allclose(binned_intensities(q, a, [0.5, 2.0, 4.0]), [[3.0, 4.0]])
    near = binned_intensities(np.array([1.0, 1.0 + 1e-3]), np.array([[1.0, -1.0]]), [0.5, 1.5], width=0.02)
    assert near[0, 0] < 1e-3                                # nearly one frequency: they cancel
    np.testing.assert_allclose(binned_intensities(q, a, np.array([[0.9, 1.1], [2.9, 3.1]])), [[2.0, 4.0]])


def test_edge_safe_partition_follows_the_orbits():
    """The error-function partition (Ip and E0 given) keeps its edge below the tunnelling factor: the grid's group
    delay of the short orbits follows their recombination times, while the fixed-width tanh partition does not at
    1200 nm and 1e14 W/cm^2 (its edge outweighs the orbits)."""
    E0 = np.sqrt(1e14 / 3.50944758e16)
    w = 1239.84193 / 1200 / AU_EV
    T2 = np.pi / w
    orders = [26, 32, 38]
    trec = np.array([o["t_rec"].real for o in track_orbits(E0, w, IP_KR, orders, "short")])

    def group_delay(part, tau_max):
        pr = periodic_response(E0, w, IP_KR, [0.3 * w], max_order=0, excursion_weight=part["short"], tau_max=tau_max,
                               pts_per_cycle=512, n_tau=2400)
        c = {ln["n"]: ln["coef"] for ln in response_lines(pr, 20.0, 45.0)}
        return np.array([np.angle(c[n + 1] / c[n - 1]) / (2 * w) for n in orders])

    def miss(gd):
        d = np.mod(gd - trec + T2 / 2, T2) - T2 / 2          # difference modulo the half period
        return np.abs(d).max() * AU_AS

    new = orbit_partition(w, Ip=IP_KR, E0=E0)
    assert new["shape"] == "erf" and 0.03 < new["width"] < 0.12
    assert miss(group_delay(new, new["tau_max_short"])) < 60.0
    tanh = orbit_partition(w)
    assert miss(group_delay(tanh, None)) > 300.0


def test_stationary_phase_train_at_long_wavelength():
    """The flat-train lines of the perturbed quantum orbits against the action-only grid expansion where the saddles
    are isolated (Kr, 1600 nm, U_p/omega = 31): odd harmonics to 6 % and 0.02 rad, first-order sidebands to 20 % and
    0.1 rad."""
    E0 = np.sqrt(1e14 / 3.50944758e16)
    w = 1239.84193 / 1600 / AU_EV
    part = orbit_partition(w, Ip=IP_KR, E0=E0)
    ws, wi = 0.6 * w, 0.4 * w
    eps = np.array([1e-4 * np.exp(0.3j), 0.8e-4 * np.exp(-1.1j)])
    pr = periodic_response(E0, w, IP_KR, [ws, wi], max_order=1, terms="eikonal", excursion_weight=part["short"],
                           tau_max=part["tau_max_short"], pts_per_cycle=256, n_tau=2000)
    la = line_amplitudes(response_lines(pr, 40.9, 45.1, names=["s", "i"]), [ws, wi], eps[None, :], max_order=1)
    spa = periodic_train_lines(orbit_response(E0, w, IP_KR, la["q"], [ws, wi]), eps, 5)
    r = spa / la["amplitudes"][0, 0]
    odd = np.array([g == "odd" for g in la["groups"]])
    assert np.all(np.abs(np.abs(r[odd]) - 1) < 0.06) and np.all(np.abs(np.angle(r[odd])) < 0.02)
    assert np.all(np.abs(np.abs(r[~odd]) - 1) < 0.2) and np.all(np.abs(np.angle(r[~odd])) < 0.1)
