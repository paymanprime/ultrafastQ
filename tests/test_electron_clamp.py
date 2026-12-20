"""The electron clamp (orbit model with depletion weights)."""
import numpy as np

from ultrafastq.semiclassical.sfa_photoelectrons import classical_cutoffs
from ultrafastq.strong_field.electron_clamp import (
    cutoff_orbits,
    electron_clamp_factor,
    end_half,
    orbit_electron_spectrum,
    single_shot_end,
)

W, NC, IP = 0.057, 8, 0.5


def test_orbits_reproduce_the_classical_cutoff_of_the_pulse():
    orb = cutoff_orbits(W, NC, 400)
    up = 1.0 / (4 * W**2)                                                       # unit field
    assert abs(orb["e"].max() / up - classical_cutoffs(orb["E_unit"], orb["t"], omega=W, interpolate=True)["rescattered_end"] / up) < 1e-9
    assert np.all(orb["kappa"] > 0) and np.all(orb["t_return"] > orb["t_birth"])
    isat = 3.28e14
    assert np.isfinite(single_shot_end(orb, 0.5 * isat, IP, 3 * 0.35 * isat / 3.50944758e16 / (4 * W**2)))   # the grid reaches the tail


def test_the_tail_of_a_half_cycle_is_the_squared_airy_function():
    """The weights s_j are probabilities, so beyond its cutoff a half-cycle's contribution falls as the squared Airy
    function of xi = (E - E_j - 0.538 Ip)/dE_j, exp(-(4/3) xi^1.5): from xi = 2 to 4 it falls as Ai(xi)^2 sqrt(xi) does
    (within 5 %, the next term of the asymptotic series), and the end of a shot with one half-cycle, 2.5 decades below
    its plateau, lies (0.75 x 2.5 ln 10)^(2/3) = 2.65 tail widths beyond the cutoff."""
    from scipy.special import airy
    orb = cutoff_orbits(W, NC, 400)
    j = int(np.argmax(orb["e"]))
    intensity = 3.28e14
    e0sq = intensity / 3.50944758e16
    cut, dE = orb["e"][j] * e0sq + 0.538 * IP, (orb["kappa"][j] * e0sq / 2) ** (1 / 3)
    w = np.zeros(orb["e"].size)
    w[j] = 1.0
    S = orbit_electron_spectrum(orb, intensity, IP, cut + np.array([0.0, 2.0, 4.0]) * dE, weights=w)
    assert S[0] == 1.0 and abs(np.log(S[1]) / (-(4 / 3) * 2**1.5) - 1) < 1e-12
    ai = airy(np.array([2.0, 4.0]))[0] ** 2 * np.sqrt([2.0, 4.0])
    assert abs((S[2] / S[1]) / (ai[1] / ai[0]) - 1) < 0.05
    en = np.linspace(0.0, cut + 12 * dE, 4000)
    end = end_half(en, orbit_electron_spectrum(orb, intensity, IP, en, weights=w))
    assert abs((end - cut) / dE - (0.75 * 2.5 * np.log(10)) ** (2 / 3)) < 0.02


def test_coherent_limit_and_quadrature():
    coh = electron_clamp_factor(IP, W, NC, "adk", coherent=True)
    for x, v in coh["c_e"].items():
        assert abs(v["c_e"] - x) < 1e-4                         # one shot at the mean (the inversion interpolates a 300-point grid)
    a = electron_clamp_factor(IP, W, NC, "adk", n_nodes=400)
    b = electron_clamp_factor(IP, W, NC, "adk", n_nodes=1600)
    for x in (0.35, 0.5):
        assert abs(a["c_e"][x]["c_e"] / b["c_e"][x]["c_e"] - 1) < 0.01


def test_the_electron_clamp_is_partial():
    dep = electron_clamp_factor(IP, W, NC, "adk", n_nodes=400)
    free = electron_clamp_factor(IP, W, NC, "adk", n_nodes=400, depletion=False)
    assert dep["c_e"][0.35]["c_e"] / free["c_e"][0.35]["c_e"] < 0.6              # depletion clamps the extension
    assert dep["c_e"][0.5]["c_e"] / dep["c_e"][0.35]["c_e"] > 1.2                # but c_e still grows with <I>/I_sat
    m4 = electron_clamp_factor(IP, W, NC, "adk", n_nodes=400, n_modes=4.0)
    assert m4["level"] < dep["level"]                                             # fewer fluctuations, less extension
