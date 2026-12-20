"""PPT ionization rates, saturation and the validity diagnostics used for quantum-light ionization."""
import numpy as np

from ultrafastq.strong_field.ionization_rates import (
    AU_INTENSITY_W_CM2,
    RateTable,
    adk_rate,
    barrier_suppression_field,
    effective_intensity_ratio,
    ensemble_probability,
    keldysh_parameter,
    ppt_rate,
    probability_enhancement,
    pulse_probability,
    saturation_intensity,
    tail_fraction,
    validity_map,
)


def test_limits():
    assert abs(ppt_rate(0.06, 0.0003, 0.5) / adk_rate(0.06, 0.5) - 1) < 1e-3
    assert abs(ppt_rate(0.06, 0.0003, 0.5, channel_sum="ppt") / adk_rate(0.06, 0.5) - 1) < 1e-3
    assert abs(keldysh_parameter(0.057, 0.057, 0.5) - 1.0) < 1e-12
    assert abs(barrier_suppression_field(0.5) - 0.0625) < 1e-15 and abs(barrier_suppression_field(2.0, 2.0) - 0.5) < 1e-15


def _ppt_reference(e, omega, ip, offset):
    """The cycle-averaged rate of Perelomov, Popov and Terent'ev for a 1s level of binding energy ``ip`` (Z = 1),
    written out term by term: the kernel w_0(x) = (x/2) int_0^1 exp(-x^2 t)/sqrt(1 - t) dt by quadrature and the
    channel sum over the integers n >= nu with the arguments n - nu (``offset=True``, the published sum) or
    n - ceil(nu) (``offset=False``, the sum taken from the next integer threshold)."""
    from math import gamma

    from scipy.integrate import quad

    def w0(x):
        return x * quad(lambda s: np.exp(-x * x * (1 - s * s)), 0.0, 1.0, epsabs=0, epsrel=1e-13)[0] if x > 0 else 0.0

    kappa = np.sqrt(2 * ip)
    n_star = 1.0 / kappa
    c2 = 2 ** (2 * n_star) / (n_star * gamma(2 * n_star))
    gam = omega * kappa / e
    nu = (ip + e * e / (4 * omega**2)) / omega
    alpha = 2 * (np.arcsinh(gam) - gam / np.sqrt(1 + gam**2))
    beta = 2 * gam / np.sqrt(1 + gam**2)
    g = 1.5 / gam * ((1 + 0.5 / gam**2) * np.arcsinh(gam) - np.sqrt(1 + gam**2) / (2 * gam))
    first = int(np.floor(nu)) + 1
    start = first - nu if offset else 0.0
    total = sum(np.exp(-alpha * (start + j)) * w0(np.sqrt(beta * (start + j))) for j in range(int(60 / alpha) + 200))
    a0 = 4 / np.sqrt(3 * np.pi) * gam**2 / (1 + gam**2) * total
    return (c2 * ip * np.sqrt(6 / np.pi) * (2 * kappa**3 / e) ** (2 * n_star - 1.5) * (1 + gam**2) ** 0.75 * a0
            * np.exp(-2 * kappa**3 / (3 * e) * g))


def test_ppt_channel_sums_against_the_published_formula():
    """``channel_sum="ppt"`` is the published sum with the fractional offset of the threshold nu = (I_p + U_p)/omega,
    and the default is the sum taken from the next integer threshold, each against a term-by-term evaluation with the
    kernel by quadrature (hydrogen, 800 nm, 5e13 and 1e14 W/cm^2: nu = 10.69 and 12.62; helium at 5e13 W/cm^2).  At
    these thresholds the published sum is 1.87 and 1.41 times the default; at a channel closing (nu an integer) the two
    agree, and the default is the minimum of the published sum over a closing period."""
    w = 0.057
    for intensity, ip, ratio in ((5e13, 0.5, 1.8656), (1e14, 0.5, 1.4088), (5e13, 0.9036, None)):
        e = np.sqrt(intensity / AU_INTENSITY_W_CM2)
        full, closing = ppt_rate(e, w, ip, channel_sum="ppt"), ppt_rate(e, w, ip)
        assert abs(full / _ppt_reference(e, w, ip, True) - 1) < 1e-10
        assert abs(closing / _ppt_reference(e, w, ip, False) - 1) < 1e-10
        if ratio is not None:
            assert abs(full / closing / ratio - 1) < 1e-3
    e12 = np.sqrt(4 * w * w * (12 * w - 0.5))                                    # nu = 12: a channel closing
    assert abs(ppt_rate(e12, w, 0.5, channel_sum="ppt") / ppt_rate(e12, w, 0.5) - 1) < 1e-9
    nus = 12 + np.linspace(0.02, 0.98, 25)
    fields = np.sqrt(4 * w * w * (nus * w - 0.5))
    r = ppt_rate(fields, w, 0.5, channel_sum="ppt") / ppt_rate(fields, w, 0.5)
    assert np.all(r > 1.0) and 1.3 < r.max() < 1.5


def test_ppt_rate_is_the_rate_of_an_s_level():
    """An s level has m = 0 alone: another m, or an unknown channel sum, is refused."""
    import pytest
    with pytest.raises(ValueError, match="s level"):
        ppt_rate(0.05, 0.057, 0.5, m=1)
    with pytest.raises(ValueError, match="channel_sum"):
        ppt_rate(0.05, 0.057, 0.5, channel_sum="rounded")


def test_saturation_and_tails():
    tab = RateTable(0.057, 0.9036)
    p = pulse_probability(np.array([1e-4, 1e-2, 1.0]), tab)
    assert np.all((p >= 0) & (p <= 1)) and p[0] < p[1] < p[2] and p[2] > 0.999
    s50 = saturation_intensity(tab, 30.0, 0.5)
    assert abs(pulse_probability(s50, tab) - 0.5) < 1e-6
    assert abs(tail_fraction(2.0, "thermal") - np.exp(-2.0)) < 1e-15
    from scipy.special import erfc
    assert abs(tail_fraction(3.0, "bsv", 1) - erfc(np.sqrt(1.5))) < 1e-12


def test_rate_table_continues_as_a_power_law_outside_its_grid():
    """Outside its grid the table continues in log-log with its slope at that end, so a weaker shot ionizes less: a
    decade below the lower edge (3.5e11 W/cm^2) the rate of hydrogen stays within 15 % of ppt_rate, the probability of
    sodium at 1580 nm falls steeply with the intensity below the edge, four-mode BSV at a mean of 1e11 W/cm^2 gains
    more than tenfold over a coherent pulse, and the ensemble reports the share of shots whose peak lies below the
    grid (99 % there)."""
    tab = RateTable(0.057, 0.5)
    edge, top = np.exp(tab.log_i[0]), np.exp(tab.log_i[-1])
    assert abs(tab(edge) / ppt_rate(np.sqrt(edge), 0.057, 0.5) - 1) < 1e-9
    assert abs(tab(0.1 * edge) / ppt_rate(np.sqrt(0.1 * edge), 0.057, 0.5) - 1) < 0.15
    assert tab(0.0) == 0.0 and tab(2.0 * top) != tab(top)
    assert tab.outside([0.5 * edge, 2.0 * edge, 2.0 * top, 0.5 * top]) == (0.25, 0.25)
    sodium = RateTable(45.5633525 / 1580.0, 5.139 / 27.211386)
    p = pulse_probability(np.array([3e11, 1e11, 3e10]) / AU_INTENSITY_W_CM2, sodium)
    assert p[0] > 100 * p[1] > 1e4 * p[2] > 0
    e = probability_enhancement(1e11 / AU_INTENSITY_W_CM2, "bsv", sodium, modes=4.0, n=40000)
    assert 10 < e["enhancement"] < 200 and 0.98 < e["fraction_below_table"] < 1.0 and e["fraction_above_table"] == 0.0


def test_ensembles_and_validity():
    tab = RateTable(0.057, 0.9036)
    mean = 5e13 / AU_INTENSITY_W_CM2
    e = probability_enhancement(mean, "bsv", tab, n=40000)
    assert e["enhancement"] > 1e3 and e["ionization_share_above_bsi"] < 0.1 and e["valid"]
    q = ensemble_probability(mean, "coherent", tab, n=10)
    assert abs(q["probability"] - pulse_probability(mean, tab)) < 1e-12 and q["fraction_above_bsi"] == 0.0
    assert effective_intensity_ratio(mean, "thermal", tab, n=40000) > 3
    vm = validity_map([1e-3, 3e-3], tab, n=20000)
    assert vm["keldysh"][0] > vm["keldysh"][1] and np.all(vm["field_over_bsi"] < 1)
