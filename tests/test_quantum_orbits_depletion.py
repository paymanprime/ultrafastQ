"""Quantum orbits for sin^2 pulses with depletion
(``semiclassical.quantum_orbit_sfa``): the closed-form pulse, the complex births, the branches and the spectrum against
the grid SFA with the same bound state."""
import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from ultrafastq.semiclassical.quantum_orbit_sfa import (
    QuantumOrbitJet,
    SinSquaredPulse,
    _smoothstep,
    quantum_orbit_births,
    quantum_orbit_dipole_response,
)
from ultrafastq.semiclassical.sfa import peak_envelope_cutoff, sfa_dipole_response, spectrum_cutoff
from ultrafastq.utils import intensity_wcm2_to_E0_au

W, IP = 0.057, 0.5


@pytest.mark.parametrize("cep", [0.0, 0.7])
def test_closed_form_pulse_is_the_sin2_field_and_its_integrals(cep):
    E0, T_end = 0.06, 8 * 2 * np.pi / W
    p = SinSquaredPulse(E0, W, T_end, cep)
    t = np.linspace(0.0, T_end, 400001)
    E = E0 * np.sin(np.pi * t / T_end) ** 2 * np.cos(W * t + cep)
    assert np.max(np.abs(p.E(t) - E)) < 1e-14
    A = -cumulative_trapezoid(E, t, initial=0.0)
    assert np.max(np.abs(p.A(t) - A)) < 1e-8 * np.max(np.abs(A))          # the trapezoid error of the reference: 1e-9
    al = cumulative_trapezoid(p.A(t), t, initial=0.0)
    assert np.max(np.abs(p.alpha(t) - al)) < 1e-8 * np.max(np.abs(al))
    a2 = cumulative_trapezoid(p.A(t) ** 2, t, initial=0.0)
    assert np.max(np.abs(p.intA2(t) - a2)) < 1e-8 * np.max(np.abs(a2))
    z = 1234.5 + 21.0j                                      # analytic continuation: dA/dt = -E at a complex time
    h = 1e-4
    assert abs((p.A(z + h) - p.A(z - h)) / (2 * h) + p.E(z)) < 1e-7 * abs(p.E(z))


def test_births_solve_the_tunnelling_saddle_equation():
    E0, nc = intensity_wcm2_to_E0_au(2e14), 8
    T_end = nc * 2 * np.pi / W
    p = SinSquaredPulse(E0, W, T_end)
    t = np.linspace(0.0, T_end, nc * 200)
    b = quantum_orbit_births(p, t, IP, W)
    ok = b["converged"]
    assert ok.mean() > 0.99 and np.all(b["residual"][ok] < 1e-9) and np.all(b["t_birth"][ok].imag > 0)
    tt, tp = t[b["row"]], b["t_birth_classical"]
    v_cl = -(p.alpha(tt) - p.alpha(tp)) / (tt - tp) + p.A(tp)          # classical births: zero velocity at birth
    assert np.max(np.abs(v_cl)) < 1e-9
    assert set(np.unique(b["rank"])) <= {1, 2, 3}


def test_smoothstep_is_a_smooth_partition_of_unity():
    x = np.linspace(-0.5, 1.5, 2001)
    s = _smoothstep(x)
    assert s[0] == 0.0 and s[-1] == 1.0 and np.all(np.diff(s) >= 0)
    assert np.max(np.abs(s + _smoothstep(1.0 - x) - 1.0)) < 1e-15


def test_short_and_long_branches_add_to_all():
    E0 = intensity_wcm2_to_E0_au(2e14)
    rs = {br: quantum_orbit_dipole_response(E0, W, IP, n_cycles=8, pts_per_cycle=200, depletion=True, branch=br)
          for br in ("all", "short", "long")}
    tot = rs["all"]["amplitude"]
    assert np.max(np.abs(rs["short"]["amplitude"] + rs["long"]["amplitude"] - tot)) < 1e-12 * np.max(np.abs(tot))
    with pytest.raises(ValueError):
        quantum_orbit_dipole_response(E0, W, IP, n_cycles=8, branch="middle")


@pytest.mark.parametrize("depletion", [True, False])
def test_quantum_orbits_reproduce_the_grid_sfa(depletion):
    """The odd-harmonic peaks from H19 to the cutoff and the -25 dB ends against the grid SFA with the same (Gaussian)
    bound state, 8 cycles at 2e14 W/cm^2: the stationary phase in the birth time leaves a uniform offset (about +0.15
    decades) and a shape within 0.15 decades rms about it; the ends agree within a few tenths of an order (the record
    quantum_orbits holds 8-100 cycles, 800 and 1600 nm).  H13-H17 need the second returns (returns=2)."""
    E0 = intensity_wcm2_to_E0_au(2e14)
    Nc = (IP + 3.17 * E0**2 / (4 * W**2)) / W
    band = (11.0, Nc)
    q = quantum_orbit_dipole_response(E0, W, IP, n_cycles=8, pts_per_cycle=200, depletion=depletion)
    g = sfa_dipole_response(E0, W, IP, n_cycles=8, pts_per_cycle=200, depletion=depletion, matrix_element="gaussian")
    odd = np.arange(19, int(Nc) + 1, 2)

    def peaks(r):
        return np.array([r["spectrum"][(r["harmonics"] > o - 0.5) & (r["harmonics"] < o + 0.5)].max() for o in odd])
    lr = np.log10(peaks(q) / peaks(g))
    shape = np.sqrt(np.mean((lr - lr.mean()) ** 2))
    d_env = abs(peak_envelope_cutoff(q["harmonics"], q["spectrum"], plateau_band=band)
                - peak_envelope_cutoff(g["harmonics"], g["spectrum"], plateau_band=band))
    d_med = abs(spectrum_cutoff(q["harmonics"], q["spectrum"], plateau_band=band)
                - spectrum_cutoff(g["harmonics"], g["spectrum"], plateau_band=band))
    assert abs(lr.mean()) < 0.25 and shape < 0.15 and d_env < 0.3 and d_med < 0.5
    assert q["orbits"]["n_unconverged"] <= 0.01 * q["orbits"]["n_orbits"]


def test_quantum_orbit_jet_is_a_medium():
    jet = QuantumOrbitJet(depletion=False)
    r = jet.response(intensity_wcm2_to_E0_au(1.5e14), W, n_cycles=8, pts_per_cycle=200)
    assert {"harmonics", "spectrum", "amplitude", "families"} <= set(r) and r["branch"] == "all"
    with pytest.raises(ValueError):
        jet.response(0.05, W, field_fn=lambda t: 0.05 * np.cos(W * t))
    with pytest.raises(ValueError):
        QuantumOrbitJet(branch="middle")


def test_branch_set_shares_one_orbit_computation():
    E0 = intensity_wcm2_to_E0_au(2e14)
    kw = dict(n_cycles=8, pts_per_cycle=200, depletion=True, split_width=0.02)        # the medium's split width
    many = quantum_orbit_dipole_response(E0, W, IP, branch=("all", "short", "long"), **kw)
    one = quantum_orbit_dipole_response(E0, W, IP, branch="long", **kw)
    assert np.array_equal(many["long"]["amplitude"], one["amplitude"])
    jets = QuantumOrbitJet.branch_set(("all", "short"), depletion=True)
    a = jets["short"].response(E0, W, n_cycles=8, pts_per_cycle=200)
    assert len(jets["all"]._shared[1]["all"]) == 1                 # the other branch is kept until asked for
    b = jets["all"].response(E0, W, n_cycles=8, pts_per_cycle=200)
    assert len(jets["all"]._shared[1]["all"]) == 0 and np.array_equal(b["spectrum"], many["all"]["spectrum"])
    assert np.array_equal(a["spectrum"], many["short"]["spectrum"])
