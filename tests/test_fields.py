# SPDX-License-Identifier: MIT
"""The field object: round trips with the drivers, the phase-space and multimode Gaussian states, the
spectra, SI units and the temporal modes; propagation along exact and tangent maps."""
import numpy as np
import pytest

from ultrafastq.drivers.sources import BSVDriver, CoherentDriver, ThermalDriver
from ultrafastq.fields import FieldObject, NonGaussianPart, from_driver, from_mode_state
from ultrafastq.phasespace import GaussianState, from_quadratures, squeezed_vacuum

OMEGA, E0 = 0.057, 0.05


def _close_states(a, b, tol=1e-12):
    return (np.allclose(a.mu, b.mu, atol=tol) and np.allclose(a.N, b.N, atol=tol * max(1.0, np.abs(a.N).max()))
            and np.allclose(a.Mm, b.Mm, atol=tol * max(1.0, np.abs(a.Mm).max())))


@pytest.mark.parametrize("driver", [CoherentDriver(), ThermalDriver(), BSVDriver(n_modes=3)])
def test_driver_round_trip_through_the_field_object(driver):
    st = driver.phase_space(E0, OMEGA, n_cycles=4.0, nbar=1e6, cep=0.3)
    fo = from_driver(driver, E0, OMEGA, n_t=1501, n_cycles=4.0, nbar=1e6, cep=0.3)
    back = fo.phase_space()
    assert _close_states(back, st)
    rng = np.random.default_rng(1)
    alpha = st.sample("W", 4, rng=rng)
    for a in alpha:
        ref = st.field_map.field_fn(a)(fo.t)
        assert np.allclose(fo.field(a), ref, atol=1e-13 * max(1.0, np.abs(ref).max()))
        assert np.allclose(back.field_map.field_fn(a)(fo.t), ref, atol=1e-13 * max(1.0, np.abs(ref).max()))


def test_multimode_gaussian_round_trip_and_covariance():
    fo = from_driver(BSVDriver(n_modes=4), E0, OMEGA, n_t=801, n_cycles=4.0, nbar=1e4)
    mg = fo.to_multimode_gaussian()
    assert _close_states(from_quadratures(mg.mean, mg.cov), fo.state)
    C = fo.covariance("W")
    assert np.allclose(C, C.T) and np.linalg.eigvalsh(C).min() > -1e-10 * np.abs(C).max()
    assert np.allclose(np.diag(C), fo.variance("W"))
    # P and W differ by the vacuum share sum_k eps_k^2 u_k(t) u_k(t') cos(theta - theta'), on the diagonal sum eps^2 u^2
    vac = np.sum((fo.eps[:, None] * fo.envelopes) ** 2, axis=0)
    assert np.allclose(fo.variance("W") - fo.variance("P"), vac, rtol=1e-10, atol=1e-30)
    s = fo.sample(20000, "W", rng=2)
    assert np.allclose(s.var(axis=0)[::50], fo.variance("W")[::50], rtol=0.06, atol=1e-6 * fo.variance("W").max())


def test_spectrum_si_and_mode_spec_round_trips():
    t = np.linspace(-200.0, 600.0, 2048)
    env = np.exp(-((t - 200.0) / 60.0) ** 2)
    st = squeezed_vacuum(0.7)
    st = GaussianState(np.array([30.0 + 5.0j]), st.N, st.Mm)
    fo = from_mode_state(t, st, env[None, :], [1e-3], OMEGA, cep=0.4)
    w, s = fo.spectrum()
    assert np.allclose(fo.field_from_spectrum(s), fo.carrier, atol=1e-14 * np.abs(fo.carrier).max())
    k = int(np.argmax(np.abs(s)))
    assert abs(abs(w[k]) - OMEGA) < 2 * (w[1] - w[0])
    back = FieldObject.from_si(fo.to_si())
    assert np.allclose(back.carrier, fo.carrier, rtol=1e-14) and np.allclose(back.patterns, fo.patterns, rtol=1e-14)
    assert np.allclose(back.t, fo.t, rtol=1e-14) and abs(back.omega - fo.omega) < 1e-15
    spec = fo.mode_spec()
    again = FieldObject.from_mode_spec(spec, t, st, OMEGA, cep=0.4)
    assert np.allclose(again.patterns, fo.patterns, rtol=0, atol=1e-15)
    from ultrafastq.modes.temporal import hermite_gauss_modes
    hg = [m.with_basis("hermite_gauss") for m in hermite_gauss_modes(t, 200.0, 40.0, 3)]
    stg = from_quadratures(np.zeros(6), np.eye(6) / 2)
    f3 = FieldObject.from_mode_spec([type(m)("time", m.label, m.center, m.width, "hermite_gauss") for m in hg], t, stg, OMEGA,
                                    eps=[1e-3] * 3)
    spec3 = f3.mode_spec()
    assert [m.basis for m in spec3] == ["hermite_gauss"] * 3 and spec3[0].center == 200.0 and spec3[0].width == 40.0
    f3b = FieldObject.from_mode_spec(spec3, t, stg, OMEGA)
    assert np.allclose(f3b.patterns, f3.patterns, atol=0)


def test_nongaussian_parts():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(5000, 2)) + 1j * rng.normal(size=(5000, 2)) + np.array([2.0, -1.0j])
    ng = NonGaussianPart("samples", a, representation="P")
    m = ng.moments()
    assert np.allclose(m["mu"], a.mean(axis=0))
    assert np.allclose(np.diag(m["N"]).real, np.var(a, axis=0) * 1.0, rtol=1e-12)
    # a Fock part: the cat (|a> + |-a>)/N of one mode, its moments against the closed form
    n_max, al = 30, 1.5
    from math import factorial
    n = np.arange(n_max + 1)
    coh = np.exp(-abs(al) ** 2 / 2) * al**n / np.sqrt([float(factorial(int(k))) for k in n])
    cat = coh + coh * (-1.0) ** n
    cat = cat / np.linalg.norm(cat)
    fock = NonGaussianPart("fock", modes=(0,), rho=np.outer(cat, cat.conj()), n_max=n_max)
    mf = fock.moments()
    assert abs(mf["mu"][0]) < 1e-12
    assert abs(mf["N"][0, 0] - al**2 * np.tanh(al**2)) < 1e-10 and abs(mf["M"][0, 0] - al**2) < 1e-10


def test_propagation_exact_and_tangent_maps():
    t = np.linspace(0.0, 800.0, 1024)
    env = np.sin(np.pi * t / 800.0) ** 2
    st = GaussianState(np.array([100.0]), np.array([[0.2]]), np.array([[0.1]]))
    fo = from_mode_state(t, st, env[None, :], [5e-4], OMEGA)
    w = fo.frequencies
    phase = np.exp(1j * 40.0 * w**2)             # a quadratic spectral phase: dispersion as a linear map

    def disperse(e):
        _, s = fo.spectrum(e)
        return fo.field_from_spectrum(s * phase)
    lin = fo.propagate(disperse, linear=True)
    tan = fo.propagate(disperse, linear=False)
    assert np.allclose(tan.patterns, lin.patterns, atol=1e-7 * np.abs(lin.patterns).max())
    D = np.array([disperse(e) for e in np.eye(t.size)]).T
    assert np.allclose(lin.covariance("W"), D @ fo.covariance("W") @ D.T, atol=1e-12 * np.abs(fo.covariance("W")).max())
    assert not lin.mode_form and lin.state is fo.state


def test_propagate_uppe_linear_in_argon_is_exact_and_matches_its_tangent():
    from ultrafastq.propagation.driver_rzt import Gas
    from ultrafastq.propagation.uppe import BORZSONYI_DENSITY
    t = np.linspace(-300.0, 1100.0, 2048)
    env = np.where((t > 0) & (t < 800.0), np.sin(np.pi * np.clip(t, 0, 800.0) / 800.0) ** 2, 0.0)
    st = GaussianState(np.array([1e3]), np.array([[3.0]]), np.array([[1.0]]))
    fo = from_mode_state(t, st, env[None, :], [2e-5], OMEGA)
    gas = Gas(n2=0.0, rho_nt=BORZSONYI_DENSITY, plasma=False, losses=False)
    out = fo.propagate_uppe(1e-3, gas, species="Ar", kerr=False, ionization=False, rtol=1e-10)
    tan = fo.propagate_uppe(1e-3, gas, linear=False, species="Ar", kerr=False, ionization=False, rtol=1e-10)
    assert np.allclose(tan.patterns, out.patterns, atol=1e-6 * np.abs(out.patterns).max())
    e_in = np.sum(fo.carrier**2)                 # the band of the UPPE (from omega0/4) drops a part of 2e-6 below it
    assert abs(np.sum(out.carrier**2) / e_in - 1) < 1e-5
