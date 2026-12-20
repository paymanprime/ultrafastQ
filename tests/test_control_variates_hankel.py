"""Control variates across levels, and the linear core of propagation: the quasi-discrete Hankel transform and
Gaussian beams."""
import numpy as np
import pytest

from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_control_variate
from ultrafastq.propagation.hankel import QDHT, gaussian_beam, propagate_paraxial

Q = np.linspace(1, 60, 300)
P = np.where(Q < 30, 1.0, 1.0 + 0.15 * (Q - 30))


class _Expensive:
    name = "expensive"

    def response(self, E0, omega, **kw):
        x = E0**2 / 0.05**2
        return {"harmonics": Q, "spectrum": x**P * (1 + 0.2 * np.sin(x)), "ionization_fraction": 0.0}


class _Cheap:
    name = "cheap"

    def response(self, E0, omega, **kw):
        x = E0**2 / 0.05**2
        return {"harmonics": Q, "spectrum": x**P, "ionization_fraction": 0.0}


def test_control_variate_is_unbiased_and_reduces_the_variance():
    cv, pf = [], []
    for s in range(30):
        r = run_control_variate(BSVDriver(1), _Expensive(), _Cheap(), 0.05, 0.057, n_paired=64, n_control=4096,
                                base="importance", kappa=3.0, seed=100 * s)
        cv.append(r["spectrum"])
        pf.append(r["paired_only_spectrum"])
    cv, pf = np.array(cv), np.array(pf)
    k = [50, 200, 280]
    rng = np.random.default_rng(9)
    I = rng.gamma(0.5, 2.0, size=2_000_000)
    ref = np.array([np.mean(I**pp * (1 + 0.2 * np.sin(I))) for pp in P[k]])
    assert np.all(np.abs(cv.mean(axis=0)[k] / ref - 1) < 4 * cv.std(axis=0)[k] / np.sqrt(len(cv)) / ref + 5e-3)
    assert np.all(cv.std(axis=0)[k] < 0.3 * pf.std(axis=0)[k])
    assert np.all(r["rho"][k] > 0.98) and r["replicas"].shape == (200, Q.size)


def test_qdht_is_orthogonal_and_exact_for_a_gaussian():
    q = QDHT(256, 300.0)
    assert np.max(np.abs(q.T @ q.T - np.eye(q.n))) < 1e-9
    w = 30.0
    f = np.exp(-q.r**2 / w**2)
    F = q.forward(f)
    exact = np.pi * w**2 * np.exp(-np.pi**2 * w**2 * q.nu**2)
    assert np.max(np.abs(F - exact)) / exact.max() < 1e-12 and np.max(np.abs(q.inverse(F) - f)) < 1e-12


@pytest.mark.parametrize("z_over_zR", [0.5, 1.0, 2.0])
def test_gaussian_beam_propagation_focus_gouy_and_energy(z_over_zR):
    """CF: the paraxial propagation of a Gaussian beam equals the closed form (width, curvature, Gouy phase), and the
    energy is conserved."""
    q = QDHT(256, 300.0)
    w0, lam = 30.0, 0.8
    zR = np.pi * w0**2 / lam
    f = np.exp(-q.r**2 / w0**2).astype(complex)
    E = propagate_paraxial(f, z_over_zR * zR, lam, q)
    assert np.max(np.abs(E - gaussian_beam(q.r, z_over_zR * zR, w0, lam))) < 1e-8
    assert abs(q.energy(E) / q.energy(f) - 1) < 1e-12
    width2 = np.sum(np.abs(E) ** 2 * q.r**2 * (q.R / q._J1) ** 2) / np.sum(np.abs(E) ** 2 * (q.R / q._J1) ** 2)
    assert width2 == pytest.approx(0.5 * (w0**2 * (1 + z_over_zR**2)), rel=1e-6)
