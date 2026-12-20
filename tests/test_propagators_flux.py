""""""
import numpy as np
import pytest
from scipy.linalg import expm

from ultrafastq.numerics.propagators import (
    FieldHamiltonian,
    adaptive_propagate,
    chebyshev_expm,
    convergence_order,
    lanczos_expm,
    lanczos_expm_fixed,
    propagate,
)

RNG = np.random.default_rng(7)
A40 = RNG.standard_normal((40, 40))
A40 = (A40 + A40.T) / 2
V40 = RNG.standard_normal(40) + 1j * RNG.standard_normal(40)


def test_lanczos_defect_bound_is_tight_and_safe():
    for tau in (0.2, 1.0, 4.0):
        w, bound, nmv = lanczos_expm(lambda x: A40 @ x, V40, tau, tol=1e-11)
        err = np.linalg.norm(w - expm(-1j * tau * A40) @ V40)
        assert err <= bound * 1.0001 + 1e-12 * np.linalg.norm(V40) and bound < 1e-10 * np.linalg.norm(V40)   # bound + round-off
    B = A40 - 0.4j * np.diag(np.abs(RNG.standard_normal(40)))
    w, est, _ = lanczos_expm(lambda x: B @ x, V40, 1.0, tol=1e-11, hermitian=False)
    assert np.linalg.norm(w - expm(-1j * B) @ V40) < 1e-9


def test_chebyshev_and_fixed_krylov():
    lam = np.linalg.eigvalsh(A40)
    w, _ = chebyshev_expm(lambda x: A40 @ x, V40, 3.0, lam[0] - 0.1, lam[-1] + 0.1)
    assert np.linalg.norm(w - expm(-3j * A40) @ V40) < 1e-11
    wf = lanczos_expm_fixed(lambda x: A40 @ x, V40, 0.7, 26)
    assert np.linalg.norm(wf - expm(-0.7j * A40) @ V40) < 1e-11


def test_fixed_krylov_compiles_under_jax():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    Aj = jnp.asarray(A40, dtype=jnp.float32)
    f = jax.jit(lambda v: lanczos_expm_fixed(lambda x: Aj @ x, v, 0.7, 20, xp=jnp))
    w = np.asarray(f(jnp.asarray(V40, dtype=jnp.complex64)))
    assert np.linalg.norm(w - expm(-0.7j * A40) @ V40) / np.linalg.norm(V40) < 1e-4


def _driven():
    H0 = np.diag(np.linspace(-1, 1, 8))
    X = RNG.standard_normal((8, 8))
    X = (X + X.T) / 2
    H = FieldHamiltonian(lambda x: H0 @ x, (lambda x: X @ x,), (lambda t: 0.8 * np.cos(1.3 * t),))
    psi0 = np.zeros(8, complex)
    psi0[0] = 1
    return H, psi0


@pytest.mark.parametrize("scheme,order", [("midpoint", 2), ("cfm4", 4), ("cfm6", 6)])
def test_magnus_schemes_have_their_order(scheme, order):
    H, psi0 = _driven()
    co = convergence_order(H, psi0, 0.0, 6.0, scheme, [20, 40, 80])
    assert abs(co["orders"][-1] - order) < 0.25


def test_adaptive_steps_meet_the_tolerance():
    H, psi0 = _driven()
    ref = propagate(H, psi0, np.linspace(0, 6, 1201), "cfm6", tol=1e-14)["psi"]
    for tol in (1e-6, 1e-9):
        out = adaptive_propagate(H, psi0, 0.0, 6.0, tol=tol)
        assert np.linalg.norm(out["psi"] - ref) < tol


def test_tdse1d_split_operator_against_cfm():
    """The 1D atom: CFM4 at four times the step agrees with CFM6, and the split operator's error falls as dt^2."""
    from scipy.sparse.linalg import LinearOperator, eigsh

    from ultrafastq.media.tdse1d import TDSEAtom1D
    w, E0 = 0.114, np.sqrt(2e14 / 3.50944758e16)
    t = np.linspace(0, 2 * np.pi / w, 101)
    field = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(w * t)
    at = TDSEAtom1D(x_max=60.0, n_x=512, dt=0.05, mask_fraction=0.0)
    n = at.x.size
    Hop = LinearOperator((n, n), matvec=lambda v: np.fft.ifft(0.5 * at.k**2 * np.fft.fft(v)) + at.V * v, dtype=complex)
    _, vec = eigsh(Hop, k=1, which="SA", tol=1e-13, v0=np.abs(at.psi0))
    g = vec[:, 0] / np.sqrt(np.sum(np.abs(vec[:, 0]) ** 2) * at.dx)
    at.psi0 = g * np.sign(np.real(g[n // 2]))
    ref = at.propagate_magnus(field, t, "cfm6", dt=0.05)
    c4 = at.propagate_magnus(field, t, "cfm4", dt=0.2)
    assert np.max(np.abs(c4["dipole"] - ref["dipole"])) < 1e-6
    errs = []
    for dt in (0.1, 0.05):
        a2 = TDSEAtom1D(x_max=60.0, n_x=512, dt=dt, mask_fraction=0.0)
        a2.psi0 = at.psi0
        errs.append(np.max(np.abs(a2.propagate(field, t, record_flux=False)["dipole"] - ref["dipole"])))
    assert 3.0 < errs[0] / errs[1] < 5.0


def test_isurf_on_irecs_gives_first_order_photoionization():
    """Hydrogen (potential cut at 14 a.u.) in a weak XUV pulse on the irECS grid: tSURFF to the end of the pulse plus the
    resolvent remainder equals sigma(omega) |E(omega)|^2 / (4 pi^2 alpha omega) with the cross-section of the same
    potential; the record alone misses the slow electrons still inside the surface."""
    from ultrafastq.tdse3d.continuum import FINE_STRUCTURE, photoionization_cross_section
    from ultrafastq.tdse3d.flux import irecs_surface_run, isurf_spectrum, partial_wave_spectrum
    from ultrafastq.tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom
    from ultrafastq.tdse3d.potentials import Coulomb, TruncatedPotential
    from ultrafastq.tdse3d.pulses import VectorPotentialPulse
    from ultrafastq.tdse3d.tsurff import tsurff_spectrum
    pot = TruncatedPotential(Coulomb(1.0), r_cut=14.0, width=4.0)
    b = list(np.round(np.arange(0, 2.0001, 0.25), 10)) + list(np.arange(3.0, 28.0001, 1.0))
    bs = ECSRadialBasis(np.array(b), 8, R0=22.0, theta=0.3, n_inf=20, alpha=0.6)
    atom = ECSVelocityAtom(pot, basis=bs, l_max=2, m=0, l_init=0, n_bound=1)
    pulse = VectorPotentialPulse(E0=0.003, omega=1.0, n_cycles=6)
    run = irecs_surface_run(atom, pulse, 16.0, dt=0.04, pts_per_cycle=25)
    E = np.linspace(0.35, 0.65, 13)
    iso = isurf_spectrum(atom, run, E, n_theta=16)
    Ip = -float(np.real(atom.E_init))
    w = E + Ip
    sigma = photoionization_cross_section(pot, 1, 0, w)["sigma"]
    tt = np.linspace(0, pulse.tau, 8001)
    Ew = np.array([np.trapezoid(pulse.field(tt) * np.exp(1j * om * tt), tt) for om in w])
    pt = sigma * np.abs(Ew) ** 2 / (4 * np.pi**2 * FINE_STRUCTURE * w)
    pk = int(np.argmax(pt))
    assert abs(iso["dPdE"][pk] / pt[pk] - 1) < 5e-3
    assert tsurff_spectrum(run["record"], E, n_theta=16)["dPdE"][pk] < 0.9 * pt[pk]
    pw = partial_wave_spectrum(iso, atom.l_values)
    assert pw["dPdE_l"][pk, 1] / pw["dPdE"][pk] > 0.999


def test_window_operator_finds_the_populations():
    from ultrafastq.tdse3d.fedvr import FEDVRGrid, fedvr_bound_states, graded_elements
    from ultrafastq.tdse3d.flux import window_spectrum
    from ultrafastq.tdse3d.potentials import Coulomb
    g = FEDVRGrid(graded_elements(60.0), 10)
    H = g.hamiltonian_dense(Coulomb(1.0).V(g.r)).real
    E, vecs = fedvr_bound_states(g, Coulomb(1.0), 0, k=2, sigma=-1.0)
    phi = np.sqrt(0.7) * vecs[0] + np.sqrt(0.3) * vecs[1]
    ws = window_spectrum(H, phi, E, 0.005)
    assert abs(ws["P"][0] - 0.7) < 1e-3 and abs(ws["P"][1] - 0.3) < 1e-3


def test_engine_harness_measures_every_engine():
    """The harness times each engine at its sizes and fits the exponent; the JAX engines name their device."""
    from ultrafastq.benchmarks.performance import engine_harness
    from ultrafastq.tdse3d.batch import JAX_AVAILABLE
    r = engine_harness(quick=True, repeats=1, engines=["lanczos_expm", "continuum_solve"], include_jax=False)
    assert set(r["engines"]) == {"lanczos_expm", "continuum_solve"} and "jax_device" not in r
    for v in r["engines"].values():
        assert len(v["seconds"]) == len(v["sizes"]) == len(v["peak_mb"]) and min(v["seconds"]) > 0
        assert np.isfinite(v["exponent"])
    assert 0.5 < r["engines"]["lanczos_expm"]["exponent"] < 1.6          # one Krylov step is linear in the dimension
    if JAX_AVAILABLE:
        rj = engine_harness(quick=True, repeats=1, engines=["krylov_fixed_jax"])
        assert rj["jax_device"]["platform"] in ("cpu", "gpu", "cuda", "rocm", "tpu")
        assert rj["engines"]["krylov_fixed_jax"]["sizes"] == [1000, 10000, 100000]
