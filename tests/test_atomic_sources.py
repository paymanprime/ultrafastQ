""""""
from dataclasses import replace

import numpy as np

from ultrafastq.sources import SOURCES, source_from_medium
from ultrafastq.sources.atomic import dipole_kernel, gaussian_covariance, grid_atom, tdse_source


def _exact_ground(at):
    A = grid_atom(at)
    n = A.x.size
    H = np.fft.ifft(A.kinetic[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0) + np.diag(A.V)
    E, U = np.linalg.eigh(0.5 * (H + H.conj().T))
    g = U[:, 0] / np.sqrt(A.dx)
    return replace(A, psi0=(g * np.sign(np.real(g[n // 2]))).astype(complex)), E, U


def test_field_free_kernel_is_the_sum_over_states():
    """K(t, t') = sum_n |<n|x|0>|^2 exp(-i omega_n0 (t - t')) for the unperturbed atom."""
    from ultrafastq.media.tdse1d import TDSEAtom1D
    A, E, U = _exact_ground(TDSEAtom1D(x_max=40.0, n_x=192, dt=0.05, mask_fraction=0.0))
    t = np.linspace(0.0, 20.0, 201)
    kd = dipole_kernel(A, np.zeros_like(t), t, dt=0.0125, stride=4)
    xs = U.conj().T @ (A.x * U[:, 0])
    tau = kd["t"][:, None] - kd["t"][None, :]
    Kex = (np.abs(xs[1:]) ** 2 @ np.exp(-1j * np.outer(E[1:] - E[0], tau.ravel()))).reshape(tau.shape)
    low = np.tril(np.ones_like(tau, bool))
    assert np.max(np.abs(kd["kernel"][low] - Kex[low])) < 2e-5 * np.max(np.abs(Kex))
    assert np.max(np.abs(kd["mean"])) < 1e-10


def test_driven_kernel_is_hermitian_positive_and_physical():
    from ultrafastq.media.tdse1d import TDSEAtom1D
    at = TDSEAtom1D(x_max=60.0, n_x=256, dt=0.05, mask_fraction=0.2)
    w, E0 = 0.114, np.sqrt(1e14 / 3.50944758e16)
    t = np.linspace(0, 2 * 2 * np.pi / w, 221)
    field = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(w * t)
    src = source_from_medium("tdse_atomic", at, field, t, omega=w, orders=[3, 5], coupling=1e-3, stride=2)
    assert "tdse_atomic" in SOURCES and src.order == 2
    K = src.kernel
    assert np.max(np.abs(K - K.conj().T)) == 0.0
    ev = np.linalg.eigvalsh(K)
    assert ev.min() > -1e-9 * ev.max()
    nu = gaussian_covariance(src.cumulants().moments())["symplectic_eigenvalues"]
    assert np.all(nu >= 0.5 - 1e-12) and np.any(nu > 0.5 + 1e-9)


def test_weak_coupling_matches_exact_two_mode_qed():
    """Cell atomic-source-qed-fock: the photon numbers of two harmonic modes from the kernel equal those of the exact
    electron-plus-modes wavefunction (qedhhg.HarmonicModeQED) at weak coupling; the coherent parts agree."""
    from ultrafastq.qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom
    lam = np.sqrt(8 * np.pi / 1e10)
    atom = ModelAtom(ElectronGrid(length=80.0, spacing=0.4), potential="neon", coupling=lam, absorber_width=0.0)
    q = HarmonicModeQED(atom=atom, omega=0.114, orders=(3, 5), intensity_w_cm2=1e14, fock_cutoff=1, dt=0.05, cycles=2.0)
    rdm = q.propagate(order=4)["photon_rdm"]
    m = rdm.shape[0]
    n_qed = [sum(i * np.real(rdm[i, j, i, j]) for i in range(m) for j in range(m)),
             sum(j * np.real(rdm[i, j, i, j]) for i in range(m) for j in range(m))]
    T = q.duration()
    t = np.linspace(0, T, int(round(T / 0.05)) + 1)

    def field(tt):
        return q.field * float(q.envelope(np.array([tt]))[0]) * np.cos(q.omega * tt)
    src = tdse_source(atom, field, t, omega=q.omega, orders=list(q.orders), coupling=1.0, stride=4, dt=0.05,
                      envelope=q.envelope(t))
    mo = src.cumulants().moments()
    c = q.mode_couplings()
    n_src = c**2 * (np.abs(mo.alpha) ** 2 + np.real(np.diag(mo.normal)))
    assert np.all(np.abs(n_src / np.array(n_qed) - 1) < 0.01)


def test_an_abrupt_coupling_window_adds_switching_photons():
    """The documented default: envelope=None couples the modes at full strength over the whole grid, so the bound
    electron's fluctuations radiate through the edges of the window even without a field; a sin^2 switch removes that
    transient almost entirely."""
    from ultrafastq.media.tdse1d import TDSEAtom1D
    at = TDSEAtom1D(x_max=100.0, n_x=512, dt=0.1)
    w = 0.057
    t = np.linspace(0.0, 2 * 2 * np.pi / w, 241)
    env = np.sin(np.pi * t / t[-1]) ** 2
    photons = {}
    for name, e in (("abrupt", None), ("switched", env)):
        mo = tdse_source(at, np.zeros_like(t), t, omega=w, orders=[1, 3], coupling=1e-3, stride=2,
                         envelope=e).cumulants(2).moments()
        photons[name] = np.abs(np.asarray(mo.alpha)) ** 2 + np.real(np.diag(mo.normal))
    assert np.all(photons["abrupt"] > 1e-5) and np.all(photons["switched"] < 1e-7)
