# SPDX-License-Identifier: MIT
"""Atomic emission sources: the mean and connected two-time dipole kernel of a driven TDSE atom.

The quantum state of the harmonics is set, to second order in the light-matter coupling, by the mean dipole and the
connected two-time correlation K(t, t') = <d(t) d(t')> - <d(t)><d(t')> (Heisenberg operators of the driven atom; Stammer
et al., PRX Quantum 5, 010316 (2024); Gorlach et al., Nat. Commun. 11, 4598 (2020)).  The product of coherent states
is the limit K = 0; the field routes of the library already turn a kernel into the state of the harmonic modes
(:func:`ultrafastq.correlations.cumulants_from_kernel`), and the Hubbard chain, the two-level emitter, the Lindblad
regression route and the intraband current supply one.  This module adds the one-electron atom.

**Algorithm.**  The state is propagated once, symmetric split operator with the field linear between its samples (the
grid of :class:`ultrafastq.media.tdse1d.TDSEAtom1D`) and its absorbing mask after every step.  At every retained time
t_j the vector O|psi(t_j)> (O the dipole x, or the acceleration operator -dV/dx) joins a batch that is propagated with
the state, and its overlap with <psi(t_k)|O at every later retained time gives the ordered product
<O(t_k) O(t_j)> for t_k >= t_j; Hermiticity fills the rest.  The batch shares one FFT per step, so the cost is about
n_t^2 / 2 single propagations, a few seconds for hundreds of source times.  With the mask the propagation is not
unitary: the kernel describes the bound and unabsorbed electron (the same truncation as the mean dipole).

**Couplings.**  ``envelope`` multiplies the dipole in the coupling (the switched cavity coupling of the second-quantized
references, :mod:`ultrafastq.qedhhg`), so that the kernel is f(t) f(t') K and the mean f(t) <d(t)>.

Checks (``tests/test_atomic_sources.py``): the field-free kernel is sum_n |<n|x|0>|^2 exp(-i omega_n0 (t - t')), K is
Hermitian and positive, the Gaussian state of the harmonic modes is physical (symplectic eigenvalues at or above 1/2),
and at weak coupling the photon numbers equal those of the exact electron-plus-two-modes wavefunction of
:class:`ultrafastq.qedhhg.HarmonicModeQED` (consistency cell atomic-source-qed-fock).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

__all__ = ["GridAtom", "grid_atom", "dipole_kernel", "tdse_source", "gaussian_covariance"]


@dataclass(frozen=True)
class GridAtom:
    """A one-dimensional atom on an FFT grid: points, kinetic energy in k-space, static potential, mask, ground state."""
    x: np.ndarray
    kinetic: np.ndarray
    V: np.ndarray
    mask: np.ndarray
    psi0: np.ndarray
    dx: float
    name: str = "atom"


def grid_atom(atom: Any) -> GridAtom:
    """The grid description of a :class:`~ultrafastq.media.tdse1d.TDSEAtom1D` or of a :class:`~ultrafastq.qedhhg.ModelAtom`
    (its potential with the dipole self-energy, its mask and its ground state)."""
    if isinstance(atom, GridAtom):
        return atom
    if hasattr(atom, "k") and hasattr(atom, "psi0"):                          # media.tdse1d.TDSEAtom1D
        return GridAtom(np.asarray(atom.x, float), 0.5 * np.asarray(atom.k, float) ** 2, np.asarray(atom.V, float),
                        np.asarray(atom.mask, float), np.asarray(atom.psi0, complex), float(atom.dx), "tdse1d")
    if hasattr(atom, "grid") and hasattr(atom, "static_potential"):            # qedhhg.ModelAtom
        g = atom.grid
        return GridAtom(np.asarray(g.x, float), np.asarray(g.kinetic, float), np.asarray(atom.static_potential(), float),
                        np.asarray(atom.mask(), float), np.asarray(atom.ground_state(kinetic="spectral")["psi"], complex), float(g.spacing),
                        f"qedhhg:{atom.potential}")
    raise TypeError("atom: a TDSEAtom1D, a qedhhg.ModelAtom or a GridAtom")


def dipole_kernel(atom: Any, field: Sequence[float], t: Sequence[float], *, operator: str = "dipole", stride: int = 1,
                  dt: float = 0.05, envelope: Optional[Sequence[float]] = None, order: int = 4) -> dict:
    """The mean of the operator and its connected two-time kernel on the retained times ``t[::stride]`` (see the module
    docstring).  ``field`` is sampled on ``t`` (uniform; linear between samples) or a function of time evaluated at the
    middle of every sub-step; ``operator`` is ``"dipole"`` (x) or ``"acceleration"``
    (-dV/dx; the mean includes -E(t), the connected kernel cannot); ``envelope`` (on ``t``) multiplies the operator in the
    coupling (None: a constant coupling, switched on and off abruptly at the ends of the grid; see :func:`tdse_source`);
    ``order`` 2 is the symmetric split step, 4 (the default) Yoshida's composition of three of them (the
    integrator of :class:`ultrafastq.qedhhg.HarmonicModeQED`).  Returns ``t``, ``mean``, ``kernel`` (lower triangle:
    t_k >= t_j), ``norm`` and the sub-step."""
    A = grid_atom(atom)
    t = np.asarray(t, float)
    Ffun = field if callable(field) else None
    F = np.asarray([float(Ffun(x)) for x in t]) if Ffun is not None else np.asarray(field, float)
    if t.size < 2 or not np.allclose(np.diff(t), t[1] - t[0], rtol=1e-9, atol=0):
        raise ValueError("t must be a uniform grid of at least two points")
    if operator == "dipole":
        O = A.x
    elif operator == "acceleration":
        O = -np.gradient(A.V, A.dx)
    else:
        raise ValueError("operator must be 'dipole' or 'acceleration'")
    env = np.ones(t.size) if envelope is None else np.asarray(envelope, float)
    span = float(t[1] - t[0])
    n_sub = max(1, int(np.ceil(span / float(dt) - 1e-12)))
    h = span / n_sub
    if int(order) == 4:
        w1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
        weights = (w1, 1.0 - 2.0 * w1, w1)
    elif int(order) == 2:
        weights = (1.0,)
    else:
        raise ValueError("order must be 2 or 4")
    kins = [np.exp(-1j * w * h * A.kinetic) for w in weights]               # Strang: V/2, T, V/2 of length w h
    keep = np.arange(0, t.size, max(int(stride), 1))
    n_ret = keep.size
    K = np.zeros((n_ret, n_ret), complex)
    mean = np.zeros(n_ret)
    norm = np.zeros(n_ret)
    batch = np.zeros((n_ret + 1, A.x.size), complex)                        # row 0: the state; rows 1..: the sources
    batch[0] = A.psi0
    active = 1
    r = 0
    for i in range(t.size):
        if r < n_ret and keep[r] == i:
            psi = batch[0]
            Opsi = O * psi
            m = float(np.real(np.vdot(psi, Opsi)) * A.dx)
            mean[r] = m
            norm[r] = float(np.real(np.vdot(psi, psi)) * A.dx)
            if active > 1:
                ov = (np.conj(Opsi)[None, :] * batch[1:active]).sum(axis=1) * A.dx       # <psi(t_k)|O|phi_j(t_k)>
                K[r, : active - 1] = ov - m * mean[: active - 1]
            K[r, r] = float(np.real(np.vdot(Opsi, Opsi)) * A.dx) - m * m
            batch[active] = Opsi
            active += 1
            r += 1
        if i == t.size - 1:
            break
        for s in range(n_sub):                                             # [t_i, t_i+1]: field linear between samples
            b = batch[:active]
            tau = s * h
            for w, kin in zip(weights, kins):
                mid = tau + 0.5 * w * h
                Em = float(Ffun(t[i] + mid)) if Ffun is not None else F[i] + (F[i + 1] - F[i]) * mid / span
                expV = np.exp(-0.5j * w * h * (A.V + A.x * Em))
                b *= expV[None, :]
                b[:] = np.fft.ifft(kin[None, :] * np.fft.fft(b, axis=1), axis=1)
                b *= expV[None, :]
                tau += w * h
            b *= A.mask[None, :]
    Kc = np.tril(K) + np.tril(K, -1).conj().T
    tr = t[keep]
    er = env[keep]
    if operator == "acceleration":
        mean = mean - F[keep]
    return {"t": tr, "mean": er * mean, "kernel": Kc * np.outer(er, er), "norm": norm, "dt": h, "operator": operator,
            "stride": int(stride)}


def tdse_source(atom: Any, field: Sequence[float], t: Sequence[float], *, omega: float, orders: Sequence[int],
                coupling: float = 1e-3, operator: str = "dipole", stride: int = 1, dt: float = 0.05,
                envelope: Optional[Sequence[float]] = None, mode_couplings: Optional[Sequence[float]] = None, order: int = 4) -> Any:
    """A driven one-dimensional atom as an order-2 :class:`~ultrafastq.sources.KernelSource` of the harmonic modes q
    omega (``orders``) with the coupling ``coupling`` (the cumulants scale as coupling^n; per-mode couplings are applied
    by the caller to the moments, see :func:`gaussian_covariance`).  The kernel is :func:`dipole_kernel`.

    ``envelope`` (on ``t``) switches the coupling on and off.  With the default None the coupling is constant over the
    whole grid, so it switches on and off abruptly at ``t[0]`` and ``t[-1]``.  The fluctuations of the bound electron
    then add photons of the switching transient at every order.  For the soft-core atom (``TDSEAtom1D(x_max=100,
    n_x=512)``, two cycles of 800 nm, coupling 1e-3) the abrupt window gives 5e-5 photons at H1 with no field at all,
    against 3e-9 with a sin^2 switch.  Driven at 1.5e14 W/cm^2 it gives 3 to 11 times the photon numbers of the
    switched coupling at H1-H5.  For the photon numbers of a driven atom, pass a smooth switch, for example the pulse's
    sin^2 envelope.  That is the switched cavity coupling of
    :class:`ultrafastq.qedhhg.HarmonicModeQED` (``qed.envelope(t)``, as in
    :func:`ultrafastq.sources.protocol.atomic_route_agreement`).  The default is kept because the ``tdse_atomic``
    example source and the records and tests built on it use it."""
    from ..modes import harmonic_spec
    from . import KernelSource
    kd = dipole_kernel(atom, field, t, operator=operator, stride=stride, dt=dt, envelope=envelope, order=order)
    return KernelSource(kd["mean"].astype(complex), kd["kernel"], kd["t"], harmonic_spec(float(omega), list(orders)), float(coupling),
                        "tdse_atomic", meta={"provenance": "derived", "operator": operator, "dt": kd["dt"], "stride": int(stride),
                                             "correlation": "exact (one active electron)", "mode_couplings": mode_couplings})


def gaussian_covariance(moments: Any, mode_couplings: Optional[Sequence[float]] = None, coupling: float = 1.0) -> dict:
    """The covariance matrix (xpxp ordering, vacuum 1/2) of the Gaussian state of the modes from a
    :class:`~ultrafastq.states.protocol.Moments` (normal N and pair M moments), with the moments rescaled from the
    source's ``coupling`` to per-mode couplings c_i (N_ij c_i c_j / g^2), and its symplectic eigenvalues."""
    from ..gaussian_multimode.core import symplectic_eigenvalues
    N = np.asarray(moments.normal, complex)
    M = np.asarray(moments.pair, complex)
    n = N.shape[0]
    if mode_couplings is not None:
        c = np.asarray(mode_couplings, float) / float(coupling)
        N = N * np.outer(c, c)
        M = M * np.outer(c, c)
    cov = np.zeros((2 * n, 2 * n))
    for i in range(n):
        for j in range(n):
            d = 0.5 if i == j else 0.0
            cov[2 * i, 2 * j] = np.real(M[i, j]) + np.real(N[i, j]) + d
            cov[2 * i + 1, 2 * j + 1] = -np.real(M[i, j]) + np.real(N[i, j]) + d
            cov[2 * i, 2 * j + 1] = np.imag(M[i, j]) + np.imag(N[i, j])
            cov[2 * j + 1, 2 * i] = cov[2 * i, 2 * j + 1]
    return {"cov": cov, "symplectic_eigenvalues": symplectic_eigenvalues(cov), "normal": N, "pair": M}
