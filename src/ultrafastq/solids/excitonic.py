# SPDX-License-Identifier: MIT
"""Excitonic semiconductor Bloch equations: the screened exchange (Fock) self-energy in the orbital basis, velocity
gauge.

**Equations.**  For the Bloch Hamiltonian H(k) of a crystal (orbital-phase convention of
:class:`solids.tight_binding.TightBinding`) and a field E(t) along the unit vector e, A(t) = -int E dt (atomic units,
electron charge -1),

    i d rho(k)/dt = [H(k + A e) + Sigma(k, t), rho(k)] - i Gamma[rho](k),
    Sigma_ab(k, t) = - sum_k' K_ab(k - k') [rho(k', t) - rho_eq(k' + A(t) e)]_ab,

the time-dependent Hartree-Fock equations with the exchange term, the Hartree term and the ground-state exchange being
part of the band structure H (the semiconductor Bloch equations in the screened Hartree-Fock approximation: Haug and
Koch, Quantum Theory of the Optical and Electronic Properties of Semiconductors, 5th ed., World Scientific (2009); in the
orbital basis, Molinero, Amorim, Malakhov, Cistaro, Jimenez-Galan, Picon, San-Jose, Ivanov and Silva, Sci. Adv. 10,
eadn6985 (2024)).  rho_eq(k + A e) is the field-free ground state (the ``n_occupied`` lowest bands of H(k + A e)
filled), i.e. the length-gauge ground state at the kinetic momentum: Sigma vanishes on it and the subtraction is gauge
covariant.  For point-like orbitals at the Wannier centres the kernel is the lattice sum

    K_ab(q) = (1/N) sum_R V(|R + tau_b - tau_a|) exp(i q . (R + tau_b - tau_a))

over the Born-von Karman supercell of the N-point grid (minimum image, :class:`solids.dephasing.WannierGrid`); the
convolution is one FFT pair and V(0) is the interaction's on-site value.  Gamma is the band-basis relaxation of
:mod:`solids.dephasing` (plain, subspace or smooth) in the eigenbasis of the step's Hamiltonian H(k + A e) + Sigma.

The current is the velocity of the effective Hamiltonian, j = -sum_k w_k Tr[rho (d_e H(k + A e) + d_e Sigma(k))]
(d_e = e . grad_k; d_e Sigma is the convolution with the kernel times i e . (R + tau_b - tau_a)): the time derivative of
the dipole of the effective dynamics, which equals the current of the time-dependent Hartree-Fock equations because
sum_k Tr[rho d_e Sigma[rho]] = 0 for the full exchange term (an internal force).  ``current_bare`` leaves d_e Sigma
out.  Models with off-diagonal position elements (mixed gauge, :func:`solids.sbe.sbe_velocity_gauge`) add
E(t) e . A_conn to the Hamiltonian and i[H + Sigma, A_conn] to the velocity.

**Interactions** (:class:`Interaction`).  :func:`soft_coulomb_1d`: V(x) = s exp(-kappa sqrt(x^2 + a^2))/sqrt(x^2 + a^2),
the soft-core Coulomb potential of Javanainen, Eberly and Su (Phys. Rev. A 38, 3430 (1988)) with a screening factor;
V(q) = 2 s K_0(a sqrt(q^2 + kappa^2)) (Gradshteyn and Ryzhik 3.961.2).  :func:`coulomb_2d`: V(r) = 1/(eps r),
V(q) = 2 pi/(eps q).  :func:`keldysh_2d` (Rytova-Keldysh; Keldysh, JETP Lett. 29, 658 (1979); Cudazzo, Tokatly and
Rubio, Phys. Rev. B 84, 085406 (2011)): V(q) = 2 pi/(q (eps + r0 q)), V(r) = pi/(2 r0) [H_0(eps r/r0) - Y_0(eps r/r0)].
On a lattice the singular potentials need ``onsite_radius``: V(0) is their average over a disc of that radius.

**Continuum models** on a box grid (:class:`BoxKernel`): Sigma(k_n) = -sum_j K(k_n - k_j) delta rho(k_j) with
K(q) = (h_1 ... h_d/(2 pi)^d) V(|q|) for q != 0 (h_i the spacings), by a zero-padded FFT; the singular point q = 0 gets
the corrected trapezoidal weight of Lyness (Math. Comp. 30, 1-23 (1976)): with V ~ c/|q| (2D), V_0 = -c Z(1/2) + the
regular part of V at 0, Z the Epstein zeta function of the grid (:func:`epstein_zeta_half`, by Ewald summation; for
the square grid of spacing h, Z = 4 zeta(1/2) beta(1/2)/h, from Jacobi's two-square theorem); with V ~ c ln|q| (1D),
V_0 = c ln(h/2 pi) + the regular part.  The rule is then O(h^3) accurate in 2D for smooth integrands.
:class:`ParabolicTwoBand` is the textbook two-band semiconductor (parabolic bands, constant interband dipole, mixed
gauge).

**Integrator** (:func:`sbe_excitonic`).  The exponential midpoint rule of ``sbe_velocity_gauge`` with a predicted
midpoint self-energy: Sigma_n = Sigma[rho_n]; a half step with the Hamiltonian at t_n, H(k + A_n e) + Sigma_n (and the
relaxation over dt/2), gives rho_{n+1/2} to O(dt^2), and Sigma_{n+1/2} = Sigma[rho_{n+1/2}] with the mean of the
ground states at t_n and t_{n+1}; the full step is the exact unitary of H(k + A_mid e) + Sigma_{n+1/2} followed by the
relaxation over dt in its eigenbasis.  Second order in dt, unitary and trace preserving; with K = 0 it is the step of
``sbe_velocity_gauge`` (the same arithmetic, bit for bit).  Cost: three batched diagonalizations and two FFT pairs per
step (one diagonalization for ``sbe_velocity_gauge``).

**Wannier equation** (:func:`wannier_equation`).  Linearized about the ground state, the interband coherences
p_cv(k) = <c k| rho |v k> obey i dp/dt = A p + B p*, with

    A_{cvk, c'v'k'} = delta (eps_c - eps_v)(k) - sum_ab u^c*_a(k) u^c'_a(k') K_ab(k - k') u^v'*_b(k') u^v_b(k),
    B_{cvk, c'v'k'} = - sum_ab u^c*_a(k) u^v'_a(k') K_ab(k - k') u^c'*_b(k') u^v_b(k);

the excitation energies are the positive eigenvalues of [[A, B], [-B*, -A*]] (``tda=True`` keeps A alone, the Wannier
equation proper), the poles of the weak-field response of :func:`sbe_excitonic` on the same grid with the same V.
Their oscillator strengths along e are |sum (X* v_cv + Y* v_cv*)|^2 / N.  Closed forms: V = 0 gives the transition
energies eps_c - eps_v; the 2D two-band parabolic model with V = 1/(eps r) has the bound states
E_n = E_g - Ry*/(n - 1/2)^2, Ry* = mu/(2 eps^2), so the 1s binding energy is 4 Ry* (Haug and Koch, ibid.; Yang, Guo,
Chan, Wong and Ching, Phys. Rev. A 43, 1186 (1991)).

:func:`peak_frequency` locates a spectral line of a signal (Blackman-Harris window, maximum of the windowed Fourier
amplitude) for the weak-field absorption of the SBE.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from .dephasing import THUEMMLER_WIDTH, WannierGrid, relax_band_basis

__all__ = ["Interaction", "soft_coulomb_1d", "coulomb_2d", "keldysh_2d", "epstein_zeta_half", "LatticeKernel",
           "BoxKernel", "box_grid", "ParabolicTwoBand", "self_energy", "wannier_equation", "sbe_excitonic",
           "peak_frequency", "hartree_matrix"]


def _dag(X: np.ndarray) -> np.ndarray:
    return np.conj(np.swapaxes(X, -1, -2))


# ------------------------------------------------------------------------------------------------------ interactions
@dataclass(frozen=True)
class Interaction:
    """A model interaction: ``potential(r)`` (hartree, r > 0 in bohr), its regularized on-site value ``onsite``, the
    continuum Fourier transform ``momentum(q)`` (hartree bohr^dim) and its derivative ``dmomentum(q)``, and the
    behaviour of V(q) at q -> 0: ``singular`` = ``"none"`` (finite, V(0) = ``regular0``), ``"inverse"`` (2D,
    ``coefficient``/q + regular part) or ``"log"`` (1D, ``coefficient`` ln q + regular part), ``regular0`` the regular
    part at q = 0."""
    name: str
    dim: int
    potential: Callable[[np.ndarray], np.ndarray]
    onsite: float
    momentum: Callable[[np.ndarray], np.ndarray]
    dmomentum: Callable[[np.ndarray], np.ndarray]
    singular: str = "none"
    coefficient: float = 0.0
    regular0: float = 0.0
    meta: dict = field(default_factory=dict)

    def real(self, r: np.ndarray) -> np.ndarray:
        """V(r) with the on-site value at r = 0."""
        r = np.asarray(r, float)
        pos = r > 0
        out = np.full(r.shape, float(self.onsite))
        if np.any(pos):
            out[pos] = self.potential(r[pos])
        return out

    def scaled(self, factor: float) -> "Interaction":
        """The interaction times ``factor`` (0 gives the non-interacting limit through the same code)."""
        f = float(factor)
        p, m, dm = self.potential, self.momentum, self.dmomentum
        return Interaction(f"{f} x {self.name}", self.dim, lambda r: f * p(r), f * self.onsite, lambda q: f * m(q),
                           lambda q: f * dm(q), self.singular, f * self.coefficient, f * self.regular0, dict(self.meta))


def soft_coulomb_1d(strength: float = 1.0, softening: float = 1.0, screening_length: Optional[float] = None) -> Interaction:
    """V(x) = s exp(-kappa sqrt(x^2 + a^2))/sqrt(x^2 + a^2), s = ``strength`` (1/eps), a = ``softening`` (bohr),
    kappa = 1/``screening_length`` (0 without); V(q) = 2 s K_0(a sqrt(q^2 + kappa^2))."""
    from scipy import special
    s, a = float(strength), float(softening)
    kap = 0.0 if screening_length is None else 1.0 / float(screening_length)

    def pot(r: np.ndarray) -> np.ndarray:
        rr = np.sqrt(np.asarray(r, float) ** 2 + a * a)
        return s * np.exp(-kap * rr) / rr

    def mom(q: np.ndarray) -> np.ndarray:
        return 2.0 * s * special.k0(a * np.sqrt(np.asarray(q, float) ** 2 + kap * kap))

    def dmom(q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, float)
        x = np.sqrt(q * q + kap * kap)
        return -2.0 * s * a * special.k1(a * x) * q / x

    if kap > 0:
        return Interaction(f"soft Coulomb 1D (s={s}, a={a}, lambda={screening_length})", 1, pot, s * math.exp(-kap * a) / a,
                           mom, dmom, "none", 0.0, float(mom(np.array(0.0))), {"strength": s, "softening": a, "kappa": kap})
    return Interaction(f"soft Coulomb 1D (s={s}, a={a})", 1, pot, s / a, mom, dmom, "log", -2.0 * s,
                       2.0 * s * (math.log(2.0 / a) - np.euler_gamma), {"strength": s, "softening": a, "kappa": 0.0})


def _disc_average(pot: Callable, radius: float) -> float:
    from scipy.integrate import quad
    val, _ = quad(lambda r: float(pot(np.array([r]))[0]) * r, 0.0, float(radius), limit=200)
    return 2.0 * val / float(radius) ** 2


def coulomb_2d(epsilon: float = 1.0, onsite_radius: Optional[float] = None) -> Interaction:
    """V(r) = 1/(eps r), V(q) = 2 pi/(eps q); on a lattice V(0) = 2/(eps r_c), the average over a disc of radius
    ``onsite_radius`` (bohr)."""
    eps = float(epsilon)
    onsite = math.inf if onsite_radius is None else 2.0 / (eps * float(onsite_radius))
    return Interaction(f"Coulomb 2D (eps={eps})", 2, lambda r: 1.0 / (eps * np.asarray(r, float)), onsite,
                       lambda q: 2 * np.pi / (eps * np.asarray(q, float)), lambda q: -2 * np.pi / (eps * np.asarray(q, float) ** 2),
                       "inverse", 2 * np.pi / eps, 0.0, {"epsilon": eps, "onsite_radius": onsite_radius})


def keldysh_2d(r0: float, epsilon: float = 1.0, onsite_radius: Optional[float] = None) -> Interaction:
    """The Rytova-Keldysh potential of a sheet with screening length ``r0`` (bohr) in a medium of dielectric constant
    ``epsilon`` (the mean of the two sides): V(q) = 2 pi/(q (eps + r0 q)), V(r) = pi/(2 r0) [H_0(eps r/r0) -
    Y_0(eps r/r0)]; on a lattice V(0) is its average over a disc of radius ``onsite_radius``."""
    from scipy import special
    rr0, eps = float(r0), float(epsilon)

    def pot(r: np.ndarray) -> np.ndarray:
        x = eps * np.asarray(r, float) / rr0
        return np.pi / (2 * rr0) * (special.struve(0, x) - special.y0(x))

    def mom(q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, float)
        return 2 * np.pi / (q * (eps + rr0 * q))

    def dmom(q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, float)
        return -2 * np.pi * (eps + 2 * rr0 * q) / (q * (eps + rr0 * q)) ** 2

    onsite = math.inf if onsite_radius is None else _disc_average(pot, float(onsite_radius))
    return Interaction(f"Keldysh 2D (r0={rr0}, eps={eps})", 2, pot, onsite, mom, dmom, "inverse", 2 * np.pi / eps,
                       -2 * np.pi * rr0 / eps**2, {"r0": rr0, "epsilon": eps, "onsite_radius": onsite_radius})


def epstein_zeta_half(lattice: np.ndarray, alpha: Optional[float] = None, n_max: int = 8) -> float:
    """Z(1/2) = sum'_n 1/|n_1 a_1 + n_2 a_2| (analytically continued) for the 2D lattice with rows a_1, a_2, by Ewald
    summation: sum' erfc(sqrt(alpha) |R|)/|R| + (2 pi/A) sum'_G erfc(|G|/(2 sqrt(alpha)))/|G| - 2 sqrt(pi)/(A sqrt(alpha))
    - 2 sqrt(alpha/pi), A the cell area (independent of alpha; default alpha = pi/A)."""
    from scipy import special
    L = np.asarray(lattice, float)
    if L.shape != (2, 2):
        raise ValueError("a 2D lattice (2 x 2, rows the lattice vectors)")
    area = abs(float(np.linalg.det(L)))
    al = math.pi / area if alpha is None else float(alpha)
    G = 2 * np.pi * np.linalg.inv(L).T
    n = np.arange(-int(n_max), int(n_max) + 1)
    nn = np.array(np.meshgrid(n, n, indexing="ij")).reshape(2, -1).T
    nn = nn[np.any(nn != 0, axis=1)]
    R = np.linalg.norm(nn @ L, axis=1)
    Q = np.linalg.norm(nn @ G, axis=1)
    s_real = float(np.sum(special.erfc(math.sqrt(al) * R) / R))
    s_rec = float(2 * np.pi / area * np.sum(special.erfc(Q / (2 * math.sqrt(al))) / Q))
    return s_real + s_rec - 2 * math.sqrt(math.pi) / (area * math.sqrt(al)) - 2 * math.sqrt(al / math.pi)


# ------------------------------------------------------------------------------------------------------------ kernels
class LatticeKernel:
    """The exchange kernel of point-like orbitals on the Monkhorst-Pack grid of a crystal (module docstring):
    :meth:`convolve` X -> sum_j K(k - k_j) o X(k_j), :meth:`convolve_gradient` with e . grad_q K, :meth:`dense` the
    matrix K_ab(k_n - k_j) (N, N, b, b)."""

    kind = "lattice"

    def __init__(self, model: Any, interaction: Interaction, n_k: Any) -> None:
        if int(interaction.dim) != int(model.dim):
            raise ValueError("the interaction and the crystal have different dimensions")
        self.grid = WannierGrid(model, n_k)
        self.k, self.weights = self.grid.k, self.grid.weights
        self.values = interaction.real(self.grid.distance)
        if not np.all(np.isfinite(self.values)):
            raise ValueError("the interaction needs a finite on-site value on a lattice (onsite_radius)")
        self.interaction = interaction
        self.n_points = self.grid.n_points

    def convolve(self, X: np.ndarray) -> np.ndarray:
        return self.grid.multiply(X, self.values)

    def convolve_gradient(self, X: np.ndarray, e: np.ndarray) -> np.ndarray:
        return self.grid.multiply(X, 1j * (self.grid.vectors @ np.asarray(e, float)) * self.values)

    def dense(self) -> np.ndarray:
        g = self.grid
        d = g.dim
        C = np.fft.ifftn(self.values, axes=tuple(range(d))).reshape((g.n_points,) + self.values.shape[-2:])
        idx = np.stack(np.meshgrid(*[np.arange(m) for m in g.shape], indexing="ij"), -1).reshape(-1, d)
        diff = np.mod(idx[:, None, :] - idx[None, :, :], np.array(g.shape))
        flat = np.ravel_multi_index(tuple(np.moveaxis(diff, -1, 0)), g.shape)
        return np.conj(g.phase)[:, None] * g.phase[None, :] * C[flat]


def box_grid(k_max: Union[float, Sequence[float]], n: Union[int, Sequence[int]], dim: int = 2) -> list:
    """The axes of a box grid of n_i points per axis, cell-centred in (-k_max_i, k_max_i) (spacing 2 k_max_i / n_i)."""
    km = np.broadcast_to(np.asarray(k_max, float), (int(dim),))
    nn = np.broadcast_to(np.asarray(n, int), (int(dim),))
    return [-km[i] + (2 * km[i] / nn[i]) * (np.arange(nn[i]) + 0.5) for i in range(int(dim))]


class BoxKernel:
    """The exchange kernel of a continuum model on a uniform box grid (module docstring): the same kernel for every
    orbital pair (orbitals at the origin), K(q) = (prod h_i / (2 pi)^d) V(|q|), the corrected weight at q = 0, linear
    (zero-padded) convolution."""

    kind = "box"

    def __init__(self, interaction: Interaction, axes: Sequence[np.ndarray]) -> None:
        self.axes = [np.asarray(a, float) for a in axes]
        d = len(self.axes)
        if d != int(interaction.dim):
            raise ValueError("the interaction and the grid have different dimensions")
        h = np.array([float(a[1] - a[0]) for a in self.axes])
        for a, hi in zip(self.axes, h):
            if not np.allclose(np.diff(a), hi, rtol=1e-10, atol=0.0):
                raise ValueError("box grids need uniform axes")
        self.shape = tuple(a.size for a in self.axes)
        self.n_points = int(np.prod(self.shape))
        self.k = np.stack(np.meshgrid(*self.axes, indexing="ij"), -1).reshape(-1, d)
        self.weights = np.full(self.n_points, 1.0 / self.n_points)
        self.spacing = h
        pad = tuple(2 * m for m in self.shape)
        self._pad = pad
        offs = [np.where(np.arange(p) < p // 2, np.arange(p), np.arange(p) - p) for p in pad]
        Q = np.stack(np.meshgrid(*[o * hi for o, hi in zip(offs, h)], indexing="ij"), -1)
        q = np.linalg.norm(Q, axis=-1)
        zero = q == 0
        qs = np.where(zero, 1.0, q)
        pref = float(np.prod(h)) / (2 * np.pi) ** d
        if interaction.singular == "none":
            v0 = float(interaction.regular0)
        elif interaction.singular == "inverse" and d == 2:
            v0 = -float(interaction.coefficient) * epstein_zeta_half(np.diag(h)) + float(interaction.regular0)
        elif interaction.singular == "log" and d == 1:
            v0 = float(interaction.coefficient) * math.log(h[0] / (2 * np.pi)) + float(interaction.regular0)
        else:
            raise ValueError(f"no corrected weight for a {interaction.singular!r} singularity in {d}D")
        K = np.where(zero, v0, interaction.momentum(qs)) * pref
        self.v0 = v0
        self._K = np.fft.fftn(K)
        self._Kr = np.fft.rfftn(K)
        dV = np.where(zero, 0.0, interaction.dmomentum(qs)) * pref
        self._G = [np.fft.fftn(np.where(zero, 0.0, dV * Q[..., i] / qs)) for i in range(d)]
        self.interaction = interaction
        self.dim = d

    def _conv(self, X: np.ndarray, kfft: np.ndarray) -> np.ndarray:
        tail = X.shape[1:]
        Y = np.zeros(self._pad + tail, complex)
        Y[tuple(slice(0, m) for m in self.shape)] = X.reshape(self.shape + tail)
        ax = tuple(range(self.dim))
        Z = np.fft.ifftn(np.fft.fftn(Y, axes=ax) * kfft.reshape(kfft.shape + (1,) * len(tail)), axes=ax)
        return Z[tuple(slice(0, m) for m in self.shape)].reshape((self.n_points,) + tail)

    def convolve(self, X: np.ndarray) -> np.ndarray:
        return self._conv(np.asarray(X), self._K)

    def convolve_real(self, x: np.ndarray) -> np.ndarray:
        """The convolution of a real array (N,) by real FFTs (the kernel is real)."""
        Y = np.zeros(self._pad)
        Y[tuple(slice(0, m) for m in self.shape)] = np.asarray(x, float).reshape(self.shape)
        ax = tuple(range(self.dim))
        Z = np.fft.irfftn(np.fft.rfftn(Y, axes=ax) * self._Kr, s=self._pad, axes=ax)
        return Z[tuple(slice(0, m) for m in self.shape)].reshape(-1)

    def convolve_gradient(self, X: np.ndarray, e: np.ndarray) -> np.ndarray:
        ee = np.asarray(e, float)
        return self._conv(np.asarray(X), sum(ee[i] * self._G[i] for i in range(self.dim)))

    def dense(self) -> np.ndarray:
        d = self.dim
        idx = np.stack(np.meshgrid(*[np.arange(m) for m in self.shape], indexing="ij"), -1).reshape(-1, d)
        diff = np.mod(idx[:, None, :] - idx[None, :, :], np.array(self._pad))
        flat = np.ravel_multi_index(tuple(np.moveaxis(diff, -1, 0)), self._pad)
        Kr = np.real_if_close(np.fft.ifftn(self._K)).reshape(-1)
        return Kr[flat][:, :, None, None]


class ParabolicTwoBand:
    """The textbook two-band semiconductor in ``dim`` dimensions: eps_v(k) = -k^2/(2 m_h), eps_c(k) = E_g + k^2/(2 m_e),
    orbitals = bands (k-independent), a constant interband dipole ``dipole`` (bohr) along every axis, coupled in the
    mixed gauge (``has_connection``: H(k + A e) + E(t) e . A_conn with A_conn = dipole sigma_x).  No lattice: use
    explicit k points (a box grid)."""

    has_connection = True
    n_bands = 2

    def __init__(self, gap: float, mass_e: float, mass_h: float, dipole: float = 1.0, dim: int = 2) -> None:
        self.gap, self.mass_e, self.mass_h, self.dipole = float(gap), float(mass_e), float(mass_h), float(dipole)
        self.dim = int(dim)
        self.positions = np.zeros((2, self.dim))
        self.name = f"parabolic two-band (E_g={gap}, m_e={mass_e}, m_h={mass_h})"

    def H(self, k: np.ndarray) -> np.ndarray:
        k2 = np.sum(np.atleast_2d(np.asarray(k, float)) ** 2, axis=1)
        out = np.zeros((k2.size, 2, 2), complex)
        out[:, 0, 0] = -k2 / (2 * self.mass_h)
        out[:, 1, 1] = self.gap + k2 / (2 * self.mass_e)
        return out

    def grad_H(self, k: np.ndarray) -> np.ndarray:
        k = np.atleast_2d(np.asarray(k, float))
        out = np.zeros((k.shape[0], self.dim, 2, 2), complex)
        out[:, :, 0, 0] = -k / self.mass_h
        out[:, :, 1, 1] = k / self.mass_e
        return out

    def bands(self, k: np.ndarray) -> tuple:
        return np.linalg.eigh(self.H(k))

    def connection(self, k: np.ndarray) -> np.ndarray:
        n = np.atleast_2d(k).shape[0]
        out = np.zeros((n, self.dim, 2, 2), complex)
        out[:, :, 0, 1] = out[:, :, 1, 0] = self.dipole
        return out

    @property
    def reduced_mass(self) -> float:
        return self.mass_e * self.mass_h / (self.mass_e + self.mass_h)


# ----------------------------------------------------------------------------------------------- the self-energy
def _ground_state(V: np.ndarray, occ: np.ndarray) -> np.ndarray:
    return np.einsum("kab,b,kcb->kac", V, occ, V.conj())


def self_energy(kernel: Any, rho: np.ndarray, rho_eq: np.ndarray) -> np.ndarray:
    """Sigma(k) = -sum_k' K(k - k') o [rho(k') - rho_eq(k')] (n_k, b, b), hartree."""
    return -kernel.convolve(np.asarray(rho) - np.asarray(rho_eq))


def _velocity(model: Any, ks: np.ndarray, e: np.ndarray) -> np.ndarray:
    v = np.einsum("d,kdab->kab", e, model.grad_H(ks))
    if getattr(model, "has_connection", False):
        Hk, Ak = model.H(ks), np.einsum("d,kdab->kab", e, model.connection(ks))
        v = v + 1j * (np.einsum("kab,kbc->kac", Hk, Ak) - np.einsum("kab,kbc->kac", Ak, Hk))
    return v


# ------------------------------------------------------------------------------------------------- the Wannier equation
def _lobpcg_converged(lobpcg: Any, op: Any, x0: np.ndarray, prec: Any, *, tol: float, maxiter: int, restarts: int) -> tuple:
    """LOBPCG for the lowest eigenpairs, restarted from its own block while the residual norms |A x - lambda x| (checked
    here, the block being orthonormal) exceed ``tol``: on near-degenerate clusters (the 2p pair of the 2D exciton, a
    cluster at the block's edge) it stalls before ``maxiter``, where scipy's LOBPCG alone returns with the
    warning "not reaching the requested tolerance" (largest residuals 1.6e-7 to 2.4e-6 against 1e-7 for 3 or 5 states on box
    grids of 64 and 128 points per dimension). Returns the eigenpairs, the largest residual and the restarts used; a
    RuntimeWarning if the restarts do not reach ``tol``."""
    import warnings
    x = x0
    for attempt in range(int(restarts) + 1):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            w, x = lobpcg(op, x, M=prec, largest=False, tol=tol, maxiter=maxiter)
        for c in caught:                                    # its notices of non-convergence are decided below
            if "tolerance" not in str(c.message):
                warnings.warn(c.message, c.category, stacklevel=2)
        R = op.matmat(x) - x * np.asarray(w)[None, :]
        res = float(np.max(np.linalg.norm(R, axis=0) / np.linalg.norm(x, axis=0)))
        if res <= tol:
            return w, x, res, attempt
    warnings.warn(f"LOBPCG did not reach the residual {tol:.0e} after {restarts} restarts (largest residual {res:.1e})",
                  RuntimeWarning, stacklevel=2)
    return w, x, res, int(restarts)


def wannier_equation(model: Any, kernel: Any, *, n_occupied: int = 1, tda: bool = False, direction: Any = None,
                     n_states: Optional[int] = None, method: str = "dense") -> dict:
    """The linearized excitonic SBE on the kernel's grid (module docstring): ``energies`` (ascending excitation
    energies, hartree), ``binding`` (``transition_min``, the smallest transition energy on the grid, minus each energy:
    on a lattice the continuum edge of the same grid; on a cell-centred box grid the smallest transition lies above the
    band gap by the kinetic energy of the points nearest k = 0, so the gap is the reference there), the amplitudes ``X``
    (and ``Y`` without ``tda``) as (n_states, n_k, n_c, n_v) and the ``oscillator`` strengths along ``direction``.
    ``method="dense"`` diagonalizes the full matrices; ``"sparse"`` (Tamm-Dancoff only) finds the ``n_states`` lowest
    with the convolution as the matrix-vector product: by LOBPCG preconditioned with the transition energies when the
    orbitals are the bands on a box grid (a real symmetric problem, real FFTs; restarted from its own block until the
    residuals reach 1e-7), by Lanczos (scipy eigsh) otherwise; it also returns ``max_residual``, the largest |A x - E x|
    of the states, and ``restarts``."""
    k = kernel.k
    E, U = model.bands(k)
    nv = int(n_occupied)
    b = int(model.n_bands)
    nc = b - nv
    N = k.shape[0]
    e = np.zeros(model.dim) if direction is None else np.asarray(direction, float)
    if direction is None:
        e[0] = 1.0
    e = e / np.linalg.norm(e)
    dE = E[:, nv:, None] - E[:, None, :nv]                                   # (N, nc, nv)
    vb = _dag(U) @ _velocity(model, k, e) @ U
    vcv = vb[:, nv:, :nv]
    Uc, Uv = U[:, :, nv:], U[:, :, :nv]
    n_t = N * nc * nv
    if method == "sparse":
        if not tda:
            raise ValueError("the sparse method solves the Tamm-Dancoff problem (tda=True)")
        from scipy.sparse.linalg import LinearOperator, eigsh
        scalar = kernel.kind == "box" and np.allclose(U, np.eye(b)[None], atol=1e-13)   # orbitals = bands: one convolution

        def mv(x: np.ndarray) -> np.ndarray:
            X = np.asarray(x).reshape(N, nc, nv)
            if scalar:                                                   # a real symmetric problem
                return dE.reshape(-1) * np.asarray(x, float) - kernel.convolve_real(x)
            drho = Uc @ X @ _dag(Uv)
            Y = kernel.convolve(drho)
            return (dE * X - _dag(Uc) @ Y @ Uv).reshape(-1)
        m = int(n_states or 6)
        if scalar:                      # LOBPCG preconditioned by (eps_c - eps_v - sigma)^-1, sigma below the lowest state
            from scipy.sparse.linalg import lobpcg
            d = dE.reshape(-1)
            d0, span = float(d.min()), float(d.max() - d.min()) or 1.0
            trial = [1.0 / (1.0 + (d - d0) / (span * 10.0**-j)) ** 2 for j in range(8)]
            rq = [float(x @ mv(x) / (x @ x)) for x in trial]                 # Rayleigh quotients: upper bounds of the lowest
            best = int(np.argmin(rq))
            sigma = d0 - 2.0 * max(d0 - rq[best], 1e-6 * span)
            den = d - sigma
            prec = LinearOperator((n_t, n_t), matvec=lambda x: np.asarray(x).reshape(n_t, -1) / den[:, None],
                                  matmat=lambda x: np.asarray(x) / den[:, None], dtype=float)
            opm = LinearOperator((n_t, n_t), matvec=mv, matmat=lambda x: np.stack([mv(c) for c in np.asarray(x).T], 1), dtype=float)
            x0 = np.random.default_rng(0).standard_normal((n_t, m)) / den[:, None]
            x0[:, 0] = trial[best]
            w, vec, resid, restarts = _lobpcg_converged(lobpcg, opm, x0, prec, tol=1e-7, maxiter=500, restarts=4)
        else:
            op = LinearOperator((n_t, n_t), matvec=mv, dtype=complex)
            v0 = np.random.default_rng(0).standard_normal(n_t) + 0j                # a fixed start: deterministic results
            w, vec = eigsh(op, k=m, which="SA", tol=1e-10, v0=v0)
            resid = float(max(np.linalg.norm(mv(vec[:, i]) - w[i] * vec[:, i]) for i in range(m)))
            restarts = 0
        order = np.argsort(w)
        w, vec = w[order], vec[:, order]
        X = vec.T.reshape(m, N, nc, nv)
        osc = np.abs(np.einsum("skcv,kcv->s", np.conj(X), vcv)) ** 2 / N
        return {"energies": w, "X": X, "oscillator": osc, "transition_min": float(dE.min()),
                "binding": float(dE.min()) - w, "tda": True, "max_residual": resid, "restarts": restarts}
    Kd = kernel.dense()
    Ai = np.einsum("nac,jax,njab,jby,nbv->ncvjxy", np.conj(Uc), Uc, Kd, np.conj(Uv), Uv, optimize=True)
    Amat = -Ai.reshape(n_t, n_t)
    Amat[np.diag_indices(n_t)] += dE.reshape(-1)
    if tda:
        w, vec = np.linalg.eigh(0.5 * (Amat + _dag(Amat)))
        m = n_t if n_states is None else int(n_states)
        X = vec[:, :m].T.reshape(m, N, nc, nv)
        osc = np.abs(np.einsum("skcv,kcv->s", np.conj(X), vcv)) ** 2 / N
        return {"energies": w[:m], "X": X, "oscillator": osc, "transition_min": float(dE.min()),
                "binding": float(dE.min()) - w[:m], "tda": True}
    Bi = np.einsum("nac,jay,njab,jbx,nbv->ncvjxy", np.conj(Uc), Uv, Kd, np.conj(Uc), Uv, optimize=True)
    Bmat = -Bi.reshape(n_t, n_t)
    M = np.block([[Amat, Bmat], [-np.conj(Bmat), -np.conj(Amat)]])
    from scipy.linalg import eig
    w, vec = eig(M)
    keep = np.real(w) > 0
    w, vec = w[keep], vec[:, keep]
    order = np.argsort(np.real(w))
    w, vec = w[order], vec[:, order]
    Xv, Yv = vec[:n_t], vec[n_t:]
    norm = np.real(np.sum(np.abs(Xv) ** 2, axis=0) - np.sum(np.abs(Yv) ** 2, axis=0))
    Xv, Yv = Xv / np.sqrt(np.abs(norm)), Yv / np.sqrt(np.abs(norm))
    m = w.size if n_states is None else min(int(n_states), w.size)
    X = Xv[:, :m].T.reshape(m, N, nc, nv)
    Y = Yv[:, :m].T.reshape(m, N, nc, nv)
    osc = np.abs(np.einsum("skcv,kcv->s", np.conj(X), vcv) + np.einsum("skcv,kcv->s", np.conj(Y), np.conj(vcv))) ** 2 / N
    return {"energies": np.real(w[:m]), "imag_max": float(np.max(np.abs(np.imag(w)))) if w.size else 0.0, "X": X, "Y": Y,
            "oscillator": osc, "transition_min": float(dE.min()), "binding": float(dE.min()) - np.real(w[:m]), "tda": False}


# ---------------------------------------------------------------------------------------------------- the propagator
def hartree_matrix(kernel: Any) -> np.ndarray:
    """H_ab = sum_R V(|R + tau_b - tau_a|) over the Born-von Karman supercell of a :class:`LatticeKernel` (the q = 0
    sum of the orbital-resolved interaction): the Hartree potential at orbital a of a unit occupation of orbital b in
    every cell."""
    if not isinstance(kernel, LatticeKernel):
        raise TypeError("the Hartree term needs the orbitals of a lattice kernel")
    v = np.asarray(kernel.values)
    nb = v.shape[-1]
    return np.real(v.reshape(-1, nb, nb).sum(axis=0))


def sbe_excitonic(model: Any, field: Callable, t: np.ndarray, *, interaction: Optional[Interaction] = None,
                  kernel: Any = None, direction: Any = None, n_k: Any = 96, n_occupied: int = 1, T2: Optional[float] = None,
                  T1: Optional[float] = None, dephasing: str = "plain", tolerance: Optional[float] = None,
                  width: float = THUEMMLER_WIDTH, record_every: int = 1, hartree: bool = False, exchange: bool = True,
                  spin_degeneracy: int = 2) -> dict:
    """The excitonic SBE of the module docstring on the grid of ``kernel`` (default: the lattice kernel of
    ``interaction`` on the Monkhorst-Pack grid of ``n_k``), the field ``field(t)`` (a.u.) on the uniform grid ``t``,
    with the band-basis relaxation ``dephasing`` (``"plain"``, ``"subspace"``, ``"smooth"``; T2, T1, ``tolerance``,
    ``width`` as in :func:`solids.dephasing.sbe_velocity_gauge_dephasing`). Returns t, ``current`` (with the exchange
    velocity), ``current_bare``, the conduction population, the trace, ``sigma_max`` (the largest |Sigma| at each
    recorded time, hartree) and the settings; with K = 0 the outputs of ``sbe_velocity_gauge``. ``hartree`` adds the
    time-dependent Hartree (local-field) term Sigma^H_aa(t) = g sum_b H_ab dn_b(t), dn_b = sum_k w_k [rho - rho_eq]_bb
    (:func:`hartree_matrix`; g = ``spin_degeneracy`` electrons per band; k-independent, so it adds nothing to the
    velocity; it vanishes when all orbitals sit at one site, since sum_b dn_b = 0); ``exchange=False`` leaves the Fock
    term out."""
    if dephasing not in ("plain", "subspace", "smooth"):
        raise ValueError("the excitonic propagator takes the band-basis kinds 'plain', 'subspace' or 'smooth'")
    if kernel is None:
        if interaction is None:
            raise ValueError("give an interaction or a kernel")
        kernel = LatticeKernel(model, interaction, n_k)
    e = np.zeros(model.dim) if direction is None else np.asarray(direction, float)
    if direction is None:
        e[0] = 1.0
    e = e / np.linalg.norm(e)
    tol = THUEMMLER_WIDTH if tolerance is None else float(tolerance)
    k, w = kernel.k, kernel.weights
    t = np.asarray(t, float)
    dt = t[1] - t[0]
    Et = np.asarray(field(t), float)
    A = -np.concatenate([[0.0], np.cumsum(0.5 * (Et[1:] + Et[:-1]) * dt)])
    nb = int(model.n_bands)
    nocc = int(n_occupied)
    occ = np.zeros(nb)
    occ[:nocc] = 1.0
    conn = bool(getattr(model, "has_connection", False))
    H_now = model.H(k + A[0] * e)
    Eb, Vb = np.linalg.eigh(H_now)
    rho = _ground_state(Vb, occ)
    eq_now = rho.copy()
    Hh = float(spin_degeneracy) * hartree_matrix(kernel) if hartree else None
    xf = 1.0 if exchange else 0.0

    def self_energy_of(d: np.ndarray) -> np.ndarray:
        out = -xf * kernel.convolve(d) if xf else np.zeros_like(d)
        if Hh is not None:
            dn = np.real(np.einsum("k,kbb->b", w, d))
            out = out + np.diag(Hh @ dn)[None, :, :]
        return out

    def with_dipole(H: np.ndarray, ks: np.ndarray, Ef: float) -> np.ndarray:
        return H + Ef * np.einsum("d,kdab->kab", e, model.connection(ks)) if conn else H

    def step(r: np.ndarray, H: np.ndarray, tau: float) -> np.ndarray:
        Em, Vm = np.linalg.eigh(H)
        U = (Vm * np.exp(-1j * Em * tau)[:, None, :]) @ _dag(Vm)
        r = U @ r @ _dag(U)
        if T2 is not None or T1 is not None:
            rb = _dag(Vm) @ r @ Vm
            rb = relax_band_basis(rb, Em, tau, T2=T2, T1=T1, occ=occ, kind=dephasing, tolerance=tol, width=width)
            r = Vm @ rb @ _dag(Vm)
        return r

    cur: list = []
    bare: list = []
    pop: list = []
    tr: list = []
    tt: list = []
    smax: list = []
    for i in range(len(t)):
        drho = rho - eq_now
        sig = self_energy_of(drho)
        if i % record_every == 0:
            ks = k + A[i] * e
            v = _velocity(model, ks, e)
            jb = -float(np.real(np.einsum("k,kab,kba->", w, rho, v)))
            dsig = -xf * kernel.convolve_gradient(drho, e)
            if conn:
                Ak = np.einsum("d,kdab->kab", e, model.connection(ks))
                dsig = dsig + 1j * (sig @ Ak - Ak @ sig)
            cur.append(jb - float(np.real(np.einsum("k,kab,kba->", w, rho, dsig))))
            bare.append(jb)
            rb = _dag(Vb) @ rho @ Vb                                     # Vb: the bands of H(k + A_i e)
            pop.append(float(np.real(np.einsum("k,kbb->", w, rb[:, nocc:, nocc:]))))
            tr.append(float(np.real(np.einsum("k,kbb->", w, rho))))
            smax.append(float(np.max(np.abs(sig))))
            tt.append(t[i])
        if i == len(t) - 1:
            break
        # predictor: half step with the Hamiltonian at t_i (rho_{n+1/2} to O(dt^2) is all the midpoint rule needs)
        r_half = step(rho, with_dipole(H_now, k + A[i] * e, Et[i]) + sig, 0.5 * dt)
        H_next = model.H(k + A[i + 1] * e)
        Eb, Vb = np.linalg.eigh(H_next)
        eq_next = _ground_state(Vb, occ)
        sig_half = self_energy_of(r_half - 0.5 * (eq_now + eq_next))
        ks_mid = k + 0.5 * (A[i] + A[i + 1]) * e
        rho = step(rho, with_dipole(model.H(ks_mid), ks_mid, 0.5 * (Et[i] + Et[i + 1])) + sig_half, dt)
        H_now, eq_now = H_next, eq_next
    return {"t": np.array(tt), "current": np.array(cur), "current_bare": np.array(bare), "conduction_population": np.array(pop),
            "trace": np.array(tr), "sigma_max": np.array(smax), "k_points": len(k), "gauge": "velocity",
            "kernel": kernel.kind, "dephasing": dephasing, "T2": T2, "T1": T1, "hartree": bool(hartree),
            "exchange": bool(exchange)}


# ----------------------------------------------------------------------------------------------------------- spectra
def peak_frequency(t: np.ndarray, signal: np.ndarray, omega_range: Sequence[float], *, t_start: Optional[float] = None,
                   n_scan: int = 400) -> dict:
    """The frequency (a.u.) of the largest Blackman-Harris-windowed Fourier amplitude |sum_n w_n s_n exp(i omega t_n)|
    of ``signal`` (from ``t_start``) within ``omega_range``: a scan of ``n_scan`` frequencies refined by a bounded
    scalar search.  Returns ``omega``, the amplitude, and the window's main-lobe half-width 8 pi / T."""
    from scipy.optimize import minimize_scalar
    t = np.asarray(t, float)
    s = np.asarray(signal, float)
    sel = t >= (t[0] if t_start is None else float(t_start))
    ts, ss = t[sel], s[sel]
    x = (ts - ts[0]) / (ts[-1] - ts[0])
    win = 0.35875 - 0.48829 * np.cos(2 * np.pi * x) + 0.14128 * np.cos(4 * np.pi * x) - 0.01168 * np.cos(6 * np.pi * x)
    ws = (ss - np.sum(win * ss) / np.sum(win)) * win

    def amp(om: float) -> float:
        return float(abs(np.sum(ws * np.exp(1j * om * (ts - ts[0])))))
    lo, hi = float(omega_range[0]), float(omega_range[1])
    grid = np.linspace(lo, hi, int(n_scan))
    vals = np.array([amp(o) for o in grid])
    j = int(np.argmax(vals))
    a, b = grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]
    res = minimize_scalar(lambda o: -amp(o), bounds=(a, b), method="bounded", options={"xatol": 1e-12 * max(1.0, hi)})
    return {"omega": float(res.x), "amplitude": float(-res.fun), "half_width": float(8 * np.pi / (ts[-1] - ts[0])),
            "edge": bool(j == 0 or j == grid.size - 1)}
