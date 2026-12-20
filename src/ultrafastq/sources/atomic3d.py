# SPDX-License-Identifier: MIT
"""The connected dipole kernel of the driven 3D atom as an emission source.

To second order in the coupling to the harmonic modes, their quantum state is fixed by the mean dipole of the driven
atom and its connected two-time correlation K(t, t') = <d(t) d(t')> - <d(t)><d(t')> (Heisenberg operators; Gorlach,
Neufeld, Rivera, Cohen and Kaminer, Nat. Commun. 11, 4598 (2020); Stammer et al., Phys. Rev. Lett. 132, 143603 (2024)).
:mod:`ultrafastq.sources.atomic` computes both for the one-dimensional atom; this module
computes them for one active electron in a central potential on the grids of the 3D solvers,
:class:`~ultrafastq.tdse3d.solver.TDSE3D` (uniform Numerov grid, length gauge) and
:class:`~ultrafastq.tdse3d.fedvr.TDSE3DFEDVR`, with the field along z (m conserved).  Atomic units throughout.

**Equations.**  The state is phi[l, j], the reduced radial functions of l = |m| .. l_max at the points r_j; the inner
product is w sum conj(a) b, with w = dr on the Numerov grid and w = 1 for the FE-DVR coefficients.  The dipole
d = z = r cos(theta) couples l to l +- 1: (z phi)_l = r [c_{l-1} phi_{l-1} + c_l phi_{l+1}], c_l = <l+1, m|cos theta|l, m>
(:func:`~ultrafastq.tdse3d.propagate.coupling_coefficients`).  The acceleration operator replaces r by -dV/dr; its mean
then carries the solver's -E(t), which the connected kernel cannot.  Both act on the l <= l_max space of the solver
(the truncated operator, Hermitian there).  For an s state the equal-time value <a a> of the acceleration grows as
1/dr (the 1/r^4 of (dV/dr)^2 at a Coulomb nucleus; 5.6, 14.8 and 35.0 for hydrogen at dr = 0.2, 0.1 and 0.05), so the
acceleration kernel has no fine-grid limit and is broadband; the dipole kernel is the converged emission source.  For
t_k >= t_j, in the Schroedinger picture,

    <d(t_k) d(t_j)> = <psi(t_k)| d |chi_j(t_k)>,      chi_j(t) = U(t, t_j) d psi(t_j),

so the kernel on the source times t_j = t[::stride] needs psi and the injected states chi_j propagated forward
together: chi_j joins the stack at t_j and moves with psi to the last source time.  The upper triangle is the Hermitian
conjugate, K(t_j, t_k) = conj K(t_k, t_j).

**Propagation.**  :class:`StackPropagator` is the solver's split step for a stack phi[s, l, j] under one field: a
Crank-Nicolson half step of the atomic Hamiltonian with the solver's factorization (the scheme of Qprop: Bauer and Koval,
Comput. Phys. Commun. 174, 396 (2006); on the FE-DVR grid the banded LU of :class:`~ultrafastq.tdse3d.fedvr.TDSE3DFEDVR`),
the exact even-odd-even rotations of the l pairs by E r cos(theta) with the field at the middle of the step, and the
second half step.  With numba it runs the compiled kernels of :mod:`ultrafastq.tdse3d.batch` over all (state, l) rows and
all (state, r) columns; without, the NumPy references of :mod:`~ultrafastq.tdse3d.propagate` broadcast over the stack.
The arithmetic of every member is the solver's, so one state reproduces :meth:`TDSE3D.run` bit for bit on the compiled
route and to round-off on NumPy (:func:`run_stack`).

**Cost and memory.**  The interval after sample k propagates 1 + (the number of source times up to t_k) states.  With
R source times every ``stride`` of n_t samples and n_sub steps per sample that is n_sub [(n_t - 1) + stride R (R - 1)/2]
single-state steps, about R/2 + 1 single runs: linear in R (:func:`kernel_budget_3d`).  The stack holds R + 1 states of
(l_max - |m| + 1) N complex numbers.

**Source times.** The kernel is exact on its source times, but the trapezoid contraction with the modes
(:func:`~ultrafastq.correlations.cumulants_from_kernel`) aliases every frequency of K above pi/dt_src onto the mode
frequencies, and the ground state's dipole fluctuations reach far into the continuum (|<n|z|0>|^2 falls as a power of
the energy for a Coulomb nucleus). For hydrogen at 800 nm (dr 0.1, r_max 200, the coupling switched with the sin^2
envelope, the frequencies of the Crank-Nicolson step) the largest field-free photon number of H3-H21 is 5e-6 g^2 for two
cycles and 5e-8 g^2 for eight in the limit (the time integral), but 8.6 and 63 g^2 with source times every 2.2 a.u. and
8e-3 and 0.1 g^2 every 0.55 a.u. (``docs/engine_numbers_atoms_media.py source3d``): a kernel needs source spacings of
0.5 a.u. or less (cell atomic-source-qed-fock used 0.2 a.u.) and a stride-halving check, while the accumulator route
below, with a source time at every step, meets the limit. :func:`field_free_photon_numbers` gives that floor on any
source times without forming the kernel, and its limit for the sin^2-switched coupling (the floor can also be
subtracted).

**Accumulator route.**  When only the modes are wanted, the kernel need not be stored.  With P_qk =
exp(i q omega t_k) w_k f_k (trapezoid weight w, envelope f) and C_kj = <d psi(t_k)|U(t_k, t_j) d psi(t_j)> for k >= j,
one accumulator per mode, A_q(t) = sum_{t_j <= t} P_qj U(t, t_j) d psi(t_j), is propagated with psi (U is linear, so
the absorber changes nothing).  With o_kq = <d psi(t_k)|A_q(t_k)> taken before the injection at t_k, d_k =
<d psi(t_k)|d psi(t_k)> and a_q = sum_k P_qk <d(t_k)>, the contractions of the kernel route are

    N = g^2 [S + D + S^H - conj(a) a^T],   S = sum_k conj(p_k) o_k^T,   D = sum_k conj(p_k) p_k^T d_k,
    M = -g^2 [T + E + T^T - a a^T],        T = sum_k p_k o_k^T,         E = sum_k p_k p_k^T d_k,

(:func:`mode_moments_3d`): 1 + n_modes single runs whatever the number of source times, which can then be every step.

**Absorber and positivity.**  The Crank-Nicolson factor (1 + B)^-1 (1 - B), B = a W + i a A (A the real symmetric
effective Hamiltonian of the grid, W >= 0 the absorbing potential), is a contraction, and the pair rotations are unitary,
so every step is a contraction.  Halmos's unitary dilation of a contraction (Halmos, Summa Brasil. Math. 2, 125 (1950)),
applied step by step with a fresh ancilla on which d vanishes, makes the computed lower triangle <Psi_0|D_k D_j|Psi_0>
with Hermitian Heisenberg operators D_k of a unitary evolution.  K is therefore a Gram matrix (a covariance), Hermitian and
positive semidefinite with or without the absorber.  It describes the unabsorbed electron (the absorbed part leaves into
the ancillas, where d = 0): the same truncation as the mean dipole.

**Closed form.**  Without field and absorber the half step multiplies an eigenstate of the discretized Hamiltonian of
energy E by exp(-2i arctan(h E/4)), so for an initial eigenstate |0> of block l_0

    K(t, t') = sum_n |<n|d|0>|^2 exp(-i (w_n - w_0)(t - t')),      w = (4/h) arctan(h E/4),

over the eigenstates n of the blocks l_0 +- 1 of the same discretized Hamiltonian (:func:`sum_over_states_kernel`),
exact for every step h; w_n - w_0 = E_n - E_0 + O(h^2).  K(t, t) = sum_n |<n|d|0>|^2 = <0|d d|0> is the sum rule.

Checks (``tests/test_atomic3d.py``): one state of the stack reproduces the solver's run bit for bit and the members of a
stack are independent; the mean dipole and acceleration of a kernel run equal the solver's (uniform and FE-DVR grids);
the field-free kernel is the sum over states to round-off (dipole and acceleration on the uniform grid, the dipole on the
FE-DVR grid); the driven kernel with the absorber is Hermitian and positive semidefinite (both grids); without the
absorber the upper triangle equals the Gram matrix of
the states d psi(t_j) back-propagated to t = 0 with the inverse step (an independent route to K(t, t') =
conj K(t', t)); the NumPy route equals the NumPy solver and the compiled route to round-off; the operation count and
the memory follow the closed form, linear in the number of source times; the Gaussian state of the harmonic modes is
physical; the field-free kernel of a 2p state (two blocks) is the sum over states; the accumulator route equals the
kernel route on the same source times, and with source times at every step its field-free photon numbers are the
time integral of the closed form (no aliasing).
"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional, Sequence

import numpy as np
import numpy.typing as npt

__all__ = ["StackPropagator", "run_stack", "dipole_kernel_3d", "kernel_budget_3d", "mode_moments_3d", "block_eigensystem",
           "sum_over_states_kernel", "field_free_photon_numbers", "tdse3d_source"]


# ------------------------------------------------------------------------------------------------ NumPy references
def _angular_stack_numpy(phi: np.ndarray, r: np.ndarray, c: np.ndarray, E: float, tau: float, start: int) -> None:
    """The pair rotations of :func:`~ultrafastq.tdse3d.propagate.length_gauge_step` (NumPy) for every member."""
    k = np.arange(start, phi.shape[1] - 1, 2)
    if k.size == 0:
        return
    b = E * np.outer(c[k], r) * tau
    cb, sb = np.cos(b), np.sin(b)
    x, y = phi[:, k].copy(), phi[:, k + 1].copy()
    phi[:, k] = cb * x - 1j * sb * y
    phi[:, k + 1] = cb * y - 1j * sb * x


class _NumerovStackCN:
    """The NumPy half step of :class:`~ultrafastq.tdse3d.propagate.AtomicPropagator` for a stack: the same arithmetic,
    on the radius-major layout x[j, s, l] so that every sweep step is one contiguous row operation."""

    def __init__(self, ap: Any) -> None:
        self.r_d, self.r_lo, self.r_up = (np.ascontiguousarray(a.T) for a in (ap.r_d, ap.r_lo, ap.r_up))
        self.a_lo, self.cp, self.inv_den = (np.ascontiguousarray(a.T) for a in (ap.a_lo, ap.cp, ap.inv_den))

    def __call__(self, phi: np.ndarray) -> None:
        x = np.ascontiguousarray(phi.transpose(2, 0, 1))
        d = self.r_d[:, None, :] * x
        d[1:] += self.r_lo[:, None, :] * x[:-1]
        d[:-1] += self.r_up[:, None, :] * x[1:]
        n = x.shape[0]
        d[0] *= self.inv_den[0]
        for j in range(1, n):
            d[j] = (d[j] - self.a_lo[j - 1] * d[j - 1]) * self.inv_den[j]
        for j in range(n - 2, -1, -1):
            d[j] -= self.cp[j] * d[j + 1]
        phi[:] = d.transpose(1, 2, 0)


# ------------------------------------------------------------------------------------------------ the propagator
class StackPropagator:
    """The split step of a 3D solver (length gauge) for a stack of states phi[s, l, j] under one field.

    ``solver`` is a :class:`~ultrafastq.tdse3d.solver.TDSE3D` or a :class:`~ultrafastq.tdse3d.fedvr.TDSE3DFEDVR`; ``h``
    the step (a.u.).  :meth:`step` advances every member by h in place with the field E (a.u.) taken at the middle of the
    step: half step, pair rotations, half step, as :meth:`TDSE3D.run`.  ``backend``: None for the solver's own (numba
    when available), ``"numba"`` or ``"numpy"`` (the uniform grid; the FE-DVR propagator of the solver needs numba)."""

    def __init__(self, solver: Any, h: float, *, backend: Optional[str] = None) -> None:
        from ..tdse3d.fedvr import FEDVRGrid
        from ..tdse3d.propagate import HAVE_NUMBA
        self.h = float(h)
        self.fedvr = isinstance(solver.grid, FEDVRGrid)
        self.r = np.asarray(solver.grid.r, float)
        self.c = np.asarray(solver.c, float)
        self.dVdr = np.asarray(solver.dVdr, float)
        self.shape = (len(solver.l_values), int(solver.grid.n))
        self.weight = 1.0 if self.fedvr else float(solver.grid.dr)
        self._cn_nb: Optional[Callable[..., None]] = None
        self._ang_nb: Optional[Callable[..., None]] = None
        r = self.r
        if self.fedvr:
            if backend == "numpy" or not HAVE_NUMBA:
                raise RuntimeError("the FE-DVR propagator of the solver needs numba")
            from ..tdse3d.fedvr import FEDVRAtomicPropagator
            V_fe = np.array([solver.potential.V(r) + l * (l + 1) / (2 * r**2) + solver.V_abs for l in solver.l_values])
            self._fe = FEDVRAtomicPropagator(solver.grid, V_fe, 0.5 * self.h)
            self.backend = "numba"
        else:
            if getattr(solver, "gauge", "length") != "length":
                raise NotImplementedError("the stack is propagated in the length gauge")
            from ..tdse3d.propagate import AtomicPropagator
            from ..tdse3d.states import radial_potential
            V_full = np.array([radial_potential(solver.grid, solver.potential, int(l)) + solver.V_abs for l in solver.l_values])
            want = str(getattr(solver, "backend", "auto")) if backend is None else str(backend)
            self._ap = AtomicPropagator(solver.grid, V_full, solver.l_values, 0.5 * self.h, backend=want)
            self.backend = self._ap.backend
        if self.backend == "numba":
            from ..tdse3d import batch as _batch
            self._cn_nb = getattr(_batch, "_cn_sweep_batch", None)
            self._ang_nb = getattr(_batch, "_angular_batch", None)
            if self._ang_nb is None or (not self.fedvr and self._cn_nb is None):     # pragma: no cover - partial numba
                if self.fedvr:
                    raise RuntimeError("the batched kernels of tdse3d.batch are not available")
                self.backend = "numpy"
        if not self.fedvr and self.backend == "numpy":
            self._cn_np = _NumerovStackCN(self._ap)

    def half(self, phi: np.ndarray) -> None:
        """The atomic Crank-Nicolson half step (h/2) of every member, in place."""
        if self.fedvr:
            for s in range(phi.shape[0]):
                self._fe(phi[s])
        elif self._cn_nb is not None and self.backend == "numba":
            ap = self._ap
            self._cn_nb(phi, ap.r_lo, ap.r_d, ap.r_up, ap.a_lo, ap.cp, ap.inv_den)
        else:
            self._cn_np(phi)

    def interaction(self, phi: np.ndarray, E: float) -> None:
        """exp(-i E r cos(theta) h) by the even-odd-even splitting of the l pairs, for every member, in place."""
        h = self.h
        if self._ang_nb is not None and self.backend == "numba":
            Es = np.full(phi.shape[0], float(E))
            for tau, start in ((0.5 * h, 0), (h, 1), (0.5 * h, 0)):
                self._ang_nb(phi, self.r, self.c, Es, tau, start)
        else:
            for tau, start in ((0.5 * h, 0), (h, 1), (0.5 * h, 0)):
                _angular_stack_numpy(phi, self.r, self.c, float(E), tau, start)

    def step(self, phi: np.ndarray, E: float) -> None:
        """One step h of every member of phi[s, l, j] (C-contiguous complex), the field E at the middle of the step."""
        self.half(phi)
        self.interaction(phi, E)
        self.half(phi)

    def expect_cos(self, phi: np.ndarray, f: np.ndarray) -> np.ndarray:
        """<cos(theta) f(r)> of every member, 2 Re sum_l c_l w sum_j conj(phi_{l+1}) f phi_l (the solver's formula)."""
        v = 2 * np.sum(self.c[None, :] * np.real(np.sum(np.conj(phi[:, 1:]) * f[None, None, :] * phi[:, :-1], axis=2)), axis=1)
        return np.asarray(v if self.fedvr else v * self.weight, float)

    def norm(self, phi: np.ndarray) -> np.ndarray:
        """w sum |phi|^2 of every member."""
        v = np.sum(np.abs(phi) ** 2, axis=(1, 2))
        return np.asarray(v if self.fedvr else v * self.weight, float)

    def apply_cos(self, phi: np.ndarray, f: np.ndarray) -> np.ndarray:
        """f(r) cos(theta) phi for one state phi[l, j] on the l <= l_max space: f [c_{l-1} phi_{l-1} + c_l phi_{l+1}]."""
        out = np.zeros_like(phi)
        out[1:] += self.c[:, None] * phi[:-1]
        out[:-1] += self.c[:, None] * phi[1:]
        out *= f[None, :]
        return out


# ------------------------------------------------------------------------------------------------ grids and fields
def _solver_time_grid(pulse: Any, pts_per_cycle: int) -> np.ndarray:
    """The sample times of :meth:`TDSE3D.run` (k T / pts_per_cycle, k < N_c pts_per_cycle)."""
    omega = float(pulse.omega)
    if omega <= 0:
        omega = 1.0
    T = 2 * np.pi / omega
    n_t = int(round(pulse.n_cycles * pts_per_cycle))
    return np.linspace(0.0, pulse.n_cycles * T, n_t, endpoint=False)


def _time_axis(t: Optional[npt.ArrayLike], pulse_or_field: Any, pts_per_cycle: int) -> np.ndarray:
    """``t`` as a uniform float grid, or the solver's grid of the pulse when ``t`` is None."""
    if t is None:
        if not (hasattr(pulse_or_field, "omega") and hasattr(pulse_or_field, "n_cycles")):
            raise ValueError("t is needed unless the field is a pulse of tdse3d.pulses")
        t_arr = _solver_time_grid(pulse_or_field, pts_per_cycle)
    else:
        t_arr = np.asarray(t, float)
    if t_arr.ndim != 1 or t_arr.size < 2 or not np.allclose(np.diff(t_arr), t_arr[1] - t_arr[0], rtol=1e-9, atol=0):
        raise ValueError("t must be a uniform grid of at least two points")
    return t_arr


def _substeps(t: np.ndarray, dt: float) -> tuple[int, float]:
    """The steps per sample interval and the step, as the solver: n_sub = ceil(interval / dt), h = interval / n_sub."""
    sample = float(t[1] - t[0])
    n_sub = int(np.ceil(sample / float(dt) - 1e-9))
    return n_sub, sample / n_sub


class _Field:
    """The field of a pulse (its ``field`` method), a function of time, or samples on the time grid (linear between
    them), evaluated as :meth:`TDSE3D.run` evaluates a pulse."""

    def __init__(self, pulse_or_field: Any, t: np.ndarray) -> None:
        self.t = t
        self.span = float(t[1] - t[0])
        self.fn: Optional[Callable[[float], float]] = None
        self.samples: Optional[np.ndarray] = None
        if hasattr(pulse_or_field, "field") and callable(pulse_or_field.field):
            p = pulse_or_field
            self.fn = lambda x: float(p.field(np.array([x]))[0])
        elif callable(pulse_or_field):
            f = pulse_or_field
            self.fn = lambda x: float(f(x))
        else:
            F = np.asarray(pulse_or_field, float)
            if F.shape != t.shape:
                raise ValueError("a sampled field must have the shape of the time grid")
            self.samples = F

    @property
    def known_after_last(self) -> bool:
        return self.fn is not None

    def at_sample(self, k: int) -> float:
        if self.fn is not None:
            return self.fn(float(self.t[k]))
        return float(np.asarray(self.samples)[k])

    def mid_step(self, k: int, s: int, h: float) -> float:
        """E at t_k + (s + 1/2) h."""
        if self.fn is not None:
            return self.fn(self.t[k] + (s + 0.5) * h)
        F = np.asarray(self.samples)
        return float(F[k] + (F[k + 1] - F[k]) * (s + 0.5) * h / self.span)


def _initial_state(solver: Any, shape: tuple[int, int], psi0: Optional[npt.ArrayLike]) -> np.ndarray:
    if psi0 is not None:
        p = np.asarray(psi0, complex)
        if p.shape != shape:
            raise ValueError(f"psi0 must have the shape {shape} (l, r) of the solver's state")
        return p
    phi = np.zeros(shape, complex)
    phi[int(solver.l_init) - abs(int(solver.m))] = solver.phi_init
    return phi


# ------------------------------------------------------------------------------------------------ stack runs
def run_stack(solver: Any, states: npt.ArrayLike, pulse_or_field: Any, t: Optional[npt.ArrayLike] = None, *,
              dt: float = 0.05, pts_per_cycle: int = 200, backend: Optional[str] = None) -> dict[str, Any]:
    """Propagate a stack of states (S, L, N), or one state (L, N), through the samples of ``t`` (a.u.; default the
    solver's time grid of the pulse) as :meth:`TDSE3D.run` does: at every sample the dipole <z>, the acceleration
    -<cos(theta) dV/dr> - E and the norm of every member, then the steps to the next sample.  After the last sample the
    steps of one more interval follow when the field is a pulse or a function, so that the final state is the solver's.
    ``pulse_or_field``: a pulse of :mod:`~ultrafastq.tdse3d.pulses`, a function E(t) or samples on ``t``.  Returns ``t``,
    ``dipole``, ``acceleration`` and ``norm`` (S, n_t), the final ``phi`` (S, L, N), the step ``dt`` and the
    ``backend``."""
    t_arr = _time_axis(t, pulse_or_field, pts_per_cycle)
    n_sub, h = _substeps(t_arr, dt)
    prop = StackPropagator(solver, h, backend=backend)
    phi = np.array(states, complex)
    if phi.ndim == 2:
        phi = phi[None]
    if phi.shape[1:] != prop.shape:
        raise ValueError(f"the states must have the shape (S, {prop.shape[0]}, {prop.shape[1]})")
    phi = np.ascontiguousarray(phi)
    fld = _Field(pulse_or_field, t_arr)
    n_t = t_arr.size
    S = phi.shape[0]
    dip, acc, nrm = np.empty((S, n_t)), np.empty((S, n_t)), np.empty((S, n_t))
    for k in range(n_t):
        Ek = fld.at_sample(k)
        dip[:, k] = prop.expect_cos(phi, prop.r)
        acc[:, k] = -prop.expect_cos(phi, prop.dVdr) - Ek
        nrm[:, k] = prop.norm(phi)
        if k == n_t - 1 and not fld.known_after_last:
            break
        for s in range(n_sub):
            prop.step(phi, fld.mid_step(k, s, h))
    return {"t": t_arr, "dipole": dip, "acceleration": acc, "norm": nrm, "phi": phi, "dt": h, "backend": prop.backend}


def kernel_budget_3d(n_l: int, n_r: int, n_t: int, n_sub: int, stride: int = 1) -> dict[str, float]:
    """The cost of :func:`dipole_kernel_3d` on n_t samples with n_sub steps per sample and a source time every ``stride``
    samples, for n_l partial waves of n_r radial points: R = (n_t - 1) // stride + 1 source times;
    ``state_steps`` = n_sub [(n_t - 1) + stride R (R - 1)/2] single-state steps; ``single_runs`` = state_steps over the
    n_sub (n_t - 1) steps of one run; ``point_steps`` = n_l n_r state_steps (the unit of work); ``memory_bytes`` of the
    stack, 16 (R + 1) n_l n_r, and of the kernel, 16 R^2."""
    if int(n_t) < 2 or int(n_sub) < 1:
        raise ValueError("n_t >= 2 samples and n_sub >= 1 steps per sample")
    stride = max(int(stride), 1)
    R = (int(n_t) - 1) // stride + 1
    steps = int(n_sub) * ((int(n_t) - 1) + stride * R * (R - 1) // 2)
    return {"n_sources": float(R), "state_steps": float(steps), "single_runs": steps / (int(n_sub) * (int(n_t) - 1)),
            "point_steps": float(steps) * int(n_l) * int(n_r), "memory_bytes": 16.0 * (R + 1) * int(n_l) * int(n_r),
            "kernel_bytes": 16.0 * R * R}


def dipole_kernel_3d(solver: Any, pulse_or_field: Any, t: Optional[npt.ArrayLike] = None, *, stride: int = 1,
                     dt: float = 0.05, operator: str = "dipole", envelope: Optional[npt.ArrayLike] = None,
                     pts_per_cycle: int = 200, psi0: Optional[npt.ArrayLike] = None,
                     backend: Optional[str] = None) -> dict[str, Any]:
    """The mean and the connected two-time kernel of the dipole of a driven 3D atom (module docstring).

    ``solver``: a length-gauge :class:`~ultrafastq.tdse3d.solver.TDSE3D` or a :class:`~ultrafastq.tdse3d.fedvr.TDSE3DFEDVR`
    (grid, potential, absorber, initial state).  ``pulse_or_field``: a pulse of :mod:`~ultrafastq.tdse3d.pulses`, a
    function E(t) or samples on ``t`` (linear between them).  ``t``: the uniform sample grid (a.u.; default the solver's
    grid of the pulse, ``pts_per_cycle`` per cycle); the source times are t[::stride]; ``dt`` the largest step (the
    step is the sample interval over ceil(interval/dt), as the solver).  ``operator``: ``"dipole"`` (z) or
    ``"acceleration"`` (-cos(theta) dV/dr; the mean includes -E(t), the connected kernel cannot).  ``envelope`` (on t)
    multiplies the operator in the coupling (kernel f(t) f(t') K, mean f(t) <d(t)>).  ``psi0`` replaces the solver's
    initial state (an (L, N) array).

    Returns ``t`` (the source times), ``mean`` and ``kernel`` (Hermitian; on the source times, with the envelope),
    ``t_full``, ``mean_full`` and ``norm`` (every sample, without the envelope: the solver's dipole or acceleration and
    norm), the step ``dt``, ``n_sub``, ``n_sources``, the operation count ``state_steps`` and ``single_runs`` (the cost
    in single propagations), ``memory_bytes`` (stack and kernel), ``wall_time_s``, ``backend`` and ``grid``."""
    t0 = time.perf_counter()
    t_arr = _time_axis(t, pulse_or_field, pts_per_cycle)
    n_sub, h = _substeps(t_arr, dt)
    prop = StackPropagator(solver, h, backend=backend)
    if operator == "dipole":
        f = prop.r
    elif operator == "acceleration":
        f = -prop.dVdr
    else:
        raise ValueError("operator must be 'dipole' or 'acceleration'")
    fld = _Field(pulse_or_field, t_arr)
    n_t = t_arr.size
    env = np.ones(n_t) if envelope is None else np.asarray(envelope, float)
    if env.shape != t_arr.shape:
        raise ValueError("the envelope must be sampled on t")
    keep = np.arange(0, n_t, max(int(stride), 1))
    n_src = keep.size
    L, N = prop.shape
    batch = np.zeros((n_src + 1, L, N), complex)                  # row 0: the state; rows 1..: the injected states
    batch[0] = _initial_state(solver, prop.shape, psi0)
    K = np.zeros((n_src, n_src), complex)
    m_src = np.zeros(n_src)
    mean_full, norm = np.empty(n_t), np.empty(n_t)
    w = prop.weight
    active, r, steps = 1, 0, 0
    for k in range(n_t):
        m = float(prop.expect_cos(batch[:1], f)[0])
        mean_full[k] = m - fld.at_sample(k) if operator == "acceleration" else m
        norm[k] = float(prop.norm(batch[:1])[0])
        if r < n_src and keep[r] == k:
            Opsi = prop.apply_cos(batch[0], f)
            if active > 1:                                         # <psi(t_k)| O |chi_j(t_k)>, t_j < t_k
                ov = (batch[1:active].reshape(active - 1, L * N) @ np.conj(Opsi).ravel()) * w
                K[r, : active - 1] = ov - m * m_src[: active - 1]
            K[r, r] = float(np.real(np.vdot(Opsi, Opsi))) * w - m * m
            m_src[r] = m
            batch[active] = Opsi
            active += 1
            r += 1
        if k == n_t - 1:
            break
        rows = active if r < n_src else 1                          # after the last source time only psi (the mean)
        stack = batch[:rows]
        for s in range(n_sub):
            prop.step(stack, fld.mid_step(k, s, h))
        steps += rows * n_sub
    Kc = np.tril(K) + np.tril(K, -1).conj().T
    er = env[keep]
    single = n_sub * (n_t - 1)
    return {"t": t_arr[keep], "mean": er * mean_full[keep], "kernel": Kc * np.outer(er, er), "t_full": t_arr,
            "mean_full": mean_full, "norm": norm, "dt": h, "n_sub": n_sub, "operator": operator, "stride": int(stride),
            "n_sources": int(n_src), "state_steps": int(steps), "single_runs": steps / single if single else 0.0,
            "memory_bytes": int(batch.nbytes + K.nbytes), "wall_time_s": time.perf_counter() - t0,
            "backend": prop.backend, "grid": "fedvr" if prop.fedvr else "numerov", "shape": prop.shape}


# ------------------------------------------------------------------------------------------------ accumulator route
def mode_moments_3d(solver: Any, pulse_or_field: Any, t: Optional[npt.ArrayLike] = None, *, orders: Sequence[int],
                    omega: Optional[float] = None, coupling: float = 1.0, stride: int = 1, dt: float = 0.05,
                    operator: str = "dipole", envelope: Optional[npt.ArrayLike] = None, pts_per_cycle: int = 200,
                    psi0: Optional[npt.ArrayLike] = None, backend: Optional[str] = None) -> dict[str, Any]:
    """The displacement and second moments of the harmonic modes q omega (``orders``; ``omega`` defaults to the
    pulse's) by the accumulator route (module docstring): the state and one accumulator per mode,
    A_q(t) = sum_{t_j <= t} P_qj U(t, t_j) d psi(t_j) with P_qj = exp(i q omega t_j) w_j f(t_j) (trapezoid weights w on
    the source times t[::stride], f the envelope), are propagated together, and the contractions of the kernel route
    (:func:`~ultrafastq.correlations.cumulants_from_kernel` with the kernel and mean of :func:`dipole_kernel_3d`) follow
    from <d psi(t_k)|A_q(t_k)> at the source times: equal to the kernel route on the same source times to round-off.
    The cost is 1 + n_modes single runs whatever the number of source times, so they can be every step (a sample
    interval of one step: ``t`` with spacing at most ``dt``, ``stride`` 1), where the contraction does not alias.  The
    other arguments are those of :func:`dipole_kernel_3d`.  Returns ``alpha``, ``normal``, ``pair`` (the convention of
    :meth:`~ultrafastq.correlations.Cumulants.moments`, coupling ``coupling``), ``moments`` (a
    :class:`~ultrafastq.states.protocol.Moments`), ``modes``, ``t`` (the source times), ``t_full``, ``mean_full`` and
    ``norm`` (every sample), ``dt``, ``n_sub``, ``n_sources``, ``n_states``, ``state_steps``, ``single_runs``,
    ``memory_bytes``, ``wall_time_s``, ``backend`` and ``grid``."""
    from ..modes import harmonic_spec
    from ..numerics import quadrature
    from ..states.protocol import Moments
    t0 = time.perf_counter()
    w_drv = float(omega) if omega is not None else float(getattr(pulse_or_field, "omega", 0.0))
    if w_drv <= 0:
        raise ValueError("omega: give the driver frequency (the field has none)")
    t_arr = _time_axis(t, pulse_or_field, pts_per_cycle)
    n_sub, h = _substeps(t_arr, dt)
    prop = StackPropagator(solver, h, backend=backend)
    if operator == "dipole":
        f = prop.r
    elif operator == "acceleration":
        f = -prop.dVdr
    else:
        raise ValueError("operator must be 'dipole' or 'acceleration'")
    fld = _Field(pulse_or_field, t_arr)
    n_t = t_arr.size
    env = np.ones(n_t) if envelope is None else np.asarray(envelope, float)
    if env.shape != t_arr.shape:
        raise ValueError("the envelope must be sampled on t")
    keep = np.arange(0, n_t, max(int(stride), 1))
    n_src = keep.size
    modes = harmonic_spec(w_drv, list(orders))
    ts = t_arr[keep]
    P = np.exp(1j * np.outer([md.center for md in modes], ts)) * (quadrature.weights(ts) * env[keep])[None, :]
    nm = len(modes)
    L, N = prop.shape
    batch = np.zeros((1 + nm, L, N), complex)                    # row 0: the state; rows 1..: the accumulators
    batch[0] = _initial_state(solver, prop.shape, psi0)
    S, T, D, Ed = (np.zeros((nm, nm), complex) for _ in range(4))
    a_conn, a_mean = np.zeros(nm, complex), np.zeros(nm, complex)
    mean_full, norm = np.empty(n_t), np.empty(n_t)
    w = prop.weight
    r, steps = 0, 0
    for k in range(n_t):
        m = float(prop.expect_cos(batch[:1], f)[0])
        mean_full[k] = m - fld.at_sample(k) if operator == "acceleration" else m
        norm[k] = float(prop.norm(batch[:1])[0])
        if r < n_src and keep[r] == k:
            Opsi = prop.apply_cos(batch[0], f)
            o = (batch[1:].reshape(nm, L * N) @ np.conj(Opsi).ravel()) * w    # <O psi(t_k)| A_q(t_k-)>, before injection
            dd = float(np.real(np.vdot(Opsi, Opsi))) * w
            p = P[:, r]
            S += np.outer(np.conj(p), o)
            T += np.outer(p, o)
            D += np.outer(np.conj(p), p) * dd
            Ed += np.outer(p, p) * dd
            a_conn += p * m
            a_mean += p * mean_full[k]
            batch[1:] += p[:, None, None] * Opsi[None]
            r += 1
        if k == n_t - 1:
            break
        rows = 1 + nm if r < n_src else 1                            # after the last source time only psi (the mean)
        stack = batch[:rows]
        for s in range(n_sub):
            prop.step(stack, fld.mid_step(k, s, h))
        steps += rows * n_sub
    g = float(coupling)
    Nm = g * g * (S + D + np.conj(S).T - np.outer(np.conj(a_conn), a_conn))
    Mm = -g * g * (T + Ed + T.T - np.outer(a_conn, a_conn))
    Nm, Mm = 0.5 * (Nm + Nm.conj().T), 0.5 * (Mm + Mm.T)
    alpha = -1j * g * a_mean
    single = n_sub * (n_t - 1)
    return {"alpha": alpha, "normal": Nm, "pair": Mm, "moments": Moments(alpha, Nm, Mm, 2, modes), "modes": modes,
            "t": ts, "t_full": t_arr, "mean_full": mean_full, "norm": norm, "dt": h, "n_sub": n_sub, "operator": operator,
            "stride": int(stride), "n_sources": int(n_src), "n_states": 1 + nm, "state_steps": int(steps),
            "single_runs": steps / single if single else 0.0, "memory_bytes": int(batch.nbytes),
            "wall_time_s": time.perf_counter() - t0, "backend": prop.backend, "grid": "fedvr" if prop.fedvr else "numerov"}


# ------------------------------------------------------------------------------------------------ closed form
def block_eigensystem(solver: Any, l: int) -> tuple[np.ndarray, np.ndarray]:
    """The eigenvalues (ascending, a.u.) and eigenvectors (columns, normalized as the solver's states:
    w sum |v|^2 = 1) of the discretized Hamiltonian of partial wave ``l`` without the absorber: the Numerov
    H_eff = M^-1 H_l of the uniform grid (symmetric; symmetrized against round-off), or T + V_l on the FE-DVR grid.
    Dense (a few seconds at 2,000 points); cached on the solver, whose grid and potential do not change."""
    from ..tdse3d.fedvr import FEDVRGrid
    cache = getattr(solver, "_atomic3d_blocks", None)
    if cache is None:
        cache = {}
        solver._atomic3d_blocks = cache
    lv = int(l)
    if lv not in cache:
        cache[lv] = _block_eigensystem(solver, lv, isinstance(solver.grid, FEDVRGrid))
    E, V = cache[lv]
    return E, V


def _block_eigensystem(solver: Any, lv: int, fedvr: bool) -> tuple[np.ndarray, np.ndarray]:
    g = solver.grid
    if fedvr:
        rr = g.r
        H = np.real(g.hamiltonian_dense(solver.potential.V(rr) + lv * (lv + 1) / (2 * rr**2)))
        wgt = 1.0
    else:
        from ..tdse3d.states import radial_potential
        lo, di, up = g.hamiltonian_bands(radial_potential(g, solver.potential, lv), lv)
        ml, md, mu = g.m_bands(lv)
        Hm = np.diag(di) + np.diag(up, 1) + np.diag(lo, -1)
        Mm = np.diag(md) + np.diag(mu, 1) + np.diag(ml, -1)
        H = np.linalg.solve(Mm, Hm)
        wgt = float(g.dr)
    E, V = np.linalg.eigh(0.5 * (H + H.T))
    return E, V / np.sqrt(wgt)


def _transitions(solver: Any, operator: str, state: Optional[int], h: Optional[float]) -> dict[str, Any]:
    """The eigenstate |0> of block l_0 and its transitions to the blocks l_0 +- 1 of the discretized Hamiltonian:
    energies, weights |<n|O|0>|^2 and frequencies w_n - w_0 with w = (4/h) arctan(h E/4) (h None: w = E)."""
    if operator not in ("dipole", "acceleration"):
        raise ValueError("operator must be 'dipole' or 'acceleration'")
    from ..tdse3d.fedvr import FEDVRGrid
    m = abs(int(solver.m))
    l0 = int(solver.l_init)
    L = len(solver.l_values)
    E0s, V0 = block_eigensystem(solver, l0)
    i0 = int(np.argmin(np.abs(E0s - float(solver.E_init)))) if state is None else int(state)
    E0 = float(E0s[i0])
    v0 = V0[:, i0] * np.sign(V0[np.argmax(np.abs(V0[:, i0])), i0])
    wgt = 1.0 if isinstance(solver.grid, FEDVRGrid) else float(solver.grid.dr)
    rr = np.asarray(solver.grid.r, float)
    f = rr if operator == "dipole" else -np.asarray(solver.dVdr, float)
    psi0 = np.zeros((L, rr.size), complex)
    psi0[l0 - m] = v0

    def freq(E: np.ndarray) -> np.ndarray:
        return np.asarray(E if h is None else (4.0 / float(h)) * np.arctan(float(h) * E / 4.0), float)
    energies: dict[int, np.ndarray] = {}
    weights: dict[int, np.ndarray] = {}
    dws: dict[int, np.ndarray] = {}
    for lp in (l0 - 1, l0 + 1):
        if lp < m or lp - m >= L:
            continue
        cc = float(solver.c[min(l0, lp) - m])
        En, Vn = block_eigensystem(solver, lp)
        dn = cc * (Vn.T @ (f * v0)) * wgt
        energies[lp], weights[lp], dws[lp] = En, dn**2, freq(En) - freq(np.array([E0]))[0]
    radius = max([float(np.max(np.abs(E0s)))] + [float(np.max(np.abs(x))) for x in energies.values()])
    return {"psi0": psi0, "energy": E0, "energies": energies, "weights": weights, "dw": dws, "spectral_radius": radius}


def sum_over_states_kernel(solver: Any, t: npt.ArrayLike, *, h: Optional[float] = None, operator: str = "dipole",
                           state: Optional[int] = None) -> dict[str, Any]:
    """The field-free kernel of an eigenstate of the solver's discretized Hamiltonian in closed form (module docstring):
    |0> the ``state``-th eigenstate of the initial block l_0 (default: the one nearest the solver's initial energy) and
    K(t, t') = sum_n |<n|O|0>|^2 exp(-i (w_n - w_0)(t - t')) over the eigenstates of the blocks l_0 +- 1, with
    w = (4/h) arctan(h E/4) for the Crank-Nicolson step h (None: the exact w = E).  O is z or -cos(theta) dV/dr
    (``operator``).  Returns ``kernel`` (on ``t``, a.u.), ``psi0`` (the eigenstate as a state of the solver: the start of
    :func:`dipole_kernel_3d` for the comparison), its ``energy``, ``energies`` and ``weights`` |<n|O|0>|^2 per block,
    the sum rule ``sum_rule`` = <0|O O|0> and the ``spectral_radius`` max |E| of the blocks (the condition number of a
    Crank-Nicolson step h is 1 + h E/4, and E eps bounds the error of every eigenvalue)."""
    tr = _transitions(solver, operator, state, h)
    tt = np.asarray(t, float)
    tau = tt[:, None] - tt[None, :]
    K = np.zeros(tau.shape, complex)
    for lp, wn in tr["weights"].items():
        dw = tr["dw"][lp]
        for i in range(tt.size):                                   # row by row: memory n_states x n_t
            K[i] += wn @ np.exp(-1j * np.outer(dw, tau[i]))
    return {"kernel": K, "psi0": tr["psi0"], "energy": tr["energy"], "energies": tr["energies"], "weights": tr["weights"],
            "sum_rule": float(sum(float(np.sum(x)) for x in tr["weights"].values())),
            "spectral_radius": tr["spectral_radius"]}


def field_free_photon_numbers(solver: Any, t: Optional[npt.ArrayLike] = None, *, orders: Sequence[int], omega: float,
                              tau: Optional[float] = None, h: Optional[float] = None,
                              envelope: Optional[npt.ArrayLike] = None, coupling: float = 1.0, operator: str = "dipole",
                              state: Optional[int] = None, chunk: int = 256) -> dict[str, Any]:
    """The photon numbers N_qq of the harmonic modes q omega from the field-free kernel of an eigenstate (module
    docstring, "Source times"; :func:`sum_over_states_kernel` for |0>, ``h`` and ``operator``), without forming the
    kernel.  On the source times ``t``: the trapezoid contraction of the kernel route,
    g^2 sum_n |<n|O|0>|^2 |sum_k w_k f_k exp(i W_n t_k)|^2 with W_n = q omega + w_n - w_0 and the envelope f sampled
    on t (default 1): the aliasing floor of a kernel on those source times.  With ``tau`` instead of ``t``: the time
    integral for the coupling switched by sin^2(pi t/tau) over [0, tau],
    g^2 sum_n |<n|O|0>|^2 sin^2(W_n tau/2) a^4 / (W_n^2 (W_n^2 - a^2)^2), a = 2 pi/tau (W_n away from 0 and +-a, as
    for a ground state): the limit of source times at every step.  Returns ``N`` per mode (units of g^2 for
    ``coupling`` 1), the ``orders`` and the largest value ``max``."""
    from ..numerics import quadrature
    tr = _transitions(solver, operator, state, h)
    g2 = float(coupling) ** 2
    q = [int(x) for x in orders]
    N = np.zeros(len(q))
    if (t is None) == (tau is None):
        raise ValueError("give either the source times t or the switching time tau")
    if tau is not None:
        a = 2 * np.pi / float(tau)
        for i, qq in enumerate(q):
            for lp, wn in tr["weights"].items():
                W = qq * float(omega) + tr["dw"][lp]
                den = W**2 * (W**2 - a * a) ** 2
                if np.min(np.abs(den)) < 1e-12 * a**6:
                    raise ValueError("a frequency W_n lies at 0 or +-2 pi/tau: the closed form needs it away from them")
                N[i] += g2 * float(np.sum(wn * np.sin(W * float(tau) / 2) ** 2 * a**4 / den))
    else:
        tt = np.asarray(t, float)
        fw = quadrature.weights(tt) * (np.ones(tt.size) if envelope is None else np.asarray(envelope, float))
        for i, qq in enumerate(q):
            for lp, wn in tr["weights"].items():
                W = qq * float(omega) + tr["dw"][lp]
                for c0 in range(0, W.size, int(chunk)):                # states in chunks: memory chunk x n_t
                    S = np.exp(1j * np.outer(W[c0:c0 + int(chunk)], tt)) @ fw
                    N[i] += g2 * float(np.sum(wn[c0:c0 + int(chunk)] * np.abs(S) ** 2))
    return {"N": N, "orders": q, "max": float(np.max(N))}


# ------------------------------------------------------------------------------------------------ the source
def tdse3d_source(solver: Any, pulse_or_field: Any, t: Optional[npt.ArrayLike] = None, *, orders: Sequence[int],
                  omega: Optional[float] = None, coupling: float = 1e-3, operator: str = "dipole", stride: int = 1,
                  dt: float = 0.05, envelope: Optional[npt.ArrayLike] = None, mode_couplings: Optional[Sequence[float]] = None,
                  pts_per_cycle: int = 200, backend: Optional[str] = None) -> Any:
    """A driven 3D atom as an order-2 :class:`~ultrafastq.sources.KernelSource` of the harmonic modes q omega
    (``orders``; ``omega`` defaults to the pulse's) with the coupling ``coupling`` (the cumulants scale as coupling^n;
    per-mode couplings are applied by the caller, :func:`ultrafastq.sources.atomic.gaussian_covariance`): the interface
    of :func:`ultrafastq.sources.atomic.tdse_source`, the kernel of :func:`dipole_kernel_3d`. ``meta`` records the grid,
    the step, the stride, the operation count and the memory of the run."""
    from ..modes import harmonic_spec
    from . import KernelSource
    w = float(omega) if omega is not None else float(getattr(pulse_or_field, "omega", 0.0))
    if w <= 0:
        raise ValueError("omega: give the driver frequency (the field has none)")
    kd = dipole_kernel_3d(solver, pulse_or_field, t, stride=stride, dt=dt, operator=operator, envelope=envelope,
                          pts_per_cycle=pts_per_cycle, backend=backend)
    meta = {"provenance": "derived", "operator": operator, "dt": kd["dt"], "stride": int(stride),
            "correlation": "exact (one active electron, 3D)", "mode_couplings": mode_couplings, "grid": kd["grid"],
            "l_max": int(np.max(solver.l_values)), "m": int(solver.m), "n_r": int(kd["shape"][1]),
            "state_steps": kd["state_steps"], "single_runs": kd["single_runs"], "memory_bytes": kd["memory_bytes"],
            "wall_time_s": kd["wall_time_s"]}
    return KernelSource(kd["mean"].astype(complex), kd["kernel"], kd["t"], harmonic_spec(w, list(orders)), float(coupling),
                        "tdse3d_atomic", meta=meta)
