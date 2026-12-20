# SPDX-License-Identifier: MIT
"""Propagators for i d/dt psi = H(t) psi.

The engines of the library propagate with second-order schemes: split-operator (1D TDSE), Crank-Nicolson with an
Arnoldi coupling step (3D TDSE, irECS), the exponential midpoint (QED-HHG).  This module holds the shared Krylov steps
and the higher-order alternatives, each with an error estimate that the caller can read:

* :func:`lanczos_expm` -- exp(-i tau A) v by Lanczos, with the defect-based a-posteriori bound
  ||error|| <= beta_m ||v|| int_0^tau |e_m^T exp(-i s T_m) e_1| ds (Hochbruck and Lubich 1997; Jawecki, Auzinger and Koch,
  BIT Numer. Math. 60, 157 (2020)), a strict upper bound for Hermitian A; for complex-symmetric A (exterior complex
  scaling) the Lanczos recursion uses the bilinear product v^T w and the bound is an estimate.  Steps that do not
  converge within ``m_max`` are split in halves.
* :func:`arnoldi_expm` -- exp(-i tau A) v for a general A (non-normal, with no symmetry the Lanczos recursion could use,
  such as the coupling A(t) p_z of :mod:`~ultrafastq.tdse3d.irecs`, complex skew-symmetric on the complex-scaled grid; ``tau`` may be complex), by Arnoldi with modified Gram-Schmidt on the Krylov space of B = -i tau A.  The step is
  accepted when the a-posteriori estimate beta h_{m+1,m} |e_m^T exp(H_m) e_1| falls below ``tol`` ||v||: the norm of the
  defect r(s) = y'(s) - B y(s) of the Krylov solution y(s) = beta V_m exp(s H_m) e_1 at the end of the step (Saad,
  SIAM J. Numer. Anal. 29, 209 (1992); Hochbruck and Lubich 1997).  The error is int_0^1 exp((1 - s) B) r(s) ds, so the
  estimate bounds it where exp(s B) is a contraction and the defect grows along the step (as s^(m-1) once the
  iteration converges: then the estimate exceeds the error by about the Krylov dimension m); otherwise it is an
  estimate (the irECS coupling is no contraction on the scaled grid; on its p_z and on random non-normal, complex
  skew-symmetric, triangular and dissipative matrices the error of a single step stayed below half the estimate, record
  ``engines_krylov``).  Steps that do not converge within ``m_max`` are split in halves and the estimates of the
  substeps summed: a bound where exp(s B) is a contraction, while an exponential that amplifies the earlier substeps'
  errors can exceed the sum (by up to a factor 3 on random growing ones).  The irECS propagation runs on it, bit for bit as on the private Arnoldi step it replaces.
* :func:`lanczos_expm_fixed` -- the Lanczos exponential with a fixed Krylov dimension and no branching, written for an
  array namespace ``xp``: with ``jax.numpy`` it compiles under ``jax.jit``.
* :func:`chebyshev_expm` -- the Chebyshev expansion (Tal-Ezer and Kosloff, J. Chem. Phys. 81, 3967 (1984)) for
  Hermitian A with known spectral bounds: the field-free segments, where one long step replaces many.
* :class:`FieldHamiltonian` -- H(t) = H0 + sum_i f_i(t) V_i given by matrix-vector products, so that the linear
  combinations of H at several times that Magnus integrators need are again one matrix-vector product.
* :func:`magnus_step`, :func:`propagate`, :func:`adaptive_propagate` -- the exponential midpoint (order 2), the
  commutator-free Magnus integrator CFM4 of order 4 with two exponentials at the Gauss points (Blanes and Moan,
  Appl. Numer. Math. 56, 1519 (2006); Alvermann and Fehske, J. Comput. Phys. 230, 5930 (2011)), and its symmetric
  triple-jump composition of order 6 (Yoshida 1990), with step-doubling error control.
* :func:`convergence_order` -- the observed order of a scheme against a fine reference, the check every scheme passes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

__all__ = ["lanczos_expm", "arnoldi_expm", "lanczos_expm_fixed", "chebyshev_expm", "FieldHamiltonian", "magnus_step", "propagate",
           "adaptive_propagate", "convergence_order", "SCHEMES"]

SCHEMES = ("midpoint", "cfm4", "cfm6")
_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)
_CF4_A1 = (3.0 - 2.0 * math.sqrt(3.0)) / 12.0
_CF4_A2 = (3.0 + 2.0 * math.sqrt(3.0)) / 12.0
_CF4_C = (0.5 - math.sqrt(3.0) / 6.0, 0.5 + math.sqrt(3.0) / 6.0)
_TJ_X1 = 1.0 / (2.0 - 2.0 ** 0.2)
_TJ_X0 = 1.0 - 2.0 * _TJ_X1


# --------------------------------------------------------------------------------------------- Krylov exponentials
def _defect_integral(T: np.ndarray, tau: float) -> float:
    """int_0^|tau| |e_m^T exp(-i s T) e_1| ds for a small symmetric (Hermitian or complex-symmetric) tridiagonal T."""
    m = T.shape[0]
    if np.iscomplexobj(T) and np.max(np.abs(np.imag(T))) > 0:
        lam, Q = np.linalg.eig(T)
        Qi = np.linalg.inv(Q)
        coef = Q[m - 1, :] * Qi[:, 0]
    else:
        lam, Q = np.linalg.eigh(np.real(T))
        coef = Q[m - 1, :] * Q[0, :]
    s = 0.5 * abs(tau) * (_GL_X + 1.0)
    vals = np.abs(np.exp(-1j * np.sign(tau) * np.outer(s, lam)) @ coef)
    return float(0.5 * abs(tau) * np.dot(_GL_W, vals))


def lanczos_expm(matvec: Callable[[np.ndarray], np.ndarray], v: np.ndarray, tau: float, *, m_max: int = 40, tol: float = 1e-12,
                 hermitian: bool = True, _depth: int = 0) -> tuple[np.ndarray, float, int]:
    """exp(-i tau A) v with A given by ``matvec`` (see the module docstring).  Returns the vector, the error bound
    (absolute, summed over substeps; the Krylov truncation error, to which round-off adds about 1e-15 ||v|| per product)
    and the number of matrix-vector products."""
    v = np.asarray(v, complex)
    beta0 = float(np.linalg.norm(v))
    if beta0 == 0.0 or tau == 0.0:
        return v.copy(), 0.0, 0
    shape = v.shape
    n = v.size
    V = np.zeros((m_max + 1, n), complex)
    alpha = np.zeros(m_max, complex if not hermitian else float)
    betas = np.zeros(m_max, complex if not hermitian else float)
    if hermitian:
        V[0] = v.ravel() / beta0
    else:
        nrm = np.sqrt(np.sum(v.ravel() ** 2))                       # bilinear normalization v^T v = 1
        if abs(nrm) < 1e-300:
            raise ValueError("complex-symmetric Lanczos breaks down: v^T v = 0")
        V[0] = v.ravel() / nrm
    scale = beta0 if hermitian else complex(np.sqrt(np.sum(v.ravel() ** 2)))
    nmv = 0
    for j in range(m_max):
        w = np.asarray(matvec(V[j].reshape(shape)), complex).ravel()
        nmv += 1
        if hermitian:
            a = float(np.real(np.vdot(V[j], w)))
            w = w - a * V[j] - (betas[j - 1] * V[j - 1] if j else 0.0)
            # one step of reorthogonalization against the whole basis keeps the recursion stable
            w = w - V[: j + 1].T @ (np.conj(V[: j + 1]) @ w)
            b = float(np.linalg.norm(w))
        else:
            a = complex(np.sum(V[j] * w))
            w = w - a * V[j] - (betas[j - 1] * V[j - 1] if j else 0.0)
            w = w - V[: j + 1].T @ (V[: j + 1] @ w)
            b = complex(np.sqrt(np.sum(w * w)))
        alpha[j] = a
        m = j + 1
        T = np.diag(alpha[:m]) + np.diag(betas[: m - 1], 1) + np.diag(betas[: m - 1], -1)
        # A V_m = V_m T_m + w e_m^T: the defect of the Krylov solution is w e_m^T exp(-i s T_m) e_1 times the scale of v
        err = float(np.linalg.norm(w)) * abs(scale) * _defect_integral(T, tau)
        if err <= tol * beta0 or abs(b) < 1e-14 * max(1.0, abs(a)):
            if hermitian:
                lam, Q = np.linalg.eigh(np.real(T))
                y = Q @ (np.exp(-1j * tau * lam) * Q[0, :])
            else:
                from scipy.linalg import expm
                y = expm(-1j * tau * T)[:, 0]
            out = scale * (y @ V[:m])
            return out.reshape(shape), float(err), nmv
        betas[j] = b
        V[j + 1] = w / b
    if _depth > 30:
        raise RuntimeError("the Krylov exponential does not converge")
    half, e1, n1 = lanczos_expm(matvec, v, 0.5 * tau, m_max=m_max, tol=tol, hermitian=hermitian, _depth=_depth + 1)
    out, e2, n2 = lanczos_expm(matvec, half, 0.5 * tau, m_max=m_max, tol=tol, hermitian=hermitian, _depth=_depth + 1)
    return out, e1 + e2, nmv + n1 + n2


def arnoldi_expm(matvec: Callable[[np.ndarray], np.ndarray], v: np.ndarray, tau: complex, *, m_max: int = 40,
                 tol: float = 1e-12) -> tuple[np.ndarray, float, int]:
    """exp(-i tau A) v for a general A given by ``matvec`` (``tau`` may be complex), by Arnoldi on the Krylov space of
    B = -i tau A with the defect estimate of the module docstring.  Returns the vector (the shape of ``v``), the error
    estimate (absolute, summed over substeps) and the number of matrix-vector products (those of the steps that were
    split included)."""
    return _arnoldi_step(matvec, np.asarray(v, complex), -1j * tau, int(m_max), float(tol), 0)


def _arnoldi_step(matvec: Callable[[np.ndarray], np.ndarray], v: np.ndarray, c: complex, m_max: int, tol: float,
                  depth: int) -> tuple[np.ndarray, float, int]:
    """exp(c A) v: Arnoldi with modified Gram-Schmidt on the Krylov space of c A, accepted when beta h_{m+1,m}
    |e_m^T exp(H_m) e_1| < tol beta or the space is invariant; otherwise two steps of c/2.  The order of the operations
    is fixed, so that the stored irECS results (``ECSVelocityAtom._expv``) repeat bit for bit."""
    from scipy.linalg import expm
    v0 = v.ravel()
    beta = np.linalg.norm(v0)
    if beta == 0.0 or c == 0.0:
        return v.copy(), 0.0, 0
    shape = v.shape
    V = np.zeros((m_max + 1, v0.size), complex)
    H = np.zeros((m_max + 1, m_max), complex)
    V[0] = v0 / beta
    for j in range(m_max):
        w = (c * np.asarray(matvec(V[j].reshape(shape)), complex)).ravel()
        for i in range(j + 1):
            H[i, j] = np.vdot(V[i], w)
            w = w - H[i, j] * V[i]
        H[j + 1, j] = np.linalg.norm(w)
        E = expm(H[: j + 1, : j + 1])
        err = abs(H[j + 1, j]) * abs(E[j, 0]) * beta                 # the defect of the Krylov solution at the step's end
        if err < tol * beta or abs(H[j + 1, j]) < 1e-300:
            return (beta * (E[:, 0] @ V[: j + 1])).reshape(shape), float(err), j + 1
        V[j + 1] = w / H[j + 1, j]
    if depth > 30:
        raise RuntimeError("the Krylov exponential does not converge")
    half, e1, n1 = _arnoldi_step(matvec, v, 0.5 * c, m_max, tol, depth + 1)   # not converged: two half steps
    out, e2, n2 = _arnoldi_step(matvec, half, 0.5 * c, m_max, tol, depth + 1)
    return out, e1 + e2, m_max + n1 + n2


def lanczos_expm_fixed(matvec: Callable, v: Any, tau: float, m: int, xp: Any = np) -> Any:
    """exp(-i tau A) v by Hermitian Lanczos with a fixed Krylov dimension ``m`` and full reorthogonalization, written
    for the array namespace ``xp`` (NumPy or ``jax.numpy``: no data-dependent branches, so it compiles under jit)."""
    beta0 = xp.linalg.norm(v)
    q = v / beta0
    Q = [q]
    alphas, betas = [], []
    for j in range(int(m)):
        w = matvec(Q[j])
        a = xp.real(xp.vdot(Q[j], w))
        Qm = xp.stack(Q)
        w = w - Qm.T @ (xp.conj(Qm) @ w)
        w = w - Qm.T @ (xp.conj(Qm) @ w)
        b = xp.linalg.norm(w)
        alphas.append(a)
        if j < m - 1:
            betas.append(b)
            Q.append(w / b)
    al = xp.stack(alphas)
    T = xp.diag(al)
    if m > 1:
        be = xp.stack(betas)
        T = T + xp.diag(be, 1) + xp.diag(be, -1)
    lam, U = xp.linalg.eigh(T)
    y = U @ (xp.exp(-1j * tau * lam) * U[0, :])
    return beta0 * (y @ xp.stack(Q))


def chebyshev_expm(matvec: Callable[[np.ndarray], np.ndarray], v: np.ndarray, tau: float, e_min: float, e_max: float, *,
                   tol: float = 1e-14) -> tuple[np.ndarray, int]:
    """exp(-i tau A) v for Hermitian A with its spectrum inside [e_min, e_max]: sum_k a_k T_k(A') v with
    A' = (A - c)/h, c = (e_max + e_min)/2, h = (e_max - e_min)/2, a_k = (2 - delta_k0) (-i)^k J_k(tau h) e^{-i tau c},
    truncated where |J_k(tau h)| falls below ``tol`` past k = tau h.  Returns the vector and the number of products."""
    from scipy.special import jv
    v = np.asarray(v, complex)
    c, h = 0.5 * (e_max + e_min), 0.5 * (e_max - e_min)
    if h <= 0:
        return np.exp(-1j * tau * c) * v, 0
    x = tau * h
    kmax = int(x + 10 * x ** (1 / 3) + 40)
    J = jv(np.arange(kmax + 1), x)
    last = np.nonzero(np.abs(J) > tol)[0]
    K = int(last[-1]) + 1 if last.size else 1
    t0, t1 = v, (np.asarray(matvec(v), complex) - c * v) / h
    acc = J[0] * t0 + 2 * (-1j) * J[1] * t1 if K > 1 else J[0] * t0
    nmv = 1
    for k in range(2, K):
        t2 = 2 * (np.asarray(matvec(t1), complex) - c * t1) / h - t0
        nmv += 1
        acc = acc + 2 * ((-1j) ** k) * J[k] * t2
        t0, t1 = t1, t2
    return np.exp(-1j * tau * c) * acc, nmv


# ---------------------------------------------------------------------------------------------- Hamiltonians
@dataclass
class FieldHamiltonian:
    """H(t) = H0 + sum_i f_i(t) V_i, each operator a matrix-vector product (``H0``, ``couplings``), each f_i a function
    of time (``fields``).  ``hermitian`` False marks a complex-symmetric H (exterior complex scaling).
    ``spectral_bounds`` (e_min, e_max) bound the spectrum of H0 for Chebyshev segments.  ``krylov="arnoldi"`` takes the
    exponentials by :func:`arnoldi_expm` (full orthogonalization; for strongly non-normal operators, where the
    complex-symmetric Lanczos recursion loses accuracy) instead of :func:`lanczos_expm`."""
    H0: Callable[[np.ndarray], np.ndarray]
    couplings: Sequence[Callable[[np.ndarray], np.ndarray]] = ()
    fields: Sequence[Callable[[float], float]] = ()
    hermitian: bool = True
    spectral_bounds: Optional[tuple] = None
    calls: dict = field(default_factory=lambda: {"matvec": 0})
    krylov: str = "lanczos"

    def combination(self, w0: float, wf: Sequence[float]) -> Callable[[np.ndarray], np.ndarray]:
        """The product of w0 H0 + sum_i wf_i V_i."""
        ops = [(float(w0), self.H0)] + [(complex(c), V) for c, V in zip(wf, self.couplings) if c != 0]

        def mv(x):
            self.calls["matvec"] += 1
            out = ops[0][0] * np.asarray(ops[0][1](x), complex)
            for c, V in ops[1:]:
                out = out + c * np.asarray(V(x), complex)
            return out
        return mv

    def at(self, t: float) -> Callable[[np.ndarray], np.ndarray]:
        return self.combination(1.0, [f(t) for f in self.fields])


def _expm(H: FieldHamiltonian, mv: Callable, psi: np.ndarray, tau: float, tol: float, m_max: int) -> tuple[np.ndarray, float, int]:
    if H.krylov == "arnoldi":                     # general (non-normal) operators: exterior complex scaling
        return arnoldi_expm(mv, psi, tau, m_max=m_max, tol=tol)
    return lanczos_expm(mv, psi, tau, m_max=m_max, tol=tol, hermitian=H.hermitian)


def _cfm4(H: FieldHamiltonian, psi: np.ndarray, t: float, dt: float, tol: float, m_max: int) -> tuple[np.ndarray, float, int]:
    f1 = [f(t + _CF4_C[0] * dt) for f in H.fields]
    f2 = [f(t + _CF4_C[1] * dt) for f in H.fields]
    # first exponential: a2 H(t1) + a1 H(t2); second: a1 H(t1) + a2 H(t2)   (a1 + a2 = 1/2)
    m1 = H.combination(0.5, [_CF4_A2 * x + _CF4_A1 * y for x, y in zip(f1, f2)])
    m2 = H.combination(0.5, [_CF4_A1 * x + _CF4_A2 * y for x, y in zip(f1, f2)])
    p1, e1, n1 = _expm(H, m1, psi, dt, tol, m_max)
    p2, e2, n2 = _expm(H, m2, p1, dt, tol, m_max)
    return p2, e1 + e2, n1 + n2


def magnus_step(H: FieldHamiltonian, psi: np.ndarray, t: float, dt: float, scheme: str = "cfm4", *, tol: float = 1e-12,
                m_max: int = 40) -> tuple[np.ndarray, float, int]:
    """One step t -> t + dt: ``"midpoint"`` (exp(-i dt H(t + dt/2)), order 2), ``"cfm4"`` (order 4, two exponentials) or
    ``"cfm6"`` (the triple jump of CFM4, order 6).  Returns the state, the Krylov error bound and the products."""
    if scheme == "midpoint":
        return _expm(H, H.at(t + 0.5 * dt), psi, dt, tol, m_max)
    if scheme == "cfm4":
        return _cfm4(H, psi, t, dt, tol, m_max)
    if scheme == "cfm6":
        err = nmv = 0
        tt = t
        for x in (_TJ_X1, _TJ_X0, _TJ_X1):
            psi, e, n = _cfm4(H, psi, tt, x * dt, tol, m_max)
            err, nmv, tt = err + e, nmv + n, tt + x * dt
        return psi, err, nmv
    raise ValueError(f"scheme must be one of {SCHEMES}")


def propagate(H: FieldHamiltonian, psi0: np.ndarray, t: Sequence[float], scheme: str = "cfm4", *, tol: float = 1e-12,
              m_max: int = 40, observe: Optional[Callable[[float, np.ndarray], Any]] = None,
              after_step: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> dict:
    """Propagate ``psi0`` over the time grid ``t`` with one step per interval.  ``observe(t, psi)`` is recorded at every
    node; ``after_step(psi)`` (e.g. an absorbing mask) is applied after every step.  Returns the final state, the
    observations, the summed Krylov error bound and the number of matrix-vector products."""
    tt = np.asarray(t, float)
    psi = np.asarray(psi0, complex).copy()
    obs = [observe(float(tt[0]), psi)] if observe is not None else None
    err = 0.0
    nmv = 0
    for i in range(tt.size - 1):
        psi, e, n = magnus_step(H, psi, float(tt[i]), float(tt[i + 1] - tt[i]), scheme, tol=tol, m_max=m_max)
        if after_step is not None:
            psi = after_step(psi)
        err += e
        nmv += n
        if obs is not None:
            obs.append(observe(float(tt[i + 1]), psi))
    return {"psi": psi, "observations": obs, "krylov_error_bound": err, "matvecs": nmv, "scheme": scheme}


def adaptive_propagate(H: FieldHamiltonian, psi0: np.ndarray, t0: float, t1: float, *, tol: float = 1e-8, dt0: Optional[float] = None,
                       scheme: str = "cfm4", krylov_tol: Optional[float] = None, m_max: int = 40, dt_max: Optional[float] = None) -> dict:
    """Propagate from ``t0`` to ``t1`` with the step chosen by step doubling: one step of dt against two of dt/2, the
    difference over 2^p - 1 (p the order) as the local error of the two half steps, accepted when below ``tol`` per unit
    time times dt, and the next step from the usual controller (safety 0.9, growth at most 2).  Returns the state, the
    accepted steps, the number of rejections and the error estimate."""
    p = {"midpoint": 2, "cfm4": 4, "cfm6": 6}[scheme]
    psi = np.asarray(psi0, complex).copy()
    t = float(t0)
    dt = float(dt0) if dt0 is not None else 0.05 * (t1 - t0)
    steps, rejected, err_total, nmv = [], 0, 0.0, 0
    while t < t1 - 1e-14 * max(1.0, abs(t1)):
        dt = min(dt, t1 - t)
        if dt_max is not None:
            dt = min(dt, dt_max)
        # each exponential's Krylov error well below the step's share of the tolerance
        ktol = krylov_tol if krylov_tol is not None else 0.01 * tol * dt / max(t1 - t0, 1e-300)
        big, _, n0 = magnus_step(H, psi, t, dt, scheme, tol=ktol, m_max=m_max)
        half, _, n1 = magnus_step(H, psi, t, 0.5 * dt, scheme, tol=ktol, m_max=m_max)
        two, _, n2 = magnus_step(H, half, t + 0.5 * dt, 0.5 * dt, scheme, tol=ktol, m_max=m_max)
        nmv += n0 + n1 + n2
        est = float(np.linalg.norm(two - big)) / (2**p - 1)
        allowed = tol * dt / max(t1 - t0, 1e-300)
        if est <= allowed or dt < 1e-12:
            psi = two + (two - big) / (2**p - 1)                    # Richardson: one order higher
            t += dt
            steps.append(dt)
            err_total += est
        else:
            rejected += 1
        dt = dt * min(2.0, max(0.2, 0.9 * (allowed / max(est, 1e-300)) ** (1.0 / p)))   # error per unit step: exponent 1/p
    return {"psi": psi, "steps": np.array(steps), "rejected": rejected, "error_estimate": err_total, "matvecs": nmv}


def convergence_order(H: FieldHamiltonian, psi0: np.ndarray, t0: float, t1: float, scheme: str, steps: Sequence[int], *,
                      reference_steps: Optional[int] = None, tol: float = 1e-14) -> dict:
    """The observed order of ``scheme``: the error of the final state for each number of steps against a reference with
    ``reference_steps`` steps of CFM6 (default 8 times the finest), and the slopes log2(e_n / e_2n)."""
    ref_n = int(reference_steps) if reference_steps is not None else 8 * int(max(steps))
    ref = propagate(H, psi0, np.linspace(t0, t1, ref_n + 1), "cfm6", tol=tol)["psi"]
    errs = []
    for n in steps:
        out = propagate(H, psi0, np.linspace(t0, t1, int(n) + 1), scheme, tol=tol)["psi"]
        errs.append(float(np.linalg.norm(out - ref)))
    e = np.array(errs)
    ns = np.asarray(steps, float)
    slopes = np.log(e[:-1] / e[1:]) / np.log(ns[1:] / ns[:-1])
    return {"steps": list(map(int, steps)), "errors": e, "orders": slopes}
