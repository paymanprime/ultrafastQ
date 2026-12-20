# SPDX-License-Identifier: MIT
"""Non-Gaussian supermodes of multimode bosonic fields: the mean field, the linearized (Gaussian) evolution, its
Bloch-Messiah supermodes and the non-Gaussian dynamics of a few principal supermodes in the Gaussian interaction frame.

**Model.**  M bosonic modes with the normally ordered Hamiltonian (hbar = 1)

    H(t) = sum_ij A_ij a_i^dag a_j + 1/2 sum_ij (B_ij a_i^dag a_j^dag + h.c.)
           + sum_ijk (C_ijk a_i^dag a_j a_k + h.c.) + sum_i (f_i a_i^dag + h.c.),

A Hermitian, B symmetric, C_ijk symmetric in (j, k) (three-wave mixing: a chi(2) medium, the harmonic and parametric
processes of the library), each group optionally scaled by an envelope of time.  The degenerate parametric amplifier
with pump depletion, H = (g/2)(b a^dag2 + b^dag a^2), is :func:`degenerate_opa`.

**Mean field and linearization** (Yanagimoto et al., Optica 9, 379 (2022), the nonlinear Gaussian approximation).
a = alpha(t) + da: the c-number amplitudes obey i d(alpha_m)/dt = dH(alpha, alpha^*)/d(alpha_m^*), and the quadratic
part of H in da defines A_eff = A + 2 sum_j (C_ijk alpha_j + C^*_kji alpha_j^*) and B_eff = B + 2 sum_i C^*_ijk alpha_i;
the Bogoliubov transformation da(t) = U(t) a + V(t) a^dag of the initial mode operators a obeys

    dU/dt = -i (A_eff U + B_eff V^*),    dV/dt = -i (A_eff V + B_eff U^*),    U(0) = 1, V(0) = 0,

and gives the Gaussian state (normally ordered moments N, M; :func:`gaussian_moments`), its symplectic matrix in the
quadrature convention of ``gaussian_multimode`` (:func:`symplectic_matrix`) and the Bloch-Messiah supermodes
U = W_out cosh(r) W_in^dag, V = W_out sinh(r) W_in^T (:func:`supermodes`).

**The Gaussian interaction frame (GIF).**  |psi(t)> = D(alpha(t)) S(t) |phi(t)>, S the Gaussian unitary of (U, V):
the frame state phi evolves under the cubic part alone, H_NG(t) = sum C_ijk e_i^dag e_j e_k + h.c. with
e_i = S^dag da_i S = sum_p (P_ip b_p + Q_ip b_p^dag), P = U W_in, Q = V W_in^*, over the input supermodes b = W_in^dag a.
Keeping the K principal supermodes (largest squeezing; the others in vacuum) in a Fock space of n_max photons each gives
:func:`gif_evolve`; with K = M the frame is exact up to the truncation.  Lab-frame moments follow from the frame state.

**Checks** (``benchmarks.records_engines_molecules_uq``): the Gaussian limit (C = 0) of the linearized evolution against
the symplectic exponential and ``gaussian_multimode.MultimodeGaussianState.apply_symplectic`` (an identity); the GIF
with all supermodes against the exact Fock-space evolution (:func:`fock_evolve`); its short-time agreement with
truncated Wigner (:func:`truncated_wigner`) and with the positive-P equations of the degenerate OPA
(:func:`positive_p_opa`); the compression of the GIF at pump amplitude 100 (:func:`gif_compression`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np
import scipy.sparse as sps
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import expm_multiply

__all__ = ["CubicHamiltonian", "degenerate_opa", "linearize", "gaussian_moments", "symplectic_matrix", "supermodes",
           "gif_evolve", "fock_evolve", "fock_ladders", "coherent_fock", "truncated_wigner", "positive_p_opa",
           "gif_compression", "lab_moments_from_fock"]


def _one(t: float) -> float:
    return 1.0


@dataclass(frozen=True)
class CubicHamiltonian:
    """The Hamiltonian of the module docstring; ``env_*`` scale A, B, C and f at time t (default 1)."""
    A: np.ndarray
    B: Optional[np.ndarray] = None
    C: Optional[np.ndarray] = None
    f: Optional[np.ndarray] = None
    env_A: Callable[[float], float] = _one
    env_B: Callable[[float], float] = _one
    env_C: Callable[[float], float] = _one
    env_f: Callable[[float], float] = _one
    label: str = ""

    def __post_init__(self) -> None:
        A = np.atleast_2d(np.asarray(self.A, complex))
        M = A.shape[0]
        B = np.zeros((M, M), complex) if self.B is None else np.atleast_2d(np.asarray(self.B, complex))
        C = np.zeros((M, M, M), complex) if self.C is None else np.asarray(self.C, complex)
        f = np.zeros(M, complex) if self.f is None else np.asarray(self.f, complex).reshape(M)
        if not np.allclose(A, A.conj().T) or not np.allclose(B, B.T):
            raise ValueError("A must be Hermitian and B symmetric")
        if C.shape != (M, M, M) or not np.allclose(C, C.transpose(0, 2, 1)):
            raise ValueError("C must be M x M x M and symmetric in its last two indices")
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "B", B)
        object.__setattr__(self, "C", C)
        object.__setattr__(self, "f", f)

    @property
    def n_modes(self) -> int:
        return int(self.A.shape[0])

    @property
    def cubic(self) -> bool:
        return bool(np.any(self.C != 0))

    def coefficients(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (self.A * self.env_A(t), self.B * self.env_B(t), self.C * self.env_C(t), self.f * self.env_f(t))

    def mean_field_rhs(self, t: float, alpha: np.ndarray) -> np.ndarray:
        """d(alpha)/dt = -i dH/d(alpha^*) (module docstring)."""
        A, B, C, f = self.coefficients(t)
        g = A @ alpha + B @ alpha.conj() + np.einsum("mjk,j,k->m", C, alpha, alpha) \
            + 2.0 * np.einsum("ijm,j,i->m", C.conj(), alpha.conj(), alpha) + f
        return -1j * g

    def effective(self, t: float, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(A_eff, B_eff) of the linearization around ``alpha`` (module docstring)."""
        A, B, C, _ = self.coefficients(t)
        Aeff = A + 2.0 * (np.einsum("ijk,j->ik", C, alpha) + np.einsum("kji,j->ik", C.conj(), alpha.conj()))
        Beff = B + 2.0 * np.einsum("ijk,i->jk", C.conj(), alpha)
        return Aeff, Beff


def degenerate_opa(g: float, *, detuning_signal: float = 0.0, detuning_pump: float = 0.0) -> CubicHamiltonian:
    """The degenerate parametric amplifier with pump depletion: mode 0 the signal a, mode 1 the pump b,
    H = d_s a^dag a + d_p b^dag b + (g/2)(b a^dag2 + b^dag a^2) (C_{1,0,0} = g/2: the term b^dag a a and its conjugate)."""
    A = np.diag([float(detuning_signal), float(detuning_pump)]).astype(complex)
    C = np.zeros((2, 2, 2), complex)
    C[1, 0, 0] = 0.5 * float(g)
    return CubicHamiltonian(A, C=C, label="degenerate OPA")


# --------------------------------------------------------------------------------------------- Gaussian level
def _pack(alpha: np.ndarray, U: np.ndarray, V: np.ndarray) -> np.ndarray:
    z = np.concatenate([alpha.ravel(), U.ravel(), V.ravel()])
    return np.concatenate([z.real, z.imag])


def _unpack(y: np.ndarray, M: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = y.size // 2
    z = y[:n] + 1j * y[n:]
    return z[:M], z[M:M + M * M].reshape(M, M), z[M + M * M:].reshape(M, M)


def _moment_force(H: CubicHamiltonian, t: float, U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """h_m = sum_jk C_mjk M_jk + 2 sum_ij C^*_ijm N_ji: the mean force of the vacuum frame's Gaussian fluctuations
    (N = V^* V^T, M = U V^T), which the nonlinear Gaussian approximation adds to the mean field."""
    C = H.C * H.env_C(t)
    Mm = U @ V.T
    N = V.conj() @ V.T
    return np.einsum("mjk,jk->m", C, Mm) + 2.0 * np.einsum("ijm,ji->m", C.conj(), N)


def linearize(H: CubicHamiltonian, alpha0: Sequence[complex], t: Sequence[float], *, nga: bool = False,
              rtol: float = 1e-11, atol: float = 1e-13) -> dict[str, np.ndarray]:
    """The mean field alpha(t) and the Bogoliubov matrices U(t), V(t) on the times ``t`` (module docstring), by an
    adaptive Runge-Kutta (DOP853) at the tolerances ``rtol``, ``atol``.  ``nga`` adds to the mean field the force of the
    Gaussian fluctuations (the nonlinear Gaussian approximation of Yanagimoto et al.; :func:`_moment_force`), which
    follows the depletion of a pump by the fluctuations it amplifies; without it alpha is the classical trajectory."""
    M = H.n_modes
    t = np.asarray(t, float)
    a0 = np.asarray(alpha0, complex).reshape(M)

    def rhs(tt: float, y: np.ndarray) -> np.ndarray:
        a, U, V = _unpack(y, M)
        Aeff, Beff = H.effective(tt, a)
        da = H.mean_field_rhs(tt, a)
        if nga:
            da = da - 1j * _moment_force(H, tt, U, V)
        dU = -1j * (Aeff @ U + Beff @ V.conj())
        dV = -1j * (Aeff @ V + Beff @ U.conj())
        return _pack(da, dU, dV)
    y0 = _pack(a0, np.eye(M, dtype=complex), np.zeros((M, M), complex))
    if t[0] == t[-1]:
        ys = np.repeat(y0[:, None], t.size, axis=1)
    else:
        sol = solve_ivp(rhs, (float(t[0]), float(t[-1])), y0, t_eval=t, method="DOP853", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        ys = sol.y
    al = np.empty((t.size, M), complex)
    Us = np.empty((t.size, M, M), complex)
    Vs = np.empty((t.size, M, M), complex)
    for j in range(t.size):
        al[j], Us[j], Vs[j] = _unpack(ys[:, j], M)
    return {"t": t, "alpha": al, "U": Us, "V": Vs, "nga": bool(nga)}


def gaussian_moments(U: np.ndarray, V: np.ndarray, N0: Optional[np.ndarray] = None, M0: Optional[np.ndarray] = None
                     ) -> tuple[np.ndarray, np.ndarray]:
    """The normally ordered moments N = <da^dag da>, M = <da da> after da = U a + V a^dag from initial moments N0, M0
    of a (vacuum by default)."""
    m = U.shape[0]
    N0 = np.zeros((m, m), complex) if N0 is None else np.asarray(N0, complex)
    M0 = np.zeros((m, m), complex) if M0 is None else np.asarray(M0, complex)
    I = np.eye(m)
    Mt = U @ M0 @ U.T + U @ (N0.T + I) @ V.T + V @ N0 @ U.T + V @ M0.conj() @ V.T
    Nt = U.conj() @ N0 @ U.T + U.conj() @ M0.conj() @ V.T + V.conj() @ M0 @ U.T + V.conj() @ (N0.T + I) @ V.T
    return 0.5 * (Nt + Nt.conj().T), 0.5 * (Mt + Mt.T)


def symplectic_matrix(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """The symplectic matrix of da = U a + V a^dag in the interleaved quadratures (x_1, p_1, ...) of
    ``gaussian_multimode`` (a = (x + i p)/sqrt2)."""
    m = U.shape[0]
    S = np.zeros((2 * m, 2 * m))
    Sxx = (U + V).real
    Sxp = (-U + V).imag
    Spx = (U + V).imag
    Spp = (U - V).real
    S[0::2, 0::2], S[0::2, 1::2], S[1::2, 0::2], S[1::2, 1::2] = Sxx, Sxp, Spx, Spp
    return S


def supermodes(U: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
    """The Bloch-Messiah supermodes of da = U a + V a^dag: squeezing parameters r (descending), input and output
    supermode matrices W_in, W_out (columns) with U = W_out cosh(r) W_in^dag, and the residual of V = W_out sinh(r) W_in^T."""
    W_out, c, W_in_h = np.linalg.svd(U)
    W_in = W_in_h.conj().T
    r = np.arccosh(np.maximum(c, 1.0))
    # one phase per supermode on both W_out and W_in (U is unchanged) makes W_out^dag V W_in^* real, non-negative on
    # the diagonal: its entries turn by twice the phase
    D = W_out.conj().T @ V @ W_in.conj()
    ph = np.exp(0.5j * np.angle(np.where(np.abs(np.diag(D)) > 0, np.diag(D), 1.0)))
    W_out = W_out * ph[None, :]
    W_in = W_in * ph[None, :]
    D = W_out.conj().T @ V @ W_in.conj()
    resid = float(np.max(np.abs(D - np.diag(np.sinh(r))))) if V.size else 0.0
    return {"r": r, "W_in": W_in, "W_out": W_out, "residual": resid}


# --------------------------------------------------------------------------------------------- Fock spaces
def fock_ladders(n_modes: int, n_max: Any) -> list:
    """Sparse annihilation operators of ``n_modes`` modes on the product Fock basis truncated at ``n_max`` photons
    (one number for all modes, or one per mode); the first mode varies slowest."""
    nm = [int(n_max)] * int(n_modes) if np.isscalar(n_max) else [int(x) for x in n_max]
    ops = []
    for k in range(int(n_modes)):
        factors = [sps.identity(n + 1, format="csr") for n in nm]
        factors[k] = sps.diags(np.sqrt(np.arange(1, nm[k] + 1, dtype=float)), 1, format="csr")
        out = factors[0]
        for fct in factors[1:]:
            out = sps.kron(out, fct, format="csr")
        ops.append(out.astype(complex))
    return ops


def coherent_fock(alphas: Sequence[complex], n_max: Any) -> np.ndarray:
    """The product coherent state on the truncated basis of :func:`fock_ladders` (renormalized)."""
    from math import lgamma
    al = np.asarray(alphas, complex).reshape(-1)
    nm = [int(n_max)] * al.size if np.isscalar(n_max) else [int(x) for x in n_max]
    vec = np.ones(1, complex)
    for a, n in zip(al, nm):
        k = np.arange(n + 1)
        logf = np.array([lgamma(j + 1.0) for j in k])
        if a == 0:
            v = np.zeros(n + 1, complex)
            v[0] = 1.0
        else:
            v = np.exp(-0.5 * abs(a) ** 2 + k * np.log(abs(a)) + 1j * k * np.angle(a) - 0.5 * logf)
        vec = np.kron(vec, v)
    return vec / np.linalg.norm(vec)


def _hamiltonian_matrix(H: CubicHamiltonian, ops: list, t: float) -> sps.csr_matrix:
    A, B, C, f = H.coefficients(t)
    M = H.n_modes
    dags = [o.conj().T.tocsr() for o in ops]
    dim = ops[0].shape[0]
    out = sps.csr_matrix((dim, dim), dtype=complex)
    for i in range(M):
        for j in range(M):
            if A[i, j] != 0:
                out = out + A[i, j] * (dags[i] @ ops[j])
            if B[i, j] != 0:
                term = 0.5 * B[i, j] * (dags[i] @ dags[j])
                out = out + term + term.conj().T
    for i, j, k in zip(*np.nonzero(C)):
        term = C[i, j, k] * (dags[i] @ ops[j] @ ops[k])
        out = out + term + term.conj().T
    for i in range(M):
        if f[i] != 0:
            term = f[i] * dags[i]
            out = out + term + term.conj().T
    return out.tocsr()


def fock_evolve(H: CubicHamiltonian, psi0: np.ndarray, t: Sequence[float], n_max: Any, *, substeps: int = 4) -> np.ndarray:
    """The exact evolution in the truncated product Fock space (the Fock core of cell supermodes-fock-core): state
    vectors at the times ``t`` (rows), by exponentials of the Hamiltonian at the midpoints of ``substeps`` sub-intervals
    per interval (exact for a time-independent H)."""
    t = np.asarray(t, float)
    ops = fock_ladders(H.n_modes, n_max)
    static = all(getattr(e, "__name__", "") == "_one" for e in (H.env_A, H.env_B, H.env_C, H.env_f))
    Hm0 = _hamiltonian_matrix(H, ops, 0.0) if static else None
    psi = np.asarray(psi0, complex).copy()
    out = np.empty((t.size, psi.size), complex)
    out[0] = psi
    for j in range(1, t.size):
        h = (t[j] - t[j - 1]) / int(substeps)
        for s in range(int(substeps)):
            Hm = Hm0 if static else _hamiltonian_matrix(H, ops, t[j - 1] + (s + 0.5) * h)
            psi = expm_multiply(-1j * h * Hm, psi)
        out[j] = psi
    return out


def lab_moments_from_fock(psi: np.ndarray, n_modes: int, n_max: Any) -> dict[str, np.ndarray]:
    """<a>, <a^dag a> (matrix), <a a> and the per-mode <a^dag2 a^2> of a state on the truncated product Fock basis."""
    ops = fock_ladders(n_modes, n_max)
    a = np.array([np.vdot(psi, o @ psi) for o in ops])
    N = np.array([[np.vdot(psi, oi.conj().T @ (oj @ psi)) for oj in ops] for oi in ops])
    Mm = np.array([[np.vdot(psi, oi @ (oj @ psi)) for oj in ops] for oi in ops])
    n2 = np.array([np.vdot(psi, o.conj().T @ (o.conj().T @ (o @ (o @ psi)))).real for o in ops])
    return {"mean": a, "N": N, "M": Mm, "n2": n2}


# --------------------------------------------------------------------------------------------- the GIF
def gif_evolve(H: CubicHamiltonian, alpha0: Sequence[complex], t: Sequence[float], *, n_principal: Optional[int] = None,
               n_max: int = 12, principal: Optional[np.ndarray] = None, substeps: int = 8, lin: Optional[dict] = None,
               nga: bool = True) -> dict[str, Any]:
    """The non-Gaussian evolution of the frame state in the Gaussian interaction frame (module docstring), from the
    coherent state ``alpha0`` (the frame state starts in vacuum): the mean field and the Bogoliubov matrices on ``t``
    (:func:`linearize`), the input supermodes of the final transform (``principal``: a matrix of M orthonormal columns,
    default :func:`supermodes`' W_in), the K = ``n_principal`` (default M) leading ones in a Fock space of ``n_max``
    photons each, evolved by the fourth-order commutator-free Magnus scheme (two exponentials per sub-step at the Gauss
    points; ``substeps`` sub-steps per interval, the reference integrated to each Gauss point).  ``nga`` (default) takes the nonlinear Gaussian approximation as the
    reference (:func:`linearize`): the frame Hamiltonian is then the cubic part less the force the reference applied,
    cubic(e) - sum_m (h_m e_m^dag + h.c.); without it the reference is the classical trajectory and its linearization.  Returns the frame states (rows), the frame operators e_i on the truncated space (the
    final time's; ``frame_operators(j)`` gives them at time index j), the linearization and the lab moments at every time
    (``moments``: <a>, N, M and the per-mode <a^dag2 a^2>)."""
    t = np.asarray(t, float)
    M = H.n_modes
    K = M if n_principal is None else int(n_principal)
    lin = linearize(H, alpha0, t, nga=nga) if lin is None else lin
    nga = bool(lin.get("nga", False))
    W = supermodes(lin["U"][-1], lin["V"][-1])["W_in"] if principal is None else np.asarray(principal, complex)
    WK = W[:, :K]
    ops = fock_ladders(K, n_max)
    dags = [o.conj().T.tocsr() for o in ops]
    dim = ops[0].shape[0]

    # dense interpolation of the mean field and of U, V between the output times (one linearization per sub-step would
    # double the cost): the derivatives come from the ODE right-hand side
    def frame_ops(U: np.ndarray, V: np.ndarray) -> list:
        P = U @ WK
        Q = V @ WK.conj()
        return [sum((P[i, p] * ops[p] + Q[i, p] * dags[p] for p in range(K)), sps.csr_matrix((dim, dim), dtype=complex)).tocsr()
                for i in range(M)]

    def hng(tt: float, U: np.ndarray, V: np.ndarray) -> sps.csr_matrix:
        C = H.C * H.env_C(tt)
        e = frame_ops(U, V)
        ed = [x.conj().T.tocsr() for x in e]
        out = sps.csr_matrix((dim, dim), dtype=complex)
        for i, j, k in zip(*np.nonzero(C)):
            term = C[i, j, k] * (ed[i] @ e[j] @ e[k])
            out = out + term + term.conj().T
        if nga:          # the force the reference already applied: H_frame = cubic(e) - sum_m (h_m e_m^dag + h.c.)
            hm = _moment_force(H, tt, U, V)
            for m in range(M):
                if hm[m] != 0:
                    term = -hm[m] * ed[m]
                    out = out + term + term.conj().T
        return out.tocsr()

    # the fourth-order commutator-free Magnus scheme (two exponentials per sub-step at the Gauss points), with the
    # reference (alpha, U, V) carried forward from point to point inside each interval
    c1, c2 = 0.5 - np.sqrt(3.0) / 6.0, 0.5 + np.sqrt(3.0) / 6.0
    w1, w2 = (3.0 - 2.0 * np.sqrt(3.0)) / 12.0, (3.0 + 2.0 * np.sqrt(3.0)) / 12.0
    phi = np.zeros(dim, complex)
    phi[0] = 1.0
    states = np.empty((t.size, dim), complex)
    states[0] = phi
    for j in range(1, t.size):
        h = (t[j] - t[j - 1]) / int(substeps)
        ref = (lin["alpha"][j - 1], lin["U"][j - 1], lin["V"][j - 1])
        t_ref = float(t[j - 1])
        for s in range(int(substeps)):
            t0 = t[j - 1] + s * h
            mats = []
            for c in (c1, c2):
                tc = t0 + c * h
                ref = _propagate_ref(H, *ref, t_ref, tc, nga)
                t_ref = tc
                mats.append(hng(tc, ref[1], ref[2]))
            phi = expm_multiply(-1j * h * (w2 * mats[0] + w1 * mats[1]), phi)
            phi = expm_multiply(-1j * h * (w1 * mats[0] + w2 * mats[1]), phi)
        states[j] = phi

    def frame_operators(j: int) -> list:
        return frame_ops(lin["U"][j], lin["V"][j])

    moments = [_lab_moments(lin["alpha"][j], frame_operators(j), states[j]) for j in range(t.size)]
    leak = np.array([_edge_weight(states[j], K, n_max) for j in range(t.size)])
    return {"t": t, "states": states, "lin": lin, "W_in": W, "K": K, "n_max": int(n_max), "frame_operators": frame_operators,
            "moments": moments, "edge_weight": leak}


def _propagate_ref(H: CubicHamiltonian, alpha: np.ndarray, U: np.ndarray, V: np.ndarray, t0: float, t1: float,
                   nga: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(alpha, U, V) carried from t0 to t1."""
    if t1 == t0:
        return alpha, U, V
    M = H.n_modes

    def rhs(tt: float, y: np.ndarray) -> np.ndarray:
        a, Uu, Vv = _unpack(y, M)
        Aeff, Beff = H.effective(tt, a)
        da = H.mean_field_rhs(tt, a)
        if nga:
            da = da - 1j * _moment_force(H, tt, Uu, Vv)
        return _pack(da, -1j * (Aeff @ Uu + Beff @ Vv.conj()), -1j * (Aeff @ Vv + Beff @ Uu.conj()))
    sol = solve_ivp(rhs, (float(t0), float(t1)), _pack(alpha, U, V), method="DOP853", rtol=1e-11, atol=1e-13)
    return _unpack(sol.y[:, -1], M)


def _propagate_uv(H: CubicHamiltonian, alpha: np.ndarray, U: np.ndarray, V: np.ndarray, t0: float, t1: float,
                  nga: bool = False) -> tuple[np.ndarray, np.ndarray]:
    M = H.n_modes

    def rhs(tt: float, y: np.ndarray) -> np.ndarray:
        a, Uu, Vv = _unpack(y, M)
        Aeff, Beff = H.effective(tt, a)
        da = H.mean_field_rhs(tt, a)
        if nga:
            da = da - 1j * _moment_force(H, tt, Uu, Vv)
        return _pack(da, -1j * (Aeff @ Uu + Beff @ Vv.conj()), -1j * (Aeff @ Vv + Beff @ Uu.conj()))
    sol = solve_ivp(rhs, (float(t0), float(t1)), _pack(alpha, U, V), method="DOP853", rtol=1e-11, atol=1e-13)
    _, Uu, Vv = _unpack(sol.y[:, -1], M)
    return Uu, Vv


def _edge_weight(phi: np.ndarray, K: int, n_max: int) -> float:
    n = np.indices([n_max + 1] * K).reshape(K, -1)
    edge = np.any(n == n_max, axis=0)
    return float(np.sum(np.abs(phi[edge]) ** 2))


def _lab_moments(alpha: np.ndarray, e: list, phi: np.ndarray) -> dict[str, np.ndarray]:
    """Lab moments of a = alpha + e (e the frame operators on the truncated space) in the frame state phi."""
    M = len(e)
    ev = [x @ phi for x in e]
    mean_e = np.array([np.vdot(phi, v) for v in ev])
    mean = alpha + mean_e
    N = np.empty((M, M), complex)
    Mm = np.empty((M, M), complex)
    for i in range(M):
        for j in range(M):
            N[i, j] = np.vdot(ev[i], ev[j]) + np.conj(alpha[i]) * mean_e[j] + alpha[j] * np.conj(mean_e[i]) + np.conj(alpha[i]) * alpha[j]
            Mm[i, j] = np.vdot(phi, e[i] @ ev[j]) + alpha[i] * mean_e[j] + alpha[j] * mean_e[i] + alpha[i] * alpha[j]
    n2 = np.empty(M)
    for i in range(M):
        x = e[i] @ (e[i] @ phi) + 2 * alpha[i] * ev[i] + alpha[i] ** 2 * phi       # (alpha + e)^2 phi
        n2[i] = float(np.vdot(x, x).real)                                            # <a^dag2 a^2>
    return {"mean": mean, "N": N, "M": Mm, "n2": n2}


# --------------------------------------------------------------------------------------------- phase-space methods
def truncated_wigner(H: CubicHamiltonian, alpha0: Sequence[complex], t: Sequence[float], *, n_samples: int = 20000,
                     seed: int = 0, n_steps_per_interval: int = 40) -> dict[str, np.ndarray]:
    """Truncated Wigner for the cubic Hamiltonian: the coherent initial state's Wigner samples (variance 1/2 per mode)
    evolved by the drift of the Weyl symbol, i d(alpha_m)/dt = dH_W/d(alpha_m^*) = (mean-field drift) - sum_i C^*_iim
    (the Weyl symbol of a_i^dag a_j a_k is alpha_i^* alpha_j alpha_k - (delta_ij alpha_k + delta_ik alpha_j)/2), by RK4.
    Returns <a>, the normally ordered <a^dag a> (W average minus 1/2) and <a^dag2 a^2> (W average of |alpha|^4 minus
    2|alpha|^2 + 1/2) per mode at the times."""
    rng = np.random.default_rng(seed)
    M = H.n_modes
    t = np.asarray(t, float)
    a = np.asarray(alpha0, complex)[None, :] + (rng.normal(size=(n_samples, M)) + 1j * rng.normal(size=(n_samples, M))) / 2.0

    def drift(tt: float, z: np.ndarray) -> np.ndarray:
        A, B, C, f = H.coefficients(tt)
        corr = -np.einsum("iim->m", C.conj())
        g = z @ A.T + z.conj() @ B.T + np.einsum("mjk,sj,sk->sm", C, z, z) + 2.0 * np.einsum("ijm,sj,si->sm", C.conj(), z.conj(), z) \
            + f[None, :] + corr[None, :]
        return -1j * g
    out_mean = np.empty((t.size, M), complex)
    out_n = np.empty((t.size, M))
    out_n2 = np.empty((t.size, M))

    def record(j: int, z: np.ndarray) -> None:
        out_mean[j] = z.mean(axis=0)
        n = np.abs(z) ** 2
        out_n[j] = n.mean(axis=0) - 0.5
        out_n2[j] = (n**2).mean(axis=0) - 2 * n.mean(axis=0) + 0.5
    record(0, a)
    for j in range(1, t.size):
        h = (t[j] - t[j - 1]) / int(n_steps_per_interval)
        tt = t[j - 1]
        for _ in range(int(n_steps_per_interval)):
            k1 = drift(tt, a)
            k2 = drift(tt + h / 2, a + h / 2 * k1)
            k3 = drift(tt + h / 2, a + h / 2 * k2)
            k4 = drift(tt + h, a + h * k3)
            a = a + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            tt += h
        record(j, a)
    return {"t": t, "mean": out_mean, "n": out_n, "n2": out_n2, "n_samples": int(n_samples)}


def positive_p_opa(g: float, alpha0: Sequence[complex], t: Sequence[float], *, n_samples: int = 20000, seed: int = 0,
                   n_steps_per_interval: int = 200) -> dict[str, np.ndarray]:
    """The positive-P equations of :func:`degenerate_opa` (no detuning; Drummond, McNeil and Walls 1981 in this
    Hamiltonian's phase convention): with a, a+ the signal and b, b+ the pump,

        da = -i g a+ b dt + sqrt(-i g b) dW1,     da+ = i g a b+ dt + sqrt(i g b+) dW2,
        db = -i (g/2) a^2 dt,                      db+ = i (g/2) a+^2 dt,

    from the coherent start (a = a+^* = alpha0[0], b = b+^* = alpha0[1]), by the stochastic Heun scheme in the
    Stratonovich form (no correction: the noise of a does not depend on a).  Returns <a^dag a> = <a+ a> and
    <a^dag2 a^2> = <a+^2 a^2> of the signal and <b^dag b> of the pump with their standard errors, and the fraction of
    finite trajectories (the method's spikes)."""
    rng = np.random.default_rng(seed)
    t = np.asarray(t, float)
    S = int(n_samples)
    a = np.full(S, complex(alpha0[0]))
    ap = np.conj(a)
    b = np.full(S, complex(alpha0[1]))
    bp = np.conj(b)
    gg = float(g)
    keys = ("n_signal", "n_signal_err", "n2_signal", "n_pump", "finite")
    out = {k: np.empty(t.size) for k in keys}

    def record(j: int) -> None:
        ok = np.isfinite(a) & np.isfinite(ap) & np.isfinite(b) & np.isfinite(bp)
        ns = (ap * a)[ok]
        out["n_signal"][j] = float(np.mean(ns.real))
        out["n_signal_err"][j] = float(np.std(ns.real) / np.sqrt(max(ns.size, 1)))
        out["n2_signal"][j] = float(np.mean((ap**2 * a**2)[ok].real))
        out["n_pump"][j] = float(np.mean((bp * b)[ok].real))
        out["finite"][j] = float(np.mean(ok))

    def f(a_, ap_, b_, bp_):
        return -1j * gg * ap_ * b_, 1j * gg * a_ * bp_, -0.5j * gg * a_**2, 0.5j * gg * ap_**2

    def gnoise(b_, bp_):
        return np.sqrt(-1j * gg * b_), np.sqrt(1j * gg * bp_)
    record(0)
    for j in range(1, t.size):
        h = (t[j] - t[j - 1]) / int(n_steps_per_interval)
        for _ in range(int(n_steps_per_interval)):
            dW1 = rng.normal(size=S) * np.sqrt(h)
            dW2 = rng.normal(size=S) * np.sqrt(h)
            d0 = f(a, ap, b, bp)
            n0 = gnoise(b, bp)
            ya, yap, yb, ybp = a + d0[0] * h + n0[0] * dW1, ap + d0[1] * h + n0[1] * dW2, b + d0[2] * h, bp + d0[3] * h
            d1 = f(ya, yap, yb, ybp)
            n1 = gnoise(yb, ybp)
            a = a + 0.5 * (d0[0] + d1[0]) * h + 0.5 * (n0[0] + n1[0]) * dW1
            ap = ap + 0.5 * (d0[1] + d1[1]) * h + 0.5 * (n0[1] + n1[1]) * dW2
            b = b + 0.5 * (d0[2] + d1[2]) * h
            bp = bp + 0.5 * (d0[3] + d1[3]) * h
        record(j)
    out["t"] = t
    out["n_samples"] = S
    return out


# --------------------------------------------------------------------------------------------- compression
def gif_compression(g: float, pump_amplitude: float, t_final: float, *, n_max_frame: int = 10, tol: float = 1e-6,
                    n_times: int = 9) -> dict[str, Any]:
    """The compression of the GIF for the degenerate OPA at the pump amplitude ``pump_amplitude`` (coherent pump,
    signal vacuum): the frame state of both supermodes needs the Fock space (n_max_frame + 1)^2 at an edge weight below
    ``tol``, the lab-frame Fock core the space of the photon numbers that hold all but ``tol`` of the state, estimated
    from the lab moments (signal mean + 6 standard deviations; pump mean +- 6 standard deviations) without forming it.
    Returns both dimensions, their ratio (the compression), the frame's edge weight and the lab moments."""
    H = degenerate_opa(g)
    t = np.linspace(0.0, float(t_final), int(n_times))
    res = gif_evolve(H, [0.0, complex(pump_amplitude)], t, n_max=int(n_max_frame), substeps=8)
    m = res["moments"][-1]
    ns, npump = float(m["N"][0, 0].real), float(m["N"][1, 1].real)
    var_s = max(m["n2"][0] + ns - ns**2, ns)
    var_p = max(m["n2"][1] + npump - npump**2, npump)
    lab_s = int(np.ceil(ns + 6 * np.sqrt(var_s))) + 1
    lab_p = int(np.ceil(6 * 2 * np.sqrt(var_p))) + 1
    frame_dim = (int(n_max_frame) + 1) ** 2
    lab_dim = lab_s * lab_p
    return {"pump_amplitude": float(pump_amplitude), "frame_dim": frame_dim, "lab_dim": lab_dim,
            "compression": frame_dim / lab_dim, "edge_weight": float(res["edge_weight"][-1]), "signal_photons": ns,
            "pump_photons": npump, "converged": bool(res["edge_weight"][-1] < tol)}


# --------------------------------------------------------------------------------------------- time bins (MPS)
def time_bin_opa(pump: Sequence[complex], g: float, *, hop_signal: float = 0.0, hop_pump: float = 0.0, n_max_signal: int = 4,
                 n_max_pump: int = 4) -> dict[str, Any]:
    """The pulsed degenerate OPA in time bins as a chain for :mod:`ultrafastq.tensornet`: one site per bin holding its
    signal and pump modes (local dimension (n_max_signal + 1)(n_max_pump + 1)), the parametric term (g/2)(b a^dag2 + h.c.)
    on every site and the walk-off between neighbouring bins as hopping of the signal and of the pump
    (hop (a_j^dag a_{j+1} + h.c.)); the initial product state has the signal in vacuum and the pump bin j coherent with
    amplitude ``pump[j]``.  Returns the MPO, the initial MPS and the local photon-number operators."""
    from ..tensornet import NearestNeighbourMPO, product_mps
    da, db = int(n_max_signal) + 1, int(n_max_pump) + 1
    a1 = np.diag(np.sqrt(np.arange(1, da, dtype=float)), 1)
    b1 = np.diag(np.sqrt(np.arange(1, db, dtype=float)), 1)
    A = np.kron(a1, np.eye(db)).astype(complex)
    B = np.kron(np.eye(da), b1).astype(complex)
    h = 0.5 * float(g) * (B @ A.conj().T @ A.conj().T)
    h = h + h.conj().T
    n = len(pump)
    pairs = []
    for op, c in ((A, hop_signal), (B, hop_pump)):
        if c != 0:
            pairs += [(op.conj().T, op, [c] * (n - 1)), (op, op.conj().T, [c] * (n - 1))]
    mpo = NearestNeighbourMPO([da * db] * n, [h] * n, pairs)
    vac = np.zeros(da)
    vac[0] = 1.0
    psi0 = product_mps([np.kron(vac, coherent_fock([p], int(n_max_pump))) for p in pump])
    return {"mpo": mpo, "psi0": psi0, "n_signal": A.conj().T @ A, "n_pump": B.conj().T @ B, "dims": [da * db] * n}
