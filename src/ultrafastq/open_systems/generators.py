# SPDX-License-Identifier: MIT
"""Lindblad generators with their Born–Markov evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from ..capability import RegimeViolation


@dataclass(frozen=True)
class MarkovReport:
    """Whether the Born–Markov description is justified: the bath correlation time against the system's timescale.

    ``checked`` says whether the report rests on a bath model (:meth:`from_bath`) or the Markov form was assumed without
    one (:meth:`unchecked`, the default of every generator): ``valid`` is then True as declared, not as tested."""

    bath_correlation_time: float
    system_timescale: float
    ratio: float
    bandwidth_flatness: float
    valid: bool
    note: str = ""
    checked: bool = True

    @classmethod
    def unchecked(cls) -> "MarkovReport":
        return cls(0.0, float("inf"), 0.0, 0.0, True, "no bath model supplied; Markov form assumed and declared",
                   checked=False)

    @classmethod
    def from_bath(cls, correlation_time: float, system_timescale: float, flatness: Optional[float] = None,
                  threshold: float = 0.1) -> "MarkovReport":
        """The report of a bath model: the correlation time against the system's timescale, and the variation of the
        bath's spectral density over the system's bandwidth (``flatness``) when it is known. Without ``flatness`` only
        the ratio is checked, and the report says that a flat (white) bath is assumed: the field holds nan."""
        ratio = float(correlation_time) / float(system_timescale)
        if flatness is None:
            return cls(float(correlation_time), float(system_timescale), ratio, float("nan"), ratio < threshold,
                       f"tau_bath/tau_system = {ratio:.3g} (threshold {threshold:g}); spectral flatness not supplied: a "
                       "flat (white) bath is assumed")
        valid = ratio < threshold and float(flatness) < threshold
        return cls(float(correlation_time), float(system_timescale), ratio, float(flatness), valid,
                   f"tau_bath/tau_system = {ratio:.3g}, spectral flatness {float(flatness):.3g} (threshold {threshold:g})")


@dataclass(frozen=True)
class LindbladGenerator:
    """dρ/dt = −i[H(t), ρ] + Σ_k (L_k ρ L_k† − ½{L_k†L_k, ρ}) with rate-scaled collapse operators."""

    h: Callable[[float], np.ndarray] | np.ndarray
    c_ops: tuple = ()
    markov: MarkovReport = field(default_factory=MarkovReport.unchecked)
    dims: tuple = ()

    @property
    def dim(self) -> int:
        H0 = self.hamiltonian(0.0)
        return int(H0.shape[0])

    def hamiltonian(self, t: float) -> np.ndarray:
        return np.asarray(self.h(t) if callable(self.h) else self.h, dtype=complex)

    def require_markov(self) -> None:
        if not self.markov.valid:
            raise RegimeViolation(f"Born–Markov conditions not met: {self.markov.note}")

    def effective_hamiltonian(self, t: float) -> np.ndarray:
        """H − (i/2) Σ L†L, the non-Hermitian generator of the no-jump evolution."""
        H = self.hamiltonian(t)
        for L in self.c_ops:
            L = np.asarray(L, dtype=complex)
            H = H - 0.5j * (L.conj().T @ L)
        return H

    def superoperator(self, t: float = 0.0) -> np.ndarray:
        """Vectorized generator (row-major vec: vec(AρB) = (A ⊗ Bᵀ) vec(ρ))."""
        H = self.hamiltonian(t)
        d = H.shape[0]
        Id = np.eye(d)
        L_super = -1j * (np.kron(H, Id) - np.kron(Id, H.T))
        for L in self.c_ops:
            L = np.asarray(L, dtype=complex)
            LdL = L.conj().T @ L
            L_super = L_super + np.kron(L, L.conj()) - 0.5 * np.kron(LdL, Id) - 0.5 * np.kron(Id, LdL.T)
        return L_super

    def apply(self, rho: np.ndarray, t: float = 0.0) -> np.ndarray:
        H = self.hamiltonian(t)
        out = -1j * (H @ rho - rho @ H)
        for L in self.c_ops:
            L = np.asarray(L, dtype=complex)
            LdL = L.conj().T @ L
            out = out + L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
        return out

    def steady_state(self, t: float = 0.0) -> np.ndarray:
        """Null vector of the superoperator, normalized to unit trace.  A generator with several steady states (a
        conserved quantity, a decoupled subspace: more than one eigenvalue at zero, counted as those within 1e-10 of
        the largest eigenvalue in magnitude) has none to single out and is refused (``ValueError``)."""
        Ls = self.superoperator(t)
        d = int(np.sqrt(Ls.shape[0]))
        w, v = np.linalg.eig(Ls)
        k = int(np.argmin(np.abs(w)))
        n_zero = int(np.sum(np.abs(w) <= 1e-10 * float(np.max(np.abs(w)))))
        if n_zero > 1:
            raise ValueError(f"the steady state is not unique: the generator has {n_zero} eigenvalues at zero (a conserved "
                             "quantity or a decoupled subspace); evolve the state of interest instead")
        rho = v[:, k].reshape(d, d)
        tr = np.trace(rho)
        if abs(tr) < 1e-14:
            raise ValueError("the null vector found is traceless: the steady state is not unique or the generator is not trace preserving")
        rho = rho / tr  # fix the arbitrary complex phase of the eigenvector BEFORE taking the Hermitian part
        rho = 0.5 * (rho + rho.conj().T)
        return rho / np.real(np.trace(rho))


def transition_rates(generator: LindbladGenerator, t: float = 0.0) -> dict:
    """The jump rates of a Lindblad generator between the eigenstates of its Hamiltonian H(t).

    In the eigenbasis |i> of H(t) (``numpy.linalg.eigh``: energies ascending, eigenvectors as columns), each collapse
    operator L_k (rate-scaled, as the generator stores it: the jump term is L_k rho L_k^dagger) moves population from
    |i> to |j> at the rate |<j|L_k|i>|^2. These are the rates of the Pauli master equation
    dP_j/dt = sum_i (W_ji P_i - W_ij P_j) to which the generator reduces in the secular approximation (non-degenerate
    levels, coherences decoupled from populations); inside a degenerate level the rates depend on the eigenbasis
    ``eigh`` returns.

    Returns
    -------
    dict
        ``"energies"`` (n,): the eigenvalues of H(t), ascending (the generator's energy unit);
        ``"states"`` (n, n): the eigenvectors, columns;
        ``"rates"`` (n, n): W[j, i] = sum_k |<j|L_k|i>|^2 for j != i, the rate from state i to state j (inverse units of
        the energies), and W[i, i] = 0 (a jump that leaves |i> in place moves no population);
        ``"channels"``: one (n, n) matrix per collapse operator, |<j|L_k|i>|^2 for j != i and 0 on the diagonal, their
        sum ``"rates"``;
        ``"dephasing"`` (n_channels,): per collapse operator, sum_i |<i|L_k|i>|^2, the weight of its diagonal part in
        the eigenbasis (0 for a pure transition operator such as a lowering operator; for ``dephasing(gamma, sz)`` of
        a two-level system it is gamma, the decay rate of the coherence it causes);
        ``"pure_dephasing"`` (n, n): the decay rate of the coherence rho_ij due to the diagonal parts,
        (1/2) sum_k |<i|L_k|i> - <j|L_k|j>|^2 (the transitions add (Gamma_i + Gamma_j)/2, Gamma_i = sum_j W[j, i]).
    """
    H = generator.hamiltonian(float(t))
    E, V = np.linalg.eigh(H)
    Vd = V.conj().T
    off = ~np.eye(len(E), dtype=bool)
    channels, dephasing, diag = [], [], []
    for L in generator.c_ops:
        Lb = Vd @ np.asarray(L, dtype=complex) @ V               # <j|L_k|i> at [j, i]
        P = np.abs(Lb) ** 2
        dephasing.append(float(np.sum(np.diag(P))))
        diag.append(np.diag(Lb))
        channels.append(np.where(off, P, 0.0))
    rates = np.sum(channels, axis=0) if channels else np.zeros((len(E), len(E)))
    pure = np.zeros((len(E), len(E)))
    for l_d in diag:
        pure = pure + 0.5 * np.abs(l_d[:, None] - l_d[None, :]) ** 2
    return {"energies": E, "states": V, "rates": rates, "channels": channels, "dephasing": np.array(dephasing, float),
            "pure_dephasing": pure}


def decay(rate: float, lowering: np.ndarray) -> np.ndarray:
    return np.sqrt(float(rate)) * np.asarray(lowering, dtype=complex)


def dephasing(rate: float, sz: np.ndarray) -> np.ndarray:
    return np.sqrt(float(rate) / 2.0) * np.asarray(sz, dtype=complex)


def thermal_pair(rate: float, lowering: np.ndarray, n_th: float) -> tuple:
    """Loss and gain of a thermal environment with mean occupation n_th."""
    L = np.asarray(lowering, dtype=complex)
    return (np.sqrt(float(rate) * (n_th + 1.0)) * L, np.sqrt(float(rate) * n_th) * L.conj().T)


def collective_decay(rate_matrix: np.ndarray, lowerings: Sequence[np.ndarray]) -> tuple:
    """Collapse operators diagonalizing a (Hermitian, PSD) decay-rate matrix Γ_ij between emitters."""
    G = np.asarray(rate_matrix, dtype=complex)
    w, v = np.linalg.eigh(G)
    out = []
    for k in range(len(w)):
        if w[k] <= 1e-15:
            continue
        L = sum(v[j, k] * np.asarray(lowerings[j], dtype=complex) for j in range(len(lowerings)))
        out.append(np.sqrt(w[k]) * L)
    return tuple(out)


def dissipative_preparation(target: np.ndarray, *, rate: float = 1.0, hamiltonian: Optional[np.ndarray] = None) -> "LindbladGenerator":
    """A generator whose unique steady state is the pure target |ψ⟩ (Poyatos, Cirac & Zoller 1996; Verstraete,
    Wolf & Cirac 2009): jump operators L_k = √γ |ψ⟩⟨φ_k| from every state φ_k of an orthonormal complement pump
    the population into the target; the fidelity of the steady state to the target is the check."""
    psi = np.asarray(target, complex)
    psi = psi / np.linalg.norm(psi)
    d = psi.size
    rng = np.random.default_rng(0)
    M = np.column_stack([psi, rng.normal(size=(d, d - 1)) + 1j * rng.normal(size=(d, d - 1))])
    Q, _ = np.linalg.qr(M)
    Q[:, 0] = psi
    c_ops = tuple(np.sqrt(float(rate)) * np.outer(psi, Q[:, k].conj()) for k in range(1, d))
    H = np.zeros((d, d), dtype=complex) if hamiltonian is None else np.asarray(hamiltonian, complex)
    return LindbladGenerator(H, c_ops, dims=(d,))


__all__ = ["dissipative_preparation", "MarkovReport", "LindbladGenerator", "decay", "dephasing", "thermal_pair", "collective_decay",
           "transition_rates"]
