# SPDX-License-Identifier: MIT
"""Finite topological chains: real-space Su–Schrieffer–Heeger (SSH) and
Rice–Mele chains with open (edge states) or periodic boundaries, driven by
a strong field at the independent-electron level.

The chain has ``n_cells`` unit cells with sites A and B, intra-cell hopping
``v`` and inter-cell hopping ``w``; for ``v < w`` the open chain is in the
topological phase (winding number ν = 1) and carries two exponentially
localized zero-energy edge states, for ``v > w`` it is trivial (ν = 0).
The intra-cell offset ``b`` of the B site sets the intra-cell dipole
coupling (b = 0 reproduces the periodic-gauge k-space model of
``rice_mele_chain``).

Dynamics: the occupied single-particle orbitals (half filling) are
propagated with Crank–Nicolson steps in the length gauge
``H(t) = H₀ + E(t) X`` (open chains) or in the velocity gauge with Peierls
phases ``t_ij → t_ij exp[i A(t)(x_i − x_j)]`` (open or periodic).  The
current is ``J(t) = Tr[ρ(t) ĵ(t)]`` with the bond-current operator
``ĵ = ∂H/∂A``.  With ``keep_correlations=True`` the propagator ``U(t)`` is
also integrated and the frequency-domain current operator
``J̃(Ω) = ∫ w(t) e^{iΩt} U†(t) ĵ(t) U(t) dt`` is accumulated on a
frequency grid, from which the connected current correlations of the
Slater determinant follow by Wick's theorem
(``⟨Ĵ(Ω)Ĵ(Ω′)⟩_c = Tr[J̃(Ω)(1−ρ₀)J̃(Ω′)ρ₀]``); see
:mod:`ultrafastq.qed.current_correlation` for the Gaussian harmonic
state built from them (Lange and Madsen, arXiv:2602.16454; Lange,
Hansen, Madsen, Phys. Rev. A 109, 033110 (2024)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SSHChain:
    n_cells: int = 10
    v: float = 0.06          # intra-cell hopping (a.u.)
    w: float = 0.10          # inter-cell hopping (a.u.)
    a: float = 5.0           # lattice constant (a.u.)
    onsite: float = 0.0      # ±onsite staggering (Rice–Mele)
    intracell_offset: float = 0.5   # B-site position b/a inside the cell (dipole coupling strength)
    periodic: bool = False
    name: str = "SSH chain"

    # ---------------------------------------------------------------- geometry and static properties
    @property
    def n_sites(self) -> int:
        return 2 * self.n_cells

    def positions(self) -> np.ndarray:
        cells = np.arange(self.n_cells)
        x = np.empty(self.n_sites)
        x[0::2] = cells * self.a
        x[1::2] = cells * self.a + self.intracell_offset * self.a
        return x

    def bonds(self):
        """(i, j, hopping, distance) for every bond i<j (periodic wrap included)."""
        out = []
        for c in range(self.n_cells):
            A, B = 2 * c, 2 * c + 1
            out.append((A, B, self.v, self.intracell_offset * self.a))
            if c + 1 < self.n_cells:
                out.append((B, 2 * (c + 1), self.w, (1.0 - self.intracell_offset) * self.a))
            elif self.periodic:
                out.append((B, 0, self.w, (1.0 - self.intracell_offset) * self.a))
        return out

    def hamiltonian(self, A: float = 0.0, E: float = 0.0, gauge: str = "velocity") -> np.ndarray:
        n = self.n_sites
        H = np.zeros((n, n), complex)
        H[0::2, 0::2] += np.eye(self.n_cells) * self.onsite
        H[1::2, 1::2] -= np.eye(self.n_cells) * self.onsite
        for i, j, tij, d in self.bonds():
            ph = np.exp(1j * A * d) if gauge == "velocity" else 1.0
            H[i, j] += tij * ph
            H[j, i] += tij * np.conj(ph)
        if gauge == "length":
            H += np.diag(E * self.positions())
        return H

    def current_operator(self, A: float = 0.0, gauge: str = "velocity") -> np.ndarray:
        """Bond-current operator ĵ = ∂H/∂A (velocity gauge; for the length
        gauge the same operator at A = 0 equals i[H₀, X])."""
        n = self.n_sites
        j = np.zeros((n, n), complex)
        for i, jj, tij, d in self.bonds():
            ph = np.exp(1j * A * d) if gauge == "velocity" else 1.0
            j[i, jj] += 1j * d * tij * ph
            j[jj, i] += -1j * d * tij * np.conj(ph)
        return j

    def band_gap(self) -> float:
        return 2.0 * abs(abs(self.v) - abs(self.w)) if self.onsite == 0 else 2.0 * np.sqrt((abs(self.v) - abs(self.w)) ** 2 + self.onsite**2)

    def winding_number(self, n_k: int = 400) -> int:
        """Winding of the bulk off-diagonal element h(k) = v + w e^{ika}
        around the origin (ν = 1 for |w| > |v|, 0 otherwise).  It is an
        invariant of the chiral-symmetric chain only: with a staggered
        onsite term (Rice–Mele) no winding number is defined and 0 is
        returned; the Zak phase of that chain is :meth:`zak_phase`."""
        k = np.linspace(-np.pi / self.a, np.pi / self.a, n_k, endpoint=False)
        h = self.v + self.w * np.exp(1j * k * self.a)
        dphi = np.angle(h[1:] * np.conj(h[:-1]))
        return int(round(np.sum(dphi) / (2 * np.pi))) if self.onsite == 0 else 0

    def zak_phase(self, n_k: int = 400) -> float:
        """Zak phase of the lower band of the bulk, γ = −arg ∏_k ⟨u_k|u_{k+Δk}⟩
        around the zone (a Wilson loop on ``n_k`` points), in (−π, π], with
        both sites of a cell counted at the cell origin, so that the Bloch
        Hamiltonian [[Δ, v + w e^{−ika}], [v + w e^{ika}, −Δ]] is periodic in
        k.  For the chiral chain (onsite Δ = 0) the phase is quantized, π
        times the winding number: 0 or π.  A staggered onsite term moves it
        continuously away from these values (the Rice–Mele chain), and it is
        neither quantized nor zero."""
        if self.onsite == 0:
            return float(np.pi * self.winding_number())
        k = 2 * np.pi / self.a * np.arange(int(n_k)) / int(n_k)
        h = self.v + self.w * np.exp(1j * k * self.a)                 # the element (B, A) of the Bloch Hamiltonian
        norm = np.sqrt(self.onsite**2 + np.abs(h) ** 2)
        u = np.stack([-np.conj(h), self.onsite + norm], axis=1)      # the lower band: H u = −norm u
        u = u / np.linalg.norm(u, axis=1)[:, None]
        overlaps = np.einsum("ka,ka->k", u.conj(), np.roll(u, -1, axis=0))
        return float(-np.angle(np.prod(overlaps / np.abs(overlaps))))

    def edge_states(self) -> dict:
        """Eigenvalues of the open chain, the number of in-gap states and the
        localization length a/ln(w/v) of the topological phase."""
        eps, U = np.linalg.eigh(self.hamiltonian())
        gap = self.band_gap()
        in_gap = np.abs(eps) < 0.5 * gap
        xi = self.a / np.log(abs(self.w) / abs(self.v)) if abs(self.w) > abs(self.v) else float("inf")
        return {"energies": eps, "n_edge": int(np.sum(in_gap)), "edge_energies": eps[in_gap],
                "localization_length": float(xi), "gap": float(gap), "topological": bool(abs(self.w) > abs(self.v)),
                "winding_number": self.winding_number() if self.onsite == 0 else None}

    # ---------------------------------------------------------------- dynamics
    def response(self, E0: float, omega: float, n_cycles: float = 6.0, pts_per_cycle: int = 60, gauge: str = "velocity",
                 envelope: str = "sin2", dt_max: float = 0.25, keep_correlations: bool = False,
                 omega_grid: Optional[np.ndarray] = None, harmonic_max: Optional[float] = None, **kwargs) -> dict:
        """Strong-field response of the half-filled chain.

        Returns the current, its spectrum on the harmonic grid, and, with
        ``keep_correlations``, the mean current amplitudes ``J_mean(Ω)`` and
        the operator matrices ``J_tilde(Ω)`` on ``omega_grid`` together with
        the initial density matrix ``rho0``."""
        if gauge == "length" and self.periodic:
            raise ValueError("the length gauge needs open boundaries; use gauge='velocity' for periodic chains")
        T = 2 * np.pi / omega
        n_t = int(n_cycles * pts_per_cycle)
        t = np.linspace(0.0, n_cycles * T, n_t, endpoint=False)
        env = np.sin(np.pi * t / t[-1]) ** 2 if envelope == "sin2" else np.ones_like(t)
        E_t = E0 * env * np.cos(omega * t)
        dt_grid = float(t[1] - t[0])
        n_sub = max(1, int(np.ceil(dt_grid / dt_max)))
        dt = dt_grid / n_sub
        A_t = -np.cumsum(E_t) * dt_grid
        n = self.n_sites
        eps, U0 = np.linalg.eigh(self.hamiltonian())
        n_occ = n // 2
        Phi = U0[:, :n_occ].astype(complex)                     # occupied orbitals (half filling)
        rho0 = Phi @ Phi.conj().T
        one_minus_rho0 = np.eye(n) - rho0
        U = np.eye(n, dtype=complex) if keep_correlations else None
        omega_grid = np.asarray(omega_grid, float) if omega_grid is not None else omega * np.arange(1, 12)
        J_tilde = np.zeros((len(omega_grid), n, n), complex) if keep_correlations else None
        M_ordered = np.zeros(len(omega_grid), complex) if keep_correlations else None   # Σ_{k≥j} w_k w_j e^{iΩ(t_k+t_j)} C(t_k,t_j) dt²
        win = np.hanning(n_t)
        J = np.zeros(n_t)
        I = np.eye(n)

        def H_at(A, E):
            return self.hamiltonian(A, E, gauge)

        for i in range(n_t):
            i1 = min(i + 1, n_t - 1)
            j_now = self.current_operator(A_t[i] if gauge == "velocity" else 0.0, gauge)
            J[i] = float(np.real(np.einsum("ij,ji->", Phi @ Phi.conj().T, j_now))) / self.n_cells    # current per unit cell
            if keep_correlations:
                jH = U.conj().T @ j_now @ U
                phase = win[i] * np.exp(1j * omega_grid * t[i]) * dt_grid
                # time-ordered pair sum: the running J_tilde holds Σ_{j<i}; C(t_i,t_j) = tr[j_i (1−ρ0) j_j ρ0] per cell²
                jA = (jH @ one_minus_rho0) / self.n_cells
                M_ordered += phase * np.einsum("ab,wbc,ca->w", jA, J_tilde, rho0) \
                    + 0.5 * phase**2 * np.einsum("ab,bc,ca->", jA, jH / self.n_cells, rho0)
                J_tilde += phase[:, None, None] * jH[None, :, :] / self.n_cells
            for s in range(n_sub):
                f = (s + 0.5) / n_sub
                Am = A_t[i] + (A_t[i1] - A_t[i]) * f
                Em = E_t[i] + (E_t[i1] - E_t[i]) * f
                Hm = H_at(Am, Em)
                lhs = I + 0.5j * dt * Hm
                rhs = I - 0.5j * dt * Hm
                Phi = np.linalg.solve(lhs, rhs @ Phi)
                if keep_correlations:
                    U = np.linalg.solve(lhs, rhs @ U)
        window = np.sin(np.pi * t / t[-1]) ** 2
        amp = np.fft.rfft(J * window) * dt_grid
        freqs = np.fft.rfftfreq(len(t), d=dt_grid) * 2 * np.pi
        h = freqs / omega
        spec = np.abs(amp) ** 2                                # current spectrum |J(Ω)|², as in the k-space engine
        if harmonic_max:
            keep = h <= harmonic_max
            h, spec = h[keep], spec[keep]
        out = {"harmonics": h, "spectrum": spec, "convention": "current", "current": J, "t": t, "field": E_t, "amplitude": None,
               "ionization_fraction": 0.0, "gauge": gauge, "n_sites": n, "gap": self.band_gap(), "topological": bool(abs(self.w) > abs(self.v)),
               "scope": "independent electrons at half filling; no dephasing; single-particle Crank-Nicolson propagation"}
        if keep_correlations:
            J_mean = np.array([np.trace(rho0 @ Jt) for Jt in J_tilde])                  # ⟨Ĵ(Ω)⟩ (complex in general)
            # M_ordered holds Σ_{k>j} + ½Σ_{k=j}; the time-ordered double sum counts each k≠j pair twice
            out.update({"omega_grid": omega_grid, "J_mean": J_mean, "J_tilde": J_tilde, "rho0": rho0,
                        "pair_sum_ordered": 2.0 * M_ordered})
        return out
