# SPDX-License-Identifier: MIT
"""Many quantized harmonic modes as a matrix product state.

The electron of ``qedhhg.harmonic_modes`` couples to every mode through the same operator,

    H(t) = H_A + x E(t) + sum_n omega_n a_n^dag a_n + x f(t) sum_n c_n (a_n + a_n^dag),   c_n = lambda sqrt(omega_n / 2),

a star: the dense state grows as (cutoff + 1)^N with the number of modes N.  An orthogonal change of the modes (the
chain mapping of Chin, Rivas, Huelga & Plenio, J. Math. Phys. 51, 092109 (2010)) turns the star into a chain: the
Lanczos tridiagonalization of diag(omega_n) started from c / |c| gives modes b_k = sum_n Q_nk a_n with

    sum_n omega_n a_n^dag a_n = sum_k eps_k b_k^dag b_k + sum_k t_k (b_k^dag b_{k+1} + b_{k+1}^dag b_k),
    sum_n c_n (a_n + a_n^dag) = |c| (b_0 + b_0^dag),

exactly: the electron couples to the first chain mode only, and every term acts on neighbouring sites.  The electron is
the first site, in the eigenbasis of H_A truncated to ``n_electron_states`` states (bound and box continuum, no
absorber, so the evolution is unitary), the modes the next sites (Fock dimension ``fock_cutoff + 1``).  The state is a
matrix product state propagated by two-site TDVP (``tensornet.tdvp_evolve`` with a ``tensornet.BondMPO``); the photon
numbers and coherent amplitudes of the original modes follow from the chain modes' one-body correlations,
<a_m^dag a_n> = sum_kl Q_mk Q_nl <b_k^dag b_l> and <a_n> = sum_k Q_nk <b_k>.

References for the checks: the same chain Hamiltonian evolved densely (``tensornet.exact_evolution``), the star in the
original modes evolved densely (the mapping), and at weak coupling the coherent amplitudes of the classical current,
<a_n>(T) = -i c_n e^{-i omega_n T} int f(t) <x>(t) e^{i omega_n t} dt with <x> from the electron alone."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import expm_multiply

from ..tensornet.mps import (
    MPS,
    BondMPO,
    apply_local_sum,
    correlation_matrix,
    exact_evolution,
    mps_from_dense,
    product_mps,
    tdvp_evolve,
)
from .atoms import ModelAtom
from .harmonic_modes import field_from_intensity

__all__ = ["MultimodeQEDChain", "chain_mapping"]


def chain_mapping(omegas: np.ndarray, couplings: np.ndarray) -> dict:
    """Lanczos tridiagonalization of diag(omegas) from couplings / |couplings| (full reorthogonalization): the
    orthogonal Q (columns: the chain modes in the original ones), the chain energies eps, hoppings t and the coupling
    |c| of the first chain mode."""
    w = np.asarray(omegas, float)
    c = np.asarray(couplings, float)
    N = w.size
    Q = np.zeros((N, N))
    eps, hop = np.zeros(N), np.zeros(max(N - 1, 0))
    q = c / np.linalg.norm(c)
    Q[:, 0] = q
    for k in range(N):
        v = w * Q[:, k]
        eps[k] = Q[:, k] @ v
        v = v - eps[k] * Q[:, k] - (hop[k - 1] * Q[:, k - 1] if k > 0 else 0.0)
        for _ in range(2):                                  # full reorthogonalization
            v = v - Q[:, :k + 1] @ (Q[:, :k + 1].T @ v)
        if k < N - 1:
            hop[k] = np.linalg.norm(v)
            if hop[k] < 1e-14:
                raise ValueError("degenerate mode frequencies: the chain ends early (merge equal modes)")
            Q[:, k + 1] = v / hop[k]
    T = np.diag(eps) + np.diag(hop, 1) + np.diag(hop, -1)
    return {"Q": Q, "eps": eps, "hop": hop, "coupling": float(np.linalg.norm(c)),
            "residual": float(np.abs(Q.T @ np.diag(w) @ Q - T).max())}


def _ladder(d: int) -> tuple:
    a = np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)
    return a, a.conj().T


@dataclass
class MultimodeQEDChain:
    """The electron of ``qedhhg.harmonic_modes`` and the harmonic modes ``orders`` (module docstring)."""

    atom: ModelAtom
    omega: float = 0.057
    orders: tuple = (3, 5)
    intensity_w_cm2: float = 1.0e14
    fock_cutoff: int | tuple = 2
    n_electron_states: int = 64
    cycles: float = 4.0
    coupling_scale: float = 1.0
    kinetic: str = "spectral"

    # ---------------------------------------------------------------------------------------------------------- model
    @property
    def field(self) -> float:
        return field_from_intensity(self.intensity_w_cm2)

    def mode_frequencies(self) -> np.ndarray:
        return np.array([o * self.omega for o in self.orders], float)

    def mode_couplings(self) -> np.ndarray:
        """c_n = lambda sqrt(omega_n / 2) (``harmonic_modes``), times ``coupling_scale``."""
        return float(self.coupling_scale) * self.atom.coupling * np.sqrt(self.mode_frequencies() / 2)

    def duration(self) -> float:
        return float(self.cycles) * 2 * np.pi / self.omega

    def envelope(self, t):
        return np.sin(np.pi * np.clip(np.asarray(t, float) / self.duration(), 0.0, 1.0)) ** 2

    def drive(self, t: float) -> float:
        return float(self.field * self.envelope(t) * np.cos(self.omega * t))

    def electron_basis(self) -> dict:
        """The lowest ``n_electron_states`` eigenstates of H_A = T + V + N (s lambda)^2 x^2 / 2 on the atom's grid (the
        dipole self-energy of the N modes, s = ``coupling_scale``; for two modes and s = 1 the electron of
        ``harmonic_modes``): energies and the dipole matrix.  ``kinetic`` "spectral" (default): the Fourier kinetic
        energy of ``harmonic_modes`` (a periodic box); "finite_difference": the three-point Laplacian (a box with walls).
        No absorber: the evolution is unitary."""
        if not hasattr(self, "_basis"):
            g = self.atom.grid
            lam = float(self.coupling_scale) * self.atom.coupling
            if self.kinetic == "spectral":
                H = self.atom.spectral_kinetic_matrix()
            elif self.kinetic == "finite_difference":
                H = np.asarray(g.laplacian_matrix().todense(), float)
            else:
                raise ValueError("kinetic must be 'spectral' or 'finite_difference'")
            v = self.atom.static_potential() - 0.5 * self.atom.coupling ** 2 * g.x ** 2      # the bare well
            H = H + np.diag(v + 0.5 * len(self.orders) * lam ** 2 * g.x ** 2)
            E, V = np.linalg.eigh(H)
            n = int(self.n_electron_states)
            V = V[:, :n]
            X = V.T @ (g.x[:, None] * V)
            self._basis = {"energies": E[:n], "dipole": 0.5 * (X + X.T), "vectors": V}
        return self._basis

    def chain(self) -> dict:
        return chain_mapping(self.mode_frequencies(), self.mode_couplings())

    def cutoffs(self) -> list:
        """The Fock cutoff of every chain mode: ``fock_cutoff`` for all, or a sequence for the first chain modes (the
        last value repeated).  The first chain modes carry the length-gauge dressing of an electron far from the core
        (a displacement lambda^2 x / |c| in the first), so the two-photon correlations converge in their cutoffs slower
        than in a star of the same cutoff (``docs/qed_mode_chain.py``)."""
        N = len(self.orders)
        if np.isscalar(self.fock_cutoff):
            return [int(self.fock_cutoff)] * N
        c = [int(x) for x in self.fock_cutoff]
        return (c + [c[-1]] * N)[:N]

    def _ladders(self) -> list:
        return [_ladder(k + 1) for k in self.cutoffs()]

    def mpo(self) -> BondMPO:
        b = self.electron_basis()
        ch = self.chain()
        N = len(self.orders)
        lad = self._ladders()
        He, X = np.diag(b["energies"]).astype(complex), b["dipole"].astype(complex)
        onsite = [lambda t, He=He, X=X: He + self.drive(t) * X] + [ch["eps"][k] * (lad[k][1] @ lad[k][0]) for k in range(N)]
        a0, ad0 = lad[0]
        bonds = [[(X, a0 + ad0, lambda t, C=ch["coupling"]: C * float(self.envelope(t)))]]
        for k in range(N - 1):
            bonds.append([(lad[k][1], lad[k + 1][0], ch["hop"][k]), (lad[k][0], lad[k + 1][1], ch["hop"][k])])
        return BondMPO([b["energies"].size] + [c + 1 for c in self.cutoffs()], onsite, bonds)

    def initial_state(self) -> MPS:
        n_e = int(self.n_electron_states)
        e0 = np.zeros(n_e)
        e0[0] = 1.0
        vacs = []
        for c in self.cutoffs():
            v = np.zeros(c + 1)
            v[0] = 1.0
            vacs.append(v)
        return product_mps([e0] + vacs)

    # ---------------------------------------------------------------------------------------------------- observables
    @staticmethod
    def conditioned_on_ground_state(psi: MPS) -> MPS:
        """The photon state given the electron in its ground state (the first basis state): <g|psi>, an MPS of the
        chain modes, unnormalized (its norm squared is the probability)."""
        A0 = psi.tensors[0][0, 0, :]                                          # (D,)
        A1 = np.tensordot(A0, psi.tensors[1], axes=(0, 0))[None, :, :]       # (1, d)
        return MPS([A1] + [A.copy() for A in psi.tensors[2:]], center=None)

    def _modes(self, psi: MPS, first: int) -> dict:
        ch = self.chain()
        Q = ch["Q"]
        N = len(self.orders)
        lad = self._ladders()
        sites = list(range(first, first + N))
        nrm = psi.norm() ** 2
        rho1 = correlation_matrix(psi, [x[1] for x in lad], [x[0] for x in lad], sites)   # <b_k^dag b_l>
        bk = np.array([psi.expect({s: lad[k][0]}) for k, s in enumerate(sites)]) / nrm
        n_modes = np.real(np.einsum("nk,kl,nl->n", Q, rho1, Q))
        amp = Q @ bk
        return {"photon_numbers": n_modes, "coherent_amplitudes": amp, "coherent_photons": np.abs(amp) ** 2,
                "norm": float(nrm), "chain_photons": np.real(np.diag(rho1))}

    def mode_observables(self, psi: MPS) -> dict:
        """The photon state of the harmonics given the electron in its ground state (the definition of
        ``harmonic_modes`` and of its reference, Eqs. C2-C3): photon numbers <a_n^dag a_n> and coherent amplitudes <a_n>
        of the original modes from the chain modes' correlations, <a_m^dag a_n> = sum_kl Q_mk Q_nl <b_k^dag b_l>, with the
        probability of the ground state.  The photon numbers traced over the electron also contain the length-gauge
        dressing of the excited and continuum electron, which needs Fock cutoffs far above the radiated light (they
        change by a quarter from cutoff 2 to 3 where the conditioned state has converged): they are returned under
        ``traced`` for convergence studies, not as the emitted light."""
        traced = self._modes(psi, 1)
        out = self._modes(self.conditioned_on_ground_state(psi), 0)
        out["ground_population"] = float(out["norm"] / traced["norm"])
        out["traced"] = traced
        return out

    def photon_correlations(self, psi: MPS) -> dict:
        """The two-photon correlations of the conditioned photon state (``mode_observables``): G_ij = <a_i^dag a_j^dag a_i
        a_j>, g2_ij = G_ij / (n_i n_j) and the Cauchy-Schwarz ratio R_ij = G_ij^2 / (G_ii G_jj) of ``harmonic_modes`` (R > 1
        witnesses non-classical correlations between harmonics).  For each j the state a_j |phi> is built exactly
        (``tensornet.apply_local_sum``, a_j = sum_k Q_jk b_k) and its one-body correlations give G_ij = sum_kl Q_ik Q_il
        <phi| a_j^dag b_k^dag b_l a_j |phi>."""
        phi = self.conditioned_on_ground_state(psi)
        Q = self.chain()["Q"]
        N = len(self.orders)
        lad = self._ladders()
        A, AD = [x[0] for x in lad], [x[1] for x in lad]
        nrm = phi.norm() ** 2
        n = np.real(np.einsum("nk,kl,nl->n", Q, correlation_matrix(phi, AD, A, list(range(N))), Q))
        G = np.zeros((N, N))
        for j in range(N):
            chi = apply_local_sum(phi, {k: Q[j, k] * A[k] for k in range(N)})
            C = correlation_matrix(chi, AD, A, list(range(N))) * (chi.norm() ** 2 / nrm)
            G[:, j] = np.real(np.einsum("ik,kl,il->i", Q, C, Q))
        G = 0.5 * (G + G.T)
        with np.errstate(divide="ignore", invalid="ignore"):
            g2 = G / np.outer(n, n)
            R = G ** 2 / np.outer(np.diag(G), np.diag(G))
        return {"photon_numbers": n, "G": G, "g2": g2, "cauchy_schwarz": R}

    # ---------------------------------------------------------------------------------------------------- propagation
    def propagate(self, *, dt: float = 0.25, max_bond: int | None = 32, cutoff: float = 0.0,
                  correlations: bool = False) -> dict:
        """Two-site TDVP over the pulse in steps of ``dt``, truncating every split to ``max_bond`` (and to the discarded
        weight ``cutoff``, relative to the norm).  The default ``cutoff`` is 0: the radiated photon numbers are 1e-7 to
        1e-14 of the norm, and a weight cutoff of 1e-12 per split (summed over the steps) removes the weak harmonics
        (the bond dimension is the control).  With ``correlations`` the two-photon correlations of the conditioned state
        are added (``photon_correlations``).  The final state is returned as ``state``."""
        n = int(round(self.duration() / float(dt)))
        t = np.array([0.0, self.duration()])
        res = tdvp_evolve(self.initial_state(), self.mpo(), t, n_steps=n, max_bond=max_bond, cutoff=cutoff)
        final = res["states"][-1]
        out = self.mode_observables(final)
        if correlations:
            out["correlations"] = self.photon_correlations(final)
        out.update({"max_bond": res["max_bond"], "discarded": res["discarded"], "steps": n, "dt": self.duration() / n,
                    "state": final})
        return out

    def dense_chain(self, *, n_steps: int = 2000) -> dict:
        """The chain Hamiltonian evolved densely (midpoint exponentials), for few modes: the MPS's reference."""
        mpo = self.mpo()
        psi0 = self.initial_state().to_dense()
        psi = exact_evolution(mpo, psi0, np.array([0.0, self.duration()]), substeps=int(n_steps))[-1]
        return self.mode_observables(mps_from_dense(psi, mpo.dims))

    def dense_star(self, *, n_steps: int = 2000, fock_cutoff: int | None = None) -> dict:
        """The star in the original modes, evolved densely (a different truncation: ``fock_cutoff`` per original mode,
        by default the largest chain cutoff), for few modes: the reference of the chain mapping."""
        import scipy.sparse as sp
        b = self.electron_basis()
        N, d = len(self.orders), int(max(self.cutoffs()) if fock_cutoff is None else fock_cutoff) + 1
        a, ad = _ladder(d)
        w, c = self.mode_frequencies(), self.mode_couplings()
        n_e = b["energies"].size

        def embed(op, k):
            mats = [sp.identity(n_e, format="csr")] + [sp.identity(d, format="csr")] * N
            mats[k] = sp.csr_matrix(op)
            out = mats[0]
            for m in mats[1:]:
                out = sp.kron(out, m, format="csr")
            return out
        He = embed(np.diag(b["energies"]), 0)
        X = embed(b["dipole"], 0)
        Hm = sum(w[n] * embed(ad @ a, n + 1) for n in range(N))
        Bq = sum(c[n] * embed(a + ad, n + 1) for n in range(N))
        XB = X @ Bq
        psi = np.zeros(He.shape[0], complex)
        psi[0] = 1.0
        h = self.duration() / int(n_steps)
        for s in range(int(n_steps)):
            tm = (s + 0.5) * h
            H = He + Hm + self.drive(tm) * X + float(self.envelope(tm)) * XB
            psi = expm_multiply(-1j * h * H.tocsc(), psi)
        psi = psi.reshape([n_e] + [d] * N)
        def stats(phi, first):
            nums, amps = [], []
            nrm = float(np.sum(np.abs(phi) ** 2))
            for n in range(N):
                ax = n + first
                pn = np.sum(np.abs(phi) ** 2, axis=tuple(i for i in range(phi.ndim) if i != ax))
                nums.append(float(np.arange(d) @ pn) / nrm)
                moved = np.moveaxis(phi, ax, -1)
                amps.append(complex(np.sum(moved[..., :-1].conj() * moved[..., 1:] * np.sqrt(np.arange(1, d)))) / nrm)
            return {"photon_numbers": np.array(nums), "coherent_amplitudes": np.array(amps),
                    "coherent_photons": np.abs(np.array(amps)) ** 2, "norm": nrm}
        phi = psi[0]
        out = stats(phi, 0)
        out["traced"] = stats(psi, 1)
        out["ground_population"] = float(out["norm"] / out["traced"]["norm"])
        P = np.abs(phi) ** 2 / out["norm"]
        nn = np.arange(d)
        G = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                shape_i = [1] * N
                shape_i[i] = d
                ni = nn.reshape(shape_i)
                if i == j:
                    G[i, i] = float(np.sum(P * ni * (ni - 1)))
                else:
                    shape_j = [1] * N
                    shape_j[j] = d
                    G[i, j] = float(np.sum(P * ni * nn.reshape(shape_j)))
        with np.errstate(divide="ignore", invalid="ignore"):
            out["G"], out["g2"] = G, G / np.outer(out["photon_numbers"], out["photon_numbers"])
            out["cauchy_schwarz"] = G ** 2 / np.outer(np.diag(G), np.diag(G))
        return out

    def classical_amplitudes(self, *, n_steps: int = 4000) -> dict:
        """The coherent amplitudes of the classical current at first order in the coupling: the electron alone in the
        driver, <a_n>(T) = -i c_n e^{-i omega_n T} int f(t) <x>(t) e^{i omega_n t} dt."""
        b = self.electron_basis()
        He, X = np.diag(b["energies"]), b["dipole"]
        psi = np.zeros(He.shape[0], complex)
        psi[0] = 1.0
        T = self.duration()
        h = T / int(n_steps)
        ts = (np.arange(int(n_steps) + 1)) * h
        xs = np.empty(ts.size)
        xs[0] = float(np.real(psi.conj() @ X @ psi))
        for s in range(int(n_steps)):
            tm = (s + 0.5) * h
            w_, V = np.linalg.eigh(He + self.drive(tm) * X)
            psi = V @ (np.exp(-1j * h * w_) * (V.conj().T @ psi))
            xs[s + 1] = float(np.real(psi.conj() @ X @ psi))
        w, c = self.mode_frequencies(), self.mode_couplings()
        f = self.envelope(ts)
        amps = np.array([-1j * c[n] * np.exp(-1j * w[n] * T) * np.trapezoid(f * xs * np.exp(1j * w[n] * ts), ts)
                         for n in range(len(w))])
        return {"coherent_amplitudes": amps, "coherent_photons": np.abs(amps) ** 2, "dipole": xs, "t": ts}
