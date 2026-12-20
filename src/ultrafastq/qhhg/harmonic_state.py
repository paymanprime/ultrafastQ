# SPDX-License-Identifier: MIT
"""The quantum state of the harmonics.

:class:`HarmonicState` holds the state of the harmonic modes q in one of two representations.

**``"mixture"``.** A weighted mixture of Gaussian states over the orders: the
:class:`ultrafastq.theory.harmonic_state.HarmonicMixture` of the local linearization, in interleaved
quadratures (x_1, p_1, x_2, p_2, ...) with vacuum variance 1/2.

**``"fock"``.** A density matrix in a truncated Fock basis, for few modes: exact references, conditioned states and
non-Gaussian features.

**Moments (exact for both representations).** Every moment the observables need is linear in the density matrix, so a
mixture's moment is the weighted sum of its components' moments. For one Gaussian component, write a_k = mu_k + b_k
with the normally ordered fluctuation moments N_kl = <b_k^dag b_l> and M_kl = <b_k b_l>. From the component's
quadrature covariance V (vacuum 1/2):

    N_kl = (V[x_k x_l] + V[p_k p_l] + i (V[x_k p_l] - V[p_k x_l])) / 2 - delta_kl / 2,
    M_kl = (V[x_k x_l] - V[p_k p_l] + i (V[x_k p_l] + V[p_k x_l])) / 2.

Wick's theorem for the normally ordered Gaussian fluctuations then gives the fourth moment:

    <a_i^dag a_j^dag a_j a_i> = |mu_i|^2 |mu_j|^2 + conj(M_ij) mu_i mu_j + N_ij conj(mu_j) mu_i + N_ji conj(mu_i) mu_j
                                + M_ij conj(mu_i) conj(mu_j) + N_ii |mu_j|^2 + N_jj |mu_i|^2
                                + |M_ij|^2 + |N_ij|^2 + N_ii N_jj.

**Photon statistics.**
* g2(i, j) = <a_i^dag a_j^dag a_j a_i> / (<n_i> <n_j>).
* The Mandel parameter Q_i = <n_i> (g2(i, i) - 1).

Closed forms these reproduce: coherent light 1; thermal light 2; squeezed vacuum 3 + 1/n; between the two modes of a
two-mode squeezed vacuum 2 + 1/n.

**Squeezing.** 10 log10 of the smallest quadrature variance over the vacuum value, per order.

**Entanglement.**
* Mixture: the covariance PPT criterion, sufficient for any state, and the logarithmic negativity of the Gaussian
  state with the same covariance (Simon's closed form).
* Fock: the exact log-negativity, the log of the trace norm of the partially transposed two-mode state.

**Wigner negativity.** The negative volume of a mode's reduced Wigner function, from the Laguerre expansion of its Fock
density matrix (normalized over dx dp, vacuum (1/pi) exp(-x^2 - p^2)). The Fock state |1> has 2/sqrt(e) - 1. A
mixture with non-negative weights of physical Gaussian components has a non-negative Wigner function: its negativity
is exactly 0.

**Builders.** From a ``theory.harmonic_state.HarmonicMixture``, a ``phasespace.GaussianState``, a driver and medium (the response is linearized
around the driver's phase-space samples), or a :class:`ultrafastq.scenario.Scenario`; and Fock states of standard
light.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

__all__ = ["HarmonicState", "fock_number", "fock_coherent", "fock_thermal", "fock_squeezed_vacuum", "fock_two_mode_squeezed_vacuum",
           "gaussian_to_fock"]


def _component_moments(means: np.ndarray, covs: np.ndarray) -> tuple:
    """(mu, N, M) of every component: (S, nq), (S, nq, nq), (S, nq, nq), from interleaved quadratures (vacuum 1/2)."""
    nq = means.shape[1] // 2
    mu = (means[:, 0::2] + 1j * means[:, 1::2]) / np.sqrt(2.0)
    Vxx, Vpp = covs[:, 0::2, 0::2], covs[:, 1::2, 1::2]
    Vxp, Vpx = covs[:, 0::2, 1::2], covs[:, 1::2, 0::2]
    N = 0.5 * (Vxx + Vpp + 1j * (Vxp - Vpx)) - 0.5 * np.eye(nq)[None]
    M = 0.5 * (Vxx - Vpp + 1j * (Vxp + Vpx))
    return mu, N, M


def _g4(mu, N, M, i, j):
    """<a_i^dag a_j^dag a_j a_i> per component (Wick, see the module docstring)."""
    mi, mj = mu[:, i], mu[:, j]
    val = (np.abs(mi) ** 2 * np.abs(mj) ** 2 + np.conj(M[:, i, j]) * mi * mj + N[:, i, j] * np.conj(mj) * mi
           + N[:, j, i] * np.conj(mi) * mj + M[:, i, j] * np.conj(mi) * np.conj(mj) + N[:, i, i] * np.abs(mj) ** 2
           + N[:, j, j] * np.abs(mi) ** 2 + np.abs(M[:, i, j]) ** 2 + np.abs(N[:, i, j]) ** 2 + N[:, i, i] * N[:, j, j])
    return val.real


def _destroy(d: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)


@dataclass
class HarmonicState:
    """The state of the harmonic modes ``orders`` (see the module docstring)."""
    orders: tuple
    representation: str
    mixture: object = None               # theory.harmonic_state.HarmonicMixture
    rho: Optional[np.ndarray] = None     # Fock density matrix (d**n, d**n)
    cutoff: Optional[int] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.representation == "mixture":
            if self.mixture is None:
                raise ValueError("a mixture state needs its HarmonicMixture")
            if len(self.orders) != self.mixture.n_modes:
                raise ValueError("one order per mode")
        elif self.representation == "fock":
            rho = np.asarray(self.rho, complex)
            d = int(self.cutoff)
            n = len(self.orders)
            if rho.shape != (d**n, d**n):
                raise ValueError(f"a Fock state of {n} modes with cutoff {d} is ({d**n}, {d**n})")
            if not np.allclose(rho, rho.conj().T, atol=1e-10):
                raise ValueError("the density matrix must be Hermitian")
            tr = float(np.trace(rho).real)
            if abs(tr - 1) > 1e-6:
                raise ValueError(f"the density matrix has trace {tr:.8f}; truncation or normalization error")
            if np.linalg.eigvalsh(rho).min() < -1e-8:
                raise ValueError("the density matrix must be positive semidefinite")
            self.rho = rho
        else:
            raise ValueError("representation must be 'mixture' or 'fock'")

    # ----------------------------------------------------------------------------------------------- builders
    @classmethod
    def from_mixture(cls, mixture, meta: Optional[dict] = None) -> "HarmonicState":
        return cls(tuple(mixture.orders), "mixture", mixture=mixture, meta={**dict(mixture.meta), **dict(meta or {})})

    @classmethod
    def from_gaussian(cls, state, orders: Optional[Sequence] = None) -> "HarmonicState":
        """One Gaussian component from a ``phasespace.GaussianState`` (normally ordered mean, N and M)."""
        from ..theory.harmonic_state import HarmonicMixture
        mu = np.asarray(state.mu, complex).reshape(-1)
        N = np.asarray(state.N, complex).reshape(mu.size, mu.size)
        M = np.asarray(state.Mm, complex).reshape(mu.size, mu.size)
        nq = mu.size
        Vxx = (N + M).real + 0.5 * np.eye(nq)
        Vpp = (N - M).real + 0.5 * np.eye(nq)
        Vxp = M.imag + N.imag
        Vpx = M.imag - N.imag
        V = np.zeros((2 * nq, 2 * nq))
        V[0::2, 0::2], V[1::2, 1::2], V[0::2, 1::2], V[1::2, 0::2] = Vxx, Vpp, Vxp, Vpx
        m = np.zeros(2 * nq)
        m[0::2], m[1::2] = np.sqrt(2.0) * mu.real, np.sqrt(2.0) * mu.imag
        orders = tuple(orders) if orders is not None else tuple(range(nq))
        mix = HarmonicMixture(orders, np.ones(1), m[None, :], V[None, :, :], {"source": f"GaussianState {getattr(state, 'label', '')}"})
        return cls.from_mixture(mix)

    @classmethod
    def from_response(cls, G, state, orders: Sequence, *, decomposition: str = "auto", n: int = 64, method: str = "stratified",
                      rng=None, spec=None, local_correction: bool = True, include_driver: bool = False,
                      n_per_dim: int = 8) -> "HarmonicState":
        """The harmonic state of complex amplitudes G(alpha) under the driver state (``theory.harmonic_mixture``).
        ``decomposition="auto"`` takes P when the driver's P function is positive (exact at first order in the
        coupling), else W with the local vacuum-cell correction. ``include_driver`` keeps the (undepleted) driver mode
        as the first mode, labelled ``"driver"``: the joint state is the mixture of |alpha> |G(alpha)>, which gives the
        harmonic-driver correlations."""
        from ..theory.expansion import DerivativeSpec
        from ..theory.harmonic_state import harmonic_mixture
        dec = ("P" if state.is_positive("P") else "W") if decomposition == "auto" else decomposition
        labels = tuple(orders)
        Gf = G
        if include_driver:
            labels = ("driver",) + labels

            def Gf(alpha, _G=G):
                a = np.asarray(alpha, complex).reshape(len(alpha), -1)
                return np.concatenate([a[:, :1], np.asarray(_G(alpha), complex).reshape(a.shape[0], -1)], axis=1)
        mix = harmonic_mixture(Gf, state, decomposition=dec, n=n, method=method, orders=labels, rng=rng,
                               spec=spec or DerivativeSpec(), local_correction=local_correction, n_per_dim=n_per_dim)
        return cls.from_mixture(mix, meta={"decomposition": dec, "include_driver": bool(include_driver)})

    @classmethod
    def from_driver(cls, driver, medium, E0: float, omega: float, nbar: float, orders: Sequence, *, coupling: float,
                    n_cycles: float = 8.0, pts_per_cycle: int = 200, cep: float = 0.0, **kw) -> "HarmonicState":
        """The harmonic state of a medium driven by a quantum driver: the driver's phase-space state (``Driver.
        phase_space`` with ``nbar`` photons) and the medium's harmonic amplitudes times ``coupling`` (the
        electron-harmonic coupling, which sets the photon numbers; g2 of coherent components does not depend on it)."""
        from ..qo_core.adapters import MediumResponse, amplitude_functional
        state = driver.phase_space(E0, omega, n_cycles=n_cycles, nbar=nbar, cep=cep)
        model = MediumResponse(medium, omega, n_cycles, pts_per_cycle, list(orders), coupling=coupling)
        G = amplitude_functional(model, state.field_map, "harmonic_amplitudes")
        hs = cls.from_response(G, state, orders, **kw)
        hs.meta.update({"driver": type(driver).__name__, "nbar": float(nbar), "coupling": float(coupling), "E0": float(E0),
                        "omega": float(omega), "n_cycles": float(n_cycles)})
        return hs

    @classmethod
    def from_linearized(cls, deriv: dict, C, *, include_driver: bool = True) -> "HarmonicState":
        """The exact harmonic state of the linearized amplitudes alpha_q = alpha0_q + sum_i d1[i, q] delta_i, with real
        Gaussian driver fluctuations delta (relative amplitude, phase) of covariance C (``qhhg.fluctuation_operator``).

        It is a Gaussian P function (a classical mixture of coherent states). Its mean is alpha0, and with the linear map
        L (rows: the modes, columns: delta) its fluctuation moments are N = conj(L) C L^T and M = L C L^T. With
        ``include_driver`` the driver's relative amplitude 1 + delta_0 is the first mode, labelled ``"driver"``; its g2
        with an order is the harmonic-driver intensity correlation."""
        from ..phasespace import GaussianState
        a0 = np.asarray(deriv["alpha0"], complex).reshape(-1)
        d1 = np.asarray(deriv["d1"], complex).reshape(-1, a0.size)
        Cr = np.asarray(C, float)
        if Cr.shape != (d1.shape[0], d1.shape[0]):
            raise ValueError("C must match the number of fluctuation coordinates")
        L = d1.T                                                      # (n_q, n_delta)
        mu = a0
        labels = tuple(int(q) for q in deriv["orders"])
        if include_driver:
            row = np.zeros((1, d1.shape[0]), complex)
            row[0, 0] = 1.0
            L = np.vstack([row, L])
            mu = np.concatenate([[1.0 + 0j], a0])
            labels = ("driver",) + labels
        N = L.conj() @ Cr @ L.T
        M = L @ Cr @ L.T
        hs = cls.from_gaussian(GaussianState(mu, N, M, label="linearized harmonic amplitudes"), orders=labels)
        hs.meta.update({"source": "linearized amplitudes with Gaussian driver fluctuations (exact)", "include_driver": bool(include_driver)})
        return hs

    @classmethod
    def from_photon_state(cls, amplitudes, orders: Sequence) -> "HarmonicState":
        """A pure state of the harmonic modes from its Fock amplitudes, an array with one axis of length ``cutoff`` per
        mode (for two modes the (m, m) matrix psi[n1, n2])."""
        psi = np.asarray(amplitudes, complex)
        d = psi.shape[0]
        if psi.ndim != len(orders) or any(s != d for s in psi.shape):
            raise ValueError("one axis of equal length per mode")
        v = psi.reshape(-1)
        nrm = float(np.vdot(v, v).real)
        return cls(tuple(orders), "fock", rho=np.outer(v, v.conj()) / nrm, cutoff=d, meta={"source": "pure photon state"})

    @classmethod
    def from_density_matrix(cls, rdm, orders: Sequence) -> "HarmonicState":
        """A density matrix of the harmonic modes, with shape (d,)*2n or (d**n, d**n); it is normalized and its trace
        before normalization (the norm retained, e.g. after absorbing boundaries) is kept in ``meta``."""
        n = len(orders)
        r = np.asarray(rdm, complex)
        d = int(round(r.size ** (1.0 / (2 * n))))
        r = r.reshape(d**n, d**n)
        tr = float(np.trace(r).real)
        if tr <= 0:
            raise ValueError("the density matrix has no weight")
        return cls(tuple(orders), "fock", rho=r / tr, cutoff=d, meta={"source": "density matrix", "retained_norm": tr})

    @classmethod
    def from_harmonic_mode_qed(cls, result: dict, orders: Sequence, *, conditioned: bool = True) -> "HarmonicState":
        """From a ``qedhhg.HarmonicModeQED.propagate()`` result: the photon state conditioned on the electron's ground
        state (``conditioned=True``, as in de-la-Peña et al.), or the photon density matrix traced over the electron."""
        if conditioned:
            hs = cls.from_photon_state(result["photon_state"], orders)
            hs.meta.update({"source": "HarmonicModeQED, conditioned on the ground state", "ground_state_weight": float(result["ground_state_weight"])})
            return hs
        hs = cls.from_density_matrix(result["photon_rdm"], orders)
        hs.meta["source"] = "HarmonicModeQED, traced over the electron"
        return hs

    @classmethod
    def from_scenario(cls, scenario, orders: Sequence, *, coupling: float, **kw) -> "HarmonicState":
        """From a :class:`ultrafastq.scenario.Scenario`: the driver's photon number is the scenario condition
        ``photons_per_pulse``."""
        missing = scenario.unstated()
        if missing:
            raise ValueError(f"the scenario leaves {missing} unstated")
        nbar = scenario.condition("photons_per_pulse")
        if nbar is None:
            raise ValueError("state the driver's photon number as the scenario condition 'photons_per_pulse'")
        b = scenario.build()
        if b.medium is None:
            raise ValueError("the scenario's target has no single-emitter medium")
        hs = cls.from_driver(b.driver, b.medium, b.E0_au, b.omega_au, float(nbar), orders, coupling=coupling, n_cycles=b.n_cycles,
                             cep=scenario.driver.cep, **kw)
        hs.meta["scenario"] = scenario.fingerprint()
        return hs

    # ----------------------------------------------------------------------------------------------- Fock helpers
    @property
    def n_modes(self) -> int:
        return len(self.orders)

    def _ops(self):
        d, n = int(self.cutoff), self.n_modes
        a1 = _destroy(d)
        ops = []
        for k in range(n):
            mats = [np.eye(d, dtype=complex)] * n
            mats[k] = a1
            op = mats[0]
            for m in mats[1:]:
                op = np.kron(op, m)
            ops.append(op)
        return ops

    def _expect(self, op) -> complex:
        return complex(np.trace(self.rho @ op))

    def reduced(self, keep: Sequence[int]) -> np.ndarray:
        """Reduced Fock density matrix of the modes ``keep`` (in the order given)."""
        if self.representation != "fock":
            raise ValueError("reduced states are defined for the Fock representation")
        d, n = int(self.cutoff), self.n_modes
        keep = list(keep)
        r = self.rho.reshape([d] * (2 * n))
        trace_out = [k for k in range(n) if k not in keep]
        for k in sorted(trace_out, reverse=True):
            cur = r.ndim // 2
            r = np.trace(r, axis1=k, axis2=k + cur)
        cur = r.ndim // 2
        kept_sorted = [k for k in range(n) if k in keep]
        perm = [kept_sorted.index(k) for k in keep]
        r = np.transpose(r, perm + [p + cur for p in perm])
        return r.reshape(d ** len(keep), d ** len(keep))

    # ----------------------------------------------------------------------------------------------- moments
    def mean_amplitudes(self) -> np.ndarray:
        """<a_q> per order."""
        if self.representation == "fock":
            return np.array([self._expect(a) for a in self._ops()])
        mu, _, _ = _component_moments(self.mixture.means, self.mixture.covs)
        return np.tensordot(self.mixture.weights, mu, axes=1)

    def photon_numbers(self) -> np.ndarray:
        """<a_q^dag a_q> per order."""
        if self.representation == "fock":
            return np.array([self._expect(a.conj().T @ a).real for a in self._ops()])
        mu, N, _ = _component_moments(self.mixture.means, self.mixture.covs)
        return np.tensordot(self.mixture.weights, np.abs(mu) ** 2 + np.einsum("skk->sk", N).real, axes=1)

    def fourth_moment(self, i: int, j: int) -> float:
        """<a_i^dag a_j^dag a_j a_i>."""
        if self.representation == "fock":
            ops = self._ops()
            ai, aj = ops[i], ops[j]
            return self._expect(ai.conj().T @ aj.conj().T @ aj @ ai).real
        mu, N, M = _component_moments(self.mixture.means, self.mixture.covs)
        return float(np.dot(self.mixture.weights, _g4(mu, N, M, i, j)))

    def g2(self, i: int, j: Optional[int] = None) -> float:
        """Normally ordered g2(i, j) = <a_i^dag a_j^dag a_j a_i> / (<n_i><n_j>) (j = i: the order's own g2)."""
        j = i if j is None else j
        n = self.photon_numbers()
        if n[i] <= 0 or n[j] <= 0:
            raise ValueError("g2 needs non-zero photon numbers")
        return self.fourth_moment(i, j) / (n[i] * n[j])

    def g2_matrix(self) -> np.ndarray:
        n = self.n_modes
        return np.array([[self.g2(i, j) for j in range(n)] for i in range(n)])

    def cauchy_schwarz_ratio(self, i: int, j: int) -> float:
        """R = <a_i^dag a_j^dag a_j a_i>^2 / (<a_i^dag 2 a_i^2> <a_j^dag 2 a_j^2>); R > 1 violates the Cauchy-Schwarz
        inequality obeyed by every classical two-mode state."""
        return self.fourth_moment(i, j) ** 2 / (self.fourth_moment(i, i) * self.fourth_moment(j, j))

    def mandel_q(self, i: int) -> float:
        """Q = (Var n - <n>) / <n> = <n> (g2 - 1): negative for sub-Poissonian light."""
        n = self.photon_numbers()[i]
        return float(n * (self.g2(i) - 1.0))

    # ----------------------------------------------------------------------------------------------- squeezing
    def quadrature_covariance(self, i: int) -> np.ndarray:
        """Symmetrized covariance of (x_i, p_i), vacuum 1/2."""
        if self.representation == "mixture":
            return self.mixture.total_covariance()[2 * i:2 * i + 2, 2 * i:2 * i + 2]
        a = self._ops()[i]
        x = (a + a.conj().T) / np.sqrt(2.0)
        p = (a - a.conj().T) / (1j * np.sqrt(2.0))
        ex, ep = self._expect(x).real, self._expect(p).real
        cxx = self._expect(x @ x).real - ex**2
        cpp = self._expect(p @ p).real - ep**2
        cxp = 0.5 * self._expect(x @ p + p @ x).real - ex * ep
        return np.array([[cxx, cxp], [cxp, cpp]])

    def squeezing_db(self, i: int) -> float:
        """10 log10(smallest quadrature variance / (1/2)); negative below the vacuum."""
        return float(10 * np.log10(np.linalg.eigvalsh(self.quadrature_covariance(i)).min() / 0.5))

    def squeezing_spectrum(self) -> dict:
        return {q: self.squeezing_db(i) for i, q in enumerate(self.orders)}

    # ----------------------------------------------------------------------------------------------- entanglement
    def entanglement(self, i: int, j: int) -> dict:
        """Mixture: covariance PPT (sufficient) and the Gaussian-reference log-negativity. Fock: the exact
        log-negativity ln ||rho^{T_j}||_1 of the reduced two-mode state."""
        if self.representation == "mixture":
            out = dict(self.mixture.entanglement(i, j))
            S = self.mixture.two_mode_covariance(i, j)
            Spt = S * np.outer([1, 1, 1, -1], [1, 1, 1, -1])                          # transpose of mode j: p_j -> -p_j
            Om = np.kron(np.eye(2), np.array([[0.0, 1.0], [-1.0, 0.0]]))
            nu = float(np.min(np.abs(np.linalg.eigvals(1j * Om @ Spt))))              # symplectic eigenvalues, no square roots
            out.update({"ppt_symplectic_eigenvalue": nu, "entangled_by_covariance": bool(nu < 0.5 - 1e-12),
                        "log_negativity_gaussian_reference": float(max(0.0, -np.log(2.0 * nu))) if nu < 0.5 - 1e-12 else 0.0})
            out["method"] = ("covariance PPT (sufficient for any state), from the symplectic eigenvalues of the partially transposed "
                             "covariance; log-negativity of the Gaussian state with that covariance")
            return out
        d = int(self.cutoff)
        r2 = self.reduced([i, j]).reshape(d, d, d, d)
        pt = np.transpose(r2, (0, 3, 2, 1)).reshape(d * d, d * d)           # transpose of mode j
        tn = float(np.sum(np.abs(np.linalg.eigvalsh(0.5 * (pt + pt.conj().T)))))
        return {"orders": (self.orders[i], self.orders[j]), "log_negativity": float(np.log(tn)), "negativity": 0.5 * (tn - 1.0),
                "entangled": bool(tn > 1.0 + 1e-10), "method": "exact partial transpose of the Fock state"}

    # ----------------------------------------------------------------------------------------------- detection
    def apply_loss(self, eta: float, modes: Optional[Sequence[int]] = None) -> "HarmonicState":
        """The state after loss with transmission ``eta`` on ``modes`` (all by default): a Gaussian channel on every
        component (mean sqrt(eta) m, covariance eta V + (1 - eta)/2 on the lossy modes) or Kraus operators in Fock."""
        if not 0.0 < eta <= 1.0:
            raise ValueError("eta lies in (0, 1]")
        modes = list(range(self.n_modes)) if modes is None else list(modes)
        if self.representation == "mixture":
            from ..theory.harmonic_state import HarmonicMixture
            g = np.ones(2 * self.n_modes)
            y = np.zeros(2 * self.n_modes)
            for k in modes:
                g[2 * k:2 * k + 2] = math.sqrt(eta)
                y[2 * k:2 * k + 2] = 0.5 * (1.0 - eta)
            mx = self.mixture
            covs = g[None, :, None] * mx.covs * g[None, None, :] + np.diag(y)[None]
            mix = HarmonicMixture(mx.orders, mx.weights.copy(), mx.means * g[None, :], covs, {**mx.meta, "loss": float(eta)})
            return HarmonicState(self.orders, "mixture", mixture=mix, meta={**self.meta, "loss": float(eta)})
        d, n = int(self.cutoff), self.n_modes
        rho = self.rho
        for k in modes:
            new = np.zeros_like(rho)
            for E in _loss_kraus(eta, d):
                mats = [np.eye(d, dtype=complex)] * n
                mats[k] = E
                op = mats[0]
                for mm in mats[1:]:
                    op = np.kron(op, mm)
                new += op @ rho @ op.conj().T
            rho = new
        return HarmonicState(self.orders, "fock", rho=rho, cutoff=d, meta={**self.meta, "loss": float(eta)})

    def parity(self, i: int) -> float:
        """<(-1)^{n_i}> = pi W_i(0). For a Gaussian component exp(-m^T V^{-1} m / 2) / (2 sqrt(det V))."""
        if self.representation == "fock":
            p = np.diag(self.reduced([i])).real
            return float(np.sum(p * (-1.0) ** np.arange(p.size)))
        m = self.mixture.means[:, 2 * i:2 * i + 2]
        V = self.mixture.covs[:, 2 * i:2 * i + 2, 2 * i:2 * i + 2]
        val = [math.exp(-0.5 * mm @ np.linalg.solve(VV, mm)) / (2.0 * math.sqrt(np.linalg.det(VV))) for mm, VV in zip(m, V)]
        return float(np.dot(self.mixture.weights, val))

    def vacuum_probability(self, modes: Optional[Sequence[int]] = None) -> float:
        """The probability that all ``modes`` are empty (no click on ideal detectors): for a Gaussian component
        exp(-m^T (V + I/2)^{-1} m / 2) / sqrt(det(V + I/2)) over the modes' block."""
        modes = list(range(self.n_modes)) if modes is None else list(modes)
        if self.representation == "fock":
            r = self.reduced(modes)
            return float(r[0, 0].real)
        idx = [j for k in modes for j in (2 * k, 2 * k + 1)]
        out = 0.0
        for w, mm, VV in zip(self.mixture.weights, self.mixture.means[:, idx], self.mixture.covs[:, idx][:, :, idx]):
            Q = VV + 0.5 * np.eye(len(idx))
            out += w * math.exp(-0.5 * mm @ np.linalg.solve(Q, mm)) / math.sqrt(np.linalg.det(Q))
        return float(out)

    def photon_distribution(self, i: int, n_max: int) -> tuple:
        """P(n) of mode i for n <= n_max, and the weight above n_max (truncation)."""
        if self.representation == "fock":
            p = np.diag(self.reduced([i])).real.copy()
            if p.size > n_max + 1:
                return p[: n_max + 1], float(p[n_max + 1:].sum())
            return np.pad(p, (0, n_max + 1 - p.size)), 0.0
        p = np.zeros(n_max + 1)
        for w, mm, VV in zip(self.mixture.weights, self.mixture.means[:, 2 * i:2 * i + 2], self.mixture.covs[:, 2 * i:2 * i + 2, 2 * i:2 * i + 2]):
            rho, _ = gaussian_to_fock(mm, VV, n_max + 1)
            p += w * np.diag(rho).real
        return p, float(max(1.0 - p.sum(), 0.0))

    def quadrature_distribution(self, i: int, theta: float, grid: np.ndarray) -> np.ndarray:
        """The distribution of x_theta = x cos(theta) + p sin(theta) of mode i on ``grid``."""
        x = np.asarray(grid, float)
        if self.representation == "mixture":
            u = np.array([math.cos(theta), math.sin(theta)])
            out = np.zeros_like(x)
            for w, mm, VV in zip(self.mixture.weights, self.mixture.means[:, 2 * i:2 * i + 2], self.mixture.covs[:, 2 * i:2 * i + 2, 2 * i:2 * i + 2]):
                mu, var = float(u @ mm), float(u @ VV @ u)
                out += w * np.exp(-0.5 * (x - mu) ** 2 / var) / math.sqrt(2 * math.pi * var)
            return out
        rho = self.reduced([i])
        d = rho.shape[0]
        psi = _hermite_functions(x, d)
        ph = np.exp(-1j * theta * np.arange(d))
        rr = (ph[:, None] * rho * ph.conj()[None, :])
        return np.real(np.einsum("mx,mn,nx->x", psi, rr, psi))

    def detect(self, povm, i: int) -> np.ndarray:
        """The outcome probabilities of a ``povm`` POVM on mode i: counting POVMs act on the photon-number distribution;
        a homodyne POVM acts on every Gaussian component through its own pre-channels (in Fock, the same effective loss,
        the quadrature distribution and the excess noise as a convolution)."""
        name = getattr(povm, "name", "")
        if povm.outcomes.kind == "discrete":
            nb = float(self.photon_numbers()[i])
            n_cut = max(int(povm.outcomes.size) - 1, int(nb + 8.0 * math.sqrt(nb + 1.0) + 10))
            for _ in range(5):
                pn, lost = self.photon_distribution(i, n_cut)
                if lost <= 1e-10:
                    break
                n_cut *= 2
            else:
                raise ValueError(f"{lost:.2e} of mode {i}'s photon distribution lies above {n_cut} photons")
            return povm.probability(pn)
        if name.startswith("homodyne"):
            if self.representation == "mixture":
                from ..states import GaussianState as SG
                out = 0.0
                for w, mm, VV in zip(self.mixture.weights, self.mixture.means[:, 2 * i:2 * i + 2], self.mixture.covs[:, 2 * i:2 * i + 2, 2 * i:2 * i + 2]):
                    out = out + w * povm.probability(SG(mean=mm.copy(), cov=VV.copy()))
                return np.asarray(out, float)
            meta = povm.meta
            st = self.apply_loss(meta.get("effective_efficiency", meta.get("efficiency", 1.0)), [i]) \
                if meta.get("effective_efficiency", meta.get("efficiency", 1.0)) < 1.0 else self
            grid = np.asarray(povm.outcomes.grid, float)
            p = st.quadrature_distribution(i, float(meta.get("theta", 0.0)), grid)
            eps = float(meta.get("excess_noise", 0.0))
            if eps > 0:
                h = float(np.mean(np.diff(grid)))
                kx = np.arange(-int(6 * math.sqrt(eps / 2) / h) - 1, int(6 * math.sqrt(eps / 2) / h) + 2) * h
                ker = np.exp(-0.5 * kx**2 / (eps / 2)) / math.sqrt(2 * math.pi * eps / 2) * h
                p = np.convolve(p, ker, mode="same")
            return p
        raise NotImplementedError(f"detection of a HarmonicState by {name!r} is not implemented")

    # ----------------------------------------------------------------------------------------------- conditioning
    def _rest(self, j: int) -> tuple:
        rest = [k for k in range(self.n_modes) if k != j]
        if not rest:
            raise ValueError("conditioning on a mode needs at least one other mode; use project_out_vacuum for the same mode")
        return rest, tuple(self.orders[k] for k in rest)

    def _from_components(self, labels, weights, means, covs, meta) -> "HarmonicState":
        from ..theory.harmonic_state import HarmonicMixture
        w = np.asarray(weights, float)
        return HarmonicState(labels, "mixture", mixture=HarmonicMixture(labels, w, np.asarray(means), np.asarray(covs), dict(meta)),
                             meta={**self.meta, **dict(meta)})

    def _fock_project(self, j: int, bra: np.ndarray) -> tuple:
        """sum_{m,n} bra[m] rho[(m, rest), (n, rest)] conj(bra[n]) over mode j: the unnormalized conditional state."""
        d, n = int(self.cutoff), self.n_modes
        r = self.rho.reshape([d] * (2 * n))
        r = np.moveaxis(r, [j, n + j], [0, n])
        r = np.tensordot(bra, r, axes=([0], [0]))                               # contracts the ket index of mode j
        r = np.tensordot(r, np.conj(bra), axes=([n - 1], [0]))                  # contracts the bra index of mode j
        m = n - 1
        r = r.reshape(d**m, d**m)
        return r, float(np.trace(r).real)

    def condition_on_quadrature(self, j: int, x: float, theta: float = 0.0) -> tuple:
        """The other modes conditioned on the outcome x of a homodyne measurement of x_theta on mode j, and the outcome's
        probability density. Gaussian conditioning per component (weights times the component likelihoods), or the
        projection on the quadrature eigenstate, <x_theta|m> = e^{-i theta m} psi_m(x), in Fock."""
        rest, labels = self._rest(j)
        if self.representation == "fock":
            bra = np.exp(-1j * theta * np.arange(int(self.cutoff))) * _hermite_functions(np.array([x]), int(self.cutoff))[:, 0]
            r, dens = self._fock_project(j, bra)
            return HarmonicState(labels, "fock", rho=r / dens, cutoff=self.cutoff, meta={**self.meta, "conditioned": f"x_{theta:.3f} = {x}"}), dens
        u = np.array([math.cos(theta), math.sin(theta)])
        ridx = [q for k in rest for q in (2 * k, 2 * k + 1)]
        jb = [2 * j, 2 * j + 1]
        W, Ms, Cs = [], [], []
        for w, mm, VV in zip(self.mixture.weights, self.mixture.means, self.mixture.covs):
            my, vyy = float(u @ mm[jb]), float(u @ VV[np.ix_(jb, jb)] @ u)
            vry = VV[np.ix_(ridx, jb)] @ u
            W.append(w * math.exp(-0.5 * (x - my) ** 2 / vyy) / math.sqrt(2 * math.pi * vyy))
            Ms.append(mm[ridx] + vry * (x - my) / vyy)
            Cs.append(VV[np.ix_(ridx, ridx)] - np.outer(vry, vry) / vyy)
        dens = float(np.sum(W))
        return self._from_components(labels, np.array(W) / dens, Ms, Cs, {"conditioned": f"x_{theta:.3f} = {x}"}), dens

    def condition_on_vacuum(self, j: int, *, efficiency: float = 1.0) -> tuple:
        """The other modes conditioned on no photon detected in mode j (detector efficiency as loss before the
        projection), and the probability of that outcome. Gaussian conditioning on the vacuum, a Gaussian measurement
        of covariance I/2 at the origin."""
        st = self.apply_loss(efficiency, [j]) if efficiency < 1.0 else self
        rest, labels = st._rest(j)
        if st.representation == "fock":
            bra = np.zeros(int(st.cutoff), complex)
            bra[0] = 1.0
            r, p0 = st._fock_project(j, bra)
            return HarmonicState(labels, "fock", rho=r / p0, cutoff=st.cutoff, meta={**st.meta, "conditioned": "vacuum"}), p0
        ridx = [q for k in rest for q in (2 * k, 2 * k + 1)]
        jb = [2 * j, 2 * j + 1]
        W, Ms, Cs = [], [], []
        for w, mm, VV in zip(st.mixture.weights, st.mixture.means, st.mixture.covs):
            A = VV[np.ix_(jb, jb)] + 0.5 * np.eye(2)
            gain = VV[np.ix_(ridx, jb)] @ np.linalg.inv(A)
            W.append(w * math.exp(-0.5 * mm[jb] @ np.linalg.solve(A, mm[jb])) / math.sqrt(np.linalg.det(A)))
            Ms.append(mm[ridx] - gain @ mm[jb])
            Cs.append(VV[np.ix_(ridx, ridx)] - gain @ VV[np.ix_(jb, ridx)])
        p0 = float(np.sum(W))
        return st._from_components(labels, np.array(W) / p0, Ms, Cs, {"conditioned": "vacuum"}), p0

    def condition_on_click(self, j: int, *, efficiency: float = 1.0) -> tuple:
        """The other modes conditioned on a click (one photon or more) in mode j, and the click probability:
        [rho_rest - P0 rho_rest|vacuum] / (1 - P0), a signed mixture in the Gaussian representation."""
        st = self.apply_loss(efficiency, [j]) if efficiency < 1.0 else self
        rest, labels = st._rest(j)
        vac, p0 = st.condition_on_vacuum(j)
        pc = 1.0 - p0
        if pc <= 1e-15:
            raise ValueError("mode j never clicks")
        if st.representation == "fock":
            marg = st.reduced(rest)
            return HarmonicState(labels, "fock", rho=(marg - p0 * vac.rho) / pc, cutoff=st.cutoff, meta={**st.meta, "conditioned": "click"}), pc
        ridx = [q for k in rest for q in (2 * k, 2 * k + 1)]
        mx = st.mixture
        W = np.concatenate([mx.weights / pc, -p0 * vac.mixture.weights / pc])
        Ms = np.concatenate([mx.means[:, ridx], vac.mixture.means])
        Cs = np.concatenate([mx.covs[:, ridx][:, :, ridx], vac.mixture.covs])
        return st._from_components(labels, W, Ms, Cs, {"conditioned": "click"}), pc

    def to_fock(self, cutoff: int) -> "HarmonicState":
        """A single-mode mixture as a Fock density matrix (sum of its components' ``gaussian_to_fock``)."""
        if self.representation == "fock":
            return self
        if self.n_modes != 1:
            raise NotImplementedError("to_fock converts single-mode mixtures")
        rho = np.zeros((int(cutoff), int(cutoff)), complex)
        lost = 0.0
        for w, mm, VV in zip(self.mixture.weights, self.mixture.means, self.mixture.covs):
            r, lo = gaussian_to_fock(mm, VV, int(cutoff))
            rho += w * r
            lost += w * lo
        tr = float(np.trace(rho).real)
        if abs(1.0 - tr) > 1e-6:
            raise ValueError(f"the cutoff {cutoff} loses {1 - tr:.2e} of the weight")
        return HarmonicState(self.orders, "fock", rho=rho / tr, cutoff=int(cutoff), meta={**self.meta, "converted": "to Fock"})

    def project_out_vacuum(self, j: int = 0) -> tuple:
        """The state after the outcome 'not vacuum' of mode j, with the projector 1 - |0><0| on that mode (the HHG cat
        when mode j is the driver in the frame displaced by its initial amplitude), and the outcome's probability."""
        st = self.to_fock(self.meta.get("fock_cutoff", 80)) if self.representation == "mixture" else self
        d, n = int(st.cutoff), st.n_modes
        Pj = np.eye(d, dtype=complex)
        Pj[0, 0] = 0.0
        mats = [np.eye(d, dtype=complex)] * n
        mats[j] = Pj
        op = mats[0]
        for mm in mats[1:]:
            op = np.kron(op, mm)
        r = op @ st.rho @ op
        p = float(np.trace(r).real)
        if p <= 1e-15:
            raise ValueError("the mode is in its vacuum")
        return HarmonicState(st.orders, "fock", rho=r / p, cutoff=d, meta={**st.meta, "conditioned": "not vacuum"}), p

    def fidelity(self, target) -> float:
        """Fidelity with a pure state (amplitude vector) or a density matrix (Uhlmann), in the Fock representation."""
        if self.representation != "fock":
            raise ValueError("fidelity is computed in the Fock representation (to_fock)")
        t = np.asarray(target, complex)
        D = self.rho.shape[0]
        if t.ndim == 1:
            t = np.pad(t, (0, max(D - t.size, 0)))[:D]
            return float(np.real(np.conj(t) @ self.rho @ t))
        from scipy.linalg import sqrtm
        sr = sqrtm(self.rho)
        return float(np.real(np.trace(sqrtm(sr @ t @ sr))) ** 2)

    # ----------------------------------------------------------------------------------------------- Wigner function
    def wigner(self, i: int, x: np.ndarray, p: np.ndarray, *, indexing: str = "ij") -> np.ndarray:
        """W(x, p) of mode i (normalized over dx dp; vacuum (1/pi) exp(-x^2 - p^2)) from its reduced Fock density matrix
        (Laguerre expansion). For a mixture, the Gaussian components' Wigner functions are summed. ``indexing="ij"``
        (default): rows x, columns p, as the non-Gaussian core; ``"xy"``: rows p, columns x."""
        X, P = np.meshgrid(np.asarray(x, float), np.asarray(p, float), indexing=indexing)
        if self.representation == "mixture":
            W = np.zeros_like(X)
            m, C = self.mixture.means[:, 2 * i:2 * i + 2], self.mixture.covs[:, 2 * i:2 * i + 2, 2 * i:2 * i + 2]
            for w, mm, CC in zip(self.mixture.weights, m, C):
                inv = np.linalg.inv(CC)
                dx, dp = X - mm[0], P - mm[1]
                q = inv[0, 0] * dx**2 + 2 * inv[0, 1] * dx * dp + inv[1, 1] * dp**2
                W += w * np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(CC)))
            return W
        from scipy.special import eval_genlaguerre
        rho = self.reduced([i])
        d = rho.shape[0]
        A = (X + 1j * P) * np.sqrt(2.0)                  # 2 alpha with alpha = (x + i p)/sqrt(2)
        B = np.abs(A) ** 2
        W = np.zeros_like(X)
        for m_ in range(d):
            if abs(rho[m_, m_]) > 0:
                W += np.real(rho[m_, m_] * (-1) ** m_ * eval_genlaguerre(m_, 0, B))
            for n_ in range(m_ + 1, d):
                if abs(rho[m_, n_]) > 0:
                    W += 2 * np.real(rho[m_, n_] * (-1) ** m_ * A ** (n_ - m_) * math.sqrt(math.factorial(m_) / math.factorial(n_))
                                     * eval_genlaguerre(m_, n_ - m_, B))
        return W * np.exp(-B / 2) / np.pi

    def wigner_negativity(self, i: int, *, extent: Optional[float] = None, n_grid: int = 241) -> float:
        """The negative volume of mode i's Wigner function, integral of max(-W, 0) dx dp. Exactly 0 for a mixture of
        physical Gaussian components with non-negative weights; on a grid for a Fock state."""
        if self.representation == "mixture":
            ok = np.all(self.mixture.weights >= 0) and all(np.linalg.eigvalsh(C[2 * i:2 * i + 2, 2 * i:2 * i + 2]).min() > 0
                                                           for C in self.mixture.covs)
            if ok:
                return 0.0
        n = self.photon_numbers()[i]
        L = extent if extent is not None else 4.0 + 2.0 * np.sqrt(max(n, 0.0) + 1.0)
        g = np.linspace(-L, L, int(n_grid))
        W = self.wigner(i, g, g)
        h = g[1] - g[0]
        return float(np.sum(np.maximum(-W, 0.0)) * h * h)


# ---------------------------------------------------------------------------------------------- Gaussian to Fock
def gaussian_to_fock(mean, cov, cutoff: int, *, margin: Optional[int] = None) -> tuple:
    """The Fock density matrix (cutoff x cutoff) of a single-mode Gaussian state with quadrature mean and covariance
    (vacuum 1/2), as D(alpha) S(xi) rho_th S(xi)^dag D(alpha)^dag:
    * n_th = sqrt(det V) - 1/2;
    * xi = r e^{i theta}, with e^{2r} the larger eigenvalue of V / sqrt(det V) and theta twice the angle of the squeezed
      eigenvector (S(xi) squeezes the quadrature at angle theta / 2);
    * alpha = (x + i p) / sqrt(2).
    The operators act on an enlarged basis (``margin`` extra levels) before truncation. Returns (rho, the weight lost
    to the truncation)."""
    from scipy.linalg import expm
    m = np.asarray(mean, float).reshape(2)
    V = np.asarray(cov, float).reshape(2, 2)
    det = float(np.linalg.det(V))
    nu = math.sqrt(max(det, 0.0))
    if nu < 0.5 - 1e-9:
        raise ValueError(f"unphysical covariance: symplectic eigenvalue {nu:.6f} < 1/2")
    n_th = max(nu - 0.5, 0.0)
    w, U = np.linalg.eigh(V / nu)
    r = 0.5 * math.log(max(w[1], 1.0))
    theta = 2.0 * math.atan2(U[1, 0], U[0, 0])
    alpha = complex(m[0], m[1]) / math.sqrt(2.0)
    n_est = abs(alpha) ** 2 + math.sinh(r) ** 2 * (2 * n_th + 1) + n_th
    D = int(cutoff) + (int(margin) if margin is not None else int(20 + 6 * n_est + 10 * math.sqrt(n_est + 1)))
    a = _destroy(D)
    ad = a.conj().T
    k = np.arange(D)
    rho = np.diag(n_th**k / (1.0 + n_th) ** (k + 1)).astype(complex) if n_th > 0 else np.diag((k == 0).astype(float)).astype(complex)
    if r > 0:
        xi = r * np.exp(1j * theta)
        S = expm(0.5 * (np.conj(xi) * a @ a - xi * ad @ ad))
        rho = S @ rho @ S.conj().T
    if abs(alpha) > 0:
        Dp = expm(alpha * ad - np.conj(alpha) * a)
        rho = Dp @ rho @ Dp.conj().T
    rho_c = rho[: int(cutoff), : int(cutoff)]
    rho_c = 0.5 * (rho_c + rho_c.conj().T)
    return rho_c, float(1.0 - np.trace(rho_c).real)


def _loss_kraus(eta: float, d: int) -> list:
    from scipy.special import comb
    ops = []
    for k in range(d):
        E = np.zeros((d, d), complex)
        for n in range(k, d):
            E[n - k, n] = math.sqrt(comb(n, k) * eta ** (n - k) * (1 - eta) ** k)
        ops.append(E)
    return ops


def _hermite_functions(x: np.ndarray, d: int) -> np.ndarray:
    """psi_n(x) for n < d with vacuum variance 1/2 (psi_0 = pi^{-1/4} exp(-x^2 / 2)), by the stable recursion."""
    x = np.asarray(x, float)
    out = np.zeros((d, x.size))
    out[0] = np.pi ** -0.25 * np.exp(-0.5 * x**2)
    if d > 1:
        out[1] = math.sqrt(2.0) * x * out[0]
    for n in range(2, d):
        out[n] = math.sqrt(2.0 / n) * x * out[n - 1] - math.sqrt((n - 1) / n) * out[n - 2]
    return out


# ---------------------------------------------------------------------------------------------- Fock states
def _pure(psi: np.ndarray) -> np.ndarray:
    psi = np.asarray(psi, complex)
    return np.outer(psi, psi.conj())


def fock_number(n: int, cutoff: int, order=0) -> HarmonicState:
    """The Fock state |n> of one mode."""
    psi = np.zeros(int(cutoff), complex)
    psi[int(n)] = 1.0
    return HarmonicState((order,), "fock", rho=_pure(psi), cutoff=int(cutoff))


def fock_coherent(alpha: complex, cutoff: int, order=0) -> HarmonicState:
    """|alpha> truncated at ``cutoff`` (the truncation must leave the norm within 1e-6)."""
    k = np.arange(int(cutoff))
    log_c = k * np.log(abs(alpha) + 1e-300) - 0.5 * np.array([math.lgamma(i + 1) for i in k])
    psi = np.exp(log_c - 0.5 * abs(alpha) ** 2) * np.exp(1j * k * np.angle(alpha))
    return HarmonicState((order,), "fock", rho=_pure(psi), cutoff=int(cutoff))


def fock_thermal(nbar: float, cutoff: int, order=0) -> HarmonicState:
    k = np.arange(int(cutoff))
    p = nbar**k / (1 + nbar) ** (k + 1)
    return HarmonicState((order,), "fock", rho=np.diag(p).astype(complex), cutoff=int(cutoff))


def fock_squeezed_vacuum(r: float, cutoff: int, theta: float = 0.0, order=0) -> HarmonicState:
    """S(xi)|0> with xi = r e^{i theta}, S(xi) = exp((xi* a^2 - xi a^dag 2)/2): amplitudes
    (-e^{i theta} tanh r)^m sqrt((2m)!) / (2^m m!) / sqrt(cosh r) on |2m>, so <a^2> = -e^{i theta} sinh r cosh r."""
    psi = np.zeros(int(cutoff), complex)
    for m in range(int(cutoff) // 2 + 1):
        if 2 * m < int(cutoff):
            psi[2 * m] = (-np.exp(1j * theta) * np.tanh(r)) ** m * math.sqrt(math.factorial(2 * m)) / (2**m * math.factorial(m)) / math.sqrt(math.cosh(r))
    return HarmonicState((order,), "fock", rho=_pure(psi), cutoff=int(cutoff))


def fock_two_mode_squeezed_vacuum(r: float, cutoff: int, theta: float = 0.0, orders=(0, 1)) -> HarmonicState:
    """sum_n (-e^{i theta} tanh r)^n / cosh r |n, n>: log-negativity 2r, g2 between the modes 2 + 1/sinh^2 r."""
    d = int(cutoff)
    psi = np.zeros(d * d, complex)
    for n in range(d):
        psi[n * d + n] = (-np.exp(1j * theta) * np.tanh(r)) ** n / math.cosh(r)
    return HarmonicState(tuple(orders), "fock", rho=_pure(psi), cutoff=d)
