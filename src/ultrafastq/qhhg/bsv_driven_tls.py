# SPDX-License-Identifier: MIT
"""Bright-squeezed-vacuum-driven two-level emitter in the squeezed picture (de-la-Peña, Appel, Ciappina, Neufeld &
Rubio, arXiv:2609.20559, 2026): the fully quantized driver, its back-action, the Wigner negativity of the driving mode
and the harmonic correlation spectra.

Model.  H = H_TLS + H_driv + H_cont with the driving mode initially in the BSV |ξ⟩ = S(ξ)|0⟩.  In the squeezed picture
|Ψ^(s)⟩ = S†(ξ)|Ψ⟩ the initial state is the vacuum and, in the joint limit Δω → 0 (coupling λ → 0) and |ξ| → ∞ at fixed
bright-squeezed Rabi frequency Ω_R = κ e^{|ξ|}, the driving Hamiltonian becomes (paper Eq. 5)

    H_driv^(s)(t) = (Ω_R/2) σ_x [ (a − e^{iφ} a†) e^{−iω_L t} + (a† − e^{−iφ} a) e^{iω_L t} ]
                  = √2 Ω_R sin(ω_L t − φ/2) σ_x p̂_{φ/2},      p̂_θ = i (e^{iθ} a† − e^{−iθ} a) / √2 .

The rotated quadrature p̂_{φ/2} commutes with the Hamiltonian at all times, so the exact dynamics decomposes over its
eigenvalue p: the emitter sees the classical field E_p(t) = √2 Ω_R p sin(ω_L t − φ/2) with p distributed as the vacuum
marginal |⟨p|0⟩|² = e^{−p²}/√π.  Three consequences implemented here:
  * the reduced emitter dynamics (and hence the emission driven by it) is EXACTLY the semiclassical ensemble over that
    Gaussian quadrature — the equivalence the paper checks numerically in its Fig. S3 and Appendix E;
  * the driver's reduced state is not diagonal in p: ρ^(s)(p, p′) = φ₀(p) φ₀(p′) ⟨ψ_{p′}(t)|ψ_p(t)⟩, and the emitter
    overlaps carry the back-action that makes its Wigner function negative on attosecond time scales;
  * the negativity volume is invariant under the symplectic squeezing map back to the laboratory frame (paper Eq. F4).

The harmonic continuum enters at leading order in λ: each quadrature branch emits coherent amplitudes proportional to
the Fourier transform of its dipole, and the BSV statistics are the ensemble over branches (the coherences between
branches are traced out with the driver).  The full multimode Fock propagation of the paper is not reproduced; the
spectra here are the λ → 0 ensemble limit, which is what the library's other BSV routes also use.

Convention: ``gap`` is the level separation (the paper writes H_TLS = (1 − σ_z)Δ and calls Δ/ω_L = 1 resonant, which
is gap/ω_L = 1 here)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import eval_hermite, gammaln

# --------------------------------------------------------------------------------------------- Rabi frequencies


def bsv_rabi_frequency(kappa: float, *, xi: Optional[float] = None, alpha: Optional[complex] = None,
                       n: Optional[int] = None) -> dict:
    """Ω_R = 2κ √⟨a†a⟩ for a coherent (2κ|α|), Fock (2κ√n) or bright-squeezed-vacuum driver (2κ sinh|ξ| → κ e^{|ξ|})
    (paper Eqs. B4–B6); the same laser power gives the same Ω_R for all three."""
    kappa = float(kappa)
    if xi is not None:
        r = abs(float(xi))
        return {"rabi": 2 * kappa * np.sinh(r), "rabi_infinite_photon_limit": kappa * np.exp(r), "mean_photons": np.sinh(r) ** 2, "driver": "bsv"}
    if alpha is not None:
        return {"rabi": 2 * kappa * abs(complex(alpha)), "mean_photons": abs(complex(alpha)) ** 2, "driver": "coherent"}
    if n is not None:
        return {"rabi": 2 * kappa * np.sqrt(int(n)), "mean_photons": float(n), "driver": "fock"}
    raise ValueError("give xi, alpha or n")


def field_variance_rabi(rabi: float, omega_L: float, t: np.ndarray, phi: float = 0.0) -> np.ndarray:
    """The time-dependent Rabi amplitude Ω(t) = μ √⟨E_L²(t)⟩ = Ω_R |sin(ω_L t − φ/2)| of the BSV driver (paper Fig. 7):
    its zeros are the instants of minimal field variance where the Wigner negativity of the driver peaks."""
    return float(rabi) * np.abs(np.sin(float(omega_L) * np.asarray(t, float) - float(phi) / 2))


# --------------------------------------------------------------------------------------------- the engine


def _tls_propagate(gap: float, fields: np.ndarray, dt: float) -> tuple:
    """Exact stepwise propagation of |ψ⟩ under H = gap (1 − σ_z)/2 + E(t) σ_x, vectorized over branches
    (``fields`` of shape (branches, n_t), E piecewise constant on the midpoints); returns (states (branches, n_t, 2),
    excited population (branches, n_t), dipole ⟨σ_x⟩ (branches, n_t))."""
    fields = np.atleast_2d(np.asarray(fields, float))
    B, n_t = fields.shape
    psi = np.zeros((B, n_t, 2), dtype=complex)
    psi[:, 0, 0] = 1.0
    hz = float(gap) / 2.0
    ph = np.exp(-1j * hz * dt)
    for k in range(1, n_t):
        e = 0.5 * (fields[:, k - 1] + fields[:, k])
        w = np.hypot(hz, e)
        c = np.cos(w * dt)
        s_ = np.where(w > 0, np.sin(w * dt) / np.where(w > 0, w, 1.0), dt)
        a, b = psi[:, k - 1, 0], psi[:, k - 1, 1]
        na = e * b - hz * a           # (n·σ)(a, b) with n·σ = e σ_x − hz σ_z
        nb = e * a + hz * b
        psi[:, k, 0] = ph * (c * a - 1j * s_ * na)
        psi[:, k, 1] = ph * (c * b - 1j * s_ * nb)
    pe = np.abs(psi[..., 1]) ** 2
    dipole = 2.0 * np.real(np.conj(psi[..., 0]) * psi[..., 1])
    return psi, pe, dipole


@dataclass
class BSVDrivenTLS:
    """A two-level emitter (gap) driven by bright squeezed vacuum of bright-squeezed Rabi frequency ``rabi`` at ω_L
    with squeezing phase ``phi``, in the squeezed picture's infinite-photon limit.  ``cycles`` sets the time span;
    ``envelope`` = "flat" (paper's Figs. 5–7) or "sin2" (a pulse over the span)."""
    gap: float
    omega_L: float = 1.0
    rabi: float = 2.0
    phi: float = 0.0
    cycles: float = 3.0
    steps_per_cycle: int = 400
    envelope: str = "flat"
    _cache: dict = field(default_factory=dict, repr=False)

    # ---- time grid and classical branch fields
    @property
    def t(self) -> np.ndarray:
        n = int(self.cycles * self.steps_per_cycle) + 1
        return np.linspace(0.0, 2 * np.pi * self.cycles / self.omega_L, n)

    def _envelope(self, t: np.ndarray) -> np.ndarray:
        if self.envelope == "flat":
            return np.ones_like(t)
        T = t[-1]
        return np.sin(np.pi * t / T) ** 2

    def branch_field(self, p: float, t: Optional[np.ndarray] = None) -> np.ndarray:
        """E_p(t) = √2 Ω_R p sin(ω_L t − φ/2): the classical field seen by the emitter on the quadrature branch p."""
        t = self.t if t is None else t
        return np.sqrt(2.0) * self.rabi * float(p) * np.sin(self.omega_L * t - self.phi / 2) * self._envelope(t)

    def coherent_field(self, t: Optional[np.ndarray] = None) -> np.ndarray:
        """The strong coherent driver of the same Rabi frequency, Ω_R cos(ω_L t − φ) (paper Eq. D2)."""
        t = self.t if t is None else t
        return self.rabi * np.cos(self.omega_L * t - self.phi) * self._envelope(t)

    # ---- exact solution by the conserved quadrature
    def quadrature_nodes(self, n_nodes: int = 48) -> tuple:
        """Gauss–Hermite nodes and weights for p ~ |⟨p|0⟩|² = e^{−p²}/√π (weights sum to one)."""
        x, w = hermgauss(int(n_nodes))
        return x, w / np.sqrt(np.pi)

    def quadrature_ensemble(self, n_nodes: int = 48) -> dict:
        key = ("qe", n_nodes)
        if key not in self._cache:
            t = self.t
            dt = t[1] - t[0]
            p_nodes, w = self.quadrature_nodes(n_nodes)
            fields = np.array([self.branch_field(p, t) for p in p_nodes])
            states, pes, dips = _tls_propagate(self.gap, fields, dt)
            self._cache[key] = {"t": t, "p": p_nodes, "weights": w, "states": states, "pe_branches": pes, "dipole_branches": dips}
        return self._cache[key]

    def excited_population(self, n_nodes: int = 48) -> np.ndarray:
        """p_e(t) of the emitter: exactly the Gaussian-quadrature average of the classical branches (Appendix E)."""
        qe = self.quadrature_ensemble(n_nodes)
        return qe["weights"] @ qe["pe_branches"]

    def coherent_excited_population(self) -> np.ndarray:
        t = self.t
        return _tls_propagate(self.gap, self.coherent_field(t), t[1] - t[0])[1][0]

    # ---- independent route: truncated squeezed-Fock propagation of emitter ⊗ driver
    def fock_propagation(self, n_max: int = 40, times: Optional[np.ndarray] = None) -> dict:
        """Propagate |g, 0⟩ under H_TLS + √2 Ω_R sin(ω_L t − φ/2) σ_x ⊗ p̂_{φ/2} in the truncated squeezed-Fock space
        (the paper's route); returns p_e(t) and the reduced driver density matrices at ``times``."""
        from scipy.linalg import expm
        t = self.t
        dt = t[1] - t[0]
        N = int(n_max) + 1
        a = np.diag(np.sqrt(np.arange(1, N)), 1).astype(complex)
        th = self.phi / 2
        p_op = 1j * (np.exp(1j * th) * a.conj().T - np.exp(-1j * th) * a) / np.sqrt(2.0)
        sx = np.array([[0, 1], [1, 0]], complex)
        sz = np.array([[1, 0], [0, -1]], complex)
        H0 = np.kron(self.gap * (np.eye(2) - sz) / 2, np.eye(N))
        V = np.kron(sx, p_op)
        psi = np.zeros(2 * N, complex)
        psi[0] = 1.0
        want = set(np.searchsorted(t, np.asarray(times, float)).tolist()) if times is not None else set()
        pe = np.zeros(t.size)
        rhos = {}
        env = self._envelope(t)
        for k in range(t.size):
            if k > 0:
                tm = 0.5 * (t[k - 1] + t[k])
                em = 0.5 * (env[k - 1] + env[k])
                E = np.sqrt(2.0) * self.rabi * np.sin(self.omega_L * tm - th) * em
                psi = expm(-1j * (H0 + E * V) * dt) @ psi
            M = psi.reshape(2, N)
            pe[k] = float(np.sum(np.abs(M[1]) ** 2))
            if k in want:
                rhos[float(t[k])] = M.T @ M.conj()        # Tr_TLS |Ψ⟩⟨Ψ| in the squeezed-Fock basis
        return {"t": t, "pe": pe, "rho_driver": rhos, "n_max": n_max, "leakage": float(np.sum(np.abs(psi.reshape(2, N)[:, -1]) ** 2))}

    # ---- the driver's Wigner function
    def driver_density_p(self, time: float, p_grid: np.ndarray) -> np.ndarray:
        """ρ^(s)(p, p′; t) = φ₀(p) φ₀(p′) ⟨ψ_{p′}(t)|ψ_p(t)⟩ in the conserved-quadrature representation."""
        t = self.t
        k = int(np.argmin(np.abs(t - time)))
        dt = t[1] - t[0]
        fields = np.array([self.branch_field(p, t[: k + 1]) for p in p_grid])
        states = _tls_propagate(self.gap, fields, dt)[0][:, -1, :]
        F = states.conj() @ states.T                    # F[i, j] = ⟨ψ_{p_i}|ψ_{p_j}⟩
        phi0 = np.exp(-p_grid ** 2 / 2) / np.pi ** 0.25
        return np.outer(phi0, phi0) * F.T               # rho[p, p'] = φ0(p) φ0(p') ⟨ψ_{p'}|ψ_p⟩

    def q_window(self, time: float) -> float:
        """Half-width of the q window holding the back-action displacements: 4 + the maximal σ_x-conditioned
        displacement √2 Ω_R ∫₀ᵗ |sin| ≈ √2 Ω_R (2/π) t (an upper bound: the dipole never saturates)."""
        return 4.0 + np.sqrt(2.0) * self.rabi * (2.0 / np.pi) * float(time) * 1.05

    def driver_wigner(self, time: float, *, p_half_width: float = 6.0, n_p: int = 601, q_half_width: Optional[float] = None,
                      n_q: Optional[int] = None) -> dict:
        """W^(s)(q, p; t) from the momentum-representation density matrix (the p-marginal is exactly the vacuum, so the
        p window is fixed; the q window must hold the back-action displacements, which grow with Ω_R and the number of
        cycles); also the negativity volume V₋ = −∫_{W<0} W (paper Eq. 10)."""
        q_half_width = self.q_window(time) if q_half_width is None else float(q_half_width)
        n_q = int(2 * q_half_width / 0.15) + 1 if n_q is None else int(n_q)
        p_grid = np.linspace(-p_half_width, p_half_width, int(n_p))
        q_grid = np.linspace(-q_half_width, q_half_width, n_q)
        rho = self.driver_density_p(time, p_grid)
        dp = p_grid[1] - p_grid[0]
        dq = q_grid[1] - q_grid[0]
        n = p_grid.size
        W = np.zeros((q_grid.size, n))
        # W(q, p) = (1/π) ∫ ⟨p − k|ρ|p + k⟩ e^{−2 i q k} dk, k restricted to the grid
        for i in range(n):
            m = min(i, n - 1 - i)
            ks = np.arange(-m, m + 1)
            vals = rho[i - ks, i + ks]
            W[:, i] = np.real(np.exp(-2j * np.outer(q_grid, ks * dp)) @ vals) * dp / np.pi
        return {"q": q_grid, "p": p_grid, "W": W, "negativity_volume": float(-np.sum(W[W < 0]) * dp * dq),
                "norm": float(np.sum(W) * dp * dq), "edge_mass": float(np.abs(W[[0, -1], :]).max())}

    def negativity_volume_trace(self, times: np.ndarray, **kw) -> np.ndarray:
        return np.array([self.driver_wigner(float(tt), **kw)["negativity_volume"] for tt in times])

    # ---- emission and correlation spectra at leading order in the continuum coupling
    def harmonic_amplitudes(self, eta: np.ndarray, n_nodes: int = 48) -> dict:
        """Coherent amplitudes β_η(p) ∝ √(ω_η/2) ∫ d_p(t) e^{iω_η t} dt of the continuum modes on each quadrature branch
        (λ = 1 units); the emitter dipole d_p(t) = ⟨σ_x⟩_p(t)."""
        qe = self.quadrature_ensemble(n_nodes)
        t = qe["t"]
        dt = t[1] - t[0]
        w = self.omega_L * np.asarray(eta, float)
        phase = np.exp(1j * np.outer(w, t))
        beta = -1j * np.sqrt(w / 2)[None, :] * (qe["dipole_branches"] @ phase.T) * dt   # (branches, eta)
        return {"eta": np.asarray(eta, float), "beta": beta, "weights": qe["weights"], "p": qe["p"]}

    def emission_spectrum(self, eta: np.ndarray, n_nodes: int = 48) -> dict:
        """dS/dω ∝ ω_η ⟨a†_η a_η⟩ (paper Eq. 6) for the BSV ensemble and for the coherent driver of the same Ω_R."""
        h = self.harmonic_amplitudes(eta, n_nodes)
        n_bsv = h["weights"] @ (np.abs(h["beta"]) ** 2)
        t = self.t
        d_coh = _tls_propagate(self.gap, self.coherent_field(t), t[1] - t[0])[2][0]
        w = self.omega_L * h["eta"]
        beta_coh = -1j * np.sqrt(w / 2) * (np.exp(1j * np.outer(w, t)) @ d_coh) * (t[1] - t[0])
        return {"eta": h["eta"], "S_bsv": w * n_bsv, "S_coherent": w * np.abs(beta_coh) ** 2, "n_bsv": n_bsv, "n_coherent": np.abs(beta_coh) ** 2}

    def correlation_spectrum(self, eta: np.ndarray, order: int = 2, n_nodes: int = 48) -> dict:
        """C^(2)(ω₁, ω₂) = ⟨a†₁a†₂a₁a₂⟩ and C^(3) (paper Eqs. 7–8) as the ensemble of coherent branches, with the
        normalized g^(k) = C^(k) / Π⟨n⟩; the coherent driver gives g^(k) = 1 identically."""
        h = self.harmonic_amplitudes(eta, n_nodes)
        I = np.abs(h["beta"]) ** 2                       # (branches, eta)
        w = h["weights"]
        n1 = w @ I
        if order == 2:
            C = np.einsum("b,bi,bj->ij", w, I, I)
            g = C / np.outer(n1, n1)
        elif order == 3:
            C = np.einsum("b,bi,bj,bk->ijk", w, I, I, I)
            g = C / (n1[:, None, None] * n1[None, :, None] * n1[None, None, :])
        else:
            raise ValueError("order 2 or 3")
        return {"eta": h["eta"], "C": C, "g": g, "mean_photons": n1}


def perturbative_bsv_g2(q: int) -> float:
    """g^(2) of the q-th harmonic in the perturbative BSV limit: intensity ∝ p^{2q} with p Gaussian gives
    ⟨p^{4q}⟩/⟨p^{2q}⟩² = (4q − 1)!! / ((2q − 1)!!)² (3 for the fundamental, 35/3 for the second harmonic)."""
    q = int(q)
    def dfact(m):  # (2m − 1)!!
        return np.exp(gammaln(2 * m + 1) - m * np.log(2) - gammaln(m + 1))
    return float(dfact(2 * q) / dfact(q) ** 2)


def squeezing_frame_map(xi: complex) -> np.ndarray:
    """The symplectic map S(ξ) = R(φ/2) diag(e^{−|ξ|}, e^{|ξ|}) R(−φ/2) taking squeezed-picture phase-space
    coordinates to the laboratory frame, W(x) = W^(s)(S⁻¹ x) (paper Eq. F1); det S = 1 so V₋ is invariant."""
    r, ph = abs(complex(xi)), np.angle(complex(xi))
    R = lambda th: np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])  # noqa: E731
    return R(ph / 2) @ np.diag([np.exp(-r), np.exp(r)]) @ R(-ph / 2)


def wigner_in_lab_frame(W: np.ndarray, q: np.ndarray, p: np.ndarray, xi: complex) -> dict:
    """Map a squeezed-picture Wigner function to the laboratory frame by the symplectic S(ξ) and re-evaluate its
    negativity volume (unchanged up to the interpolation)."""
    from scipy.interpolate import RegularGridInterpolator
    S = squeezing_frame_map(xi)
    Sinv = np.linalg.inv(S)
    f = RegularGridInterpolator((q, p), W, bounds_error=False, fill_value=0.0)   # W[q, p]
    # laboratory grid stretched to cover the antisqueezed direction
    r = abs(complex(xi))
    q_lab = np.linspace(q[0] * np.exp(r), q[-1] * np.exp(r), q.size * 2 + 1)
    p_lab = np.linspace(p[0] * np.exp(r), p[-1] * np.exp(r), p.size * 2 + 1)
    Q, P = np.meshgrid(q_lab, p_lab, indexing="ij")
    X = np.stack([Q.ravel(), P.ravel()], axis=1) @ Sinv.T          # squeezed-picture coordinates S⁻¹ x
    W_lab = f(X).reshape(Q.shape)                                   # W_lab[q, p]
    dq, dp = q_lab[1] - q_lab[0], p_lab[1] - p_lab[0]
    return {"q": q_lab, "p": p_lab, "W": W_lab, "negativity_volume": float(-np.sum(W_lab[W_lab < 0]) * dq * dp)}


def _hermite_function(n: int, x: np.ndarray) -> np.ndarray:
    return eval_hermite(n, x) * np.exp(-x**2 / 2) / np.sqrt(np.sqrt(np.pi) * np.exp(gammaln(n + 1) + n * np.log(2)))


def wigner_from_fock_density(rho: np.ndarray, q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """W(q, p) = (1/π) ∫ ⟨q − y|ρ|q + y⟩ e^{2ipy} dy from a Fock-basis density matrix through Hermite functions
    (paper Eq. 9); the independent route to the driver's Wigner function from ``fock_propagation``."""
    N = rho.shape[0]
    y = np.linspace(-6.0, 6.0, 241)
    dy = y[1] - y[0]
    W = np.zeros((q.size, p.size))                              # rows q, columns p, like BSVDrivenTLS.driver_wigner
    for iq, qq in enumerate(q):
        Hm = np.array([_hermite_function(n, qq - y) for n in range(N)])
        Hp = np.array([_hermite_function(n, qq + y) for n in range(N)])
        rho_y = np.einsum("ny,nm,my->y", Hm, rho, Hp)          # ⟨q−y|ρ|q+y⟩
        W[iq, :] = np.real(np.exp(2j * np.outer(p, y)) @ rho_y) * dy / np.pi
    return W


__all__ = ["BSVDrivenTLS", "bsv_rabi_frequency", "field_variance_rabi", "perturbative_bsv_g2", "squeezing_frame_map",
           "wigner_in_lab_frame", "wigner_from_fock_density"]
