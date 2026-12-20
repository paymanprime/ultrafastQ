# SPDX-License-Identifier: MIT
"""Fermi–Hubbard high-harmonic generation with quantum-driver ensembles.

HHG from a strongly correlated Mott system (Lange, Hansen & Madsen,
PRA 109, 033110 (2024); Lange & Madsen, PRA 111, 013113 (2025)), computed
by exact time propagation of the driven Fermi–Hubbard chain,

``H(t) = −t₀ Σ_{iσ} (e^{i a A(t)} c†_{i+1,σ} c_{i,σ} + h.c.)
        + U Σ_i n_{i↑} n_{i↓}``,

with the Peierls-substituted vector potential A(t) = −∫E dt and periodic
boundary conditions.  With this phase the hopping term is
``Σ_k ε(k − A) n_k``, ε(k) = −2t₀ cos(ka): the sign convention of the
references, where the other solid-state modules of the library carry the
crystal momentum as k + A (electron charge −1).  The two differ by the
sign of the field, E → −E, under which the current of the ring changes
sign and every spectrum is unchanged.  Spinful fermions are encoded by Jordan–Wigner on 2L modes
(sparse matrices); the ground state comes from sparse diagonalization and
the dynamics from short-step Krylov propagation (``expm_multiply``).
The radiated spectrum follows from the current expectation

``J(t) = −i t₀ a Σ_{iσ} (e^{i a A} c†_{i+1,σ} c_{i,σ} − h.c.)``.

Quantum drivers enter, as throughout the library, through the coherent
P(I)-ensemble over field amplitudes.

Analytic anchors: the U = 0 chain is a free tight-binding band whose
current reproduces the Bloch-oscillation harmonic ladder; a Mott chain
(U ≫ bandwidth) below the dielectric-breakdown field is nearly
transparent while above threshold doublon production switches on the
emission — the exact-diagonalization counterpart of the toy
:class:`ultrafastq.media.MottInsulator`.

Default L = 4–6 keeps the Hilbert space (4^L) laptop-fast; L = 8 (the
papers' size, dim 65536) is supported but slower.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import expm
from scipy.sparse.linalg import ArpackNoConvergence, eigsh, expm_multiply

from ..numerics import quadrature


def _jw_operators(n_modes: int) -> list[sp.csr_matrix]:
    """Jordan–Wigner annihilation operators for ``n_modes`` fermion modes."""
    I2 = sp.identity(2, format="csr")
    Z = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    sm = sp.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))  # |0><1|
    ops = []
    for m in range(n_modes):
        factors = [Z] * m + [sm] + [I2] * (n_modes - m - 1)
        op = factors[0]
        for f in factors[1:]:
            op = sp.kron(op, f, format="csr")
        ops.append(op)
    return ops


class HubbardHHG:
    """Driven Fermi–Hubbard chain: exact HHG dynamics.

    Parameters
    ----------
    L : int
        Number of sites (periodic chain).  Hilbert dimension 4^L.
    t0 : float
        Hopping (a.u.); the non-interacting bandwidth is 4 t₀.
    U : float
        On-site interaction (a.u.); U ≫ 4t₀ is the Mott regime.
    lattice_a : float
        Lattice constant (a.u.) entering the Peierls phase.
    """

    def __init__(self, L: int = 4, t0: float = 0.026, U: float = 0.26,
                 lattice_a: float = 7.6, V: float = 0.0):
        if L < 2:
            raise ValueError("need L >= 2")
        self.L = int(L)
        self.t0 = float(t0)
        self.U = float(U)
        self.V = float(V)                      # nearest-neighbour interaction (extended Hubbard)
        self.a = float(lattice_a)
        n_modes = 2 * L  # (site, spin) with spin-major pairing: m = 2 i + s
        c = _jw_operators(n_modes)
        dim = 2**n_modes
        self._dim = dim

        # hopping bond operators per direction (PBC) and density-density
        hop = sp.csr_matrix((dim, dim), dtype=complex)
        for i in range(L):
            j = (i + 1) % L
            for s in (0, 1):
                hop = hop + c[2 * j + s].getH() @ c[2 * i + s]
        self._hop = hop.tocsr()  # forward-hopping sum Σ c†_{i+1} c_i

        dd = sp.csr_matrix((dim, dim), dtype=complex)
        for i in range(L):
            n_up = c[2 * i].getH() @ c[2 * i]
            n_dn = c[2 * i + 1].getH() @ c[2 * i + 1]
            dd = dd + n_up @ n_dn
        self._doublon = dd.tocsr()
        nn = sp.csr_matrix((dim, dim), dtype=complex)
        for i in range(L):
            j = (i + 1) % L
            n_i = c[2 * i].getH() @ c[2 * i] + c[2 * i + 1].getH() @ c[2 * i + 1]
            n_j = c[2 * j].getH() @ c[2 * j] + c[2 * j + 1].getH() @ c[2 * j + 1]
            nn = nn + n_i @ n_j
        self._nn = nn.tocsr()                  # sum_i n_i n_{i+1}, the extended-Hubbard term

        # total number operator for half-filling projection via ground state
        ntot = sp.csr_matrix((dim, dim), dtype=complex)
        for m in range(n_modes):
            ntot = ntot + c[m].getH() @ c[m]
        self._ntot = ntot.tocsr()

    def _hamiltonian(self, A: float) -> sp.csr_matrix:
        phase = np.exp(1j * self.a * A)
        H = -self.t0 * (phase * self._hop + np.conj(phase) * self._hop.getH())
        H = H + self.U * self._doublon
        if self.V != 0.0:
            H = H + self.V * self._nn
        return H.tocsr()

    def _current_op(self, A: float) -> sp.csr_matrix:
        phase = np.exp(1j * self.a * A)
        return (-1j * self.t0 * self.a
                * (phase * self._hop - np.conj(phase) * self._hop.getH())).tocsr()

    def ground_state(self) -> tuple[float, np.ndarray]:
        """Half-filled ground state via penalized sparse diagonalization.

        A quadratic penalty ``λ (N̂ − L)²`` pins the particle number to
        half filling without explicit sector construction (compact and
        exact for large enough λ).
        """
        lam = 10.0 * (abs(self.U) + 4 * self.t0 + 1.0)
        shift = self._ntot - self.L * sp.identity(self._dim, format="csr")
        Hpen = self._hamiltonian(0.0) + lam * (shift @ shift)
        H_use = Hpen.real if self.U >= 0 else Hpen
        # Deterministic start vector + generous iteration budget: with a
        # random ARPACK start the (degenerate) U = 0 ground state converged
        # only intermittently.  Small problems fall back to dense eigh.
        v0 = np.random.default_rng(0).normal(size=self._dim)
        try:
            val, vec = eigsh(H_use, k=1, which="SA", v0=v0,
                             maxiter=50 * self._dim,
                             ncv=int(min(self._dim - 1, 40)))
        except ArpackNoConvergence:
            if self._dim > 8192:
                raise
            w, v = np.linalg.eigh(H_use.toarray())
            val, vec = w[:1], v[:, :1]
        psi = vec[:, 0].astype(complex)
        n_check = float(np.real(psi.conj() @ (self._ntot @ psi)))
        if abs(n_check - self.L) > 1e-6:
            raise RuntimeError(f"half-filling projection failed: N={n_check}")
        return float(val[0]), psi

    def ground_manifold(self, tol: float = 1e-9) -> dict:
        """The degenerate ground states at half filling and the values the current takes among them.

        Dense diagonalization of the penalized Hamiltonian (chains of up to six sites): ``dimension`` is the number
        of states within ``tol`` of the lowest energy, ``current`` the eigenvalues of the field-free current
        operator restricted to them.  A closed shell has one ground state.  On the open shell ``L = 4`` at
        ``U = 0`` there are six, with currents 0 (four times) and ±4 t₀ a: a ground state that mixes them is not
        a current eigenstate, and which one a sparse eigensolver returns depends on its round-off
        (:meth:`ground_state`), so quantities of that state are not reproducible between machines.
        """
        if self._dim > 4096:
            raise ValueError("ground_manifold diagonalizes densely: chains of up to six sites")
        lam = 10.0 * (abs(self.U) + 4 * self.t0 + 1.0)
        shift = self._ntot - self.L * sp.identity(self._dim, format="csr")
        w, v = np.linalg.eigh((self._hamiltonian(0.0) + lam * (shift @ shift)).toarray())
        g = np.flatnonzero(w - w[0] < float(tol))
        J = v[:, g].conj().T @ (self._current_op(0.0) @ v[:, g])
        return {"energy": float(w[0]), "dimension": int(g.size),
                "current": np.linalg.eigvalsh(0.5 * (J + J.conj().T))}

    def spectrum(
        self,
        E0: float,
        omega: float,
        n_cycles: float = 6.0,
        pts_per_cycle: int = 90,
        field_fn=None,
        harmonic_max: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """HHG spectrum from exact time propagation of the driven chain."""
        T = 2 * np.pi / omega
        n_t = int(n_cycles * pts_per_cycle)
        t = np.linspace(0.0, n_cycles * T, n_t)
        dt = t[1] - t[0]
        if field_fn is not None:
            E = np.asarray(field_fn(t), dtype=float)
        else:
            E = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
        A = -cumulative_trapezoid(E, t, initial=0.0)

        _, psi = self.ground_state()
        J = np.zeros(n_t)
        for i in range(n_t):
            J[i] = float(np.real(psi.conj() @ (self._current_op(A[i]) @ psi)))
            if i < n_t - 1:
                Hmid = self._hamiltonian(0.5 * (A[i] + A[i + 1]))
                psi = expm_multiply(-1j * dt * Hmid, psi)

        w = np.hanning(n_t)
        dJ = np.gradient(J, dt)
        spec = np.abs(np.fft.rfft(dJ * w) * dt) ** 2   # dt-normalized (grid-invariant)
        freqs = np.fft.rfftfreq(n_t, dt) * 2 * np.pi / omega
        if harmonic_max is not None:
            keep = freqs <= harmonic_max
            freqs, spec = freqs[keep], spec[keep]
        return freqs, spec

    def doublon_number(self, E0: float, omega: float, n_cycles: float = 6.0,
                       pts_per_cycle: int = 90) -> float:
        """Final doublon count after the pulse — the breakdown observable."""
        T = 2 * np.pi / omega
        n_t = int(n_cycles * pts_per_cycle)
        t = np.linspace(0.0, n_cycles * T, n_t)
        dt = t[1] - t[0]
        E = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
        A = -cumulative_trapezoid(E, t, initial=0.0)
        _, psi = self.ground_state()
        for i in range(n_t - 1):
            Hmid = self._hamiltonian(0.5 * (A[i] + A[i + 1]))
            psi = expm_multiply(-1j * dt * Hmid, psi)
        return float(np.real(psi.conj() @ (self._doublon @ psi)))


@lru_cache(maxsize=4)
def _site_doublon_operators(L: int) -> tuple:
    """The operators n_{i↑} n_{i↓} of the sites i = 0..L−1 of :class:`HubbardHHG`, built as its constructor builds the
    terms of its doublon operator (Jordan–Wigner on 2L modes, m = 2i + s): their sum, in site order, is
    ``HubbardHHG(L, ...)._doublon``."""
    c = _jw_operators(2 * int(L))
    return tuple((c[2 * i].getH() @ c[2 * i]) @ (c[2 * i + 1].getH() @ c[2 * i + 1]) for i in range(int(L)))


def doublon_density(model: HubbardHHG, state: np.ndarray) -> np.ndarray:
    """Site-resolved double occupancy ⟨n_{i↑} n_{i↓}⟩, i = 0..L−1, of a many-body state of ``model``.

    ``state`` is a state vector of dimension 4^L in the model's Jordan–Wigner basis (as :meth:`HubbardHHG.ground_state`
    returns it), or a density matrix of that dimension; the expectations are taken as given (no renormalization). The
    operators are the terms of the model's doublon operator ``U Σ_i n_{i↑} n_{i↓}``, so the sum over the sites is the
    doublon number of the model (the observable of :meth:`HubbardHHG.doublon_number`).  Returns an array of shape (L,).
    """
    psi = np.asarray(state)
    dim = int(model._dim)
    if psi.shape not in ((dim,), (dim, dim)):
        raise ValueError(f"the state must be a vector of dimension {dim} (4^L for L = {model.L}) or a {dim} x {dim} density "
                         f"matrix, not of shape {psi.shape}")
    ops = _site_doublon_operators(model.L)
    if psi.ndim == 1:
        return np.array([float(np.real(psi.conj() @ (op @ psi))) for op in ops])
    return np.array([float(np.real(op.multiply(psi.T).sum())) for op in ops])      # Tr(op rho) = sum_ab op_ab rho_ba


def hubbard_quantum_spectrum(
    driver: str,
    mean_E0: float,
    omega: float,
    model: Optional[HubbardHHG] = None,
    n_modes: int = 1,
    n_intensity_samples: int = 8,
    **spec_kwargs,
) -> dict:
    """Hubbard HHG under a quantum driver (coherent P(I)-ensemble)."""
    from ..semiclassical.sfa import spectrum_cutoff
    from ..states.core import intensity_distribution

    m = model if model is not None else HubbardHHG()
    if driver == "coherent":
        h, s = m.spectrum(mean_E0, omega, **spec_kwargs)
        c = spectrum_cutoff(h, s)
        return {"harmonics": h, "spectrum": s, "classical_spectrum": s,
                "cutoff": c, "classical_cutoff": c, "convention": "current_derivative"}
    I_grid, Pd = intensity_distribution(driver, mean_E0**2, n_modes=n_modes,
                                        n_points=1200, i_max_factor=6.0)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (Pd[1:] + Pd[:-1])
                                           * np.diff(I_grid))])
    cdf /= cdf[-1]
    probs = (np.arange(n_intensity_samples) + 0.5) / n_intensity_samples
    nodes = np.maximum(np.interp(probs, cdf, I_grid), 1e-4 * mean_E0**2)
    spectrum = None
    for I_k in nodes:
        h, s = m.spectrum(np.sqrt(I_k), omega, **spec_kwargs)
        spectrum = s / len(nodes) if spectrum is None else spectrum + s / len(nodes)
    h_cl, s_cl = m.spectrum(mean_E0, omega, **spec_kwargs)
    return {"harmonics": h, "spectrum": spectrum, "classical_spectrum": s_cl,
            "cutoff": spectrum_cutoff(h, spectrum),
            "classical_cutoff": spectrum_cutoff(h_cl, s_cl), "convention": "current_derivative"}


def _drive(E0: float, omega: float, n_cycles: float, pts_per_cycle: int):
    """Sine-squared-envelope vector potential on the propagation grid."""
    T = 2 * np.pi / omega
    n_t = int(n_cycles * pts_per_cycle)
    t = np.linspace(0.0, n_cycles * T, n_t)
    env = np.sin(np.pi * t / (n_cycles * T)) ** 2
    E = E0 * env * np.cos(omega * t)
    A = -cumulative_trapezoid(E, t, initial=0.0)
    return t, A


def nyquist_omega(dt_retained: float) -> float:
    """Highest frequency a correlation retained on a grid of step ``dt`` can represent, ``pi / dt``."""
    return float(np.pi / float(dt_retained))


def admissible_frequencies(corr: dict, omega_grid, margin: float = 0.8) -> dict:
    """Which requested frequencies a retained correlation grid resolves.

    A frequency is admissible when it lies below ``margin`` times the
    Nyquist frequency ``pi/dt`` of the *retained* correlation times (the
    full propagation grid does not count: only the samples kept in ``C``
    enter the Fourier sums).  Above that limit the Fourier sum aliases,
    repeating with period ``2 pi / dt`` and reporting spurious minima; the
    margin keeps the highest requested harmonic away from the edge, where
    the rectangular quadrature of the two-time integral degrades.
    """
    t = np.asarray(corr["t"], float)
    dt = float(t[1] - t[0])
    nyq = nyquist_omega(dt)
    og = np.atleast_1d(np.asarray(omega_grid, float))
    ok = og <= margin * nyq
    return {"dt_retained": dt, "nyquist_omega": nyq, "limit_omega": float(margin * nyq), "margin": float(margin),
            "admissible": ok, "admissible_fraction": float(np.mean(ok)), "max_requested": float(np.max(og))}


def hubbard_current_correlation(model: "HubbardHHG", E0: float, omega: float, n_cycles: float = 4.0,
                                pts_per_cycle: int = 24, stride: int = 2, omega_max: Optional[float] = None,
                                margin: float = 0.8) -> dict:
    """Connected two-time current correlation of the driven chain.

    ``C(t, t') = <J(t) J(t')> - <J(t)><J(t')>`` with Heisenberg operators,
    evaluated exactly: the state is propagated once to give ``<J(t)>``, and
    for every source time ``t'`` the vector ``J(t')|psi(t')>`` is propagated
    forward so that ``<psi(t)|J(t)|phi(t)>`` gives the ordered product.
    Hermiticity ``C(t,t') = C(t',t)*`` fixes the lower triangle.

    Wick's theorem is **not** used and must not be: it is exact for the
    Slater determinants of :mod:`ultrafastq.media.finite_chain` and invalid
    for a correlated chain, which is the whole point of this route (Lange,
    Hansen, Madsen, Phys. Rev. A 109, 033110 (2024)).

    Sampling.  Only the retained times (every ``stride``-th propagation
    step) enter the Fourier sums of :func:`hubbard_quantum_state`, so the
    highest frequency they can represent is the Nyquist frequency
    ``pi / dt_retained`` -- with the defaults ``pts_per_cycle = 24``,
    ``stride = 2`` that is six drive frequencies.  Passing ``omega_max``
    (the largest emitted frequency to be evaluated) sets ``stride = 1``
    and raises ``pts_per_cycle`` so that ``omega_max <= margin * pi /
    dt_retained``; the returned dictionary carries ``dt_retained``,
    ``nyquist_omega`` and ``nyquist_harmonic``.  The matter propagation
    step and the correlation quadrature are refined together, so a result
    is converged when it is stable under :func:`hubbard_convergence`.
    """
    if omega_max is not None:
        stride = 1
        # retained samples per cycle; +1 because the grid includes both endpoints (dt = n_cycles T/(n_t - 1))
        needed = int(np.ceil(2.0 * float(omega_max) / (float(margin) * float(omega)))) + 1
        pts_per_cycle = max(int(pts_per_cycle), needed)
    t, A = _drive(E0, omega, n_cycles, pts_per_cycle)
    _, psi0 = model.ground_state()
    n_t = len(t)
    dt = t[1] - t[0]
    dim = model._dim
    # one-step propagators U_k = exp(-i dt H(A_{k-1/2})): dense for small chains (the exact exponential either way)
    dense = dim <= 512
    Hs = [model._hamiltonian(0.5 * (A[k] + A[k - 1])) for k in range(1, n_t)]
    Us = [np.asarray(expm(-1j * dt * H.toarray())) for H in Hs] if dense else None
    psis = np.empty((n_t, dim), dtype=complex)
    psis[0] = psi0
    for k in range(1, n_t):
        psis[k] = Us[k - 1] @ psis[k - 1] if dense else expm_multiply(-1j * dt * Hs[k - 1], psis[k - 1])
    Js = [model._current_op(a) for a in A]
    J_mean = np.array([complex(psis[k].conj() @ (Js[k] @ psis[k])) for k in range(n_t)])
    idx = list(range(0, n_t, max(int(stride), 1)))
    C = np.zeros((len(idx), len(idx)), dtype=complex)
    for a, j in enumerate(idx):
        phi = Js[j] @ psis[j]
        for b in range(a, len(idx)):
            k = idx[b]
            if b > a:
                for kk in range(idx[b - 1], k):
                    phi = Us[kk] @ phi if dense else expm_multiply(-1j * dt * Hs[kk], phi)
            C[b, a] = complex(psis[k].conj() @ (Js[k] @ phi)) - J_mean[k] * J_mean[j]
    C = C + np.triu(C.conj().T, 1)                       # Hermiticity fixes the upper triangle
    dt_ret = float(t[idx[1]] - t[idx[0]]) if len(idx) > 1 else float(dt)
    nyq = nyquist_omega(dt_ret)
    return {"t": t[idx], "t_full": t, "J_mean": J_mean[idx], "J_mean_full": J_mean, "C": C,
            "hermiticity_residual": float(np.max(np.abs(C - C.conj().T))),
            "max_abs_C": float(np.max(np.abs(C))), "U": model.U, "V": model.V, "L": model.L,
            "dim": int(dim), "n_times": len(idx), "dt_propagation": float(dt), "dt_retained": dt_ret,
            "nyquist_omega": nyq, "nyquist_harmonic": float(nyq / omega), "pts_per_cycle": int(pts_per_cycle),
            "stride": int(stride), "n_cycles": float(n_cycles), "omega_drive": float(omega),
            "frequency_resolution": float(omega / n_cycles),
            "scope": ("exact connected two-time current correlation of the driven chain; no Wick factorization, "
                      f"Hilbert-space dimension {dim} at L = {model.L}, so results are for a finite ring "
                      f"and do not extrapolate to the thermodynamic limit; frequencies are resolved up to "
                      f"{margin:.1f} x the Nyquist frequency {nyq / omega:.1f} omega of the retained grid")}


def _check_frequencies(corr: dict, omega_grid, margin: float, allow_aliased: bool, where: str) -> dict:
    adm = admissible_frequencies(corr, omega_grid, margin)
    if not allow_aliased and not np.all(adm["admissible"]):
        w_drive = corr.get("omega_drive")
        raise ValueError(
            f"{where}: {int(np.count_nonzero(~adm['admissible']))} of {len(adm['admissible'])} requested frequencies "
            f"exceed {margin:.2f} x the Nyquist frequency of the retained correlation grid (limit {adm['limit_omega']:.4g} a.u."
            + (f" = {adm['limit_omega'] / w_drive:.1f} drive frequencies" if w_drive else "")
            + f"; largest requested {adm['max_requested']:.4g} a.u.). Frequencies above the limit alias with period "
            "2 pi/dt. Recompute the correlation with hubbard_current_correlation(..., omega_max=<largest frequency>), "
            "or pass allow_aliased=True for diagnostics.")
    return adm


def hubbard_quantum_state(model: "HubbardHHG", E0: float, omega: float, omega_grid, coupling: float = 1e-3,
                          corr: Optional[dict] = None, margin: float = 0.8, allow_aliased: bool = False, **kw) -> dict:
    """Gaussian photonic state of each emitted mode, from the connected
    current correlation of the correlated chain.

    With ``J~(w) = int dt e^{i w t} J(t)`` the displacement is
    ``alpha = -i g J~_mean(w)`` and the connected moments are
    ``n = g^2 int int C(t,t') e^{-i w (t - t')}`` and
    ``m = -g^2 int int C_T(t,t') e^{+i w (t + t')}`` with ``C_T`` the
    time-ordered correlator (the Dyson series orders the two emission
    times; ``(-i)^2 = -1`` from ``delta a = -i g int delta J e^{i w t}``), which go to the shared
    builder :func:`ultrafastq.qed.gaussian_state_from_moments`, so this
    route and the Slater-determinant route of the finite chains share one
    covariance convention.  The double integrals use trapezoid weights, like
    the displacement integral and the connected-kernel route of
    :mod:`ultrafastq.gaussian_multimode`, because the connected correlation
    does not vanish at the ends of the pulse.

    Frequencies above ``margin`` times the Nyquist frequency of the retained
    correlation grid are rejected (``ValueError``) because the Fourier sums
    alias there; ``allow_aliased=True`` returns them anyway, marked in
    ``admissible``, for diagnostics.  When ``corr`` is not supplied the
    correlation is computed with ``omega_max = max(omega_grid)`` so that the
    grid resolves every requested frequency.
    """
    from ..qed import gaussian_state_from_moments
    og = np.atleast_1d(np.asarray(omega_grid, float))
    if corr is None:
        kw = dict(kw)
        kw.setdefault("omega_max", float(np.max(og)))
        kw.setdefault("margin", margin)
        c = hubbard_current_correlation(model, E0, omega, **kw)
    else:
        c = corr
    adm = _check_frequencies(c, og, margin, allow_aliased, "hubbard_quantum_state")
    t, C, Jm = np.asarray(c["t"]), np.asarray(c["C"]), np.asarray(c["J_mean"])
    # C[k, j] for k >= j is the ordered product ⟨J(t_k)J(t_j)⟩_c; the pair moment of the emitted mode is the double
    # integral of the *time-ordered* correlator with the factor (−i)² of δa = −i g ∫ δJ e^{iωt}
    CT = np.tril(C, -1)
    CT = CT + CT.T + np.diag(np.diag(C))
    # trapezoid weights, the same quadrature as the displacement integral and as the kernel route of
    # gaussian_multimode: a connected current correlation does not vanish at the ends of the pulse, so the boundary
    # rows and columns of the double integral carry half weight (the rectangular sum leaves an O(dt) bias that the
    # exact emitter-mode oracle of the identity registry resolves)
    wq = quadrature.weights(t)                    # numerics.quadrature: the shared trapezoid rule
    states, n_arr, m_arr, a_arr = [], [], [], []
    for w in og:
        e = np.exp(1j * w * t) * wq
        alpha = -1j * coupling * complex(np.trapezoid(Jm * np.exp(1j * w * t), t))
        n = coupling**2 * complex(e.conj() @ C @ e)
        m = -coupling**2 * complex(e @ CT @ e)
        st = gaussian_state_from_moments(alpha, float(np.real(n)), m)
        states.append(st)
        n_arr.append(st["n"])
        m_arr.append(abs(st["m"]))
        a_arr.append(alpha)
    return {"omega": og, "states": states, "n": np.array(n_arr), "abs_m": np.array(m_arr),
            "alpha": np.array(a_arr), "min_variance": np.array([s["min_variance"] for s in states]),
            "max_variance": np.array([s["max_variance"] for s in states]),
            "squeezing_db": np.array([s["squeezing_db"] for s in states]),
            "added_noise": np.array([s["added_noise"] for s in states]),
            "any_squeezed": bool(any(s["squeezed"] for s in states)),
            "admissible": adm["admissible"], "nyquist_omega": adm["nyquist_omega"], "limit_omega": adm["limit_omega"],
            "nyquist_harmonic": float(adm["nyquist_omega"] / omega), "dt_retained": adm["dt_retained"],
            "frequency_resolution": float(c.get("frequency_resolution", omega / c.get("n_cycles", 1.0))),
            "correlation": c, "coupling": float(coupling),
            "scope": ("second-order Gaussian photonic state from the exact connected current correlation; linearized "
                      "emission, one mode per listed frequency, finite ring; frequencies resolved up to "
                      f"{margin:.1f} x Nyquist = {adm['limit_omega'] / omega:.1f} drive frequencies")}


def hubbard_convergence(model: "HubbardHHG", E0: float, omega: float, omega_grid, coupling: float = 1e-3,
                        n_cycles: float = 3.0, pts_per_cycle: Optional[int] = None, factor: float = 1.5,
                        tol: float = 0.02, max_refinements: int = 3, margin: float = 0.8) -> dict:
    """Refine the propagation and correlation grid until the minimum
    variance and its frequency are stable.

    Starting from the grid that resolves ``max(omega_grid)`` (or from
    ``pts_per_cycle``), the number of samples per cycle is multiplied by
    ``factor`` until the minimum of ``V_min(omega)`` changes by less than
    ``tol`` (relative) and its frequency by less than the frequency
    resolution ``omega / n_cycles``, or ``max_refinements`` is reached.  The
    matter propagation step is refined together with the correlation
    quadrature.  Returns the finest result with a ``convergence`` report
    (``history`` of ``(pts_per_cycle, V_min, omega_min)``, ``converged``,
    ``last_change``, ``frequency_shift``).
    """
    og = np.atleast_1d(np.asarray(omega_grid, float))
    if pts_per_cycle is None:
        pts_per_cycle = int(np.ceil(2.0 * float(np.max(og)) / (float(margin) * float(omega)))) + 1
    history, prev, result = [], None, None
    pts = int(pts_per_cycle)
    for _ in range(max_refinements + 1):
        corr = hubbard_current_correlation(model, E0, omega, n_cycles=n_cycles, pts_per_cycle=pts, stride=1, margin=margin)
        st = hubbard_quantum_state(model, E0, omega, og, coupling=coupling, corr=corr, margin=margin)
        i = int(np.argmin(st["min_variance"]))
        cur = (pts, float(st["min_variance"][i]), float(og[i]))
        history.append(cur)
        result = st
        if prev is not None:
            dv = abs(cur[1] - prev[1]) / max(abs(prev[1]), 1e-12)
            dw = abs(cur[2] - prev[2])
            if dv < tol and dw <= float(omega / n_cycles) + 1e-12:
                result["convergence"] = {"history": history, "converged": True, "last_change": float(dv),
                                         "frequency_shift": float(dw), "tol": float(tol)}
                return result
        prev = cur
        pts = int(np.ceil(pts * factor))
    dv = abs(history[-1][1] - history[-2][1]) / max(abs(history[-2][1]), 1e-12) if len(history) > 1 else None
    dw = abs(history[-1][2] - history[-2][2]) if len(history) > 1 else None
    result["convergence"] = {"history": history, "converged": False, "last_change": dv, "frequency_shift": dw, "tol": float(tol)}
    return result


def hubbard_squeezing_peak(model: "HubbardHHG", E0: float, omega: float, omega_grid, **kw) -> dict:
    """Frequency of maximum squeezing and its grid resolution."""
    out = hubbard_quantum_state(model, E0, omega, omega_grid, **kw)
    i = int(np.argmin(out["min_variance"]))
    og = out["omega"]
    res = float(np.min(np.diff(og))) if len(og) > 1 else float("nan")
    return {"omega_peak": float(og[i]), "min_variance": float(out["min_variance"][i]),
            "squeezing_db": float(out["squeezing_db"][i]), "grid_resolution": res,
            "squeezed": bool(out["min_variance"][i] < 0.5 - 1e-12), "state": out}


def closed_shell(L: int) -> bool:
    """Whether a half-filled ring of ``L`` sites has a non-degenerate
    free-fermion ground state.

    At ``U = 0`` the Peierls Hamiltonian is diagonal in the momentum
    occupations, so an occupation eigenstate has *no* current fluctuation
    and the emitted light is exactly coherent.  That holds only for a
    closed shell: on an open shell the degenerate ground manifold is not an
    occupation eigenstate and the connected correlation does not vanish.
    For a half-filled spinful ring the shell closes when ``L`` is even and
    ``L/2`` is odd (L = 2, 6, 10, ...).
    """
    L = int(L)
    return bool(L % 2 == 0 and (L // 2) % 2 == 1)


def exciton_energy(model: "HubbardHHG", n_states: int = 30) -> dict:
    """Energy of the optically brightest excitation above the ground state.

    The states are those of the half-filled sector (the number penalty of
    :meth:`HubbardHHG.ground_state` pins the filling); the bright one is
    the eigenstate with the largest dipole weight ``|<n|J|0>|^2``.  In the
    Mott regime with a nearest-neighbour interaction this is the
    doublon--holon (Mott) exciton, which the interaction binds below the
    upper Hubbard band (Lange, Hansen, Madsen, Phys. Rev. Lett. 135,
    043603 (2025))."""
    lam = 10.0 * (abs(model.U) + abs(model.V) + 4 * model.t0 + 1.0)
    shift = model._ntot - model.L * sp.identity(model._dim, format="csr")
    Hpen = (model._hamiltonian(0.0) + lam * (shift @ shift)).real
    k = int(min(n_states, model._dim - 2))
    if model._dim <= 512:
        w, v = np.linalg.eigh(Hpen.toarray())
        w, v = w[:k], v[:, :k]
    else:
        w, v = eigsh(Hpen, k=k, which="SA", v0=np.random.default_rng(0).normal(size=model._dim),
                     maxiter=50 * model._dim, ncv=int(min(model._dim - 1, 4 * k)))
        order = np.argsort(w)
        w, v = w[order], v[:, order]
    J = model._current_op(0.0)
    psi0 = v[:, 0].astype(complex)
    weights = np.array([abs(complex(v[:, i].conj() @ (J @ psi0))) ** 2 for i in range(k)])
    weights[0] = 0.0
    i = int(np.argmax(weights))
    return {"exciton_energy": float(w[i] - w[0]), "dipole_weight": float(weights[i]), "index": i,
            "energies": w - w[0], "weights": weights, "U": model.U, "V": model.V, "L": model.L,
            "upper_hubbard_estimate": float(model.U), "binding": float(model.U - (w[i] - w[0])),
            "scope": ("brightest optically allowed excitation of the half-filled sector on a finite ring; "
                      f"{k} lowest states retained")}


def _floquet_propagator(model: "HubbardHHG", E0: float, omega: float, n_steps: int, n_particles: Optional[int]):
    """The one-period propagator U(T) of the monochromatically driven chain, A(t) = −(E₀/ω) sin ωt, as an ordered
    product of dense step exponentials, in the whole Fock space or in the sector of ``n_particles`` electrons (the
    Hamiltonian conserves the particle number); returns U and the indices of the basis states it acts on."""
    T = 2.0 * np.pi / float(omega)
    t = np.linspace(0.0, T, int(n_steps) + 1)
    dt = t[1] - t[0]
    A = -(float(E0) / float(omega)) * np.sin(float(omega) * t)      # monochromatic drive, A = -E/omega sin(wt)
    if n_particles is None:
        keep = np.arange(model._dim)
    else:
        keep = np.nonzero(np.rint(np.real(model._ntot.diagonal())).astype(int) == int(n_particles))[0]
        if keep.size == 0:
            raise ValueError(f"no state of {n_particles} electrons on {model.L} sites")
    U = np.eye(keep.size, dtype=complex)
    for k in range(int(n_steps)):
        H = model._hamiltonian(0.5 * (A[k] + A[k + 1]))[keep][:, keep].toarray()
        U = expm(-1j * dt * H) @ U
    return U, keep, T


def floquet_quasienergies(model: "HubbardHHG", E0: float, omega: float, n_steps: int = 120,
                          n_particles: Optional[int] = None) -> dict:
    """Quasi-energies of the monochromatically driven chain.

    The one-period propagator ``U(T)`` is built as an ordered product of
    dense step exponentials and diagonalized; its eigenvalues
    ``e^{-i ε T}`` give the quasi-energies modulo ``ω``.  At zero field
    ``U(T) = e^{-iH₀T}``, so the quasi-energies reduce to the static
    eigenvalues folded into the first Floquet zone — the closed-form
    limit this routine is anchored against.

    ``n_particles`` restricts the propagator to the sector of that many
    electrons (the Hamiltonian conserves the particle number; ``model.L``
    is half filling); the default is the whole Fock space, all particle
    numbers together."""
    U, keep, T = _floquet_propagator(model, E0, omega, n_steps, n_particles)
    lam = np.linalg.eigvals(U)
    eps = -np.angle(lam) / T                                        # folded into (-omega/2, omega/2]
    return {"quasienergies": np.sort(eps), "eigenvalues": lam, "period": float(T),
            "unitarity_residual": float(np.max(np.abs(U.conj().T @ U - np.eye(keep.size)))),
            "zone": float(omega), "E0": float(E0), "omega": float(omega), "n_particles": n_particles, "dimension": int(keep.size),
            "scope": ("Floquet quasi-energies of the monochromatically driven ring from the ordered one-period "
                      "propagator; folded into the first zone, so differences are defined modulo the drive frequency")}


def noninteger_offsets(model: "HubbardHHG", E0: float, omega: float, n_keep: int = 6, min_population: float = 1e-3,
                       n_steps: int = 120) -> dict:
    """Emission offsets predicted by the Floquet ladder of the driven ground state.

    A single populated Floquet state emits only at integer multiples of
    the drive.  With several populated, the current of the state
    ``Σ_α c_α e^{-i ε_α t} |u_α(t)⟩`` has cross terms at
    ``(ε_α − ε_β)/ω`` away from the integers, with amplitudes
    proportional to ``|c_α c_β|``: the origin of the non-integer lines
    seen in correlated systems (Lange, Hansen, Madsen, Phys. Rev. A 109,
    063103 (2024)).

    The Floquet states are those of the half-filled sector, the sector
    of the ground state (the drive conserves the particle number).  Their
    populations ``p_α = |⟨u_α(0)|ψ₀⟩|²`` are the overlaps with the
    half-filled ground state at the start of a period, the populations of
    a monochromatic field switched on at a zero of its vector potential;
    states of equal quasi-energy count as one, with their populations
    added.  The ``n_keep`` most populated states with a population of at
    least ``min_population`` are retained, and the offsets are the
    differences of their quasi-energies in units of ω, each with the
    weight ``p_α p_β`` of its pair.

    ``has_noninteger`` is ``True`` when two retained states differ by a
    quasi-energy that lies more than 0.02 ω from every multiple of ω.
    Without a field the ground state is one Floquet state, and at U = 0 on
    a closed shell it stays one under the field (the Peierls Hamiltonian
    conserves the momentum occupations), so both give ``False``."""
    from scipy.linalg import schur
    U, keep, T = _floquet_propagator(model, E0, omega, n_steps, model.L)
    # U is unitary, hence normal: its Schur form is diagonal and the Schur vectors are orthonormal eigenvectors,
    # also inside a degenerate eigenspace
    Tm, Z = schur(U, output="complex")
    eps = -np.angle(np.diag(Tm)) / T
    _, psi = model.ground_state()
    c = Z.conj().T @ psi[keep]
    pop = np.abs(c) ** 2
    # merge the states of equal quasi-energy (modulo omega)
    tol = 1e-7 * float(omega)
    order = np.argsort(eps)
    groups: list = []
    for i in order:
        if groups and abs(eps[i] - groups[-1][0]) < tol:
            groups[-1][1] += pop[i]
        else:
            groups.append([float(eps[i]), float(pop[i])])
    if len(groups) > 1 and abs(groups[-1][0] - groups[0][0] - float(omega)) < tol:      # the two ends of the zone
        groups[0][1] += groups[-1][1]
        groups.pop()
    groups.sort(key=lambda g: -g[1])
    kept = [g for g in groups[: int(n_keep)] if g[1] >= float(min_population)]
    q = np.array([g[0] for g in kept])
    w = np.array([g[1] for g in kept])
    pairs = [(i, j) for i in range(len(kept)) for j in range(i + 1, len(kept))]
    diffs = np.array([abs(q[i] - q[j]) / float(omega) for i, j in pairs])
    weights = np.array([w[i] * w[j] for i, j in pairs])
    frac = np.mod(diffs, 1.0)
    dist = np.minimum(frac, 1.0 - frac) if diffs.size else np.zeros(0)
    by_offset = np.argsort(diffs)
    return {"quasienergies": q, "populations": w, "population_retained": float(w.sum()),
            "offsets": diffs[by_offset], "fractional_offsets": frac[by_offset], "pair_weights": weights[by_offset],
            "has_noninteger": bool(np.any(dist > 0.02)),
            "strongest_noninteger_weight": float(weights[dist > 0.02].max()) if np.any(dist > 0.02) else 0.0,
            "unitarity_residual": float(np.max(np.abs(U.conj().T @ U - np.eye(keep.size)))), "omega": float(omega),
            "n_particles": int(model.L), "dimension": int(keep.size),
            "scope": ("differences of the quasi-energies of the Floquet states of the half-filled sector that the ground "
                      "state populates at the start of a period, in units of the drive frequency, with the products of "
                      "their populations")}


def noninteger_peaks(harmonics: np.ndarray, spectrum: np.ndarray, tol: float = 0.15,
                     rel_height: float = 1e-3) -> dict:
    """Classify spectral peaks as integer or non-integer harmonics."""
    h = np.asarray(harmonics, float)
    s = np.asarray(spectrum, float)
    if s.size < 3:
        raise ValueError("need at least three spectral points")
    interior = np.arange(1, len(s) - 1)
    peak = interior[(s[1:-1] > s[:-2]) & (s[1:-1] > s[2:]) & (s[1:-1] > rel_height * np.max(s))]
    pos = h[peak]
    dist = np.abs(pos - np.round(pos))
    return {"peak_positions": pos, "peak_heights": s[peak], "distance_to_integer": dist,
            "integer_peaks": pos[dist <= tol], "noninteger_peaks": pos[dist > tol],
            "n_noninteger": int(np.sum(dist > tol)),
            "noninteger_weight": float(np.sum(s[peak][dist > tol]) / max(np.sum(s[peak]), 1e-300)),
            "scope": f"local maxima above {rel_height:g} of the peak, classified by distance to the nearest integer with tolerance {tol}"}
