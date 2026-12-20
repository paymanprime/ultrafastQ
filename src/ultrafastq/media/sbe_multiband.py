# SPDX-License-Identifier: MIT
"""Multiband semiconductor Bloch equations and external media.

``SBEMedium`` integrates the density matrix ``ρ_nm(k₀, t)`` of an
N-band tight-binding Hamiltonian ``H(k)`` in the length gauge with the
crystal momentum drifting as ``k(t) = k₀ + A(t)`` (moving frame):

    ∂_t ρ = −i[H_band(k(t)) + E(t) D(k(t)), ρ] − Γ ∘ ρ,

where ``H_band = diag(ε_n)``, ``D_nm = i⟨u_n|∂_k u_m⟩`` is the dipole
matrix in the direction of the field including the diagonal Berry
connections, and ``Γ_nm = 1/T₂`` for ``n ≠ m`` (interband dephasing).  The
current is ``J(t) = Σ_k Tr[ρ v(k(t))]`` with the velocity matrix
``v = ⟨u_n|∂_k H|u_m⟩``; the harmonic spectrum is ``|FFT(J·window)·dt|²``.
Eigenvectors are gauge-fixed by parallel transport along the k grid so
that the numerical derivatives of ``|u⟩`` are smooth.

Built-in models: :func:`rice_mele_chain` (1D two-band; inversion symmetric
for ``m = 0``) and :func:`gapped_graphene` (2D two-band honeycomb with mass
``m``; inversion symmetric for ``m = 0``).  Symmetry anchor: even harmonics
vanish for the inversion-symmetric models and appear when the mass term
breaks inversion.

``ExternalMedium`` wraps tabulated single-shot currents ``J(t; E₀)`` (from
TDDFT codes such as Octopus or SALMON, saved as ``npz`` with arrays
``E0``, ``t``, ``current`` of shape (n_E0, n_t)) and interpolates them in
the field amplitude so that the ensemble loop can use them; the
quantized-field SBE of the existing :class:`SemiconductorMedium` remains
available.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from .targets import Medium


def rice_mele_chain(t1: float = 0.1, t2: float = 0.06, m: float = 0.0, a: float = 5.0) -> Callable:
    """Rice–Mele two-band chain ``H(k) = d·σ`` with
    ``d = (t1 + t2 cos ka, t2 sin ka, m)``; ``m = 0`` is inversion symmetric."""
    def H(k):
        k = np.atleast_1d(k)[..., 0] if np.ndim(k) > 1 else np.asarray(k)
        dx = t1 + t2 * np.cos(k * a)
        dy = t2 * np.sin(k * a)
        dz = m * np.ones_like(dx)
        Hk = np.zeros(dx.shape + (2, 2), complex)
        Hk[..., 0, 0] = dz
        Hk[..., 1, 1] = -dz
        Hk[..., 0, 1] = dx - 1j * dy
        Hk[..., 1, 0] = dx + 1j * dy
        return Hk
    H.dim = 1
    H.a = a
    H.name = f"Rice-Mele (m={m})"
    return H


def gapped_graphene(t: float = 0.1, m: float = 0.0, a: float = 2.7) -> Callable:
    """Honeycomb two-band model ``H = [[m, f], [f*, −m]]``,
    ``f(k) = t Σ_j exp(i k·δ_j)`` with the three nearest-neighbour vectors;
    ``m = 0`` is graphene (inversion symmetric)."""
    deltas = a * np.array([[1.0, 0.0], [-0.5, np.sqrt(3) / 2], [-0.5, -np.sqrt(3) / 2]])

    def H(k):
        k = np.asarray(k, float)
        f = t * np.sum(np.exp(1j * (k @ deltas.T)), axis=-1)
        Hk = np.zeros(f.shape + (2, 2), complex)
        Hk[..., 0, 0] = m
        Hk[..., 1, 1] = -m
        Hk[..., 0, 1] = f
        Hk[..., 1, 0] = np.conj(f)
        return Hk
    H.dim = 2
    H.a = a
    H.name = f"gapped graphene (m={m})"
    H.lattice_vectors = a * np.array([[1.5, np.sqrt(3) / 2], [1.5, -np.sqrt(3) / 2]])   # a1, a2 (nearest-neighbour distance a)
    H.point_group_order = 6
    return H


class SBEMedium(Medium):
    """Multiband SBE medium.

    Parameters
    ----------
    hamiltonian : callable
        ``H(k)`` returning (..., N, N) Hermitian matrices; attribute ``dim``
        (1 or 2) and lattice constant ``a``.
    n_k : int
        k points per direction.
    T2 : float
        Interband dephasing time (a.u.).
    direction : (dx, dy)
        Field polarization in 2D.
    filling : int
        Number of filled bands in the ground state.

    The spectrum of a response is that of the current, ``|FFT(J·window)·dt|²``
    (``convention = "current"``): Ω² times it is the radiated spectrum.

    grid : str
        The sampling of the Brillouin zone of a two-dimensional medium. ``"lattice"`` (default): the Γ-centred grid
        ``k = (i/n) b₁ + (j/n) b₂`` on the reciprocal vectors of the Hamiltonian's ``lattice_vectors`` (rows a₁, a₂),
        which tiles one period cell of H(k) exactly and is mapped onto itself by the point group; a Hamiltonian
        without ``lattice_vectors`` is refused. ``"cartesian"``: the square ``[−π/a, π/a)²``, the zone of a square
        lattice of constant ``a``; it is refused when the Hamiltonian's lattice vectors show that the square is not
        a period cell (the honeycomb), because a sum over a region that is not a period cell gives a filled band a
        current. A one-dimensional medium is sampled on ``[−π/a, π/a)``.
    """

    spectrum_convention = "current"

    def __init__(self, hamiltonian: Callable, n_k: int = 200, T2: float = 100.0,
                 direction=(1.0, 0.0), filling: int = 1, damage_threshold_wcm2: Optional[float] = None,
                 grid: str = "lattice",
                 dk_deriv: float = 1e-4, dt_max: float = 0.1):
        self.name = getattr(hamiltonian, "name", "sbe")
        self.damage_threshold_wcm2 = damage_threshold_wcm2
        self.H = hamiltonian
        self.dim = int(getattr(hamiltonian, "dim", 1))
        self.a = float(getattr(hamiltonian, "a", 1.0))
        self.T2 = float(T2)
        self.filling = int(filling)
        self.dk = dk_deriv
        self.dt_max = float(dt_max)
        e = np.asarray(direction, float)[: self.dim] if self.dim == 2 else np.array([1.0])
        self.e = e / np.linalg.norm(e)
        kk = np.linspace(-np.pi / self.a, np.pi / self.a, int(n_k), endpoint=False)
        if grid not in ("lattice", "cartesian"):
            raise ValueError(f"grid must be 'lattice' or 'cartesian', not {grid!r}")
        self.grid = grid
        vectors = getattr(hamiltonian, "lattice_vectors", None)
        if vectors is not None:
            self.reciprocal_vectors = 2 * np.pi * np.linalg.inv(np.asarray(vectors, float)).T   # rows b1, b2 with a_i · b_j = 2π δ_ij
        if self.dim == 1:
            self.k0 = kk[:, None]
        elif grid == "lattice":
            if vectors is None:
                raise ValueError("a two-dimensional Hamiltonian needs its lattice vectors (the attribute lattice_vectors, rows a1 "
                                 "and a2) for the grid of its Brillouin zone; grid='cartesian' samples the square "
                                 "[-pi/a, pi/a)^2, the zone of a square lattice of constant a")
            # Γ-centred reciprocal-lattice grid k = (i/n) b1 + (j/n) b2: tiles the Brillouin zone exactly and is
            # mapped onto itself by the point group (C3/C6 and inversion), so symmetry-forbidden harmonics cancel
            # by symmetry rather than by convergence
            B = self.reciprocal_vectors
            n = int(n_k)
            frac = (np.arange(n) - n // 2) / n
            I, Jj = np.meshgrid(frac, frac, indexing="ij")
            self.k0 = I.ravel()[:, None] * B[0][None, :] + Jj.ravel()[:, None] * B[1][None, :]
        else:
            if vectors is not None:
                # the square is a period cell only if its sides (2π/a, 0) and (0, 2π/a) are reciprocal-lattice vectors
                sides = (2 * np.pi / self.a) * np.eye(2)
                coeff = sides @ np.linalg.inv(self.reciprocal_vectors)
                if not np.allclose(coeff, np.round(coeff), atol=1e-9):
                    raise ValueError("the square [-pi/a, pi/a)^2 is not a period cell of this lattice, so a sum over it is not a "
                                     "Brillouin-zone sum (a filled band would carry a current); use grid='lattice'")
            KX, KY = np.meshgrid(kk, kk, indexing="ij")
            self.k0 = np.column_stack([KX.ravel(), KY.ravel()])
        self.N = self.H(self.k0[:1]).shape[-1]

    # ------------------------------------------------------------------
    def _band_data(self, k: np.ndarray, e: Optional[np.ndarray] = None, full_velocity: bool = False,
                   U_ref: Optional[np.ndarray] = None):
        """Eigen-decomposition at k with parallel-transport gauge along the
        field direction ``e`` (default: the medium's fixed direction), dipole
        matrix in that direction, velocity matrix along ``e`` (or the full
        velocity vector ``(v_x, v_y)`` when ``full_velocity``)."""
        e = self.e if e is None else np.asarray(e, float)
        Hk = self.H(k)
        eps, U = np.linalg.eigh(Hk)
        if U_ref is not None:                       # parallel transport of the basis along the path of k(t):
            ov = np.einsum("kin,kin->kn", np.conj(U_ref), U)   # phases continuous in time, so the coherences
            ph = ov / np.maximum(np.abs(ov), 1e-14)            # stored in ρ keep a consistent gauge
            U = U * np.conj(ph)[:, None, :]
        kp = k + self.dk * e[None, :]
        km = k - self.dk * e[None, :]
        Hp, Hm = self.H(kp), self.H(km)
        _, Up_ = np.linalg.eigh(Hp)
        _, Um_ = np.linalg.eigh(Hm)
        # gauge alignment of neighbouring eigenvectors (parallel transport)
        for Un in (Up_, Um_):
            ov = np.einsum("kin,kin->kn", np.conj(U), Un)
            ph = ov / np.maximum(np.abs(ov), 1e-14)
            Un *= np.conj(ph)[:, None, :]
        dU = (Up_ - Um_) / (2 * self.dk)
        D = 1j * np.einsum("kin,kim->knm", np.conj(U), dU)          # d_nm = i<u_n|∂_k u_m>
        D = 0.5 * (D + np.conj(np.transpose(D, (0, 2, 1))))        # hermitize
        dH = (Hp - Hm) / (2 * self.dk)
        v = np.einsum("kin,kij,kjm->knm", np.conj(U), dH, U)
        if full_velocity and self.dim == 2:
            vs = []
            for axis in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
                dHa = (self.H(k + self.dk * axis[None, :]) - self.H(k - self.dk * axis[None, :])) / (2 * self.dk)
                vs.append(np.einsum("kin,kij,kjm->knm", np.conj(U), dHa, U))
            return eps, D, np.stack(vs), U
        if U_ref is not None:
            return eps, D, v, U
        return eps, D, v

    def _rhs(self, rho, eps, D, E):
        Hb = np.zeros_like(rho)
        idx = np.arange(self.N)
        Hb[:, idx, idx] = eps
        Ht = Hb + E * D
        comm = Ht @ rho - rho @ Ht
        out = -1j * comm
        off = ~np.eye(self.N, dtype=bool)
        out[:, off] -= rho[:, off] / self.T2
        return out

    def propagate(self, field: np.ndarray, t: np.ndarray) -> dict:
        """RK4 integration with sub-steps of at most ``dt_max`` (a.u.); the
        field and vector potential are interpolated linearly within a grid
        interval and the band data are recomputed at every sub-step.  The
        vector potential is the running sum ``A_i = −Σ_{j≤i} E_j Δt`` over
        the output grid, which includes the field of the time point itself:
        A_i is ``−∫E dt`` up to ``t_i + Δt/2`` to second order, half an
        output step ahead of the field, so the recorded current is first
        order in the output step Δt (the sub-steps refine the integration,
        not this sum)."""
        dt_grid = float(t[1] - t[0])
        n_sub = max(1, int(np.ceil(dt_grid / self.dt_max)))
        dt = dt_grid / n_sub
        A_grid = -np.cumsum(field) * dt_grid
        nk = self.k0.shape[0]
        rho = np.zeros((nk, self.N, self.N), complex)
        for n in range(self.filling):
            rho[:, n, n] = 1.0
        J = np.zeros(len(t))

        U_ref = [None]

        def data_at(A_now):
            # parallel transport of the band basis along the path k(t): the phases of the eigenvectors
            # are continuous in time, so the coherences stored in ρ keep a consistent gauge
            k = self.k0 + A_now * self.e[None, :]
            out = self._band_data(k, U_ref=U_ref[0] if U_ref[0] is not None else np.linalg.eigh(self.H(k))[1])
            U_ref[0] = out[3]
            return out[0], out[1], out[2]

        for i in range(len(t)):
            eps, D, v = data_at(A_grid[i])
            J[i] = np.real(np.einsum("knm,kmn->", rho, v)) / nk
            i1 = min(i + 1, len(t) - 1)
            for j in range(n_sub):
                f0 = (j) / n_sub
                f1 = (j + 0.5) / n_sub
                f2 = (j + 1.0) / n_sub
                E_a = field[i] + (field[i1] - field[i]) * f0
                E_m = field[i] + (field[i1] - field[i]) * f1
                E_b = field[i] + (field[i1] - field[i]) * f2
                A_a = A_grid[i] + (A_grid[i1] - A_grid[i]) * f0
                A_m = A_grid[i] + (A_grid[i1] - A_grid[i]) * f1
                A_b = A_grid[i] + (A_grid[i1] - A_grid[i]) * f2
                eps_a, D_a, _ = data_at(A_a) if j > 0 else (eps, D, v)
                eps_m, D_m, _ = data_at(A_m)
                eps_b, D_b, _ = data_at(A_b)
                k1 = self._rhs(rho, eps_a, D_a, E_a)
                k2 = self._rhs(rho + 0.5 * dt * k1, eps_m, D_m, E_m)
                k3 = self._rhs(rho + 0.5 * dt * k2, eps_m, D_m, E_m)
                k4 = self._rhs(rho + dt * k3, eps_b, D_b, E_b)
                rho = rho + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return {"current": J, "t": np.asarray(t, float), "rho_final": rho}

    def propagate_vector(self, field_xy: np.ndarray, t: np.ndarray) -> dict:
        """RK4 integration for a two-dimensional vector field ``field_xy`` of
        shape (n_t, 2): the crystal momentum follows ``k + A(t)`` with the
        vector potential ``A = −∫E dt``, the coupling ``E·D`` uses the dipole
        along the instantaneous field direction (parallel-transport gauge
        along the path of k, which is the direction of E), and both current
        components ``J_x, J_y = Σ_k Tr[ρ v_{x,y}]`` are returned."""
        field_xy = np.asarray(field_xy, float)
        dt_grid = float(t[1] - t[0])
        n_sub = max(1, int(np.ceil(dt_grid / self.dt_max)))
        dt = dt_grid / n_sub
        A_grid = -np.cumsum(field_xy, axis=0) * dt_grid                 # the running sum of propagate
        nk = self.k0.shape[0]
        rho = np.zeros((nk, self.N, self.N), complex)
        for n in range(self.filling):
            rho[:, n, n] = 1.0
        Jx, Jy = np.zeros(len(t)), np.zeros(len(t))
        e_prev = np.array(self.e, float)
        U_ref = [None]

        def unit(E):
            nE = np.linalg.norm(E)
            return E / nE if nE > 1e-12 else None

        def data_at(A_now, E_now, want_v=False):
            nonlocal e_prev
            e_now = unit(E_now)
            if e_now is None:
                e_now = e_prev
            e_prev = e_now
            k = self.k0 + A_now[None, :]
            out = self._band_data(k, e_now, full_velocity=want_v, U_ref=U_ref[0] if U_ref[0] is not None else np.linalg.eigh(self.H(k))[1])
            U_ref[0] = out[3]
            return out[0], out[1], out[2]

        for i in range(len(t)):
            eps, D, vv = data_at(A_grid[i], field_xy[i], want_v=True)
            Jx[i] = np.real(np.einsum("knm,kmn->", rho, vv[0])) / nk
            Jy[i] = np.real(np.einsum("knm,kmn->", rho, vv[1])) / nk
            i1 = min(i + 1, len(t) - 1)
            for j in range(n_sub):
                f0 = j / n_sub
                f1 = (j + 0.5) / n_sub
                f2 = (j + 1.0) / n_sub
                E_a = field_xy[i] + (field_xy[i1] - field_xy[i]) * f0
                E_m = field_xy[i] + (field_xy[i1] - field_xy[i]) * f1
                E_b = field_xy[i] + (field_xy[i1] - field_xy[i]) * f2
                A_a = A_grid[i] + (A_grid[i1] - A_grid[i]) * f0
                A_m = A_grid[i] + (A_grid[i1] - A_grid[i]) * f1
                A_b = A_grid[i] + (A_grid[i1] - A_grid[i]) * f2
                eps_a, D_a, _ = data_at(A_a, E_a) if j > 0 else (eps, D, None)
                eps_m, D_m, _ = data_at(A_m, E_m)
                eps_b, D_b, _ = data_at(A_b, E_b)
                k1 = self._rhs(rho, eps_a, D_a, np.linalg.norm(E_a))
                k2 = self._rhs(rho + 0.5 * dt * k1, eps_m, D_m, np.linalg.norm(E_m))
                k3 = self._rhs(rho + 0.5 * dt * k2, eps_m, D_m, np.linalg.norm(E_m))
                k4 = self._rhs(rho + dt * k3, eps_b, D_b, np.linalg.norm(E_b))
                rho = rho + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return {"current_x": Jx, "current_y": Jy, "t": np.asarray(t, float), "rho_final": rho}

    def response(self, E0: float, omega: float, n_cycles: float = 8.0, pts_per_cycle: int = 200,
                 field_fn: Optional[Callable] = None, **kwargs) -> dict:
        T = 2 * np.pi / omega
        n_t = int(n_cycles * pts_per_cycle)
        t = np.linspace(0.0, n_cycles * T, n_t, endpoint=False)
        field = (E0 * np.sin(np.pi * t / (n_cycles * T)) ** 2 * np.cos(omega * t) if field_fn is None
                 else np.asarray(field_fn(t), float))
        out = self.propagate(field, t)
        J = out["current"]
        dt = t[1] - t[0]
        window = np.sin(np.pi * t / t[-1]) ** 2
        amp = np.fft.rfft(J * window) * dt
        freqs = np.fft.rfftfreq(len(t), d=dt) * 2 * np.pi
        h = freqs / omega
        keep = h > 0
        return {"harmonics": h[keep], "spectrum": np.abs(amp[keep]) ** 2, "amplitude": amp[keep],
                "ionization_fraction": float(np.real(np.mean(out["rho_final"][:, -1, -1]))),
                "current": J, "dipole": np.cumsum(J) * dt, "t": t, "field": field,
                "convention": self.spectrum_convention}


def harmonic_yields(resp: dict, orders: Sequence[int], half_width: float = 0.3) -> dict:
    """Integrated spectral yield around each order."""
    h, s = resp["harmonics"], resp["spectrum"]
    return {int(q): float(s[np.abs(h - q) < half_width].sum()) for q in orders}


class ExternalMedium(Medium):
    """Tabulated single-shot currents from an external code, interpolated in
    the field amplitude (linear in J(t) between neighbouring E₀ values).
    ``npz`` format: ``E0`` (n,), ``t`` (n_t,), ``current`` (n, n_t).  The
    spectrum of a response is that of the current (``convention = "current"``)."""

    spectrum_convention = "current"

    def __init__(self, E0_values: np.ndarray, t: np.ndarray, currents: np.ndarray, name: str = "external",
                 damage_threshold_wcm2: Optional[float] = None):
        self.name = name
        self.damage_threshold_wcm2 = damage_threshold_wcm2
        order = np.argsort(np.asarray(E0_values, float))
        self.E0_values = np.asarray(E0_values, float)[order]
        self.t = np.asarray(t, float)
        self.currents = np.asarray(currents, float)[order]

    @classmethod
    def from_npz(cls, path: str, **kw) -> "ExternalMedium":
        d = np.load(path)
        return cls(d["E0"], d["t"], d["current"], **kw)

    def response(self, E0: float, omega: float, **kwargs) -> dict:
        E0 = float(np.clip(E0, self.E0_values[0], self.E0_values[-1]))
        j = int(np.searchsorted(self.E0_values, E0, side="right") - 1)
        j = min(max(j, 0), len(self.E0_values) - 2) if len(self.E0_values) > 1 else 0
        if len(self.E0_values) > 1:
            w = (E0 - self.E0_values[j]) / max(self.E0_values[j + 1] - self.E0_values[j], 1e-300)
            J = (1 - w) * self.currents[j] + w * self.currents[j + 1]
        else:
            J = self.currents[0]
        t = self.t
        dt = t[1] - t[0]
        window = np.sin(np.pi * t / t[-1]) ** 2
        amp = np.fft.rfft(J * window) * dt
        freqs = np.fft.rfftfreq(len(t), d=dt) * 2 * np.pi
        h = freqs / omega
        keep = h > 0
        return {"harmonics": h[keep], "spectrum": np.abs(amp[keep]) ** 2, "amplitude": amp[keep],
                "ionization_fraction": 0.0, "current": J, "dipole": np.cumsum(J) * dt, "t": t,
                "field": None, "provenance": f"external table ({self.name})", "convention": self.spectrum_convention}
