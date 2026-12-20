# SPDX-License-Identifier: MIT
"""The cylindrical (rho, z) electron: a hydrogen-like atom in a linearly polarized field, exact in three dimensions for
m = 0, alone or coupled to two quantized harmonic modes.

The 1D soft-core atom of :mod:`.atoms` ionizes 2-12 times more than the 3D atom and misses its plateau peaks by 5-6 dB
(the consistency matrix).  A linearly polarized field conserves the azimuthal quantum number m of an s ground state, so
the 3D problem is two-dimensional in cylindrical coordinates:

    H = -(1/2) [(1/rho) d_rho (rho d_rho) + d_z^2] + V(sqrt(rho^2 + z^2)) + z E(t),      psi(rho, z), m = 0.

**Grid.**  rho_j = (j + 1/2) h (no point on the axis) up to ``rho_max``, z_k = k h on [-z_max, z_max].  With
phi = sqrt(rho) psi the radial operator is a symmetric tridiagonal matrix, (1/h^2)[rho_{j+1/2} phi_{j+1} /
sqrt(rho_j rho_{j+1}) - (rho_{j+1/2} + rho_{j-1/2}) phi_j / rho_j + rho_{j-1/2} phi_{j-1} / sqrt(rho_j rho_{j-1})],
whose vanishing flux at rho = 0 (rho_{-1/2} = 0) is the regularity of an m = 0 state; norms are 2 pi h^2 sum |phi|^2.

**Coulomb.**  V = -Z / sqrt(rho^2 + z^2 + a^2), with the core parameter a set (Brent's method) so that the grid's
ground state has the exact I_p = Z^2 / 2, because the tunnelling rate depends exponentially on I_p; ``core`` fixes it
instead.

**Propagation.**  Strang splitting: half steps of the potential and the field (diagonal), and Crank-Nicolson steps of
the kinetic energy along rho and along z (each tridiagonal and unitary; the two commute).  A cos^(1/8) mask absorbs in
the outer ``absorber_width`` of rho and of |z|.

**Observables.**  The dipole <z>, the dipole acceleration -<dV/dz> - E(t) N(t) (Ehrenfest, with the norm N(t) left in
the box; the radiated spectrum is its Fourier transform), the norm, the probability within a sphere of radius
``r_ion`` (ionization is one minus it at the end, as the 3D references define it) and the ground-state population.

:class:`CylindricalHarmonicQED` couples the electron to two quantized harmonic modes with the Hamiltonian of
:class:`~ultrafastq.qedhhg.harmonic_modes.HarmonicModeQED` (de-la-Peña, Appel, Rubio and Neufeld), z in place of x:
the dipole self-energy (lambda^2/2) N_modes z^2, the free modes and z f(t) sum_n lambda sqrt(omega_n/2)(a_n + a_n^dag),
the coupling diagonal in the quadrature basis of each mode.  The step is the palindrome D(dt/2) C(dt/2) T(dt) C(dt/2)
D(dt/2) (D: potential, field and free modes; C: the coupling; T: the kinetic energy), second order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

__all__ = ["CylindricalGrid", "CylindricalAtom", "CylindricalHarmonicQED", "sin2_pulse"]

AU_INTENSITY_W_CM2 = 3.50944758e16


def sin2_pulse(intensity_wcm2: float, omega: float, n_cycles: float, cep: float = 0.0) -> Callable:
    """The library's pulse: E(t) = E0 sin^2(pi t / T) cos(omega t + cep) on [0, T], T = n_cycles 2 pi / omega."""
    E0 = float(np.sqrt(float(intensity_wcm2) / AU_INTENSITY_W_CM2))
    T = float(n_cycles) * 2 * np.pi / float(omega)

    def E(t):
        t = np.asarray(t, float)
        return np.where((t >= 0) & (t <= T), E0 * np.sin(np.pi * t / T) ** 2 * np.cos(float(omega) * t + float(cep)), 0.0)
    E.duration = T                                                    # type: ignore[attr-defined]
    E.amplitude = E0                                                  # type: ignore[attr-defined]
    return E


@dataclass
class CylindricalGrid:
    """The (rho, z) grid with its absorbing mask and kinetic operators (module docstring)."""

    rho_max: float = 50.0
    z_max: float = 80.0
    spacing: float = 0.25
    absorber_width: float = 15.0

    def __post_init__(self):
        h = float(self.spacing)
        self.n_rho = int(round(float(self.rho_max) / h))
        self.rho = (np.arange(self.n_rho) + 0.5) * h
        nz = int(round(float(self.z_max) / h))
        self.z = np.arange(-nz, nz + 1) * h
        self.n_z = self.z.size
        self.weight = 2 * np.pi * h * h                                 # the measure of |phi|^2

    def mask(self) -> np.ndarray:
        w = float(self.absorber_width)

        def edge(x, xmax):
            m = np.ones_like(x)
            out = x > xmax - w
            m[out] = np.cos(np.pi / 2 * np.clip((x[out] - (xmax - w)) / w, 0.0, 1.0)) ** (1 / 8)
            return m
        return np.outer(edge(self.rho, self.rho[-1] + 0.5 * self.spacing), edge(np.abs(self.z), self.z[-1] + self.spacing))

    def kinetic_rho(self) -> tuple:
        """Diagonal and off-diagonal of T_rho (phi representation)."""
        h = float(self.spacing)
        r = self.rho
        half_up = r + 0.5 * h                                           # rho_{j+1/2}
        half_dn = r - 0.5 * h                                           # rho_{j-1/2}; 0 at j = 0
        diag = 0.5 * (half_up + half_dn) / (r * h * h)
        off = -0.5 * half_up[:-1] / (np.sqrt(r[:-1] * r[1:]) * h * h)
        return diag, off

    def kinetic_z(self) -> tuple:
        h = float(self.spacing)
        return np.full(self.n_z, 1.0 / h**2), np.full(self.n_z - 1, -0.5 / h**2)

    def hamiltonian(self, V: np.ndarray):
        """The sparse field-free Hamiltonian on the flattened grid (rho major)."""
        import scipy.sparse as sp
        dr, orr = self.kinetic_rho()
        dz, oz = self.kinetic_z()
        Tr = sp.diags([orr, dr, orr], [-1, 0, 1])
        Tz = sp.diags([oz, dz, oz], [-1, 0, 1])
        return (sp.kron(Tr, sp.identity(self.n_z)) + sp.kron(sp.identity(self.n_rho), Tz) + sp.diags(V.ravel())).tocsc()


def _cn_factors(diag: np.ndarray, off: np.ndarray, dt: float) -> tuple:
    """Crank-Nicolson for a symmetric tridiagonal T: the right side (I - i dt/2 T) by its diagonal and off-diagonal,
    and the Thomas factors of (I + i dt/2 T) (its off-diagonal, the eliminated super-diagonal and the pivots)."""
    n = diag.size
    b = 1.0 + 0.5j * dt * diag
    e = 0.5j * dt * off.astype(complex)
    cp = np.zeros(n - 1, complex)
    den = np.zeros(n, complex)
    den[0] = b[0]
    for i in range(n - 1):
        cp[i] = e[i] / den[i]
        den[i + 1] = b[i + 1] - e[i] * cp[i]
    return (1.0 - 0.5j * dt * diag).astype(complex), (-0.5j * dt * off).astype(complex), e, cp, den


try:                                                                  # the solver of every half step; numpy without numba
    import numba as _nb

    @_nb.njit(cache=True)
    def _cn_rows(x, d, o, e, cp, den):                                # pragma: no cover - compiled
        n, m = x.shape
        out = np.empty_like(x)
        for i in range(n):
            for j in range(m):
                r = d[i] * x[i, j]
                if i + 1 < n:
                    r += o[i] * x[i + 1, j]
                if i > 0:
                    r += o[i - 1] * x[i - 1, j] - e[i - 1] * out[i - 1, j]
                out[i, j] = r / den[i]
        for i in range(n - 2, -1, -1):
            for j in range(m):
                out[i, j] -= cp[i] * out[i + 1, j]
        return out
    _HAVE_NUMBA = True
except ImportError:                                                   # pragma: no cover - without numba
    _HAVE_NUMBA = False


def _cn_rows_numpy(x, d, o, e, cp, den):
    n = x.shape[0]
    out = np.empty_like(x)
    for i in range(n):
        r = d[i] * x[i]
        if i + 1 < n:
            r = r + o[i] * x[i + 1]
        if i > 0:
            r = r + o[i - 1] * x[i - 1] - e[i - 1] * out[i - 1]
        out[i] = r / den[i]
    for i in range(n - 2, -1, -1):
        out[i] -= cp[i] * out[i + 1]
    return out


def _cn_apply(phi: np.ndarray, fac: tuple, axis: int) -> np.ndarray:
    """One Crank-Nicolson step of a tridiagonal operator along ``axis`` (0 or 1) of phi (more trailing axes allowed):
    the Thomas algorithm row by row, vectorized over the other axes."""
    x = np.moveaxis(phi, axis, 0)
    shape = x.shape
    x = np.ascontiguousarray(x.reshape(shape[0], -1))
    out = (_cn_rows if _HAVE_NUMBA else _cn_rows_numpy)(x, *fac)
    return np.moveaxis(out.reshape(shape), 0, axis)


_CORE_CACHE: dict = {}


@dataclass
class CylindricalAtom:
    """A hydrogen-like atom of charge ``Z`` on a :class:`CylindricalGrid` (module docstring)."""

    grid: CylindricalGrid = field(default_factory=CylindricalGrid)
    Z: float = 1.0
    core: Optional[float] = None

    def potential(self, a: Optional[float] = None) -> np.ndarray:
        a = self.core_parameter() if a is None else float(a)
        R2 = self.grid.rho[:, None] ** 2 + self.grid.z[None, :] ** 2
        return -float(self.Z) / np.sqrt(R2 + a * a)

    def _ground(self, a: float, extra: Optional[np.ndarray] = None) -> tuple:
        from scipy.sparse.linalg import eigsh
        H = self.grid.hamiltonian(self.potential(a) + (0.0 if extra is None else np.asarray(extra, float)))
        g = self.grid
        v0 = np.exp(-np.sqrt(g.rho[:, None] ** 2 + g.z[None, :] ** 2)) * np.sqrt(g.rho[:, None])
        w, v = eigsh(H, k=1, sigma=-0.75 * float(self.Z) ** 2, which="LM", v0=v0.ravel())
        return float(w[0]), v[:, 0]

    def core_parameter(self) -> float:
        """The core parameter a: ``core``, or the one that gives the grid's ground state the energy -Z^2/2."""
        if self.core is not None:
            return float(self.core)
        g = self.grid
        key = (round(float(g.rho_max), 9), round(float(g.z_max), 9), round(float(g.spacing), 12), float(self.Z))
        if key not in _CORE_CACHE:
            from scipy.optimize import brentq
            target = -0.5 * float(self.Z) ** 2
            f = lambda a: self._ground(a)[0] - target                     # noqa: E731
            lo, hi = 0.0, 0.5 / float(self.Z)
            if f(lo) > 0:
                raise ValueError(f"the grid underbinds the bare Coulomb well (E = {f(lo) + target:.6f} > {target}); use a finer spacing")
            while f(hi) < 0:
                hi *= 2
            _CORE_CACHE[key] = float(brentq(f, lo, hi, xtol=1e-10, rtol=1e-12))
        return _CORE_CACHE[key]

    def ground_state(self, extra: Optional[np.ndarray] = None) -> dict:
        """The ground state on the grid: energy, phi (n_rho, n_z) normalized with the grid's measure, <r>.  ``extra``
        (n_rho, n_z) is added to the potential (the dipole self-energy of quantized modes), the core parameter staying
        that of the bare atom."""
        a = self.core_parameter()
        e, v = self._ground(a, extra)
        g = self.grid
        phi = v.reshape(g.n_rho, g.n_z).astype(complex)
        phi /= np.sqrt(g.weight * np.sum(np.abs(phi) ** 2))
        k = int(np.argmax(np.abs(phi)))
        phi *= np.abs(phi.flat[k]) / phi.flat[k]                        # a fixed phase convention
        r = np.sqrt(g.rho[:, None] ** 2 + g.z[None, :] ** 2)
        return {"energy": e, "phi": phi, "core": a, "ionization_potential": -e,
                "mean_radius": float(g.weight * np.sum(r * np.abs(phi) ** 2))}

    def propagate(self, field_fn: Callable, t_end: float, dt: float = 0.05, *, r_ion: float = 20.0, record_every: int = 1,
                  state: Optional[np.ndarray] = None) -> dict:
        """The electron under the field E(t) = ``field_fn(t)`` from the ground state (or ``state``) to ``t_end``."""
        g = self.grid
        gs = self.ground_state()
        V = self.potential(gs["core"])
        phi = gs["phi"].copy() if state is None else np.asarray(state, complex).copy()
        n_steps = int(round(float(t_end) / float(dt)))
        dt = float(t_end) / n_steps
        fr = _cn_factors(*g.kinetic_rho(), dt)
        fz = _cn_factors(*g.kinetic_z(), dt)
        mask = g.mask()
        z = g.z[None, :]
        R2 = g.rho[:, None] ** 2 + g.z[None, :] ** 2 + gs["core"] ** 2
        dVdz = float(self.Z) * g.z[None, :] / R2**1.5
        inside = np.sqrt(g.rho[:, None] ** 2 + g.z[None, :] ** 2) <= float(r_ion)
        times, dip, acc, norm = [], [], [], []
        pv = np.exp(-0.5j * dt * V)
        for k in range(n_steps + 1):
            t = k * dt
            if k % int(record_every) == 0 or k == n_steps:
                p = np.abs(phi) ** 2
                nrm = g.weight * float(np.sum(p))
                times.append(t)
                dip.append(g.weight * float(np.sum(z * p)))
                acc.append(-g.weight * float(np.sum(dVdz * p)) - float(field_fn(t)) * nrm)
                norm.append(nrm)
            if k == n_steps:
                break
            ph = pv * np.exp(-0.5j * dt * float(field_fn(t + 0.5 * dt)) * g.z)[None, :]
            phi = phi * ph
            phi = _cn_apply(phi, fr, 0)
            phi = _cn_apply(phi, fz, 1)
            phi *= ph * mask
        p = np.abs(phi) ** 2
        return {"t": np.array(times), "dipole": np.array(dip), "acceleration": np.array(acc), "norm": np.array(norm),
                "ionization": 1.0 - g.weight * float(np.sum(p[inside])), "ground_population": float(abs(g.weight * np.vdot(gs["phi"], phi)) ** 2),
                "final_state": phi, "dt": dt, "core": gs["core"], "ground_energy": gs["energy"]}


def radiated_spectrum(t: np.ndarray, acceleration: np.ndarray, omega: float) -> tuple:
    """Harmonic orders and |a(Omega)|^2 of a dipole acceleration (Hann window), as the library's spectra."""
    t = np.asarray(t, float)
    a = np.asarray(acceleration, float)
    dt = t[1] - t[0]
    A = np.fft.rfft(a * np.hanning(a.size)) * dt
    return np.fft.rfftfreq(a.size, dt) * 2 * np.pi / float(omega), np.abs(A) ** 2


def _mode_ops(cutoff: int):
    n = int(cutoff) + 1
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    return a, a.conj().T


@dataclass
class CylindricalHarmonicQED:
    """The cylindrical electron with two quantized harmonic modes starting in vacuum under a classical driver (module
    docstring); ``coupling`` is lambda = sqrt(8 pi / L_C)."""

    atom: CylindricalAtom = field(default_factory=CylindricalAtom)
    omega: float = 0.057
    orders: tuple = (3, 5)
    intensity_w_cm2: float = 1.0e14
    fock_cutoff: int = 2
    dt: float = 0.05
    cycles: float = 2.0
    coupling: float = 0.05

    def mode_frequencies(self) -> np.ndarray:
        return np.array([o * self.omega for o in self.orders], float)

    def mode_couplings(self) -> np.ndarray:
        return float(self.coupling) * np.sqrt(self.mode_frequencies() / 2)

    def propagate(self, *, r_ion: float = 20.0) -> dict:
        """The joint state after the pulse: the two-mode photon density matrix traced over the electron
        (``photon_rdm`` indexed [i, j, k, l], not normalized; ``norm`` the electron's norm left in the box), the
        electron's dipole and ionization, and the ground-state-conditioned photon state."""
        g = self.atom.grid
        self_energy = 0.5 * float(self.coupling) ** 2 * len(self.orders) * np.broadcast_to(g.z[None, :] ** 2, (g.n_rho, g.n_z))
        gs = self.atom.ground_state(extra=self_energy)                  # stationary with the self-energy
        m = int(self.fock_cutoff) + 1
        E = sin2_pulse(self.intensity_w_cm2, self.omega, self.cycles)
        T = E.duration                                                  # type: ignore[attr-defined]
        n_steps = int(round(T / float(self.dt)))
        dt = T / n_steps
        V = self.atom.potential(gs["core"]) + self_energy
        mm = m * m
        psi = np.zeros((g.n_rho, g.n_z, mm), complex)                    # the two Fock indices flattened (i m + j)
        psi[:, :, 0] = gs["phi"]
        fr = _cn_factors(*g.kinetic_rho(), dt)
        fz = _cn_factors(*g.kinetic_z(), dt)
        mask = g.mask()[:, :, None]
        a, ad = _mode_ops(self.fock_cutoff)
        quad, qmat = np.linalg.eigh(a + ad)
        to_q = np.kron(qmat.conj().T, qmat.conj().T).T                   # right-multiplication: Fock -> quadrature bases
        from_q = np.kron(qmat, qmat).T
        c = self.mode_couplings()
        w = self.mode_frequencies()
        nvec = np.arange(m)
        free_half = np.exp(-0.5j * dt * (w[0] * nvec[:, None] + w[1] * nvec[None, :])).ravel()[None, None, :]
        qsum = (c[0] * quad[:, None] + c[1] * quad[None, :]).ravel()
        pv = np.exp(-0.5j * dt * V)[:, :, None]

        def coupling_half(psi, t):
            """exp(-i dt/2 z f(t) sum_n c_n (a_n + a_n^dag)): diagonal in the quadrature bases of the two modes."""
            fm = float(np.sin(np.pi * t / T) ** 2) if 0 <= t <= T else 0.0
            x = (psi.reshape(-1, mm) @ to_q).reshape(psi.shape)
            x *= np.exp(-0.5j * dt * fm * g.z[:, None] * qsum[None, :])[None, :, :]
            return (x.reshape(-1, mm) @ from_q).reshape(psi.shape)
        dip = []
        for k in range(n_steps):
            t_mid = (k + 0.5) * dt
            ph = pv * np.exp(-0.5j * dt * float(E(t_mid)) * g.z)[None, :, None] * free_half
            psi = psi * ph
            psi = coupling_half(psi, t_mid)
            psi = _cn_apply(psi, fr, 0)
            psi = _cn_apply(psi, fz, 1)
            psi = coupling_half(psi, t_mid)
            psi *= ph * mask
            if k % 20 == 0:
                dip.append(g.weight * float(np.sum(g.z[None, :, None] * np.abs(psi) ** 2)))
        psi = psi.reshape(g.n_rho, g.n_z, m, m)
        rdm = np.einsum("rzij,rzkl->ijkl", psi, psi.conj()) * g.weight
        norm = g.weight * float(np.sum(np.abs(psi) ** 2))
        inside = np.sqrt(g.rho[:, None] ** 2 + g.z[None, :] ** 2) <= float(r_ion)
        phot = np.einsum("rz,rzij->ij", gs["phi"].conj(), psi) * g.weight
        wgt = float(np.real(np.vdot(phot, phot)))
        return {"photon_rdm": rdm, "norm": norm, "photon_state": phot / np.sqrt(max(wgt, 1e-300)), "ground_state_weight": wgt,
                "ionization": 1.0 - g.weight * float(np.sum(np.abs(psi[inside]) ** 2)), "dipole_coarse": np.array(dip),
                "dt": dt, "core": gs["core"]}
