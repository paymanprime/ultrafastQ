# SPDX-License-Identifier: MIT
"""One-dimensional model atoms and the electron grid shared by the second-quantized HHG engines.

The two references solve a single active electron in a soft-Coulomb well inside a photonic cavity (de-la-Peña,
Neufeld, Even Tzur, Cohen, Appel & Rubio, J. Chem. Theory Comput. 21, 283 (2025); arXiv:2409.13614; and de-la-Peña,
Appel, Rubio & Neufeld, arXiv:2512.03987).  The electronic Hamiltonian in the length gauge is

    Ĥ_A = −∂²_x/2 + V(x) + (λ²/2) x²,

where the last term is the dipole self-energy of the cavity mode, which keeps the light–matter Hamiltonian bounded
from below, and λ = √(8π/L_C) is the light–matter coupling set by the cavity length.  Three potentials of the second
reference are provided: the neon soft-Coulomb well V = −1/√(x² + b²) with b = 0.816 (I_p = 0.7925), its short-range
Gaussian counterpart V = −1.17946 exp(−0.347x²), and the screened helium well V = −(1 + e^{−x²})/√(x² + 1.9396)
(I_p = 0.9037).  An absorber may be placed at the quiver length L_Q = E₀/ω_L², which removes the long trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEON_SOFTENING = 0.816
NEON_IP = 0.7925
HELIUM_IP = 0.9037


def soft_coulomb(x, b: float = NEON_SOFTENING):
    return -1.0 / np.sqrt(np.asarray(x, float) ** 2 + b**2)


def gaussian_neon(x):
    return -1.17946 * np.exp(-0.347 * np.asarray(x, float) ** 2)


def screened_helium(x):
    x = np.asarray(x, float)
    return -(1.0 + np.exp(-(x**2))) / np.sqrt(x**2 + 1.9396)


POTENTIALS = {"neon": soft_coulomb, "gaussian": gaussian_neon, "helium": screened_helium}


@dataclass
class ElectronGrid:
    """Uniform real-space grid for the active electron, with the kinetic operator in Fourier space."""

    length: float = 120.0
    spacing: float = 0.4

    def __post_init__(self):
        n = int(round(self.length / self.spacing))
        n += n % 2
        self.n = n
        self.x = (np.arange(n) - n // 2) * self.spacing
        self.k = 2 * np.pi * np.fft.fftfreq(n, d=self.spacing)
        self.kinetic = 0.5 * self.k**2

    def laplacian_matrix(self):
        """Three-point finite-difference kinetic energy as a sparse matrix (for the Fock-basis route)."""
        import scipy.sparse as sp
        d = self.spacing
        main = np.full(self.n, 1.0 / d**2)
        off = np.full(self.n - 1, -0.5 / d**2)
        return sp.diags([off, main, off], [-1, 0, 1], format="csr")


@dataclass
class ModelAtom:
    """A model atom on a grid: potential, dipole self-energy and, optionally, a long-trajectory absorber.

    ``absorber_step``: the propagators apply :meth:`mask` once per time step, so the absorption grows with the number of
    steps and a result does not converge as the step shrinks. With ``absorber_step`` set, each step of length dt applies
    ``mask() ** (dt / absorber_step)`` (:meth:`step_mask`): an absorber of fixed strength per unit time, equal to the
    per-step mask at dt = absorber_step (read by ``SingleModeQED.propagate`` and ``SingleModeQED.semiclassical_dipole``;
    the two-mode and cylindrical models keep their per-step masks). The default, None, keeps the per-step mask."""

    grid: ElectronGrid
    potential: str = "neon"
    coupling: float = 0.015
    softening: float = NEON_SOFTENING
    absorber_width: float = 20.0
    quiver_absorber: float | None = None
    absorber_step: float | None = None

    def static_potential(self) -> np.ndarray:
        v = POTENTIALS[self.potential](self.grid.x, self.softening) if self.potential == "neon" else POTENTIALS[self.potential](self.grid.x)
        return v + 0.5 * self.coupling**2 * self.grid.x**2

    def spectral_kinetic_matrix(self) -> np.ndarray:
        """The Fourier kinetic energy k^2/2 of the split-operator propagators as a dense (real symmetric) matrix."""
        n = self.grid.n
        T = np.real(np.fft.ifft(self.grid.kinetic[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0))
        return 0.5 * (T + T.T)

    def ground_state(self, *, kinetic: str = "finite_difference", self_energy_modes: int = 1) -> dict:
        """Lowest eigenpair of T + V + (lambda^2/2) N x^2 with N = ``self_energy_modes`` (the dipole self-energy of N
        modes; :meth:`static_potential` holds one).  ``kinetic`` "finite_difference": the three-point Laplacian
        (sparse); "spectral": the Fourier kinetic energy of the split-operator propagators (dense).

        The default, ``kinetic="finite_difference"`` with one mode's self-energy, is NOT a stationary state of the
        split-operator propagators, which use the Fourier kinetic energy (``SingleModeQED.propagate``,
        ``HarmonicModeQED.propagate``): propagated without a drive, it moves and radiates (residual
        |H psi - E psi| = 1.6e-2 against the two-mode Hamiltonian of the neon well at dx = 0.4).  To start or condition
        such a propagation, use ``ground_state(kinetic="spectral", self_energy_modes=N)`` with N the number of quantized
        modes the propagator couples; those engines, and the spectral basis of ``MultimodeQEDChain``, do this
        internally.  The finite-difference state belongs with the finite-difference Hamiltonian
        (``HarmonicModeQED.krylov_reference``, ``MultimodeQEDChain(kinetic="finite_difference")``), the use of the
        default.

        A propagator must start from, and condition on, the ground state of the Hamiltonian it propagates."""
        n_self = int(self_energy_modes)
        v = self.static_potential() + 0.5 * (n_self - 1) * self.coupling**2 * self.grid.x**2
        if kinetic == "spectral":
            from scipy.linalg import eigh
            w, vv = eigh(self.spectral_kinetic_matrix() + np.diag(v), subset_by_index=[0, 0])
            v0 = vv[:, 0]
        elif kinetic == "finite_difference":
            import scipy.sparse as sp
            from scipy.sparse.linalg import eigsh
            h = self.grid.laplacian_matrix() + sp.diags(v)
            w, vv = eigsh(h.tocsc(), k=1, which="SA", v0=np.random.default_rng(0).standard_normal(h.shape[0]))  # a fixed start vector: without one ARPACK draws a random start, and the result repeats only to round-off
            v0 = vv[:, 0]
        else:
            raise ValueError("kinetic must be 'finite_difference' or 'spectral'")
        psi = v0 / np.sqrt(np.sum(np.abs(v0) ** 2) * self.grid.spacing)
        # fixed phase convention (the eigensolver leaves the sign arbitrary): the largest component real and positive,
        # so that states propagated from it are reproducible; no observable depends on it
        k = int(np.argmax(np.abs(psi)))
        psi = psi * (np.abs(psi[k]) / psi[k])
        return {"energy": float(w[0]), "psi": psi.astype(complex), "ionization_potential": float(-w[0])}

    def mask(self) -> np.ndarray:
        """Boundary mask standing in for the complex absorbing potential, times the optional quiver absorber."""
        x = np.abs(self.grid.x)
        edge = self.grid.length / 2 - self.absorber_width
        m = np.ones_like(x)
        out = x > edge
        # clipped: a grid whose length is not a multiple of the spacing reaches slightly beyond L/2, where the
        # unclipped cosine turns negative and its 1/8 power NaN (such points are fully absorbed)
        m[out] = np.cos(np.pi / 2 * np.clip((x[out] - edge) / max(self.grid.length / 2 - edge, 1e-12), 0.0, 1.0)) ** (1 / 8)
        if self.quiver_absorber is not None:
            q = float(self.quiver_absorber)
            far = x > q
            m[far] = m[far] * np.cos(np.pi / 2 * np.clip((x[far] - q) / max(q, 1e-12), 0, 1)) ** (1 / 8)
        return m

    def step_mask(self, dt: float) -> np.ndarray:
        """The mask a propagator applies after a step of length ``dt``: :meth:`mask` itself, or with ``absorber_step``
        set ``mask() ** (dt / absorber_step)`` (the class docstring)."""
        m = self.mask()
        if self.absorber_step is None or float(dt) == float(self.absorber_step):
            return m
        return m ** (float(dt) / float(self.absorber_step))


def keldysh_parameter(field: float, omega: float, ip: float = NEON_IP) -> float:
    """γ = ω√(2I_p)/E₀."""
    return float(omega * np.sqrt(2 * ip) / field)


def quiver_length(field: float, omega: float) -> float:
    """L_Q = E₀/ω², the excursion that bounds the long trajectories."""
    return float(field / omega**2)


__all__ = ["ElectronGrid", "HELIUM_IP", "ModelAtom", "NEON_IP", "NEON_SOFTENING", "POTENTIALS", "gaussian_neon",
           "keldysh_parameter", "quiver_length", "screened_helium", "soft_coulomb"]
