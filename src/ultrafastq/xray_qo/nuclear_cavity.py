# SPDX-License-Identifier: MIT
"""Nuclear thin-film cavity QED on the open-system core: collective Lamb shift and superradiance from the few-mode
model, checked against the adiabatic-elimination formulas of :class:`NuclearCavity`."""

from __future__ import annotations

import numpy as np

from ..open_systems import LindbladGenerator
from .nuclear import NuclearCavity


def single_excitation_eigenvalue(gen: LindbladGenerator, nuclear_index: int = 1) -> complex:
    """Eigenvalue of the effective non-Hermitian Hamiltonian with the largest weight on the nuclear excitation:
    its real part is the shifted frequency, minus twice its imaginary part the total decay rate."""
    H_eff = gen.effective_hamiltonian(0.0)
    sub = H_eff[1:, 1:]                                   # drop the ground state (it does not couple)
    w, v = np.linalg.eig(sub)
    k = int(np.argmax(np.abs(v[nuclear_index - 1, :]) ** 2))
    return complex(w[k])


def nuclear_cavity_generator(n_nuclei: int, g: float, kappa: float, delta_c: float = 0.0,
                             gamma: float = 1.0) -> LindbladGenerator:
    """Single-excitation model of a collective nuclear excitation coupled to one lossy mode (basis |G>, |E>, |1_c>);
    ``delta_c`` = ω_nuclear − ω_mode, the convention of :class:`NuclearCavity`."""
    d = 3
    H = np.zeros((d, d), dtype=complex)
    gN = np.sqrt(float(n_nuclei)) * float(g)
    H[2, 2] = -float(delta_c)
    H[1, 2] = H[2, 1] = gN
    L1 = np.zeros((d, d), dtype=complex)
    L1[0, 1] = 1.0
    L2 = np.zeros((d, d), dtype=complex)
    L2[0, 2] = 1.0
    return LindbladGenerator(H, (np.sqrt(gamma) * L1, np.sqrt(kappa) * L2), dims=(d,))


def collective_lamb_shift(n_nuclei: int, g: float, kappa: float, delta_c: float = 0.0, gamma: float = 1.0) -> dict:
    """Collective Lamb shift and superradiant width of a collective nuclear excitation coupled to one lossy mode,
    from the full single-excitation model, with the adiabatic-elimination values alongside.  ``delta_c`` =
    ω_nuclear − ω_mode: a mode below the nuclear transition shifts the line up (a positive shift), the sign the
    eigenvalue of the model fixes for the formula of :class:`NuclearCavity`."""
    gN = np.sqrt(float(n_nuclei)) * float(g)
    gen = nuclear_cavity_generator(n_nuclei, g, kappa, delta_c, gamma)
    lam = single_excitation_eigenvalue(gen)
    shift = float(np.real(lam))
    width = float(-2.0 * np.imag(lam))
    adiabatic = NuclearCavity(n_nuclei=n_nuclei, g=g, kappa=kappa, delta_c=delta_c, gamma=gamma)
    return {"collective_lamb_shift": shift, "total_width": width, "superradiant_width": width - float(gamma),
            "adiabatic_lamb_shift": adiabatic.collective_lamb_shift, "adiabatic_width": adiabatic.total_linewidth,
            "strong_coupling": bool(2.0 * gN > 0.5 * (kappa + gamma)),
            "scope": "single-excitation few-mode model; the adiabatic values hold for kappa >> g sqrt(N)"}


__all__ = ["single_excitation_eigenvalue", "nuclear_cavity_generator", "collective_lamb_shift"]
