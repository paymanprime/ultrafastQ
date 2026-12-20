# SPDX-License-Identifier: MIT
"""QED conditioning framework: displaced states, cat generation, entanglement.

Implements the core operations of the ICFO–FORTH quantum-state-engineering
program (Lewenstein et al., Nat. Phys. 2021; Stammer et al., PRX Quantum 4,
010201 (2023)):

* The strong-field interaction **displaces** the driving mode's coherent
  state, ``|α⟩ → |α + δα⟩``, with ``δα`` set by the time-integrated dipole
  response (here a user-supplied or model-derived complex shift).
* **Conditioning on HHG** (projecting on "harmonics emitted") transforms the
  fundamental into a coherent-state superposition ``|α + δα⟩ − ξ|α⟩`` — an
  optical cat/kitten state for appropriate ``δα``.
* The joint fundamental–harmonic state is an **entangled coherent state**;
  for two modes ``|α₊⟩|β₊⟩ + |α₋⟩|β₋⟩`` the entanglement entropy has a
  closed form through the coherent-state overlaps, providing an analytic
  test anchor.

All states here are finite superpositions of coherent states, for which all
inner products are analytic — no Fock truncation is required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def coherent_overlap(a: complex, b: complex) -> complex:
    """Inner product ``⟨a|b⟩ = exp(−|a|²/2 − |b|²/2 + a* b)``."""
    return np.exp(-0.5 * abs(a) ** 2 - 0.5 * abs(b) ** 2 + np.conj(a) * b)


@dataclass
class CoherentSuperposition:
    """A normalized superposition ``Σ cᵢ |αᵢ⟩`` of coherent states.

    Parameters
    ----------
    amplitudes : sequence of complex
        Coherent amplitudes ``αᵢ``.
    coeffs : sequence of complex
        Unnormalized coefficients ``cᵢ``; normalization is handled
        internally through the Gram matrix of overlaps.
    """

    amplitudes: Sequence[complex]
    coeffs: Sequence[complex]

    def __post_init__(self):
        self.amplitudes = np.asarray(self.amplitudes, dtype=complex)
        self.coeffs = np.asarray(self.coeffs, dtype=complex)
        if self.amplitudes.shape != self.coeffs.shape:
            raise ValueError("amplitudes and coeffs must have equal length")

    @property
    def gram(self) -> np.ndarray:
        """Gram matrix ``Gᵢⱼ = ⟨αᵢ|αⱼ⟩``."""
        a = self.amplitudes
        return np.array(
            [[coherent_overlap(ai, aj) for aj in a] for ai in a]
        )

    @property
    def norm2(self) -> float:
        """Squared norm ``Σᵢⱼ cᵢ* cⱼ ⟨αᵢ|αⱼ⟩``."""
        c = self.coeffs
        return float(np.real(np.conj(c) @ self.gram @ c))

    def mean_photon_number(self) -> float:
        """``⟨n⟩ = Σᵢⱼ cᵢ* cⱼ αᵢ* αⱼ ⟨αᵢ|αⱼ⟩ / ‖ψ‖²``."""
        a, c = self.amplitudes, self.coeffs
        num = 0.0 + 0.0j
        for i in range(len(a)):
            for j in range(len(a)):
                num += (
                    np.conj(c[i]) * c[j] * np.conj(a[i]) * a[j]
                    * coherent_overlap(a[i], a[j])
                )
        return float(np.real(num) / self.norm2)

    def wigner(self, x: np.ndarray, p: np.ndarray, *, indexing: str = "xy") -> np.ndarray:
        """Wigner function of the superposition on a quadrature grid
        (``indexing="xy"``, the default: rows p, columns x, as the Gaussian
        core; ``"ij"``: rows x, columns p).

        Uses the closed form for ``⟨αᵢ| ↔ |αⱼ⟩`` cross-Wigner terms:

        ``Wᵢⱼ(β) = (1/π) exp(−2|β−(αᵢ+αⱼ)/2|²) exp(cross phase) ⟨αᵢ|αⱼ⟩·χ``

        assembled numerically; integrates to 1 on a sufficiently large grid.
        """
        X, P = np.meshgrid(x, p, indexing=indexing)
        beta = (X + 1j * P) / np.sqrt(2)
        a, c = self.amplitudes, self.coeffs
        W = np.zeros_like(X, dtype=complex)
        # Cross-Wigner of |aᵢ⟩⟨aⱼ| from the displaced-parity representation,
        # exact for arbitrary complex amplitudes (validated to machine
        # precision against the closed-form cat-state Wigner and against
        # the diagonal coherent-state Gaussian):
        # ⟨aᵢ|Π(β)|aⱼ⟩-form → W_ij(β) = (1/π) e^{−|aᵢ|²/2 − |aⱼ|²/2}
        #                     × exp(2β* aⱼ + 2 aᵢ* β − aᵢ* aⱼ − 2|β|²)
        for i in range(len(a)):
            for j in range(len(a)):
                ai, aj = a[i], a[j]
                W += (
                    (1.0 / np.pi)
                    * np.conj(c[i]) * c[j]
                    * np.exp(-0.5 * abs(ai) ** 2 - 0.5 * abs(aj) ** 2)
                    * np.exp(
                        2.0 * np.conj(beta) * aj
                        + 2.0 * np.conj(ai) * beta
                        - np.conj(ai) * aj
                        - 2.0 * np.abs(beta) ** 2
                    )
                )
        return np.real(W) / self.norm2


def hhg_displacement(
    alpha: complex,
    delta_alpha: complex,
) -> CoherentSuperposition:
    """Unconditioned post-HHG state of the fundamental: ``|α + δα⟩``.

    The strong-field interaction acts (in the semiclassical back-action
    limit) as a displacement ``D(δα)`` on the driver — the "shifted coherent
    state" that IR photon-counting experiments detect (Tsatrafyllis et al.,
    2017).

    Parameters
    ----------
    alpha : complex
        Input coherent amplitude.
    delta_alpha : complex
        Interaction-induced shift, proportional to the time-integrated
        dipole expectation value in the mode's spectral window.
    """
    return CoherentSuperposition([alpha + delta_alpha], [1.0])


def conditioned_cat(
    alpha: complex,
    delta_alpha: complex,
) -> CoherentSuperposition:
    """Fundamental-mode state conditioned on harmonic emission.

    Projecting the joint state onto "HHG happened" yields (Lewenstein et
    al. 2021, Eq. (4)-type structure)

    ``|ψ⟩ ∝ |α + δα⟩ − ⟨α|α + δα⟩ |α⟩``,

    i.e. the displaced state minus its overlap with the unshifted reference —
    a coherent-state superposition ("kitten" for small ``|δα|``, approaching
    an orthogonal cat as ``|δα|`` grows).

    Returns
    -------
    CoherentSuperposition
        Two-component superposition; use ``.wigner`` to inspect the
        interference fringes and negativity.
    """
    xi = coherent_overlap(alpha, alpha + delta_alpha)
    return CoherentSuperposition(
        [alpha + delta_alpha, alpha], [1.0, -xi]
    )


def entangled_coherent_entropy(
    a_plus: complex,
    a_minus: complex,
    b_plus: complex,
    b_minus: complex,
    c_plus: complex = 1.0,
    c_minus: complex = 1.0,
) -> float:
    """Entanglement entropy of ``c₊|a₊⟩|b₊⟩ + c₋|a₋⟩|b₋⟩``.

    The reduced state of mode A lives in the 2D span of ``|a₊⟩, |a₋⟩``; the
    entropy follows analytically from the overlaps

    ``s_A = ⟨a₊|a₋⟩``, ``s_B = ⟨b₊|b₋⟩``.

    This is the canonical model for fundamental–harmonic entanglement after
    HHG (Stammer et al. 2022): the joint state is a two-branch entangled
    coherent state, and its entanglement vanishes when either pair of
    branches coincides (product-state limit — an analytic test anchor).

    Returns
    -------
    float
        Von Neumann entropy of the reduced state, in bits (log base 2).
        0 for product states; → 1 for maximally entangled orthogonal
        branches with equal weights.
    """
    sA = coherent_overlap(a_plus, a_minus)
    sB = coherent_overlap(b_plus, b_minus)
    cp, cm = complex(c_plus), complex(c_minus)
    # Norm of the joint state
    N2 = (
        abs(cp) ** 2
        + abs(cm) ** 2
        + 2.0 * np.real(np.conj(cp) * cm * sA * sB)
    )
    # Reduced density matrix of A in the (nonorthogonal) branch basis:
    # ρ_A = (1/N²) [ |c₊|² |a₊⟩⟨a₊| + |c₋|² |a₋⟩⟨a₋|
    #              + c₊c₋* s_B* |a₊⟩⟨a₋| + c.c. ]
    # Diagonalize in an orthonormalized 2D basis via the Gram matrix.
    G = np.array([[1.0, sA], [np.conj(sA), 1.0]], dtype=complex)
    C = np.array(
        [
            [abs(cp) ** 2, cp * np.conj(cm) * np.conj(sB)],
            [np.conj(cp) * cm * sB, abs(cm) ** 2],
        ],
        dtype=complex,
    ) / N2
    # Eigenvalues of ρ_A = eigenvalues of C·G (representation in
    # nonorthogonal basis: ρ = Σ C_ij |a_i⟩⟨a_j| ⇒ spectrum of C G).
    evals = np.linalg.eigvals(C @ G)
    evals = np.real(evals)
    evals = np.clip(evals, 0.0, 1.0)
    evals = evals / evals.sum()
    ent = 0.0
    for lam in evals:
        if lam > 1e-14:
            ent -= lam * np.log2(lam)
    return float(ent)


def displacement_from_dipole(
    dipole_t: np.ndarray,
    t: np.ndarray,
    omega_mode: float,
    coupling: float = 1.0,
) -> complex:
    """Mode displacement ``δα`` from a time-dependent dipole expectation.

    ``δα = −i g ∫ dt ⟨d(t)⟩ e^{iω t}`` — the spectral component of the
    dipole at the mode frequency sets the coherent shift of that mode
    (Stammer et al., PRX Quantum 2023, displacement-operator picture).

    Parameters
    ----------
    dipole_t : numpy.ndarray
        Real dipole expectation value ``⟨d(t)⟩`` on grid ``t`` (a.u.).
    t : numpy.ndarray
        Time grid (a.u.).
    omega_mode : float
        Frequency of the field mode being displaced (a.u.).
    coupling : float
        Mode coupling constant ``g`` (absorbs quantization volume; set by
        the experimental geometry, default 1 for relative studies).

    Returns
    -------
    complex
        The displacement ``δα`` of the mode.
    """
    integrand = dipole_t * np.exp(1j * omega_mode * t)
    return complex(-1j * coupling * np.trapezoid(integrand, t))
