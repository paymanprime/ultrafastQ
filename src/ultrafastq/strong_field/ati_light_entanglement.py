# SPDX-License-Identifier: MIT
"""Entanglement between the driving light and the photoelectron after above-threshold ionization (Rivera-Dean,
Stammer, Maxwell, Lamprou, Tzallas, Lewenstein & Ciappina, 'Light-matter entanglement after above-threshold
ionization processes in atoms', Phys. Rev. A 106, 063705 (2022)).

After ionization the joint state is a superposition over final electron momenta p, each correlated with its own
coherent state of the driving mode, |Ψ⟩ = Σ_p c(p)|p⟩ ⊗ |α + δ(p)⟩.  The displacement δ(p) has two origins in the
reference's picture: energy conservation — reaching momentum p takes n(p) = (p²/2 + I_p + U_p)/ω driver photons, which
shifts a strong coherent state by about −n(p)/2|α| — and the electron's current, which radiates into the mode with a
sign set by the emission direction and makes electrons going opposite ways leave the light in different states.

Because the joint state is pure, the entanglement is the entropy of the reduced light state, a mixture of coherent
states whose eigenvalues are those of the Gram matrix √(w_i w_j)⟨α+δ_i|α+δ_j⟩.  For the reference's two-direction
characterization the light is left in one of two coherent states with weights w_±, an effective qubit whose entropy
has a closed form.  The entanglement vanishes as the displacements shrink — a classical, undepleted driver — and
reaches ln 2 for balanced emission into distinguishable light states."""

from __future__ import annotations

import numpy as np


def absorbed_photons(momentum, ionization_potential: float = 0.5, ponderomotive: float = 0.5, omega: float = 0.057):
    """n(p) = (p²/2 + I_p + U_p)/ω, the photons an electron of final momentum p has taken from the driver."""
    p = np.asarray(momentum, float)
    return (p**2 / 2 + float(ionization_potential) + float(ponderomotive)) / float(omega)


def light_displacements(momentum, amplitude: float, *, current_coupling: float = 0.0,
                        ionization_potential: float = 0.5, ponderomotive: float = 0.5, omega: float = 0.057):
    """δ(p) = −n(p)/2|α| from photon absorption plus i·κ·p from the electron's current, odd in the direction."""
    p = np.asarray(momentum, float)
    energy = -absorbed_photons(p, ionization_potential, ponderomotive, omega) / (2 * float(amplitude))
    return energy + 1j * float(current_coupling) * p


def coherent_overlap(a, b) -> np.ndarray:
    """⟨a|b⟩ = exp(−|a|²/2 − |b|²/2 + a*b) for coherent states."""
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    return np.exp(-0.5 * np.abs(a) ** 2 - 0.5 * np.abs(b) ** 2 + np.conj(a) * b)


def entanglement_entropy(weights, displacements) -> dict:
    """Von Neumann entropy (nats) of the reduced light state Σ w_i|δ_i⟩⟨δ_i|, from its Gram matrix.  The common
    coherent amplitude drops out of every overlap's modulus, so only the displacements enter."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    d = np.asarray(displacements, complex)
    g = np.sqrt(np.outer(w, w)) * coherent_overlap(d[:, None], d[None, :])
    lam = np.linalg.eigvalsh(0.5 * (g + g.conj().T))
    lam = lam[lam > 1e-15]
    return {"entropy": float(-np.sum(lam * np.log(lam))), "purity": float(np.sum(lam**2))}


def two_direction_entropy(weight_forward: float, delta_forward: complex, delta_backward: complex) -> float:
    """Closed form for light left in one of two coherent states: eigenvalues ½(1 ± √(1 − 4w₊w₋(1 − |⟨δ₊|δ₋⟩|²)))."""
    wp = float(weight_forward)
    wm = 1 - wp
    ov2 = float(abs(coherent_overlap(delta_forward, delta_backward)) ** 2)
    root = np.sqrt(max(1 - 4 * wp * wm * (1 - ov2), 0.0))
    lam = np.array([0.5 * (1 + root), 0.5 * (1 - root)])
    lam = lam[lam > 1e-15]
    return float(-np.sum(lam * np.log(lam)))


def ati_weights(momentum, *, width: float = 1.0, asymmetry: float = 0.0):
    """A smooth model photoelectron distribution over momentum, with an optional forward–backward asymmetry."""
    p = np.asarray(momentum, float)
    w = np.exp(-(p**2) / (2 * float(width) ** 2)) * (1 + float(asymmetry) * np.tanh(p))
    return w / w.sum()


__all__ = ["absorbed_photons", "ati_weights", "coherent_overlap", "entanglement_entropy", "light_displacements",
           "two_direction_entropy"]


A0_M = 5.29177210903e-11          # Bohr radius (m)
HBAR_OMEGA_J_AT_1NM = 1.98644586e-16  # photon energy at 1 nm (J); scales as 1/wavelength


def mode_coupling(omega: float, mode_volume_au: float) -> float:
    """Physical current coupling κ of an electron to one quantized mode of frequency ω and volume V (atomic units).

    The minimal coupling p·A/c with the single-photon vector potential A₁/c = √(2π/ωV) displaces the mode by
    δ = −i√(2π/ωV) ∫p(t)e^{iωt}dt; an electron leaving with drift momentum p contributes |∫p e^{iωt}dt| ≈ |p|/ω, so
    δ = iκp with κ = √(2π/(ω³V)), the coupling of :func:`light_displacements`."""
    return float(np.sqrt(2 * np.pi / (float(omega) ** 3 * float(mode_volume_au))))


def driver_amplitude(pulse_energy_joule: float, wavelength_nm: float) -> float:
    """|α| = √N for a single-mode coherent driver of the given pulse energy."""
    photon = HBAR_OMEGA_J_AT_1NM / float(wavelength_nm)
    return float(np.sqrt(float(pulse_energy_joule) / photon))


def physical_entanglement(mode_edge_m: float, *, wavelength_nm: float = 800.0, pulse_energy_joule: float = 1e-5,
                          momentum: float = 1.0, ionization_potential: float = 0.5, electrons: float = 1.0) -> dict:
    """Light–electron entanglement at physical couplings for electrons leaving in opposite directions with momentum
    ``momentum`` (a.u.): the displacements from the current (κ of :func:`mode_coupling` for a cubic mode of edge
    ``mode_edge_m``) and from photon absorption (|α| from the pulse energy), the per-electron entropy, and the
    entropy of the light against ``electrons`` independent electrons, whose displacements add with random signs so
    that the light state is a mixture spread over √N_e|Δ|; ln 2 is the upper bound for one electron."""
    omega = 45.5634 / float(wavelength_nm)
    volume = (float(mode_edge_m) / A0_M) ** 3
    kappa = mode_coupling(omega, volume)
    alpha = driver_amplitude(pulse_energy_joule, wavelength_nm)
    up = 0.0
    d_plus = light_displacements(float(momentum), alpha, current_coupling=kappa, ionization_potential=ionization_potential,
                                 ponderomotive=up, omega=omega)
    d_minus = light_displacements(-float(momentum), alpha, current_coupling=kappa, ionization_potential=ionization_potential,
                                  ponderomotive=up, omega=omega)
    delta = abs(complex(d_plus) - complex(d_minus))
    s1 = two_direction_entropy(0.5, complex(d_plus), complex(d_minus))
    # N_e electrons: the light is displaced by a sum of ±Δ/2 terms; for small spread the entropy of the resulting
    # mixture of coherent states is that of a thermal-like spread with mean photon number N_e Δ²/4
    nbar = float(electrons) * delta**2 / 4
    s_many = float((nbar + 1) * np.log(nbar + 1) - nbar * np.log(nbar)) if nbar > 0 else 0.0
    return {"omega": omega, "mode_volume_au": volume, "kappa": kappa, "alpha": alpha, "delta": delta,
            "entropy_one_electron": float(s1), "entropy_many_electrons": s_many, "bound": float(np.log(2))}
