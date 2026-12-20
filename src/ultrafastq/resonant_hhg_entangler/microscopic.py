# SPDX-License-Identifier: MIT
"""From microscopic quantities to the structural couplings κ_c, κ_p.

The resonant comb engine (:func:`.entangled_harmonic_state`) is a
**structural** model: it fixes the symplectic form of the output state —
a coherent displacement of every comb line from the diagonal dressed-state
channel and a rank-one pair matrix ``ξ_qq' = −κ_p² R_eff Ĝ_q Ĝ_q'`` from
the bridge-and-return channel, with the resonance factor ``R_eff``
computed from the pump — and leaves as inputs the **magnitudes** ``κ_c``
(displacement per unit envelope amplitude) and ``κ_p`` (pair amplitude per
unit envelope amplitude) and the relative strengths of the comb lines, the
assumed gain profile ``Ĝ_q`` (a centre and a width in harmonic orders).
Absolute statements ("2.5 dB of joint squeezing") therefore refer to a
chosen ``κ_p`` and a chosen profile, not to a medium.

This module gives the dimensional bridge from microscopic quantities to
those inputs, with every assumption stated and the steps that are *not*
derived here listed in the returned ``missing_steps``.

Atomic units (ħ = e = m_e = 1, 4πε₀ = 1): the vacuum field of a mode of
frequency ω and quantization volume V is ``E_vac = √(2πω/V)`` and the
single-emitter coupling ``g = d E_vac`` for a transition dipole ``d``.
"""

from __future__ import annotations

import numpy as np

STRUCTURAL_SCOPE = (
    "structural model: the symplectic form of the output (rank of the pair "
    "matrix, resonance weighting) is computed; the coupling magnitudes and "
    "the gain profile over the comb are inputs, see microscopic_coupling_estimate"
)


def dipole_coupling_au(dipole_au: float, omega_au: float, mode_volume_au: float) -> float:
    """Single-emitter coupling ``g = d √(2πω/V)`` (a.u.)."""
    return float(dipole_au) * np.sqrt(2.0 * np.pi * float(omega_au) / float(mode_volume_au))


def microscopic_coupling_estimate(
    dipole_au: float,
    n_emitters: float,
    mode_volume_au: float,
    omega_q_au: float,
    interaction_time_au: float,
    intermediate_detuning_au: float,
    coherence_amplitude: float = 1.0,
) -> dict:
    """Dimensional estimate of the structural couplings.

    Parameters
    ----------
    dipole_au : float
        Transition dipole matrix element of the dressed-state transition
        radiating at the harmonic frequency (a.u.).
    n_emitters : float
        Number of emitters radiating coherently into the mode: number
        density × coherence volume (phase-matched region).
    mode_volume_au : float
        Quantization volume of the harmonic mode (focal area × interaction
        length, a.u.³).
    omega_q_au : float
        Harmonic frequency (a.u.).
    interaction_time_au : float
        Interaction time (pulse duration, a.u.).
    intermediate_detuning_au : float
        Energy denominator of the bridge-and-return second-order process
        (mismatch between the harmonic photon and the dressed-state
        transition it bridges; of order the generalized Rabi frequency
        away from the sideband resonance), a.u.
    coherence_amplitude : float
        Magnitude of the dressed-state coherence driving the diagonal
        channel (|⟨σ⟩| ≤ 1/2), dimensionless.

    Returns
    -------
    dict
        ``"g"`` single-emitter coupling, ``"g_collective"`` = √N g,
        ``"kappa_c"`` = √N g T |⟨σ⟩| (displacement per unit Ĝ),
        ``"kappa_p"`` = √N g √(T/Δ_eff) (pair amplitude per unit Ĝ, so that
        ``κ_p² = N g² T/Δ_eff`` is the second-order pair rate × time),
        ``"assumptions"`` and ``"missing_steps"``.

    Notes
    -----
    Diagonal channel: a dipole coherence ⟨σ⟩ oscillating at the harmonic
    frequency drives the mode linearly, ``α_q = −i √N g T ⟨σ⟩ Ĝ_q``; the
    √N is the coherent (phase-matched) sum over emitters.  Bridge channel:
    emission of photon q with a transition |+⟩→|−⟩ followed by emission of
    q' returning |−⟩→|+⟩ is a second-order process with effective pair
    Hamiltonian ``(g_q g_q'/Δ_eff) a_q† a_q'† σ_{++} + h.c.`` per emitter;
    coherently over N emitters and integrated over T it gives the pair
    amplitude ``ξ_qq' ≈ N g_q g_q' T/Δ_eff``, i.e. ``κ_p² Ĝ_q Ĝ_q'`` with
    the envelope factors absorbed into Ĝ.
    """
    g = dipole_coupling_au(dipole_au, omega_q_au, mode_volume_au)
    g_coll = np.sqrt(float(n_emitters)) * g
    T = float(interaction_time_au)
    d_eff = float(intermediate_detuning_au)
    if d_eff <= 0:
        raise ValueError("intermediate_detuning_au must be positive")
    kappa_c = g_coll * T * float(coherence_amplitude)
    kappa_p = g_coll * np.sqrt(T / d_eff)
    return {
        "g": float(g),
        "g_collective": float(g_coll),
        "kappa_c": float(kappa_c),
        "kappa_p": float(kappa_p),
        "pair_rate_x_time": float(kappa_p**2),
        "units": "atomic units; kappa_c and kappa_p dimensionless",
        "assumptions": [
            "single harmonic mode per comb line with quantization volume V (plane-wave normalization)",
            "coherent (phase-matched) emission from N emitters inside the coherence volume: amplitudes add as sqrt(N) for the linear channel and as N for the pair rate",
            "second-order (adiabatic-elimination) bridge channel with a constant energy denominator Delta_eff over the pulse",
            "dressed-state populations and coherences treated as constant magnitudes over the interaction time",
        ],
        "missing_steps": [
            "the dressed-state master equation of the emitter (populations, coherences, dephasing) that fixes coherence_amplitude and the actual intermediate propagator instead of 1/Delta_eff",
            "the relative strengths of the comb lines Ĝ_q from a dipole calculation (the engine assumes a gain profile: the Fourier amplitude of the pump envelope's shape on a scale of gain_width harmonic orders around gain_center)",
            "propagation and phase matching (which emitters add coherently; absorption; Gouy and dipole phases) beyond the coherence-volume count N",
            "saturation and depletion of the dressed-state populations at high pair rates",
        ],
        "scope": STRUCTURAL_SCOPE,
    }


def illustrative_gas_jet_couplings() -> dict:
    """Worked example (order-of-magnitude, documented in the SM): d = 1 a.u.,
    harmonic 15 of 800 nm (ω = 0.855 a.u.), focal area (10 µm)² × 1 mm
    interaction length, density 10¹⁸ cm⁻³, 30 fs, Δ_eff = 0.01 a.u."""
    a0_cm = 5.29177e-9
    area_au = (10e-4 / a0_cm) ** 2          # (10 µm)² in a0²
    length_au = 0.1 / a0_cm                  # 1 mm in a0
    V = area_au * length_au
    n_cm3 = 1e18
    N = n_cm3 * (10e-4) ** 2 * 0.1           # emitters in the focal volume (cm³)
    T = 30e-15 / 2.4189e-17
    return microscopic_coupling_estimate(1.0, N, V, 15 * 0.05695, T, 0.01,
                                         coherence_amplitude=0.5)
