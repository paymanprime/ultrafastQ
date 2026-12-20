# SPDX-License-Identifier: MIT
"""Nuclear cavity dynamics on the open-system core: Rabi oscillations of a collective excitation in the strong-coupling
regime, electromagnetically induced transparency between a superradiant and a subradiant nuclear ensemble coupled by the
cavity field (Röhlsberger et al. 2012), and storage/retrieval (a quantum memory) by switching the coupling."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..open_systems import LindbladGenerator, evolve


def _single_excitation_generator(n_ensembles: int, couplings, kappa: float, gamma: float, detunings=None, t_dependence: Optional[Callable] = None,
                                 exchange=None, cavity_detuning: float = 0.0):
    """Basis |G>, |E_1>, ..., |E_n>, |1_c>: one mode coupled to n collective nuclear excitations; ``exchange`` (n x n,
    real symmetric) adds direct couplings between the excitations, ``cavity_detuning`` the mode's detuning."""
    d = n_ensembles + 2
    dets = np.zeros(n_ensembles) if detunings is None else np.asarray(detunings, float)
    J = np.zeros((n_ensembles, n_ensembles)) if exchange is None else np.asarray(exchange, float)

    def h(t):
        H = np.zeros((d, d), dtype=complex)
        scale = 1.0 if t_dependence is None else float(t_dependence(t))
        H[d - 1, d - 1] = float(cavity_detuning)
        for k in range(n_ensembles):
            H[1 + k, 1 + k] = dets[k]
            H[1 + k, d - 1] = H[d - 1, 1 + k] = float(couplings[k]) * (scale if k == 0 else 1.0)
            for m in range(n_ensembles):
                if m != k:
                    H[1 + k, 1 + m] = J[k, m]
        return H

    c_ops = []
    for k in range(n_ensembles):
        L = np.zeros((d, d), dtype=complex)
        L[0, 1 + k] = 1.0
        c_ops.append(np.sqrt(gamma) * L)
    Lc = np.zeros((d, d), dtype=complex)
    Lc[0, d - 1] = 1.0
    c_ops.append(np.sqrt(kappa) * Lc)
    return LindbladGenerator(h, tuple(c_ops), dims=(d,))


def nuclear_rabi_oscillations(n_nuclei: float, g: float, kappa: float, gamma: float, t: np.ndarray) -> dict:
    """Population of the collective excitation prepared at t = 0: damped oscillations at Ω ≈ 2 g√N when 2g√N exceeds
    (κ − γ)/2 (strong coupling), monotone superradiant decay otherwise (Haber 2017)."""
    gN = float(g) * np.sqrt(float(n_nuclei))
    gen = _single_excitation_generator(1, [gN], kappa, gamma)
    psi0 = np.array([0.0, 1.0, 0.0], dtype=complex)
    pe = np.zeros((3, 3), dtype=complex)
    pe[1, 1] = 1.0
    res = evolve(gen, psi0, t, backend="superoperator", observables={"pe": pe})
    pop = np.real(res.expect["pe"])
    strong = 2.0 * gN > 0.5 * abs(float(kappa) - float(gamma))
    minima = np.nonzero((pop[1:-1] < pop[:-2]) & (pop[1:-1] < pop[2:]))[0]
    return {"t": np.asarray(t, float), "population": pop, "strong_coupling": bool(strong), "rabi_frequency": 2.0 * gN,
            "n_oscillation_minima": int(minima.size)}


def nuclear_eit_spectrum(n_nuclei: float, g: float, kappa: float, gamma: float, control_coupling: float, detunings: np.ndarray,
                         taus: Optional[np.ndarray] = None, *, node_coupling: float = 0.0, node_detuning: float = 0.0,
                         cavity_detuning: float = 0.0, external_coupling: Optional[float] = None) -> dict:
    """Electromagnetically induced transparency with two nuclear ensembles in a thin-film cavity (Röhlsberger, Wille,
    Schlage & Sahoo, Nature 482, 199 (2012)).

    Ensemble 1 sits at an antinode of the probed cavity mode and couples to it collectively with g√N (superradiant);
    ensemble 2 sits at a node, where that mode's field vanishes (``node_coupling`` = 0), so it stays subradiant; the
    cavity field couples the two ensembles radiatively with ``control_coupling`` Ω, the control field of the effective
    three-level (Λ) scheme with two degenerate excited levels.  In a single-mode model that coupling would be the rank-one
    product g₁g₂ of the probed mode, which vanishes at the node, and with any ``node_coupling`` and Ω = 0 the second
    ensemble only adds to the superradiant state: the response is that of one ensemble with coupling √(g²N + g₂²) and no
    window opens.  Ω therefore stands for the part of the cavity-mediated coupling carried by the cavity's other modes,
    whose field does not vanish at the node (few-mode theory: Lentrodt, Heeg, Keitel & Evers, Phys. Rev. Research 2,
    023396 (2020); multimode signatures of multi-layer cavities: Lentrodt, Diekmann, Keitel & Evers, Phys. Rev. Lett.
    130, 263602 (2023)); it is an input here, not computed from a layer structure.  ``node_detuning`` places ensemble 2's
    resonance (a Lamb shift of its own), ``cavity_detuning`` the probed mode (ω_mode − ω_nuclear, the mode minus the
    nuclear resonance: the opposite sign of ``NuclearCavity.delta_c``), and ``external_coupling`` κ_R is the mode's
    decay rate into the probed port (default κ/2: critical coupling, the empty cavity does not reflect at its resonance).

    All rates in units of the detunings.  Returns, over ``detunings`` Δ (probe minus nuclear resonance), without (Ω = 0)
    and with the control coupling:

    * ``absorption_*``: the nuclear absorption of the probed field, −Im Σ(Δ), with Σ = vᵀ(Δ − H_n)⁻¹v the ensembles'
      self-energy of the mode (v the couplings to the mode, H_n the nuclear block of the effective non-Hermitian
      Hamiltonian): a Lorentzian of width γ without control, with the EIT dip at ensemble 2's resonance with it;
    * ``reflectivity_*``: |1 − iκ_R G_cc(Δ)|², G_cc = ⟨1_c|(Δ − H_eff)⁻¹|1_c⟩ (input-output), and
      ``reflectivity_empty_cavity``; the superradiant line of width ``superradiant_width`` and, with control, its window;
    * ``mode_response_*``: −Im G_cc, the mode's own spectral response;
    * ``transparency``: 1 − A_with/A_without at Δ = ``node_detuning``, the suppression of the medium's absorption,
      equal to 4Ω²/(γ² + 4Ω²) for degenerate ensembles with ``node_coupling`` = 0, and ``dip_at_resonance``
      (A_with < A_without there);
    * ``reflection_transparency``: 1 − |r_with − r_empty|²/|r_without − r_empty|² at the same Δ, the part of the
      nuclear reflection removed by the window, equal to 1 − [C_Ω(1 + C₀)/(C₀(1 + C_Ω))]² with C_Ω = Γ_SR γ/(γ² + 4Ω²)
      and Γ_SR = 4g²N/κ for degenerate ensembles at the mode's resonance, and ``reflectivity_window`` (it is > 0).

    The medium's absorption has the natural width γ, the reflected line the superradiant width; for an ensemble 2
    detuned outside γ the two measures can differ in sign. The window is an EIT window while 2Ω is below the
    superradiant width and splits into an Autler–Townes doublet at ±Ω beyond. The function computes spectra only:
    ``taus``, kept so that calls passing it by position still bind, is refused unless it is ``None``.

"""
    if taus is not None:
        raise ValueError("nuclear_eit_spectrum computes spectra over the detunings, not time spectra: taus is not "
                         "used; leave it out (the time response is not modelled by this function)")
    gN = float(g) * np.sqrt(float(n_nuclei))
    kap = float(kappa)
    kr = 0.5 * kap if external_coupling is None else float(external_coupling)
    dets = np.asarray(detunings, float)
    d2 = float(node_detuning)

    def h_eff(omega):
        gen = _single_excitation_generator(2, [gN, float(node_coupling)], kap, gamma, detunings=[0.0, d2],
                                           exchange=[[0.0, float(omega)], [float(omega), 0.0]], cavity_detuning=cavity_detuning)
        return gen.effective_hamiltonian(0.0)[1:, 1:]                      # |E1>, |E2>, |1_c>

    def self_energy(H, x):
        v = H[:2, 2]
        return complex(H[2, :2] @ np.linalg.solve(x * np.eye(2) - H[:2, :2], v))

    def empty_amplitude(x):
        return 1.0 - 1j * kr / (x - float(cavity_detuning) + 0.5j * kap)

    def spectra(omega):
        H = h_eff(omega)
        A, S, R = [], [], []
        for x in dets:
            g_cc = complex(np.linalg.inv(x * np.eye(3) - H)[2, 2])
            A.append(-self_energy(H, x).imag)
            S.append(-g_cc.imag)
            R.append(abs(1.0 - 1j * kr * g_cc) ** 2)
        r_nuclear = 1.0 - 1j * kr * complex(np.linalg.inv(d2 * np.eye(3) - H)[2, 2]) - empty_amplitude(d2)
        return np.array(A), np.array(S), np.array(R), -self_energy(H, d2).imag, abs(r_nuclear) ** 2

    A0, S0, R0, a0, n0 = spectra(0.0)
    A1, S1, R1, a1, n1 = spectra(float(control_coupling))
    width = float(gamma) + gN**2 * kap / (float(cavity_detuning) ** 2 + 0.25 * kap**2)
    refl_tr = float(1.0 - n1 / max(n0, 1e-300))
    return {"detunings": dets, "absorption_without_control": A0, "absorption_with_control": A1,
            "reflectivity_without_control": R0, "reflectivity_with_control": R1,
            "reflectivity_empty_cavity": np.abs(empty_amplitude(dets)) ** 2,
            "mode_response_without_control": S0, "mode_response_with_control": S1,
            "transparency": float(1.0 - a1 / max(a0, 1e-300)), "dip_at_resonance": bool(a1 < a0),
            "reflection_transparency": refl_tr, "reflectivity_window": bool(refl_tr > 0), "superradiant_width": float(width)}


def nuclear_memory(n_nuclei: float, g: float, kappa: float, gamma: float, t: np.ndarray, *, store_at: float, retrieve_at: float) -> dict:
    """Storage and retrieval: the coupling of ensemble 1 to the mode is switched off between ``store_at`` and
    ``retrieve_at`` (Bocklage 2024), so an excitation prepared in the mode is caught by the nuclei, held, and released."""
    gN = float(g) * np.sqrt(float(n_nuclei))

    def gate(tt):
        return 0.0 if store_at <= tt < retrieve_at else 1.0

    gen = _single_excitation_generator(1, [gN], kappa, gamma, t_dependence=gate)
    psi0 = np.array([0.0, 0.0, 1.0], dtype=complex)                       # one photon in the mode
    pe = np.zeros((3, 3), dtype=complex)
    pe[1, 1] = 1.0
    pc = np.zeros((3, 3), dtype=complex)
    pc[2, 2] = 1.0
    res = evolve(gen, psi0, t, backend="superoperator", observables={"nuclear": pe, "mode": pc})
    nuc, mode = np.real(res.expect["nuclear"]), np.real(res.expect["mode"])
    tt = np.asarray(t, float)
    held = nuc[(tt >= store_at) & (tt < retrieve_at)]
    return {"t": tt, "nuclear_population": nuc, "mode_population": mode, "held_population": held,
            "retention": float(held[-1] / max(held[0], 1e-300)) if held.size > 1 else float("nan"),
            "retrieved": bool(mode[tt >= retrieve_at].max() > mode[(tt >= store_at) & (tt < retrieve_at)].max()) if np.any(tt >= retrieve_at) else False}


__all__ = ["nuclear_rabi_oscillations", "nuclear_eit_spectrum", "nuclear_memory"]
