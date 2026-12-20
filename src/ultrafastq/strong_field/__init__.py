# SPDX-License-Identifier: MIT
"""Strong-field readout protocols on the cores: the IR photon-counting spectrometer (a depleted driver in the displaced
frame of the hybrid core) and compound-Poisson electron counting on the ensemble core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
from scipy.stats import poisson

from ..capability import Capability, CostModel


@dataclass(frozen=True)
class DepletedDriver:
    """A coherent driver |α⟩ in the mode that drives a two-level emitter (no classical drive, constant coupling switched
    on at t = 0): in the displaced frame the emitter sees the classical field 2g Re(α e^{−iωt}) plus the quantum
    fluctuations, and the lab-frame photon distribution of the driver after the interaction is read back through the
    frame transform (Gonoskov 2016; Tsatrafyllis 2017).  The lab Hamiltonian is static, so its energy is conserved and
    reported as the check of the frame bookkeeping."""

    alpha: complex = 3.0
    g: float = 0.02
    delta: float = 1.2
    omega_c: float = 1.0
    n_cycles: float = 4.0
    pts_per_cycle: int = 80
    n_fock: int = 48

    def run(self) -> dict:
        from ..hybrid import (
            FieldSpec,
            Frame,
            FrameTransform,
            HybridGenerator,
            HybridState,
            MatterSpec,
            field_operators,
            propagate,
        )
        from ..hybrid.sources import SX, SZ
        T = self.n_cycles * 2 * np.pi
        t = np.linspace(0.0, T, int(self.n_cycles * self.pts_per_cycle) + 1)
        a, ad = field_operators(self.n_fock)
        al = complex(self.alpha)

        def h_matter(tt):                              # the classical part of the driver, in the displaced frame (constant g:
            return 0.5 * self.delta * SZ + 2.0 * self.g * np.real(al * np.exp(-1j * self.omega_c * tt)) * SX   # the lab H is static)

        gen = HybridGenerator(MatterSpec.two_level(self.delta), FieldSpec(dims=(self.n_fock,), frame=Frame.DISPLACED, displacement=al),
                              h_matter, self.omega_c * ad @ a, couplings=((self.g, SX, a + ad),))
        psi0 = HybridState.product(np.array([0.0, 1.0]), np.eye(self.n_fock)[0], gen.matter, gen.field)
        st = propagate(psi0, gen, t, method="expm")
        # rotate the field to the frame of the drive at the final time, then undo the displacement for the lab read-out
        rot = np.kron(np.eye(2), np.diag(np.exp(1j * self.omega_c * t[-1] * np.arange(self.n_fock))))
        st = HybridState(rot @ st.data, st.matter, st.field, pure=True)
        lab = FrameTransform(al).inverse(st)
        rho_f = lab.reduced_field_dm()
        pn = np.real(np.diag(rho_f))
        n = np.arange(self.n_fock)
        mean = float(pn @ n)
        pe = float(np.real(lab.reduced_matter_dm()[0, 0]))
        # lab-frame energy conservation of the closed system: omega <n> + (delta/2) <sigma_z> + g <sigma_x (a + a†)>
        rho = lab.density_matrix()
        H_lab = np.kron(0.5 * self.delta * SZ, np.eye(self.n_fock)) + np.kron(np.eye(2), self.omega_c * ad @ a) + self.g * np.kron(SX, a + ad)
        e_final = float(np.real(np.trace(rho @ H_lab)))
        e_initial = self.omega_c * abs(al) ** 2 - 0.5 * self.delta
        return {"photon_distribution": pn, "mean_photons": mean, "initial_mean": abs(al) ** 2, "depletion": abs(al) ** 2 - mean,
                "emitter_excitation": pe, "energy_conservation": (e_final - e_initial) / self.omega_c,
                "top_fock_population": float(pn[-1]), "poisson_reference": poisson.pmf(n, abs(al) ** 2)}

    def capability(self) -> Capability:
        return Capability("strong_field.DepletedDriver", frozenset({"depleted_driver_distribution", "ir_photon_counting"}), frozenset(),
                          {"n_fock": (8, 128), "top_fock_population": (0.0, 1e-6)}, CostModel("n_t * (2 n_fock)^3", 3.0),
                          flags=("displaced_frame", "closed_system", "single_emitter"))


def ir_photon_counting(driver: DepletedDriver, pnr_detector: Any = None, n_max: Optional[int] = None) -> dict:
    """The IR photon-counting spectrometer: the depleted driver read by a photon-number-resolving detector, with the
    reported distribution unfolded back to the incident one through the detector's confusion matrix (refusing when
    the detector cannot resolve it)."""
    out = driver.run()
    if pnr_detector is None:
        return out
    from ..measure import ConfusionMatrix
    n_max = driver.n_fock - 1 if n_max is None else int(n_max)
    C = ConfusionMatrix(np.asarray(pnr_detector.assignment_matrix(n_max), float), "pnr")
    reported = C.apply(out["photon_distribution"][: n_max + 1])
    unfolded, rep = C.invert(reported)
    out.update({"reported_distribution": reported, "unfolded_distribution": unfolded, "unfolding": rep})
    return out


def compound_electron_distribution(rate_law: Callable[[float], float], ensemble: Any, k_max: int = 200,
                                   moment_tolerance: float = 1e-3) -> dict:
    """Electron counting under a fluctuating driver: P(k) = Σ_w P_Poisson(k; λ(I_w)) over the intensity ensemble
    (a compound-Poisson law), with the Fano factor and the extreme-event tail.  The mean and the Fano factor are
    polynomial moments, exact on a few Gauss–gamma nodes; the tail of P(k) needs many more nodes for few-mode sources
    and nonlinear rate laws (for a single-mode source and λ = 2I², mean 4, 24 nodes are off by 36 % at k = 25 and
    160 nodes reach 1e-5 there; see `xray_qo.ChaoticSource.ensemble`).

    ``mean`` and ``fano`` are the exact moments of the compound law, ``Σ_w w λ_w`` and
    ``1 + (Σ_w w λ_w² − mean²)/mean``, which do not depend on ``k_max``.  ``distribution`` is P(k) for k ≤ ``k_max``
    (renormalized); ``truncated_mass`` is the probability beyond ``k_max``, and ``truncated_mean_share`` and
    ``truncated_second_moment_share`` are the shares of the first and second moments that lie beyond it.
    ``complete`` is True when both shares stay below ``moment_tolerance``; otherwise statistics read off the
    distribution (moments, tails near ``k_max``) miss that share of the law: raise ``k_max``.

"""
    ks = np.arange(int(k_max) + 1)
    p = np.zeros(ks.size)
    truncated = 0.0
    w_sum = m1 = m2 = 0.0
    for w, m in zip(ensemble.weights, ensemble.members):
        lam = max(float(rate_law(m["intensity"])), 0.0)
        p += w * poisson.pmf(ks, lam)
        truncated += w * float(poisson.sf(int(k_max), lam))                 # Poisson mass beyond k_max, never silent
        w_sum += w
        m1 += w * lam                                                        # exact moments of the compound law
        m2 += w * (lam + lam * lam)
    mean, second = m1 / w_sum, m2 / w_sum
    share1 = float(1.0 - (p @ ks) / w_sum / mean) if mean > 0 else 0.0
    share2 = float(1.0 - (p @ ks**2) / w_sum / second) if second > 0 else 0.0
    p = p / p.sum()
    var = second - mean**2
    return {"k": ks, "distribution": p, "mean": float(mean), "fano": float(var / mean) if mean > 0 else float("nan"),
            "poisson_reference": poisson.pmf(ks, mean), "truncated_mass": float(truncated / w_sum),
            "truncated_mean_share": max(share1, 0.0), "truncated_second_moment_share": max(share2, 0.0),
            "complete": bool(max(share1, share2) <= moment_tolerance)}


def extreme_event_probability(distribution: dict, k: int) -> dict:
    p = np.asarray(distribution["distribution"])
    ref = np.asarray(distribution["poisson_reference"])
    tail = float(p[int(k):].sum())
    ref_tail = float(ref[int(k):].sum())
    return {"k": int(k), "probability": tail, "poisson_probability": ref_tail,
            "enhancement": tail / ref_tail if ref_tail > 0 else float("inf")}


def intensity_ensemble_rate(rate_law: Callable[[float], float], ensemble: Any) -> dict:
    """⟨Γ(I)⟩ over an intensity ensemble against Γ(⟨I⟩): the boost of a nonlinear process by the driver's fluctuations
    (thermal, squeezed or BSV statistics through the ensemble core; the Jiang 2026 tunnelling boost is this ratio)."""
    mean_I = ensemble.average(lambda m: m["intensity"])
    avg_rate = ensemble.average(lambda m: rate_law(m["intensity"]))
    ref = float(rate_law(mean_I))
    return {"ensemble_rate": float(avg_rate), "coherent_rate": ref, "boost": float(avg_rate) / ref if ref > 0 else float("inf"),
            "mean_intensity": float(mean_I)}


def adk_rate(ionization_potential: float, *, prefactor: float = 1.0) -> Callable[[float], float]:
    """Γ(I) ∝ exp(−2(2 I_p)^{3/2} / (3 E)) with E = √I (atomic units): the tunnelling law whose convexity the ensemble boosts."""
    ip = float(ionization_potential)

    def rate(I: float) -> float:
        E = np.sqrt(max(float(I), 1e-300))
        return float(prefactor * np.exp(-2.0 * (2.0 * ip) ** 1.5 / (3.0 * E)))

    return rate


__all__ = ["p_state_static_rate", "RateTable", "barrier_suppression_field", "effective_intensity_ratio", "ensemble_probability", "keldysh_parameter", "ppt_rate", "probability_enhancement", "pulse_probability", "saturation_intensity", "tail_fraction", "validity_map", "adk_rate_cycle_averaged", "ensemble_ratio", "knee_curve", "knee_onset", "knee_sharpness", "recollision_factor", "yields", "absorbed_photons", "ati_weights", "coherent_overlap", "entanglement_entropy", "light_displacements", "two_direction_entropy", "channel_closing_weight", "channel_closings", "cutoff_spread", "intensity_samples", "multiphoton_enhancement", "squeezed_coherent_enhancement", "tunneling_enhancement", "tunneling_rate", "continuum_displacement", "ionization_purity", "ionization_purity_numerical", "mean_field_displacement", "squeezed_frame_coupling", "strong_squeezing_vector_potential", "field_amplitude_saddle", "ionization_weight", "mean_tunneling_rate_over_amplitudes", "parity_comb_energies", "parity_interference", "radiation_pressure_bsv", "radiation_pressure_coherent", "scaling_exponent", "asymmetry_under_bsv", "ati_photon_erasure", "autler_townes_bsv", "effective_intensity", "heavy_tail_boost_validity",
           "infer_mode_number", "intensity_moment_ratio", "local_nonlinearity", "quantum_boost", "DepletedDriver", "ir_photon_counting", "compound_electron_distribution", "extreme_event_probability",
           "intensity_ensemble_rate", "adk_rate"]
from .ati_light_entanglement import (  # noqa: E402
    absorbed_photons,
    ati_weights,
    coherent_overlap,
    entanglement_entropy,
    light_displacements,
    two_direction_entropy,
)
from .bsv_ionization import (  # noqa: E402
    asymmetry_under_bsv,
    ati_photon_erasure,
    autler_townes_bsv,
    effective_intensity,
    heavy_tail_boost_validity,
    infer_mode_number,
    intensity_moment_ratio,
    local_nonlinearity,
    quantum_boost,
)
from .double_ionization_quantum import (  # noqa: E402
    ensemble_ratio,
    knee_curve,
    knee_onset,
    knee_sharpness,
    recollision_factor,
    yields,
)
from .ionization_rates import (  # noqa: E402
    RateTable,
    barrier_suppression_field,
    effective_intensity_ratio,
    ensemble_probability,
    keldysh_parameter,
    p_state_static_rate,  # noqa: E402,F401
    ppt_rate,
    probability_enhancement,
    pulse_probability,
    saturation_intensity,
    tail_fraction,
    validity_map,
)
from .ionization_rates import adk_rate as adk_rate_cycle_averaged  # noqa: E402

# The atom and medium engines: photoelectrons beyond the dipole approximation and Coulomb orbits, the semiclassical
# two-step model and Coulomb quantum orbits
from .nondipole import (  # noqa: E402
    PlaneWavePulse,
    direct_amplitude,
    light_front_ridge,
    longitudinal_peak,
    sub_barrier_offset,
)
from .orbits import Sin2Pulse, coulomb_quantum_orbits, momentum_map, scts_ensemble, sfa_saddle_amplitudes  # noqa: E402
from .quantum_light_ionization import (  # noqa: E402
    channel_closing_weight,
    channel_closings,
    cutoff_spread,
    intensity_samples,
    multiphoton_enhancement,
    squeezed_coherent_enhancement,
    tunneling_enhancement,
    tunneling_rate,
)
from .radiation_pressure import (  # noqa: E402
    field_amplitude_saddle,
    ionization_weight,
    mean_tunneling_rate_over_amplitudes,
    parity_comb_energies,
    parity_interference,
    radiation_pressure_bsv,
    radiation_pressure_coherent,
    scaling_exponent,
)
from .squeezed_ati import (  # noqa: E402
    continuum_displacement,
    ionization_purity,
    ionization_purity_numerical,
    mean_field_displacement,
    squeezed_frame_coupling,
    strong_squeezing_vector_potential,
)

__all__ = list(__all__) + ["PlaneWavePulse", "direct_amplitude", "light_front_ridge", "longitudinal_peak", "sub_barrier_offset",
                           "Sin2Pulse", "coulomb_quantum_orbits", "momentum_map", "scts_ensemble", "sfa_saddle_amplitudes"]

from .nondipole import sfa_photon_momentum_share  # noqa: E402
from .scts_qi import (  # noqa: E402
    amplitude_quadrature,
    qi_energy_spectrum,
    qi_initial_conditions,
    quantum_light_orbit_map,
    scts_qi_ensemble,
)

__all__ = list(__all__) + ["sfa_photon_momentum_share", "amplitude_quadrature", "qi_energy_spectrum", "qi_initial_conditions",
                           "quantum_light_orbit_map", "scts_qi_ensemble"]
