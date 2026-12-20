# SPDX-License-Identifier: MIT
"""Attosecond quantum interferometry and sub-cycle quantum fluctuations.

Three parts: quantum interferometry (preprint-tagged), sub-cycle field
fluctuations (the peer-reviewed lineage of electro-optic sampling) and
quantum-noise protocols (preprint-tagged)."""
from .field_fluctuations import (
    bose_occupation,
    eos_sampling_variance,
    field_correlation_function,
    subcycle_squeezed_variance,
)
from .quantum_interferometry import (
    attosecond_quantum_tomography,
    four_family_interferometer,
    harmonic_quantum_state,
    quantum_rabbitt_sidebands,
)
from .quantum_noise import (
    comb_timing_jitter,
    stochastic_ata,
    streaking_quantum_noise,
)


def attosecond_hom(pn_a, pn_b, delays, coherence_time: float, *, indistinguishability_max: float = 1.0) -> dict:
    """Attosecond Hong--Ou--Mandel timing (Lyons 2018): the coincidence dip against the delay for two independent
    sources whose mode overlap decays as exp(-(tau/tau_c)^2); the dip width is the coherence time, and the timing
    sensitivity follows from the slope of the dip at its steepest point.

    The coincidence probability of :func:`ultrafastq.measure.hom_coincidence` is linear in the mode overlap v, p_c = v
    p_int + (1 - v) p_dist, so the two Fock double sums p_int and p_dist are evaluated once and combined at every delay."""
    import numpy as _np

    from ..measure import hom_coincidence
    delays = _np.asarray(delays, float)
    sums = hom_coincidence(_np.asarray(pn_a, float), _np.asarray(pn_b, float), indistinguishability=1.0)
    p_int, p_dist = sums["p_coincidence"], sums["p_coincidence_distinguishable"]
    ind = float(indistinguishability_max) * _np.exp(-(delays / float(coherence_time)) ** 2)
    coinc = ind * p_int + (1.0 - ind) * p_dist
    baseline = float(p_dist)
    vis = float(1.0 - coinc.min() / baseline) if baseline > 0 else float("nan")
    slope = _np.gradient(coinc, delays)
    return {"delays": delays, "coincidence": coinc, "baseline": baseline, "visibility": vis, "dip_width": float(coherence_time),
            "max_slope": float(_np.abs(slope).max())}


__all__ = ["channel_amplitudes", "channel_distinguishability", "doublet_splitting", "envelope_area", "ion_state", "compare_retrieval", "entanglement_speed", "franck_condon_amplitudes", "ion_purity", "morse_vibrational_states", "photoelectron_rdm", "schmidt_modes", "time_resolved_rdm", "vibronic_amplitudes", "xuv_double_pulse_spectrum", "attosecond_hom",
    "attosecond_quantum_tomography", "bose_occupation",
    "comb_timing_jitter", "eos_sampling_variance",
    "field_correlation_function", "four_family_interferometer",
    "harmonic_quantum_state", "quantum_rabbitt_sidebands",
    "stochastic_ata", "streaking_quantum_noise",
    "subcycle_squeezed_variance",
]
# correlation interferometry with two-mode bright squeezed vacuum (arXiv:2609.37838, PREPRINT) and the transient
# absorption of quantum-fluctuating XUV light in dressed helium (Research Square rs-9463610, PREPRINT)
from .correlation_interferometry import (  # noqa: E402
    CorrelationSetup,
    correlation_response,
    g2_laws,
    joint_suppression,
    simulate_shots,
    tmbsv_amplitudes,
)
from .dressed_ion_entanglement import (  # noqa: E402
    channel_amplitudes,
    channel_distinguishability,
    doublet_splitting,
    envelope_area,
    ion_state,
)
from .entangled_photoemission import (  # noqa: E402
    compare_retrieval,
    entanglement_speed,
    franck_condon_amplitudes,
    ion_purity,
    morse_vibrational_states,
    photoelectron_rdm,
    schmidt_modes,
    time_resolved_rdm,
    vibronic_amplitudes,
    xuv_double_pulse_spectrum,
)
from .transient_absorption import (  # noqa: E402
    HeliumModel,
    ata_shots,
    ata_statistics,
    bsv_comb,
    dressed_kernel,
    squeezed_vacuum_amplitudes,
)

__all__ += ["CorrelationSetup", "correlation_response", "g2_laws", "joint_suppression", "simulate_shots", "tmbsv_amplitudes",
            "HeliumModel", "ata_shots", "ata_statistics", "bsv_comb", "dressed_kernel", "squeezed_vacuum_amplitudes"]
# the ionic coherence of a pumped ion probed by attosecond transient absorption (Goulielmakis et al. 2010)
from .ionic_coherence import (  # noqa: E402
    coherence_from_beats,
    core_transition_dipoles,
    degree_of_coherence,
    ion_beat_period_fs,
    kr_dipole_setup,
    line_strengths,
    spin_orbital_holes,
    transient_absorption,
)

__all__ += ["coherence_from_beats", "core_transition_dipoles", "degree_of_coherence", "ion_beat_period_fs", "kr_dipole_setup",
            "line_strengths", "spin_orbital_holes", "transient_absorption"]
# the attosecond trains shot by shot and RABBITT with a quantum dressing field at the package level, with the burst
# profile and the RABBITT energy ladder
from .attosecond_trains import shot_train, train_profile, train_statistics  # noqa: E402
from .depleted_trains import depleted_shot_train  # noqa: E402
from .quantum_dressing import dressing_moments, quantum_dressing_rabbitt, rabbitt_ladder  # noqa: E402

__all__ += ["shot_train", "train_profile", "train_statistics", "depleted_shot_train", "dressing_moments",
            "quantum_dressing_rabbitt", "rabbitt_ladder"]

# the balanced detector of electro-optic sampling at the package level
from .eos_detection import BalancedDetector  # noqa: E402

__all__ += ["BalancedDetector"]
