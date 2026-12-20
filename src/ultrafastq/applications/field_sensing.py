# SPDX-License-Identifier: MIT
"""Field sensing: the streaking chain inverted into an electric-field
sensor, with certified sensitivities and shot budgets.

The attosecond streaking retrieval (:mod:`ultrafastq.quantum_streaking`
+ :mod:`ultrafastq.expdata`) measures the dressing field's coherent
amplitude |α| with a calibrated standard error. Run backwards, that is
an electric-field sensor: this module reports the analytic
field-amplitude sensitivity of a streaking measurement, the minimum
detectable field displacement at stated confidence AND power, and the
electron budget required for a target sensitivity — plus electro-optic
(EOS) sampling budgets from the :mod:`ultrafastq.atto_interferometry`
machinery.

Physics encoded by the tests (found during the build):

* The analytic SE equals the Monte-Carlo scatter of the full
  finite-statistics retrieval (the `expdata` weighted-fit covariance
  is the sensor's calibration).
* SE_α scales as 1/√(electrons) and 1/√(delays); it is INDEPENDENT of
  the streaking coupling κ in the field-noise-dominated regime (κ
  scales signal and noise identically) and ∝ σ₀/κ against the
  electron-wavepacket floor.
* A squeezed dressing reference aligned with the field quadrature
  improves the sensitivity — but by LESS than e^{−r}: the sampled
  quadrature rotates with delay, so anti-squeezed delays dilute the
  gain (ratio ≈ 0.77 at r = 0.8, monotone in r). Anti-aligned
  squeezing is a penalty. The advantage vanishes at the σ₀ (classical
  wavepacket) floor — a built-in ceiling.

Field units are the streaking model's quadrature units (the momentum
kick is √2 κ α per unit envelope); the hardware mapping κ ↔ physical
field is a per-apparatus calibration, as throughout the library.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import norm

from ..expdata import fit_moments_with_uncertainty
from ..quantum_streaking import streaking_trace
from ..states import GaussianState

# ---------------------------------------------------------------------------
# streaking as a field sensor
# ---------------------------------------------------------------------------

def streaking_field_sensitivity(
    probe_state: Optional[GaussianState] = None,
    delays: Optional[np.ndarray] = None,
    electrons_per_delay: int = 200,
    omega: float = 0.057,
    coupling: float = 0.08,
    sigma0_sq: float = 2e-4,
    alpha_bias: float = 0.5,
) -> dict:
    """Analytic field-amplitude sensitivity of a streaking
    measurement: SE(|α|) and SE(phase) from the calibrated weighted
    fit, plus the advantage over a vacuum dressing reference."""
    if probe_state is None:
        probe_state = GaussianState.vacuum()
    if delays is None:
        delays = np.linspace(0.0, 6 * 2 * np.pi / omega, 300)
    delays = np.asarray(delays, dtype=float)

    def _se(state):
        tr = streaking_trace(state.displaced(alpha_bias), delays,
                             omega=omega, coupling=coupling,
                             sigma0_sq=sigma0_sq)
        tr["n_per_delay"] = np.full(len(delays),
                                    int(electrons_per_delay))
        fit = fit_moments_with_uncertainty(tr)
        return fit["se_alpha"], fit["se_coherent_phase"]

    se_a, se_ph = _se(probe_state)
    se_vac, _ = _se(GaussianState.vacuum())
    return {
        "se_alpha": float(se_a),
        "se_phase": float(se_ph),
        "se_alpha_vacuum_probe": float(se_vac),
        "advantage_vs_vacuum": float(se_a / se_vac),
        "momentum_kick_per_alpha": float(np.sqrt(2.0) * coupling),
        "electrons_per_delay": int(electrons_per_delay),
        "n_delays": int(len(delays)),
    }


def minimum_detectable_field(
    probe_state: Optional[GaussianState] = None,
    confidence: float = 0.95,
    power: float = 0.9,
    **kwargs,
) -> dict:
    """Minimum detectable field displacement (in α units and as a
    momentum kick) at stated confidence AND power:
    δα_min = (z_conf + z_power) · SE(|α|)."""
    sens = streaking_field_sensitivity(probe_state, **kwargs)
    z = norm.ppf(confidence) + norm.ppf(power)
    a_min = z * sens["se_alpha"]
    return {
        "alpha_min": float(a_min),
        "momentum_kick_min": float(a_min
                                   * sens["momentum_kick_per_alpha"]),
        "confidence": float(confidence),
        "power": float(power),
        **sens,
    }


def required_electrons_for_field(
    alpha_target: float,
    probe_state: Optional[GaussianState] = None,
    confidence: float = 0.95,
    power: float = 0.9,
    n_ref: int = 200,
    n_max: int = 10**8,
    **kwargs,
) -> dict:
    """Electrons per delay needed to detect a field displacement of
    ``alpha_target`` at stated confidence and power (deterministic:
    SE ∝ 1/√n from the analytic covariance)."""
    sens = streaking_field_sensitivity(probe_state,
                                       electrons_per_delay=n_ref,
                                       **kwargs)
    z = norm.ppf(confidence) + norm.ppf(power)
    se_needed = float(alpha_target) / z
    n_req = int(np.ceil(n_ref * (sens["se_alpha"] / se_needed) ** 2))
    n_req = max(n_req, 30)
    if n_req > n_max:
        raise ValueError(f"requires {n_req} electrons/delay (> n_max)")
    return {
        "electrons_per_delay": n_req,
        "total_electrons": int(n_req * sens["n_delays"]),
        "se_at_requirement": se_needed,
        "confidence": float(confidence),
        "power": float(power),
    }


# ---------------------------------------------------------------------------
# EOS sensing budgets
# ---------------------------------------------------------------------------

def eos_sensing_budget(
    signal_per_sigma: float,
    n_gate_photons: float = 1e8,
    squeeze_M: float = 0.0,
    theta: float = 0.0,
    confidence: float = 0.95,
    power: float = 0.9,
    **eos_kwargs,
) -> dict:
    """Shots required to detect an EOS field signal of size
    ``signal_per_sigma`` (in single-shot vacuum-noise sigmas):
    ``N = ((z_c + z_p)/s)² · ratio_min`` where ratio_min is the
    squeezed-to-vacuum EOS variance ratio from
    :func:`ultrafastq.atto_interferometry.eos_sampling_variance`
    (1 for a vacuum gate; < 1 with a squeezed gate)."""
    from ..atto_interferometry import eos_sampling_variance

    out = eos_sampling_variance(n_gate_photons, squeeze_M=squeeze_M,
                                theta=theta, **eos_kwargs)
    ratio = float(out["ratio_min"]) if squeeze_M > 0 else 1.0
    z = norm.ppf(confidence) + norm.ppf(power)
    n_vac = (z / float(signal_per_sigma)) ** 2
    return {
        "shots_required": int(np.ceil(n_vac * ratio)),
        "shots_vacuum_gate": int(np.ceil(n_vac)),
        "variance_ratio": ratio,
        "advantage": float(1.0 / ratio),
        "confidence": float(confidence),
        "power": float(power),
    }
