# SPDX-License-Identifier: MIT
"""Quantum-enhanced sensing with strong-field light sources.

* :func:`interferometer_phase_sensitivity` — phase estimation with a
  bright coherent beam plus squeezed vacuum in the dark port (the
  LIGO-style configuration, here fed by harmonic/plasma squeezers):
  per-shot sensitivity ``dphi = e^{-r}/|alpha|``, beating the shot-noise
  limit ``1/|alpha|`` by the squeezing factor.
* :func:`twin_beam_absorption` — differential absorption sensing with
  twin beams (plasma FWM / SPDC pairs): the noise of the photon-number
  difference lies below shot noise by the noise-reduction factor
  ``NRF = 1 - eta`` under detection efficiency eta, at any gain.
* :func:`attosecond_delay_metrology` — convert RABBITT sideband phases to
  attosecond photoemission time delays, ``tau = dphi/(2*omega_IR)``, with
  proper a.u. → attosecond conversion — chaining `expdesign` into a
  metrology number.
"""

from __future__ import annotations

import numpy as np

AU_TIME_AS = 24.188843265857  # attoseconds per atomic unit of time


def interferometer_phase_sensitivity(
    alpha: float,
    r: float = 0.0,
    n_shots: int = 1,
) -> dict:
    """Phase sensitivity of a squeezed-light interferometer.

    Returns
    -------
    dict
        ``"delta_phi"`` = e^{−r}/(|α|√M); ``"shot_noise_limit"`` =
        1/(|α|√M); ``"heisenberg_limit"`` = 1/(n̄√M) with n̄ = |α|²+sinh²r;
        ``"enhancement_db"`` = 8.686 r.
    """
    a = abs(alpha)
    if a == 0:
        raise ValueError("need a bright carrier alpha != 0")
    M = np.sqrt(n_shots)
    nbar = a**2 + np.sinh(r) ** 2
    return {
        "delta_phi": float(np.exp(-r) / (a * M)),
        "shot_noise_limit": float(1.0 / (a * M)),
        "heisenberg_limit": float(1.0 / (nbar * M)),
        "enhancement_db": float(8.685889638 * r),
    }


def twin_beam_absorption(
    r: float,
    detection_efficiency: float = 1.0,
    probe_photons: float = 1e6,
    absorption: float = 0.01,
) -> dict:
    """Sub-shot-noise differential absorption with twin beams.

    The two beams of a two-mode squeezed vacuum carry the same photon
    number, so the difference of their photocurrents has no noise from the
    pair statistics: only photons whose twin is lost contribute. With the
    detection efficiency η in each beam the noise-reduction factor is

        ``NRF = Var(n_s − n_i)/(⟨n_s⟩ + ⟨n_i⟩) = 1 − η``

    at any gain ``r``, which sets the brightness (``sinh² r`` photons per
    mode and beam) and not the noise.

    With ``probe_photons`` N detected in each beam, an absorption α of the
    probe beam shifts the difference by αN against a noise ``√(2N·NRF)``,
    so the minimum detectable absorption (unit signal-to-noise ratio,
    α ≪ 1 − η) is ``√(2·NRF/N)``. The same difference measurement with two
    coherent beams has the shot-noise limit ``√(2/N)``, and a single
    coherent beam of known mean photon number reaches ``1/√N``: the twin
    beams beat the difference of coherent beams by ``1/√NRF`` at any
    efficiency and the single beam for η > 1/2.

    Returns
    -------
    dict
        ``"nrf"``; ``"alpha_min_classical"`` (difference of two coherent
        beams), ``"alpha_min_single_beam"`` and ``"alpha_min_quantum"``;
        ``"improvement"`` = ``alpha_min_classical/alpha_min_quantum`` =
        ``1/√NRF`` (infinite at η = 1); ``"detectable"``: whether
        ``absorption`` exceeds ``alpha_min_quantum``; ``"photons_per_mode"``.
    """
    eta = float(detection_efficiency)
    if not 0.0 < eta <= 1.0:
        raise ValueError("detection_efficiency must lie in (0, 1]")
    nrf = 1.0 - eta
    a_cl = np.sqrt(2.0 / probe_photons)
    a_q = np.sqrt(2.0 * nrf / probe_photons)
    return {
        "nrf": float(nrf),
        "alpha_min_classical": float(a_cl),
        "alpha_min_single_beam": float(1.0 / np.sqrt(probe_photons)),
        "alpha_min_quantum": float(a_q),
        "improvement": float(1.0 / np.sqrt(nrf)) if nrf > 0 else float("inf"),
        "detectable": bool(absorption > a_q),
        "photons_per_mode": float(np.sinh(r) ** 2),
    }


def attosecond_delay_metrology(
    sideband_phases: np.ndarray,
    omega_ir: float,
    reference_phases: np.ndarray | None = None,
) -> dict:
    """RABBITT phases → attosecond photoemission delays.

    ``tau = (phi - phi_ref) / (2 omega_IR)``, converted to attoseconds.
    With no reference, absolute (atomic+XUV chirp) delays are returned.

    Parameters
    ----------
    sideband_phases : array
        Extracted 2ω phases per sideband (radians), e.g. from
        :func:`ultrafastq.expdesign.rabbitt_sidebands`.
    omega_ir : float
        IR frequency (a.u.).

    Returns
    -------
    dict
        ``"delays_as"`` per sideband and ``"mean_delay_as"``.
    """
    phases = np.asarray(sideband_phases, dtype=float)
    if reference_phases is not None:
        phases = phases - np.asarray(reference_phases, dtype=float)
    tau_au = phases / (2.0 * omega_ir)
    tau_as = tau_au * AU_TIME_AS
    return {"delays_as": tau_as, "mean_delay_as": float(np.mean(tau_as))}
