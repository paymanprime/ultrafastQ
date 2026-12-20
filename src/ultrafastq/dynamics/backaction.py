# SPDX-License-Identifier: MIT
"""Driver back-action and phase-space SDE engine (B.5).

**Back-action.** :func:`self_consistent_driver` propagates the *driver*
mode through the medium in a one-dimensional, slowly varying Gaussian
picture.  Each slab (density ``n``, thickness ``dz``) acts on the mean
field through the medium's response at the fundamental frequency — the
intensity-dependent polarization ``P(ω; E) = n d(ω; E)`` from the
single-atom engine (SFA dipole at ω, which carries the nonlinear part of
the response; the linear refractive index is a separate input) — and
through the energy taken from the pulse by ionization (``I_p`` plus the
mean drift energy per ionized atom) and harmonic emission.  The
intensity dependence of the phase, ``φ_NL(I)``, acts on the Gaussian
fluctuations of the driver as a Kerr-type shear
``δp → δp + 2 I φ_NL'(I) δx / …`` in the amplitude/phase frame, and
ionization acts as loss: the driver leaves the medium as a Gaussian state
whose squeezing (or anti-squeezing) and purity quantify the quantum
back-action relative to the classical depletion.  This is the decoupled-
mode (mean-field plus linearized-fluctuation) level; entanglement between
the driver and the harmonics is not produced here (B.4).

**Truncated Wigner.** :func:`truncated_wigner` integrates the Itô SDE of
the Wigner phase-space samples of a single mode,

    dα = [−iγ(|α|² − 1)α + gα* − (κ/2)α] dt + √(κ/2) dW,   ⟨dW dW*⟩ = dt,

for Kerr (``γ``), parametric gain (``g``) and loss (``κ``), turning the
one-shot Kerr map into dynamics.  For quadratic Hamiltonians (γ = 0) the
truncated Wigner method is exact, which gives two anchors: pure loss
reproduces the Gaussian covariance law ``Σ(t) = e^{−κt}Σ₀ + (1 − e^{−κt})½𝟙``,
and parametric gain with loss reproduces the lossy squeezed covariance.
With γ ≠ 0 the mean-field rotation ``γ|α|²t`` of the Kerr map is recovered
and the Husimi S-shape of the Kerr-BSV experiment appears as the phase
spread of the samples.  Positive-P (exact for Kerr but stiff) is not
implemented; QuTiP's ``mcsolve`` covers few-photon trajectories.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# B.3 self-consistent driver
# ---------------------------------------------------------------------------

def fundamental_response(medium, E0: float, omega: float, **kw) -> complex:
    """Single-atom dipole amplitude at the fundamental frequency,
    ``d(ω) = (1/T_pulse) ∫ d(t) e^{iωt} dt`` (a.u. per atom per unit field
    normalization), from the medium's time series."""
    r = medium.response(E0, omega, **kw)
    t, d = r["t"], r["dipole"]
    return complex(np.trapezoid(d * np.exp(1j * omega * t), t) / (t[-1] - t[0]))


def self_consistent_driver(
    medium,
    E0: float,
    omega: float,
    density_au: float,
    length_au: float,
    n_slices: int = 40,
    driver_cov: Optional[np.ndarray] = None,
    n_linear: float = 1.0,
    include_ionization_loss: bool = True,
    **medium_kwargs,
) -> dict:
    """Mean-field depletion, nonlinear phase and linearized quantum
    back-action on the driver along a medium of number density
    ``density_au`` (a.u.⁻³) and length ``length_au`` (a.u.).

    Returns
    -------
    dict
        ``"E_z"`` mean field along z, ``"phase_nl"`` accumulated nonlinear
        phase (rad), ``"energy_loss_fraction"`` (ionization + harmonics),
        ``"ionization_fraction_z"``, ``"driver_cov_out"`` (Gaussian
        covariance of the driver in the amplitude/phase frame),
        ``"driver_min_variance"``, ``"driver_purity"``, ``"shear"`` (the
        Kerr-type coupling ``2I φ'(I)`` integrated), ``"backaction_ratio"``
        = quantum squeezing/anti-squeezing excess over the classical
        depletion, and ``"scope"``.
    """
    c_au = 137.036
    cov = 0.5 * np.eye(2) if driver_cov is None else np.asarray(driver_cov, float).copy()
    dz = length_au / n_slices
    E = float(E0)
    E_z, ion_z, phase, phase_plasma = [E], [], 0.0, 0.0
    shear_tot, loss_tot = 0.0, 1.0
    T_pulse = float(medium_kwargs.get("n_cycles", 8.0)) * 2 * np.pi / omega
    for _ in range(n_slices):
        d_w = fundamental_response(medium, E, omega, **medium_kwargs)
        dE = 1e-2 * E
        d_p = fundamental_response(medium, E + dE, omega, **medium_kwargs)
        d_m = fundamental_response(medium, E - dE, omega, **medium_kwargs)
        # atomic nonlinear susceptibility from the single-atom dipole at ω (SFA:
        # continuum part only) and the plasma phase of the ionized fraction,
        # −½ (n_e/n_c) k dz with n_c = ω²/(4π) in a.u.
        resp = medium.response(E, omega, **medium_kwargs)
        resp_p = medium.response(E + dE, omega, **medium_kwargs)
        resp_m = medium.response(E - dE, omega, **medium_kwargs)
        ion = float(resp.get("ionization_fraction", 0.0))
        ion_p, ion_m = float(resp_p.get("ionization_fraction", 0.0)), float(resp_m.get("ionization_fraction", 0.0))
        chi = density_au * d_w / E
        k_au = omega / c_au
        dphi_atomic = (omega / (2 * c_au)) * np.real(chi) * dz / n_linear
        dphi_plasma = -0.5 * (4 * np.pi * density_au * ion / omega**2) * k_au * dz
        dphi = dphi_atomic + dphi_plasma
        phase += dphi
        phase_plasma += dphi_plasma
        # intensity derivative of the phase → Kerr-type shear of the fluctuations
        dchi_dE = density_au * ((d_p / (E + dE)) - (d_m / (E - dE))) / (2 * dE)
        dphi_dI_atomic = (omega / (2 * c_au)) * np.real(dchi_dE) * dz / n_linear / (2 * E)
        dion_dI = (ion_p - ion_m) / (2 * dE) / (2 * E)
        dphi_dI_plasma = -0.5 * (4 * np.pi * density_au / omega**2) * k_au * dz * dion_dI
        s = 2.0 * E**2 * (dphi_dI_atomic + dphi_dI_plasma)                              # 2 I φ'(I)
        S = np.array([[1.0, 0.0], [s, 1.0]])
        R = np.array([[np.cos(dphi), -np.sin(dphi)], [np.sin(dphi), np.cos(dphi)]])
        cov = R @ S @ cov @ S.T @ R.T
        shear_tot += s
        # energy loss: ionization (Ip + drift energy ~ 2Up per electron) per atom
        ion_z.append(ion)
        if include_ionization_loss:
            Ip = getattr(medium, "Ip", 0.5)
            Up = E**2 / (4 * omega**2)
            energy_per_atom = ion * (Ip + 2 * Up)
            # pulse energy density (a.u.): (E²/8π) c T_pulse per unit area × ... use fluence ∝ E²T c/(8π)
            fluence = c_au * E**2 * T_pulse / (8 * np.pi)
            frac = min(density_au * energy_per_atom * dz / max(fluence, 1e-300), 0.5)
            E = E * np.sqrt(max(1.0 - frac, 0.0))
            loss_tot *= (1.0 - frac)
            cov = (1.0 - frac) * cov + frac * 0.5 * np.eye(2)
        E_z.append(E)
    ev = np.linalg.eigvalsh(cov)
    purity = float(0.5 / np.sqrt(np.linalg.det(cov)))
    return {"E_z": np.array(E_z), "phase_nl": float(phase), "phase_plasma": float(phase_plasma),
            "energy_loss_fraction": float(1.0 - loss_tot), "bound": "upper bound: peak-intensity shear on a single temporal mode (see temporal_mode_backaction)",
            "ionization_fraction_z": np.array(ion_z), "driver_cov_out": cov,
            "driver_min_variance": float(ev[0]), "driver_max_variance": float(ev[1]),
            "driver_purity": purity, "shear": float(shear_tot),
            "backaction_ratio": float(abs(ev[0] - 0.5) / max(1.0 - loss_tot, 1e-12)),
            "scope": ("1-D mean-field + linearized-fluctuation (decoupled-mode) picture; nonlinear "
                      "response from the single-atom dipole at ω (continuum part) plus the plasma "
                      "phase of the ionized fraction, linear index as input; ionization "
                      "energy loss with Ip + 2Up per electron; no driver-harmonic entanglement, no "
                      "transverse effects")}


# ---------------------------------------------------------------------------
# B.5 truncated-Wigner SDE
# ---------------------------------------------------------------------------

def truncated_wigner(
    mean: complex,
    cov: np.ndarray,
    t_final: float,
    kerr_gamma: float = 0.0,
    parametric_gain: float = 0.0,
    loss_rate: float = 0.0,
    n_traj: int = 4000,
    n_steps: int = 400,
    rng: Optional[np.random.Generator] = None,
    record: bool = False,
) -> dict:
    """Truncated-Wigner trajectories of one mode (see module docstring).

    ``mean`` is the initial coherent amplitude ``α₀`` and ``cov`` the
    initial quadrature covariance (vacuum ½𝟙); samples are drawn from the
    Gaussian Wigner function ``x = √2 Re α, p = √2 Im α``.

    Returns the final samples, symmetric-ordered mean and covariance, the
    normally ordered ``g²(0)`` estimate, the mean photon number, and (if
    ``record``) the trajectories.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    m0 = np.array([np.sqrt(2) * np.real(mean), np.sqrt(2) * np.imag(mean)])
    xp = rng.multivariate_normal(m0, np.asarray(cov, float), size=int(n_traj))
    alpha = (xp[:, 0] + 1j * xp[:, 1]) / np.sqrt(2)
    dt = t_final / n_steps
    traj = [alpha.copy()] if record else None
    for _ in range(n_steps):
        drift = (-1j * kerr_gamma * (np.abs(alpha) ** 2 - 1.0) * alpha
                 + parametric_gain * np.conj(alpha) - 0.5 * loss_rate * alpha)
        noise = np.sqrt(0.5 * loss_rate * dt) * (rng.normal(size=alpha.shape) + 1j * rng.normal(size=alpha.shape)) / np.sqrt(2)
        # Heun predictor-corrector for the drift, Itô noise
        pred = alpha + drift * dt + noise
        drift2 = (-1j * kerr_gamma * (np.abs(pred) ** 2 - 1.0) * pred
                  + parametric_gain * np.conj(pred) - 0.5 * loss_rate * pred)
        alpha = alpha + 0.5 * (drift + drift2) * dt + noise
        if record:
            traj.append(alpha.copy())
    x, p = np.sqrt(2) * alpha.real, np.sqrt(2) * alpha.imag
    cov_out = np.cov(np.vstack([x, p]))
    n_sym = np.mean(np.abs(alpha) ** 2)
    n_bar = n_sym - 0.5
    n2 = np.mean(np.abs(alpha) ** 4) - 2 * n_sym + 0.5          # ⟨a†²a²⟩ from symmetric moments
    return {"alpha": alpha, "mean": complex(np.mean(alpha)), "cov": cov_out, "mean_n": float(n_bar),
            "g2": float(n2 / n_bar**2) if n_bar > 0 else float("nan"),
            "phase_spread": float(np.std(np.angle(alpha * np.exp(-1j * np.angle(np.mean(alpha)))))),
            "trajectories": (np.array(traj) if record else None), "dt": dt,
            "scope": "truncated Wigner: exact for quadratic dynamics (loss, parametric gain), approximate for Kerr"}


def lossy_gaussian_covariance(cov0: np.ndarray, loss_rate: float, t: float) -> np.ndarray:
    """Exact Gaussian law under pure loss for the anchor test."""
    eta = np.exp(-loss_rate * t)
    return eta * np.asarray(cov0, float) + (1.0 - eta) * 0.5 * np.eye(2)


# ---------------------------------------------------------------------------
# Refinements: temporal-mode-resolved back-action,
# linearization validity, plasma defocusing
# ---------------------------------------------------------------------------

def temporal_mode_backaction(medium, E0: float, omega: float, density_au: float, length_au: float,
                             rel_step: float = 0.01, **medium_kwargs) -> dict:
    """Time-resolved plasma back-action within the pulse and its projection
    on the dominant temporal mode.

    The ionization fraction η(t) = 1 − |a(t)|² of the single-atom response
    (ADK survival amplitude) builds up during the pulse, so the plasma
    phase φ_p(t) = −½ (4π n η(t)/ω²)(ω/c) L acts mostly on the trailing
    part.  Its intensity derivative gives a time-resolved shear
    s(t) = 2I ∂φ_p(t)/∂I; the effective shear seen by the pulse's dominant
    temporal mode is the intensity-weighted average
    ``s_eff = ∫ E(t)² s(t) dt / ∫ E(t)² dt``, always smaller than the peak
    value ``s_peak`` that :func:`self_consistent_driver` uses (which is
    therefore an upper bound).  The time-dependent phase also scatters
    energy out of the dominant mode: the mode-matching factor
    ``M = |∫ E² e^{iφ_p(t)} dt|² / (∫ E² dt)²`` is returned, together with
    the covariance of the dominant mode after the sheared, mode-matched
    transformation.
    """
    c_au = 137.036
    k_au = omega / c_au
    kw = dict(medium_kwargs)
    resp = medium.response(E0, omega, **kw)
    if "survival_amplitude" not in resp:
        raise ValueError("medium response must return the survival amplitude (GasJet with depletion)")
    t, E_t = resp["t"], resp["field"]
    eta_t = 1.0 - np.abs(resp["survival_amplitude"]) ** 2
    dE = rel_step * E0
    eta_p = 1.0 - np.abs(medium.response(E0 + dE, omega, **kw)["survival_amplitude"]) ** 2
    eta_m = 1.0 - np.abs(medium.response(E0 - dE, omega, **kw)["survival_amplitude"]) ** 2
    pref = -0.5 * (4 * np.pi * density_au / omega**2) * k_au * length_au
    phi_t = pref * eta_t
    dphi_dI_t = pref * (eta_p - eta_m) / (2 * dE) / (2 * E0)
    s_t = 2.0 * E0**2 * dphi_dI_t
    w = E_t**2
    s_eff = float(np.trapezoid(w * s_t, t) / np.trapezoid(w, t))
    s_peak = float(s_t[np.argmax(np.abs(s_t))])
    phi_eff = float(np.trapezoid(w * phi_t, t) / np.trapezoid(w, t))
    overlap = abs(np.trapezoid(w * np.exp(1j * phi_t), t)) ** 2 / np.trapezoid(w, t) ** 2
    S = np.array([[1.0, 0.0], [s_eff, 1.0]])
    R = np.array([[np.cos(phi_eff), -np.sin(phi_eff)], [np.sin(phi_eff), np.cos(phi_eff)]])
    cov = R @ S @ (0.5 * np.eye(2)) @ S.T @ R.T
    cov = overlap * cov + (1.0 - overlap) * 0.5 * np.eye(2)          # energy scattered to other modes acts as loss
    ev = np.linalg.eigvalsh(cov)
    return {"t": t, "ionization_t": eta_t, "phase_t": phi_t, "shear_t": s_t, "shear_effective": s_eff,
            "shear_peak": s_peak, "shear_reduction": float(abs(s_eff) / max(abs(s_peak), 1e-300)),
            "phase_effective": phi_eff, "phase_final": float(phi_t[-1]), "mode_matching": float(overlap),
            "driver_min_variance": float(ev[0]), "driver_max_variance": float(ev[1]),
            "purity": float(0.5 / np.sqrt(np.linalg.det(cov))),
            "scope": "single dominant temporal mode; ionization-gated plasma phase; peak-shear result is an upper bound"}


def linearization_check(medium, E0: float, omega: float, density_au: float, length_au: float,
                        relative_intensity_fluctuation: Optional[float] = None, photons_per_pulse: Optional[float] = None,
                        rel_step: float = 0.05, **medium_kwargs) -> dict:
    """Validity of the linearized (shear) treatment: ratio of the second-
    to the first-order change of the plasma phase for the driver's actual
    relative intensity fluctuation δI/I (``1/√n̄`` for a coherent pulse of
    n̄ photons, ≈ 1 for a bright squeezed vacuum).  The linearization holds
    when the ratio is small; for a BSV driver it fails and the ensemble
    treatment must be used instead."""
    c_au = 137.036
    kw = dict(medium_kwargs)
    def ion(E):
        return float(medium.response(E, omega, **kw)["ionization_fraction"])
    dE = rel_step * E0
    e0, ep, em = ion(E0), ion(E0 + dE), ion(E0 - dE)
    pref = -0.5 * (4 * np.pi * density_au / omega**2) * (omega / c_au) * length_au
    dphi_dE = pref * (ep - em) / (2 * dE)
    d2phi_dE2 = pref * (ep - 2 * e0 + em) / dE**2
    if relative_intensity_fluctuation is None:
        if photons_per_pulse is None:
            raise ValueError("give relative_intensity_fluctuation or photons_per_pulse")
        relative_intensity_fluctuation = 1.0 / np.sqrt(float(photons_per_pulse))
    dE_fluct = 0.5 * relative_intensity_fluctuation * E0            # δE/E = ½ δI/I
    first = abs(dphi_dE * dE_fluct)
    second = abs(0.5 * d2phi_dE2 * dE_fluct**2)
    return {"first_order_phase": float(first), "second_order_phase": float(second),
            "ratio_second_to_first": float(second / max(first, 1e-300)),
            "linearization_valid": bool(second < 0.1 * first),
            "relative_intensity_fluctuation": float(relative_intensity_fluctuation)}


def plasma_defocusing_length(phase_plasma: float, beam_waist_au: float, omega: float) -> dict:
    """Focal length of the plasma lens implied by a Gaussian radial profile
    of the plasma phase, φ(r) ≈ φ₀(1 − r²/w₀²): f = k w₀² / (2|φ₀|) (a.u.),
    the dominant transverse consequence of the same phase; compare with the
    medium length and the Rayleigh range."""
    c_au = 137.036
    k = omega / c_au
    f = k * beam_waist_au**2 / (2 * abs(phase_plasma)) if phase_plasma != 0 else float("inf")
    z_r = 0.5 * k * beam_waist_au**2
    return {"focal_length_au": float(f), "focal_length_mm": float(f * 5.29177e-8), "rayleigh_range_au": float(z_r),
            "defocusing_significant_within_medium": None}
