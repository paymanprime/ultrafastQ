# SPDX-License-Identifier: MIT
"""Quantum-light-driven HHG via photon-statistics ensemble averaging.

Implements the central computational picture of Gorlach et al., *Nature
Physics* 19, 1689 (2023): when HHG is driven by a quantum state of light,
the emitted spectrum can be computed (in the appropriate regime) as an
**ensemble average of classical SFA spectra over the distribution of driver
field amplitudes** determined by the state's photon statistics,

``S_q(Ω) = ∫ dI  P(I) · S_cl(Ω; I)``.

For a coherent state ``P(I) → δ(I − Ī)`` and the classical single-atom
spectrum is recovered exactly — this is the analytic limit enforced in the
test suite.  For bright squeezed vacuum, the heavy-tailed intensity
distribution samples intensities far above the mean, extending the cutoff
(the hallmark prediction verified experimentally by Rasputnyi et al., 2024).

The module also provides :func:`photon_statistics_force`, a compact
implementation of the trajectory-shift picture of Even Tzur et al.,
*Nature Photonics* 17, 501 (2023): the variance of the driver's field
translates into an effective force term that perturbs electron excursions.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from ..semiclassical.sfa import (
    cutoff_energy,
    ponderomotive_energy,
    sfa_dipole_spectrum,
    spectrum_cutoff,
)
from ..states.core import intensity_distribution


def quantum_hhg_spectrum(
    driver: str,
    mean_E0: float,
    omega: float,
    Ip: float,
    n_modes: int = 1,
    n_intensity_samples: int = 24,
    i_max_factor: float = 8.0,
    spectrum_fn: Optional[Callable[..., tuple[np.ndarray, np.ndarray]]] = None,
    *,
    node_scheme: str = "stratified",
    node_spectra: bool = False,
    **sfa_kwargs,
) -> dict:
    """HHG spectrum for a quantum driving state, by intensity-ensemble average.

    This is the built-in (driver-string, SFA) form of the *intensity*
    ensemble ``S_q(Ω) = ∫ dI P(I) S_cl(Ω; I)``.  Its conditions of validity
    (single temporal mode, amplitude-only medium response, incoherent
    observable) and the relaxations offered by the complex-amplitude and
    stochastic-waveform modes are documented in
    :mod:`ultrafastq.experiment`; the undepleted SFA default here
    (``depletion=False``) preserves the analytic-limit anchors, whereas
    :class:`ultrafastq.media.GasJet` includes depletion by default.  Use
    :func:`ultrafastq.experiment.run_experiment` for physical predictions.

    Parameters
    ----------
    driver: {"coherent", "thermal", "bsv"}
        Photon statistics of the driving field.
    mean_E0: float
        Field amplitude (a.u.) corresponding to the **mean** intensity.
    omega: float
        Carrier frequency (a.u.).
    Ip: float
        Ionization potential (a.u.).
    n_modes: int
        Schmidt-mode number for BSV drivers (1 = single-mode, superbunched).
    n_intensity_samples: int
        Number of intensity quadrature nodes for the ensemble average.
    i_max_factor: float
        Upper edge, in units of the mean, of the intensity grid on which the
        stratified nodes are placed (``states.intensity_distribution``: at
        least 30 for single-mode BSV, whose grid is widened).
    spectrum_fn: callable, optional
        Alternative single-intensity spectrum function with the signature of
        :func:`ultrafastq.semiclassical.sfa.sfa_dipole_spectrum`.  This is the
        composability hook: pass a TDSE solver or a solid-state model and the
        ensemble machinery is reused unchanged.
    node_scheme: {"stratified", "gauss"}
        ``"stratified"`` (default): the CDF midpoints of ``n_intensity_samples``
        equal-probability strata of ``P(I)``, equal weights.  ``"gauss"``
: Gauss–generalized-Laguerre nodes of the gamma law
        (thermal k = 1, M-mode BSV k = M/2), exact for every moment ⟨Iʲ⟩ up to
        j = 2·n_intensity_samples − 1, the scheme of
        ``experiment.set_node_scheme("gauss")``; its largest nodes lie far in
        the tail (161 Ī for single-mode BSV at 24 nodes).
    node_spectra: bool
        Also return ``"node_spectra"``: the single-intensity
        spectrum of every node (rows, in the order of ``"intensity_nodes"``),
        whose ``"weights"``-weighted sum is ``"spectrum"``.
    **sfa_kwargs
        Forwarded to the spectrum function (``n_cycles``, ``pts_per_cycle``…).

    Returns
    -------
    dict
        ``"harmonics"`` — harmonic-order axis;
        ``"spectrum"`` — ensemble-averaged spectral intensity;
        ``"classical_spectrum"`` — the coherent-driver spectrum at ``mean_E0``
        on the same axis (for direct comparison);
        ``"cutoff"`` / ``"classical_cutoff"`` — estimated cutoffs;
        ``"intensity_nodes"`` / ``"weights"`` — the quadrature used;
        ``"node_spectra"`` with ``node_spectra=True``.

    Notes
    -----
    The ensemble picture is valid when the driver occupies many photons and
    the medium responds to the instantaneous field amplitude — the regime of
    the 2023–2024 quantum-HHG experiments.  It deliberately neglects
    driver–harmonic entanglement, which is the domain of
    :mod:`ultrafastq.qed`.

    **Node convergence**.  The stratified midpoints
    undersample the tail of a heavy intensity law: at the default 24 nodes
    they give ⟨I⟩ 2.4 % and ⟨I²⟩ 14 % low for single-mode BSV (g² of the law
    3), 0.8 % and 4.1 % low for M = 4 — the CDF-midpoint rule itself (the
    exact quantiles of the gamma law give the same numbers; the grid's upper
    edge holds only 2×10⁻⁶ of the M = 4 law, and single-mode BSV's grid
    reaches 30 Ī).  The spectrum converges more slowly still, because the
    single-intensity yield of a harmonic oscillates with I (the interference
    of the quantum paths): for the SFA of hydrogen at 1.5×10¹⁴ W/cm², 800 nm,
    6 cycles, the ensemble spectrum of H3-H60 is 0.18 (M = 1) and 0.23 dex
    (M = 4) rms from an 800-node reference (two Gauss nodes in each of 400
    strata, within 0.03 dex of 1600 midpoints) at 24 nodes, 0.12 and 0.11
    at 48, 0.08 and 0.06 at 96; Gauss nodes, exact for the moments, do no
    better (0.15-0.16 at 24, 0.13 at 48).  Compare node counts (``node_spectra``
    shows the share of each node), or use
    :func:`ultrafastq.experiment.run_experiment` and its convergence
    certificates for physical predictions.  """
    fn = spectrum_fn if spectrum_fn is not None else sfa_dipole_spectrum
    mean_I = mean_E0**2
    if node_scheme not in ("stratified", "gauss"):
        raise ValueError("node_scheme must be 'stratified' or 'gauss'")

    if driver == "coherent":
        h, s = fn(mean_E0, omega, Ip, **sfa_kwargs)
        cut = spectrum_cutoff(h, s)
        out = {
            "harmonics": h,
            "spectrum": s,
            "classical_spectrum": s,
            "cutoff": cut,
            "classical_cutoff": cut,
            "intensity_nodes": np.array([mean_I]),
            "weights": np.array([1.0]),
        }
        if node_spectra:
            out["node_spectra"] = np.asarray(s)[None, :]
        return out

    if node_scheme == "gauss":
        from scipy.special import gammaln, roots_genlaguerre
        if driver not in ("thermal", "bsv"):
            raise ValueError(f"unknown driver kind: {driver!r}")
        k = 1.0 if driver == "thermal" else n_modes / 2.0           # the shape of the gamma intensity law
        x, w = roots_genlaguerre(int(n_intensity_samples), k - 1.0)
        w = w / np.exp(gammaln(k))
        nodes, weights = mean_I * x / k, w / w.sum()
    else:
        I_grid, P = intensity_distribution(
            driver, mean_I, n_modes=n_modes, n_points=1200, i_max_factor=i_max_factor
        )
        # Stratified (equal-probability) nodes from the CDF: the midpoint of every stratum
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(I_grid))])
        cdf /= cdf[-1]
        probs = (np.arange(n_intensity_samples) + 0.5) / n_intensity_samples
        nodes = np.interp(probs, cdf, I_grid)
        nodes = np.maximum(nodes, 1e-4 * mean_I)
        weights = np.full(n_intensity_samples, 1.0 / n_intensity_samples)

    spectrum = None
    harmonics = None
    rows = []
    for I_k, w_k in zip(nodes, weights):
        h, s = fn(np.sqrt(I_k), omega, Ip, **sfa_kwargs)
        if node_spectra:
            rows.append(np.asarray(s))
        if spectrum is None:
            harmonics, spectrum = h, w_k * s
        else:
            spectrum = spectrum + w_k * s

    h_cl, s_cl = fn(mean_E0, omega, Ip, **sfa_kwargs)
    out = {
        "harmonics": harmonics,
        "spectrum": spectrum,
        "classical_spectrum": s_cl,
        "cutoff": spectrum_cutoff(harmonics, spectrum),
        "classical_cutoff": spectrum_cutoff(h_cl, s_cl),
        "intensity_nodes": nodes,
        "weights": weights,
    }
    if node_spectra:
        out["node_spectra"] = np.array(rows)
    return out


def saturation_field(
    omega: float, Ip: float, n_cycles: float = 8.0,
    ionization_target: float = 0.9, pts_per_cycle: int = 200,
) -> float:
    """Peak field (a.u.) of a sin² pulse at which the end-of-pulse ADK
    ionization fraction reaches ``ionization_target`` (bisection)."""
    from ..semiclassical.sfa import ground_state_survival

    T = 2 * np.pi / omega
    t = np.linspace(0.0, n_cycles * T, int(n_cycles * pts_per_cycle))
    env = np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)

    def frac(E):
        return ground_state_survival(t, E * env, Ip)["ionization_fraction"]

    lo, hi = 1e-3, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if frac(mid) < ionization_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def cutoff_extension_estimate(
    driver: str,
    mean_E0: float,
    omega: float,
    Ip: float,
    n_modes: int = 1,
    tail_probability: float = 0.02,
    saturation: bool = True,
    n_cycles: float = 8.0,
) -> dict:
    """Fast analytic estimate of the quantum cutoff extension.

    Rather than running full spectra, this uses the cutoff law directly: the
    effective quantum cutoff is estimated as ``Ip + 3.17 Up(I*)`` where
    ``I*`` is the intensity below which a fraction ``1 − tail_probability``
    of the driver's intensity distribution lies.  For single-mode BSV the
    heavy (chi-square, k = 1/2) tail puts ``I*`` at several times the mean —
    reproducing the "more harmonics from BSV" prediction at a glance.

    With ``saturation=True`` (default) the tail intensity is capped at the
    saturation intensity ``I_sat`` at which the target is 90 % ionized
    before the end of a ``n_cycles`` sin² pulse (absolute ADK rate); shots
    above it do not radiate from their peak intensity.  The uncapped number
    is an *undepleted upper bound* and is returned as
    ``"quantum_cutoff_order_undepleted"``.

    Returns
    -------
    dict
        ``"classical_cutoff_ha"`` and ``"quantum_cutoff_ha"`` in Hartree and
        ``"classical_cutoff_order"`` / ``"quantum_cutoff_order"`` in harmonic
        orders (saturation-capped when requested),
        ``"quantum_cutoff_order_undepleted"``, ``"I_star_over_mean"``,
        ``"I_sat_over_mean"`` (``inf`` if no cap) and ``"saturated"``.
    """
    mean_I = mean_E0**2
    I, P = intensity_distribution(driver, mean_I, n_modes=n_modes, n_points=4000)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(I))])
    cdf /= cdf[-1]
    I_star = float(np.interp(1.0 - tail_probability, cdf, I))
    E_star = np.sqrt(I_star)
    c_cl = cutoff_energy(Ip, mean_E0, omega)
    c_und = cutoff_energy(Ip, E_star, omega)
    I_sat, saturated = float("inf"), False
    E_eff = E_star
    if saturation:
        E_sat = saturation_field(omega, Ip, n_cycles=n_cycles)
        I_sat = E_sat**2
        if E_sat < E_star:
            E_eff, saturated = E_sat, True
    c_q = cutoff_energy(Ip, E_eff, omega)
    return {
        "classical_cutoff_ha": c_cl,
        "quantum_cutoff_ha": c_q,
        "classical_cutoff_order": c_cl / omega,
        "quantum_cutoff_order": c_q / omega,
        "quantum_cutoff_order_undepleted": c_und / omega,
        "I_star_over_mean": I_star / mean_I,
        "I_sat_over_mean": I_sat / mean_I,
        "saturated": saturated,
    }


def photon_statistics_force(
    E0: float,
    omega: float,
    delta_E: float,
    n_t: int = 2000,
    t_birth_phase: float = 0.3,
) -> dict:
    """Trajectory perturbation from driver field-amplitude uncertainty.

    A compact realization of the "photon-statistics force" picture (Even
    Tzur et al., 2023): an electron born at phase ``φ_b`` is propagated in
    fields ``E0 ± δE`` and in ``E0``; the spread of excursions and return
    energies quantifies how the driver's quantum amplitude noise steers the
    trajectory, i.e. the sub-cycle lever arm through which photon statistics
    imprint on harmonic emission.

    Parameters
    ----------
    E0 : float
        Mean field amplitude (a.u.).
    omega : float
        Carrier frequency (a.u.).
    delta_E : float
        Field-amplitude standard deviation of the driving state (a.u.).
        For a coherent state this is the shot-noise value (vanishingly small
        for bright fields); for BSV it is of order the mean field itself.
    n_t : int
        Time-grid points over 1.5 optical cycles.
    t_birth_phase : float
        Ionization phase (radians past the field crest).

    Returns
    -------
    dict
        ``"t"`` — time axis (a.u.); ``"x_mean"``, ``"x_plus"``, ``"x_minus"``
        — excursions at ``E0``, ``E0 + δE``, ``E0 − δE``;
        ``"return_energy_spread_up"`` — spread of first-return kinetic
        energies in units of Up(E0).
    """
    T = 2 * np.pi / omega
    t0 = t_birth_phase / omega
    t = np.linspace(t0, t0 + 1.5 * T, n_t)

    def position(amp: float, tt: Any) -> Any:
        return (amp / omega**2) * (np.cos(omega * tt) - np.cos(omega * t0)) + (amp / omega) * np.sin(omega * t0) * (tt - t0)

    def traj(amp: float) -> tuple[np.ndarray, float]:
        x = position(amp, t)
        s = np.signbit(x[2:]) != np.signbit(x[2])
        idx = (np.argmax(s) + 2) if s.any() else -1
        if idx <= 2:
            return x, np.nan
        # the return time between the two samples that bracket it, from the closed-form path
        from scipy.optimize import brentq
        tr = brentq(lambda tt: float(position(amp, tt)), float(t[idx - 1]), float(t[idx]), xtol=1e-12 * T)
        v = -(amp / omega) * (np.sin(omega * tr) - np.sin(omega * t0))
        return x, 0.5 * float(v) ** 2

    x_m, e_m = traj(E0)
    x_p, e_p = traj(E0 + delta_E)
    x_n, e_n = traj(max(E0 - delta_E, 1e-12))
    up = ponderomotive_energy(E0, omega)
    spread = np.nanmax([e_p, e_m, e_n]) - np.nanmin([e_p, e_m, e_n])
    return {
        "t": t,
        "x_mean": x_m,
        "x_plus": x_p,
        "x_minus": x_n,
        "return_energy_spread_up": float(spread / up),
    }
