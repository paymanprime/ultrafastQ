# SPDX-License-Identifier: MIT
"""POVMs built from the detector models of :mod:`ultrafastq.measure`."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from .base import POVM, OutcomeSpec
from .distributions import EfficiencyChannel, JitterChannel


def from_click_detector(detector: Any, n_detectors: int = 1, *, afterpulse_mode: str = "next_gate",
                        modes: Optional[tuple] = None) -> POVM:
    """Multiplexed click POVM over the number of clicks, on a photon-number distribution.

    Efficiency is the first ``pre`` channel; the click kernel thresholds the
    thinned distribution (dark counts and afterpulsing as in
    :func:`ultrafastq.measure.multiplexed_clicks`).
    """
    from ..measure import multiplexed_clicks

    eta = float(detector.efficiency)
    ideal = type(detector)(efficiency=1.0, dark_count_prob=detector.dark_count_prob,
                           afterpulse_prob=detector.afterpulse_prob, dead_gates=detector.dead_gates,
                           jitter_sigma=detector.jitter_sigma)

    def kernel(pn):
        return np.asarray(multiplexed_clicks(np.asarray(pn, float), n_detectors, ideal,
                                             afterpulse_mode=afterpulse_mode)["pk"], float)

    labels = ("no click", "click") if n_detectors == 1 else \
        tuple(f"{k} click{'' if k == 1 else 's'}" for k in range(n_detectors + 1))
    return POVM(f"clicks[{n_detectors}]", OutcomeSpec("discrete", size=n_detectors + 1, labels=labels),
                kernel, pre=(EfficiencyChannel(eta),), modes=modes,
                meta={"detector": detector, "n_detectors": n_detectors})


def time_binned_click_povm(detector: Any, n_bins: int, *, jitter_on_clicks: bool = False,
                           modes: Optional[tuple] = None) -> POVM:
    """Per-bin click probabilities for a sequence of per-bin photon-number distributions.

    The physical order: efficiency, then jitter as photon redistribution, then
    the click threshold per bin.  ``jitter_on_clicks=True`` instead mixes the
    *click probabilities* by the jitter matrix after thresholding, which agrees
    with the physical order only while every bin is weak enough for the click
    probability to be linear in the photon number.
    """
    M = detector.bin_mixing_matrix(n_bins)
    pd = float(detector.dark_count_prob)

    def click_prob_unit_eta(p):
        n = np.arange(len(p))
        return float(1.0 - (1.0 - pd) * np.sum(np.asarray(p, float) * 0.0 ** n))

    def kernel(pn_bins):
        return np.array([click_prob_unit_eta(p) for p in pn_bins])

    def click_kernel(pn_bins):
        p_ideal = np.array([click_prob_unit_eta(p) for p in pn_bins])
        return np.clip(M.T @ (p_ideal - pd) + pd, 0.0, 1.0)

    pre = (EfficiencyChannel(float(detector.efficiency)),) if jitter_on_clicks else \
        (EfficiencyChannel(float(detector.efficiency)), JitterChannel(M))
    return POVM(f"time_binned_clicks[{n_bins}]", OutcomeSpec("array", shape=(n_bins,)),
                click_kernel if jitter_on_clicks else kernel, pre=pre, modes=modes,
                meta={"detector": detector, "jitter_on_clicks": jitter_on_clicks})


def crosstalk_channel(pn: np.ndarray, p_ct: float) -> np.ndarray:
    """Prompt optical crosstalk: every detected photon adds one false count with probability ``p_ct`` (one step, no
    cascades). The reported count is K = N + Bin(N, p_ct): E[K] = (1 + p_ct) E[N] and
    Var K = (1 + p_ct)^2 Var N + p_ct (1 - p_ct) E[N]. The output has length 2 len(pn) - 1."""
    from scipy.stats import binom
    pn = np.asarray(pn, float)
    out = np.zeros(2 * pn.size - 1)
    for n, w in enumerate(pn):
        if w:
            out[n:2 * n + 1] += w * binom.pmf(np.arange(n + 1), n, p_ct)
    return out


def saturate(pn: np.ndarray, n_sat: int) -> np.ndarray:
    """Saturation: every count at or above ``n_sat`` is reported as ``n_sat``."""
    pn = np.asarray(pn, float)
    if pn.size <= n_sat + 1:
        return pn.copy()
    out = pn[: n_sat + 1].copy()
    out[n_sat] += pn[n_sat + 1:].sum()
    return out


def from_pnr(detector: Any, n_max: int, *, modes: Optional[tuple] = None, crosstalk: float = 0.0,
             saturation: Optional[int] = None) -> POVM:
    """Photon-number-resolving POVM: efficiency as a pre-channel, then, in this order, prompt crosstalk (each detected
    photon adds a false count with probability ``crosstalk``), saturation at ``saturation`` counts, and the resolution
    confusion matrix ``A[n, m] = P(m reported | n incident)`` of the detector. The order is physics: crosstalk acts on
    detected photons, saturation on counts, and the resolution on what is read out."""
    A = np.asarray(detector.assignment_matrix(n_max), dtype=float)
    if not 0.0 <= float(crosstalk) < 1.0:
        raise ValueError("crosstalk is a probability in [0, 1)")
    if saturation is not None and not 0 < int(saturation) <= n_max:
        raise ValueError("saturation must lie in 1..n_max")

    def kernel(pn):
        p = np.asarray(pn, float)
        if crosstalk > 0.0:
            p = crosstalk_channel(p, float(crosstalk))
        if saturation is not None:
            p = saturate(p, int(saturation))
        if p.size > n_max + 1:
            lost = float(p[n_max + 1:].sum())
            if lost > 1e-9:
                raise ValueError(f"{lost:.2e} of the counts lie above n_max = {n_max}; raise n_max or set a saturation")
            p = p[: n_max + 1]
        else:
            p = np.pad(p, (0, n_max + 1 - p.size))
        return A.T @ p

    return POVM("pnr", OutcomeSpec("discrete", size=n_max + 1), kernel,
                pre=(EfficiencyChannel(float(detector.efficiency)),), modes=modes,
                meta={"detector": detector, "crosstalk": float(crosstalk), "saturation": saturation})


def pnr_response_matrix(detector: Any, n_max: int, *, n_true: Optional[int] = None, crosstalk: float = 0.0,
                        saturation: Optional[int] = None) -> np.ndarray:
    """R[m, k] = P(m reported | k photons detected) of the PNR chain of :func:`from_pnr` without its efficiency (which
    acts on the state as a loss): prompt crosstalk, saturation, then the resolution's assignment matrix. Columns sum to
    one for k <= ``n_true`` (default ``n_max``) as long as crosstalk keeps the counts within ``n_max`` or a saturation
    caps them."""
    nt = int(n_max if n_true is None else n_true)
    R = np.zeros((int(n_max) + 1, nt + 1))
    A = np.asarray(detector.assignment_matrix(int(n_max)), dtype=float)
    for k in range(nt + 1):
        p = np.zeros(k + 1)
        p[k] = 1.0
        if crosstalk > 0.0:
            p = crosstalk_channel(p, float(crosstalk))
        if saturation is not None:
            p = saturate(p, int(saturation))
        if p.size > n_max + 1:
            p = p[: n_max + 1]
        else:
            p = np.pad(p, (0, n_max + 1 - p.size))
        R[:, k] = A.T @ p
    return R


def from_homodyne(theta: float = 0.0, x_grid: Optional[np.ndarray] = None, *, efficiency: float = 1.0,
                  mode_overlap: float = 1.0, excess_noise: float = 0.0, modes: Optional[tuple] = None) -> POVM:
    """Homodyne quadrature POVM on a single-mode Gaussian state.

    Pre-channels, in order:

    * loss with the effective efficiency eta xi^2. The local oscillator selects the part of the signal in its mode
      (amplitude overlap ``mode_overlap`` = xi = |<u_LO|u>|); the mismatched part beats with no local oscillator and
      adds vacuum, so mismatch is loss. ``measure.squeezing_measurement`` takes the same ``mode_overlap``, or the power
      overlap xi^2 as its ``lo_overlap``.
    * the electronic ``excess_noise``, an added variance in vacuum units (``excess_noise`` x 1/2) on the measured
      quadrature."""
    from ..channels import GaussianChannel
    from ..measure import homodyne_distribution

    if not (0.0 < efficiency <= 1.0 and 0.0 < mode_overlap <= 1.0 and excess_noise >= 0.0):
        raise ValueError("efficiency and mode_overlap lie in (0, 1]; excess_noise is non-negative")
    grid = np.linspace(-6.0, 6.0, 601) if x_grid is None else np.asarray(x_grid, float)
    eff = float(efficiency) * float(mode_overlap) ** 2
    pre = () if eff >= 1.0 else (GaussianChannel.loss([eff]),)
    if excess_noise > 0.0:
        pre = pre + (GaussianChannel(np.eye(2), 0.5 * float(excess_noise) * np.eye(2), name="excess noise"),)

    def kernel(state):
        x, p = homodyne_distribution(state, theta=theta, x_grid=grid)
        return np.asarray(p, float)

    return POVM(f"homodyne[theta={theta:.3f}]", OutcomeSpec("continuous", size=grid.size, grid=grid),
                kernel, pre=pre, modes=modes, meta={"theta": theta, "efficiency": efficiency, "mode_overlap": float(mode_overlap),
                                                    "excess_noise": float(excess_noise), "effective_efficiency": eff})


def from_heterodyne(grid: Optional[np.ndarray] = None, *, efficiency: float = 1.0,
                    modes: Optional[tuple] = None) -> POVM:
    """Heterodyne (double-homodyne) POVM on a single-mode Gaussian state: the Husimi Q function on a phase-space grid,
    Q(x, p) = N(z; mean, cov + I/2), with efficiency as a loss pre-channel."""
    from ..channels import GaussianChannel

    g = np.linspace(-6.0, 6.0, 121) if grid is None else np.asarray(grid, float)
    X, P = np.meshgrid(g, g, indexing="ij")
    pts = np.stack([X.ravel(), P.ravel()], axis=1)
    pre = () if efficiency >= 1.0 else (GaussianChannel.loss([efficiency]),)

    def kernel(state):
        mean = np.asarray(state.mean, float)[:2]
        cov = np.asarray(state.cov, float)[:2, :2] + 0.5 * np.eye(2)
        diff = pts - mean
        inv = np.linalg.inv(cov)
        q = np.exp(-0.5 * np.einsum("ni,ij,nj->n", diff, inv, diff)) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))
        return q.reshape(X.shape)

    return POVM("heterodyne", OutcomeSpec("array", shape=X.shape, grid=g), kernel, pre=pre, modes=modes,
                meta={"efficiency": efficiency})


def from_electron_homodyne(n_sidebands: int, reference_coupling: complex, *, modes: Optional[tuple] = None) -> POVM:
    """Electron homodyne on the energy ladder (Gorlach 2024; Gaida 2024): the input electron amplitudes c_m over the
    sidebands are mixed with a reference PINEM modulation of coupling g_ref e^{iφ} (the electron 'local oscillator'),
    and the outcome is the energy index after the mixing, P(n | φ) = |Σ_m c_m J_{n−m}(2|g_ref|) e^{i(n−m)φ}|².  A pure
    zero-loss electron gives the φ-independent Bessel comb; a coherent superposition of sidebands gives fringes in φ."""
    from scipy.special import jv
    g = complex(reference_coupling)
    phi = float(np.angle(g))
    ns = np.arange(-int(n_sidebands), int(n_sidebands) + 1)

    def kernel(amplitudes):
        c = np.asarray(amplitudes, dtype=complex)
        c = c / np.linalg.norm(c)
        out = np.zeros(ns.size)
        for i, n in enumerate(ns):
            amp = sum(c[j] * jv(n - m, 2 * abs(g)) * np.exp(1j * (n - m) * phi) for j, m in enumerate(ns))
            out[i] = abs(amp) ** 2
        return out / out.sum()

    return POVM("electron_homodyne", OutcomeSpec("discrete", size=ns.size, grid=ns), kernel, pre=(), modes=modes,
                meta={"reference_coupling": g, "carrier": "electron_energy"})


def from_mode_sorter(sorter_modes: Sequence, *, efficiency: float = 1.0, crosstalk: float = 0.0) -> POVM:
    """An OAM (or any labelled-basis) mode sorter: one output port per sorter mode, with the detection probability of
    an input mode function the squared overlap with each port's mode, times the efficiency, plus a uniform crosstalk
    floor (Berkhout 2010 style sorting; the ports are the sorter's own modes, so an input outside the basis is lost)."""
    from ..modes import overlap_matrix
    ports = tuple(sorter_modes)
    n = len(ports)

    def kernel(input_modes_or_amplitudes):
        if isinstance(input_modes_or_amplitudes, (list, tuple)) and len(input_modes_or_amplitudes) and hasattr(input_modes_or_amplitudes[0], "carrier"):
            O = overlap_matrix(ports, tuple(input_modes_or_amplitudes))
            p = float(efficiency) * np.abs(O[:, 0]) ** 2
        else:
            c = np.asarray(input_modes_or_amplitudes, complex)
            c = c / np.linalg.norm(c)
            p = float(efficiency) * np.abs(c[:n]) ** 2 if c.size >= n else np.pad(float(efficiency) * np.abs(c) ** 2, (0, n - c.size))
        p = (1.0 - float(crosstalk)) * p + float(crosstalk) * p.sum() / n
        return p

    return POVM("mode_sorter", OutcomeSpec("discrete", size=n, grid=np.arange(n)), kernel, pre=(), modes=ports,
                meta={"efficiency": float(efficiency), "crosstalk": float(crosstalk), "carrier": ports[0].carrier if ports else None})


__all__ = ["from_click_detector", "time_binned_click_povm", "from_pnr", "from_homodyne", "from_heterodyne", "from_electron_homodyne", "from_mode_sorter"]


from .counting import from_electron_counter  # noqa: E402,F401 (re-exported with the other adapters)
from .spectrometer import from_spectrometer  # noqa: E402,F401
