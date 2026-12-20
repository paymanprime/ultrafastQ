# SPDX-License-Identifier: MIT
"""Photoelectron quantum-state tomography (KRAKEN protocol).

Implements the analysis chain of Laurell et al., "Measuring the quantum
state of photoelectrons," Nature Photonics 19, 352 (2025): attosecond
photoionization generally leaves the photoelectron *entangled* with the
residual ion (spin–orbit states, vibrational states, shake-up channels), so
the photoelectron alone is described by a **reduced density matrix** in the
energy basis,

``ρ(ε, ε′) = Σ_k w_k a_k(ε) a_k*(ε′)``,

whose purity quantifies the ion–photoelectron entanglement (Vrakking,
J. Phys. B 55, 134001 (2022); H₂ experiments, Nature 2026).  The KRAKEN
protocol reconstructs ρ by photoionizing with an XUV pulse and probing with
a **bichromatic** IR field whose two components (separated by δω) couple
the energy pairs (ε, ε + δω) into a common sideband: the sideband signal
oscillates with pump–probe delay τ at frequency δω, with amplitude and
phase given by the coherence ρ(ε, ε + δω).  Scanning δω maps out ρ
subdiagonal-by-subdiagonal.

This module provides:

* :func:`photoelectron_density_matrix` — build ρ from ionization-channel
  amplitudes (the entanglement → mixedness mechanism),
* :func:`spin_orbit_channels` — the argon-type two-channel scenario,
* :func:`purity`, :func:`vn_entropy`, :func:`coherence_length` — state
  diagnostics on a continuous energy grid,
* :func:`kraken_signal` — forward model of the delay-scan measurement,
* :func:`kraken_reconstruct` — density-matrix reconstruction from the
  simulated (or measured) sideband traces.

Analytic anchors (test suite): a single ionization channel gives purity 1
and KRAKEN reconstruction reproduces ρ to machine precision from noiseless
traces; two energetically resolved channels with equal weights give purity
1/2 and one bit of entanglement entropy; purity interpolates monotonically
as the pulse bandwidth crosses the spin–orbit splitting.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# State construction
# ---------------------------------------------------------------------------

def gaussian_wavepacket(
    energies: np.ndarray,
    center: float,
    bandwidth: float,
    chirp: float = 0.0,
) -> np.ndarray:
    """Normalized Gaussian spectral amplitude with optional quadratic chirp.

    ``a(ε) ∝ exp(−(ε−ε₀)²/(4σ²)) · exp(i·chirp·(ε−ε₀)²)`` — the standard
    model of a photoelectron wavepacket launched by a (possibly chirped)
    attosecond pulse.

    Parameters
    ----------
    energies : numpy.ndarray
        Energy grid (a.u. or eV; any consistent unit).
    center : float
        Central photoelectron energy.
    bandwidth : float
        Spectral standard deviation σ of the *intensity* profile.
    chirp : float
        Quadratic spectral-phase coefficient (rad per unit energy²).
    """
    d = energies - center
    amp = np.exp(-(d**2) / (4.0 * bandwidth**2)) * np.exp(1j * chirp * d**2)
    norm = np.sqrt(np.trapezoid(np.abs(amp) ** 2, energies))
    return amp / norm


def photoelectron_density_matrix(
    energies: np.ndarray,
    channel_amplitudes: Sequence[np.ndarray],
    channel_weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Reduced photoelectron density matrix from ionization channels.

    Each channel k is an ionization pathway leaving the ion in a distinct
    (orthogonal) state — spin–orbit component, vibrational level, shake-up
    state — with spectral amplitude ``a_k(ε)``.  Tracing over the ion gives

    ``ρ(ε, ε′) = Σ_k w_k a_k(ε) a_k*(ε′) / Σ_k w_k``,

    normalized so ``Tr ρ = ∫ ρ(ε, ε) dε = 1``.  When channel amplitudes are
    spectrally resolved (disjoint), the electron energy "which-way" marks
    the ion state and ρ is maximally mixed over channels; when they overlap
    completely, ρ stays pure — the bandwidth/splitting competition measured
    in argon by Laurell et al.

    Parameters
    ----------
    energies : numpy.ndarray
        Energy grid.
    channel_amplitudes : sequence of numpy.ndarray
        Spectral amplitudes ``a_k(ε)`` (need not be individually
        normalized; weights below multiply their squared norms).
    channel_weights : sequence of float, optional
        Relative channel probabilities (default: equal).

    Returns
    -------
    numpy.ndarray, shape (n_E, n_E)
        Hermitian, positive semidefinite, unit-trace density matrix.
    """
    amps = [np.asarray(a, dtype=complex) for a in channel_amplitudes]
    if channel_weights is None:
        channel_weights = [1.0] * len(amps)
    w = np.asarray(channel_weights, dtype=float)
    if len(w) != len(amps):
        raise ValueError("weights and amplitudes must have equal length")
    rho = np.zeros((len(energies), len(energies)), dtype=complex)
    for wk, ak in zip(w, amps):
        rho += wk * np.outer(ak, np.conj(ak))
    tr = np.trapezoid(np.real(np.diag(rho)), energies)
    return rho / tr


def spin_orbit_channels(
    energies: np.ndarray,
    center: float,
    bandwidth: float,
    splitting: float,
    branching: float = 0.5,
    chirp: float = 0.0,
) -> np.ndarray:
    """Photoelectron ρ for ionization leaving a spin–orbit-split ion.

    The argon scenario of Laurell et al.: two ion states (²P₃/₂, ²P₁/₂)
    separated by ``splitting`` produce two wavepacket replicas shifted in
    energy.  With ``bandwidth ≫ splitting`` the replicas overlap and the
    photoelectron stays nearly pure; with ``bandwidth ≪ splitting`` the
    channels are resolved and purity → branching² + (1−branching)²
    (= 1/2 for equal branching).

    Parameters
    ----------
    energies, center, bandwidth, chirp
        As in :func:`gaussian_wavepacket`.
    splitting : float
        Ion-state energy splitting (same unit as ``energies``).
    branching : float
        Weight of the first channel (0..1).

    Returns
    -------
    numpy.ndarray
        The reduced density matrix.
    """
    a1 = gaussian_wavepacket(energies, center + splitting / 2.0, bandwidth,
                             chirp)
    a2 = gaussian_wavepacket(energies, center - splitting / 2.0, bandwidth,
                             chirp)
    return photoelectron_density_matrix(
        energies, [a1, a2], [branching, 1.0 - branching]
    )


# ---------------------------------------------------------------------------
# State diagnostics
# ---------------------------------------------------------------------------

def purity(rho: np.ndarray, energies: np.ndarray) -> float:
    """Purity ``Tr ρ² = ∫∫ |ρ(ε, ε′)|² dε dε′`` on the energy grid.

    1 for a pure wavepacket; 1/N for N equally weighted resolved channels.
    """
    de = energies[1] - energies[0]
    return float(np.sum(np.abs(rho) ** 2) * de * de)


def vn_entropy(rho: np.ndarray, energies: np.ndarray) -> float:
    """Von Neumann entropy ``−Tr ρ log₂ ρ`` in bits.

    Computed from the eigenvalues of the discretized kernel ``ρ·dε``
    (which sum to 1).  Equals the ion–photoelectron entanglement entropy
    when the joint state is pure — the operational entanglement measure of
    the attosecond experiments.
    """
    de = energies[1] - energies[0]
    evals = np.linalg.eigvalsh(rho * de)
    evals = np.clip(np.real(evals), 0.0, 1.0)
    s = evals.sum()
    if s <= 0:
        raise ValueError("density matrix has non-positive trace")
    evals = evals / s
    ent = 0.0
    for lam in evals:
        if lam > 1e-14:
            ent -= lam * np.log2(lam)
    return float(ent)


def coherence_length(rho: np.ndarray, energies: np.ndarray) -> float:
    """RMS width of ``|ρ(ε, ε+Δ)|`` in the off-diagonal direction Δ.

    A pure Gaussian wavepacket has coherence length equal to its spectral
    width; ion entanglement shortens it — the direct signature seen in the
    reconstructed argon matrices.
    """
    n = len(energies)
    de = energies[1] - energies[0]
    offsets = np.arange(-(n - 1), n) * de
    mass = np.array([
        np.sum(np.abs(np.diagonal(rho, offset=k))) for k in range(-(n - 1), n)
    ])
    mass = mass / mass.sum()
    mean = np.sum(offsets * mass)
    return float(np.sqrt(np.sum((offsets - mean) ** 2 * mass)))


# ---------------------------------------------------------------------------
# KRAKEN measurement: forward model and reconstruction
# ---------------------------------------------------------------------------

def kraken_signal(
    rho: np.ndarray,
    energies: np.ndarray,
    delta_omega: float,
    delays: np.ndarray,
    noise: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Forward model of the KRAKEN delay scan at probe splitting δω.

    The bichromatic probe transfers population from the pair
    ``(ε, ε + δω)`` to a common sideband; interference of the two pathways
    makes the sideband yield oscillate with pump–probe delay τ:

    ``S(ε, τ) = ρ(ε, ε) + ρ(ε+δω, ε+δω)
    + 2 |ρ(ε, ε+δω)| cos(δω·τ + arg ρ(ε, ε+δω))``

    (unit probe couplings absorbed).  Optionally adds Gaussian noise —
    the knob for testing reconstruction robustness.

    Parameters
    ----------
    rho : numpy.ndarray
        Photoelectron density matrix on ``energies``.
    energies : numpy.ndarray
        Uniform energy grid.
    delta_omega : float
        Probe frequency splitting; must be (close to) a multiple of the
        grid spacing.
    delays : numpy.ndarray
        Pump–probe delays (units 1/energy, ħ = 1).
    noise : float
        Standard deviation of additive Gaussian noise on the signal.
    rng : numpy.random.Generator, optional
        Random source when ``noise > 0``.

    Returns
    -------
    numpy.ndarray, shape (n_E − shift, n_delays)
        Sideband signal for every base energy ε and delay.
    """
    de = energies[1] - energies[0]
    shift = int(round(delta_omega / de))
    if shift < 1 or shift >= len(energies):
        raise ValueError("delta_omega must map to 1..n-1 grid steps")
    diag = np.real(np.diag(rho))
    coh = np.diagonal(rho, offset=shift)  # ρ(ε, ε+δω)
    n = len(coh)
    S = (
        diag[:n, None]
        + diag[shift:shift + n, None]
        + 2.0 * np.abs(coh)[:, None]
        * np.cos(delta_omega * delays[None, :] + np.angle(coh)[:, None])
    )
    if noise > 0:
        rng = rng or np.random.default_rng()
        S = S + rng.normal(scale=noise, size=S.shape)
    return S


def kraken_reconstruct(
    energies: np.ndarray,
    delta_omegas: Sequence[float],
    signals: Sequence[np.ndarray],
    delays: np.ndarray,
    diagonal: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Reconstruct the density matrix from KRAKEN delay scans.

    Each subdiagonal ``ρ(ε, ε + δω)`` is retrieved by least-squares
    projection of each delay trace onto the model ``d + 2A cos(δω τ + φ)``
    (regressors ``[1, cos δωτ, sin δωτ]``), which is exact for any delay
    window — including windows spanning a non-integer number of
    oscillation periods, where naive lock-in projections would mix the DC
    populations into the coherence estimate.

    The diagonal (populations) is taken from ``diagonal`` if given, else
    from the fitted DC terms at the smallest δω.  Hermiticity is enforced
    by construction; subdiagonals not probed remain zero, so supply δω
    values covering the coherence structure of interest.

    Returns
    -------
    numpy.ndarray
        Hermitian reconstruction of ρ on the full grid (unmeasured
        subdiagonals zero).
    """
    de = energies[1] - energies[0]
    n = len(energies)
    rho = np.zeros((n, n), dtype=complex)
    dc_store = None

    for dw, S in zip(delta_omegas, signals):
        shift = int(round(dw / de))
        A = np.stack(
            [np.ones_like(delays), np.cos(dw * delays), np.sin(dw * delays)],
            axis=1,
        )
        coef, *_ = np.linalg.lstsq(A, S.T, rcond=None)
        coh = (coef[1] - 1j * coef[2]) / 2.0
        idx = np.arange(len(coh))
        rho[idx, idx + shift] = coh
        rho[idx + shift, idx] = np.conj(coh)
        if dc_store is None:
            dc_store = (shift, np.real(coef[0]))

    if diagonal is not None:
        np.fill_diagonal(rho, np.real(diagonal))
    else:
        shift0, base = dc_store  # base(ε) = ρ(ε,ε) + ρ(ε+δω, ε+δω)
        diag = np.zeros(n)
        # backward substitution assuming negligible population at the top
        # grid edge (wavepackets compactly supported)
        for i in range(len(base) - 1, -1, -1):
            diag[i] = base[i] - diag[i + shift0]
        np.fill_diagonal(rho, np.maximum(diag, 0.0))
    return rho
