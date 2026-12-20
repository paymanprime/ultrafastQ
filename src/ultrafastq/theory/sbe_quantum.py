# SPDX-License-Identifier: MIT
"""Two-band semiconductor Bloch equations with quantized driving fields.

Solid-state HHG under quantum light in the picture of Gothelf, Lange and
Madsen (PRA 111, 063105 (2025)), computed as the driver's P-distribution over coherent field
components — each component propagated through the *classical* two-band
semiconductor Bloch equations (SBE), then ensemble-averaged.

The SBE solved per field component (moving-frame/acceleration-theorem
form, one dimension, dipole approximation):

``dπ_k/dt = −[i ε_g(κ(t)) + 1/T₂] π_k − i Ω(t) (1 − 2 n_k)``,
``dn_k/dt = −2 Im[Ω*(t) π_k]``,   κ(t) = k + a·A(t),  Ω(t) = d·E(t),

with the dimensionless crystal momentum k ∈ [−π, π), the lattice constant
a, tight-binding bands ε_c = E_g/2 + (Δ_c/2)(1 − cos κ),
ε_v = −E_g/2 − (Δ_v/2)(1 − cos κ), and the band gap ε_g = ε_c − ε_v.
Radiation comes from the intraband current of the electrons in the
conduction band and the holes they leave in the valence band,
``J = ⟨[v_c(κ) − v_v(κ)] n_k⟩_k`` with the group velocities
v_c = a ∂ε_c/∂κ = a (Δ_c/2) sin κ and v_v = a ∂ε_v/∂κ = −a (Δ_v/2) sin κ
(a filled valence band carries no current), plus the interband
polarization ``P = ⟨d π_k⟩_k + c.c.``; the spectrum is that of
dJ/dt + d²P/dt².

Analytic anchors (test suite): a coherent driver through
:func:`sbe_quantum_spectrum` reproduces the classical SBE spectrum
*exactly*; the weak-field interband response peaks at the band gap; odd
harmonics dominate in the centrosymmetric band structure; BSV drivers
extend the cutoff at equal mean intensity (the paper's headline).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.integrate import cumulative_trapezoid


def sbe_spectrum(
    E0: float,
    omega: float,
    E_gap: float = 0.12,
    delta_c: float = 0.08,
    delta_v: float = 0.04,
    dipole: float = 0.3,
    lattice_a: float = 8.0,
    T2_cycles: float = 1.0,
    n_k: int = 96,
    n_cycles: float = 8.0,
    pts_per_cycle: int = 160,
    field_fn=None,
    harmonic_max: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classical-driver two-band SBE harmonic spectrum (a.u.).

    Parameters
    ----------
    E0, omega : float
        Peak field and carrier frequency (a.u.).
    E_gap : float
        Band gap at κ = 0 (a.u.); 0.12 ≈ 3.3 eV (ZnO-like).
    delta_c, delta_v : float
        Conduction/valence bandwidths (a.u.).
    dipole : float
        Transition dipole d (a.u.), k-independent (compact model).
    lattice_a : float
        Lattice constant a (a.u.); the Peierls/acceleration-theorem crystal
        momentum is κ(t) = k + a·A(t) with dimensionless k ∈ [−π, π), and
        the group velocities are a ∂ε/∂κ.
    T2_cycles : float
        Dephasing time in optical cycles (short T₂ cleans the plateau —
        the standard solid-HHG practice).
    n_k : int
        Brillouin-zone grid points.
    field_fn : callable, optional
        Custom waveform E(t); composes with pump–probe drivers.

    Returns
    -------
    (harmonics, spectrum) : tuple of numpy.ndarray
    """
    T = 2 * np.pi / omega
    n_t = int(n_cycles * pts_per_cycle)
    t = np.linspace(0.0, n_cycles * T, n_t)
    dt = t[1] - t[0]
    if field_fn is not None:
        E = np.asarray(field_fn(t), dtype=float)
    else:
        E = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
    A = -cumulative_trapezoid(E, t, initial=0.0)

    k = np.linspace(-np.pi, np.pi, n_k, endpoint=False)
    T2 = T2_cycles * T

    def eps_g(kappa):
        return (E_gap + 0.5 * delta_c * (1 - np.cos(kappa))
                + 0.5 * delta_v * (1 - np.cos(kappa)))

    def v_cv(kappa):
        # group velocity of the conduction electron minus that of the valence band, a d(eps_c - eps_v)/d kappa
        return lattice_a * 0.5 * (delta_c + delta_v) * np.sin(kappa)

    pi_k = np.zeros(n_k, dtype=complex)
    nk = np.zeros(n_k)
    J = np.zeros(n_t)
    P = np.zeros(n_t)

    def rhs(pi_, n_, kappa, Efield):
        Om = dipole * Efield
        dpi = -(1j * eps_g(kappa) + 1.0 / T2) * pi_ - 1j * Om * (1.0 - 2.0 * n_)
        dn = -2.0 * np.imag(np.conj(Om) * pi_)
        return dpi, dn

    for i in range(n_t):
        kappa = k + lattice_a * A[i]
        # the currents of the state at t_i, with the bands at the same time
        J[i] = float(np.sum(v_cv(kappa) * nk)) / n_k
        P[i] = float(np.sum(dipole * np.real(pi_k))) * 2.0 / n_k
        if i == n_t - 1:
            break
        # RK4 step to t_{i+1}
        Emid = 0.5 * (E[i] + E[i + 1])
        kmid = k + lattice_a * 0.5 * (A[i] + A[i + 1])
        knext = k + lattice_a * A[i + 1]
        k1p, k1n = rhs(pi_k, nk, kappa, E[i])
        k2p, k2n = rhs(pi_k + 0.5 * dt * k1p, nk + 0.5 * dt * k1n, kmid, Emid)
        k3p, k3n = rhs(pi_k + 0.5 * dt * k2p, nk + 0.5 * dt * k2n, kmid, Emid)
        k4p, k4n = rhs(pi_k + dt * k3p, nk + dt * k3n, knext, E[i + 1])
        pi_k = pi_k + (dt / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
        nk = np.clip(nk + (dt / 6.0) * (k1n + 2 * k2n + 2 * k3n + k4n), 0.0, 1.0)

    w = np.hanning(n_t)
    om = np.fft.rfftfreq(n_t, dt) * 2 * np.pi
    # dJ/dt + d²P/dt² taken spectrally (iΩ J − Ω² P); dt-normalized (grid-invariant)
    spec = np.abs((1j * om * np.fft.rfft(J * w) - om**2 * np.fft.rfft(P * w)) * dt) ** 2
    freqs = om / omega
    if harmonic_max is not None:
        keep = freqs <= harmonic_max
        freqs, spec = freqs[keep], spec[keep]
    return freqs, spec


def sbe_quantum_spectrum(
    driver: str,
    mean_E0: float,
    omega: float,
    n_modes: int = 1,
    n_intensity_samples: int = 12,
    i_max_factor: float = 6.0,
    **sbe_kwargs,
) -> dict:
    """SBE spectrum under a quantum driver: P(I)-weighted coherent ensemble.

    The quantized-field SBE reduces (for bright drivers, decoupled-mode
    regime) to the coherent-component average of classical SBE solutions —
    the same structure as the gas-phase quantum ensemble, here applied to
    the solid response (Gothelf–Lange–Madsen 2025).  A coherent driver
    returns the classical spectrum exactly.

    Returns
    -------
    dict
        Same schema as :func:`ultrafastq.qhhg.quantum_hhg_spectrum`.
    """
    from ..semiclassical.sfa import spectrum_cutoff
    from ..states.core import intensity_distribution

    if driver == "coherent":
        h, s = sbe_spectrum(mean_E0, omega, **sbe_kwargs)
        c = spectrum_cutoff(h, s)
        return {"harmonics": h, "spectrum": s, "classical_spectrum": s,
                "cutoff": c, "classical_cutoff": c, "convention": "current_derivative"}

    I_grid, Pd = intensity_distribution(driver, mean_E0**2, n_modes=n_modes,
                                        n_points=1200,
                                        i_max_factor=i_max_factor)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (Pd[1:] + Pd[:-1])
                                           * np.diff(I_grid))])
    cdf /= cdf[-1]
    probs = (np.arange(n_intensity_samples) + 0.5) / n_intensity_samples
    nodes = np.maximum(np.interp(probs, cdf, I_grid), 1e-4 * mean_E0**2)

    spectrum = None
    for I_k in nodes:
        h, s = sbe_spectrum(np.sqrt(I_k), omega, **sbe_kwargs)
        spectrum = s / len(nodes) if spectrum is None else spectrum + s / len(nodes)
    h_cl, s_cl = sbe_spectrum(mean_E0, omega, **sbe_kwargs)
    return {
        "harmonics": h,
        "spectrum": spectrum,
        "classical_spectrum": s_cl,
        "cutoff": spectrum_cutoff(h, spectrum),
        "classical_cutoff": spectrum_cutoff(h_cl, s_cl),
        "convention": "current_derivative",
    }
