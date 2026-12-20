# SPDX-License-Identifier: MIT
"""Quantum-optical attosecond streaking certification.

PREPRINT provenance: Stammer, Rivera-Dean, Pisanty & Lewenstein,
"Attosecond metrology of bright quantum light" (arXiv:2607.06395,
2026); Zhou & He, "Attosecond Access to the Quantum Noise of Light"
(arXiv:2604.13485, 2026). Peer-reviewed once published — flagged per
house convention.

The protocol: an attosecond XUV pulse ionizes at delay τ into a strong
IR dressing field; the photoelectron momentum shifts by the IR vector
potential, ``p → p₀ − κ f(τ) X̂_{ωτ}``, where ``X̂_θ = x̂ cos θ + p̂ sin θ`` is
the field quadrature at phase θ = ωτ. Conventions (stated in release
2.32.0): the delay τ is the XUV arrival time on the dressing field's time
axis; the electron has charge −1 and ``A = −∫E dt``, so an electron born
at τ with momentum p₀ leaves with ``p₀ − A(τ)``; the mode's vector potential
is ``A(t) = κ f X̂_{ωt}`` (``A₁(â e^{−iωt} + â† e^{iωt})`` with ``κ = √2 A₁``), so
``X̂_{ωτ}`` is the quadrature of the vector potential at the release time and
the electric field ``E = −∂A/∂t`` is ``ωκ X̂_{ωt−π/2}`` (for constant f).  The
SFA spectrogram :func:`ultrafastq.measure.sfa_streaking_spectrogram` follows
the same conventions. The photoelectron spectrogram therefore
SAMPLES THE FIELD QUADRATURE STATISTICS delay by delay:

* first moment  ⟨p(τ)⟩ = p₀ − κ f(τ)⟨X̂_{ωτ}⟩ — oscillates at ω with
  amplitude ∝ the COHERENT displacement |α| and phase φ (squeezing
  never enters the mean);
* second central moment ⟨Δp²(τ)⟩ = σ₀² + κ² f²(τ) Var(X̂_{ωτ}) — for a
  squeezed state Var(X̂_θ) = ½[cosh 2r − sinh 2r cos(2θ − θ_s)]
  MODULATES AT 2ω with the squeezing phase θ_s; a coherent state gives
  a flat (shot-noise) variance.

Certification: the minimum field-quadrature variance extracted from
the 2ω fit falls below the shot-noise reference ⇒ squeezing certified.

IDENTIFIABILITY. The trace alone does not determine κ: the
first moment gives κ√2|α| and the second κ²Var(X̂). The vacuum reference
κ²/2 must therefore be MEASURED — by a coherent-state calibration run in
the same mode with the same photoelectron source — and its statistical
uncertainty propagated into the certification statistic
(:func:`ultrafastq.expdata.calibration_reference`,
:func:`ultrafastq.expdata.certify_against_calibration`). The
``coupling``/``sigma0_sq`` metadata of simulated traces play the role of
that calibration; the vacuum-units retrieval of :func:`certify_squeezing`
is exact only because it uses them.

CLASSICAL CONFOUNDERS. A classical mixture of coherent states with
amplitude, phase, CEP or delay-jitter noise also produces a 2ω-modulated
variance (:func:`classical_noise_trace`), but its minimum is AT the
vacuum level, never below: classical randomness adds a positive
variance to the isotropic vacuum noise. The classical family is therefore
the null hypothesis of the certification, and the reference-based test
compares the squeezed run with the best classical mixture
(:func:`ultrafastq.expdata.classical_alternative_test`). What classical
noise can do is mask squeezing and, if the reference is mis-calibrated,
produce false certifications — which is why the calibration uncertainty
enters the statistic.

FINITE WAVEPACKET AND FEW-CYCLE DRESSING. The impulsive single-mode
model assumes an electron released at one instant into one mode.
``wavepacket=dict(tau_e, chirp)`` averages over a Gaussian release-time
distribution: the quantum modulation depth is reduced by B⁴ with
B = exp(−ω²τ_e²/2) (anti-squeezing leaks into the minimum,
V_min,eff = V_X + ½(V_P − V_X)(1 − B⁴)), and the bright mean field adds
the classical streaking blur 2|α|²·½(1−B²)(1−B²cos2θ) at the delay phase
θ = ωτ − arg α, which cancels only against a coherent reference measured
with the same |α| and the same wavepacket; without one, what it adds to
the minimum depends on the angle between the squeezed quadrature and the
coherent amplitude (:func:`certification_limits`). ``mode_frequencies``
allows distinct carrier frequencies (few-cycle, multimode dressing):
the composite quadrature's 2ω contrast dephases across the bandwidth.

The g²(0) example (:func:`g2_blind_spot_demo`) is a CONSTRUCTED case:
two balanced degenerate BSV modes of n̄ photons each have
g² = 1 + 2/M + 1/(M n̄) ≈ 2, the thermal value, as expected for M = 2; it
illustrates that a single second-order moment can coincide for a
squeezed multimode field and a thermal one while the delay-resolved
quadrature variance separates them — not a general failure of
intensity correlations, which resolve M and n̄ once more moments or
modes are measured.  Its certification of the BSV's squeezing is that of
the impulsive limit.

Reuses: single/multimode Gaussian machinery; cross-validated against
the parametrized Zhou–He forward model
:func:`ultrafastq.atto_interferometry.streaking_quantum_noise`.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from ..gaussian_multimode import MultimodeGaussianState
from ..states.core import GaussianState

# ---------------------------------------------------------------------------
# field-quadrature statistics of the dressing state
# ---------------------------------------------------------------------------

def _quadrature_vector(state, thetas, weights) -> np.ndarray:
    """Coefficient vector u of the streaked quadrature Σ_k w_k X̂^(k)_{θ_k}."""
    if isinstance(state, GaussianState):
        return np.array([np.cos(thetas[0]), np.sin(thetas[0])]) * weights[0]
    n = state.n_modes
    u = np.zeros(2 * n)
    for k in range(n):
        u[2 * k] = np.cos(thetas[k]) * weights[k]
        u[2 * k + 1] = np.sin(thetas[k]) * weights[k]
    return u


def _linear_form(state, u: np.ndarray) -> tuple[float, float]:
    return (float(u @ state.mean), float(u @ state.cov @ u))


def _quadrature_stats(state: Union[GaussianState,
                                   MultimodeGaussianState],
                      theta: float) -> tuple[float, float]:
    """(⟨X̂_θ⟩, Var X̂_θ) of the dressing field.

    Single mode: X̂_θ = cos θ x̂ + sin θ p̂. Multimode (degenerate comb
    of N modes at the same carrier): the streaked quadrature is the
    symmetric composite X̂_θ = Σ_k X̂_θ^(k)/√N.
    """
    if isinstance(state, GaussianState):
        return _linear_form(state, _quadrature_vector(state, [theta], [1.0]))
    n = state.n_modes
    return _linear_form(state, _quadrature_vector(state, [theta] * n, [1.0 / np.sqrt(n)] * n))


def wavepacket_nodes(tau_e: float, n_nodes: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Gauss–Hermite release-time nodes and weights for a Gaussian
    photoelectron wavepacket of rms duration ``tau_e`` (a.u.)."""
    if tau_e <= 0:
        return np.zeros(1), np.ones(1)
    x, w = np.polynomial.hermite_e.hermegauss(int(n_nodes))
    return tau_e * x, w / w.sum()


def blur_factor(omega: float, tau_e: float) -> float:
    """``B = exp(−ω²τ_e²/2)``: the Fourier weight of a Gaussian release-time
    distribution at the dressing frequency."""
    return float(np.exp(-0.5 * (omega * tau_e) ** 2))


# ---------------------------------------------------------------------------
# the spectrogram
# ---------------------------------------------------------------------------

def streaking_trace(
    state: Union[GaussianState, MultimodeGaussianState],
    delays: np.ndarray,
    omega: float = 0.057,
    coupling: float = 0.08,
    p0: float = 2.0,
    sigma0_sq: float = 2e-4,
    envelope: Optional[np.ndarray] = None,
    p_grid: Optional[np.ndarray] = None,
    wavepacket: Optional[dict] = None,
    mode_frequencies: Optional[np.ndarray] = None,
    couplings: Optional[np.ndarray] = None,
) -> dict:
    """Delay-resolved photoelectron spectrogram of a quantum IR field.

    Impulsive single-mode model: ``P(p; τ)`` is Gaussian with mean ``p₀ − κ f(τ)⟨X̂_{ωτ}⟩`` and variance ``σ₀² + κ²
    f²(τ) Var(X̂_{ωτ})`` (σ₀² = intrinsic XUV-bandwidth width); with a ``wavepacket`` it is the mixture of these
    Gaussians over the release time, which is not Gaussian. An electron (charge −1) released at the XUV arrival time
    τ leaves with ``p₀ − A(τ)``, ``A = −∫E dt``, and the mode's vector potential is ``A(τ) = κ f(τ) X̂_{ωτ}`` (module
    docstring), the convention of :func:`ultrafastq.measure.sfa_streaking_spectrogram` as well. ``coupling`` is the
    momentum kick per unit quadrature, ``κ = √(4π/(ωV))`` for a mode of quantization volume V
    (:func:`coupling_from_mode_volume`); the default 0.08 a.u. is a confined mode of about (1.7 nm)³, a free-space (10
    µm)³ focus gives 1.8×10⁻⁷ a.u., and only ``ρ = κ²/2σ₀²`` matters for a certification (:func:`certification_regime`).

    The defaults ``sigma0_sq = 2e-4`` and ``coupling = 0.08`` give ρ = 16,
    outside the regime the capability registry states for this function
    (ρ ≤ 10): a photoelectron that narrow lasts at least 1/(2p₀σ₀) =
    17.7 a.u. (428 as) when transform-limited, about 1/ω, where the
    impulsive model overstates the 2ω modulation (``wavepacket`` with that
    duration keeps B⁴ = 0.13 of it).  A self-consistent impulsive case is
    ``sigma0_sq = 0.01`` (ρ = 0.32, the case study of
    :func:`certification_regime` and of the paper); the default stays for
    the stored records and notebooks that use it (stated).

    Parameters
    ----------
    wavepacket : dict, optional
        ``{"tau_e": rms release-time spread (a.u.), "chirp": dp₀/dt (a.u.,
        default 0), "n_nodes": Gauss–Hermite nodes (default 32)}``.  The
        electron released at ``τ + t``, ``t ~ N(0, τ_e²)``, sees the
        quadrature at phase ``ω(τ + t)``: its momentum is Gaussian given
        ``t``, and the momentum law at a delay is the mixture of these
        Gaussians over ``t``.  The moments (``"mean_p"``, ``"var_p"``) are
        those of the mixture, by Gauss–Hermite quadrature; the variance
        splits into the release-time-averaged quantum variance and the
        classical spread of the mean (``"var_p_quantum"``,
        ``"var_p_blur"``); a chirp correlates the initial momentum with
        the release time (``p₀ + chirp·t``).  The spectrogram is the
        mixture itself, summed over release times dense enough that
        neighbouring components overlap: for a bright field
        (``κ|α|ωτ_e`` not small against the width of one component) it is
        flat-topped or two-peaked where the mean field crosses zero and
        skewed at its extrema, with the kurtosis far from 3.  The trace
        carries ``"momentum_law": "release_time_mixture"`` and the state's
        mean and covariance, from which
        :func:`ultrafastq.expdata.sample_streaking_counts` draws electrons
        of that law; without a wavepacket the law is ``"gaussian"``.
    mode_frequencies, couplings : arrays, optional
        For a multimode state, the carrier frequency and coupling of each
        mode (few-cycle, multimode dressing), one entry per mode.  Default:
        all modes at ``omega`` with couplings ``coupling/√N`` (the
        symmetric composite of a degenerate comb).  Either is taken as
        given without the other: ``couplings`` alone keeps every mode at
        ``omega``.  The streaked quadrature is ``Σ_j (κ_j/κ) X̂^{(j)}``,
        returned as ``"mode_weights"``.

    Returns the spectrogram (if ``p_grid`` is given) plus the exact moment
    curves and the metadata needed by the downstream fits.
    """
    tau = np.asarray(delays, dtype=float)
    f = (np.ones_like(tau) if envelope is None
         else np.asarray(envelope, dtype=float))
    single = isinstance(state, GaussianState)
    n = 1 if single else state.n_modes
    freqs = np.full(n, float(omega)) if mode_frequencies is None else np.asarray(mode_frequencies, dtype=float)
    if freqs.shape != (n,):
        raise ValueError("mode_frequencies must have one entry per mode")
    if couplings is None:
        wts = np.full(n, 1.0 / np.sqrt(n))
    else:
        wts = np.asarray(couplings, dtype=float) / float(coupling)
        if wts.shape != (n,):
            raise ValueError("couplings must have one entry per mode")
    wp = dict(tau_e=0.0, chirp=0.0, n_nodes=32)
    if wavepacket:
        wp.update(wavepacket)
    t_nodes, w_nodes = wavepacket_nodes(float(wp["tau_e"]), int(wp["n_nodes"]))
    means, varis, vq, vb = [], [], [], []
    for tt, ff in zip(tau, f):
        m_nodes, v_nodes = [], []
        for tn in t_nodes:
            u = _quadrature_vector(state, freqs * (tt + tn), wts)
            mx, vx = _linear_form(state, u)
            m_nodes.append(p0 + wp["chirp"] * tn - coupling * ff * mx)
            v_nodes.append(coupling**2 * ff**2 * vx)
        m_nodes, v_nodes = np.array(m_nodes), np.array(v_nodes)
        m = float(w_nodes @ m_nodes)
        v_quant = float(w_nodes @ v_nodes)
        v_blur = float(w_nodes @ (m_nodes - m) ** 2)
        means.append(m)
        vq.append(v_quant)
        vb.append(v_blur)
        varis.append(sigma0_sq + v_quant + v_blur)
    means, varis = np.array(means), np.array(varis)
    mixture = float(wp["tau_e"]) > 0
    out = {
        "delays": tau, "mean_p": means, "var_p": varis,
        "var_p_quantum": np.array(vq), "var_p_blur": np.array(vb),
        "omega": float(omega), "coupling": float(coupling),
        "p0": float(p0), "sigma0_sq": float(sigma0_sq), "envelope": f,
        "wavepacket": wp, "blur_factor": blur_factor(float(omega), float(wp["tau_e"])),
        "mode_frequencies": freqs, "mode_weights": wts,
        "momentum_law": "release_time_mixture" if mixture else "gaussian",
        "state_mean": np.array(state.mean, dtype=float), "state_cov": np.array(state.cov, dtype=float),
        "provenance": "preprint:arXiv-2607.06395/2604.13485",
    }
    if p_grid is not None:
        pg = np.asarray(p_grid, dtype=float)
        if mixture:
            P = np.array([_mixture_density(out, k, pg) for k in range(tau.size)])
        else:
            P = np.array([np.exp(-(pg - m) ** 2 / (2 * v))
                          / np.sqrt(2 * np.pi * v)
                          for m, v in zip(means, varis)])
        out["p_grid"] = pg
        out["spectrogram"] = P
    return out


def release_time_moments(trace: dict, k: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of the momentum of an electron released at ``delays[k] + t`` (``t``: an array of release
    times, a.u.) in the trace of :func:`streaking_trace`: ``p₀ + chirp·t − κ f ⟨Q(τ + t)⟩`` and ``σ₀² + κ² f² Var Q(τ + t)``
    for the streaked quadrature ``Q(τ + t) = Σ_j w_j X̂^{(j)}_{ω_j(τ + t)}`` of the dressing state. The momentum law at
    the delay is the mixture of these Gaussians over ``t ~ N(0, τ_e²)``."""
    t = np.asarray(t, dtype=float)
    freqs, wts = np.asarray(trace["mode_frequencies"], float), np.asarray(trace["mode_weights"], float)
    theta = np.outer(float(trace["delays"][k]) + t, freqs)
    u = np.empty((t.size, 2 * freqs.size))
    u[:, 0::2] = np.cos(theta) * wts
    u[:, 1::2] = np.sin(theta) * wts
    kf = float(trace["coupling"]) * float(trace["envelope"][k])
    mean = float(trace["p0"]) + float(trace["wavepacket"]["chirp"]) * t - kf * (u @ np.asarray(trace["state_mean"], float))
    var = float(trace["sigma0_sq"]) + kf**2 * np.einsum("ni,ij,nj->n", u, np.asarray(trace["state_cov"], float), u)
    return mean, var


def _mixture_density(trace: dict, k: int, p_grid: np.ndarray) -> np.ndarray:
    """The momentum density at delay ``k`` of a trace with a wavepacket: the Gaussians of :func:`release_time_moments`
    summed over release times on a uniform grid of ±6 τ_e with their Gaussian weights. The grid is refined until the
    means of neighbouring components lie within a third of the narrowest component's width, so that the sum is the
    smooth mixture and not a comb of its nodes."""
    tau_e = float(trace["wavepacket"]["tau_e"])
    n = 129
    while True:
        x = np.linspace(-6.0, 6.0, n)
        mean, var = release_time_moments(trace, k, tau_e * x)
        if n >= 16385 or np.max(np.abs(np.diff(mean))) <= np.sqrt(var.min()) / 3.0:
            break
        n = 2 * (n - 1) + 1
    w = np.exp(-0.5 * x * x)
    w = w / w.sum()
    dens = np.zeros_like(p_grid, dtype=float)
    for lo in range(0, n, 512):                                   # in blocks: a bounded (nodes x momenta) array
        m, v, ww = mean[lo:lo + 512, None], var[lo:lo + 512, None], w[lo:lo + 512, None]
        dens += np.sum(ww * np.exp(-(p_grid[None, :] - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v), axis=0)
    return dens


def classical_noise_trace(
    alpha_abs: float,
    delays: np.ndarray,
    omega: float = 0.057,
    coupling: float = 0.08,
    p0: float = 2.0,
    sigma0_sq: float = 2e-4,
    phi: float = 0.0,
    amplitude_noise: float = 0.0,
    phase_noise: float = 0.0,
    delay_jitter: float = 0.0,
    tau_e: float = 0.0,
    envelope: Optional[np.ndarray] = None,
) -> dict:
    """Streaking moments of a CLASSICAL mixture of coherent states.

    Shot-to-shot relative amplitude noise ``ε_a ~ N(0, s_a²)``, phase (CEP)
    noise ``ε_φ ~ N(0, s_φ²)``, delay jitter ``ε_τ ~ N(0, s_τ²)`` and a
    Gaussian release-time spread ``tau_e`` combine into the effective
    phase spread ``s² = s_φ² + ω²(s_τ² + τ_e²)`` of the classical mean
    field (for the classical part a release-time spread is equivalent to
    delay jitter).  With ``θ = ωτ − φ`` and closed-form Gaussian averages,

    ``⟨p⟩ = p₀ − κ f √2|α| e^{−s²/2} cos θ``,

    ``Var p = σ₀² + κ² f² [ ½ + 2|α|² ((1+s_a²)·½(1 + e^{−2s²} cos 2θ) − e^{−s²} cos²θ ) ]``.

    The bracket is a variance and hence ≥ 0: every classical mixture has a
    field-variance minimum AT or ABOVE the vacuum level ½ (with a 2ω
    modulation whose maximum exceeds it).  Returns the moments in the
    same format as :func:`streaking_trace`, the classical bracket and the
    apparent ``var_min`` of a naive vacuum-units retrieval (≥ ½).

    The momentum law at a delay is the mixture over the shots of the
    coherent state's Gaussian, ``N(p₀ − κ f √2|α|(1 + ε_a) cos(θ + ε), σ₀² +
    κ²f²/2)`` with ``ε ~ N(0, s²)``.  Amplitude noise alone shifts the mean
    linearly and leaves it Gaussian (``"momentum_law": "gaussian"``); a
    phase spread ``s > 0`` does not (``"classical_mixture"``), and
    :func:`ultrafastq.expdata.sample_streaking_counts` draws electrons of
    that mixture.

    ``phi`` is the phase of the coherent amplitude ``α = |α|e^{iφ}``, in the convention of :func:`streaking_trace`
    (``⟨X̂_{ωτ}⟩ = √2|α| cos(ωτ − φ)``): without noise the trace equals the streaking trace of the coherent state, and
    :func:`first_moment_displacement` returns φ.
    """
    tau = np.asarray(delays, dtype=float)
    f = (np.ones_like(tau) if envelope is None else np.asarray(envelope, dtype=float))
    s2 = phase_noise**2 + omega**2 * (delay_jitter**2 + tau_e**2)
    sa2 = amplitude_noise**2
    th = omega * tau - phi                       # the convention of streaking_trace
    mean = p0 - coupling * f * np.sqrt(2.0) * alpha_abs * np.exp(-0.5 * s2) * np.cos(th)
    bracket = ((1.0 + sa2) * 0.5 * (1.0 + np.exp(-2.0 * s2) * np.cos(2 * th))
               - np.exp(-s2) * np.cos(th) ** 2)
    var_field = 0.5 + 2.0 * alpha_abs**2 * bracket
    var = sigma0_sq + coupling**2 * f**2 * var_field
    return {
        "delays": tau, "mean_p": mean, "var_p": var,
        "var_field_units": var_field, "classical_bracket": bracket,
        "var_min_apparent": float(var_field.min()),
        "omega": float(omega), "coupling": float(coupling), "p0": float(p0),
        "sigma0_sq": float(sigma0_sq), "envelope": f,
        "noise": {"amplitude": amplitude_noise, "phase": phase_noise,
                  "delay_jitter": delay_jitter, "tau_e": tau_e},
        "alpha_abs": float(alpha_abs), "phi": float(phi), "phase_spread": float(np.sqrt(s2)),
        "momentum_law": "classical_mixture" if s2 > 0 else "gaussian",
        "provenance": "classical confounder model",
    }


def certification_limits(
    r: float, omega: float = 0.057, alpha_abs: float = 10.0,
    tau_e: Union[float, np.ndarray] = 0.0, calibrated: bool = True,
    squeezing_angle: float = 0.0,
) -> dict:
    """Effective minimum field variance with a finite photoelectron
    wavepacket, and the longest wavepacket at which squeezing r is still
    certifiable.

    With ``B = exp(−ω²τ_e²/2)``, ``V_X = e^{−2r}/2``, ``V_P = e^{2r}/2``:
    quantum part ``V_min,eff = V_X + ½(V_P − V_X)(1 − B⁴)`` (anti-squeezing
    leaks into the minimum because the electron samples a spread of
    phases).  The bright mean field adds the classical blur
    ``|α|²(1 − B²)(1 − B² cos 2θ)`` at the delay phase θ = ωτ − arg α (the
    spread of the mean shift over the release times), which cancels only
    against a coherent reference taken with the same |α| and wavepacket
    (``calibrated=True``).

    ``squeezing_angle`` χ is the angle in phase space between the squeezed
    quadrature and the coherent amplitude: 0 for amplitude-squeezed light
    (the default), π/2 for phase-squeezed light.  It sets where the quantum
    minimum lies on the blur: the field variance of the trace is
    ``½(V_X + V_P) − a cos(2θ − 2χ) + |α|²(1 − B²) − b cos 2θ`` with
    ``a = ½(V_P − V_X)B⁴`` and ``b = |α|²(1 − B²)B²``, and its minimum over
    the delay, which a 2ω fit of the trace returns, is

    ``V_min,uncal = ½(V_X + V_P) + |α|²(1 − B²) − √(a² + b² + 2ab cos 2χ)``.

    For amplitude-squeezed light the quantum minimum sits where the blur
    is smallest and ``V_min,uncal = V_min,eff + |α|²(1 − B²)²``, the most
    favourable alignment; for phase-squeezed light it sits where the blur
    is largest, ``|α|²(1 − B⁴)`` while the quantum modulation dominates.
    Without a calibration (``calibrated=False``) ``"v_min_effective"`` is
    ``V_min,uncal`` and depends on χ; with one it is the quantum part,
    whatever χ.  Certifiable iff that minimum is below ½.
    ``tau_e_max_calibrated`` solves ``B⁴ = 1 − (½ − V_X)/(½(V_P − V_X))``;
    ``tau_e_max_uncalibrated`` is the first duration at which
    ``V_min,uncal`` reaches ½ at the given χ (|α|² = 100, 800 nm: 91, 97
    and 97 as for r = 0.3, 0.5 and 1 at χ = 0; 14, 17 and 20 as at π/2).
    Because the leakage grows with the anti-squeezing e^{2r}, stronger
    squeezing tolerates a SHORTER wavepacket; for a given B the optimal
    squeezing is ``r_opt = ¼ ln[(1+B⁴)/(1−B⁴)]`` with
    ``V_min,eff = ½√(1 − B⁸)``, always below ½ for B < 1.

    Returns also ``"v_min_uncalibrated"`` (``V_min,uncal``, whatever
    ``calibrated``), ``"blur_at_minimum"`` (its excess over the quantum
    part) and ``"squeezing_angle"``.
    """
    tau_e = np.atleast_1d(np.asarray(tau_e, dtype=float))
    chi = float(squeezing_angle)
    B = np.exp(-0.5 * (omega * tau_e) ** 2)
    vx, vp = 0.5 * np.exp(-2 * r), 0.5 * np.exp(2 * r)
    leak = vx + 0.5 * (vp - vx) * (1.0 - B**4)

    def uncalibrated(b_factor: np.ndarray) -> np.ndarray:
        """The minimum over the delay of the trace's field variance (module docstring of the wavepacket model)."""
        a = 0.5 * (vp - vx) * b_factor**4                       # the 2ω amplitude of the quantum variance
        b = alpha_abs**2 * (1.0 - b_factor**2) * b_factor**2    # the 2ω amplitude of the blur
        return (0.5 * (vx + vp) + alpha_abs**2 * (1.0 - b_factor**2)
                - np.sqrt(np.maximum(a * a + b * b + 2.0 * a * b * np.cos(2.0 * chi), 0.0)))
    total = uncalibrated(B)
    blur = total - leak
    vmin_eff = leak if calibrated else total
    X = 1.0 - (0.5 - vx) / (0.5 * (vp - vx)) if vp > vx else 1.0
    tau_max_cal = (np.sqrt(-0.5 * np.log(X)) / omega if 0 < X < 1 else
                   (0.0 if X >= 1 else np.inf))
    # uncalibrated: the first duration at which the trace minimum reaches 1/2
    grid = np.linspace(0.0, 10.0 / omega, 20001)
    tot = uncalibrated(np.exp(-0.5 * (omega * grid) ** 2))
    above = np.where(tot >= 0.5)[0]
    if len(above) and above[0] > 0:                               # the crossing, interpolated between two grid points
        k = int(above[0])
        tau_max_uncal = float(grid[k - 1] + (0.5 - tot[k - 1]) / (tot[k] - tot[k - 1]) * (grid[k] - grid[k - 1]))
    else:
        tau_max_uncal = 0.0 if len(above) else float("inf")
    # the leakage grows with e^{2r}: for a given wavepacket there is an
    # optimal squeezing r_opt = ¼ ln[(1+B⁴)/(1−B⁴)] with
    # V_min,eff(r_opt) = ½ sqrt(1 − B⁸) < ½
    with np.errstate(divide="ignore"):
        r_opt = 0.25 * np.log((1.0 + B**4) / np.maximum(1.0 - B**4, 1e-300))
    v_min_opt = 0.5 * np.sqrt(np.maximum(1.0 - B**8, 0.0))
    return {"tau_e": tau_e, "blur_factor": B, "v_min_quantum": leak,
            "blur_at_minimum": blur, "v_min_uncalibrated": total, "v_min_effective": vmin_eff,
            "certifiable": vmin_eff < 0.5,
            "tau_e_max_calibrated": float(tau_max_cal),
            "tau_e_max_uncalibrated": tau_max_uncal,
            "squeezing_angle": chi,
            "r_optimal": r_opt, "v_min_optimal": v_min_opt,
            "v_x": vx, "v_p": vp}


# ---------------------------------------------------------------------------
# coupling scale: what κ is, and what the certification costs as it shrinks
# ---------------------------------------------------------------------------

BOHR_NM = 0.052917721          # a₀ in nm
AU_PER_NM3 = (1.0 / BOHR_NM) ** 3   # a.u. of volume per nm³ (6.75e3)
AU_PER_UM3 = AU_PER_NM3 * 1e9       # per µm³ (6.75e12)
AS_PER_AU = 24.188843265857         # attoseconds per atomic unit of time


def coupling_from_mode_volume(omega: float, volume_au: float) -> float:
    """Momentum kick per unit field quadrature, ``κ = √(4π/(ωV))`` (a.u.).

    The single-photon field of a mode of quantization volume ``V`` is ``E₁ = √(2πω/V)`` in atomic units (``√(ħω/2ε₀V)``
    in SI) and its vector potential ``A₁ = E₁/ω``: the operators are ``A(t) = A₁(â e^{−iωt} + â† e^{iωt}) = √2 A₁
    X̂_{ωt}`` and ``E = −∂A/∂t = √2 E₁ X̂_{ωt−π/2}``, a quarter period apart, and the streaking shift is the vector
    potential at the release time, so ``p → p₀ − κX̂_{ωτ}`` with ``κ = √2A₁ = √2E₁/ω``. A free-space focus of ``(10
    µm)³`` at 800 nm gives ``κ ≈ 1.8×10⁻⁷`` a.u.; the ``κ = 0.08`` a.u. of the certification case studies is the
    confined mode of :func:`mode_volume_from_coupling`, about ``(1.7 nm)³``.
    """
    return float(np.sqrt(4.0 * np.pi / (float(omega) * float(volume_au))))


def mode_volume_from_coupling(kappa: float, omega: float) -> float:
    """Quantization volume (a.u.) whose single-photon vector potential
    gives the momentum kick ``κ`` per unit quadrature: ``V = 4π/(ωκ²)``."""
    return float(4.0 * np.pi / (float(omega) * float(kappa) ** 2))


def certification_regime(
    kappa: float = 0.08,
    sigma0_sq: float = 0.01,
    omega: float = 0.057,
    p0: float = 2.0,
    tau_e: Optional[float] = None,
    reference_volume_um3: float = 1000.0,
) -> dict:
    """The dimensionless regime of a streaking certification and its cost.

    Only the ratio ``ρ = κ²/(2σ₀²)`` of the vacuum term ``κ²/2`` of the momentum variance to the intrinsic photoelectron
    width ``σ₀²`` enters the certification: the excess ``κ²(V_min − ½)`` must be resolved against a total width ``σ₀² +
    κ²V``, and the electrons per delay of the design estimate (:func:`ultrafastq.expdata.required_electrons`) scale as
    ``(1 + 1/ρ)²`` at fixed squeezing (within 15 % from ρ = 0.32 to 10⁻¹²; exactly ``ρ⁻²`` as ρ → 0). Measuring ``κ`` by
    a coherent calibration removes it from the estimator, not from this budget.

    Returns the ratio, the mode volume that ``κ`` corresponds to
    (:func:`mode_volume_from_coupling`; a.u., nm³ and cube side in nm),
    a free-space reference (``κ`` and ``ρ`` of a focal volume
    ``reference_volume_um3``) and the factor by which the reference needs
    more electrons than the given regime.  With ``tau_e`` (rms release-time
    spread, a.u.) the transform-limited bound ``σ₀² ≥ 1/(4p₀²τ_e²)``
    (``σ_Eσ_t ≥ ½`` with ``σ_E = p₀σ_p``) gives the largest ratio a
    wavepacket of that duration can reach, ``ρ_max = 2p₀²τ_e²κ²``, and the
    smallest coupling that reaches the given ratio at that duration,
    ``κ_min = √(ρ/(2p₀²τ_e²))``.
    """
    kappa, sigma0_sq, omega = float(kappa), float(sigma0_sq), float(omega)
    rho = kappa**2 / (2.0 * sigma0_sq)
    v_au = mode_volume_from_coupling(kappa, omega)
    v_ref_au = float(reference_volume_um3) * AU_PER_UM3
    k_ref = coupling_from_mode_volume(omega, v_ref_au)
    rho_ref = k_ref**2 / (2.0 * sigma0_sq)
    out = {
        "vacuum_to_width_ratio": float(rho),
        "vacuum_term": float(0.5 * kappa**2),
        "mode_volume_au": v_au,
        "mode_volume_nm3": v_au / AU_PER_NM3,
        "mode_side_nm": (v_au / AU_PER_NM3) ** (1.0 / 3.0),
        "reference": {"volume_um3": float(reference_volume_um3), "kappa": k_ref,
                      "vacuum_to_width_ratio": float(rho_ref),
                      "electron_budget_factor": float(((1.0 + 1.0 / rho_ref) / (1.0 + 1.0 / rho)) ** 2)},
        "electron_scaling": "electrons per delay ∝ (1 + 1/ρ)² at fixed r; ∝ ρ⁻² for ρ ≪ 1",
        "scope": ("impulsive single-mode streaking model; κ is the vector-potential kick per unit "
                  "quadrature of one quantized mode, so the regime is that of a confined dressing "
                  "field of the stated mode volume, not of a free-space focus"),
    }
    if tau_e is not None and tau_e > 0:
        s_min = 1.0 / (4.0 * float(p0) ** 2 * float(tau_e) ** 2)
        out["fourier_bound"] = {"tau_e": float(tau_e), "tau_e_as": float(tau_e) * AS_PER_AU,
                                "sigma0_sq_min": float(s_min),
                                "sigma0_sq_consistent": bool(sigma0_sq >= s_min * (1 - 1e-12)),
                                "ratio_max": float(kappa**2 / (2.0 * s_min)),
                                "kappa_min_for_ratio": float(np.sqrt(rho * 2.0 * s_min)),
                                "mode_volume_max_nm3": mode_volume_from_coupling(
                                    float(np.sqrt(rho * 2.0 * s_min)), omega) / AU_PER_NM3}
    return out


# ---------------------------------------------------------------------------
# moment analysis
# ---------------------------------------------------------------------------

def first_moment_displacement(trace: dict) -> dict:
    """Coherent displacement from the ω oscillation of ⟨p(τ)⟩.

    Joint lstsq of ``p₀ − κ f √2 |α| cos(ωτ − φ)``: returns |α| and the
    coherent phase φ. The mean is squeezing-blind by construction.
    """
    tau, f = trace["delays"], trace["envelope"]
    w, kap = trace["omega"], trace["coupling"]
    M = np.column_stack([f * np.cos(w * tau), f * np.sin(w * tau),
                         np.ones_like(tau)])
    c, s, p0 = np.linalg.lstsq(M, trace["mean_p"], rcond=None)[0]
    amp = float(np.hypot(c, s))
    return {
        "alpha_abs": float(amp / (np.sqrt(2.0) * kap)),
        "coherent_phase": float(np.arctan2(-s, -c) % (2 * np.pi)),
        "p0": float(p0),
    }


def second_moment_2omega(trace: dict) -> dict:
    """Squeezing signature from the 2ω modulation of ⟨Δp²(τ)⟩.

    Joint lstsq of ``σ₀² + κ² f² · ½[cosh 2r − sinh 2r cos(2ωτ−θ_s)]``:
    returns the field-quadrature variance extremes (vacuum = ½), the
    modulation depth tanh 2r, the squeezing phase θ_s, and r.
    Coherent light: depth = 0 exactly (flat shot-noise variance).
    """
    tau, f = trace["delays"], trace["envelope"]
    w, kap = trace["omega"], trace["coupling"]
    y = trace["var_p"] - trace["sigma0_sq"]
    M = np.column_stack([f**2, f**2 * np.cos(2 * w * tau),
                         f**2 * np.sin(2 * w * tau)])
    c0, c2, s2 = np.linalg.lstsq(M, y, rcond=None)[0]
    mean_v = float(c0 / kap**2)                  # ½ cosh 2r
    amp_v = float(np.hypot(c2, s2) / kap**2)     # ½ sinh 2r
    depth = amp_v / mean_v if mean_v > 0 else 0.0
    r = 0.5 * np.arctanh(min(depth, 1.0 - 1e-15)) if depth > 0 else 0.0
    return {
        "var_min": float(mean_v - amp_v),
        "var_max": float(mean_v + amp_v),
        "modulation_depth": float(depth),
        "squeeze_phase": float(np.arctan2(-s2, -c2) % (2 * np.pi)),
        "r_retrieved": float(r),
        "modulates_at_2w": bool(depth > 1e-8),
    }


def certify_squeezing(trace: dict, vacuum_reference: float = 0.5,
                      margin: float = 1e-6) -> dict:
    """Certify sub-shot-noise squeezing from the streaking trace.

    Certified iff the minimum retrieved field-quadrature variance
    falls below the calibrated shot-noise (vacuum) reference. Also
    returns the full retrieval (r, θ_s, |α|, φ) — the Zhou–He
    round-trip. Works where g²(0) fails: see
    :func:`g2_blind_spot_demo`.
    """
    m2 = second_moment_2omega(trace)
    m1 = first_moment_displacement(trace)
    return {
        "certified": bool(m2["var_min"] < vacuum_reference - margin),
        "var_min": m2["var_min"],
        "vacuum_reference": float(vacuum_reference),
        "db_below_shot_noise": float(
            10.0 * np.log10(vacuum_reference / m2["var_min"]))
        if m2["var_min"] > 0 else float("inf"),
        "r_retrieved": m2["r_retrieved"],
        "squeeze_phase": m2["squeeze_phase"],
        "alpha_abs": m1["alpha_abs"],
        "coherent_phase": m1["coherent_phase"],
    }


# ---------------------------------------------------------------------------
# the g2 blind spot
# ---------------------------------------------------------------------------

def g2_blind_spot_demo(nbar_per_mode: float = 25.0,
                       n_delays: int = 400,
                       omega: float = 0.057) -> dict:
    """A constructed example in which g²(0) cannot separate a squeezed
    multimode field from thermal light while streaking can.

    Two balanced degenerate BSV modes with n̄ photons each have
    ``g² = 1 + 2/M + 1/(M n̄) → 2`` for M = 2 (2.02 at n̄ = 25) — the
    single-mode thermal value, as expected from the mode-number law, not
    a paradox — while the delay-resolved quadrature variance of the BSV
    modulates at 2ω with depth tanh 2r and the thermal field's is flat.
    The example shows that ONE second-order intensity moment can coincide
    for the two fields; it is not a general failure of intensity
    correlations, which resolve M and n̄ once higher moments or more
    modes are measured.

    The certification (20 dB at n̄ = 25, r = 2.31) is that of the impulsive
    limit, an electron released at one instant.  Squeezing this strong
    leaks into the minimum for any wavepacket longer than
    ``"wavepacket_limit_as"`` (:func:`certification_limits`: 42 as at
    800 nm), while a transform-limited photoelectron of the trace's
    default width ``sigma0_sq = 2e-4`` lasts at least 428 as, where the
    wavepacket model gives a minimum variance far above the vacuum and
    certifies nothing.  What survives a finite wavepacket is the
    contrast: the BSV's variance modulates at 2ω, the thermal field's
    does not.
    """
    from ..bsv_source import g2_and_modenumber

    r = float(np.arcsinh(np.sqrt(nbar_per_mode)))
    bsv = MultimodeGaussianState.from_single_modes(
        [GaussianState.squeezed_vacuum(r), GaussianState.squeezed_vacuum(r)])
    n_th = 2.0 * nbar_per_mode
    thermal = GaussianState(np.zeros(2), (n_th + 0.5) * np.eye(2))
    tau = np.linspace(0.0, 6 * 2 * np.pi / omega, n_delays)
    tr_bsv = streaking_trace(bsv, tau, omega=omega)
    tr_th = streaking_trace(thermal, tau, omega=omega)
    g2_bsv = g2_and_modenumber(
        np.array([nbar_per_mode, nbar_per_mode]), "degenerate")["g2"]
    return {
        "g2_bsv": float(g2_bsv),
        "g2_thermal": 2.0,
        "g2_gap": float(abs(g2_bsv - 2.0)),
        "bsv": second_moment_2omega(tr_bsv),
        "thermal": second_moment_2omega(tr_th),
        "bsv_certified": certify_squeezing(tr_bsv)["certified"],
        "thermal_certified": certify_squeezing(tr_th)["certified"],
        "wavepacket_limit_as": certification_limits(r, omega, 0.0, 0.0)["tau_e_max_calibrated"] * AS_PER_AU,
    }
