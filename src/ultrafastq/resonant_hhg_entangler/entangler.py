# SPDX-License-Identifier: MIT
"""Resonant-media entangled harmonic combs (dressed-state engine).

After Yi, Klimkin, Brown, Smirnova, Patchkovskii, Babushkin & Ivanov,
"Generation of Massively Entangled Bright States of Light during
Harmonic Generation in Resonant Media", PRX 15, 011023 (2025)
(PEER-REVIEWED). The mechanism: in a near-resonant medium the strong
pump dresses the levels; harmonic emission that returns the system to
the SAME dressed state is coherent (classical-like displacement), but
emission that BRIDGES dressed states (|+⟩ → |−⟩) entangles light with
matter — and the second-order bridge-and-return channel
(|+⟩ → |−⟩ → |+⟩) is an effective PAIR generator across the emission
comb: squeezed/entangled harmonics arise even with a purely CLASSICAL
driver and no material correlations. The states are controlled by the
pump pulse shape because the dressed mixing angle θ(t) follows the
instantaneous Rabi frequency.

* :func:`dressed_state_transitions` — exact RWA dressed-state atlas:
  quasi-energies ±½√(Ω²+Δ²) (generalized Rabi splitting), mixing angle
  tan 2θ = Ω/Δ, the Mollow σ₋ matrix elements (center lines
  ±sin θ cos θ, sidebands cos²θ / −sin²θ at ω_L ± Ω_gen), and the
  RESONANCE ENHANCEMENT of the pair channel
  ``R = |d₋₊ d₊₋|·4 = sin²2θ = Ω²/(Ω²+Δ²)`` — maximal on resonance.
* :func:`entangled_harmonic_state` — the multimode Gaussian comb:
  coherent (diagonal-channel) displacements + rank-one pair
  correlations ξ_qq' = −κ²_pair R_eff G_q G_q' from the bridge channel,
  with the pump-shape-weighted resonance factor
  ``R_eff = ∫ f²(t) sin²2θ(t) dt / ∫ f²(t) dt`` — the pulse-shape
  control knob (for Δ ≠ 0, envelopes spending more time at high Ω give
  larger R_eff) — and the gain profile ``Ĝ_q`` over the comb, an
  assumption of the model with a centre and a width in harmonic orders
  (``gain_center``, ``gain_width``).
* :func:`squeezing_per_harmonic` — local and joint-supermode squeezing
  of the comb (reuses the multimode squeezing spectrum).
* :func:`logneg_vs_pump` — log-negativity scans vs pump peak, envelope
  shape, or detuning; anchors: E_N grows with pump control, is maximal
  near resonance; every single-harmonic-vs-rest bipartition of the
  comb is entangled — automatically so, because the rank-one pair matrix
  describes ONE squeezed supermode distributed over the comb by a passive
  network (see :func:`ultrafastq.gaussian_multimode.multipartite_structure`).

SCOPE: this is a STRUCTURAL model. It computes the symplectic form of the
output (rank of the pair matrix, resonance weighting R_eff) and takes as
inputs the coupling magnitudes κ_c, κ_p and the relative strengths of the
comb lines, the gain profile Ĝ_q; the dimensional bridge from dipole,
density, mode volume, interaction time and intermediate detuning, with its
missing steps, is
:func:`ultrafastq.resonant_hhg_entangler.microscopic_coupling_estimate`.
Every output dictionary carries ``"model_scope"`` and
``"magnitude_provenance"``, which names the couplings and the gain profile.

THE GAIN PROFILE. The pump envelope's spectrum at the detunings of the comb
lines themselves vanishes for every line but one (a ten-cycle pump is far
narrower than the 2ω spacing of the lines), so it cannot set the lines'
relative strengths; a dipole calculation would. The model assumes a profile
instead: the Fourier amplitude of the envelope's shape on a scale of
``gain_width`` harmonic orders around ``gain_center``,

    Ĝ_q ∝ ∫ f(t) exp[2πi (q − q_c)/w · t/T] dt        (T the pump duration),

normalized to its largest modulus over the comb. The default centre is the
lowest order of the comb, whatever the order of the list, and the default
width is five orders: for the sin² envelope the profile falls to zero ten
orders from its centre, and the lines H11–H19 carry |Ĝ| = 1, 0.90, 0.65,
0.35, 0.12. The supermode squeezing of the rank-one comb is
κ_p² R_eff Σ_q |Ĝ_q|², so the profile sets it together with κ_p.

Reuses: the sign-verified complex-basis pair-correlation symplectic
construction of :mod:`ultrafastq.gaussian_multimode.harmonics`, the
covariance/log-negativity machinery, and :func:`cross_g2` /
Cauchy–Schwarz witnesses.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.linalg import expm

from ..gaussian_multimode import MultimodeGaussianState
from ..gaussian_multimode.harmonics import _complex_basis
from .microscopic import STRUCTURAL_SCOPE

#: default width of the assumed gain profile over the comb, in harmonic orders
GAIN_WIDTH_ORDERS = 5.0


def _gain_coordinate(harmonic_orders: Sequence[float], gain_center: Optional[float], gain_width: float):
    """Orders q, centre q_c, width w and the reduced coordinate (q − q_c)/w of the assumed gain profile; the default
    centre is the lowest order of the comb, so that a comb is the same state in any order of its list."""
    q = np.asarray(harmonic_orders, dtype=float)
    if q.ndim != 1 or q.size == 0 or not np.all(np.isfinite(q)):
        raise ValueError("harmonic_orders is a non-empty list of finite harmonic orders")
    center = float(np.min(q)) if gain_center is None else float(gain_center)
    width = float(gain_width)
    if not np.isfinite(center) or not np.isfinite(width) or width <= 0.0:
        raise ValueError("the gain profile needs a finite centre and a positive width, both in harmonic orders")
    return q, center, width, (q - center) / width


def _gain_profile(x: np.ndarray, t: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Ĝ(x) = ∫ f(t) e^{2πi x t/T} dt over the pump, normalized to its largest modulus over the comb."""
    rate = 2.0 * np.pi / float(t[-1] - t[0])
    G = np.array([np.trapezoid(f * np.exp(1j * xx * rate * t), t) for xx in x])
    peak = np.abs(G).max()
    if not peak > 0.0:
        raise ValueError("the gain profile vanishes on every listed order: move its centre or widen it")
    return G / peak


def _gain_provenance(q: np.ndarray, center: float, width: float, G: np.ndarray) -> dict:
    """The assumed gain profile as the outputs report it."""
    return {"center": center, "width": width, "orders": q.copy(), "weights": np.abs(G),
            "form": "Fourier amplitude of the pump envelope's shape at (q - center)/width cycles per pump duration, "
                    "normalized to its largest modulus over the comb; an assumption of the model"}

# ---------------------------------------------------------------------------
# dressed-state atlas
# ---------------------------------------------------------------------------

def dressed_state_transitions(rabi: float, detuning: float,
                              omega_laser: float = 0.057) -> dict:
    """Exact RWA dressed-state structure of the resonant two-level medium.

    H = ½[[−Δ, Ω], [Ω, Δ]] in the (|e⟩, |g⟩) rotating frame:
    quasi-energies ε_± = ±½√(Ω²+Δ²); dressed states (consistent with
    the eigenvectors of this H) |+⟩ = sin θ|e⟩ + cos θ|g⟩,
    |−⟩ = cos θ|e⟩ − sin θ|g⟩ with tan 2θ = Ω/Δ (θ = π/4 on
    resonance). Emission operator σ₋ = |g⟩⟨e| has the Mollow elements
    ⟨+|σ₋|+⟩ = sin θ cos θ (center line at ω_L),
    ⟨−|σ₋|+⟩ = −sin²θ, ⟨+|σ₋|−⟩ = cos²θ (sidebands at ω_L ± Ω_gen —
    the dressed-state BRIDGES).

    The pair (bridge-and-return) channel strength is
    ``R = 4|⟨−|σ₋|+⟩⟨+|σ₋|−⟩| = sin²2θ = Ω²/(Ω²+Δ²)``: the resonance
    enhancement, maximal (=1) at Δ = 0.
    """
    Om, De = float(rabi), float(detuning)
    Og = np.sqrt(Om**2 + De**2)
    theta = 0.5 * np.arctan2(Om, De)
    c, s = np.cos(theta), np.sin(theta)
    return {
        "quasi_energies": (-0.5 * Og, +0.5 * Og),
        "splitting": float(Og),
        "mixing_angle": float(theta),
        "d_center": float(s * c),                # ⟨+|σ₋|+⟩ = −⟨−|σ₋|−⟩
        "d_bridge_mp": float(-(s**2)),           # ⟨−|σ₋|+⟩
        "d_bridge_pm": float(c**2),              # ⟨+|σ₋|−⟩
        "sideband_frequencies": (omega_laser - Og, omega_laser,
                                 omega_laser + Og),
        "resonance_enhancement": float(Om**2 / (Om**2 + De**2))
        if Og > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# pump envelopes and the shape-weighted resonance factor
# ---------------------------------------------------------------------------

def pump_envelope(t: np.ndarray, kind: str = "sin2",
                  flat_fraction: float = 0.5) -> np.ndarray:
    """Normalized pump envelope f(t) ∈ [0, 1] on the grid t ∈ [0, T].

    ``"sin2"`` — sin²(πt/T); ``"flat_top"`` — sin² ramps with a flat
    center occupying ``flat_fraction`` of the pulse (more time at peak
    Rabi frequency → larger R_eff when detuned).
    """
    T = t[-1] - t[0]
    x = (t - t[0]) / T
    if kind == "sin2":
        return np.sin(np.pi * x) ** 2
    if kind == "flat_top":
        ramp = 0.5 * (1.0 - flat_fraction)
        f = np.ones_like(x)
        up = x < ramp
        dn = x > 1.0 - ramp
        f[up] = np.sin(0.5 * np.pi * x[up] / ramp) ** 2
        f[dn] = np.sin(0.5 * np.pi * (1.0 - x[dn]) / ramp) ** 2
        return f
    raise ValueError("kind must be 'sin2' or 'flat_top'")


def effective_resonance_factor(t: np.ndarray, envelope: np.ndarray,
                               rabi_peak: float,
                               detuning: float) -> float:
    """Pump-shape-weighted pair-channel strength
    ``R_eff = ∫ f² sin²2θ(t) dt / ∫ f² dt``,
    sin²2θ(t) = Ω(t)²/(Ω(t)²+Δ²), Ω(t) = Ω₀ f(t). Equals 1 exactly on
    resonance for any shape; off resonance it rewards envelopes that
    dwell at high Ω — the pulse-shape control knob."""
    Om_t = rabi_peak * envelope
    s2 = Om_t**2 / (Om_t**2 + detuning**2 + 1e-300)
    w = envelope**2
    return float(np.trapezoid(w * s2, t) / np.trapezoid(w, t))


# ---------------------------------------------------------------------------
# the entangled comb
# ---------------------------------------------------------------------------

def _state_from_xi(xi: np.ndarray,
                   alphas: np.ndarray) -> MultimodeGaussianState:
    """Pair-correlation Gaussian state, same sign convention as
    joint_harmonic_state (generator −ξ; verified against the library's
    squeezed_vacuum orientation)."""
    n = xi.shape[0]
    W = _complex_basis(n)
    G_c = np.zeros((2 * n, 2 * n), dtype=complex)
    G_c[:n, n:] = -xi
    G_c[n:, :n] = -np.conj(xi)
    K = np.linalg.inv(W) @ G_c @ W
    if np.abs(np.imag(K)).max() > 1e-10:
        raise RuntimeError("complex leakage in symplectic generator")
    S = expm(np.real(K))
    return (MultimodeGaussianState.vacuum(n)
            .apply_symplectic(S)
            .displace(alphas))


def entangled_harmonic_state(
    harmonic_orders: Sequence[float],
    rabi_peak: float = 0.5,
    detuning: float = 0.0,
    coupling_pair: float = 0.35,
    coupling_coherent: float = 1.0,
    envelope_kind: str = "sin2",
    flat_fraction: float = 0.5,
    omega: float = 0.057,
    n_cycles: int = 10,
    n_t: int = 4000,
    include_bridge: bool = True,
    gain_center: Optional[float] = None,
    gain_width: float = GAIN_WIDTH_ORDERS,
) -> dict:
    """Multimode Gaussian comb from the dressed-state emission channels.

    Diagonal channel → displacements α_q = −i κ_c C_eff Ĝ_q; bridge
    channel → rank-one pair correlations
    ξ_qq' = −(κ_p)² R_eff Ĝ_q Ĝ_q' with R_eff the shape-weighted
    resonance factor, C_eff = ∫f²·|sin θ cos θ|dt/∫f²dt the
    center-line weight, and Ĝ_q the assumed gain profile over the comb
    (module docstring): the Fourier amplitude of the envelope's shape on a
    scale of ``gain_width`` harmonic orders around ``gain_center`` (default:
    the lowest listed order, five orders). The profile depends on the
    orders alone, so a comb listed in another order is the same state with
    its modes permuted. ``include_bridge=False`` kills the pair channel
    → an exactly coherent comb (the mechanism anchor).

    Returns
    -------
    dict
        ``"state"`` (MultimodeGaussianState), ``"r_eff"``, ``"c_eff"``,
        ``"xi"``, ``"dressed"`` (atlas at peak Rabi), ``"gain_profile"``
        (centre, width, the weights |Ĝ_q| and the form assumed) and
        ``"magnitude_provenance"``, which names the couplings and the profile.
    """
    q, center, width, x = _gain_coordinate(harmonic_orders, gain_center, gain_width)
    T = n_cycles * 2 * np.pi / omega
    t = np.linspace(0.0, T, n_t)
    f = pump_envelope(t, envelope_kind, flat_fraction)
    r_eff = effective_resonance_factor(t, f, rabi_peak, detuning)
    Om_t = rabi_peak * f
    theta_t = 0.5 * np.arctan2(Om_t, detuning)
    w2 = f**2
    c_eff = float(np.trapezoid(w2 * np.abs(np.sin(theta_t)
                                           * np.cos(theta_t)), t)
                  / np.trapezoid(w2, t))
    G = _gain_profile(x, t, f)                                   # the assumed gain profile over the comb
    xi = -np.outer(coupling_pair * np.sqrt(r_eff) * G,
                   coupling_pair * np.sqrt(r_eff) * G)
    if not include_bridge:
        xi = np.zeros_like(xi)
    alphas = -1j * coupling_coherent * c_eff * G
    state = _state_from_xi(xi, alphas)
    from ..modes import Mode
    state.modes = tuple(Mode("frequency", float(qq), center=float(qq) * float(omega)) for qq in q)
    return {
        "state": state,
        "r_eff": r_eff,
        "c_eff": c_eff,
        "xi": xi,
        "alphas": alphas,
        "dressed": dressed_state_transitions(rabi_peak, detuning, omega),
        "model_scope": STRUCTURAL_SCOPE,
        "gain_profile": _gain_provenance(q, center, width, G),
        "magnitude_provenance": f"input: coupling_pair, coupling_coherent, gain profile (centre H{center:g}, "
                                f"width {width:g} orders)",
    }


def squeezing_per_harmonic(state: MultimodeGaussianState) -> dict:
    """Local per-harmonic and joint-supermode squeezing (dB)."""
    spec = state.squeezing_spectrum()
    return {
        "local_squeezing_db": spec["local_squeezing_db"],
        "joint_squeezing_db": spec["joint_squeezing_db"],
        "joint_supermode": spec["joint_supermode"],
    }


def logneg_vs_pump(
    harmonic_orders: Sequence[float],
    scan: str = "rabi_peak",
    values: Optional[np.ndarray] = None,
    partition: Optional[Sequence[int]] = None,
    **kwargs,
) -> dict:
    """Log-negativity of a comb bipartition vs a pump control knob.

    ``scan``: "rabi_peak" (pump strength), "detuning" (resonance
    proximity), or "flat_fraction" (envelope shape at fixed peak,
    kwargs must set envelope_kind="flat_top"). Partition defaults to
    mode 0 vs rest.
    """
    if values is None:
        values = {"rabi_peak": np.linspace(0.1, 0.8, 6),
                  "detuning": np.linspace(0.0, 2.0, 6),
                  "flat_fraction": np.linspace(0.05, 0.9, 6)}[scan]
    values = np.asarray(values, dtype=float)
    part = list(partition) if partition is not None else [0]
    ens = []
    for v in values:
        kw = dict(kwargs)
        kw[scan] = float(v)
        out = entangled_harmonic_state(harmonic_orders, **kw)
        ens.append(out["state"].log_negativity(part))
    return {"values": values, "log_negativity": np.array(ens),
            "partition": part, "scan": scan}
