# SPDX-License-Identifier: MIT
"""Attosecond correlation interferometry: high harmonics perturbed by two-mode bright squeezed vacuum.

Shonfeld, Deutsch, Yaffe, Birk, Even Tzur, Dayan, Cohen, Dudovich and Mor, *Attosecond correlation interferometry*,
arXiv:2609.37838 (2026) — PREPRINT.  A strong driver ``E₀ cos ωt`` generates odd harmonics; the signal and idler of
two-mode bright squeezed vacuum (TMBSV, ``ω_s + ω_i = ω`` when it is made by down-conversion of the driver) perturb
the electron's quantum orbits and transfer their shot-to-shot amplitude and phase fluctuations to two families of
first-order lines, ``2N ± ω_s/ω`` (the signal family) and ``2N ± ω_i/ω`` (the idler family).  The even harmonics
are reached by two indistinguishable second-order pathways, from ``2N − 1`` absorbing a signal and an idler photon
and from ``2N + 1`` emitting them; with TMBSV the phase of ``𝒜_s𝒜_i`` is locked to the pump on every shot, so the
two pathways interfere and the even harmonics oscillate at ``2(ω_s + ω_i)`` with the delay of the BSV: the
phase-sensitive probe of the correlation.  Independent thermal signal and idler (the classical control) carry no
such lock and the oscillation averages out.

Everything here is built on the line amplitudes of :mod:`ultrafastq.semiclassical.perturbed_hhg` (the Lewenstein
dipole expanded in the weak fields on its grid, checked against the direct periodic SFA), so the line coefficients,
their phases and the attochirp are those of the SFA, not parameters:

* :func:`tmbsv_amplitudes` — shot-by-shot amplitudes of TMBSV (Wigner samples of the two-mode squeezed vacuum of
  :class:`~ultrafastq.gaussian_multimode.MultimodeGaussianState`, the pump phase on ``⟨α_s α_i⟩``) or of the
  independent thermal control;
* :func:`correlation_response` — the perturbed-HHG lines of a driver and the TMBSV frequencies
  (:class:`CorrelationSetup`, by default Kr at 800 nm and 10¹⁴ W/cm² with a 0.9 eV signal), with optional spectral
  modes across the BSV bandwidth;
* :func:`simulate_shots` — line amplitudes and spectrometer intensities for ensembles of shots and delays, with
  ``n_cells`` independent coherence cells (spatial cells whose harmonic intensities add);
* :func:`line_statistics`, :func:`g2_laws`, :func:`pathway_ratios` — g⁽²⁾ of every measured line and the Pearson
  matrix, and the closed laws of the cell model (first-order lines ``1 + 1/M``; even lines ``(M + 5)/M`` for TMBSV,
  and for independent arms between ``(M + 3)/M`` and ``(M + 5)/M`` with the ratio of the two pathways; ``(M + 2)(M + 3)/(M(M + 1))`` when the pair amplitudes of M spectral mode pairs add coherently);
* :func:`delay_oscillation` — the even-harmonic oscillation with the delay of the BSV (visibility near 1 for
  TMBSV, near 0 for independent arms; the first-order lines stay flat to the third-order pathways);
* :func:`fluctuation_profile`, :func:`joint_suppression`, :func:`profile_contrast` — the time-domain fluctuations of
  the XUV field of a family of lines, ``F(t) = ⟨|E(t)|²⟩`` over shots.  Each train alone fluctuates wherever it
  emits; for TMBSV the signal emission lines ``2N − ω_s/ω`` and the idler absorption lines ``2N + ω_i/ω`` (and the
  two other families) carry the same random factor, so the joint field interferes: its fluctuations double in one
  half cycle and fall to near silence in the next, ``R = F_joint/(F_s + F_i)`` swinging between 2 and 0, while for
  independent arms R = 1.

Model scope: one quantum-orbit family (short by default); continuous weak fields (each spectral mode a line, line
shapes in :func:`~ultrafastq.semiclassical.perturbed_hhg.binned_intensities`); the BSV is classical (high gain: the
Wigner vacuum ½ is negligible against ``sinh²r``); the expansion order ``max_order`` sets the accuracy of the
strongest shots (:func:`convergence`).  The parameters of the preprint's experiment were not machine-readable and are
not reproduced; the defaults are representative.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import numpy as np

from ..gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
from ..semiclassical.perturbed_hhg import (
    AU_EV,
    binned_intensities,
    line_amplitudes,
    periodic_response,
    response_lines,
)
from ..semiclassical.sfa import orbit_partition

__all__ = ["AU_INTENSITY", "CorrelationSetup", "convergence", "correlation_response", "delay_oscillation",
           "fluctuation_profile", "g2_laws", "joint_suppression", "line_statistics", "measurement_bins",
           "pathway_ratios", "profile_contrast", "simulate_shots", "tmbsv_amplitudes"]

AU_INTENSITY = 3.50944758e16          # W/cm² of a field E₀ cos ωt with E₀ = 1 a.u. (cycle-averaged intensity)
HC_EV_NM = 1239.84193                 # photon energy (eV) × wavelength (nm)
AU_AS = 24.18884326585747             # attoseconds per atomic unit of time


def tmbsv_amplitudes(n_shots: int, n_photons: float = 1e8, *, n_modes: int = 1, correlated: bool = True,
                     pump_phase: float = 0.0, rng: Optional[np.random.Generator] = None) -> tuple[np.ndarray, np.ndarray]:
    """Shot-by-shot complex amplitudes ``(α_s, α_i)``, each of shape ``(n_shots, n_modes)``, of two-mode bright squeezed
    vacuum with ``sinh²r = n_photons`` per mode: Wigner samples of the two-mode squeezed vacuum of
    :meth:`~ultrafastq.gaussian_multimode.MultimodeGaussianState.two_mode_squeezed` (vacuum covariance I/2,
    ``a = (x + ip)/√2``), rotated so that ``⟨α_s α_i⟩ = e^{iφ_p} sinh r cosh r`` with the pump phase ``φ_p``; every
    mode pair is independent.  ``correlated=False`` gives the classical control: independent circular Gaussian
    (thermal) signal and idler with the same ``⟨|α|²⟩ = sinh²r + ½``."""
    rng = rng or np.random.default_rng(0)
    r = float(np.arcsinh(np.sqrt(float(n_photons))))
    shape = (int(n_shots), int(n_modes))
    if not correlated:
        var = np.sinh(r) ** 2 + 0.5
        draw = [np.sqrt(var / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) for _ in range(2)]
        return draw[0], draw[1]
    S = two_mode_squeezer_symplectic(2, 0, 1, r)          # the squeezer of MultimodeGaussianState.two_mode_squeezed
    cov = MultimodeGaussianState.two_mode_squeezed(r).cov
    z = (np.sqrt(0.5) * rng.standard_normal(shape + (4,))) @ S.T  # vacuum (covariance I/2) through the squeezer: exact
    a_s = (z[..., 0] + 1j * z[..., 1]) / np.sqrt(2.0)
    a_i = (z[..., 2] + 1j * z[..., 3]) / np.sqrt(2.0)
    m_si = 0.5 * ((cov[0, 2] - cov[1, 3]) + 1j * (cov[0, 3] + cov[1, 2]))     # ⟨a_s a_i⟩ of the library's convention
    return a_s, a_i * np.exp(1j * (float(pump_phase) - np.angle(m_si)))


@dataclass(frozen=True)
class CorrelationSetup:
    """A driver and its TMBSV perturbation.  Intensities in W/cm², photon energies in eV, the ionization potential in
    atomic units (Kr by default); ``idler_ev`` defaults to the energy conservation of down-conversion of the driver,
    ``ħω − ħω_s``.  ``n_spectral`` signal modes spread evenly over ``bandwidth_ev`` (each paired with the idler mode
    that conserves energy) share the mean BSV intensity of each arm, ``bsv_intensity``."""
    intensity: float = 1e14
    wavelength_nm: float = 800.0
    ionization_potential: float = 0.5145
    signal_ev: float = 0.9
    idler_ev: Optional[float] = None
    bsv_intensity: float = 1e9
    n_spectral: int = 1
    bandwidth_ev: float = 0.0
    q_range: tuple = (12.5, 24.5)
    max_order: int = 4
    branch: str = "short"
    terms: str = "full"
    grid: dict = field(default_factory=dict)

    @property
    def omega(self) -> float:
        return HC_EV_NM / self.wavelength_nm / AU_EV

    @property
    def E0(self) -> float:
        return float(np.sqrt(self.intensity / AU_INTENSITY))

    @property
    def idler(self) -> float:
        """The nominal idler photon energy (eV)."""
        return HC_EV_NM / self.wavelength_nm - self.signal_ev if self.idler_ev is None else float(self.idler_ev)

    def weak_omegas(self) -> np.ndarray:
        """Frequencies (a.u.) in the order ``s0, i0, s1, i1, …``: signal modes spread evenly over the bandwidth, each
        idler mode detuned opposite to its signal mode (the energy conservation of the pair)."""
        M = int(self.n_spectral)
        shift = self.bandwidth_ev * (np.arange(M) / (M - 1) - 0.5) if M > 1 else np.zeros(1)
        out = np.empty(2 * M)
        out[0::2], out[1::2] = (self.signal_ev + shift) / AU_EV, (self.idler - shift) / AU_EV
        return out

    def names(self) -> list:
        M = int(self.n_spectral)
        return ["s", "i"] if M == 1 else [f"{a}{m}" for m in range(M) for a in ("s", "i")]


def correlation_response(setup: CorrelationSetup = CorrelationSetup()) -> dict:
    """The perturbed-HHG lines of ``setup``: :func:`~ultrafastq.semiclassical.perturbed_hhg.periodic_response` of the
    driver and the TMBSV frequencies to ``setup.max_order`` with the orbit weight of ``setup.branch`` (the
    error-function partition of :func:`~ultrafastq.semiclassical.sfa.orbit_partition`, edge-safe at 800 nm), and its
    lines in ``setup.q_range`` (widened by one order).  Returns ``{"setup", "omega", "E0", "weak_omegas", "names", "lines",
    "response"}``."""
    w, E0 = setup.omega, setup.E0
    part = orbit_partition(w, Ip=setup.ionization_potential, E0=E0)     # the edge-safe (error-function) partition
    weight = part[setup.branch]
    tau_max = part["tau_max_short"] if setup.branch == "short" else part["tau_max"]
    wo = setup.weak_omegas()
    pr = periodic_response(E0, w, setup.ionization_potential, wo, max_order=setup.max_order, terms=setup.terms,
                           excursion_weight=weight, tau_max=tau_max, **dict(setup.grid))
    lo, hi = setup.q_range
    lines = response_lines(pr, lo - 1.0, hi + 1.0, names=setup.names())
    return {"setup": setup, "omega": w, "E0": E0, "weak_omegas": wo, "names": setup.names(), "lines": lines,
            "response": pr}


def measurement_bins(resp: dict, *, half_width: float = 0.05) -> dict:
    """The measured lines in ``setup.q_range``: odd and even harmonics and the four first-order families
    ``2N ± ω_s/ω`` (``"s+"``, ``"s-"``) and ``2N ± ω_i/ω`` (``"i+"``, ``"i-"``), each a bin of ``±half_width`` orders
    around its nominal position (widened by half the BSV bandwidth).  Returns ``{"centers", "ranges", "groups",
    "labels"}``."""
    s = resp["setup"]
    w = resp["omega"]
    lo, hi = s.q_range
    hw = float(half_width) + 0.5 * s.bandwidth_ev / AU_EV / w
    d_s, d_i = s.signal_ev / AU_EV / w, s.idler / AU_EV / w
    rows = []
    for n in range(int(np.floor(lo)) - 1, int(np.ceil(hi)) + 2):
        rows.append((float(n), "odd" if n % 2 else "even", f"H{n}"))
        if n % 2 == 0:
            rows += [(n + d_s, "s+", f"{n}+s"), (n - d_s, "s-", f"{n}-s"), (n + d_i, "i+", f"{n}+i"),
                     (n - d_i, "i-", f"{n}-i")]
    rows = sorted([r for r in rows if lo <= r[0] <= hi], key=lambda r: r[0])
    centers = np.array([r[0] for r in rows])
    return {"centers": centers, "ranges": np.column_stack([centers - hw, centers + hw]),
            "groups": [r[1] for r in rows], "labels": [r[2] for r in rows]}


def _fields(resp: dict, a_s: np.ndarray, a_i: np.ndarray, n_photons: float) -> np.ndarray:
    """Field amplitudes (a.u.), ``(n_shots, 2 n_spectral)`` in the order ``s0, i0, …``, from the TMBSV amplitudes of one
    cell (``(n_shots, n_spectral)``): the mean intensity of each arm is ``bsv_intensity``, shared by its modes."""
    s = resp["setup"]
    M = int(s.n_spectral)
    scale = np.sqrt(s.bsv_intensity / M / AU_INTENSITY / (np.sinh(np.arcsinh(np.sqrt(n_photons))) ** 2 + 0.5))
    out = np.empty((a_s.shape[0], 2 * M), complex)
    out[:, 0::2], out[:, 1::2] = scale * a_s, scale * a_i
    return out


def simulate_shots(resp: dict, n_shots: int = 4000, *, n_cells: int = 1, correlated: bool = True,
                   delays: Sequence[float] = (0.0,), pump_phase: float = 0.0, n_photons: float = 1e8,
                   width: float = 0.01, half_width: float = 0.05, keep_amplitudes: bool = False,
                   rng: Optional[np.random.Generator] = None) -> dict:
    """Shots of the perturbed HHG: TMBSV (or the independent thermal control, ``correlated=False``) in ``n_cells``
    independent coherence cells, each perturbing the harmonics of its own atoms; the line amplitudes of every cell at
    the BSV ``delays`` (a.u.; a delay τ multiplies ``𝒜_j`` by ``e^{iω_j τ}``) and the spectrometer intensities of
    :func:`measurement_bins` summed over the cells (line shapes of rms width ``width`` orders).

    Returns
    -------
    dict
        ``"intensities"`` (``(n_shots, n_delays, n_bins)``), ``"bins"``, ``"q"`` (line orders), ``"line_groups"``,
        ``"line_labels"``, ``"line_orders"``, ``"delays"``, ``"alpha_s"``/``"alpha_i"`` (``(n_shots, n_cells,
        n_spectral)``) and, with ``keep_amplitudes``, ``"amplitudes"`` (``(n_cells, n_shots, n_delays, n_lines)``).
    """
    rng = rng or np.random.default_rng(1)
    s = resp["setup"]
    M = int(s.n_spectral)
    bins = measurement_bins(resp, half_width=half_width)
    a_s, a_i = tmbsv_amplitudes(n_shots, n_photons, n_modes=int(n_cells) * M, correlated=correlated,
                                pump_phase=pump_phase, rng=rng)
    a_s = a_s.reshape(int(n_shots), int(n_cells), M)
    a_i = a_i.reshape(int(n_shots), int(n_cells), M)
    tau = np.asarray(delays, float)
    I = np.zeros((int(n_shots), tau.size, len(bins["groups"])))
    kept = []
    info = None
    for c in range(int(n_cells)):
        la = line_amplitudes(resp["lines"], resp["weak_omegas"], _fields(resp, a_s[:, c], a_i[:, c], n_photons),
                             delays=tau)
        info = la
        I += binned_intensities(la["q"], la["amplitudes"], bins["ranges"], width=width)
        if keep_amplitudes:
            kept.append(la["amplitudes"])
    out = {"intensities": I, "bins": bins, "q": info["q"], "line_groups": info["groups"],
           "line_labels": info["labels"], "line_orders": info["orders"], "delays": tau, "alpha_s": a_s,
           "alpha_i": a_i, "correlated": bool(correlated)}
    if keep_amplitudes:
        out["amplitudes"] = np.array(kept)
    return out


def line_statistics(intensities: np.ndarray) -> dict:
    """Shot statistics of measured intensities ``(n_shots, n_bins)``: ``"mean"``, ``"g2"`` = ``⟨I²⟩/⟨I⟩²`` and the
    Pearson correlation matrix ``"pearson"``."""
    I = np.asarray(intensities, float)
    m = I.mean(axis=0)
    g2 = (I**2).mean(axis=0) / np.where(m > 0, m**2, np.nan)
    return {"mean": m, "g2": g2, "pearson": np.corrcoef(I, rowvar=False)}


def g2_laws(n_modes: float, *, correlated: bool = True, pathway_ratio: float = 0.0) -> dict:
    """Closed g⁽²⁾ laws of thermal-statistics arms in M independent modes (cells whose intensities add), in the
    perturbative limit.  A first-order line ``∝ |α|²`` has ``1 + 1/M``.  An even line is ``|α_s α_i|²`` times the
    interference of its two pathways, ``Z = |c₋ e^{iθ} + c₊ e^{−iθ}|²``: for TMBSV θ is locked (pump phase and delay)
    and ``|α_s| = |α_i|`` at high gain, so ``⟨X⁴⟩/⟨X²⟩² = 6`` per mode and ``g² = 1 + 5/M`` whatever the pathways;
    for independent arms θ is random, ``⟨(X_s X_i)²⟩ = 4`` and ``⟨Z²⟩/⟨Z⟩² = 1 + 2ρ²/(1 + ρ²)²`` with
    ``ρ = |c₊/c₋|`` (``pathway_ratio``), so ``g² = 1 + [3 + 8ρ²/(1 + ρ²)²]/M``: from ``(M + 3)/M`` for one pathway to
    ``(M + 5)/M`` for two equal ones, the TMBSV value — the even-line g⁽²⁾ alone does not tell the two apart; the
    delay oscillation and the signal-idler covariance do.  When instead the pair amplitudes of M spectral mode pairs
    land on one frequency and add coherently (``Σ_m α_{s,m} α_{i,m}``, phase-locked for TMBSV), the even line is the
    square of a gamma variable of shape M: ``(M + 2)(M + 3)/(M(M + 1))``."""
    M = float(n_modes)
    rho = float(pathway_ratio)
    if correlated:
        return {"first_order": 1 + 1 / M, "pair_cells": (M + 5) / M, "pair_coherent": (M + 2) * (M + 3) / (M * (M + 1))}
    return {"first_order": 1 + 1 / M, "pair_cells": 1 + (3 + 8 * rho**2 / (1 + rho**2) ** 2) / M}


def pathway_ratios(resp: dict, orders: Sequence[int]) -> np.ndarray:
    """``ρ = |c₊/c₋|`` of the two second-order pathways of the even harmonics ``orders``: ``c₋`` from ``2N − 1``
    absorbing a signal and an idler photon, ``c₊`` from ``2N + 1`` emitting them (single spectral mode)."""
    out = []
    for N in orders:
        cm = [ln["coef"] for ln in resp["lines"] if ln["group"] == "pair" and ln["n"] == N - 1 and ln["multi"][0] == 1]
        cp = [ln["coef"] for ln in resp["lines"] if ln["group"] == "pair" and ln["n"] == N + 1 and ln["multi"][1] == 1]
        out.append(abs(cp[0] / cm[0]) if cm and cp else np.nan)
    return np.array(out)


def delay_oscillation(delays: np.ndarray, signal: np.ndarray, frequency: float) -> dict:
    """Least-squares fit ``signal(τ) = a + b cos(Ωτ) + c sin(Ωτ)`` along the first axis (``signal``:
    ``(n_delays, …)``): ``"mean"`` a, ``"amplitude"`` √(b² + c²), ``"phase"`` Φ in ``signal = a + A cos(Ωτ − Φ)``,
    ``"visibility"`` A/a and the rms ``"residual"``."""
    tau = np.asarray(delays, float)
    y = np.asarray(signal, float)
    X = np.column_stack([np.ones_like(tau), np.cos(frequency * tau), np.sin(frequency * tau)])
    coef, *_ = np.linalg.lstsq(X, y.reshape(tau.size, -1), rcond=None)
    a, b, c = coef
    res = y.reshape(tau.size, -1) - X @ coef
    shape = y.shape[1:]
    amp = np.hypot(b, c)
    return {"mean": a.reshape(shape), "amplitude": amp.reshape(shape), "phase": np.arctan2(c, b).reshape(shape),
            "visibility": (amp / a).reshape(shape), "residual": np.sqrt((res**2).mean(axis=0)).reshape(shape)}


_FAMILIES = {
    "signal": lambda mu, names: _first(mu, names) in ("s+", "s-"),
    "idler": lambda mu, names: _first(mu, names) in ("i+", "i-"),
    "comb-": lambda mu, names: _first(mu, names) in ("s-", "i+"),
    "comb+": lambda mu, names: _first(mu, names) in ("s+", "i-"),
    "first_order": lambda mu, names: _first(mu, names) is not None,
}


def _first(mu: tuple, names: list) -> Optional[str]:
    """``"s+"`` (a signal photon absorbed), ``"s-"`` (emitted), ``"i+"``, ``"i-"`` for a first-order multi-index."""
    if sum(mu) != 1:
        return None
    k = int(np.argmax(mu))
    return f"{names[k // 2][0]}{'+' if k % 2 == 0 else '-'}"


def fluctuation_profile(resp: dict, shots: dict, family: str, t: np.ndarray, *, delay_index: int = 0,
                        q_window: Optional[tuple] = None) -> np.ndarray:
    """``F(t) = ⟨|E(t)|²⟩`` over shots and cells of the XUV field of the first-order lines of ``family`` (``"signal"``,
    ``"idler"``, ``"comb-"`` = signal emission and idler absorption lines, ``"comb+"``, or ``"first_order"``), with
    ``E(t) = Σ_l A_l e^{−iΩ_l t}`` from the line amplitudes of :func:`simulate_shots` (``keep_amplitudes=True``) at
    the times ``t`` (a.u., the driver's field crest at 0) and the lines in ``q_window`` (orders; default the setup's
    range).  The mean field is zero for BSV, so F is the variance of the field: its fluctuations."""
    if "amplitudes" not in shots:
        raise ValueError("simulate the shots with keep_amplitudes=True")
    names = resp["names"]
    lo, hi = q_window if q_window is not None else resp["setup"].q_range
    sel = []
    for k, mem in enumerate(_members_multi(resp, shots)):          # a line belongs to the family of its first-order
        q = shots["q"][k]                                          # member; its higher orders stay in its amplitude
        first = [mu for mu in mem if sum(mu) == 1]
        if lo <= q <= hi and first and _FAMILIES[family](first[0], names):
            sel.append(k)
    sel = np.array(sel, int)
    w = resp["omega"]
    amps = shots["amplitudes"][:, :, int(delay_index), sel]                      # (n_cells, n_shots, n_sel)
    phase = np.exp(-1j * np.outer(shots["q"][sel] * w, np.asarray(t, float)))   # (n_sel, n_t)
    field_t = amps @ phase                                                      # (n_cells, n_shots, n_t)
    return np.mean(np.abs(field_t) ** 2, axis=(0, 1))


def _members_multi(resp: dict, shots: dict) -> list:
    """The multi-indices of the lines of every measured line of ``shots`` (lines at one frequency merged)."""
    lines = resp["lines"]
    q_all = np.array([ln["q"] for ln in lines])
    out = []
    for q in shots["q"]:
        out.append([ln["multi"] for ln, qq in zip(lines, q_all) if abs(qq - q) < 1e-9])
    return out


def profile_contrast(t: np.ndarray, F: np.ndarray) -> dict:
    """Contrast of a fluctuation profile over the times ``t`` (a.u.): the global maximum and minimum of ``F``
    (``"t_max"``, ``"t_min"``), their ``"ratio"`` F_max/F_min, their ``"separation_as"`` and the fall time
    ``"transition_as"`` (attoseconds) from 90 % to 10 % of the way between them, along the times from the maximum to the
    minimum."""
    t = np.asarray(t, float)
    F = np.asarray(F, float)
    k, j = int(np.argmax(F)), int(np.argmin(F))
    seg = F[k:j + 1] if j >= k else F[j:k + 1][::-1]
    ts = t[k:j + 1] if j >= k else t[j:k + 1][::-1]
    hi_lvl = F[j] + 0.9 * (F[k] - F[j])
    lo_lvl = F[j] + 0.1 * (F[k] - F[j])
    i90 = int(np.nonzero(seg <= hi_lvl)[0][0]) if np.any(seg <= hi_lvl) else 0
    i10 = int(np.nonzero(seg <= lo_lvl)[0][0]) if np.any(seg <= lo_lvl) else len(seg) - 1
    return {"t_max": float(t[k]), "t_min": float(t[j]), "ratio": float(F[k] / F[j]) if F[j] > 0 else float("inf"),
            "separation_as": float(abs(t[j] - t[k]) * AU_AS), "transition_as": float(abs(ts[i10] - ts[i90]) * AU_AS)}


def joint_suppression(resp: dict, shots: dict, t: np.ndarray, *, delay_index: int = 0,
                      q_window: Optional[tuple] = None) -> dict:
    """The fluctuations of the signal and idler trains alone and of their joint field: ``F_s``, ``F_i`` and ``F_joint``
    (:func:`fluctuation_profile` of ``"signal"``, ``"idler"`` and ``"first_order"``) and the ratio
    ``R(t) = F_joint/(F_s + F_i)``.  Without correlation between the arms the cross terms average out and R = 1; for
    TMBSV the signal emission and idler absorption lines (and their partners) carry the same random factor, so the two
    trains interfere: R rises towards 2 in one half cycle and falls towards 0 in the next, where the joint field is
    nearly silent although each train alone fluctuates.  Returns the profiles, ``"R"``, ``"R_min"``, ``"R_max"`` and
    the contrast of the joint profile (:func:`profile_contrast`)."""
    kw = {"delay_index": delay_index, "q_window": q_window}
    Fs = fluctuation_profile(resp, shots, "signal", t, **kw)
    Fi = fluctuation_profile(resp, shots, "idler", t, **kw)
    Fj = fluctuation_profile(resp, shots, "first_order", t, **kw)
    R = Fj / (Fs + Fi)
    return {"F_signal": Fs, "F_idler": Fi, "F_joint": Fj, "R": R, "R_min": float(R.min()), "R_max": float(R.max()),
            "joint": profile_contrast(t, Fj), "signal": profile_contrast(t, Fs)}


def convergence(setup: CorrelationSetup, n_shots: int = 2000, *, seed: int = 5) -> dict:
    """Convergence of the expansion order for the shots of ``setup``: the measured intensities of ``max_order`` and
    ``max_order + 2`` (the next order that reaches every line) for the same shots.  Per measured bin:
    ``"mean_change"`` (relative change of the mean), ``"g2_change"`` (absolute change of g⁽²⁾) and ``"p99_change"``
    (99th percentile over shots of ``|ΔI|/I``); ``"worst"`` the largest of the three over all bins."""
    lo = simulate_shots(correlation_response(setup), n_shots, rng=np.random.default_rng(seed))["intensities"][:, 0, :]
    hi_sim = simulate_shots(correlation_response(replace(setup, max_order=setup.max_order + 2)), n_shots,
                            rng=np.random.default_rng(seed))
    hi = hi_sim["intensities"][:, 0, :]
    mean_change = np.abs(hi.mean(axis=0) / lo.mean(axis=0) - 1)
    g2_change = np.abs(line_statistics(hi)["g2"] - line_statistics(lo)["g2"])
    p99 = np.percentile(np.abs(hi - lo) / np.maximum(hi, 1e-300), 99, axis=0)
    return {"mean_change": mean_change, "g2_change": g2_change, "p99_change": p99, "groups": hi_sim["bins"]["groups"],
            "labels": hi_sim["bins"]["labels"],
            "worst": float(max(mean_change.max(), g2_change.max(), p99.max()))}
