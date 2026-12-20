# SPDX-License-Identifier: MIT
"""Source-engineering geometries for bright squeezed vacuum.

Three ways of shaping the mode content of a high-gain source, each a
constructor or a scan for the engines of :mod:`ultrafastq.bsv_source`:

* **Beamlike (walk-off compensated) emission.**  Emitting one twin beam
  along the pump Poynting vector removes the walk-off term from the
  phase mismatch; at high gain this raises the generated flux by orders
  of magnitude, with an angular and spectral narrowing to a few modes per
  beam (Pérez, Spasibko, Sharapova, Tikhonova, Leuchs, Chekhova, Nat.
  Commun. 6, 7707 (2015)).  The flux gain is a high-gain transverse
  effect: in the one-dimensional low-gain model here the walk-off term
  only tilts the phase-matching ridge and leaves the acceptance unchanged
  (:func:`beamlike_enhancement`).
  Aperturing a collinear source is the alternative route to a single
  mode, at the cost of throughput (Pérez et al., Opt. Lett. 39, 2403
  (2014): 1.1 spatial modes); :func:`aperture_mode_number` is its
  spectral analogue, a hard aperture measured in units of the emission
  width of a phase-matched source.
* **Raman-free four-wave mixing in a gas-filled fibre.**  A noble gas has
  no Raman background; the filling pressure sets the dispersion, so it
  tunes the correlation width and the mode number (Finger, Iskhakov,
  Joly, Chekhova, Russell, Phys. Rev. Lett. 115, 143602 (2015)).
* **Dispersion engineering in a nonlinear interferometer.**  A quadratic
  spectral phase in the gap between two crystals reshapes the Schmidt
  spectrum; a dispersionless gap reproduces the single-crystal spectrum
  exactly (Lemieux, Manceau, Sharapova, Tikhonova, Boyd, Leuchs,
  Chekhova, Phys. Rev. Lett. 117, 183601 (2016)).
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np


def _schmidt_number(F: np.ndarray) -> float:
    s = np.linalg.svd(np.asarray(F), compute_uv=False)
    w = s**2 / np.sum(s**2)
    return float(1.0 / np.sum(w**2))


def beamlike_jsa(omega: np.ndarray, pump_width: float, gvm: float = 1.0, walk_off: float = 0.0,
                 matched: bool = False) -> Callable[[float], np.ndarray]:
    """Joint amplitude with an explicit walk-off term.

    The phase mismatch carries ``Δk = gvm (ω_s − ω_i) + walk_off (ω_s + ω_i)``;
    ``matched=True`` removes the walk-off, which is the beamlike
    arrangement.  The phase matching of a crystal of unit length is
    ``sin(Δk/2)/(Δk/2)``, the crystal average of :func:`gaussian_jsa` and
    the convention of :func:`beamlike_enhancement` and
    :func:`pcf_bandwidth`.  """
    om = np.asarray(omega, float)
    W_s, W_i = np.meshgrid(om, om, indexing="ij")
    w = 0.0 if matched else float(walk_off)
    dk = float(gvm) * (W_s - W_i) + w * (W_s + W_i)
    env = np.exp(-((W_s + W_i) ** 2) / (4.0 * float(pump_width) ** 2)) * np.sinc(dk / (2.0 * np.pi))
    env = env / np.linalg.norm(env)

    def F(z):
        return env.astype(complex)
    F.grid = om
    F.envelope = env
    return F


def beamlike_enhancement(omega: np.ndarray, pump_width: float, walk_off: float = 6.0, gvm: float = 0.5) -> dict:
    """Acceptance of the walk-off-compensated (matched) against the
    uncompensated joint amplitude at equal pump: the ratio of their squared
    norms, the low-gain flux ratio of this one-dimensional spectral model,
    with the mode numbers of both.

    In the model the walk-off term only tilts the phase-matching ridge in
    the (ω_s, ω_i) plane: for every value of ω_s + ω_i the integral of
    sinc²[(gvm (ω_s − ω_i) + walk_off (ω_s + ω_i))/2] over ω_s − ω_i is
    2π/|gvm| whatever the walk-off, so the ratio is exactly 1
    (``enhancement``).  On a finite window it is larger
    (``enhancement_grid``) while the tilted ridge leaves the window: 2.007,
    1.024 and 1.000 at walk_off = 6, gvm = 0.5 on windows of ±4, ±16 and
    ±48; ``window_converged`` says whether it is within 1 % of 1.

    The flux gain of beam-like emission measured by Pérez et al. (Nat. Commun. 6, 7707 (2015)), more than two orders of
    magnitude, is a high-gain transverse effect (the beam emitted along the pump Poynting vector stays inside the pump
    over the whole crystal), which this low-gain one-dimensional model does not contain: ``flux_gain_in_scope`` is
    False."""
    g = float(gvm)
    w = float(walk_off)
    if g == 0.0:
        raise ValueError("gvm = 0 leaves no phase matching along ω_s − ω_i: the acceptance grows with the window")
    om = np.asarray(omega, float)
    W_s, W_i = np.meshgrid(om, om, indexing="ij")
    env = np.exp(-((W_s + W_i) ** 2) / (4.0 * float(pump_width) ** 2))
    unmatched = env * np.sinc((g * (W_s - W_i) + w * (W_s + W_i)) / np.pi / 2.0)
    matched = env * np.sinc((g * (W_s - W_i)) / np.pi / 2.0)
    a_un = float(np.sum(np.abs(unmatched) ** 2))
    a_ma = float(np.sum(np.abs(matched) ** 2))
    grid = float(a_ma / a_un) if a_un > 0 else float("inf")
    return {"enhancement": 1.0, "enhancement_grid": grid, "window_converged": bool(abs(grid - 1.0) < 0.01),
            "acceptance_matched": a_ma, "acceptance_unmatched": a_un,
            "mode_number_matched": _schmidt_number(matched), "mode_number_unmatched": _schmidt_number(unmatched),
            "walk_off": w, "gvm": g, "flux_gain_in_scope": False,
            "scope": ("one-dimensional low-gain spectral model: the walk-off term tilts the phase-matching ridge without "
                      "changing the acceptance; the flux gain of beam-like emission is a high-gain transverse effect "
                      "outside the model")}


def aperture_mode_number(omega: np.ndarray, pump_width: float, gvm: float = 3.0, aperture: float = 1.0,
                         phase_matching: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> dict:
    """Mode number and throughput of a collinear source behind a hard
    spectral aperture on both arms.

    The joint amplitude is the pump envelope ``exp[−(ω_s + ω_i)²/(4σ_p²)]``
    times the phase matching of the crystal, a function of the phase
    mismatch ``Δk = gvm (ω_s − ω_i)``: ``sin(Δk/2)/(Δk/2)`` by default, the
    crystal of unit length of :func:`beamlike_jsa` (``matched=True``), or
    ``phase_matching(Δk)`` when a function is passed.  The source is
    broadband, with many modes, when the phase matching is much wider than
    the pump (``gvm · pump_width ≪ 1``).

    The emission width is read from the spectrum: the half width at half
    maximum of the marginal spectrum of one arm (``emission_width``).  The
    aperture keeps ``|ω| ≤ aperture × emission_width`` on both arms; a grid
    cell cut by its edge counts by the part inside.  ``mode_number`` is the
    Schmidt number behind the aperture and ``transmitted`` the fraction of
    the pairs both of whose photons pass, of the whole emission (the
    integral of the factorized amplitude over the plane, not over the
    window).  Both converge as soon as the window holds the aperture.
    ``mode_number_open`` is the Schmidt number of the emission inside the
    window and ``window_tail`` the fraction of the emission outside it; with
    the sinc tails of the default phase matching the two converge as the
    inverse of the window.  A window that does not hold the half-maximum
    points of the spectrum (``gvm → 0``: no phase matching) is refused."""
    om = np.asarray(omega, float)
    g = float(gvm)
    sp = float(pump_width)
    if om.ndim != 1 or om.size < 3:
        raise ValueError("omega must be a one-dimensional frequency grid")
    dw = float(om[1] - om[0])
    pm = (lambda dk: np.sinc(dk / (2.0 * np.pi))) if phase_matching is None else phase_matching
    W_s, W_i = np.meshgrid(om, om, indexing="ij")
    F = np.exp(-((W_s + W_i) ** 2) / (4.0 * sp**2)) * np.asarray(pm(g * (W_s - W_i)), float)
    # the marginal spectrum of one arm, the other arm summed beyond the window so that the pump ridge is not cut
    pad = dw * np.arange(1, int(np.ceil(6.0 * sp / dw)) + 1)
    om_i = np.concatenate([om[0] - pad[::-1], om, om[-1] + pad])
    spectrum = np.sum((np.exp(-((om[:, None] + om_i[None, :]) ** 2) / (4.0 * sp**2))
                       * np.asarray(pm(g * (om[:, None] - om_i[None, :])), float)) ** 2, axis=1)
    half = 0.5 * float(spectrum.max())
    above = np.nonzero(spectrum >= half)[0]
    lo, hi = int(above[0]), int(above[-1])
    if lo == 0 or hi == om.size - 1:
        raise ValueError("the frequency window does not hold the emission band (the spectrum at its edge exceeds half "
                         "the maximum): widen omega, or raise gvm (gvm = 0 leaves no phase matching)")
    left = np.interp(half, [spectrum[lo - 1], spectrum[lo]], [om[lo - 1], om[lo]])
    right = np.interp(half, [spectrum[hi + 1], spectrum[hi]], [om[hi + 1], om[hi]])
    width = 0.5 * float(right - left)
    centre = 0.5 * float(right + left)
    edge = float(aperture) * width
    cover = np.clip((edge - np.abs(om - centre)) / dw + 0.5, 0.0, 1.0)      # part of each grid cell inside the aperture
    if not np.any(cover > 0):
        raise ValueError("the aperture removes the whole emission")
    keep = cover > 0
    amp = np.sqrt(cover[keep])
    Fa = amp[:, None] * F[np.ix_(keep, keep)] * amp[None, :]
    # the whole emission: with x = ω_s + ω_i and y = ω_s − ω_i the amplitude factorizes and the integral over the
    # plane is half the product of two one-dimensional integrals, taken far beyond the window
    reach = 64.0 * float(np.max(np.abs(om)))
    y = np.arange(-reach, reach + 0.5 * dw, dw)
    total = 0.5 * sp * np.sqrt(2.0 * np.pi) * float(np.sum(np.abs(np.asarray(pm(g * y), float)) ** 2) * dw)
    inside = float(np.sum(np.abs(F) ** 2) * dw**2)
    return {"mode_number": _schmidt_number(Fa), "mode_number_open": _schmidt_number(F),
            "transmitted": float(np.sum(np.abs(Fa) ** 2) * dw**2 / total),
            "aperture": float(aperture), "emission_width": width, "window_tail": float(1.0 - inside / total),
            "gvm": g,
            "scope": "hard spectral aperture on both arms; the spatial analogue is the angular aperture of the reference"}


def pcf_bandwidth(omega: np.ndarray, pressure_bar: float = 1.0, pump_width: float = 1.0,
                  beta2_per_bar: float = 0.05, raman_free: bool = True) -> dict:
    """Gas-filled photonic-crystal-fibre source: the filling pressure sets
    the dispersion, which tightens the correlation and lowers the mode
    number."""
    om = np.asarray(omega, float)
    W_s, W_i = np.meshgrid(om, om, indexing="ij")
    beta2 = float(beta2_per_bar) * float(pressure_bar)
    dk = beta2 * (W_s**2 + W_i**2)
    env = np.exp(-((W_s + W_i) ** 2) / (4.0 * float(pump_width) ** 2)) * np.sinc(dk / np.pi / 2.0)
    env = env / np.linalg.norm(env)
    diff = om[:, None] - om[None, :]
    w = np.abs(env) ** 2
    corr = float(np.sqrt(np.sum(w * diff**2) / np.sum(w)))
    return {"mode_number": _schmidt_number(env), "correlation_width": corr, "pressure_bar": float(pressure_bar),
            "beta2": beta2, "raman_free": bool(raman_free), "platform": "noble-gas-filled kagome PCF",
            "scope": "one-dimensional four-wave-mixing model; a noble gas contributes no Raman background"}


def gvd_engineered_spectrum(jsa: Callable[[float], np.ndarray], gap_dispersion: float,
                            dispersion_scale: float = 8.0) -> dict:
    """Schmidt spectrum of two crystals separated by a dispersive gap.

    The gap imprints a quadratic spectral phase between the amplifiers; a
    dispersionless gap reproduces the single-crystal spectrum exactly.
    ``gap_dispersion`` is measured per unit squared bandwidth and enters
    the phase through ``dispersion_scale``, the differential phase the gap
    accumulates across the band for unit dispersion; the default 8 rad
    corresponds to a gap of a few dispersion lengths."""
    F0 = np.asarray(jsa(0.0))
    om = np.asarray(getattr(jsa, "grid", np.arange(F0.shape[0])), float)
    W_s, W_i = np.meshgrid(om, om, indexing="ij")
    # the gap disperses the pump and the two arms; the pump term minus the arm terms leaves the
    # non-separable cross phase d*omega_s*omega_i, which is what reshapes the Schmidt spectrum
    phase = np.exp(1j * float(dispersion_scale) * float(gap_dispersion) * W_s * W_i)
    total = F0 * (1.0 + phase) / 2.0
    n = float(np.linalg.norm(total))
    total = total / n if n > 0 else total
    sv = np.linalg.svd(total, compute_uv=False)
    w = sv**2 / np.sum(sv**2)
    return {"gap_dispersion": float(gap_dispersion), "mode_number": _schmidt_number(total),
            "mode_number_single_crystal": _schmidt_number(F0), "joint_amplitude": total,
            "schmidt_weights": w,
            "scope": "two amplifiers interfering with a quadratic spectral phase in the gap"}


def gvd_scan(jsa: Callable[[float], np.ndarray], dispersions: Sequence[float], dispersion_scale: float = 8.0) -> dict:
    """Mode number of the interferometer output against the gap dispersion."""
    rows = [gvd_engineered_spectrum(jsa, float(d), dispersion_scale) for d in dispersions]
    K = np.array([r["mode_number"] for r in rows])
    return {"gap_dispersion": np.asarray(dispersions, float), "mode_number": K, "rows": rows,
            "tunability": float(K.max() / K.min()) if K.min() > 0 else float("inf")}


def gas_filled_pcf_jsa(omega: np.ndarray, pressure_bar: float = 1.0, pump_width: float = 1.0,
                       beta2_per_bar: float = 0.05, raman_free: bool = True) -> Callable[[float], np.ndarray]:
    """Joint amplitude of the gas-filled photonic-crystal-fibre source,
    with the Raman-free platform flag."""
    om = np.asarray(omega, float)
    W_s, W_i = np.meshgrid(om, om, indexing="ij")
    beta2 = float(beta2_per_bar) * float(pressure_bar)
    env = np.exp(-((W_s + W_i) ** 2) / (4.0 * float(pump_width) ** 2)) * np.sinc(beta2 * (W_s**2 + W_i**2) / np.pi / 2.0)
    env = env / np.linalg.norm(env)

    def F(z):
        return env.astype(complex)
    F.grid = om
    F.raman_free = bool(raman_free)
    F.platform = "noble-gas-filled kagome PCF"
    F.pressure_bar = float(pressure_bar)
    return F
