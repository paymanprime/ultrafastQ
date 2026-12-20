# SPDX-License-Identifier: MIT
"""Symmetry breaking by quantum noise.

**The setting.** A symmetry of the target and the driver forbids a harmonic channel: even harmonics of an
inversion-symmetric molecule in a monochromatic field. A weak mode in any quantum state (a 2 omega field here) breaks
the symmetry. To first order in its field, E(t) = E0 Re[e e^{-2i omega t}], the forbidden amplitude is

    A = chi_+ e + chi_- e*:

chi_+ absorbs a photon of the mode, chi_- emits one. From two classical runs with the mode's field in the cos and sin
quadratures (responses B_cos, B_sin), chi_+ = (B_cos - i B_sin)/2 and chi_- = (B_cos + i B_sin)/2.

**Quantized,** A -> chi_+ a + chi_- a^dag, and the photons in the forbidden channel are

    <A^dag A> = |chi_+|^2 n + |chi_-|^2 (n + 1) + 2 Re(chi_+^* chi_- <a^dag a^dag>)        (:func:`forbidden_photons`)

with n = <a^dag a>.
* The term |chi_-|^2 is vacuum-seeded: an even-harmonic photon emitted together with a photon of the mode. Parity
  allows it (an even number of driver photons in all), and a semiclassical model misses it (:func:`semiclassical_route`).
* The cross term makes squeezed vacuum steer the yield by its squeezing angle. For a large squeezing it spans
  n(|chi_+| -+ |chi_-|)^2, against n(|chi_+|^2 + |chi_-|^2) for thermal light of the same n.

**Any driver with a Wigner sampler** (:func:`wigner_route`): the average of |chi_+ b + chi_- b*|^2 over the Wigner
samples b of the mode, minus (|chi_+|^2 - |chi_-|^2)/2. That is the ordering correction of A^dag A from symmetric order,
-[A, A^dag]/2. For linear response it is exact. The correction is not the symmetric -(|chi_+|^2 + |chi_-|^2)/2 of the
mode's own normal order: what is normally ordered is the harmonic, not the mode.

**H2+** (:func:`h2plus_even_harmonic_response`): from the stored single half-cycle runs of ``docs/h2plus_hhg.py``
(R = 2, aligned, 780 nm, 2e14 W/cm^2, a constant-amplitude sine with the mode at 1 % in each quadrature, dipole gated
after the polarization is removed). In a long drive successive half-cycle bursts are mirror images that the mode
shifts oppositely, so the even harmonics carry the burst's linear response and the odd ones the burst itself.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["chi_from_quadratures", "mode_moments", "forbidden_photons", "semiclassical_route", "wigner_route",
           "h2plus_even_harmonic_response"]


def chi_from_quadratures(B_cos, B_sin) -> tuple:
    B_cos, B_sin = np.asarray(B_cos, complex), np.asarray(B_sin, complex)
    return (B_cos - 1j * B_sin) / 2, (B_cos + 1j * B_sin) / 2


def mode_moments(kind: str, **p) -> dict:
    """<a>, n = <a^dag a> and m = <a^2> of the mode: coherent (alpha), thermal (n), squeezed_vacuum (r, theta), vacuum."""
    if kind == "coherent":
        a = complex(p["alpha"])
        return {"a": a, "n": abs(a) ** 2, "m": a * a}
    if kind == "thermal":
        return {"a": 0j, "n": float(p["n"]), "m": 0j}
    if kind == "squeezed_vacuum":
        r, th = float(p["r"]), float(p.get("theta", 0.0))
        return {"a": 0j, "n": float(np.sinh(r) ** 2), "m": complex(-np.exp(1j * th) * np.sinh(r) * np.cosh(r))}
    if kind == "vacuum":
        return {"a": 0j, "n": 0.0, "m": 0j}
    raise ValueError(f"unknown mode state {kind!r}")


def forbidden_photons(chi_p, chi_m, moments: dict, vacuum_weight: float = 1.0):
    """<A^dag A> = |chi_+|^2 n + |chi_-|^2 (n + w) + 2 Re(chi_+^* chi_- m^*); ``vacuum_weight`` w scales the
    vacuum-seeded channel (1 in the mode's own units)."""
    cp, cm = np.asarray(chi_p, complex), np.asarray(chi_m, complex)
    n, m = float(moments["n"]), complex(moments["m"])
    return np.abs(cp) ** 2 * n + np.abs(cm) ** 2 * (n + float(vacuum_weight)) + 2 * np.real(np.conj(cp) * cm * np.conj(m))


def semiclassical_route(chi_p, chi_m, moments: dict):
    """The classical-ensemble value (the mode's normally ordered moments in a classical field): no vacuum-seeded term."""
    return forbidden_photons(chi_p, chi_m, moments, vacuum_weight=0.0)


def wigner_route(chi_p, chi_m, samples) -> complex:
    """<|chi_+ b + chi_- b*|^2>_W - (|chi_+|^2 - |chi_-|^2)/2 over Wigner samples b (exact for linear response)."""
    b = np.asarray(samples, complex)
    cp, cm = complex(chi_p), complex(chi_m)
    return float(np.mean(np.abs(cp * b + cm * np.conj(b)) ** 2) - 0.5 * (abs(cp) ** 2 - abs(cm) ** 2))


def h2plus_even_harmonic_response(orders=None, gate: float = 0.95, data_dir=None) -> dict:
    """B_0 (the burst), B_cos and B_sin (its response per unit relative field of the 2 omega mode) and chi_+- at the
    harmonic frequencies, from the stored runs.

    The spectra are emission amplitudes in the library's sign convention, int d(t) e^{+i Omega t} dt
    (``conventions.emission_sign``), so that chi_+ multiplies the mode's annihilation operator: a response linear in the
    mode's field re-emits its photons (chi_+) and emits none into its vacuum (chi_- = 0 for a stationary response; the
    gate leaks a few per cent).  |B|, |chi_+|^2 + |chi_-|^2 (the thermal value), |chi_+| -+ |chi_-|
    (the extremes over the squeezing angle) and the cross term chi_+^* chi_- <a^dag a^dag> are unchanged; the
    vacuum-seeded term |chi_-|^2 is not."""
    base = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "h2plus"
    d0, ds, dc = (np.load(base / f) for f in ("h2plus_r2_gated.npz", "h2plus_r2_gated_2w_x.npz", "h2plus_r2_gated_2w_y.npz"))
    t, w0 = d0["t"], float(d0["omega"])
    T = 2 * np.pi / w0
    E0, eps = float(d0["E0"]), float(ds["eps_2w"])

    def ramp(a, b, rising):
        s = np.clip((t - a * T) / ((b - a) * T), 0, 1)
        return np.sin(s * np.pi / 2) ** 2 if rising else np.cos(s * np.pi / 2) ** 2
    G = ramp(0.40, 0.50, True) * ramp(gate - 0.05, gate + 0.05, False)
    pad = 8 * t.size
    om = 2 * np.pi * np.fft.rfftfreq(pad, t[1] - t[0])
    early = (t > 0.05 * T) & (t < 0.45 * T)

    def burst(dip, field):
        alpha = float(np.dot(dip[early], field[early]) / np.dot(field[early], field[early]))
        return np.conj(np.fft.rfft((dip - alpha * field) * G, n=pad))       # int x(t) e^{+i Omega t} dt
    F0 = E0 * np.sin(w0 * t)
    B0 = burst(d0["dipole_molecule"], F0)
    B_sin = (burst(ds["dipole_molecule"], F0 + eps * E0 * np.sin(2 * w0 * t)) - B0) / eps
    B_cos = (burst(dc["dipole_molecule"], F0 + eps * E0 * np.cos(2 * w0 * t)) - B0) / eps
    orders = np.arange(10, 42, 2) if orders is None else np.asarray(orders)
    idx = np.array([int(np.argmin(np.abs(om - q * w0))) for q in orders])
    cp, cm = chi_from_quadratures(B_cos[idx], B_sin[idx])
    return {"orders": orders, "B0": B0[idx], "B_cos": B_cos[idx], "B_sin": B_sin[idx], "chi_plus": cp, "chi_minus": cm, "gate": float(gate),
            "eps": eps}
