# SPDX-License-Identifier: MIT
"""RABBITT with a quantum dressing field.

A sideband between harmonics q-1 and q+1 is reached by absorbing a dressing photon from q-1 (amplitude M_a) or emitting
one from q+1 (M_e). With the dressing mode quantized and the transitions in second-order perturbation theory, the
sideband signal over the dressing state is

    S(tau) = |M_a|^2 <a^dag a> + |M_e|^2 <a a^dag> + 2 Re[M_a M_e^* <a^2> exp(2i omega tau)],

with <a a^dag> = <a^dag a> + 1, the emission that the vacuum stimulates. The sideband oscillates through the anomalous
moment <a^2>. Its visibility V = 2 |M_a M_e <a^2>| / (|M_a|^2 n + |M_e|^2 (n + 1)) and phase arg(M_a M_e^* <a^2>):
* coherent dressing |alpha>: V = 2|alpha|^2 / (2|alpha|^2 + 1) for equal pathways, the classical full visibility only
  for strong fields;
* thermal dressing: <a^2> = 0, no oscillation at any intensity;
* squeezed vacuum (r, theta): |<a^2>| = sinh r cosh r, n = sinh^2 r, V = tanh 2r for equal pathways, with the
  oscillation phase locked to theta. For mean photon number n, V = 2 sqrt(n (n + 1)) / (2n + 1);
* unequal pathways multiply V by 2|M_a M_e|/(|M_a|^2 + |M_e|^2) in the strong-field limit. At a few photons the
  emission pathway carries the vacuum term, n + 1: V is largest where the two pathways have equal rates,
  |M_e|^2 (n + 1) = |M_a|^2 n (squeezed vacuum reaches V = 1 there), so a weaker emission pathway raises V above its
  equal-pathway value and a stronger one lowers it (squeezed vacuum of one photon: 0.992 at |M_e/M_a| = 0.8, 0.943 at
  1, 0.857 at 1.25).

The classical ``expdesign.rabbitt_sidebands`` is the strong coherent limit. RABBITT is then a meter of the dressing
field's anomalous moment, not of its intensity.

:func:`rabbitt_ladder` lists the energy ladder of the scheme: the photoelectron lines of the odd
harmonics and of the sidebands between them, with the two pathways of each sideband.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["dressing_moments", "quantum_dressing_rabbitt", "rabbitt_ladder"]


def dressing_moments(kind: str, **p) -> dict:
    """<a^dag a> and <a^2> of a dressing mode: ``coherent`` (alpha), ``thermal`` (n), ``squeezed_vacuum`` (r, theta),
    ``displaced_squeezed`` (alpha, r, theta)."""
    if kind == "coherent":
        a = complex(p["alpha"])
        return {"n": abs(a) ** 2, "a2": a * a}
    if kind == "thermal":
        return {"n": float(p["n"]), "a2": 0j}
    if kind in ("squeezed_vacuum", "displaced_squeezed"):
        r, th = float(p["r"]), float(p.get("theta", 0.0))
        a = complex(p.get("alpha", 0.0))
        return {"n": np.sinh(r) ** 2 + abs(a) ** 2, "a2": -np.exp(1j * th) * np.sinh(r) * np.cosh(r) + a * a}
    raise ValueError(f"unknown dressing state {kind!r}")


def quantum_dressing_rabbitt(moments: dict, delays: np.ndarray, omega: float, M_a: complex = 1.0, M_e: complex = 1.0) -> dict:
    """The sideband signal S(tau), its visibility and phase for a dressing mode with the given moments."""
    n, a2 = float(moments["n"]), complex(moments["a2"])
    base = abs(M_a) ** 2 * n + abs(M_e) ** 2 * (n + 1)
    cross = M_a * np.conj(M_e) * a2
    tau = np.asarray(delays, float)
    S = base + 2 * np.real(cross * np.exp(2j * omega * tau))
    return {"signal": S, "visibility": float(2 * abs(cross) / base) if base > 0 else 0.0, "phase": float(np.angle(cross)), "mean": float(base)}


def rabbitt_ladder(omega: float, Ip: float, orders: Sequence[int]) -> dict:
    """The energy ladder of RABBITT: the photoelectron lines of the odd harmonics q and of the even sidebands 2n between
    them, with the two pathways of each sideband.

    Harmonic q (photon energy q omega) ionizes to the kinetic energy q omega - Ip; the sideband 2n, at
    2n omega - Ip, is reached from harmonic 2n - 1 by absorbing one dressing photon of energy omega or from harmonic
    2n + 1 by emitting one (the pathways M_a and M_e of :func:`quantum_dressing_rabbitt`). A sideband is listed only
    between two given harmonics q and q + 2, since both pathways must exist for it to oscillate.

    Parameters
    ----------
    omega : float
        Frequency of the dressing field (a.u.), > 0; the harmonics are its odd multiples.
    Ip : float
        Ionization potential (a.u.), >= 0.
    orders : sequence of int
        The harmonic orders, odd positive integers without repeats (integral floats are accepted); refused otherwise.

    Returns
    -------
    dict
        ``"orders"`` (the orders given, sorted ascending, int), ``"harmonic_energy"`` (q omega - Ip, a.u.),
        ``"above_threshold"`` (bool: q omega > Ip), ``"sidebands"`` (the even orders q + 1 between consecutive given
        harmonics q and q + 2, int), ``"sideband_energy"`` (2n omega - Ip, a.u.), ``"sideband_above_threshold"`` (bool:
        2n omega > Ip), ``"paths"`` (one dict per sideband: ``{"sideband": 2n, "absorb": (2n - 1, +1), "emit":
        (2n + 1, -1)}``, the harmonic order and the number of dressing photons absorbed, +1, or emitted, -1),
        ``"omega"`` and ``"Ip"``.
    """
    omega, Ip = float(omega), float(Ip)
    if not (np.isfinite(omega) and omega > 0.0):
        raise ValueError(f"omega must be a positive frequency (a.u.), not {omega!r}")
    if not (np.isfinite(Ip) and Ip >= 0.0):
        raise ValueError(f"Ip must be a non-negative ionization potential (a.u.), not {Ip!r}")
    raw = np.asarray(orders).reshape(-1)
    if raw.dtype == bool or not (np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)):
        raise ValueError(f"orders must be odd integers, not {list(raw)!r}")
    qf = raw.astype(float)
    bad = ~np.isfinite(qf) | (qf != np.round(qf))
    if bad.any():
        raise ValueError(f"harmonic orders must be integers; not integers: {qf[bad].tolist()}")
    q = np.sort(np.round(qf).astype(int))
    if np.any(q % 2 == 0):
        raise ValueError(f"RABBITT harmonics are odd orders (the sidebands between them are even); even orders given: "
                         f"{q[q % 2 == 0].tolist()}")
    if np.any(q < 1):
        raise ValueError(f"harmonic orders must be positive; given: {q[q < 1].tolist()}")
    if np.unique(q).size != q.size:
        raise ValueError(f"repeated harmonic orders: {sorted({int(x) for x in q if np.sum(q == x) > 1})}")
    sb = np.array([int(a) + 1 for a, b in zip(q[:-1], q[1:]) if int(b) - int(a) == 2], dtype=int)
    return {"orders": q, "harmonic_energy": q * omega - Ip, "above_threshold": q * omega > Ip,
            "sidebands": sb, "sideband_energy": sb * omega - Ip, "sideband_above_threshold": sb * omega > Ip,
            "paths": [{"sideband": int(s), "absorb": (int(s) - 1, +1), "emit": (int(s) + 1, -1)} for s in sb],
            "omega": omega, "Ip": Ip}
