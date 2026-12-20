# SPDX-License-Identifier: MIT
"""Independent-code (IC) comparison of the velocity-gauge semiconductor Bloch equations with CUED.

CUED (Wilhelm et al., Phys. Rev. B 103, 125419 (2021); https://github.com/ccmt-regensburg/CUED, MIT licence) solves the
two-band SBE in the band basis of the shifted momentum k + A(t), with the dipoles and the energy differences of its
symbolic Hamiltonian, by an ODE integrator.  The library propagates the density matrix in the orbital basis with the
exact unitary of H(k + A(t)) over each step and the relaxation in the instantaneous band basis
(``solids.sbe.sbe_velocity_gauge``), so the two share no code and not even the representation.

``compare_sbe_velocity_gauge``: CUED's tests 01 and 02 (the Dirac model H = A (k_y sigma_x - k_x sigma_y), A = 0.1974
a.u., on 2 x 2 and 5 x 2 points of a 0.5 x 0.1 a.u. rectangle; a 25 THz Gaussian pulse of 5 MV/cm, sigma 50 fs; T1 =
1000 fs, T2 = 1 fs; dt = 0.05 fs).  The library runs the same model, mesh, field (CUED's unit conversions) and damping
with half CUED's step, and its current is brought to CUED's definition: the filled valence band's velocity at k + A
added back (CUED subtracts it) and the weight dk_E dk_o / (2 pi)^2 per point.  The stored references
(``benchmarks/data/external/cued_dirac_velocity.json``, every 20th of the 40001 points) are compared over the whole
pulse; the deviation is relative to the largest |j|.  With CUED's own step the deviation is 8.5e-5, with half of it
2e-5 and with a quarter 7e-6: the library's splitting is second order in its step, so the comparison resolves the
dynamics far below the tolerance of 2e-4.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

__all__ = ["CHECKS", "compare_sbe_velocity_gauge", "DiracContinuum"]

_DATA = Path(__file__).resolve().parents[1] / "data" / "external" / "cued_dirac_velocity.json"
_FS, _MV, _THZ = 41.34137335, 0.0001944690381, 0.000024188843266          # CUED's conversions


class DiracContinuum:
    """H(k) = A_F (k_y sigma_x - k_x sigma_y) on explicit k points (no lattice): the model of CUED's Dirac tests, with
    the interface the velocity-gauge solver needs (H, grad_H, bands)."""
    dim, n_bands, has_connection = 2, 2, False

    def __init__(self, fermi_velocity: float = 0.1974):
        self.af = float(fermi_velocity)
        self.positions = np.zeros((2, 2))
        self._sx = np.array([[0, 1], [1, 0]], complex)
        self._sy = np.array([[0, -1j], [1j, 0]], complex)

    def H(self, k):
        k = np.atleast_2d(k)
        return self.af * (k[:, 1, None, None] * self._sx[None] - k[:, 0, None, None] * self._sy[None])

    def grad_H(self, k):
        n = np.atleast_2d(k).shape[0]
        return np.stack([np.broadcast_to(-self.af * self._sy, (n, 2, 2)), np.broadcast_to(self.af * self._sx, (n, 2, 2))], axis=1)

    def bands(self, k):
        return np.linalg.eigh(self.H(k))


def _one(test: dict, sub: int, stride: int) -> tuple:
    from ...solids.sbe import sbe_velocity_gauge
    m = DiracContinuum()
    nk1, nk2 = int(test["Nk1"]), int(test["Nk2"])
    LE, LO = 0.5, 0.1
    alpha = np.linspace(-0.5 + 1 / (2 * nk1), 0.5 - 1 / (2 * nk1), nk1)
    beta = np.linspace(-0.5 + 1 / (2 * nk2), 0.5 - 1 / (2 * nk2), nk2)
    e, eo = np.array([1.0, 0.0]), np.array([0.0, -1.0])
    kp = np.array([a * LE * e + b * LO * eo for b in beta for a in alpha])
    E0, f, sig = 5.0 * _MV, 25.0 * _THZ, 50.0 * _FS

    def field(t):
        return E0 * np.exp(-(t**2) / sig**2) * np.sin(2 * np.pi * f * t)
    dt = float(test["dt"]) / int(sub)
    n = (int(test["n_points"]) - 1) * int(sub) + 1
    t = float(test["t0"]) + dt * np.arange(n)
    rec = int(sub) * int(stride)
    r = sbe_velocity_gauge(m, field, t, direction=[1.0, 0.0], k_points=kp, T1=1000.0 * _FS, T2=1.0 * _FS, record_every=rec)
    Et = field(t)
    A = -np.concatenate([[0.0], np.cumsum(0.5 * (Et[1:] + Et[:-1]) * dt)])[::rec]
    vv = np.empty(A.size)
    for i, a in enumerate(A):                         # the filled valence band's velocity at k + A (CUED subtracts it)
        ks = kp + a * e
        _, V = m.bands(ks)
        v = m.grad_H(ks)[:, 0]
        vv[i] = float(np.real(np.einsum("ka,kab,kb->", V[:, :, 0].conj(), v, V[:, :, 0])))
    j = (np.asarray(r["current"]) * len(kp) + vv) * (LE / nk1) * (LO / nk2) / (2 * np.pi) ** 2
    ref = np.asarray(test["j_E_dir"], float)
    k = min(j.size, ref.size)
    return float(np.max(np.abs(j[:k] - ref[:k])) / np.max(np.abs(ref[:k]))), float(np.max(np.abs(ref))), int(k)


def compare_sbe_velocity_gauge(sub: int = 2) -> dict:
    """The library's velocity-gauge SBE against CUED's stored references of its tests 01 and 02 (module docstring)."""
    d = json.loads(_DATA.read_text())
    t0 = time.perf_counter()
    rows = {key: _one(test, sub, int(d["stride"])) for key, test in d["tests"].items()}
    worst = max(v[0] for v in rows.values())
    tol = 2e-4
    return {"available": True, "passed": bool(worst < tol), "max": worst, "tolerance": tol, "sub_steps": int(sub),
            "by_test": {k: {"max_relative": v[0], "max_abs_reference": v[1], "points": v[2]} for k, v in rows.items()},
            "commit": d["commit"], "seconds": time.perf_counter() - t0}


CHECKS = [
    {"check": "sbe_velocity_gauge_agrees_with_cued",
     "code": "cued",
     "value": "max",
     "function": "compare_sbe_velocity_gauge",
     "kind": "reference",
     "parameter_source": "independent code: CUED (stored regression outputs of its tests 01 and 02, the two-band Dirac model in the "
                         "velocity gauge; Wilhelm et al., Phys. Rev. B 103, 125419 (2021))",
     "expected": "max_t |j_lib(t) - j_CUED(t)| / max_t |j_CUED(t)| < 2e-4 over the whole pulse, in each of the two tests",
     "observables": ["current along the field j(t) of the two-band Dirac model on 2 x 2 and 5 x 2 points "
                     "(solids.sbe.sbe_velocity_gauge), 2001 of the 40001 stored time points of each test"],
     "justification": "CUED's references were integrated with its ODE solver at dt = 0.05 fs; the library runs half that step, "
                      "and its deviation from the references falls as its second-order splitting predicts (8.5e-5, 2.2e-5 "
                      "and 7e-6 at 1, 1/2 and 1/4 of CUED's step), so 2e-4 holds the comparison an order of magnitude above "
                      "the discretization while any error of the model, the field, the damping or the current's definition "
                      "fails it (the filled valence band's velocity that CUED subtracts is as large as the current itself: "
                      "1.02 and 1.10 times its largest value in the two tests)."},
]
