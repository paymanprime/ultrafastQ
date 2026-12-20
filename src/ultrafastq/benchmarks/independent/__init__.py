# SPDX-License-Identifier: MIT
"""Comparisons of the library's engines with independent codes run live.

Each module computes physical quantities twice, with the library and with a code written independently of it, and
returns the deviations with their definitions, the tolerances and the error estimates behind them, the parameters and
the diagnostics (``{"available", "passed", ...}``; ``available`` is False when the independent code is not installed):

* :mod:`.qutip_open`: the open-system engines (``open_systems``: steady state, g2, the Mollow spectrum, quantum-jump
  trajectories) against QuTiP 5;
* :mod:`.qutip_fock`: Fock-space, non-Gaussian and QED engines (photon-subtracted and -added states, click heralding,
  the driven Jaynes-Cummings atom, hybrid matter-field states) against QuTiP 5;
* :mod:`.walrus`: multimode Gaussian photon and click statistics (twin-beam heralding, click patterns, photon-number
  moments, Fock conditioning) against The Walrus;
* :mod:`.detectors_qed`: the photon-number-resolving and homodyne POVMs against The Walrus and QuTiP,
  and the open-system QED engine (``open_systems.qed_adapter``) against QuTiP;
* :mod:`.cued_sbe`: the velocity-gauge semiconductor Bloch equations against the stored regression
  outputs of CUED (two-band Dirac model).

Each module lists its checks in ``CHECKS``: the check's name, the comparison function, the code compared with (a key
of :data:`ultrafastq.benchmarks.independent_codes.CODES`), the result entry reported as the check's value, the
criterion, the observables and the justification of the tolerance.  The library record ``independent_codes`` runs
them all (:func:`run`); their comparison protocols are in ``benchmarks/data/external/protocols.json``.
"""
from __future__ import annotations

import time

from . import cued_sbe, detectors_qed, qutip_fock, qutip_open, walrus

__all__ = ["MODULES", "comparisons", "run"]

MODULES = (qutip_open, qutip_fock, walrus, detectors_qed, cued_sbe)


def comparisons() -> dict:
    """Every comparison, by check name: its ``CHECKS`` entry with the module that runs it."""
    out = {}
    for m in MODULES:
        for spec in m.CHECKS:
            if spec["check"] in out:
                raise ValueError(f"duplicate comparison {spec['check']}")
            out[spec["check"]] = {**spec, "module": m.__name__}
    return out


def run(check: str) -> dict:
    """Run one comparison; the result carries its wall time in ``seconds``."""
    spec = comparisons()[check]
    mod = next(m for m in MODULES if m.__name__ == spec["module"])
    t0 = time.perf_counter()
    res = getattr(mod, spec["function"])()
    res.setdefault("seconds", time.perf_counter() - t0)
    return res
