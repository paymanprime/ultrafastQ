# SPDX-License-Identifier: MIT
"""Accuracy targets of the validation, separated into consistency and validation against independent physics.

Consistency asks whether the library agrees with itself and with mathematics: closed forms, cross-module identities,
numerical convergence, the quantum-orbit route against the periodic strong-field solution.  Validation asks whether it
agrees with something it did not produce: independent codes, published numerical results, measured data.  Each category
has a target set before the comparison and the accuracy achieved; categories whose comparisons need the cluster runs
listed in ``docs/long_runs/2026-09-26_hydrogen_ensembles_3d/specification.md`` carry their targets and no achieved value."""

from __future__ import annotations

import numpy as np

#: Targets and achieved accuracies that come from the SM tables and the external comparisons (``benchmarks.external``),
#: with the function that produces each number.
_STATIC = [
    {"group": "consistency", "category": "numerical convergence of the 1D TDSE",
     "target": "ionization to 1e-3, plateau spectra to 0.01 decades", "achieved": "1e-3, 0.004 decades",
     "source": "SM convergence tables"},
    {"group": "consistency", "category": "quantum-orbit SFA against the periodic SFA (1600 nm, mid-plateau)",
     "target": "amplitudes 2 dB, relative phase 0.2 rad, coherent spectrum 1 dB", "achieved": "1.2 dB, 0.08 rad, 0.65 dB",
     "source": "semiclassical.periodic_sfa_amplitudes"},
    {"group": "validation", "category": "Gaussian states against The Walrus",
     "target": "1e-12", "achieved": "3e-14", "source": "benchmarks.external.compare_thewalrus"},
    {"group": "validation", "category": "Fock states and a lossy cat state against QuTiP",
     "target": "1e-6 (master equation), 1e-12 (states)", "achieved": "2e-7, 3e-14", "source": "benchmarks.external.compare_qutip"},
    {"group": "validation", "category": "1D TDSE against an independent Crank-Nicolson solver",
     "target": "ionization 1%, plateau 0.05 decades", "achieved": "0.3%, 0.02 decades",
     "source": "benchmarks.external.compare_tdse_algorithms"},
    {"group": "validation", "category": "static rates against exact complex-scaling rates of hydrogen",
     "target": "report the model error", "achieved": "ADK and static PPT 1.5-3.5 times too large (0.04-0.1 a.u.)",
     "source": "benchmarks.external.compare_static_rates"},
    {"group": "validation", "category": "SFA and 1D TDSE against a 3D TDSE (1.0-2.5e14 W/cm^2)",
     "target": "ionization within a factor 2; plateau within 0.3 decades over H11-N_c; clamp factor c within 0.2",
     "achieved": "ends within 0.4 (SFA) and 0.6 (1D) orders; ionization within 9% (exact rates + PPT) and a factor 1.9 (ADK), "
                 "1D 2.3-12 times too high (fails); peak heights 5-10 dB rms (fails); c = 1.26 (1.26-1.30 for 24-48 nodes; 1.33 with 16) "
                 "against 1.33 (ADK), 1.41 (1D) and 1.47 (exact rates + PPT: 0.17-0.21 above, fails at 48 nodes), each c from the "
                 "mean of the ends at 0.35 and 0.5 I_sat",
     "source": "record tdse3d_hydrogen (Qprop 3.2, this work)"},
    {"group": "validation", "category": "further measured datasets (electron statistics, harmonic yields)",
     "target": "|pull| <= 2 per quantity, chi^2/dof <= 2",
     "achieved": "electron statistics: orders and tail reproduced; Fano factors chi^2 15.9/5 (p = 0.007) with one mode number, 5.8/4 (p = 0.21, pulls <= 1.6) with compression above ~150 electrons; harmonic yields of LN: "
                 "not reproduced by a per-shot power law; H4-H6 within 0.085-0.167 decades by the BSV average of the coherent "
                 "single-shot response with one fitted factor on the BSV intensity, H7 not reproduced; five datasets not available",
     "source": "records heimerl2024, rasputnyi2024 (docs/data)"},
]


def accuracy_targets(suite: dict | None = None, identities: list | None = None) -> list[dict]:
    """Rows of the accuracy-target table: group (consistency / validation), category, target, achieved, source.

    With a validation ``suite`` (``run_validation_suite()``) the closed-form and data-reproduction rows are filled from
    it; with ``identities`` (``run_identity_checks()``) the identity row reports the largest difference relative to its
    tolerance."""
    from .dashboard import evidence_class
    rows: list[dict] = []
    if suite is not None:
        res = suite["results"]
        cf = [r for r in res if evidence_class(r) == "CF"]
        rows.append({"group": "consistency", "category": "closed forms reproduced (evidence class CF)",
                     "target": "the tolerance stated with each check", "achieved": f"{sum(r.passed for r in cf)} of {len(cf)} within it",
                     "source": "benchmarks.run_validation_suite"})
        rd = [r for r in res if evidence_class(r) == "RD" and getattr(r, "kind", "") != "summary" and getattr(r, "pull", None) is not None]
        if rd:
            pulls = np.array([float(r.pull) for r in rd])
            records = ", ".join(sorted({r.benchmark for r in rd}))
            rows.append({"group": "validation", "category": f"measured data, every quantity with a pull ({records})",
                         "target": "|pull| <= 2 per quantity, chi^2/dof <= 2",
                         "achieved": f"max |pull| {np.max(np.abs(pulls)):.2f} over {len(rd)} quantities",
                         "source": f"benchmarks.run_validation_suite ({records})"})
    if identities is not None:
        exact = [i for i in identities if np.isfinite(i.get("difference", np.nan)) and np.isfinite(i.get("tolerance", np.nan))
                 and 0 < i["tolerance"] <= 1e-8]
        worst = max((i["difference"] for i in exact), default=float("nan"))
        rows.append({"group": "consistency", "category": "cross-module identities",
                     "target": "the tolerance stated with each identity (1e-8 or tighter for exact relations)",
                     "achieved": f"{sum(i['agree'] for i in identities)} of {len(identities)} agree; the {len(exact)} exact relations to {worst:.0e}",
                     "source": "benchmarks.run_identity_checks"})
    rows.extend(dict(r) for r in _STATIC)
    order = {"consistency": 0, "validation": 1}
    return sorted(rows, key=lambda r: order[r["group"]])


__all__ = ["accuracy_targets"]
