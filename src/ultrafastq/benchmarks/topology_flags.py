# SPDX-License-Identifier: MIT
"""Which high-harmonic signatures say something about topology, and which do not (Neufeld, Tancogne-Dejean, Hübener,
De Giovannini & Rubio, 'Are there universal signatures of topological phases in high-harmonic generation? Probably
not.', Phys. Rev. X 13, 031011 (2023); arXiv:2303.17300).

The reference compared harmonic emission from the topological and trivial phases of Kane–Mele insulators ab initio and
found four proposed signatures unreliable — harmonic helicity, anomalous ellipticity, elliptical dichroism and emission
delays — because crystal symmetry and chemistry dominate them.  The library's own topology records touch the same
question, so this registry states for each signature whether it is topology-specific, with the reason and the source,
and the records point to it.

In the SSH chain the point can be made exactly: swapping the two hopping amplitudes leaves the bulk bands
E(k) = ±|v + w e^{ik}| unchanged while the winding number goes from one to zero, so nothing computed from the bulk
bands alone can tell the phases apart.  What differs are the edge states, whose weight in a chain of N cells is of
order 1/N — which is why the library's squeezing contrast between the phases falls with the chain length."""

from __future__ import annotations

import numpy as np

TOPOLOGY_SIGNATURES = {
    "hhg_helicity": {"topology_specific": False, "source": "neufeld2023topology",
                     "reason": "set by crystal symmetry and orbital chemistry in both phases"},
    "anomalous_hhg_ellipticity": {"topology_specific": False, "source": "neufeld2023topology",
                                  "reason": "present across the phase transition, not tied to the invariant"},
    "hhg_elliptical_dichroism": {"topology_specific": False, "source": "neufeld2023topology",
                                 "reason": "follows the crystal structure rather than the topology"},
    "hhg_emission_delays": {"topology_specific": False, "source": "neufeld2023topology",
                            "reason": "not a unique or universal marker of the phase"},
    "near_gap_harmonic_squeezing": {"topology_specific": False, "source": "lange2026ssh",
                                    "reason": "appears in both phases of the SSH chain (check squeezing_near_gap_both_phases)"},
    "edge_weighted_squeezing_contrast": {"topology_specific": True, "source": "lange2026ssh",
                                         "reason": "carried by the edge states, so it shrinks with the chain length; an edge effect, not a bulk one"},
    "open_chain_harmonic_contrast": {"topology_specific": True, "source": "lange2026ssh",
                                     "reason": "the harmonic yields of the open chain differ through the in-gap edge states only; the contrast falls from more than three decades at 10 cells towards zero with the length and depends on the termination"},
    "bulk_dipole_geometry_contrast": {"topology_specific": False, "source": "lange2026ssh",
                                      "reason": "with unequal intra- and intercell distances the two hopping patterns differ in their dipole geometry, a persistent but non-topological contrast"},
}

FLAGGED_RECORDS = ("lange2026ssh", "topology_statistics2026")


def is_topology_specific(signature: str) -> bool:
    """Whether a signature is registered as able to discriminate the topological phase."""
    return bool(TOPOLOGY_SIGNATURES[str(signature)]["topology_specific"])


def unreliable_signatures(source: str | None = None) -> list:
    """Signatures registered as not topology-specific, optionally from one source."""
    return sorted(k for k, v in TOPOLOGY_SIGNATURES.items()
                  if not v["topology_specific"] and (source is None or v["source"] == source))


def ssh_bulk_bands(v: float, w: float, n_k: int = 721) -> np.ndarray:
    """Upper bulk band |v + w e^{ik}| of the SSH chain on a uniform k grid."""
    k = np.linspace(-np.pi, np.pi, int(n_k))
    return np.abs(float(v) + float(w) * np.exp(1j * k))


def ssh_winding(v: float, w: float) -> int:
    """Winding number of v + w e^{ik}: one when |w| > |v|, zero otherwise."""
    return int(abs(float(w)) > abs(float(v)))


def swap_test(v: float, w: float) -> dict:
    """Swap the hoppings: the sorted bulk band is unchanged while the winding flips."""
    a = np.sort(ssh_bulk_bands(v, w))
    b = np.sort(ssh_bulk_bands(w, v))
    return {"band_difference": float(np.max(np.abs(a - b))), "winding": (ssh_winding(v, w), ssh_winding(w, v))}


__all__ = ["FLAGGED_RECORDS", "TOPOLOGY_SIGNATURES", "is_topology_specific", "ssh_bulk_bands", "ssh_winding",
           "swap_test", "unreliable_signatures"]
