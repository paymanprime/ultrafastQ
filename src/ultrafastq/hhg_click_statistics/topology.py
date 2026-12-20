# SPDX-License-Identifier: MIT
"""Band topology read from the photon-counting statistics of solid harmonics.

Ilin, Solntsev and Iorsh (arXiv:2604.20388) write a universal Lindblad-type
equation for the joint photon–matter density matrix in a weak-correlation
expansion, rotate the photon space onto the driving laser so that the
problem separates into a classically pumped lattice and a photonic vacuum,
and show that the quantum properties of the emitted field are dictated by
the **current–current fluctuations** of the material — the same object the
library already builds for finite chains in
:mod:`ultrafastq.qed.current_correlation`.  Their conclusion is that the
topological phase of an SSH chain gives both a stronger harmonic response
and stronger quantum-light signatures than the trivial phase, and that the
squeezing needs no Kerr term: in the mesoscopic regime the genuine quantum
Kerr contribution is higher order in the light–matter coupling and
negligible beside the current fluctuations.

This module completes the second half of that statement.  The library
already records, from the connected current correlations, that the
*squeezing* contrast between the two phases collapses as the chain is
lengthened (record ``lange2026ssh``).  Here the same Gaussian states are
read out in **field counting** instead — mean photon number, variance,
Mandel factor and ``g⁽²⁾(0)`` — so the two discriminators can be compared
on one footing and their length dependence stated side by side.

For a single-mode Gaussian state with displacement ``α`` and covariance
``V`` in the convention where the vacuum is ``½𝟙``,

    ⟨N⟩   = ½ Tr V − ½ + |α|² ,
    Var N = ½ Tr V² − ¼ + μᵀ V μ ,      μ = √2 (Re α, Im α) ,
    g⁽²⁾(0) = 1 + (Var N − ⟨N⟩) / ⟨N⟩² ,

which reproduces the closed forms of the standard states exactly: 1 for a
coherent state, 2 for a thermal state and 3 + 1/n̄ for squeezed vacuum.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def gaussian_counting_statistics(state: dict) -> dict:
    """Field-counting statistics of one Gaussian harmonic mode.

    ``state`` is an entry of the list returned by
    :func:`ultrafastq.qed.harmonic_state_from_current` (or any dict with
    ``cov`` and ``alpha``)."""
    V = np.asarray(state["cov"], float)
    alpha = complex(state["alpha"])
    mu = np.sqrt(2.0) * np.array([alpha.real, alpha.imag])
    N = float(0.5 * np.trace(V) - 0.5 + abs(alpha) ** 2)
    var = float(0.5 * np.trace(V @ V) - 0.25 + mu @ (V @ mu))
    g2 = float(1.0 + (var - N) / N**2) if N > 0 else float("nan")
    return {"mean_photons": N, "variance": var, "mandel_q": float(var / N - 1.0) if N > 0 else float("nan"),
            "g2": g2, "super_poissonian": bool(g2 > 1.0 + 1e-12), "sub_poissonian": bool(g2 < 1.0 - 1e-12),
            "scope": "single-mode Gaussian field-counting statistics; no detection loss, one mode per frequency"}


def topological_photon_statistics(chain, E0: float, omega: float, omega_grid, coupling: float = 1e-3,
                                  gap_window: float = 0.015, **kw) -> dict:
    """Photon-counting statistics of the harmonics emitted by a chain, with
    its topological invariant.

    Returns ``g2``, the Mandel factor and the mean photon number on the
    emitted-frequency grid, the values in a window around the band gap
    (the same window convention as
    :func:`ultrafastq.qed.squeezing_spectrum`), and the winding number the
    chain reports from its closed form, so that a statistical observable
    and a topological invariant are carried in one result."""
    from ..qed import harmonic_state_from_current
    og = np.atleast_1d(np.asarray(omega_grid, float))
    resp = chain.response(E0, omega, keep_correlations=True, omega_grid=og, **kw)
    st = harmonic_state_from_current(resp, coupling)
    rows = [gaussian_counting_statistics(s) for s in st["states"]]
    g2 = np.array([r["g2"] for r in rows])
    Q = np.array([r["mandel_q"] for r in rows])
    N = np.array([r["mean_photons"] for r in rows])
    gap = float(chain.band_gap())
    near = np.abs(st["omega"] - gap) <= gap_window
    i_gap = int(np.argmin(np.abs(st["omega"] - gap)))
    # g2 = 1 + (Var N - <N>)/<N>^2 diverges for a nearly dark mode, so the window value is
    # taken at the BRIGHTEST mode inside it: the one a photon-counting experiment would use
    idx = np.where(near)[0]
    j = int(idx[np.argmax(N[idx])]) if idx.size else i_gap
    finite = np.isfinite(g2)
    minvar = np.asarray(st["min_variance"], float)
    return {"omega": st["omega"], "g2": g2, "mandel_q": Q, "mean_photons": N, "states": st["states"],
            "physical": bool(np.all(minvar >= 0.0)), "min_variance_min": float(np.min(minvar)),
            "gap": gap, "winding_number": int(chain.winding_number()), "zak_phase": float(chain.zak_phase()),
            "topological": bool(int(chain.winding_number()) != 0),
            "g2_at_gap": float(g2[i_gap]), "g2_near_gap": float(g2[j]), "photons_near_gap": float(N[j]),
            "index_near_gap": j, "omega_near_gap": float(st["omega"][j]),
            "g2_max": float(np.nanmax(g2[finite])) if np.any(finite) else float("nan"),
            "min_variance": st["min_variance"], "coupling": float(coupling), "n_cells": int(chain.n_cells),
            "scope": ("field-counting readout of the Gaussian harmonic states built from the connected current "
                      "correlations; the near-gap value uses the same window convention as the squeezing spectrum, "
                      "and the invariant is the closed-form winding number of the chain")}


def topology_counting_scan(lengths: Sequence[int], E0: float, omega: float, omega_grid, v: float = 0.06,
                           w: float = 0.10, coupling: float = 1e-3, **kw) -> dict:
    """Photon-counting and squeezing readouts of both phases against chain
    length: a **diagnostic**, not a discriminator.

    The two phases are the same chain with ``v`` and ``w`` exchanged, so the
    band gap is identical and only the topology differs.  The squeezing side
    uses the near-gap convention of the registered record so the two columns
    are on one footing.

    Read the output with the caveats in ``scope``: ``g2 = 1 + (Var N - <N>)/<N>^2``
    diverges as a mode goes dark, and near the gap the trivial chain emits of
    order 1e-11 photons per mode, so any contrast built from those modes
    reports the window convention rather than the topology.  The value here is
    taken at the brightest mode inside the window, which removes the
    divergence but leaves a quantity that is not monotone in length; and the
    couplings at which the registered squeezing contrast is non-zero push the
    linearized transfer past positivity (``physical`` is False there).  The
    function therefore reports numbers and flags and makes no claim about
    which readout discriminates the phases more robustly."""
    from ..media import SSHChain
    from ..qed import squeezing_spectrum
    og = np.asarray(omega_grid, float)
    rows = []
    for n in lengths:
        topo = SSHChain(n_cells=int(n), v=v, w=w)
        triv = SSHChain(n_cells=int(n), v=w, w=v)
        a = topological_photon_statistics(topo, E0, omega, og, coupling=coupling, **kw)
        b = topological_photon_statistics(triv, E0, omega, og, coupling=coupling, **kw)
        sa = squeezing_spectrum(topo, E0, omega, og, coupling=coupling, **kw)["min_variance_near_gap"]
        sb = squeezing_spectrum(triv, E0, omega, og, coupling=coupling, **kw)["min_variance_near_gap"]
        rows.append({"n_cells": int(n), "winding_topological": a["winding_number"], "winding_trivial": b["winding_number"],
                     "g2_topological": a["g2_near_gap"], "g2_trivial": b["g2_near_gap"],
                     "photons_topological": a["photons_near_gap"], "photons_trivial": b["photons_near_gap"],
                     "squeezing_topological": float(sa), "squeezing_trivial": float(sb),
                     "squeezing_contrast": float(abs(sb - sa)),
                     "physical": bool(a["physical"] and b["physical"] and sa >= 0.0 and sb >= 0.0)})
    return {"rows": rows, "n_cells": np.asarray(lengths, int),
            "g2_topological": np.array([r["g2_topological"] for r in rows]),
            "g2_trivial": np.array([r["g2_trivial"] for r in rows]),
            "squeezing_contrast": np.array([r["squeezing_contrast"] for r in rows]),
            "all_physical": bool(all(r["physical"] for r in rows)),
            "min_photons": float(min(min(r["photons_topological"], r["photons_trivial"]) for r in rows)),
            "scope": ("diagnostic scan of both readouts against chain length; g2 diverges for a nearly dark mode and "
                      "is therefore taken at the brightest mode in the gap window, the squeezing side uses the "
                      "registered near-gap convention, and `physical` records whether the linearized transfer stayed "
                      "inside positivity. No robustness claim is attached: the comparison depends on the window "
                      "convention and on the coupling regime")}


