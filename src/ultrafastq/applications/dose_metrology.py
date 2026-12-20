# SPDX-License-Identifier: MIT
"""Dose-limited metrology: Fisher information per absorbed photon.

For fragile samples (bio-imaging near the damage threshold, XUV
transient absorption) the right figure of merit is not precision per
shot but precision per unit DAMAGE. This module reports quantum Fisher
information for transmission and phase estimation together with the
photons the sample absorbs per probe use, the dose-normalized figure
``F_Q / absorbed``, optimal-probe design at fixed input energy, and
damage-budget feasibility.

Exact anchors (test suite):

* Coherent transmission probe: ``F_η = N/η`` (numeric chain matches
  to 1e-6 — the convention anchor for the whole module), hence the
  dose-normalized value ``1/(η(1−η))`` is INDEPENDENT of probe power:
  brighter coherent probes buy nothing per unit damage.
* Fock probe: ``F_η = n/(η(1−η))`` — the dose-normalized advantage
  over coherent is exactly ``1/(1−η)``.
* Squeezed-vacuum transmission probe:
  ``F_η = N[η² + (1−η)²]/{η(1−η)[1 + 2Nη(1−η)]}``, symmetric under
  η → 1 − η with its minimum ``4N/(N+2)`` at η = 1/2.  It never exceeds
  the Fock probe; it lies below the coherent probe for η ≤ 1/2 at any N
  and above it at high transmission (beyond η = 3/4 for N = 4).
* Phase on a lossy sample: coherent ``F_φ = 4ηN`` exactly; lossless
  all-squeezed ``F_φ = 8N(N+1)`` exactly.  The probe's squeezed axis
  matters (:func:`phase_qfi_lossy`, ``orientation``): squeezed along the
  displacement ("amplitude", the default of :func:`phase_qfi_lossy`) the
  squeeze-fraction landscape under loss dips before the all-squeezed end;
  squeezed across it ("phase", the optimal axis: the displacement term is
  largest and the covariance term does not depend on the axis) it rises to
  an interior maximum at a small squeeze fraction under loss (0.16 for
  N = 4 at η = 0.3, F = 5.84).  :func:`optimal_probe_dose_limited` searches
  globally.

Domain: a transmission 0 ≤ η ≤ 1 (0 < η < 1 when η itself is estimated, whose QFI diverges at the ends), a photon number
N ≥ 0 and a squeeze fraction in [0, 1]; other inputs are refused (``ValueError``).

Extends :func:`ultrafastq.applications.twin_beam_absorption` into a
principled framework; reuses
:func:`ultrafastq.su11_interferometer.gaussian_qfi` and the Gaussian
loss channel.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..gaussian_multimode import (
    MultimodeGaussianState,
    phase_symplectic,
    squeezer_symplectic,
)
from ..su11_interferometer import gaussian_qfi

ORIENTATIONS = ("amplitude", "phase", "optimal")


def _check_domain(eta: float, n_photons: float, squeeze_fraction: float = 0.0, *, estimated: bool = False) -> None:
    """Refuse a transmission outside 0 <= eta <= 1 (0 < eta < 1 when eta is the ``estimated`` parameter), a negative
    or non-finite photon number, and a squeeze fraction outside [0, 1] (see the module docstring)."""
    e = float(eta)
    inside = (0.0 < e < 1.0) if estimated else (0.0 <= e <= 1.0)
    if not (math.isfinite(e) and inside):
        raise ValueError(f"eta = {eta} is not a transmission ({'0 < eta < 1' if estimated else '0 <= eta <= 1'})")
    if not (math.isfinite(float(n_photons)) and float(n_photons) >= 0.0):
        raise ValueError(f"n_photons = {n_photons} must be a non-negative photon number")
    if not 0.0 <= float(squeeze_fraction) <= 1.0:
        raise ValueError(f"squeeze_fraction = {squeeze_fraction} must lie in [0, 1]")


def _probe(n_photons: float, squeeze_fraction: float, axis: float = 0.0
           ) -> MultimodeGaussianState:
    """Displacement along x; the squeezed axis at ``axis`` from x (0: amplitude squeezing, pi/2: phase squeezing)."""
    n_sq = float(squeeze_fraction) * float(n_photons)
    n_coh = float(n_photons) - n_sq
    r = np.arcsinh(np.sqrt(max(n_sq, 0.0)))
    st = MultimodeGaussianState.vacuum(1)
    if r > 0:
        st = st.apply_symplectic(squeezer_symplectic([r], [float(axis)]))
    if n_coh > 0:
        st = st.displace([np.sqrt(n_coh)])
    return st


# ---------------------------------------------------------------------------
# task QFIs
# ---------------------------------------------------------------------------

def transmission_qfi(
    probe: str = "coherent",
    eta: float = 0.7,
    n_photons: float = 1.0,
    state: Optional[MultimodeGaussianState] = None,
    deta: float = 1e-5,
) -> float:
    """QFI for estimating the sample transmission η.

    ``probe``: ``"coherent"`` (analytic N/η), ``"fock"`` (analytic
    n/(η(1−η))), ``"squeezed_vacuum"`` or ``"custom"`` (numeric
    Gaussian family through the loss channel; ``custom`` uses
    ``state``).  The squeezed vacuum of N photons gives
    ``N[η² + (1−η)²]/{η(1−η)[1 + 2Nη(1−η)]}``, the same at η and 1 − η.
    """
    _check_domain(eta, n_photons, estimated=True)
    eta = float(eta)
    if probe == "coherent":
        return float(n_photons) / eta
    if probe == "fock":
        return float(n_photons) / (eta * (1.0 - eta))
    if probe == "squeezed_vacuum":
        base = _probe(n_photons, 1.0)
    elif probe == "custom":
        if state is None:
            raise ValueError("custom probe needs state=")
        base = state
    else:
        raise ValueError("probe must be coherent/fock/"
                         "squeezed_vacuum/custom")
    return gaussian_qfi(lambda e: base.loss([e]), eta, dphi=deta)


def phase_qfi_lossy(
    n_photons: float,
    squeeze_fraction: float,
    eta: float,
    phi: float = 0.4,
    *,
    orientation: str = "amplitude",
) -> float:
    """QFI for a phase imprinted by a lossy sample: probe (energy
    split between squeezing and displacement) → loss(η) → phase.

    The probe is displaced along x; ``orientation`` sets its squeezed
    axis.  ``"amplitude"`` (the default, and the only probe before release
    2.29.0, when the docstring did not say so): the squeezed quadrature
    along the displacement, the worst orientation for a phase, whose
    displacement term is ``4|α|² e^(−2r)`` at η = 1 (48.8 for N = 4 split
    evenly).  ``"phase"``: the squeezed quadrature along the direction in
    which the phase moves the mean, ``4|α|² e^(+2r)`` at η = 1 (127 for the
    same probe), the usual phase-sensing probe.  ``"optimal"``: the squeezed
    axis that maximizes the QFI after the loss (a bounded search over the
    axis); it coincides with ``"phase"``, because the displacement term of
    the Gaussian QFI is largest for the phase-squeezed axis and the
    covariance term does not depend on the axis.  The endpoints do not
    depend on the orientation: the coherent
    probe (``squeeze_fraction = 0``) gives ``4ηN`` and the squeezed vacuum
    (``squeeze_fraction = 1``) a rotation-invariant QFI."""
    if orientation not in ORIENTATIONS:
        raise ValueError(f"orientation must be one of {ORIENTATIONS}")
    _check_domain(eta, n_photons, squeeze_fraction)

    def qfi(axis: float) -> float:
        base = _probe(n_photons, squeeze_fraction, axis).loss([float(eta)])

        def fam(p):
            return base.apply_symplectic(phase_symplectic([p]))

        return gaussian_qfi(fam, phi)

    if orientation == "amplitude":
        return qfi(0.0)
    if orientation == "phase":
        return qfi(0.5 * np.pi)
    from scipy.optimize import minimize_scalar
    grid = np.linspace(0.0, np.pi, 13)
    vals = [qfi(a) for a in grid]
    k = int(np.argmax(vals))
    lo, hi = grid[k] - np.pi / 12, grid[k] + np.pi / 12
    res = minimize_scalar(lambda a: -qfi(a), bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    return float(max(-res.fun, max(vals)))


# ---------------------------------------------------------------------------
# the dose-normalized figure
# ---------------------------------------------------------------------------

def dose_normalized_fisher(
    task: str = "transmission",
    probe: str = "coherent",
    eta: float = 0.7,
    n_photons: float = 1.0,
    squeeze_fraction: float = 0.0,
    state: Optional[MultimodeGaussianState] = None,
    *,
    orientation: str = "amplitude",
) -> dict:
    """F_Q, photons absorbed per probe use, and the dose-normalized
    figure F_Q / absorbed — the precision bought per unit damage
    (``orientation``: the squeezed axis of the phase probe, see
    :func:`phase_qfi_lossy`)."""
    if task == "transmission":
        F = transmission_qfi(probe, eta, n_photons, state)
    elif task == "phase":
        F = phase_qfi_lossy(n_photons, squeeze_fraction, eta, orientation=orientation)
    else:
        raise ValueError("task must be 'transmission' or 'phase'")
    absorbed = (1.0 - float(eta)) * float(n_photons)
    return {
        "qfi": float(F),
        "absorbed_per_use": float(absorbed),
        "fisher_per_absorbed_photon": float(F / absorbed)
        if absorbed > 0 else float("inf"),
        "task": task,
    }


def probe_comparison(eta: float, n_photons: float) -> dict:
    """Transmission-task comparison table: coherent vs Fock vs
    squeezed vacuum, absolute and dose-normalized. The Fock advantage
    per unit damage is exactly 1/(1−η)."""
    rows = {}
    for probe in ("coherent", "fock", "squeezed_vacuum"):
        rows[probe] = dose_normalized_fisher(
            "transmission", probe, eta, n_photons)
    rows["fock_advantage_per_dose"] = (
        rows["fock"]["fisher_per_absorbed_photon"]
        / rows["coherent"]["fisher_per_absorbed_photon"])
    return rows


def optimal_probe_dose_limited(
    eta: float,
    n_photons: float,
    task: str = "phase",
    seed: int = 0,
    *,
    orientation: str = "phase",
) -> dict:
    """Optimal energy split (squeezing vs displacement) at fixed input
    photons for a lossy-sample task — a GLOBAL search over the squeeze
    fraction, for the squeezed axis ``orientation`` (see
    :func:`phase_qfi_lossy`; ``"phase"``, the default, is the optimal axis).

    Inputs outside the domain of the module docstring are refused."""
    from ..optimize import optimize_design

    if task != "phase":
        raise ValueError("optimal-probe design implemented for the "
                         "phase task")
    if orientation not in ORIENTATIONS:
        raise ValueError(f"orientation must be one of {ORIENTATIONS}")
    _check_domain(eta, n_photons)

    res = optimize_design(
        lambda p: phase_qfi_lossy(n_photons, p["f"], eta, orientation=orientation),
        bounds={"f": (0.0, 1.0)}, seed=seed, maxiter=30, popsize=8)
    f = res["best_params"]["f"]
    out = dose_normalized_fisher("phase", eta=eta,
                                 n_photons=n_photons,
                                 squeeze_fraction=f, orientation=orientation)
    return {
        "squeeze_fraction": float(f),
        "qfi": res["best_value"],
        "fisher_per_absorbed_photon":
            out["fisher_per_absorbed_photon"],
        "coherent_only_qfi": phase_qfi_lossy(n_photons, 0.0, eta),
        "all_squeezed_qfi": phase_qfi_lossy(n_photons, 1.0, eta),
        "orientation": orientation,
    }


def damage_threshold_shots(
    target_std: float,
    dose_budget: float,
    task: str = "transmission",
    probe: str = "coherent",
    eta: float = 0.7,
    n_photons: float = 1.0,
    squeeze_fraction: float = 0.0,
) -> dict:
    """Can the target precision be reached before the sample dies?

    Shots needed: ``n = ceil(1/(F σ²))``; total dose ``n·absorbed``
    against the budget. If infeasible, reports the best achievable
    precision within the budget — the damage wall as a number."""
    d = dose_normalized_fisher(task, probe, eta, n_photons,
                               squeeze_fraction)
    F, absorbed = d["qfi"], d["absorbed_per_use"]
    n_needed = int(np.ceil(1.0 / (F * float(target_std) ** 2)))
    dose_needed = n_needed * absorbed
    feasible = dose_needed <= float(dose_budget)
    n_max = int(np.floor(float(dose_budget) / absorbed)) \
        if absorbed > 0 else 10**12
    best_std = 1.0 / np.sqrt(F * max(n_max, 1))
    return {
        "feasible": bool(feasible),
        "shots_required": n_needed,
        "dose_required": float(dose_needed),
        "dose_budget": float(dose_budget),
        "best_std_within_budget": float(best_std),
        "fisher_per_absorbed_photon":
            d["fisher_per_absorbed_photon"],
    }
