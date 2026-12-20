# SPDX-License-Identifier: MIT
"""Uniform (Airy) asymptotics of the quantum orbits at the harmonic cutoff.

The stationary-phase evaluation of the Lewenstein dipole (:mod:`~ultrafastq.semiclassical.saddlepoint`) adds the short
and the long orbit of every harmonic energy.  At the cutoff the two saddles coalesce, the determinant of the action's
Hessian goes to zero and the sum diverges; above the cutoff one of the two saddles grows exponentially and must be
dropped (a Stokes switch).  The library's engines have handled the cutoff with an erf or tanh partition of the
excursion time (grid) and with an Airy tail joined to the plateau (pulses, the orbit model).  This module replaces
the pair by its uniform approximation (Figueira de Morisson Faria, Schomerus and Becker, PRA 66, 043413 (2002); the
same construction for HHG, PRA 66, 063417 (2002)): the two stationary-phase contributions are combined through the
Airy function of the uniform variable ``zeta`` (:func:`~ultrafastq.semiclassical.saddles.uniform_pair`), which
reproduces the two-orbit sum on the plateau, stays finite at the cutoff and keeps only the decaying orbit above it.

* :func:`pair_orbits` — both saddles (short and long) followed in the harmonic order from the middle of the plateau
  through the cutoff and beyond it (:func:`~ultrafastq.semiclassical.saddles.continue_roots`).
* :func:`uniform_spectrum` — the per-orbit contributions, their stationary-phase sum and the uniform sum, with the
  line amplitudes ``(q omega)^2 (omega/pi) b`` on the scale of
  :func:`~ultrafastq.semiclassical.sfa.periodic_sfa_amplitudes` (the grid reference).
* :func:`complex_cutoff` — the coalescence itself: the complex harmonic energy at which the two saddles merge
  (Pisanty, Ciappina and Lewenstein, J. Phys. Photonics 2, 034013 (2020)); its real part is the quantum cutoff
  (``I_p F(I_p/U_p) + 3.17 U_p`` with ``F(0) = 1.32``, Lewenstein et al., PRA 49, 2117 (1994)) and its imaginary part
  sets how far the coalescence lies from the real axis.
* :func:`uniform_vs_grid` — the consistency cell uniform-sfa-cutoff: the uniform lines against the grid lines of the same periodic
  model through the cutoff, with the stationary-phase pair on the same measure.

Conventions are those of :mod:`~ultrafastq.semiclassical.saddlepoint`: ``E(t) = E0 cos(omega t)``,
``A(t) = -(E0/omega) sin(omega t)``, phase ``Omega t - S`` and Lewenstein's Gaussian bound state.  The recombination
matrix element is continued analytically, ``d*(v) -> conj(d(conj v))``, so that each contribution is an analytic
function of the harmonic energy (the uniform mapping needs that).  The stationary phase needs ``U_p/omega >> 1``.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.optimize import root

from .saddlepoint import GaussianBound, _action, _saddle_residual, action_hessian, classical_return_map, quantum_orbits
from .saddles import continue_roots, hessian_root, uniform_pair


class UnitDipole:
    """A bound state without a matrix element (``d(p) = 1``): the orbit pair's own shape, without the falloff of the
    recombination dipole (Lewenstein's Gaussian state falls by about 0.5 dB per order near the cutoff of hydrogen at
    800 nm).  Used where the shape of the cutoff is compared with models that carry no matrix element (the orbit model
    of :mod:`~ultrafastq.semiclassical.clamp_theory`)."""

    name = "unit"

    def __init__(self, Ip: float):
        self.Ip = float(Ip)

    def dipole(self, p):
        return np.ones_like(np.asarray(p, dtype=complex))

__all__ = ["pair_orbits", "uniform_spectrum", "complex_cutoff", "uniform_vs_grid", "orbit_terms", "UnitDipole"]

AU_INTENSITY = 3.50944758e16


def _residual(x, q, E0, omega, Ip):
    return _saddle_residual(x, E0, omega, Ip, q * omega)


def _momentum(tp, t, E0, omega):
    return -(E0 / omega**2) * (np.cos(omega * t) - np.cos(omega * tp)) / (t - tp)


def _fine_path(orders: np.ndarray, seed: float, max_step: float) -> tuple[np.ndarray, np.ndarray, int]:
    """A sorted path of orders with steps of at most ``max_step`` that contains every requested order and the seed;
    returns the path, the index of each requested order in it and the index of the seed."""
    lo, hi = min(float(orders.min()), seed), max(float(orders.max()), seed)
    n = max(2, int(np.ceil((hi - lo) / max_step)) + 1)
    path = np.unique(np.concatenate([np.linspace(lo, hi, n), orders, [seed]]))
    return path, np.searchsorted(path, orders), int(np.searchsorted(path, seed))


def pair_orbits(E0: float, omega: float, Ip: float, orders: Sequence[float], *, seed_up: Sequence[float] = (2.2, 2.6, 1.8, 2.9),
                max_step: float = 0.05, rmap: Optional[dict] = None) -> dict:
    """The short and the long saddle followed in the harmonic order from a seed in the middle of the plateau (classical
    guesses) downwards and upwards, through the cutoff and beyond it, where both continue as complex orbits. The
    continuation runs on a path of steps of at most ``max_step`` orders that contains ``orders``. ``rmap`` is a
    precomputed :func:`~ultrafastq.semiclassical.saddlepoint.classical_return_map` (it depends on nothing; passing it
    saves its 0.1-0.3 s per call).

    Returns ``"path"`` (the orders of the continuation), ``"index"`` (the position of each requested order in it),
    ``"seed_order"`` and, for ``"short"`` and ``"long"``, the complex ``t_ion``, ``t_rec`` and ``p`` on the path (NaN
    where the continuation stopped) with ``"ok"`` flags."""
    q = np.asarray(orders, dtype=float)
    Up = E0**2 / (4 * omega**2)
    rmap = classical_return_map() if rmap is None else rmap
    seeds = None
    for k_up in seed_up:
        q0 = (Ip + k_up * Up) / omega
        orbs = {o["label"]: o for o in quantum_orbits(E0, omega, Ip, q0, rmap) if o["converged"]}
        if "short" in orbs and "long" in orbs:
            seeds, seed_q = orbs, q0
            break
    if seeds is None:
        raise RuntimeError("no short-long pair converged at the seed orders of the plateau")
    path, index, i0 = _fine_path(q, seed_q, max_step)
    out = {"orders": q, "path": path, "index": index, "seed_order": float(seed_q)}
    for lab in ("short", "long"):
        o = seeds[lab]
        x0 = np.array([o["t_ion"].real, o["t_ion"].imag, o["t_rec"].real, o["t_rec"].imag])
        res = {k: np.full(path.size, np.nan + 0j) for k in ("t_ion", "t_rec", "p")}
        ok = np.zeros(path.size, bool)
        for sl in (slice(i0, None), slice(i0, None, -1) if i0 > 0 else slice(0, 0)):
            sub = np.arange(path.size)[sl]
            if sub.size == 0:
                continue
            xs, oks = continue_roots(_residual, x0, path[sub], args=(E0, omega, Ip))
            for m, xv, good in zip(sub, xs, oks):
                if good:
                    tp, t = xv[0] + 1j * xv[1], xv[2] + 1j * xv[3]
                    res["t_ion"][m], res["t_rec"][m], res["p"][m] = tp, t, _momentum(tp, t, E0, omega)
                    ok[m] = True
        out[lab] = dict(res, ok=ok)
    return out


def orbit_terms(t_ion: complex, t_rec: complex, E0: float, omega: float, bound, order: float, *, eps: float = 1e-3,
                root_prev: Optional[complex] = None) -> dict:
    """The stationary-phase contribution ``g e^{i phi}`` of one saddle at harmonic ``order`` (no restriction on the
    branch of the birth time): prefactor ``g``, phase ``phi = Omega t - S``, the Hessian root ``sqrt(det(i S''))``
    (the principal roots of the eigenvalues of ``i S''`` without ``root_prev``, continued from ``root_prev`` with
    it) and the action.  The formula is that of
    :func:`~ultrafastq.semiclassical.saddlepoint.orbit_amplitude` with the recombination element continued
    analytically."""
    tp, t = complex(t_ion), complex(t_rec)
    p = _momentum(tp, t, E0, omega)
    Ip = bound.Ip
    Omega = order * omega
    tau = t - tp
    S = _action(p, t, tp, E0, omega, Ip)
    phi = Omega * t - S
    H = action_hessian({"t_ion": tp, "t_rec": t, "p": p}, E0, omega, Ip)
    r = hessian_root(-H, root_prev)                        # the Hessian of the phase Omega t - S is -S''
    v, vp = p - (E0 / omega) * np.sin(omega * t), p - (E0 / omega) * np.sin(omega * tp)
    d_rec = np.conj(bound.dipole(np.conj(v)))
    d_ion = bound.dipole(vp)
    g = 1j * (2 * np.pi / (eps + 1j * tau)) ** 1.5 * (2 * np.pi) / r * d_rec * E0 * np.cos(omega * tp) * d_ion
    return {"g": complex(g), "phi": complex(phi), "root": r, "action": complex(S), "hessian": H}


def uniform_spectrum(E0: float, omega: float, bound, orders: Sequence[float], *, eps: float = 1e-3,
                     max_step: float = 0.05) -> dict:
    """The short and long contributions, their stationary-phase sum and the uniform (Airy) sum at the harmonic
    ``orders`` of the monochromatic driver (``bound``: a bound-state model with ``Ip`` and ``dipole``, or an
    ionization potential for Lewenstein's Gaussian state).

    Returns
    -------
    dict
        ``"orders"``; complex amplitudes ``"short"``, ``"long"``, ``"spa"`` (their sum) and ``"uniform"`` of the
        dipole of one half-cycle family (the scale of ``saddlepoint.orbit_amplitude``); the line amplitudes
        ``"lines_uniform"`` and ``"lines_spa"`` = ``(q omega)^2 (omega/pi)`` times them (the scale of the grid's
        ``periodic_sfa_amplitudes``); ``"zeta"`` (the uniform variable), ``"match"`` (relative difference of the
        uniform and the stationary-phase sums where the branches were fixed), ``"classical_cutoff_order"`` and
        ``"ok"``.
    """
    if not hasattr(bound, "dipole"):
        bound = GaussianBound(float(bound))
    q = np.asarray(orders, dtype=float)
    pair = pair_orbits(E0, omega, bound.Ip, q, max_step=max_step)
    path, index = pair["path"], pair["index"]
    i0 = int(np.searchsorted(path, pair["seed_order"]))
    terms = {lab: [None] * path.size for lab in ("short", "long")}
    for lab in ("short", "long"):
        P = pair[lab]
        for sweep in (range(i0, path.size), range(i0 - 1, -1, -1)):           # outwards from the seed, branches continued
            prev = terms[lab][i0]["root"] if (sweep.start == i0 - 1 and terms[lab][i0] is not None) else None
            for m in sweep:
                if not P["ok"][m]:
                    break
                terms[lab][m] = orbit_terms(P["t_ion"][m], P["t_rec"][m], E0, omega, bound, float(path[m]), eps=eps, root_prev=prev)
                prev = terms[lab][m]["root"]
    fine = {k: np.full(path.size, np.nan + 0j) for k in ("short", "long", "spa", "uniform", "zeta")}
    okf = np.zeros(path.size, bool)
    state = None
    for m in range(path.size):                             # from the lowest order (largest |zeta|) upwards, on the fine path
        ts, tl = terms["short"][m], terms["long"][m]
        if ts is None or tl is None:
            if state is not None:
                break                                      # a gap would break the continuity of the branches
            continue
        cs, cl = ts["g"] * np.exp(1j * ts["phi"]), tl["g"] * np.exp(1j * tl["phi"])
        val, state = uniform_pair(ts["g"], tl["g"], ts["phi"], tl["phi"], state)
        fine["short"][m], fine["long"][m], fine["spa"][m], fine["uniform"][m] = cs, cl, cs + cl, val
        fine["zeta"][m] = state["zeta"]
        okf[m] = True
    out = {k: v[index] for k, v in fine.items()}
    scale = (q * omega) ** 2 * (omega / np.pi)
    out.update({"orders": q, "lines_uniform": scale * out["uniform"], "lines_spa": scale * out["spa"], "ok": okf[index],
                "match": None if state is None else state["match"],
                "classical_cutoff_order": float((bound.Ip + 3.1731 * E0**2 / (4 * omega**2)) / omega),
                "seed_order": float(pair["seed_order"])})
    return out


def _cutoff_residual(x, E0, omega, Ip):
    tp, t, Om = x[0] + 1j * x[1], x[2] + 1j * x[3], x[4] + 1j * x[5]
    f = _saddle_residual(x[:4], E0, omega, Ip, Om)
    p = _momentum(tp, t, E0, omega)
    H = action_hessian({"t_ion": tp, "t_rec": t, "p": p}, E0, omega, Ip)
    det = (H[0, 0] * H[1, 1] - H[0, 1] ** 2) / (E0**2 + 1e-300)
    return [f[0], f[1], f[2], f[3], det.real, det.imag]


def complex_cutoff(E0: float, omega: float, Ip: float, *, rmap: Optional[dict] = None) -> dict:
    """The complex harmonic energy at which the short and the long saddle coalesce (the determinant of the Hessian of
    the action vanishes on the saddle): ``Omega_c`` with the coalesced birth and recombination times. Its real part is
    the quantum cutoff and ``F = (Re Omega_c - 3.1731 U_p)/I_p`` is Lewenstein's ``F(I_p/U_p)``; its imaginary part
    measures the distance of the caustic from the real axis (the width of the cutoff region). ``rmap`` is a precomputed
    :func:`~ultrafastq.semiclassical.saddlepoint.classical_return_map`."""
    Up = E0**2 / (4 * omega**2)
    rc = classical_return_map() if rmap is None else rmap
    k = int(np.nanargmax(rc["kinetic_over_up"]))
    pb, pr = float(rc["phase_ionization"][k]), float(rc["phase_return"][k])
    kappa = np.sqrt(2 * Ip)
    x0 = [pb / omega, kappa / (E0 * np.cos(pb)) * 0.5, pr / omega, 0.0, Ip + 3.1731 * Up + 0.32 * Ip, 0.1 * omega]
    sol = root(_cutoff_residual, x0, args=(E0, omega, Ip), method="hybr", tol=1e-13)
    tp, t, Om = sol.x[0] + 1j * sol.x[1], sol.x[2] + 1j * sol.x[3], sol.x[4] + 1j * sol.x[5]
    good = bool(sol.success and np.max(np.abs(sol.fun)) < 1e-8)
    return {"Omega_c": complex(Om), "order_c": complex(Om / omega), "t_ion": complex(tp), "t_rec": complex(t),
            "F": float((Om.real - 3.1731 * Up) / Ip), "Ip_over_Up": float(Ip / Up), "Up": float(Up), "converged": good,
            "residual": float(np.max(np.abs(sol.fun)))}


def uniform_vs_grid(E0: float, omega: float, Ip: float, orders: Optional[Sequence[float]] = None, *, low_up: float = 1.8,
                    floor_db: float = 30.0, pts_per_cycle: int = 512, n_tau: int = 3000) -> dict:
    """Consistency cell uniform-sfa-cutoff: the uniform lines against the grid lines of the same periodic Lewenstein model (Gaussian
    bound state; the first returns of both orbits, selected by the error-function partition of
    :func:`~ultrafastq.semiclassical.sfa.orbit_partition`), with the stationary-phase pair on the same measure.

    The measure is the complex deviation of each odd line from the grid line, ``|c - c_grid|``, over the local rms
    amplitude of the grid (five orders), on the orders from return energy ``low_up`` U_p (below about 1.6 U_p the
    window's second returns enter the grid) to where the grid falls ``floor_db`` below its plateau median beyond the
    cutoff.  It is robust against the deep two-orbit interference minima, where a dB measure is not.  Reported:
    the rms and the largest deviation of the uniform sum and of the stationary-phase pair, on the whole window and on
    its cutoff part (from the classical cutoff minus four orders), and the line intensities in dB."""
    from .sfa import orbit_partition, periodic_sfa_amplitudes

    Up = E0**2 / (4 * omega**2)
    qc = (Ip + 3.1731 * Up) / omega
    if orders is None:
        lo = 2 * int(np.floor(((Ip + 1.2 * Up) / omega - 1) / 2)) + 1
        orders = np.arange(lo, int(np.ceil(qc)) + 16, 2)
    q = np.asarray(orders, dtype=float)
    part = orbit_partition(omega, Ip=Ip, E0=E0)
    grid = periodic_sfa_amplitudes(E0, omega, Ip, q, excursion_weight=part["total"], tau_max=part["tau_max"],
                                   matrix_element="gaussian", pts_per_cycle=int(pts_per_cycle), n_tau=int(n_tau))
    u = uniform_spectrum(E0, omega, GaussianBound(Ip), q)
    db = lambda c: 10 * np.log10(np.abs(c) ** 2 + 1e-300)          # noqa: E731
    g_db = db(grid)
    plateau = (q > (Ip + low_up * Up) / omega) & (q < qc - 4)
    ref = float(np.median(g_db[plateau])) if plateau.any() else float(np.max(g_db))
    loc = np.sqrt(np.convolve(np.abs(grid) ** 2, np.ones(5) / 5.0, mode="same"))
    use = u["ok"] & (q >= (Ip + low_up * Up) / omega) & (g_db > ref - floor_db)
    beyond = np.where((q > qc) & (g_db <= ref - floor_db))[0]
    if beyond.size:
        use &= q < q[beyond[0]]
    cut = use & (q >= qc - 4)

    def stats(c, mask):
        d = (np.abs(c - grid) / loc)[mask]
        return {"rms": float(np.sqrt(np.mean(d**2))) if d.size else float("nan"),
                "max": float(np.max(d)) if d.size else float("nan"), "n": int(d.size)}

    return {"E0": float(E0), "omega": float(omega), "Ip": float(Ip), "Up_over_omega": float(Up / omega),
            "orders": q.tolist(), "used": [bool(x) for x in use], "grid_db": g_db.tolist(),
            "uniform_db": db(u["lines_uniform"]).tolist(), "spa_db": db(u["lines_spa"]).tolist(),
            "plateau_reference_db": ref, "classical_cutoff_order": float(qc), "match": u["match"],
            "uniform": {"window": stats(u["lines_uniform"], use), "cutoff": stats(u["lines_uniform"], cut)},
            "spa": {"window": stats(u["lines_spa"], use), "cutoff": stats(u["lines_spa"], cut)}}
