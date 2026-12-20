# SPDX-License-Identifier: MIT
"""Weak fields perturbing high-harmonic generation: line amplitudes order by order in the weak fields, and the
perturbative quantum-orbit picture.

A strong driver ``E(t) = E₀ cos ωt`` (``A(t) = −(E₀/ω) sin ωt``, the convention of
:mod:`~ultrafastq.semiclassical.saddlepoint`) and weak fields ``E_j(t) = Re[ε_j e^{−iω_j t}]`` (vector potentials
``A_j = Re[𝒜_j e^{−iω_j t}]``, ``𝒜_j = −iε_j/ω_j``).  The radiated spectrum is a set of lines at ``Ω = nω + Θ_μ``,
``Θ_μ = Σ_j (a_j − b_j) ω_j``, one for each multi-index μ (``a_j`` weak photons of field j absorbed, ``b_j`` emitted)
and integer n with ``n + |μ|`` odd (inversion symmetry: odd harmonics at zeroth order, sidebands ``2N ± ω_j/ω`` at
first order, ``2N + 1 ± ω_j/ω ± ω_l/ω`` at second order), with complex amplitude ``c_{μ,n} 𝒜^μ``,
``𝒜^μ = Π_j 𝒜_j^{a_j} 𝒜_j*^{b_j}``.  Two weak fields whose frequencies add up to the driver's (signal and idler of
two-mode squeezed vacuum, ``ω_s + ω_i = ω``) open the even harmonics through two pathways, from ``2N − 1`` absorbing
the pair and from ``2N + 1`` emitting it, whose interference oscillates at ``2(ω_s + ω_i)`` with the delay of the
weak fields.

Grid expansion, the reference model.  The periodic Lewenstein dipole is expanded in ``(𝒜_j, 𝒜_j*)`` on its
(t, τ) grid, without stationary-phase approximations, through the first- and second-order changes of the action,
the weak field in the ionizing field and the momentum shifts in the dipole matrix elements:

* :func:`periodic_response` — the periodic coefficient functions ``G_μ(t)`` of every multi-index to a given order;
* :func:`response_lines` — the lines and their coefficients ``c_{μ,n}`` in a band of orders;
* :func:`line_amplitudes` — complex line amplitudes for ensembles of weak-field shots and delays;
* :func:`binned_intensities` — a spectrometer: the lines of a bin interfere through the overlap of their line shapes;
* :func:`periodic_sfa_lines` — the direct periodic SFA with the weak fields in the driver (commensurate frequencies),
  which checks the expansion: for the short orbits of Kr at 800 nm and 10¹⁴ W/cm², ``ω_s = 0.6ω``, ``ω_i = 0.4ω``,
  ``|ε| = 10⁻⁴`` a.u., the expansion to second order reproduces the first-order lines to 0.3–1.5 % and the even
  lines to 0.3–0.5 % (both scaling as ``|ε|²``: the next order), and to third order the first-order lines to
  2 × 10⁻⁴; the change of the action alone (the eikonal, perturbative-orbit approximation) misses them by 7–24 % and
  8–20 %, most of it the momentum shifts in the matrix elements;
* :func:`line_catalogue` — the line positions alone.

Quantum-orbit (stationary-phase) picture.  The weak fields change the action of the orbit ``(t', t, p)`` of every
harmonic energy, to first order and with the saddle points held fixed, by ``δS = ½ Σ_j [𝒜_j I_j⁻ + 𝒜_j* I_j⁺]``,
``I_j^∓ = ∫_{t'}^{t} [p + A(s)] e^{∓iω_j s} ds`` along the complex orbit (the perturbative approach of Dudovich et
al., Nat. Phys. 2, 781 (2006)): the tunnelling segment gives δS an imaginary part (a change of the ionization
amplitude), the excursion its real part (a change of the phase).  The orbit of half cycle k is that of half cycle 0
shifted by kT/2 with the velocity reversed, so the train radiates
``E(Ω) = b(Ω) Σ_k w_k (−1)^k e^{iΩkT/2} exp(σ_k(Ω))``, ``σ_k = −iδS_k``:

* :func:`response_integrals`, :func:`track_orbits`, :func:`orbit_response` — the orbits and their integrals;
* :func:`train_amplitudes` — pulsed trains and delays; :func:`periodic_train_lines` — the flat train, normalized as
  the grid lines; :func:`sideband_ratio` — the closed first-order sideband ratio.

The stationary phase needs ``U_p/ω ≫ 1``.  Against the action-only grid expansion (the same physics without the
stationary phase), for the short orbits of Kr at 10¹⁴ W/cm² and 1600 nm (``U_p/ω ≈ 31``) the flat-train lines
reproduce the odd harmonics to 5 % in amplitude and 0.01 rad in phase and the first-order sidebands to 13–19 % and
0.07 rad; at 800 nm (``U_p/ω ≈ 3.9``) the odd harmonics still agree to 4 % below H19, but the sidebands are off by
factors of 0.6 to 3.6 and up to 1 rad (benchmarks record ``shonfeld2026``): the grid expansion is the model there.

The short orbits are selected on the grid by the error-function partition of the excursion time of
:func:`~ultrafastq.semiclassical.sfa.orbit_partition` with ``Ip`` and ``E0`` given, whose width keeps the window's
edge below the tunnelling factor; the fixed-width tanh partition is clean at 1600 nm but at 800 nm and 10¹⁴ W/cm² its edge
outweighs the orbits (the grid's emission times then miss the orbits' recombination times by up to 800 as).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.optimize import root

from .saddlepoint import GaussianBound, _saddle_residual, classical_return_map, orbit_amplitude, quantum_orbits

__all__ = ["binned_intensities", "line_amplitudes", "line_catalogue", "orbit_response", "periodic_response",
           "periodic_sfa_lines", "periodic_train_lines", "response_integrals", "response_lines", "sideband_ratio",
           "track_orbits", "train_amplitudes"]

AU_FS = 0.02418884326585747                     # femtoseconds per atomic unit of time
AU_EV = 27.211386245988                          # electronvolts per atomic unit of energy


def response_integrals(t_ion: complex, t_rec: complex, p: complex, E0: float, omega: float,
                       weak_omegas: Sequence[float], nodes: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """``I_j^∓ = ∫_{t'}^{t} [p + A(s)] e^{∓iω_j s} ds`` along the straight complex path from the birth time ``t'`` to
    the recombination time ``t`` (``A(s) = −(E₀/ω) sin ωs``).  Returns ``(I⁻, I⁺)`` as arrays over ``weak_omegas``."""
    x, w = np.polynomial.legendre.leggauss(int(nodes))
    u, wu = 0.5 * (x + 1.0), 0.5 * w
    ds = complex(t_rec) - complex(t_ion)
    s = complex(t_ion) + u * ds
    v = complex(p) - (E0 / omega) * np.sin(omega * s)
    wo = np.asarray(weak_omegas, dtype=float)[:, None]
    i_minus = (wu * v * np.exp(-1j * wo * s)).sum(axis=1) * ds
    i_plus = (wu * v * np.exp(1j * wo * s)).sum(axis=1) * ds
    return i_minus, i_plus


def _solve_orbit(x0, E0: float, omega: float, Ip: float, order: float):
    sol = root(_saddle_residual, x0, args=(E0, omega, Ip, order * omega), method="hybr", tol=1e-12)
    ok = bool(sol.success and np.max(np.abs(sol.fun)) < 1e-8 and sol.x[1] > 0)
    return sol.x, ok


def track_orbits(E0: float, omega: float, Ip: float, orders: Sequence[float], branch: str = "short") -> list:
    """The ``branch`` orbit (``"short"`` or ``"long"``) at each of ``orders``, followed continuously in the harmonic
    order from a seed in the middle of the plateau (classical guesses of :func:`quantum_orbits`), so that every order
    of the plateau and its edges converges on the same branch.  Each entry is ``None`` or a dict with ``t_ion``,
    ``t_rec``, ``p``, ``label``, ``converged`` (the format of :func:`quantum_orbits`)."""
    q = np.asarray(orders, dtype=float)
    Up = E0**2 / (4 * omega**2)
    rmap = classical_return_map()
    seeds: list = []
    for k_up in (2.2, 2.6, 1.8, 2.9, 1.4, 1.0):                       # return energies inside the plateau (units of Up)
        seed_q = (Ip + k_up * Up) / omega
        seeds = [o for o in quantum_orbits(E0, omega, Ip, seed_q, rmap=rmap)
                 if o["label"] == branch and o["converged"] and np.imag(o["t_ion"]) > 0]
        if seeds:
            break
    if not seeds:
        raise RuntimeError(f"no {branch} orbit converged at the seed orders of the plateau")
    x_seed = np.array([seeds[0]["t_ion"].real, seeds[0]["t_ion"].imag, seeds[0]["t_rec"].real, seeds[0]["t_rec"].imag])
    out: list = [None] * q.size

    def march(targets):
        x, q_prev = x_seed.copy(), seed_q
        for n in targets:
            qq = float(q[n])
            steps = max(1, int(np.ceil(abs(qq - q_prev) / 0.05)))           # continuation steps of 0.05 orders
            ok = True
            for s in range(1, steps + 1):
                x_new, ok = _solve_orbit(x, E0, omega, Ip, q_prev + (qq - q_prev) * s / steps)
                if not ok:
                    break
                x = x_new
            if not ok:
                return
            q_prev = qq
            tp, t = x[0] + 1j * x[1], x[2] + 1j * x[3]
            p = -(E0 / omega**2) * (np.cos(omega * t) - np.cos(omega * tp)) / (t - tp)
            out[n] = {"t_ion": tp, "t_rec": t, "p": p, "travel_time": float((t - tp).real), "label": branch,
                      "converged": True}

    order = np.argsort(q)
    up = [n for n in order if q[n] >= seed_q]
    down = [n for n in order[::-1] if q[n] < seed_q]
    march(up)
    march(down)
    return out


def orbit_response(E0: float, omega: float, bound, orders: Sequence[float], weak_omegas: Sequence[float],
                   branch: str = "short", nodes: int = 48) -> dict:
    """The quantum orbits of ``branch`` (``"short"`` or ``"long"``) at the harmonic ``orders`` of the driver
    ``(E₀, ω)`` and the response integrals of the weak frequencies ``weak_omegas`` (a.u.).

    ``bound`` is a bound-state model of :mod:`~ultrafastq.semiclassical.saddlepoint` (``GaussianBound`` by default
    through :func:`~ultrafastq.semiclassical.saddlepoint.noble_gas`) or an ionization potential (a.u.).  The orbits are
    followed continuously in the order (:func:`track_orbits`); orders where the continuation fails get ``NaN``.

    Returns
    -------
    dict
        ``"orders"``, ``"b"`` (complex orbit amplitudes), ``"t_ion"``, ``"t_rec"``, ``"p"``, ``"I_minus"`` and
        ``"I_plus"`` (shape ``(n_weak, n_orders)``), ``"weak_omegas"``, ``"E0"``, ``"omega"``, ``"Ip"``,
        ``"converged"`` (bool per order), ``"branch"``.
    """
    if not hasattr(bound, "dipole"):
        bound = GaussianBound(float(bound))
    q = np.asarray(orders, dtype=float)
    wo = np.asarray(weak_omegas, dtype=float)
    nq, nw = q.size, wo.size
    b = np.full(nq, np.nan + 0j)
    t_ion = np.full(nq, np.nan + 0j)
    t_rec = np.full(nq, np.nan + 0j)
    pp = np.full(nq, np.nan + 0j)
    i_m = np.full((nw, nq), np.nan + 0j)
    i_p = np.full((nw, nq), np.nan + 0j)
    conv = np.zeros(nq, bool)
    for n, o in enumerate(track_orbits(E0, omega, bound.Ip, q, branch)):
        if o is None:
            continue
        b[n] = orbit_amplitude(o, E0, omega, bound, float(q[n]))["amplitude"]
        t_ion[n], t_rec[n], pp[n] = o["t_ion"], o["t_rec"], o["p"]
        i_m[:, n], i_p[:, n] = response_integrals(o["t_ion"], o["t_rec"], o["p"], E0, omega, wo, nodes)
        conv[n] = True
    return {"orders": q, "b": b, "t_ion": t_ion, "t_rec": t_rec, "p": pp, "I_minus": i_m, "I_plus": i_p,
            "weak_omegas": wo, "E0": float(E0), "omega": float(omega), "Ip": float(bound.Ip), "converged": conv,
            "branch": branch}


def _gauss(t: np.ndarray, fwhm: Optional[float]) -> np.ndarray:
    if fwhm is None or not np.isfinite(fwhm):
        return np.ones_like(t)
    return np.exp(-2.0 * np.log(2.0) * (t / float(fwhm)) ** 2)        # amplitude of a pulse of intensity FWHM fwhm


def train_amplitudes(resp: dict, fields: np.ndarray, *, delays: Sequence[float] = (0.0,), train_fwhm: float = 400.0,
                     weak_fwhm: Optional[float] = None, n_bursts: Optional[int] = None, chunk: int = 256) -> np.ndarray:
    """Complex amplitudes of the perturbed train at the orders of ``resp`` for an ensemble of weak-field shots.

    Parameters
    ----------
    resp : dict
        :func:`orbit_response` of the driver and the weak frequencies.
    fields : array, complex
        Complex field amplitudes ``ε_j`` (a.u.) of the weak fields, shape ``(n_shots, n_weak)`` (or ``(n_weak,)``).
    delays : sequence of float
        Delays τ (a.u.) of the weak fields relative to the train's centre.
    train_fwhm : float
        Intensity FWHM (a.u.) of the burst weights ``w_k`` (the duration of the attosecond train).
    weak_fwhm : float, optional
        Intensity FWHM (a.u.) of the weak fields' envelope ``g_j``; ``None`` for continuous fields.
    n_bursts : int, optional
        Bursts on each side of the centre (default: to 2.5 FWHM of the train).

    Returns
    -------
    array, complex
        Shape ``(n_shots, n_delays, n_orders)``; ``NaN`` where the orbit does not exist.
    """
    eps = np.atleast_2d(np.asarray(fields, dtype=complex))
    wo = resp["weak_omegas"]
    if eps.shape[1] != wo.size:
        raise ValueError("fields must have one column per weak frequency of the response")
    om = resp["omega"]
    T2 = np.pi / om
    K = int(n_bursts) if n_bursts is not None else int(np.ceil(2.5 * train_fwhm / T2))
    k = np.arange(-K, K + 1)
    tk = k * T2
    sgn = (-1.0) ** k
    w = _gauss(tk, train_fwhm)
    q = resp["orders"]
    comb = (w * sgn)[:, None] * np.exp(1j * q[None, :] * om * tk[:, None])            # (n_k, n_q)
    vec = -1j * eps / wo[None, :]                                                      # vector potential amplitudes
    i_m, i_p = resp["I_minus"], resp["I_plus"]                                         # (n_weak, n_q)
    out = np.empty((eps.shape[0], len(delays), q.size), complex)
    for d, tau in enumerate(delays):
        g = _gauss(tk - tau, weak_fwhm)                                                # (n_k,)
        ph_m = (sgn * g)[None, :] * np.exp(-1j * wo[:, None] * tk[None, :])             # (n_weak, n_k)
        ph_p = (sgn * g)[None, :] * np.exp(1j * wo[:, None] * tk[None, :])
        dl = np.exp(1j * wo * tau)                                                     # (n_weak,)
        for a in range(0, eps.shape[0], int(chunk)):
            A = vec[a:a + chunk] * dl[None, :]                                         # (n_s, n_weak)
            # sigma[s, k, q] = -(i/2) sum_j [A_j ph_m[j,k] I-[j,q] + conj(A_j) ph_p[j,k] I+[j,q]]
            sig = np.einsum("sj,jk,jq->skq", A, ph_m, i_m) + np.einsum("sj,jk,jq->skq", np.conj(A), ph_p, i_p)
            sig *= -0.5j
            out[a:a + chunk, d, :] = resp["b"][None, :] * np.einsum("kq,skq->sq", comb, np.exp(sig))
    return out


def _components(E0: float, omega: float, weak_fields: Sequence[tuple]) -> list:
    """The vector potential as a sum of complex exponentials ``A(s) = Σ_n a_n e^{−iν_n s}`` (both signs of every
    frequency): the driver ``−(E₀/ω) sin ωs`` and the weak fields ``Re[𝒜_j e^{−iω_j s}]``, ``𝒜_j = −iε_j/ω_j``."""
    comps = [(1j * E0 / (2 * omega), -omega), (-1j * E0 / (2 * omega), omega)]    # −(E₀/ω) sin ωs
    for eps, wj in weak_fields:
        a = -1j * complex(eps) / float(wj)
        comps += [(0.5 * a, float(wj)), (0.5 * np.conj(a), -float(wj))]
    return comps


def periodic_sfa_lines(E0: float, omega: float, Ip: float, weak_fields: Sequence[tuple], period_cycles: int,
                       orders: Sequence[float], *, excursion_weight=None, tau_max: Optional[float] = None,
                       pts_per_cycle: int = 256, n_tau: int = 1600, eps: float = 1e-3,
                       matrix_element: str = "gaussian") -> np.ndarray:
    """The Lewenstein dipole of the periodic steady state of a driver ``E₀ cos ωt`` with continuous weak fields
    ``weak_fields = [(ε_j, ω_j), …]`` whose frequencies are multiples of ``ω/period_cycles`` (the field repeats after
    ``period_cycles`` driver cycles): its Fourier coefficients ``(qω)² d_q`` at the (fractional) ``orders``.  The
    vector potential, its integral and the integral of its square are summed in closed form from the field's
    exponentials, so the action is exact; the excursion time is weighted by ``excursion_weight`` (see
    :func:`~ultrafastq.semiclassical.sfa.orbit_partition`) up to ``tau_max`` (default one driver period).  This is the
    grid reference of the perturbed quantum orbits: no pulse, ramp, window or leakage."""
    from .sfa import _dip

    w = float(omega)
    T = 2 * np.pi / w
    L = int(period_cycles)
    for _eps, wj in weak_fields:
        if abs(wj * L / w - round(wj * L / w)) > 1e-9:
            raise ValueError("every weak frequency must be a multiple of omega/period_cycles")
    tau_max = T if tau_max is None else float(tau_max)
    n_t = L * int(pts_per_cycle)
    t = np.arange(n_t) * (L * T) / n_t
    tau = (np.arange(1, int(n_tau) + 1) / int(n_tau)) * tau_max
    dtau = tau[1] - tau[0]
    comps = _components(E0, w, weak_fields)

    def A(s):
        return sum((a * np.exp(-1j * nu * s) for a, nu in comps), np.zeros_like(s, dtype=complex)).real

    def E(s):
        return sum((1j * nu * a * np.exp(-1j * nu * s) for a, nu in comps), np.zeros_like(s, dtype=complex)).real

    def alpha(s):                                                       # ∫A ds (no mean: A has no constant part)
        return sum((a * np.exp(-1j * nu * s) / (-1j * nu) for a, nu in comps), np.zeros_like(s, dtype=complex)).real

    def beta(s):                                                        # ∫A² ds, the constant part integrated as c·s
        out = np.zeros_like(s, dtype=complex)
        for a, nu in comps:
            for b_, mu in comps:
                f = nu + mu
                out += a * b_ * (s if abs(f) < 1e-12 else np.exp(-1j * f * s) / (-1j * f))
        return out.real

    weight = np.ones_like(tau) if excursion_weight is None else np.asarray(excursion_weight(tau), float)
    x = np.zeros(n_t, complex)
    for a0 in range(0, n_t, 64):                                        # blocks of times keep the memory small
        tt = t[a0:a0 + 64][:, None]
        tp = tt - tau[None, :]
        d_alpha = alpha(tt) - alpha(tp)
        ps = -d_alpha / tau[None, :]
        S = 0.5 * ps**2 * tau[None, :] + ps * d_alpha + 0.5 * (beta(tt) - beta(tp)) + Ip * tau[None, :]
        integ = ((np.pi / (eps + 0.5j * tau[None, :])) ** 1.5 * np.conj(_dip(ps + A(tt), Ip, matrix_element))
                 * E(tp) * _dip(ps + A(tp), Ip, matrix_element) * np.exp(-1j * S))
        x[a0:a0 + 64] = 1j * np.sum(integ * weight[None, :], axis=1) * dtau
    d = 2 * np.real(x)
    return np.array([(q * w) ** 2 * np.mean(d * np.exp(1j * q * w * t)) for q in orders])


def periodic_train_lines(resp: dict, fields: Sequence[complex], period_cycles: int) -> np.ndarray:
    """The perturbed train in the same periodic steady state as :func:`periodic_sfa_lines`: continuous weak fields
    ``fields`` (one complex amplitude per weak frequency of ``resp``, frequencies multiples of ``ω/period_cycles``) and
    an infinite flat train.  The line amplitudes are the bursts of one period summed,
    ``b(Ω) (1/2L) Σ_{k<2L} (−1)^k e^{iΩkT/2} exp(σ_k(Ω))``, times ``Ω² (2/T)``: a burst's amplitude ``b`` is the
    Fourier transform of its dipole, the grid lines are the Fourier coefficients of the dipole acceleration over a
    period, so the two are on one scale."""
    L = int(period_cycles)
    eps = np.asarray(fields, complex)
    wo, om = resp["weak_omegas"], resp["omega"]
    k = np.arange(2 * L)
    tk = k * np.pi / om
    sgn = (-1.0) ** k
    vec = -1j * eps / wo
    q = resp["orders"]
    sig = -0.5j * (np.einsum("j,jk,jq->kq", vec, sgn[None, :] * np.exp(-1j * wo[:, None] * tk[None, :]), resp["I_minus"])
                   + np.einsum("j,jk,jq->kq", np.conj(vec), sgn[None, :] * np.exp(1j * wo[:, None] * tk[None, :]), resp["I_plus"]))
    comb = sgn[:, None] * np.exp(1j * q[None, :] * om * tk[:, None])
    return (q * om) ** 2 * (om / np.pi) * resp["b"] * np.sum(comb * np.exp(sig), axis=0) / (2 * L)


def _multi_indices(n_weak: int, max_order: int) -> list:
    """All multi-indices ``(a_1, b_1, …, a_J, b_J)`` of total order ``≤ max_order`` (``a_j``: power of ``𝒜_j``,
    ``b_j``: of ``𝒜_j*``), by order."""
    import itertools
    out = [m for m in itertools.product(range(max_order + 1), repeat=2 * n_weak) if sum(m) <= max_order]
    return sorted(out, key=lambda m: (sum(m), m))


_TERMS = ("action", "action2", "birth_field", "matrix_elements")


def _series_mul(X: dict, Y: dict, monos: list, index: dict, K: int) -> dict:
    """Product of two truncated power series ``{monomial index: coefficient array}`` (orders above ``K`` dropped)."""
    Z: dict = {}
    for i, x in X.items():
        oi = sum(monos[i])
        for j, y in Y.items():
            if oi + sum(monos[j]) > K:
                continue
            k = index[tuple(a + b for a, b in zip(monos[i], monos[j]))]
            Z[k] = Z[k] + x * y if k in Z else x * y
    return Z


def _series_add(X: dict, Y: dict, scale: complex = 1.0) -> dict:
    Z = dict(X)
    for k, y in Y.items():
        Z[k] = Z[k] + scale * y if k in Z else scale * y
    return Z


def _series_compose(coefs: list, delta: dict, monos: list, index: dict, K: int) -> dict:
    """``f(x₀ + δ) = Σ_n c_n δⁿ`` for the Taylor coefficients ``c_n = f⁽ⁿ⁾(x₀)/n!`` and a series δ without constant."""
    out = {0: coefs[0]}
    power = dict(delta)
    for n in range(1, K + 1):
        for k, v in power.items():
            out[k] = out[k] + coefs[n] * v if k in out else coefs[n] * v
        if n < K:
            power = _series_mul(power, delta, monos, index, K)
    return out


def _series_exp(Y: dict, monos: list, index: dict, K: int) -> dict:
    """``exp(Y)`` of a series without constant term, to order ``K``."""
    from math import factorial

    out: dict = {0: 1.0}
    power = dict(Y)
    for n in range(1, K + 1):
        out = _series_add(out, power, 1.0 / factorial(n))
        if n < K:
            power = _series_mul(power, Y, monos, index, K)
    return out


def _taylor(f, x0: np.ndarray, K: int, rho: float = 0.25, n: int = 24) -> list:
    """Taylor coefficients ``f⁽ᵏ⁾(x₀)/k!``, k ≤ K, of an analytic function by the Cauchy integral on a circle of radius
    ``rho`` around every point of ``x₀`` (``n`` nodes: the aliasing of order k + n is below rounding for ``rho``
    well inside the radius of analyticity)."""
    th = 2 * np.pi * np.arange(int(n)) / int(n)
    vals = [f(x0 + rho * np.exp(1j * a)) for a in th]
    return [sum(v * np.exp(-1j * k * a) for v, a in zip(vals, th)) / (int(n) * rho**k) for k in range(int(K) + 1)]


def _h(nu: float, tau: np.ndarray) -> np.ndarray:
    """``∫₀^τ e^{iνu} du``."""
    return tau.astype(complex) if abs(nu) < 1e-12 else (np.exp(1j * nu * tau) - 1.0) / (1j * nu)


def periodic_response(E0: float, omega: float, Ip: float, weak_omegas: Sequence[float], *, max_order: int = 2,
                      terms="full", excursion_weight=None, tau_max: Optional[float] = None,
                      pts_per_cycle: int = 256, n_tau: int = 1600, eps: float = 1e-3, matrix_element: str = "gaussian",
                      block: int = 32) -> dict:
    """The periodic Lewenstein dipole of a driver ``E₀ cos ωt`` perturbed by weak continuous fields of any frequencies
    ``weak_omegas``, expanded order by order in the weak fields' complex amplitudes on the (t, τ) grid, without the
    stationary-phase evaluation in the birth and recombination times.

    The weak fields ``E_j = Re[ε_j e^{−iω_j t}]`` (``A_j = Re[𝒜_j e^{−iω_j t}]``, ``𝒜_j = −iε_j/ω_j``) enter every
    (t, τ) path of the dipole integral ``x(t) = i∫dτ (π/(ε + iτ/2))^{3/2} d*(p_s + A(t)) E(t − τ) d(p_s + A(t − τ))
    e^{−iS}`` through

    * ``"action"``: the first-order change of the action ``δS₁ = ∫_{t−τ}^{t} [p_s + A(s)] A_w(s) ds`` (p_s the
      stationary momentum of the driver alone; the perturbative quantum-orbit, or eikonal, term);
    * ``"action2"``: its second-order change ``δS₂ = ½∫A_w² − (∫A_w)²/(2τ)``;
    * ``"birth_field"``: the weak field in the ionizing field ``E(t − τ)``;
    * ``"matrix_elements"``: the shifts of the momenta in the dipole matrix elements at birth and recombination, by
      ``δp_s + A_w(t − τ)`` and ``δp_s + A_w(t)`` (``δp_s = −∫A_w/τ``).

    ``terms="full"`` keeps all four (the expansion is then exact to ``max_order``: :func:`periodic_sfa_lines` checks it
    where the frequencies are commensurate), ``"eikonal"`` the first only, or any subset of the names.  Every
    coefficient of ``𝒜^μ = Π_j 𝒜_j^{a_j} 𝒜_j*^{b_j}`` (multi-index μ, total order ≤ ``max_order``) is
    ``e^{−iΘ_μ t} G_μ(t)`` with ``Θ_μ = Σ_j (a_j − b_j) ω_j`` and ``G_μ`` periodic in the driver period, so that its
    Fourier coefficients are the line amplitudes at ``Ω = nω + Θ_μ`` for any weak frequencies, commensurate or not
    (:func:`response_lines`).  The series are truncated power series in ``(𝒜_j, 𝒜_j*)`` treated as independent
    variables; the matrix elements are expanded by their Cauchy-integral Taylor coefficients.

    Returns
    -------
    dict
        ``"t"``, ``"G"`` (shape ``(n_multi, n_t)``), ``"multi"`` (the multi-indices), ``"theta"`` (``Θ_μ``),
        ``"omega"``, ``"weak_omegas"``, ``"E0"``, ``"Ip"``, ``"max_order"``, ``"terms"``.
    """
    from .sfa import _dip

    if isinstance(terms, str):
        if terms == "full":
            use = set(_TERMS)
        elif terms == "eikonal":
            use = {"action"}
        else:
            raise ValueError("terms must be 'full', 'eikonal' or a subset of " + ", ".join(_TERMS))
    else:
        use = set(terms)
        if not use <= set(_TERMS):
            raise ValueError("unknown terms: " + ", ".join(sorted(use - set(_TERMS))))
    w = float(omega)
    T = 2 * np.pi / w
    wo = np.asarray(weak_omegas, dtype=float)
    J = wo.size
    K = int(max_order)
    nv = 2 * J
    nu = np.array([wo[c // 2] * (1.0 if c % 2 == 0 else -1.0) for c in range(nv)])   # 𝒜_j: +ω_j, 𝒜_j*: −ω_j
    tau_max = T if tau_max is None else float(tau_max)
    n_t = int(pts_per_cycle)
    t = np.arange(n_t) * T / n_t
    tau = ((np.arange(1, int(n_tau) + 1) / int(n_tau)) * tau_max)[None, :]
    dtau = float(tau[0, 1] - tau[0, 0])
    weight = np.ones_like(tau) if excursion_weight is None else np.asarray(excursion_weight(tau), float)
    comps = [(1j * E0 / (2 * w), -w), (-1j * E0 / (2 * w), w)]                       # A(s) = −(E₀/ω) sin ωs
    multis = _multi_indices(J, K)
    index = {m: i for i, m in enumerate(multis)}
    unit = [index[tuple(1 if k == c else 0 for k in range(nv))] for c in range(nv)] if K >= 1 else []

    def A(s):
        return -(E0 / w) * np.sin(w * s)

    def E(s):
        return E0 * np.cos(w * s)

    def alpha(s):
        return (E0 / w**2) * np.cos(w * s)

    def beta(s):
        return (E0 / w) ** 2 * (s / 2 - np.sin(2 * w * s) / (4 * w))

    def dip(k):
        return _dip(k, Ip, matrix_element)

    # the τ-only linear pieces (reduced coefficients: the factor e^{−iΘ_μ t} of every monomial is taken out)
    lin_dalpha = {unit[c]: 0.5 * _h(nu[c], tau) for c in range(nv)} if K >= 1 else {}
    lin_dp = {k: -v / tau for k, v in lin_dalpha.items()}
    lin_aw_t = {unit[c]: np.full_like(tau, 0.5, dtype=complex) for c in range(nv)} if K >= 1 else {}
    lin_aw_tp = {unit[c]: 0.5 * np.exp(1j * nu[c] * tau) for c in range(nv)} if K >= 1 else {}
    lin_ew_tp = {unit[c]: 0.5j * nu[c] * np.exp(1j * nu[c] * tau) for c in range(nv)} if K >= 1 else {}
    ds2: dict = {}
    if K >= 2 and "action2" in use:
        int_aw2: dict = {}
        for c in range(nv):
            for d in range(c, nv):
                k = index[tuple((1 if q == c else 0) + (1 if q == d else 0) for q in range(nv))]
                int_aw2[k] = (0.5 if c != d else 0.25) * _h(nu[c] + nu[d], tau)
        sq = _series_mul(lin_dalpha, lin_dalpha, multis, index, K)
        ds2 = _series_add({k: 0.5 * v for k, v in int_aw2.items()}, {k: v / tau for k, v in sq.items()}, -0.5)
    G = np.zeros((len(multis), n_t), complex)
    for a0 in range(0, n_t, int(block)):
        tt = t[a0:a0 + int(block)][:, None]
        tp = tt - tau
        d_alpha = alpha(tt) - alpha(tp)
        ps = -d_alpha / tau
        S = 0.5 * ps**2 * tau + ps * d_alpha + 0.5 * (beta(tt) - beta(tp)) + Ip * tau
        base = 1j * dtau * weight * (np.pi / (eps + 0.5j * tau)) ** 1.5 * np.exp(-1j * S)
        k_t, k_tp = ps + A(tt), ps + A(tp)
        if K >= 1 and "matrix_elements" in use:
            d_t = _series_compose([np.conj(c) for c in _taylor(dip, k_t, K)],
                                  _series_add(lin_dp, lin_aw_t), multis, index, K)
            d_tp = _series_compose(_taylor(dip, k_tp, K), _series_add(lin_dp, lin_aw_tp), multis, index, K)
        else:
            d_t, d_tp = {0: np.conj(dip(k_t))}, {0: dip(k_tp)}
        field = {0: E(tp)}
        if K >= 1 and "birth_field" in use:
            field = _series_add(field, lin_ew_tp)
        dS: dict = {}
        if K >= 1 and "action" in use:
            for c in range(nv):
                F = ps * _h(nu[c], tau)
                for a, lam in comps:
                    F = F + a * np.exp(-1j * lam * tt) * _h(lam + nu[c], tau)
                dS[unit[c]] = 0.5 * F
        dS = _series_add(dS, ds2)
        phase = _series_exp({k: -1j * v for k, v in dS.items()}, multis, index, K) if dS else {0: 1.0}
        total = _series_mul(_series_mul(d_t, field, multis, index, K), _series_mul(d_tp, phase, multis, index, K),
                            multis, index, K)
        for m, v in total.items():
            G[m, a0:a0 + int(block)] = np.sum(base * v, axis=1)
    theta = np.array([sum((mu[2 * j] - mu[2 * j + 1]) * wo[j] for j in range(J)) for mu in multis])
    return {"t": t, "G": G, "multi": multis, "theta": theta, "omega": w, "weak_omegas": wo, "E0": float(E0),
            "Ip": float(Ip), "max_order": K, "terms": tuple(sorted(use))}


def response_lines(presp: dict, q_min: float, q_max: float, names: Optional[Sequence[str]] = None, *,
                   selection: bool = True) -> list:
    """The lines of :func:`periodic_response` between orders ``q_min`` and ``q_max``: for every multi-index μ and
    integer n with ``q = n + Θ_μ/ω`` in range, the radiated (acceleration) coefficient
    ``c = Ω² [g_{μ,n} + conj(g_{μ̄,−n})]`` (``g_{μ,n}`` the Fourier coefficient of ``G_μ`` at nω, μ̄ the conjugate
    multi-index: the dipole is ``2 Re x``), so that a line's complex amplitude is ``c 𝒜^μ``.  With ``selection`` only
    the lines allowed by the inversion symmetry of the driver, ``n + |μ|`` odd, are kept (the others vanish to
    rounding).  Each entry: ``{"q", "n", "multi", "coef", "order", "group", "label"}``; ``group`` is ``"odd"``/``"even"``
    for unperturbed harmonics, the weak field's name for first-order sidebands, ``"pair"`` for the second-order lines
    that absorb (or emit) one photon of each of two different weak fields, and ``"second"`` for the other lines of
    order two and higher."""
    w, wo = presp["omega"], presp["weak_omegas"]
    J = wo.size
    names = list(names) if names is not None else [f"w{j}" for j in range(J)]
    t, G = presp["t"], presp["G"]
    idx = {mu: m for m, mu in enumerate(presp["multi"])}
    out = []
    for m, mu in enumerate(presp["multi"]):
        th = presp["theta"][m]
        order = int(sum(mu))
        conj_mu = tuple(mu[2 * (k // 2) + 1 - (k % 2)] for k in range(2 * J))
        for n in range(int(np.floor(q_min - th / w)) - 1, int(np.ceil(q_max - th / w)) + 2):
            q = n + th / w
            if not (q_min - 1e-9 <= q <= q_max + 1e-9):
                continue
            if selection and (n + order) % 2 == 0:
                continue
            g = np.mean(G[m] * np.exp(1j * n * w * t))
            gc = np.mean(G[idx[conj_mu]] * np.exp(-1j * n * w * t))
            coef = (q * w) ** 2 * (g + np.conj(gc))
            ups = [(names[j], mu[2 * j], mu[2 * j + 1]) for j in range(J) if mu[2 * j] or mu[2 * j + 1]]
            if order == 0:
                group, label = ("odd" if n % 2 else "even"), f"H{n}"
            elif order == 1:
                nm, a, b = ups[0]
                group, label = nm, f"{n}{'+' if a else '-'}{nm}"
            else:
                pair = (order == 2 and len(ups) == 2 and all(a + b == 1 for _, a, b in ups)
                        and len({a for _, a, b in ups}) == 1)
                group = "pair" if pair else "second"
                label = f"{n}" + "".join(("+" * a + "-" * b) + nm for nm, a, b in ups)
            out.append({"q": float(q), "n": int(n), "multi": mu, "coef": complex(coef), "order": order, "group": group,
                        "label": label})
    return sorted(out, key=lambda d: (d["q"], d["order"]))


def line_amplitudes(lines: list, weak_omegas: Sequence[float], fields: np.ndarray, *, delays: Sequence[float] = (0.0,),
                    merge: float = 1e-9, max_order: Optional[int] = None) -> dict:
    """Complex amplitudes of the lines for an ensemble of weak-field shots and delays: each line of
    :func:`response_lines` contributes ``c 𝒜^μ e^{iΘ_μ τ}`` (``𝒜_j = −iε_j/ω_j``; a delay τ of the weak fields
    multiplies ``𝒜_j`` by ``e^{iω_j τ}``).  Lines closer than ``merge`` orders (by default: at the same frequency, such
    as the two pathways ``2N − 1 + δ_s + δ_i`` and ``2N + 1 − δ_s − δ_i`` of an even harmonic when
    ``δ_s + δ_i = 1``) are one line and their amplitudes add; lines at different frequencies interfere only through
    their line shapes, in :func:`binned_intensities`.  ``fields``: shape ``(n_shots, n_weak)``.

    Returns
    -------
    dict
        ``"q"`` (line orders: the mean of the members), ``"groups"`` (the member groups joined), ``"labels"``,
        ``"orders"`` (the lowest order of the members), ``"amplitudes"`` (shape ``(n_shots, n_delays, n_lines)``),
        ``"members"`` (indices into ``lines``).
    """
    wo = np.asarray(weak_omegas, float)
    eps = np.atleast_2d(np.asarray(fields, complex))
    if eps.shape[1] != wo.size:
        raise ValueError("fields must have one column per weak frequency")
    vec = -1j * eps / wo[None, :]
    use = [k for k, ln in enumerate(lines) if max_order is None or ln["order"] <= max_order]
    qs = np.array([lines[k]["q"] for k in use])
    order = np.argsort(qs, kind="stable")
    groups_idx: list = []
    for k in order:
        if groups_idx and qs[k] - qs[groups_idx[-1][-1]] < merge:
            groups_idx[-1].append(k)
        else:
            groups_idx.append([k])
    tau = np.asarray(delays, float)
    amps = np.zeros((eps.shape[0], tau.size, len(groups_idx)), complex)
    for g, members in enumerate(groups_idx):
        for k in members:
            ln = lines[use[k]]
            mono = np.ones(eps.shape[0], complex)
            theta = 0.0
            for j in range(wo.size):
                a, b = ln["multi"][2 * j], ln["multi"][2 * j + 1]
                if a or b:
                    mono = mono * vec[:, j] ** a * np.conj(vec[:, j]) ** b
                    theta += (a - b) * wo[j]
            amps[:, :, g] += ln["coef"] * mono[:, None] * np.exp(1j * theta * tau)[None, :]
    q_line = [float(np.mean([lines[use[k]]["q"] for k in mem])) for mem in groups_idx]
    grp = ["+".join(sorted({lines[use[k]]["group"] for k in mem})) for mem in groups_idx]
    lab = ["/".join(lines[use[k]]["label"] for k in mem) for mem in groups_idx]
    low = [min(lines[use[k]]["order"] for k in mem) for mem in groups_idx]
    return {"q": np.array(q_line), "groups": grp, "labels": lab, "orders": np.array(low), "amplitudes": amps,
            "members": [[use[k] for k in mem] for mem in groups_idx]}


def binned_intensities(q: np.ndarray, amplitudes: np.ndarray, bins, *, width: float = 0.02) -> np.ndarray:
    """A spectrometer: the energy of the lines ``q`` (orders) with complex ``amplitudes`` (``(..., n_lines)``) in the
    ``bins``: increasing edges (``n_bins + 1``, contiguous bins) or an array ``(n_bins, 2)`` of ``[low, high)`` ranges.
    The lines have Gaussian line shapes of intensity rms width ``width`` (orders: the inverse duration of the fields),
    so two lines of one bin interfere with the weight of their overlap, ``exp(−(q_l − q_m)²/(8 width²))``: lines at
    one frequency add their amplitudes, lines many widths apart their intensities.  Returns shape
    ``(..., n_bins)``."""
    q = np.asarray(q, float)
    amp = np.asarray(amplitudes, complex)
    b = np.asarray(bins, float)
    ranges = np.column_stack([b[:-1], b[1:]]) if b.ndim == 1 else b
    out = np.zeros(amp.shape[:-1] + (ranges.shape[0],))
    for k, (lo, hi) in enumerate(ranges):
        sel = np.nonzero((q >= lo) & (q < hi))[0]
        if sel.size == 0:
            continue
        dq = q[sel][:, None] - q[sel][None, :]
        ov = np.exp(-dq**2 / (8.0 * float(width) ** 2))
        a = amp[..., sel]
        out[..., k] = np.real(np.einsum("...l,lm,...m->...", a, ov, np.conj(a)))
    return out


def sideband_ratio(resp_line: dict, resp_parent: dict, j: int, absorb: bool = True) -> np.ndarray:
    """Closed first-order ratio ``|E_side| / |E_parent| per unit weak field amplitude |ε_j|`` in the flat-train limit:
    ``½ |𝒜_j| |I_j^∓(Ω_side)| |b(Ω_side)| / |b(Ω_parent)|`` with ``|𝒜_j| = |ε_j|/ω_j`` (``I⁻`` when the sideband
    absorbs the weak photon, ``Ω_side = Ω_parent' + ω_j`` with the sum over bursts selecting even parents)."""
    wj = resp_line["weak_omegas"][j]
    i_side = resp_line["I_minus"][j] if absorb else resp_line["I_plus"][j]
    return 0.5 * np.abs(i_side) / wj * np.abs(resp_line["b"]) / np.abs(resp_parent["b"])


def line_catalogue(q_min: float, q_max: float, omega: float, weak_omegas: Sequence[float],
                   names: Optional[Sequence[str]] = None, second_order: bool = True) -> list:
    """The lines of the perturbed train between orders ``q_min`` and ``q_max``: odd harmonics, first-order sidebands
    ``2N ± δ_j`` (``δ_j = ω_j/ω``) and, with ``second_order``, the pair lines ``2N + 1 ± (δ_j + δ_l)`` and
    ``2N + 1 ± (δ_j − δ_l)``, ``2N + 1 ± 2δ_j``.  Each entry: ``{"q", "group", "label"}``; lines that coincide (within
    1e-9) are merged with the label of the lowest order."""
    deltas = np.asarray(weak_omegas, float) / float(omega)
    names = list(names) if names is not None else [f"w{j}" for j in range(deltas.size)]
    lines = []
    for n in range(int(np.floor(q_min)) - 2, int(np.ceil(q_max)) + 3):
        if n % 2:
            lines.append((float(n), "odd", f"H{n}"))
            continue
        for j, dj in enumerate(deltas):
            lines.append((n + dj, names[j], f"{n}+{names[j]}"))
            lines.append((n - dj, names[j], f"{n}-{names[j]}"))
    if second_order:
        for n in range(int(np.floor(q_min)) - 2, int(np.ceil(q_max)) + 3):
            if n % 2 == 0:
                continue
            for j, dj in enumerate(deltas):
                for l2, dl in enumerate(deltas):
                    if l2 < j:
                        continue
                    pair = names[j] + names[l2] if l2 != j else 2 * names[j]
                    lines.append((n + dj + dl, "pair+", f"{n}+{pair}"))
                    lines.append((n - dj - dl, "pair-", f"{n}-{pair}"))
                    if l2 != j:
                        lines.append((n + dj - dl, "difference", f"{n}+{names[j]}-{names[l2]}"))
                        lines.append((n - dj + dl, "difference", f"{n}-{names[j]}+{names[l2]}"))
    out: list = []
    for qq, grp, lab in sorted(lines, key=lambda x: x[0]):
        if not (q_min - 1e-9 <= qq <= q_max + 1e-9):
            continue
        if out and abs(out[-1]["q"] - qq) < 1e-9:
            continue
        out.append({"q": float(qq), "group": grp, "label": lab})
    return out
