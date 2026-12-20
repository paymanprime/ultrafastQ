# SPDX-License-Identifier: MIT
"""Independent-code (IC) comparisons of the open-system engines of ultrafastq with QuTiP 5.

Each ``compare_<name>()`` computes one physical quantity of a driven, damped two-level emitter (resonance fluorescence)
twice, with the library's open-system engine (``ultrafastq.open_systems``) and with QuTiP 5, and returns a dict
``{"available", "passed", <deviations with their definition>, "tolerance", "parameters", <diagnostics>}``:

* compare_steady_state  : LindbladGenerator.steady_state (null vector)        vs qutip.steadystate
* compare_g2            : open_systems.g2_tau (regression theorem, expm)      vs qutip.coherence_function_g2 (mesolve)
* compare_spectrum      : open_systems.emission_spectrum (incoherent part)    vs qutip.spectrum (exponential series)
* compare_trajectories  : open_systems.evolve_trajectories (quantum jumps)    vs qutip.mesolve

The validator of the library record ``independent_codes`` runs every comparison of :data:`CHECKS` (``benchmarks.independent``).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

__all__ = ["CHECKS", "compare_g2", "compare_spectrum", "compare_steady_state", "compare_trajectories"]

# ----------------------------------------------------------------------------------------------------------------------
# The problem and the convention mapping (each item verified by running: see the diagnostics in the result dicts)
#
# A two-level emitter |g>, |e> (transition frequency w0) with spontaneous decay at rate G (population) and pure
# dephasing at rate gphi (the coherence decays at G/2 + gphi), driven by a laser at wL with Rabi frequency Om, in the
# frame rotating at wL, in the rotating-wave approximation:
#         H = De s+s- + (Om/2)(s+ + s-),        De = w0 - wL   (De > 0: laser red of the transition).
# Om is the FULL Rabi frequency (<e|H|g> = Om/2): for gphi = 0 the steady state has rho_ee = Om^2/(4 De^2 + G^2 + 2 Om^2)
# and the Mollow sidebands sit at +-sqrt(Om^2 + De^2).  Units: G = 1 (rates, detunings and frequencies in G, times in 1/G).
#
# library (ultrafastq.open_systems, basis as in its tests): index 0 = |e>, index 1 = |g>;
#         s- = [[0,0],[1,0]],  sz = diag(1,-1) = |e><e| - |g><g|,  sx = [[0,1],[1,0]]
#         H_lib = (De/2) sz + (Om/2) sx                          (= H - De/2, a constant shift without effect)
#         c_ops = decay(G, s-) = sqrt(G) s-,   dephasing(gphi, sz) = sqrt(gphi/2) sz   (damps rho_eg at rate gphi)
# QuTiP (its own Fock ordering): basis(2,0) = |g>, basis(2,1) = |e>,  s- = destroy(2)
#         H_q = De s+s- + (Om/2)(s- + s+)
#         c_ops = sqrt(G) s-,   sqrt(2 gphi) s+s-
#         (same dissipator as sqrt(gphi/2) sz: the two operators differ by a multiple of the identity)
# so rho_lib = X rho_q X with X = [[0,1],[1,0]], and rho_eg = rho_lib[0,1] = rho_q[1,0].  Both codes also reproduce the
# analytic optical-Bloch steady state (compare_steady_state reports it), which pins Om, the sign of De and gphi.
# g2(tau) and P_e(t) are even in De (rho -> sz rho* sz maps De to -De and conjugates the coherence), so only the
# steady-state coherence and the (asymmetric) spectrum test the detuning sign; all four checks test Om and G, and all but
# the trajectory check (decay only) test gphi.
#
# g2(tau): both evaluate <s+(t) s+(t+tau) s-(t+tau) s-(t)> / <s+s->^2 in the steady state by the regression theorem,
#         Tr[s+s- e^{L tau}(s- rho_ss s+)] / <s+s->^2.
# Spectrum: qutip.spectrum(H, w, c_ops, s+, s-, solver="es") = Int dtau e^{-i w tau} <s+(t+tau) s-(t)>_c
#         = 2 Re Int_0^inf e^{-i w tau} C_c(tau) dtau, with C_c = <s+(tau) s-(0)> - <s+><s-> (the "es" solver subtracts
#         <A><B>: the incoherent spectrum); w = emitted frequency - wL, the standard sign.
#         open_systems.emission_spectrum(..., connected=True) = 2 Re Int_0^T e^{-i w tau} C_c(tau) dtau (trapezoid rule on
#         the tau grid), the same integral: S_lib(w) = S_qutip(w).

_X = np.array([[0.0, 1.0], [1.0, 0.0]])                      # library order (e, g) <-> QuTiP Fock order (g, e)
_SM = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)      # library s- = |g><e|
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_SZ = np.diag([1.0, -1.0]).astype(complex)
_PE = np.diag([1.0, 0.0]).astype(complex)                    # |e><e| in the library order


def _imports(*names):
    """The library's open-system package and QuTiP; ImportError when either, or one of the named engines, is missing."""
    import qutip

    from ultrafastq import open_systems
    missing = [n for n in ("LindbladGenerator", "decay", "dephasing", *names) if not hasattr(open_systems, n)]
    if missing:
        raise ImportError(f"ultrafastq.open_systems has no {', '.join(missing)}")
    return open_systems, qutip


def _unavailable(exc: Exception) -> dict:
    return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def _lib_generator(osys, gamma: float, rabi: float, detuning: float, dephasing: float):
    H = 0.5 * detuning * _SZ + 0.5 * rabi * _SX
    c_ops = [osys.decay(gamma, _SM)]
    if dephasing > 0.0:
        c_ops.append(osys.dephasing(dephasing, _SZ))
    return osys.LindbladGenerator(H, tuple(c_ops))


def _qutip_model(qt, gamma: float, rabi: float, detuning: float, dephasing: float):
    sm = qt.destroy(2)
    H = detuning * sm.dag() * sm + 0.5 * rabi * (sm + sm.dag())
    c_ops = [np.sqrt(gamma) * sm]
    if dephasing > 0.0:
        c_ops.append(np.sqrt(2.0 * dephasing) * sm.dag() * sm)
    return H, c_ops, sm


def _bloch_steady_state(gamma: float, rabi: float, detuning: float, dephasing: float) -> np.ndarray:
    """Analytic optical-Bloch steady state in the library order (e, g); coherence rate g2 = G/2 + gphi."""
    g2 = 0.5 * gamma + dephasing
    pe = (rabi ** 2 * g2 / (2.0 * gamma)) / (detuning ** 2 + g2 ** 2 + rabi ** 2 * g2 / gamma)
    rho_eg = -0.5j * rabi * (1.0 - 2.0 * pe) / (g2 + 1j * detuning)
    return np.array([[pe, rho_eg], [np.conj(rho_eg), 1.0 - pe]])


# ----------------------------------------------------------------------------------------------------------------------
# 1. steady state
# ----------------------------------------------------------------------------------------------------------------------
STEADY_CASES = (
    {"gamma": 1.0, "rabi": 1.0, "detuning": 0.0, "dephasing": 0.0},    # resonant, radiative damping only
    {"gamma": 1.0, "rabi": 5.0, "detuning": 0.0, "dephasing": 0.0},    # saturated (Mollow regime)
    {"gamma": 1.0, "rabi": 2.0, "detuning": 1.5, "dephasing": 0.3},    # detuned and dephased
    {"gamma": 1.0, "rabi": 0.7, "detuning": -2.0, "dephasing": 0.5},   # opposite detuning sign, weak drive
)


def compare_steady_state(cases=STEADY_CASES, tolerance: float = 1e-10) -> dict:
    """LindbladGenerator(H, c_ops).steady_state() vs qutip.steadystate(H, c_ops), all density-matrix elements."""
    try:
        osys, qt = _imports()
    except ImportError as exc:
        return _unavailable(exc)
    rows, dev_all, dev_pop, dev_coh, an_lib, an_q = [], 0.0, 0.0, 0.0, 0.0, 0.0
    for c in cases:
        rho_lib = np.asarray(_lib_generator(osys, **c).steady_state())
        H, c_ops, _ = _qutip_model(qt, **c)
        rho_q = _X @ qt.steadystate(H, c_ops).full() @ _X              # QuTiP's (g, e) order -> the library's (e, g)
        d = np.abs(rho_lib - rho_q)
        exact = _bloch_steady_state(**c)
        dev_all = max(dev_all, float(d.max()))
        dev_pop = max(dev_pop, float(max(d[0, 0], d[1, 1])))
        dev_coh = max(dev_coh, float(max(d[0, 1], d[1, 0])))
        an_lib = max(an_lib, float(np.abs(rho_lib - exact).max()))
        an_q = max(an_q, float(np.abs(rho_q - exact).max()))
        rows.append({**c, "rho_ee": float(rho_lib[0, 0].real), "rho_eg": [float(rho_lib[0, 1].real), float(rho_lib[0, 1].imag)],
                     "max_abs_deviation": float(d.max())})
    return {
        "available": True,
        "passed": bool(dev_all < tolerance),
        "max_abs_deviation": dev_all,
        "deviation_definition": "max over the parameter sets and the four density-matrix elements of |rho_lib - X rho_qutip X|",
        "population_deviation": dev_pop,
        "coherence_deviation": dev_coh,
        "analytic_deviation": {"library": an_lib, "qutip": an_q},   # vs the optical-Bloch formula: pins the conventions
        "tolerance": tolerance,
        "cases": rows,
        "parameters": {"cases": [dict(c) for c in cases], "model": "H = De s+s- + (Om/2) sx, sqrt(G) s-, dephasing gphi",
                       "qutip": "steadystate(H, c_ops), default method 'direct'"},
    }


# ----------------------------------------------------------------------------------------------------------------------
# 2. g2(tau) of the resonance fluorescence
# ----------------------------------------------------------------------------------------------------------------------
G2_CASES = (
    {"gamma": 1.0, "rabi": 0.5, "detuning": 0.0, "dephasing": 0.0},    # weak resonant drive: monotonic antibunching
    {"gamma": 1.0, "rabi": 3.0, "detuning": 1.0, "dephasing": 0.25},   # strong detuned, dephased drive: Rabi ringing
)


def compare_g2(cases=G2_CASES, taus=None, tolerance=None, atol: float = 1e-12, rtol: float = 1e-10) -> dict:
    """open_systems.g2_tau (stationary, t = 0 from the library's steady state) vs qutip.coherence_function_g2 (QuTiP's
    own steady state, regression equations integrated by mesolve at atol/rtol).  QuTiP is also run at 100x looser
    tolerances: the deviation must follow the integrator tolerance, i.e. be QuTiP's integration error.  The pass
    threshold is 100 rtol unless given."""
    try:
        osys, qt = _imports("g2_tau")
    except ImportError as exc:
        return _unavailable(exc)
    tolerance = 100.0 * rtol if tolerance is None else float(tolerance)
    taus = np.linspace(0.0, 10.0, 201) if taus is None else np.asarray(taus, dtype=float)
    opts = {"atol": atol, "rtol": rtol, "nsteps": 100000}
    loose = {"atol": 100.0 * atol, "rtol": 100.0 * rtol, "nsteps": 100000}
    rows, dev, dev_loose, imag = [], 0.0, 0.0, 0.0
    for c in cases:
        gen = _lib_generator(osys, **c)
        g2_lib = np.asarray(osys.g2_tau(gen, gen.steady_state(), _SM, 0.0, taus), dtype=float)
        H, c_ops, sm = _qutip_model(qt, **c)
        g2_q = np.asarray(qt.coherence_function_g2(H, None, taus, c_ops, sm, options=opts)[0])
        g2_ql = np.asarray(qt.coherence_function_g2(H, None, taus, c_ops, sm, options=loose)[0])
        d = float(np.max(np.abs(g2_lib - g2_q.real)))
        dev, dev_loose = max(dev, d), max(dev_loose, float(np.max(np.abs(g2_lib - g2_ql.real))))
        imag = max(imag, float(np.max(np.abs(g2_q.imag))))
        rows.append({**c, "g2_0": [float(g2_lib[0]), float(g2_q[0].real)], "g2_max": float(g2_lib.max()),
                     "g2_end": float(g2_lib[-1]), "max_abs_deviation": d})
    return {
        "available": True,
        "passed": bool(dev < tolerance),
        "max_abs_deviation": dev,
        "deviation_definition": "max over the parameter sets and the tau grid of |g2_lib(tau) - Re g2_qutip(tau)| "
                                "(absolute; g2 = O(1), so also relative)",
        "deviation_vs_integrator_tolerance": {f"rtol={rtol:g}": dev, f"rtol={100 * rtol:g}": dev_loose},
        "max_imag_g2_qutip": imag,
        "tolerance": tolerance,
        "cases": rows,
        "parameters": {"cases": [dict(c) for c in cases], "taus": [float(taus[0]), float(taus[-1]), int(taus.size)],
                       "qutip": f"coherence_function_g2(H, None, taus, c_ops, s-, solver='me'), atol {atol:g}, rtol {rtol:g}"},
    }


# ----------------------------------------------------------------------------------------------------------------------
# 3. incoherent emission spectrum (Mollow triplet)
# ----------------------------------------------------------------------------------------------------------------------
SPECTRUM_CASES = (
    {"gamma": 1.0, "rabi": 5.0, "detuning": 0.0, "dephasing": 0.0},    # resonant Mollow triplet: symmetric, 1 : 3 : 1
    {"gamma": 1.0, "rabi": 5.0, "detuning": 2.0, "dephasing": 0.5},    # detuned + dephased: asymmetric (fixes the w sign)
)


def compare_spectrum(cases=SPECTRUM_CASES, omegas=None, taus=None, tolerance: float = 1e-3) -> dict:
    """open_systems.emission_spectrum(connected=True) vs qutip.spectrum(solver="es") on a common frequency grid, each
    normalized to its peak, with the same frequency sign.  Diagnostics: the mirrored deviation against S_qutip(-w)
    (large for the asymmetric triplet: the comparison resolves the sign), the ratio of the absolute peaks, and the
    a-priori error of the library's quadrature (Euler-Maclaurin offset (h^2/6)|Re C_c'(0)| of the trapezoid rule plus
    the truncation of the tau integral at T), computed from QuTiP's Liouvillian."""
    try:
        osys, qt = _imports("emission_spectrum")
    except ImportError as exc:
        return _unavailable(exc)
    omegas = np.linspace(-10.0, 10.0, 801) if omegas is None else np.asarray(omegas, dtype=float)
    taus = np.linspace(0.0, 30.0, 1201) if taus is None else np.asarray(taus, dtype=float)
    h, T = float(taus[1] - taus[0]), float(taus[-1])
    rows, dev, dev_direct, est_max = [], 0.0, 0.0, 0.0
    for c in cases:
        gen = _lib_generator(osys, **c)
        S_lib = np.asarray(osys.emission_spectrum(gen, gen.steady_state(), _SM, 0.0, taus, omegas, connected=True))
        H, c_ops, sm = _qutip_model(qt, **c)
        S_q = np.asarray(qt.spectrum(H, omegas, c_ops, sm.dag(), sm, solver="es"))
        S_q_mirrored = np.asarray(qt.spectrum(H, -omegas, c_ops, sm.dag(), sm, solver="es"))
        d = float(np.max(np.abs(S_lib / S_lib.max() - S_q / S_q.max())))
        dd = float(np.max(np.abs(S_lib / S_lib.max() - S_q_mirrored / S_q_mirrored.max())))
        # a-priori error of the library's route, from QuTiP's Liouvillian (independent of the library)
        L = qt.liouvillian(H, c_ops)
        rho = qt.steadystate(H, c_ops)
        dC0 = complex((sm.dag() * qt.vector_to_operator(L * qt.operator_to_vector(sm * rho))).tr())
        C0 = float(qt.expect(sm.dag() * sm, rho) - abs(qt.expect(sm, rho)) ** 2)
        lam = np.linalg.eigvals(L.full())
        g_min = float(np.min(-lam.real[np.abs(lam) > 1e-9]))
        est = (h * h / 6.0 * abs(dC0.real) + 2.0 * C0 * np.exp(-g_min * T) / g_min) / float(S_q.max())
        dev, dev_direct, est_max = max(dev, d), max(dev_direct, dd), max(est_max, est)
        rows.append({**c, "max_abs_deviation": d, "mirrored_deviation": dd,
                     "asymmetry": float(np.max(np.abs(S_q_mirrored - S_q)) / S_q.max()),
                     "peak_ratio": float(S_lib.max() / S_q.max()), "quadrature_error_estimate": float(est)})
    return {
        "available": True,
        "passed": bool(dev < tolerance),
        "max_abs_deviation": dev,
        "deviation_definition": "max over the parameter sets and the frequency grid of "
                                "|S_lib(w)/max S_lib - S_qutip(w)/max S_qutip| (relative to the peak)",
        "mirrored_deviation": dev_direct,        # against S_qutip(-w): shows the comparison resolves the frequency sign
        "quadrature_error_estimate": est_max,
        "tolerance": tolerance,
        "convention": "S_lib(w) = S_qutip(w): emission_spectrum uses e^{-i w tau} with <a+(t+tau) a(t)>",
        "cases": rows,
        "parameters": {"cases": [dict(c) for c in cases], "omegas": [float(omegas[0]), float(omegas[-1]), int(omegas.size)],
                       "taus": [0.0, T, int(taus.size)], "tau_step": h,
                       "qutip": "spectrum(H, w, c_ops, s+, s-, solver='es'): exact Lorentzian sum, <s+><s-> subtracted"},
    }


# ----------------------------------------------------------------------------------------------------------------------
# 4. quantum-jump trajectories
#
# Pure dephasing is left out here on purpose: with decay as the only channel every jump resets the emitter to |g>, so
# the exact mean of the library's discrete jump scheme follows from a renewal recursion, which shows that its
# first-order time-step bias is a small fraction of the standard error, i.e. that a tolerance of a few standard
# errors is purely statistical.  The steady-state, g2 and spectrum checks cover dephasing.
# ----------------------------------------------------------------------------------------------------------------------
def _jump_scheme_mean(gamma: float, rabi: float, detuning: float, psi0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Exact infinite-ensemble mean of <P_e>(t_n) for the first-order jump / no-jump split on the uniform grid t (a jump
    with probability G <P_e> dt from the state at the start of a step, else exp(-i dt H_eff) and renormalization), with
    sqrt(G) s- the only collapse operator.  A jump resets the state to |g>, so with J_n the probability of a jump in
    step n-1 -> n:  E_n = S0_n f0_n + sum_m J_m Sg_{n-m} fg_{n-m},  J_n = S0_{n-1} p0_{n-1} + sum_m J_m Sg_{n-1-m} pg_{n-1-m},
    where f, p, S are P_e, the jump probability and the survival probability along the no-jump branches from psi0
    and from |g>.  Library order (e, g)."""
    dt, M = float(t[1] - t[0]), t.size - 1
    H = 0.5 * detuning * _SZ + 0.5 * rabi * _SX
    U = expm(-1j * dt * (H - 0.5j * gamma * _SM.conj().T @ _SM))

    def branch(psi):
        f = np.empty(M + 1)
        for k in range(M + 1):
            f[k] = abs(psi[0]) ** 2
            psi = U @ psi
            psi = psi / np.linalg.norm(psi)
        p = np.minimum(gamma * f * dt, 1.0)
        return f, p, np.concatenate(([1.0], np.cumprod(1.0 - p[:-1])))

    f0, p0, S0 = branch(np.asarray(psi0, dtype=complex))
    fg, pg, Sg = branch(np.array([0.0, 1.0], dtype=complex))
    J = np.zeros(M + 1)
    jump_g = Sg * pg
    for n in range(1, M + 1):
        J[n] = S0[n - 1] * p0[n - 1] + np.dot(J[1:n], jump_g[n - 2::-1][: n - 1])
    return S0 * f0 + np.convolve(J, Sg * fg)[: M + 1]


def compare_trajectories(gamma: float = 1.0, rabi: float = 2.0, detuning: float = 0.5, t_max: float = 4.0,
                         n_steps: int = 320, n_trajectories: int = 240, seed: int = 0,
                         check_times=(0.5, 1.0, 2.0, 3.0, 4.0), n_se: float = 4.0,
                         atol: float = 1e-12, rtol: float = 1e-10) -> dict:
    """open_systems.evolve_trajectories (Monte-Carlo wave function from |e>) vs qutip.mesolve: the trajectory-averaged
    excited-state population at a few times, with a tolerance of n_se standard errors of the trajectory mean (the
    standard errors the library reports from its trajectories)."""
    try:
        osys, qt = _imports("evolve_trajectories")
    except ImportError as exc:
        return _unavailable(exc)
    t = np.linspace(0.0, t_max, n_steps + 1)
    dt = float(t[1] - t[0])
    idx = np.rint(np.asarray(check_times, dtype=float) / dt).astype(int)
    psi0 = np.array([1.0, 0.0], dtype=complex)                               # |e> in the library order
    gen = _lib_generator(osys, gamma, rabi, detuning, 0.0)
    mc = osys.evolve_trajectories(gen, psi0, t, n_trajectories=n_trajectories, observables={"pe": _PE}, seed=seed)
    pe_mc = np.asarray(mc.expect["pe"]).real
    se = np.asarray(mc.sampling_error["standard_error"]["pe"]).real
    H, c_ops, sm = _qutip_model(qt, gamma, rabi, detuning, 0.0)
    res = qt.mesolve(H, qt.fock_dm(2, 1), t, c_ops, e_ops=[sm.dag() * sm],
                     options={"atol": atol, "rtol": rtol, "nsteps": 100000})
    pe_me = np.asarray(res.expect[0]).real
    diff = pe_mc[idx] - pe_me[idx]
    z = diff / se[idx]
    bias = _jump_scheme_mean(gamma, rabi, detuning, psi0, t)[idx] - pe_me[idx]
    return {
        "available": True,
        "passed": bool(np.all(np.abs(z) <= n_se)),
        "max_abs_z": float(np.max(np.abs(z))),
        "deviation_definition": "z(t) = (<P_e>_trajectories(t) - <P_e>_mesolve(t)) / SE(t), SE = sample std / sqrt(N) "
                                "as reported by the library, at each check time",
        "times": [float(x) for x in t[idx]],
        "trajectory_mean": [float(x) for x in pe_mc[idx]],
        "mesolve": [float(x) for x in pe_me[idx]],
        "standard_error": [float(x) for x in se[idx]],
        "deviation": [float(x) for x in diff],
        "z": [float(x) for x in z],
        "tolerance": n_se,
        "tolerance_units": "standard errors of the trajectory mean, at every check time",
        "absolute_thresholds": [float(n_se * x) for x in se[idx]],
        "time_step_bias": [float(x) for x in bias],          # exact mean of the discrete scheme minus mesolve
        "max_bias_over_se": float(np.max(np.abs(bias) / se[idx])),
        "parameters": {"gamma": gamma, "rabi": rabi, "detuning": detuning, "dephasing": 0.0, "initial_state": "|e>",
                       "t_max": t_max, "dt": dt, "n_trajectories": int(mc.n_trajectories), "seed": seed,
                       "qutip": f"mesolve(H, |e><e|, t, c_ops), atol {atol:g}, rtol {rtol:g}"},
    }


# ----------------------------------------------------------------------------------------------------------------------
CHECKS = [
    {
        "check": "lindblad_steady_state_against_qutip",
        "code": "qutip",
        "function": "compare_steady_state",
        "value": "max_abs_deviation",
        "kind": "reference",
        "parameter_source": "independent code: QuTiP 5 (steadystate of the Lindblad master equation)",
        "expected": "max |rho_lib - rho_QuTiP| over all four density-matrix elements (populations and coherences) and four "
                    "parameter sets (resonant, saturated, detuned with dephasing, opposite detuning) < 1e-10",
        "observables": ["rho_ee", "rho_gg", "Re rho_eg", "Im rho_eg"],
        "justification": "Both codes take the null vector of the same 4x4 Liouvillian with backward-stable dense or sparse "
                         "factorizations (library: LAPACK eig of its row-major superoperator; QuTiP: LU solve with a trace "
                         "condition). The forward error is ~ eps ||L|| / spectral gap ~ 1e-15 (measured <= 4e-16). 1e-10 "
                         "leaves five orders of magnitude for platform and BLAS differences, while a convention error "
                         "(basis order, Om vs Om/2, detuning sign, dephasing rate) moves elements by more than 1e-2. Both "
                         "codes also match the analytic optical-Bloch steady state to ~1e-16, which pins the conventions.",
    },
    {
        "check": "resonance_fluorescence_g2_against_qutip",
        "code": "qutip",
        "function": "compare_g2",
        "value": "max_abs_deviation",
        "kind": "reference",
        "parameter_source": "independent code: QuTiP 5 (coherence_function_g2: quantum regression theorem integrated by "
                            "mesolve)",
        "expected": "max |g2_lib(tau) - g2_QuTiP(tau)| over 201 delays in [0, 10]/G and two parameter sets (weak resonant "
                    "drive; strong detuned drive with dephasing) < 1e-8",
        "observables": ["g2(tau)"],
        "justification": "The library propagates the regression equation with exact matrix exponentials (error ~1e-14). "
                         "QuTiP integrates it with its adaptive Adams method at atol 1e-12 and rtol 1e-10, so the "
                         "difference is QuTiP's global integration error, a few times rtol: measured 6e-10 at rtol 1e-10 "
                         "and 3e-8 at rtol 1e-8 (deviation_vs_integrator_tolerance), so it follows the integrator. "
                         "1e-8 = 100 rtol leaves a margin of about 15. Om -> Om/2 or gphi -> 2 gphi changes g2 by 0.6 "
                         "and 0.09. g2 is even in De, so the detuning sign is pinned by the steady-state and spectrum "
                         "checks.",
    },
    {
        "check": "mollow_spectrum_against_qutip",
        "code": "qutip",
        "function": "compare_spectrum",
        "value": "max_abs_deviation",
        "kind": "reference",
        "parameter_source": "independent code: QuTiP 5 (spectrum, exponential-series solution of the stationary Lindblad "
                            "correlation <s+(tau) s-(0)>)",
        "expected": "max |S_lib(w)/max S_lib - S_QuTiP(w)/max S_QuTiP| over 801 frequencies in [-10, 10] G and two "
                    "strong-drive cases (Om = 5 G: the resonant 1:3:1 triplet and an asymmetric detuned, dephased "
                    "triplet) < 1e-3",
        "observables": ["incoherent spectrum S(w), normalized to its peak"],
        "justification": "QuTiP's exponential-series solver sums the Liouvillian's Lorentzians exactly (~1e-12). The library "
                         "takes 2 Re of the Fourier integral by the trapezoid rule on tau in [0, 30/G] with step h = 0.025/G. "
                         "Its error is the frequency-independent Euler-Maclaurin offset (h^2/6)|Re C_c'(0)| plus a "
                         "truncation term ~ exp(-G_min T). Together they are <= 6e-5 of the peak (computed in the result as "
                         "quadrature_error_estimate; measured 6e-5), so 1e-3 leaves more than 10x margin. A frequency "
                         "mirror or detuning-sign error gives 0.4 (the library's kernel mirrored the spectrum until "
                         "this comparison found it), Om -> Om/2 gives 0.75, and gphi -> 2 gphi gives 0.2.",
    },
    {
        "check": "quantum_jump_trajectories_against_qutip_mesolve",
        "code": "qutip",
        "function": "compare_trajectories",
        "value": "max_abs_z",
        "kind": "reference",
        "parameter_source": "independent code: QuTiP 5 (mesolve of the Lindblad master equation)",
        "expected": "|<P_e>_trajectories(t) - <P_e>_QuTiP(t)| <= 4 standard errors of the trajectory mean at "
                    "t = 0.5, 1, 2, 3, 4 /G (240 trajectories from |e>, Om = 2 G, De = 0.5 G, dt = 0.0125/G)",
        "observables": ["<P_e>(t) at t = 0.5, 1, 2, 3, 4 /G"],
        "justification": "mesolve at atol 1e-12, rtol 1e-10 is exact on this scale, so the deviation is the Monte-Carlo error "
                         "of the trajectory mean plus the first-order time-step bias of the library's jump / no-jump split. "
                         "That bias is computed exactly here by a renewal recursion: it is O(dt), ~0.2 dt G in P_e, and "
                         "at dt = 0.0125/G it is <= 0.2 SE (time_step_bias, max_bias_over_se). The tolerance is therefore "
                         "statistical. With approximately Gaussian z at five times, P(any |z| > 4) ~ 3e-4. Om -> Om/2 "
                         "gives |z| ~ 8 even with 60 trajectories. P_e(t) is even in De.",
    },
]

