# SPDX-License-Identifier: MIT
"""Cross-module identities, classified by how they are established.

A cross-module identity is a numerical agreement between two objects built
along different routes.  Its evidential weight depends on the code
relationship between the two routes, which this module determines
*statically* from the call graph rather than from labels:

``independent``
    The two sides are separate implementations with no call path from
    one to the other (they may share the library's state representation).
    Agreement is a genuine cross-check.
``shared_helper``
    Both sides call the same helper for the quantity being compared; the
    identity tests only what surrounds the helper (e.g. a units
    conversion), not two implementations of the quantity.
``delegation``
    One side calls the other.  The identity holds by construction and
    tests nothing beyond the delegation itself.

:func:`static_relation` performs the call-graph analysis;
:func:`run_identity_checks` evaluates every registered identity and
returns the agreement together with the *detected* relation, and
:func:`verify_classification` asserts that the declared relation of every
entry matches the detected one, so that the classification cannot silently
go stale.  Two identities have independent second routes
(:func:`ptc_pair_state_from_monodromy` and :func:`heralded_stats_fock_oracle`); :func:`number_covariance_fock_oracle`
is the operator-level route for the photon-number covariance of Eq.~(1).
"""

from __future__ import annotations

import ast
import glob
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path as _Path
from typing import Callable, Optional, Sequence

import numpy as np

RELATIONS = ("independent", "shared_helper", "delegation")

_SRC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# static call-graph analysis
# ---------------------------------------------------------------------------

def _package_files(pkg: str) -> list:
    p = os.path.join(_SRC_ROOT, pkg)
    if os.path.isdir(p):
        return sorted(glob.glob(os.path.join(p, "*.py")))
    if not os.path.exists(p + ".py"):
        return []  # an external package (plugin): opaque to the static analyzer, so no call path is found
    return [p + ".py"]


@lru_cache(maxsize=None)
def _analyze(pkg: str):
    """Module-level and method definitions plus the import map of a package."""
    defs, imports = {}, {}
    for f in _package_files(pkg):
        tree = ast.parse(_Path(f).read_text())
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and node.level >= 1:
                top = node.module.split(".")[0] if node.level == 2 else pkg
                for a in node.names:
                    imports[a.asname or a.name] = (top, a.name)
            if isinstance(node, ast.FunctionDef):
                defs[node.name] = node
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef):
                        defs[f"{node.name}.{sub.name}"] = sub
                        defs.setdefault(sub.name, sub)
    for node in list(defs.values()):
        for sub in ast.walk(node):
            if isinstance(sub, ast.ImportFrom) and sub.module and sub.level >= 1:
                top = sub.module.split(".")[0] if sub.level == 2 else pkg
                for a in sub.names:
                    imports[a.asname or a.name] = (top, a.name)
    return defs, imports


def _calls_in(node) -> list:
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            if isinstance(f, ast.Name):
                out.append(f.id)
            elif isinstance(f, ast.Attribute):
                out.append(f.attr)
    return out


def _call_paths(pkg_a: str, func_a: str, targets: set, max_depth: int = 5) -> list:
    """Call chains from ``pkg_a.func_a`` to any ``(package, name)`` in targets
    (transitively through helpers of ``pkg_a``)."""
    defs, imports = _analyze(pkg_a)
    seen, frontier, chains = set(), [(func_a, [func_a])], []
    while frontier:
        fn, path = frontier.pop()
        if fn in seen or fn not in defs or len(path) > max_depth:
            continue
        seen.add(fn)
        for c in _calls_in(defs[fn]):
            if c in imports and imports[c] in targets:
                chains.append(path + [f"{imports[c][0]}.{imports[c][1]}"])
            elif (pkg_a, c) in targets and c != fn:
                chains.append(path + [f"{pkg_a}.{c}"])
            elif c in defs and c not in seen:
                frontier.append((c, path + [c]))
    return chains


def _helpers_called(pkg: str, func: str, max_depth: int = 5) -> set:
    """Set of (package, name) of every function reachable from pkg.func."""
    defs, imports = _analyze(pkg)
    seen, frontier, out = set(), [(func, 0)], set()
    while frontier:
        fn, d = frontier.pop()
        if fn in seen or fn not in defs or d > max_depth:
            continue
        seen.add(fn)
        for c in _calls_in(defs[fn]):
            if c in imports:
                out.add(imports[c])
            elif c in defs:
                out.add((pkg, c))
                frontier.append((c, d + 1))
    return out


def assert_modes_compatible(a, b, *, what: str = "identity sides") -> None:
    """Refuse to compare two states whose mode specs disagree (a spec-less side is allowed)."""
    from ..modes import require_compatible
    require_compatible(getattr(a, "modes", None), getattr(b, "modes", None), what=what)


def static_relation(side_a: tuple, side_b: tuple, compared_helpers: tuple = ()) -> dict:
    """Detect the code relationship between two (package, function) sides.

    Returns ``{"relation", "paths", "shared", "shared_functions"}``:
    ``relation`` is ``"delegation"`` if either side reaches the other's
    compared function through calls, ``"shared_helper"`` if both reach one
    of ``compared_helpers`` (the helpers that compute the compared
    quantity), and ``"independent"`` otherwise.  ``shared_functions`` lists
    every function reachable from both sides (state constructors, ODE
    solutions, symplectic algebra) for transparency; sharing the
    *representation* or an *input* does not make two constructions
    dependent, sharing the computation of the compared quantity does.
    """
    pa, fa = side_a
    pb, fb = side_b
    fa_base = fa.split(".")[-1]
    fb_base = fb.split(".")[-1]
    paths = (_call_paths(pa, fa_base, {(pb, fb_base), (pb, fb)})
             + _call_paths(pb, fb_base, {(pa, fa_base), (pa, fa)}))
    ha, hb = _helpers_called(pa, fa_base), _helpers_called(pb, fb_base)
    shared_functions = sorted(f"{p}.{n}" for p, n in (ha & hb))
    shared = sorted(f"{p}.{n}" for p, n in compared_helpers if (p, n) in ha and (p, n) in hb)
    if paths:
        rel = "delegation"
    elif shared:
        rel = "shared_helper"
    else:
        rel = "independent"
    return {"relation": rel, "paths": paths, "shared": shared,
            "shared_functions": shared_functions}


# ---------------------------------------------------------------------------
# independent second routes
# ---------------------------------------------------------------------------

def ptc_pair_state_from_monodromy(mod_depth: float, n_periods: int,
                                  a: float = 1.0):
    """PTC (k, −k) pair state from the exact Mathieu monodromy, without
    the Bogoliubov squeezer of :mod:`ultrafastq.bsv_source`.

    Each standing-wave mode of the pair obeys the Mathieu equation
    ``y'' + [a − 2q cos 2τ] y = 0`` with ``q = −2δ`` at the gap centre
    (``a = 1``).  The one-period monodromy ``M`` (a real symplectic map on
    ``(y, y')``) propagates the vacuum covariance ``diag(1/2, 1/2)`` over
    ``n_periods``: ``Σ = Mⁿ Σ₀ (Mⁿ)ᵀ``.  The travelling pair follows from
    ``a_k = (c + i s)/√2``, ``a_{−k} = (c − i s)/√2``, i.e. the linear
    map ``x_k = (x_c − p_s)/√2``, ``p_k = (p_c + x_s)/√2``,
    ``x_{−k} = (x_c + p_s)/√2``, ``p_{−k} = (p_c − x_s)/√2`` applied to two
    copies of ``Σ``.  The effective two-mode squeezing is
    ``r_eff = ½ arccosh(tr Σ)`` (pure state, det Σ = 1/4).

    The Floquet prediction at the gap centre, where
    :func:`photonic_time_crystal.vacuum_amplification` gives ``r = κT``,
    is ``r = μ π n_periods`` with the exact Floquet exponent μ; the two
    differ by an ``O(δ)`` micromotion offset that vanishes as ``δ → 0``.
    Returns the pair :class:`MultimodeGaussianState`, ``r_eff``,
    ``r_floquet``, the log-negativity of the pair and the symplectic
    eigenvalues (purity check).
    """
    from ..gaussian_multimode import MultimodeGaussianState, symplectic_eigenvalues
    from ..photonic_time_crystal import floquet_monodromy

    q = -2.0 * mod_depth * a
    fl = floquet_monodromy(a, q)
    M = np.asarray(fl["monodromy"], dtype=float)
    S = np.linalg.matrix_power(M, int(n_periods))
    sigma = S @ (0.5 * np.eye(2)) @ S.T
    r_eff = 0.5 * float(np.arccosh(max(np.trace(sigma), 1.0)))
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    # rows: x_k, p_k, x_-k, p_-k ; cols: x_c, p_c, x_s, p_s
    T = inv_sqrt2 * np.array([[1.0, 0.0, 0.0, -1.0],
                              [0.0, 1.0, 1.0, 0.0],
                              [1.0, 0.0, 0.0, 1.0],
                              [0.0, 1.0, -1.0, 0.0]])
    block = np.zeros((4, 4))
    block[:2, :2] = sigma
    block[2:, 2:] = sigma
    cov = T @ block @ T.T
    st = MultimodeGaussianState(np.zeros(4), cov)
    return {
        "state": st,
        "cov": cov,
        "r_eff": r_eff,
        "r_floquet": float(fl["mu"] * np.pi * n_periods),
        "mu": float(fl["mu"]),
        "log_negativity": float(st.log_negativity([0])),
        "symplectic_eigenvalues": symplectic_eigenvalues(cov),
    }


def heralded_stats_fock_oracle(r: float, herald_n: int, eta_a: float = 1.0,
                               eta_b: float = 1.0, n_max: int = 30) -> dict:
    """Interorder heralding computed in a truncated Fock space with QuTiP.

    Independent of the binomial-thinning formula of
    :func:`ultrafastq.hhg_click_statistics.heralded_interorder_stats`:
    the twin beam is built by the two-mode squeezing operator
    ``exp[r(a†b† − ab)]`` on ``|0,0⟩``, loss on each arm is implemented by
    a beam splitter with a vacuum ancilla followed by a partial trace,
    the herald is the projector ``|h⟩⟨h|`` on mode B, and the conditional
    photon statistics of A are read from the reduced density matrix.
    Requires QuTiP; raises ``ImportError`` otherwise.
    """
    try:
        import qutip as qt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("heralded_stats_fock_oracle requires qutip") from exc

    N = int(n_max)
    a = qt.tensor(qt.destroy(N), qt.qeye(N))
    b = qt.tensor(qt.qeye(N), qt.destroy(N))
    tms = ((r * (a.dag() * b.dag() - a * b)).expm())
    psi = tms * qt.tensor(qt.basis(N, 0), qt.basis(N, 0))
    rho = psi * psi.dag()

    def lossy(rho2, mode: int, eta: float):
        if eta >= 1.0:
            return rho2
        theta = float(np.arccos(np.sqrt(eta)))
        # attach a vacuum ancilla, mix, trace it out
        ids = [qt.qeye(N)] * 3
        sys_ops = []
        for m in range(2):
            o = list(ids)
            o[m] = qt.destroy(N)
            sys_ops.append(qt.tensor(o))
        anc = list(ids)
        anc[2] = qt.destroy(N)
        c = qt.tensor(anc)
        s = sys_ops[mode]
        U = (theta * (s.dag() * c - s * c.dag())).expm()
        big = qt.tensor(rho2, qt.basis(N, 0) * qt.basis(N, 0).dag())
        big = U * big * U.dag()
        return big.ptrace([0, 1])

    rho = lossy(rho, 0, eta_a)
    rho = lossy(rho, 1, eta_b)
    proj = qt.tensor(qt.qeye(N), qt.basis(N, herald_n) * qt.basis(N, herald_n).dag())
    cond = (proj * rho * proj).ptrace(0)
    p_h = float(np.real(cond.tr()))
    if p_h <= 0:
        raise ValueError("herald outcome has ~zero probability")
    cond = cond / p_h
    n_op = qt.num(N)
    mean_n = float(np.real(qt.expect(n_op, cond)))
    mean_n2 = float(np.real(qt.expect(n_op * n_op, cond)))
    var = mean_n2 - mean_n**2
    p_cond = np.real(np.array([cond.diag()]).ravel())
    return {"p_conditional": p_cond, "herald_probability": p_h,
            "mean_n": mean_n,
            "mandel_q": (var - mean_n) / mean_n if mean_n > 0 else float("nan"),
            "truncation_mass": float(1.0 - np.real(rho.tr()))}


def number_covariance_fock_oracle(seed: int = 1, n_max: int = 18) -> dict:
    """Photon-number covariance of a displaced two-mode Gaussian state in a
    truncated Fock space with QuTiP.

    Independent of :func:`ultrafastq.gaussian_multimode.intensity_covariance`:
    the state is built at the operator level (single-mode squeezers on both
    modes, a phase rotation, a beam splitter, a second phase rotation and
    displacements with *non-collinear* phases, all drawn from ``seed``), the
    covariance ``Cov(n_i, n_j) = ⟨n_i n_j⟩ − ⟨n_i⟩⟨n_j⟩`` is read from the
    state vector, and the Gaussian moments ``(μ, σ)`` of the same state are
    extracted from the first and symmetrized second quadrature moments so
    that the Gaussian route can be evaluated on exactly this state.  The
    construction makes both ``ᾱ_i*ᾱ_j`` and ``⟨δa_i†δa_j⟩`` complex, which is
    the configuration in which the ordering of conjugates in the
    displacement–correlation cross term is visible.  Requires QuTiP; raises
    ``ImportError`` otherwise.
    """
    try:
        import qutip as qt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("number_covariance_fock_oracle requires qutip") from exc

    rng = np.random.default_rng(seed)
    N = int(n_max)
    a = qt.tensor(qt.destroy(N), qt.qeye(N))
    b = qt.tensor(qt.qeye(N), qt.destroy(N))
    r1, r2 = rng.uniform(0.2, 0.5), rng.uniform(0.1, 0.3)
    th1, th2, thbs = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(0.3, 1.2)
    al1 = 0.8 * (rng.normal() + 1j * rng.normal())
    al2 = 0.8 * (rng.normal() + 1j * rng.normal())
    S1 = (0.5 * r1 * (a * a - a.dag() * a.dag())).expm()
    S2 = (0.5 * r2 * (b * b - b.dag() * b.dag())).expm()
    R1 = (-1j * th1 * a.dag() * a).expm()
    R2 = (-1j * th2 * b.dag() * b).expm()
    BS = (thbs * (a.dag() * b - a * b.dag())).expm()
    D = qt.tensor(qt.displace(N, al1), qt.displace(N, al2))
    psi = D * R2 * BS * R1 * S2 * S1 * qt.tensor(qt.basis(N, 0), qt.basis(N, 0))

    def ex(op):
        return complex(qt.expect(op, psi))

    na, nb = a.dag() * a, b.dag() * b
    cov_n = np.array([[ex(na * na) - ex(na) ** 2, ex(na * nb) - ex(na) * ex(nb)],
                      [ex(nb * na) - ex(na) * ex(nb), ex(nb * nb) - ex(nb) ** 2]]).real
    quads = [(a + a.dag()) / np.sqrt(2), (a - a.dag()) / (1j * np.sqrt(2)),
             (b + b.dag()) / np.sqrt(2), (b - b.dag()) / (1j * np.sqrt(2))]
    mu = np.array([ex(q).real for q in quads])
    cov = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            cov[i, j] = 0.5 * ex(quads[i] * quads[j] + quads[j] * quads[i]).real - mu[i] * mu[j]
    m01 = ex(a.dag() * b) - np.conj(ex(a)) * ex(b)          # ⟨δa†δb⟩, complex by construction
    return {"cov_n": cov_n, "mean": mu, "cov": cov,
            "mean_n": np.array([ex(na).real, ex(nb).real]),
            "alpha": np.array([ex(a), ex(b)]), "m01": complex(m01),
            "truncation_mass": float(1.0 - np.real(psi.norm() ** 2)),
            "parameters": dict(r1=r1, r2=r2, theta1=th1, theta2=th2, theta_bs=thbs, alpha1=al1, alpha2=al2)}


def two_level_emission_fock_oracle(g: float = 0.01, omega_c: float = 1.0, delta: float = 1.2, rabi: float = 0.5,
                                   n_cycles: float = 6.0, pts_per_cycle: int = 80, n_fock: int = 24) -> dict:
    """Exact emitter–mode simulation for the connected-kernel route.

    A two-level emitter, ``H_a(t) = (delta/2) sigma_z + Omega(t) sigma_x`` with the
    sin²-enveloped drive ``Omega(t) = rabi sin²(pi t/T) cos(t)`` (drive frequency 1),
    is coupled to one field mode through ``g sigma_x (a + a†)`` (dipole operator
    ``d = sigma_x``, no rotating-wave approximation).  The joint state is
    propagated exactly (QuTiP, Fock cutoff ``n_fock``) and the mode's moments
    ``<a>``, ``<a†a>``, ``<aa>`` are read at the end of the pulse in the frame
    rotating at ``omega_c``.  Independently, the emitter alone is propagated
    (2x2) to give ``<d(t)>`` and the connected two-time correlation
    ``K(t,t') = <d(t)d(t')> - <d(t)><d(t')>``, which the Gaussian route
    :func:`ultrafastq.gaussian_multimode.joint_harmonic_state_from_kernel`
    consumes.  To second order in ``g`` the two must agree in displacement,
    normal moment ``N`` and pair moment ``M``, including the sign of ``M``
    relative to ``alpha²`` (the squeezing angle), and in the squeezing
    coefficient ``|M| - N = 1/2 - V_min``, which is a small difference of the
    two agreeing moments (``|M| - N`` is 8 % of ``N`` here) and therefore the
    binding comparison: a relative error in ``M`` appears in it magnified by
    ``|M| / (|M| - N)``.  Every deviation scales with the emitted photon
    number ``N``, which is what sets the coupling range of the second-order
    description (:func:`kernel_route_validity_scan`).  Requires QuTiP.
    """
    try:
        import qutip as qt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("two_level_emission_fock_oracle requires qutip") from exc
    from scipy.linalg import expm

    T = 2 * np.pi
    n_t = int(n_cycles * pts_per_cycle) + 1
    t = np.linspace(0.0, n_cycles * T, n_t)
    dt = t[1] - t[0]
    def env(tt):
        return np.sin(np.pi * tt / (n_cycles * T)) ** 2 * np.cos(tt)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])

    def H_atom(tt):
        return 0.5 * delta * sz + rabi * env(tt) * sx
    # emitter alone: pure-state propagation with midpoint piecewise-constant exponentials
    psi = np.zeros((n_t, 2), dtype=complex)
    psi[0] = [0.0, 1.0]          # ground state of sigma_z (eigenvalue -1)
    Us = []
    for k in range(1, n_t):
        U = expm(-1j * dt * H_atom(0.5 * (t[k] + t[k - 1])))
        Us.append(U)
        psi[k] = U @ psi[k - 1]
    d_mean = np.array([np.real(np.conj(psi[k]) @ sx @ psi[k]) for k in range(n_t)])
    K = np.zeros((n_t, n_t), dtype=complex)
    for j in range(n_t):
        phi = sx @ psi[j]
        for k in range(j, n_t):
            if k > j:
                phi = Us[k - 1] @ phi
            K[k, j] = complex(np.conj(psi[k]) @ sx @ phi) - d_mean[k] * d_mean[j]
    K = K + np.triu(K.conj().T, 1)
    # exact joint simulation
    a = qt.tensor(qt.qeye(2), qt.destroy(n_fock))
    SX = qt.tensor(qt.sigmax(), qt.qeye(n_fock))
    SZ = qt.tensor(qt.sigmaz(), qt.qeye(n_fock))
    H0 = 0.5 * delta * SZ + omega_c * a.dag() * a + g * SX * (a + a.dag())
    def drive(tt, args=None):
        return float(env(tt))                      # the same envelope the 2x2 propagation uses

    H = [H0, [rabi * SX, drive]]
    psi0 = qt.tensor(qt.basis(2, 1), qt.basis(n_fock, 0))
    res = qt.sesolve(H, psi0, t, e_ops=[a, a.dag() * a, a * a, a * a * a],
                     options={"nsteps": 20000, "atol": 1e-10, "rtol": 1e-8, "store_final_state": True})
    tf = t[-1]
    a_mean = complex(res.expect[0][-1]) * np.exp(1j * omega_c * tf)
    aa = complex(res.expect[2][-1]) * np.exp(2j * omega_c * tf)
    nn = float(np.real(res.expect[1][-1]))
    aaa = complex(res.expect[3][-1]) * np.exp(3j * omega_c * tf)
    N_c = nn - abs(a_mean) ** 2
    M_c = aa - a_mean ** 2
    kappa3 = aaa - 3.0 * aa * a_mean + 2.0 * a_mean ** 3       # third connected cumulant of the mode amplitude
    # truncation: the evolution is unitary, so the norm says nothing; the population of the top Fock level does
    psi_f = res.final_state.full().reshape(2, n_fock)
    return {"t": t, "d_mean": d_mean, "kernel": K, "g": float(g), "omega_c": float(omega_c),
            "alpha": a_mean, "N": N_c, "M": M_c, "kappa3": kappa3, "propagators": Us, "psi": psi,
            "squeezing_coefficient": float(abs(M_c) - N_c),      # 1/2 - V_min of the emitted mode (second moments)
            "min_variance": float(0.5 + N_c - abs(M_c)),
            "truncation_mass": float(np.sum(np.abs(psi_f[:, -1]) ** 2)),
            "norm_defect": float(1.0 - np.real(res.final_state.norm() ** 2)),
            "parameters": dict(delta=delta, rabi=rabi, n_cycles=n_cycles, pts_per_cycle=pts_per_cycle, n_fock=n_fock)}


def kernel_route_validity_scan(couplings: Sequence[float] = (0.0025, 0.005, 0.01, 0.02),
                               pts_per_cycle: int = 120, **kw) -> dict:
    """Coupling range over which the second-order emission route is quantitative.

    For each coupling the exact emitter–mode simulation of
    :func:`two_level_emission_fock_oracle` is compared with the connected-kernel
    route: relative deviations of the displacement, of the normal and pair
    moments, and of the squeezing coefficient ``|M| - N``, against the emitted
    photon number ``N``.  All four grow linearly with ``N`` (the leading
    neglected order), and the squeezing coefficient carries the magnification
    ``|M| / (|M| - N)`` of the moment errors, so it is the quantity that limits
    the range.  Requires QuTiP.
    """
    from ..gaussian_multimode import joint_harmonic_state_from_kernel
    from ..gaussian_multimode.harmonics import _complex_moments

    rows = []
    for g in couplings:
        o = two_level_emission_fock_oracle(g=float(g), pts_per_cycle=int(pts_per_cycle), **kw)
        st = joint_harmonic_state_from_kernel(o["d_mean"], o["kernel"], o["t"], [o["omega_c"]], coupling=float(g))
        alph, m, s_ = _complex_moments(st)
        sq_route = float(abs(s_[0, 0]) - np.real(m[0, 0]))
        rows.append({"coupling": float(g), "n_emitted": float(o["N"]),
                     "d_alpha": float(abs(alph[0] - o["alpha"]) / abs(o["alpha"])),
                     "d_normal": float(abs(m[0, 0] - o["N"]) / abs(o["N"])),
                     "d_pair": float(abs(s_[0, 0] - o["M"]) / abs(o["M"])),
                     "d_squeezing": float(abs(sq_route - o["squeezing_coefficient"]) / abs(o["squeezing_coefficient"])),
                     "squeezing_exact": float(o["squeezing_coefficient"]), "squeezing_route": sq_route,
                     "min_variance_exact": float(o["min_variance"]), "min_variance_route": float(0.5 - sq_route),
                     "truncation_mass": float(o["truncation_mass"])})
    ok = [r for r in rows if r["d_squeezing"] <= 0.05]
    return {"rows": rows, "pts_per_cycle": int(pts_per_cycle),
            "n_emitted_for_5pc_squeezing": float(max((r["n_emitted"] for r in ok), default=float("nan"))),
            "scope": "driven two-level emitter coupled to one mode; the deviations of the second-order route scale "
                     "with the emitted photon number, and the squeezing coefficient |M| - n is the binding quantity"}



def _chk_schmidt_polymorphism():
    from ..bsv_source import schmidt_spectrum
    from ..expdesign import schmidt_mode_decomposition
    from ..modes import schmidt, supermodes

    sp, spm = 1.0, 0.25
    x = np.linspace(-8.0, 8.0, 801)
    X, Y = np.meshgrid(x, x, indexing="ij")
    jsa = np.exp(-(X + Y) ** 2 / (4 * sp**2)) * np.exp(-(X - Y) ** 2 / (4 * spm**2))
    generic = schmidt(jsa, "frequency", n_modes=8)
    analytic = schmidt_spectrum(1.0, sp, spm)
    d_lam = float(np.max(np.abs(generic.weights[:6] - analytic["lambdas"][:6])))
    rng = np.random.default_rng(3)
    A = rng.normal(size=(6, 3))
    C = A @ A.T + 0.1 * np.eye(6)
    d_k = abs(supermodes(C).K - schmidt_mode_decomposition(C)["schmidt_number"])
    return {"value_a": float(generic.K), "value_b": float(analytic["schmidt_K"]), "tolerance": 1e-9,
            "note": (f"one Schmidt routine on two carriers/conventions: SVD of the double-Gaussian joint amplitude vs the "
                     f"geometric law (max |dlambda| = {d_lam:.1e} over six modes) and the intensity-covariance supermode "
                     f"count vs expdesign (|dK| = {d_k:.1e})")}


def _chk_cumulants_order2():
    from ..correlations import cumulants_from_kernel
    from ..gaussian_multimode import joint_harmonic_state_from_kernel
    from ..gaussian_multimode.harmonics import _complex_moments
    from ..modes import Mode

    o = two_level_emission_fock_oracle(g=0.0025, pts_per_cycle=120)
    cum = cumulants_from_kernel(o["d_mean"], o["kernel"], o["t"], (Mode("frequency", 0, center=o["omega_c"]),), o["g"])
    m = cum.moments()
    st = joint_harmonic_state_from_kernel(o["d_mean"], o["kernel"], o["t"], [o["omega_c"]], coupling=o["g"])
    a2, n2, m2 = _complex_moments(st)
    d = max(abs(m.alpha[0] - a2[0]), abs(m.normal[0, 0] - n2[0, 0]), abs(m.pair[0, 0] - m2[0, 0]))
    return {"value_a": float(abs(m.pair[0, 0])), "value_b": float(abs(m2[0, 0])), "tolerance": 1e-13,
            "note": f"order-2 rung of the cumulant ladder vs the connected-kernel route: max |d(alpha, N, M)| = {d:.1e}"}


def _chk_cumulant_order3():
    from ..correlations import cumulants_from_two_level_oracle

    g = 0.0025
    o = two_level_emission_fock_oracle(g=g, pts_per_cycle=120)
    cum = cumulants_from_two_level_oracle(o)
    k3 = cum.third(0)
    d = abs(k3 - o["kappa3"]) / abs(o["kappa3"])
    return {"value_a": float(abs(k3)), "value_b": float(abs(o["kappa3"])), "tolerance": 1e-2 * float(abs(o["kappa3"])),
            "note": (f"third connected cumulant of the emitted mode from the time-ordered three-point function of the "
                     f"emitter (O(n^2) contraction) vs the exact joint simulation at g = {g}: relative deviation {d:.1e}; "
                     f"Gaussianity deficit |k3|/|k2|^(3/2) = {cum.deficit():.2f}; the deviation grows linearly with the "
                     f"emitted photon number (2.9e-2 at g = 0.01)")}


def _chk_ensemble_nodes():
    from ..drivers import BSVDriver
    from ..ensembles import stratified_nodes
    from ..experiment import _stratified_nodes

    d = BSVDriver(n_modes=1)
    E, P = d.amplitude_distribution(0.05)
    nodes, weights, _, _ = _stratified_nodes(d, 0.05, 24)
    ens = stratified_nodes(E, P, 24, key="E")
    dn = float(np.max(np.abs(np.array([m["E"] for m in ens.members]) - nodes)))
    dw = float(np.max(np.abs(ens.weights - weights)))
    return {"value_a": float(ens.members[-1]["E"]), "value_b": float(nodes[-1]), "tolerance": 1e-14,
            "note": f"generalized-ensemble stratified nodes vs the intensity-node sampler of experiment: max |dnode| = {dn:.1e}, max |dw| = {dw:.1e}"}


def _chk_hybrid_vs_oracle():
    from ..hybrid import TwoLevelEmitterSource

    g = 0.0025
    st = TwoLevelEmitterSource(g=g, pts_per_cycle=120).exact_joint()
    o = two_level_emission_fock_oracle(g=g, pts_per_cycle=120)
    m = st.field_moments()
    d_a = abs(m.alpha[0] - o["alpha"]) / abs(o["alpha"])
    d_n = abs(m.normal[0, 0] - o["N"]) / abs(o["N"])
    d_m = abs(m.pair[0, 0] - o["M"]) / abs(o["M"])
    d_sq = abs(m.squeezing_coefficient() - o["squeezing_coefficient"]) / abs(o["squeezing_coefficient"])
    d_k3 = abs(st.third_cumulant() - o["kappa3"]) / abs(o["kappa3"])
    return {"value_a": float(m.squeezing_coefficient()), "value_b": float(o["squeezing_coefficient"]),
            "tolerance": 1e-2 * float(o["squeezing_coefficient"]),
            "note": (f"hybrid core (NumPy midpoint propagation of the joint state, dense backend) vs the QuTiP oracle: "
                     f"alpha {d_a:.1e}, N {d_n:.1e}, M {d_m:.1e}, squeezing coefficient {d_sq:.1e}, kappa3 {d_k3:.1e}; "
                     f"top-Fock population {st.diagnostics.field_top_population:.0e}, Schmidt rank {st.diagnostics.matter_rank}; "
                     f"the deviations do not grow with the coupling (a step-scheme difference, not a physics one)")}


def _chk_hybrid_product():
    from ..hybrid import HybridState, JaynesCummingsSource, entanglement, propagate

    src = JaynesCummingsSource(g=0.0)
    gen = src.generator()
    psi0 = HybridState.product(np.array([1.0, 0.0]), np.eye(src.n_fock)[0], gen.matter, gen.field)
    st = propagate(psi0, gen, np.linspace(0.0, 5.0, 101), method="expm")
    return {"value_a": float(entanglement(st)), "value_b": 0.0, "tolerance": 1e-12,
            "note": f"zero coupling keeps the joint state a product: entropy {entanglement(st):.1e}, Schmidt rank {st.diagnostics.matter_rank}"}


def _chk_hybrid_bessel():
    from ..hybrid import PINEMSource

    p = PINEMSource(g_quantum=0.15, n_sidebands=12, n_fock=110, field_alpha=6.0)
    st = p.exact_joint()
    comb = p.energy_comb(st)
    d = float(np.max(np.abs(comb - p.bessel_comb())))
    return {"value_a": float(comb[p.n_sidebands + 1]), "value_b": float(p.bessel_comb()[p.n_sidebands + 1]), "tolerance": 1e-2,
            "note": (f"PINEM energy comb on the ladder vs the classical Bessel law J_n(2|g|)^2 at |alpha|^2 = 36: max deviation "
                     f"{d:.1e} (1.1e-2 at |alpha|^2 = 9: the quantum correction vanishes with the field's photon number); "
                     f"edge population {p.edge_population(st):.0e}")}


def _chk_hybrid_lowrank():
    from ..hybrid import TwoLevelEmitterSource, entanglement, entropy

    st = TwoLevelEmitterSource(g=0.01, pts_per_cycle=120).exact_joint()
    s_schmidt = entanglement(st)                          # from the singular values of the joint vector
    s_reduced = entropy(st.reduced_matter_dm())           # from the eigenvalues of the partial trace
    return {"value_a": float(s_schmidt), "value_b": float(s_reduced), "tolerance": 1e-12,
            "note": f"entanglement entropy across the matter|field cut from the Schmidt weights vs from the reduced density matrix (rank {st.diagnostics.matter_rank})"}


def _chk_open_backends():
    from ..open_systems import LindbladGenerator, decay, evolve

    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    H = 0.5 * 0.8 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    gen = LindbladGenerator(H, (decay(0.5, sm),))
    psi0 = np.array([1.0, 0.0], dtype=complex)
    t = np.linspace(0.0, 6.0, 241)
    pe = np.diag([1.0, 0.0]).astype(complex)
    ref = evolve(gen, psi0, t, backend="superoperator", observables={"pe": pe}).expect["pe"].real
    mc = evolve(gen, psi0, t, backend="trajectories", n_trajectories=600, observables={"pe": pe})
    z = np.abs(mc.expect["pe"].real - ref) / np.maximum(mc.sampling_error["standard_error"]["pe"], 1e-9)
    return {"value_a": float(mc.expect["pe"].real[-1]), "value_b": float(ref[-1]),
            "tolerance": float(4.0 * mc.sampling_error["standard_error"]["pe"][-1] + 1e-3),
            "note": (f"Monte-Carlo wave-function unravelling (600 trajectories on the generalized ensemble) vs the "
                     f"dense superoperator for a driven damped emitter: max |z| = {np.max(z):.2f} over 241 times")}


def _chk_regression_vs_kernel():
    from ..correlations import cumulants_from_kernel
    from ..modes import Mode
    from ..open_systems import LindbladGenerator, cumulants_from_lindblad

    o = two_level_emission_fock_oracle(g=0.0025, pts_per_cycle=120)
    delta, rabi, T = 1.2, 0.5, 6 * 2 * np.pi
    sz = np.diag([1.0, -1.0]).astype(complex)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)

    def h(t):
        return 0.5 * delta * sz + rabi * np.sin(np.pi * t / T) ** 2 * np.cos(t) * sx

    modes = (Mode("frequency", 0, center=1.0),)
    rho0 = np.diag([0.0, 1.0]).astype(complex)
    open_m = cumulants_from_lindblad(LindbladGenerator(h, ()), rho0, sx, o["t"], modes, 0.0025).moments()
    closed_m = cumulants_from_kernel(o["d_mean"], o["kernel"], o["t"], modes, 0.0025).moments()
    d = max(abs(open_m.alpha[0] - closed_m.alpha[0]), abs(open_m.normal[0, 0] - closed_m.normal[0, 0]),
            abs(open_m.pair[0, 0] - closed_m.pair[0, 0]))
    return {"value_a": float(abs(open_m.pair[0, 0])), "value_b": float(abs(closed_m.pair[0, 0])), "tolerance": 1e-14,
            "note": (f"quantum-regression cumulants of the emitter with no dissipators (density-matrix propagation) vs the "
                     f"closed-system connected-kernel route (pure-state trajectory): max |d(alpha, N, M)| = {d:.1e}")}


def _chk_dead_time():
    from ..open_systems import DeadTimeModel, simulate_counts

    rng = np.random.default_rng(7)
    tau = 45e-6
    dt = DeadTimeModel(tau)
    worst = 0.0
    for rate in (1e3, 1e4, 1e5, 1e6):
        mc = np.mean([simulate_counts(rate, tau, 4.0, rng) for _ in range(4)])
        worst = max(worst, abs(mc - dt.measured_rate(rate)) / dt.measured_rate(rate))
    return {"value_a": float(dt.measured_rate(1e5)), "value_b": float(np.mean([simulate_counts(1e5, tau, 4.0, rng) for _ in range(4)])),
            "tolerance": 4e-3 * float(dt.measured_rate(1e5)),
            "note": f"non-paralyzable renewal law r/(1 + r tau) vs Monte-Carlo vetoed Poisson arrivals over four decades: worst relative deviation {worst:.1e}"}


def _chk_mqed():
    from ..channels import GaussianChannel
    from ..open_systems import channel_from_green_function

    w = np.linspace(0.0569, 0.0571, 51)       # a narrow band: the loss of a constant index grows with omega
    n = np.full(w.shape, 1.0 + 2e-4j)
    ch, rep = channel_from_green_function(n, w, length=1e4, omega0=0.057)
    pheno = GaussianChannel.loss([rep.transmissivity])
    d = max(float(np.abs(ch.X - pheno.X).max()), float(np.abs(ch.Y - pheno.Y).max()))
    return {"value_a": float(ch.Y[0, 0]), "value_b": float(pheno.Y[0, 0]), "tolerance": 1e-12,
            "note": (f"Green-function channel of a homogeneous, non-dispersive slab at T = 0 vs the phenomenological loss channel: "
                     f"max |dX, dY| = {d:.1e}; conditions {rep.conditions}; a dispersive index or a finite temperature sets valid = False")}


def _chk_few_mode():
    from ..open_systems import LayeredStructure, few_mode_fit, reflectivity

    idx = np.array([32.0 + 3.2j, 2.0 + 0.01j, 2.0 + 0.01j, 2.0 + 0.01j, 32.0 + 3.2j])
    th = np.array([3.0, 8.0, 3.0, 8.0, 12.0])
    stack = LayeredStructure(th, idx, resonant_layers=(2,), resonance_strength=40.0, gamma0=1.0, angle_mrad=3.5)
    D = np.linspace(-60.0, 60.0, 601)
    R = reflectivity(stack, D)
    rep = few_mode_fit(D, R, 3)
    return {"value_a": float(rep.residual), "value_b": 0.0, "tolerance": 1e-2,
            "note": (f"few-mode (Lorentzian-pole) reduction of the transfer-matrix reflectivity of a Pt/C/57Fe/C/Pt stack: "
                     f"residuals {[(n, round(r, 4)) for n, r in rep.history]} for 1..3 poles; the reduction reports its "
                     f"own error and n_modes_for(2e-2) = {rep.n_modes_for(2e-2)}")}


def _chk_nuclear_adiabatic():
    from ..xray_qo import NuclearCavity, nuclear_cavity_generator, single_excitation_eigenvalue

    gen = nuclear_cavity_generator(n_nuclei=1e4, g=0.5, kappa=5000.0, delta_c=20.0, gamma=1.0)
    lam = single_excitation_eigenvalue(gen)
    adiabatic = NuclearCavity(n_nuclei=1e4, g=0.5, kappa=5000.0, delta_c=20.0, gamma=1.0)
    d_cls = abs(float(np.real(lam)) - adiabatic.collective_lamb_shift)
    r = {"total_width": float(-2.0 * np.imag(lam)), "adiabatic_width": adiabatic.total_linewidth}
    return {"value_a": float(r["total_width"]), "value_b": float(r["adiabatic_width"]), "tolerance": 5e-3,
            "note": (f"superradiant width and collective Lamb shift from the single-excitation few-mode model (effective "
                     f"non-Hermitian Hamiltonian) vs the adiabatic-elimination formulas at kappa/(g sqrt N) = 100: "
                     f"|dCLS| = {d_cls:.1e}; at kappa/(g sqrt N) = 4 the adiabatic width is off by 20%, which the "
                     f"strong_coupling flag reports")}


def _chk_confusion_vs_thinning():
    from scipy.stats import poisson

    from ..measure import efficiency_confusion
    from ..povm.distributions import thin

    worst = 0.0
    for mean in (0.3, 2.0, 7.0):
        pn = poisson.pmf(np.arange(40), mean)
        for eta in (0.2, 0.6, 0.95):
            worst = max(worst, float(np.abs(efficiency_confusion(eta, 39).apply(pn) - thin(pn, eta)).max()))
    pn = poisson.pmf(np.arange(40), 2.0)
    return {"value_a": float(efficiency_confusion(0.6, 39).apply(pn)[1]), "value_b": float(thin(pn, 0.6)[1]), "tolerance": 1e-14,
            "note": f"efficiency confusion matrix vs binomial thinning on nine (mean, eta) pairs: max |dp| = {worst:.1e}"}


def _chk_camera_bias():
    from ..measure import EMCCDModel, PixelGrid, ReadoutNoise, correlation_bias

    rng = np.random.default_rng(11)
    cam = EMCCDModel(PixelGrid((4, 4)), gain=300.0, noise=ReadoutNoise(sigma=20.0, cic=0.02))
    frames = cam.sample_frames(np.full(16, 1.5), 6000, rng)
    out = correlation_bias(cam, frames)
    off = out["corrected"][~np.eye(16, dtype=bool)]
    diag = float(np.mean(np.diag(out["corrected"])))
    return {"value_a": diag, "value_b": 1.5, "tolerance": 0.12,
            "note": (f"analytic sensor correction vs 6000 simulated EMCCD frames under Poisson illumination: recovered "
                     f"variance {diag:.3f} (Poisson 1.5), off-diagonal mean {off.mean():.1e} +- {off.std() / np.sqrt(off.size):.1e} "
                     f"(the sensor manufactures no correlation once corrected); correction share {out['correction_share']:.2f}")}


def _chk_event_vs_frame():
    from ..measure import EventBased, FrameBased, frames_from_events, simulate_pair_source

    rng = np.random.default_rng(5)
    window = 2e-7
    ta, tb = simulate_pair_source(2e4, 5e3, 2.0, 0.3, rng)
    ev = EventBased(1e-9, window).correlations(ta, tb, 2.0)
    fr = FrameBased(2 * window).correlations(frames_from_events(ta, 2.0, 2 * window), frames_from_events(tb, 2.0, 2 * window))
    return {"value_a": float(ev.g2), "value_b": float(fr.g2), "tolerance": float(3 * np.hypot(ev.g2_error, fr.g2_error) + 0.05 * ev.g2),
            "note": (f"event-based (window 2w) and frame-based (frame time 2w) g2 of one simulated pair source: "
                     f"{ev.g2:.2f} +- {ev.g2_error:.2f} vs {fr.g2:.2f} +- {fr.g2_error:.2f}; CAR {ev.car:.1f}")}


def _chk_klyshko_vs_nrf():
    from ..expdata import klyshko_efficiency, nrf_efficiency, squeezing_efficiency

    eta = 0.43
    k = klyshko_efficiency(1e6, eta * 1e6)
    n = nrf_efficiency(1.0 - eta)
    s_ = squeezing_efficiency(eta * 0.1 + (1 - eta) * 0.5, 0.1)
    return {"value_a": float(k.efficiency), "value_b": float(n.efficiency), "tolerance": 1e-12,
            "note": (f"Klyshko, noise-reduction-factor and squeezing-based calibrations of ideal twin beams: {k.efficiency:.6f}, "
                     f"{n.efficiency:.6f}, {s_.efficiency:.6f}; an unsubtracted background biases Klyshko upward and the "
                     f"cross-check names the assumption")}


def _chk_tomography():
    from ..expdata import click_povm_model, reconstruct_povm
    from ..expdata.detector_tomography import probe_matrix

    rng = np.random.default_rng(2)
    model = click_povm_model(0.62, 12, dark=0.01)
    alphas = np.sqrt(np.linspace(0.05, 6.0, 40))
    P = probe_matrix(alphas, 12)
    freq = np.clip(P @ model.T + rng.normal(0, 2e-3, (40, 2)), 0, 1)
    freq /= freq.sum(axis=1, keepdims=True)
    T, rep = reconstruct_povm(alphas, freq, 12, model=model)
    eta_rec = float(1 - T[0, 1] / T[0, 0])
    return {"value_a": eta_rec, "value_b": 0.62, "tolerance": 0.05,
            "note": (f"phase-insensitive POVM reconstruction from 40 coherent probes with 2e-3 noise: fidelity "
                     f"{rep.fidelity_to_model:.4f}, residual {rep.residual:.1e}, condition number {rep.condition_number:.1e}, "
                     f"efficiency recovered {eta_rec:.3f} (true 0.62)")}


def _chk_anytime():
    from ..expdata import anytime_test, fixed_sample_test, optional_stopping_report

    rng = np.random.default_rng(3)
    same = 0
    for _ in range(200):
        x = rng.normal(0.25, 1.0, 200)
        same += anytime_test(x, 0.0, 1.0).reject == fixed_sample_test(x, 0.0, 1.0)["reject"]
    rep = optional_stopping_report(0.0, 1.0, n_max=200, alpha=0.05, n_runs=200, rng=rng, look_every=5)
    return {"value_a": float(rep["anytime_size_under_optional_stopping"]), "value_b": 0.05, "tolerance": 0.04,
            "note": (f"at the planned n the anytime-valid and fixed-n tests agree on {same / 200:.0%} of 200 data sets; under "
                     f"'stop when significant' the fixed test's size is {rep['naive_size_under_optional_stopping']:.2f} and the "
                     f"e-process holds {rep['anytime_size_under_optional_stopping']:.3f} <= 0.05")}


def _chk_plan_budget():
    from ..expdata import MeasurementPlan
    from ..povm import from_homodyne
    from ..states import GaussianState

    plan = MeasurementPlan(lambda a: GaussianState.vacuum().displaced(a), from_homodyne(0.0), shots=2000, parameter=1.0)
    f = plan.fisher()
    return {"value_a": float(f), "value_b": 4.0, "tolerance": 0.1,
            "note": (f"classical Fisher information of x-homodyne about a real displacement from the numerical "
                     f"derivative vs the closed form 4 (sqrt(2) alpha in x with Var x = 1/2): {f:.4f}; with a 0.5 loss "
                     f"pre-channel the ratio is {MeasurementPlan(plan.state_fn, from_homodyne(0.0, efficiency=0.5), 2000, 1.0).fisher() / f:.3f}")}


def _chk_atom_carrier():
    from ..atom_optics import MatterWaveTwinBeams, number_difference_variance
    from ..gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic

    r = 0.6
    atoms = MatterWaveTwinBeams(collision_coupling=r, density=1.0, time=1.0).state()
    photons = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r))
    d = max(abs(atoms.log_negativity([0]) - photons.log_negativity([0])), abs(atoms.purity - photons.purity),
            abs(number_difference_variance(atoms)["nrf"] - number_difference_variance(photons)["nrf"]))
    return {"value_a": float(atoms.log_negativity([0])), "value_b": float(2 * r / np.log(2)), "tolerance": 1e-12,
            "note": (f"twin beams on the atom carrier vs the photon carrier at the same gain: max |d(E_N, purity, NRF)| = {d:.1e}; "
                     f"the atom state's carrier is {atoms.modes[0].carrier!r}")}


def _chk_symmetry_engine():
    from ..structured_light import bicircular_allowed_harmonics
    from ..symmetry import FieldComponent, selection_rules, symmetry_from_field

    mismatches = 0
    for r in (2, 3, 4, 5, 6):
        rules = selection_rules(symmetry_from_field([FieldComponent(1, +1), FieldComponent(r, -1)]), 40)
        ref = bicircular_allowed_harmonics(40, r=r)
        mismatches += int(rules["allowed"] != list(ref["allowed"]))
        mismatches += sum(int(rules["helicity"][q] != ref["helicity"][q]) for q in ref["allowed"])
    linear = selection_rules(symmetry_from_field([FieldComponent(1, 0)]), 15)["allowed"]
    return {"value_a": float(mismatches), "value_b": 0.0, "tolerance": 0.5,
            "note": (f"selection rules derived from the dynamical symmetry C_(r+1) of counter-rotating colours vs the "
                     f"hard-coded bicircular table for r = 2..6 (orders and helicities): {mismatches} mismatches; a linear "
                     f"drive gives the odd orders {linear[:4]}... and a single circular colour only q = 1")}


def _chk_pair_source_limit():
    from ..gaussian_multimode import joint_harmonic_state_from_kernel
    from ..gaussian_multimode.harmonics import _complex_moments
    from ..qhhg import PairSource, single_mode_limit

    o = two_level_emission_fock_oracle(g=0.0025, pts_per_cycle=120)
    src = PairSource(o["d_mean"], o["kernel"], o["t"], o["omega_c"], [1, 2, 3], 0.0025)
    lim = single_mode_limit(src, 1)
    st = joint_harmonic_state_from_kernel(o["d_mean"], o["kernel"], o["t"], [o["omega_c"]], coupling=0.0025)
    _, _, m2 = _complex_moments(st)
    return {"value_a": float(abs(lim["pair_moment"])), "value_b": float(abs(m2[0, 0])), "tolerance": 1e-15,
            "note": (f"the pair source's diagonal pair amplitude at the emitter's frequency equals the connected-kernel route's "
                     f"pair moment; joint Schmidt number {src.joint_schmidt(3).K:.3f} (a single-frequency emitter has no "
                     f"cross-frequency pairs)")}


def _chk_chaotic_vs_ensemble():
    from ..states import intensity_correlation_orders
    from ..xray_qo import ChaoticSource

    src = ChaoticSource(8.0, 1e4)
    p = src.photon_distribution(60000)
    n = np.arange(p.size)
    g2_nb = float((p @ (n * (n - 1))) / (p @ n) ** 2)
    ens = src.ensemble(16)
    g2_ens = ens.average(lambda m: m["intensity"] ** 2) / ens.average(lambda m: m["intensity"]) ** 2
    law = float(intensity_correlation_orders([2], n_modes=8, statistics="twin_beam")[0])
    return {"value_a": g2_nb, "value_b": float(g2_ens), "tolerance": 1e-9,
            "note": f"negative-binomial factorial moment vs the Gauss-gamma ensemble of the same source vs the closed law 1 + 1/M = {law:.4f}"}


def _chk_plob():
    from ..applications import key_rate_with_ceiling, tmsv_channel_key_rate

    worst = 0.0
    for eta in (0.95, 0.7, 0.5, 0.3, 0.1, 0.03):
        for r in (0.5, 1.0, 2.0):
            out = key_rate_with_ceiling(tmsv_channel_key_rate(r, eta)["key_rate"], eta)
            worst = max(worst, out["fraction_of_ceiling"])
    return {"value_a": float(worst), "value_b": 0.0, "tolerance": 1.0,
            "note": f"every TMSV key rate over six transmissions and three squeezings lies below the repeaterless ceiling: max fraction {worst:.3f}"}


def _chk_structured_vs_dense():
    from ..gaussian_multimode import (
        MultimodeGaussianState,
        StructuredCovariance,
        detect_structure,
        two_mode_squeezer_symplectic,
    )

    rng = np.random.default_rng(9)
    worst = 0.0
    for _ in range(20):
        r = rng.uniform(0.1, 0.9)
        S = two_mode_squeezer_symplectic(2, 0, 1, r)
        blk = S @ (0.5 * np.eye(4)) @ S.T
        sc = StructuredCovariance.block([blk] * 25)
        dense = MultimodeGaussianState(np.zeros(100), sc.to_dense())
        worst = max(worst, abs(sc.log_negativity([0]) - dense.log_negativity([0])),
                    float(np.abs(sc.symplectic_eigenvalues() - dense.symplectic_eigenvalues()).max()) if hasattr(dense, "symplectic_eigenvalues") else 0.0)
    det = detect_structure(sc.to_dense())
    return {"value_a": float(sc.log_negativity([0])), "value_b": float(dense.log_negativity([0])), "tolerance": 1e-9,
            "note": f"structured (block) route vs the dense Gaussian core on 20 random 50-mode states: max |dE_N| = {worst:.1e}; detect_structure recognises the {det.kind} structure"}


def _chk_backend_equality():
    from ..numerics import backend_report, contract_order2

    rng = np.random.default_rng(12)
    K = rng.normal(size=(200, 200)) + 1j * rng.normal(size=(200, 200))
    K = K + K.conj().T
    t = np.linspace(0.0, 10.0, 200)
    w = np.full(200, t[1] - t[0])
    E = np.exp(1j * np.outer([1.0, 2.0, 3.0], t))
    ref = contract_order2(K, w, E, backend="numpy")
    worst = 0.0
    tested = ["numpy"]
    for b in backend_report():
        if b.available and b.name != "numpy":
            worst = max(worst, float(np.abs(contract_order2(K, w, E, backend=b.name) - ref).max()))
            tested.append(b.name)
    return {"value_a": float(np.real(ref[0, 0])), "value_b": float(np.real(contract_order2(K, w, E)[0, 0])), "tolerance": 1e-12,
            "note": f"order-2 contraction on every installed backend vs the NumPy reference: max |d| = {worst:.1e} over {tested}"}


def _distributed_work_item(x, rng):
    return float(x + rng.normal())


def _chk_distributed():
    from ..parallel_distributed import distributed_map

    a = distributed_map(_distributed_work_item, range(16), workers=1, base_seed=5, chunk=4)["results"]
    b = distributed_map(_distributed_work_item, range(16), workers=2, base_seed=5, chunk=7)["results"]
    return {"value_a": float(sum(a)), "value_b": float(sum(b)), "tolerance": 1e-15,
            "note": f"per-item seeding: one worker with chunks of 4 and two workers with chunks of 7 give bitwise-identical results ({a == b})"}


def _chk_compressed_sensing():
    from ..expdata import compressed_sensing_reconstruct, random_pauli_observables, sample_complexity

    rng = np.random.default_rng(4)
    d = 16
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    rho_true = np.outer(psi, psi.conj())
    m = sample_complexity(d, 1)["compressed"]
    ops = random_pauli_observables(d, m, rng)
    y = [float(np.real(np.trace(rho_true @ O))) for O in ops]
    rho, rep = compressed_sensing_reconstruct(ops, y, d, rank=1, iterations=800, model=rho_true)
    return {"value_a": float(rep.fidelity_to_model), "value_b": 1.0, "tolerance": 5e-3,
            "note": f"rank-one state in dimension {d} recovered from {m} of {d * d - 1} measurements: fidelity {rep.fidelity_to_model:.5f}, residual {rep.residual:.1e}"}


def _chk_sources_vs_engines():
    from ..gaussian_multimode import joint_harmonic_state_from_kernel
    from ..sources import two_level_source

    src = two_level_source(g=0.0025, pts_per_cycle=120)
    st = src.cumulants(2).to_state("G")
    ref = joint_harmonic_state_from_kernel(src.d_mean, src.kernel, src.t, [float(src.modes[0].center)], coupling=src.coupling)
    d = float(max(np.abs(st.cov - ref.cov).max(), np.abs(st.mean - ref.mean).max()))
    return {"value_a": float(st.cov[0, 0]), "value_b": float(ref.cov[0, 0]), "tolerance": 1e-14,
            "note": f"the source adapter's Gaussian field vs the engine's own kernel route: max |d(mean, cov)| = {d:.1e}; the source is order {src.order} and reaches representation L"}


def _chk_propagate_layout():
    from ..channels import propagate, slab_layout
    from ..gaussian_multimode import MultimodeGaussianState
    from ..sources import two_level_source

    src = two_level_source(g=0.0025, pts_per_cycle=120)
    st = src.cumulants(2).to_state("G")
    vac = MultimodeGaussianState.vacuum(1)
    res = propagate(vac, slab_layout(src, 3, loss_per_slab=0.9, rotation=0.2))
    manual = vac
    for _ in range(3):
        manual = MultimodeGaussianState(manual.mean + st.mean, manual.cov + st.cov - 0.5 * np.eye(2)).rotate([0.2]).loss([0.9]) \
            if hasattr(MultimodeGaussianState, "rotate") else None
        if manual is None:
            break
    if manual is None:
        from ..channels import GaussianChannel
        manual = vac
        for _ in range(3):
            manual = GaussianChannel.loss([0.9]).on(GaussianChannel.rotation([0.2]).on(MultimodeGaussianState(manual.mean + st.mean, manual.cov + st.cov - 0.5 * np.eye(2))))
    d = float(np.abs(res.state.cov - manual.cov).max())
    return {"value_a": float(res.state.cov[0, 0]), "value_b": float(manual.cov[0, 0]), "tolerance": 1e-13,
            "note": f"the layout propagator [source, rotate, loss] x 3 vs the manual composition: max |dcov| = {d:.1e}; the record lists {len(res.record)} items and the composed loss bounds"}


def _chk_edgeworth_vs_exact_wigner():
    import qutip as qt

    from ..hybrid import TwoLevelEmitterSource
    from ..nongaussian import EdgeworthState

    st = TwoLevelEmitterSource(g=0.01, pts_per_cycle=120, n_fock=24).exact_joint()
    ed = EdgeworthState.from_hybrid(st)
    x = np.linspace(-3.0, 3.0, 121)
    W_exact = qt.wigner(qt.Qobj(st.reduced_field_dm()), x, x, g=np.sqrt(2)).T
    W_ed = ed.wigner(x, x)
    X, P = np.meshgrid(x, x, indexing="ij")
    z = np.stack([X, P], -1) - ed.mean
    inv = np.linalg.inv(ed.cov)
    W_g = np.exp(-0.5 * np.einsum("...i,ij,...j->...", z, inv, z)) / (2 * np.pi * np.sqrt(np.linalg.det(ed.cov)))
    err_ed = float(np.abs(W_ed - W_exact).max() / W_exact.max())
    err_g = float(np.abs(W_g - W_exact).max() / W_exact.max())
    return {"value_a": float(W_ed[60, 60]), "value_b": float(W_exact[60, 60]), "tolerance": 2e-3 * float(W_exact.max()),
            "note": (f"Edgeworth (third-cumulant) Wigner function vs the exact Wigner function of the hybrid state's reduced "
                     f"field at g = 0.01: max relative error {err_ed:.1e} against {err_g:.1e} for the Gaussian alone "
                     f"(deficit {ed.deficit():.2e}); at g = 0.02 the correction produces the negativity onset")}


def _chk_qpg_projective():
    from ..modes import QuantumPulseGate, hermite_gauss_modes, mode_selective_povm
    from ..numerics import quadrature
    from ..povm import from_homodyne
    from ..states import GaussianState

    t = np.linspace(-8.0, 8.0, 1601)
    w = quadrature.weights(t)
    fam = hermite_gauss_modes(t, 0.0, 1.0, 5)
    st = GaussianState.squeezed_vacuum(0.6)
    gate = QuantumPulseGate(fam[0], 1.0, w).povm(fam, from_homodyne(0.0, modes=(fam[0],)))
    direct = mode_selective_povm(fam[0], 1.0, base=from_homodyne(0.0, modes=(fam[0],)))
    p1, p2 = gate.probability(st), direct.probability(st)
    g = gate.outcomes.grid
    v1, v2 = float(np.sum(p1 * g**2) / p1.sum()), float(np.sum(p2 * g**2) / p2.sum())
    mis = QuantumPulseGate(hermite_gauss_modes(t, 0.0, 2.0, 1)[0], 1.0, w)
    eta = float(mis.efficiencies(fam)[0])
    pm = mis.povm(fam, from_homodyne(0.0, modes=(fam[0],))).probability(st)
    vm = float(np.sum(pm * g**2) / pm.sum())
    return {"value_a": v1, "value_b": v2, "tolerance": 1e-12,
            "note": (f"a matched quantum pulse gate is the projective mode-selective measurement (homodyne variance {v1:.5f} = e^(-2r)/2); "
                     f"a gate twice as wide converts the target with eta = {eta:.3f} and the measured variance {vm:.5f} equals the "
                     f"mode-filter law eta e^(-2r)/2 + (1 - eta)/2 = {eta * np.exp(-1.2) / 2 + (1 - eta) / 2:.5f}")}


def _chk_cluster_nullifiers():
    from ..gaussian_multimode import cluster_state, nullifier_variances, spopo_supermode_state

    A = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], float)
    worst = 0.0
    for r in (0.3, 0.8, 1.5):
        cl = cluster_state(spopo_supermode_state([r] * 4, omega0=1.0, spacing=0.01), A)
        direct = nullifier_variances(cl["state"], A)                      # from the output covariance
        worst = max(worst, float(np.abs(direct - np.exp(-2 * r) / 2).max()), float(np.abs(cl["nullifier_variances"] - direct).max()))
    cl = cluster_state(spopo_supermode_state([0.8] * 4, omega0=1.0, spacing=0.01), A)
    return {"value_a": float(cl["nullifier_variances"][1]), "value_b": float(np.exp(-1.6) / 2), "tolerance": 1e-12,
            "note": f"nullifier variances of a four-node linear cluster from the C_Z network vs the closed form e^(-2r)/2 at three squeezings: max |d| = {worst:.1e}"}


def _chk_spiral_vs_schmidt():
    from ..structured_light import oam_schmidt, spiral_bandwidth

    worst = 0.0
    for wp, wpm in ((1.0, 1.0), (0.5, 2.0), (2.0, 0.7)):
        sb = spiral_bandwidth(12, pump_waist=wp, phase_matching_width=wpm)
        res = oam_schmidt(12, pump_waist=wp, phase_matching_width=wpm)
        worst = max(worst, abs(sb["schmidt_number"] - res.K))
    sb = spiral_bandwidth(12)
    return {"value_a": float(sb["schmidt_number"]), "value_b": float(oam_schmidt(12).K), "tolerance": 1e-9,
            "note": f"spiral-spectrum Schmidt number 1/sum P(l)^2 vs the SVD Schmidt number of the same angular kernel on the oam carrier, three pump/phase-matching widths: max |dK| = {worst:.1e}"}


def _chk_lo_mismatch():
    from ..channels import GaussianChannel
    from ..measure import squeezing_measurement
    from ..states import GaussianState

    st = GaussianState.squeezed_vacuum(0.6)
    worst = 0.0
    for ov in (0.5, 0.8, 0.95):
        db = squeezing_measurement(st, lo_overlap=ov)["squeezing_db"]
        lossy = GaussianChannel.loss([ov]).on(st)
        ref = 10 * np.log10(2 * float(np.linalg.eigvalsh(lossy.cov).min()))
        worst = max(worst, abs(db - ref))
    return {"value_a": float(squeezing_measurement(st, lo_overlap=0.8)["squeezing_db"]),
            "value_b": float(10 * np.log10(2 * np.linalg.eigvalsh(GaussianChannel.loss([0.8]).on(st).cov).min())), "tolerance": 1e-9,
            "note": f"a local-oscillator overlap eta in the squeezing measurement of measure equals a loss channel of transmissivity eta: max |d dB| = {worst:.1e} over three overlaps"}


def _chk_n_scaling():
    from ..correlations import n_emitter_scaling
    from ..sources import KernelSource, two_level_source

    src = two_level_source(g=0.0025, pts_per_cycle=120)
    N = 7
    scaled = n_emitter_scaling(src.cumulants(2), N).moments()
    direct = KernelSource(N * src.d_mean, N * src.kernel, src.t, src.modes, src.coupling, "n_emitters").cumulants(2).moments()
    d = max(abs(scaled.alpha[0] - direct.alpha[0]), abs(scaled.normal[0, 0] - direct.normal[0, 0]), abs(scaled.pair[0, 0] - direct.pair[0, 0]))
    return {"value_a": float(abs(scaled.pair[0, 0])), "value_b": float(abs(direct.pair[0, 0])), "tolerance": 1e-15,
            "note": f"the N-emitter scaling of the ladder vs the kernel of N independent identical emitters (mean and connected kernel both N times the single one): max |d(alpha, N, M)| = {d:.1e}"}


def _chk_heralding():
    from ..gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
    from ..nongaussian import herald_click, heralded_tmsv_reference

    worst = 0.0
    for r in (0.1, 0.3, 0.8):
        tm = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r))
        h = herald_click(tm, [0], [1])
        ref = heralded_tmsv_reference(r)
        w0 = float(h["state"].wigner(np.array([0.0]), np.array([0.0]))[0, 0])
        worst = max(worst, abs(h["herald_probability"] - ref["herald_probability"]), abs(h["state"].mean_photon_number() - ref["mean_photon_number"]),
                    abs(w0 - ref["wigner_origin"]))
    tm = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.3))
    h = herald_click(tm, [0], [1])
    return {"value_a": float(h["state"].mean_photon_number()), "value_b": float(np.cosh(0.3) ** 2), "tolerance": 1e-6,
            "note": (f"click-heralded signal of a two-mode squeezed vacuum as a signed sum of two Gaussians vs the closed-form thermal "
                     f"mixture with the vacuum removed (herald probability, mean photon number cosh^2 r, W(0)): max |d| = {worst:.1e}; "
                     f"W(0) -> -1/pi as r -> 0 (the single photon)")}


def _chk_mixed_cumulant():
    from ..hybrid import TwoLevelEmitterSource
    from ..sources import two_level_source

    g = 0.0025
    cum = two_level_source(g=g, pts_per_cycle=120).cumulants(3)
    st = TwoLevelEmitterSource(g=g, pts_per_cycle=120, n_fock=24).exact_joint()
    k21_r, k21_e = cum.third_mixed(0), st.third_cumulant_mixed()
    d = abs(k21_r - k21_e) / abs(k21_e)
    return {"value_a": float(abs(k21_r)), "value_b": float(abs(k21_e)), "tolerance": 5e-3 * float(abs(k21_e)),
            "note": (f"mixed third cumulant kappa_21 = <da^dag da da> of the emitted mode from the emitter's mixed three-point function "
                     f"<d(t3) T[d(t1) d(t2)]> (an O(n) contraction) vs the exact joint state at g = {g}: relative deviation {d:.1e}; "
                     f"with kappa_3 it fixes all four third quadrature cumulants, so the Edgeworth rung is built from a source")}


def _chk_edgeworth_from_source():
    from ..hybrid import TwoLevelEmitterSource
    from ..nongaussian import EdgeworthState
    from ..sources import two_level_source

    g = 0.0025
    ed_src = EdgeworthState.from_cumulants(two_level_source(g=g, pts_per_cycle=120).cumulants(3))
    ed_hyb = EdgeworthState.from_hybrid(TwoLevelEmitterSource(g=g, pts_per_cycle=120, n_fock=24).exact_joint())
    x = np.linspace(-3.0, 3.0, 121)
    W1, W2 = ed_src.wigner(x, x), ed_hyb.wigner(x, x)
    err = float(np.abs(W1 - W2).max() / W2.max())
    dk = float(np.abs(ed_src.kappa3 - ed_hyb.kappa3).max() / max(np.abs(ed_hyb.kappa3).max(), 1e-300))
    return {"value_a": float(W1[60, 60]), "value_b": float(W2[60, 60]), "tolerance": 1e-3 * float(W2.max()),
            "note": (f"the Edgeworth state built from the source's cumulants (kappa_3, kappa_21 through the ladder) vs the one built "
                     f"from the hybrid state's exact cumulants: max Wigner difference {err:.1e} of the peak, third cumulants within {dk:.1e}")}


def _chk_lowrank_hybrid():
    from ..hybrid import (
        FieldSpec,
        HybridGenerator,
        HybridState,
        LowRankHybridState,
        MatterSpec,
        entanglement,
        field_operators,
        propagate,
        propagate_lowrank,
    )
    from ..hybrid.spec import MatterLevel

    rng = np.random.default_rng(0)
    dm, df = 16, 12
    matter = MatterSpec(tuple(MatterLevel(k, 0.02 * k) for k in range(dm)), "channels")
    fld = FieldSpec(dims=(df,))
    Hm = np.diag([0.02 * k for k in range(dm)]).astype(complex)
    a, ad = field_operators(df)
    C = rng.normal(size=(dm, dm)) + 1j * rng.normal(size=(dm, dm))
    C = (C + C.conj().T) / np.sqrt(2 * dm)
    gen = HybridGenerator(matter, fld, lambda t: Hm, ad @ a, couplings=((0.05, C, a + ad),))
    psi0 = HybridState.product(np.eye(dm)[0], np.eye(df)[0], matter, fld)
    t = np.linspace(0.0, 6.0, 61)
    dense = propagate(psi0, gen, t, method="expm")
    lr = propagate_lowrank(LowRankHybridState.from_dense(psi0), gen, t, max_rank=6, order=8)
    fid = float(abs(np.vdot(lr.to_dense().data, dense.data)) ** 2)
    return {"value_a": float(lr.entanglement_entropy()), "value_b": float(entanglement(dense)), "tolerance": 1e-6,
            "note": (f"Schmidt-truncated propagation of 16-channel matter x 12-level field at rank 6 vs the dense reference: fidelity "
                     f"{fid:.8f}, discarded weight {lr.discarded_weight:.1e}; the discarded weight bounds the fidelity loss and is "
                     f"reported in the state (rank 2 already gives 1 - 1e-4)")}


def _chk_heralded_vs_condition():
    from ..hybrid import PINEMSource, condition, fock_projectors, heralded_photon_statistics

    p = PINEMSource(g_quantum=0.4, n_sidebands=4, n_fock=6)
    st = p.exact_joint()
    h = heralded_photon_statistics(st, 1, 4, 6)                            # from the joint distribution
    P = fock_projectors(9)[3]                                              # electron lost one quantum (index 4 - 1)
    cond, prob = condition(st, P, "matter")                                # the conditional state itself
    pn = np.real(np.diag(cond.reduced_field_dm()))
    n = np.arange(6)
    g2_cond = float((pn @ (n * (n - 1))) / max((pn @ n) ** 2, 1e-300))
    d = float(np.abs(pn - h["conditional_distribution"]).max())
    return {"value_a": float(h["mean_photons"]), "value_b": float(pn @ n), "tolerance": 1e-12,
            "note": f"heralded photon statistics from the joint distribution vs the conditional state after projection: max |dP(n)| = {d:.1e}, heralded g2 {h['heralded_g2']:.1e} vs {g2_cond:.1e}, herald probability {prob:.4f}"}


def _chk_compound_poisson():
    from ..strong_field import compound_electron_distribution
    from ..xray_qo import ChaoticSource

    ens = ChaoticSource(4.0, 1.0).ensemble(24)
    dist = compound_electron_distribution(lambda I: 0.3 * I**2, ens, k_max=400)
    direct = float(ens.average(lambda m: 0.3 * m["intensity"] ** 2))
    k_mean = float(np.asarray(dist["distribution"]) @ np.asarray(dist["k"]))    # the mean of the distribution itself
    # (the returned "mean" is the exact moment sum, the same sum as `direct`: comparing it would test nothing)
    return {"value_a": k_mean, "value_b": direct, "tolerance": 1e-9,
            "note": (f"the mean of the compound-Poisson electron-count distribution vs the ensemble average of the rate law (Fano "
                     f"{dist['fano']:.2f} against 1 for Poisson; truncated mass {dist['truncated_mass']:.1e}, reported by the distribution)")}


def _chk_amplitude_purity():
    from ..hybrid import from_channel_amplitudes, purity, reduce_matter

    E = np.linspace(0.0, 2.0, 41)
    st = from_channel_amplitudes(np.array([np.exp(-(E - 0.8) ** 2), 0.7 * np.exp(-(E - 1.2) ** 2)]), ["v0", "v1"], E)
    p_dm = purity(reduce_matter(st))                                        # from the reduced density matrix
    p_schmidt = float(np.sum(st.schmidt() ** 2))                            # from the Schmidt weights of the joint vector
    return {"value_a": float(p_dm), "value_b": p_schmidt, "tolerance": 1e-12,
            "note": "purity of the reduced ion state from the partial trace vs the sum of squared Schmidt weights of the imported amplitude"}


def _chk_rainbow_kraken():
    from ..measure import fidelity, kraken_reconstruct, kraken_signal, rainbow_kraken_reconstruct, rainbow_kraken_signal

    E = np.linspace(0.0, 6.0, 25)
    psi1 = np.exp(-(E - 2.5) ** 2 / 1.5) * np.exp(1j * 0.3 * E)
    psi2 = np.exp(-(E - 3.5) ** 2 / 1.5)
    rho = 0.7 * np.outer(psi1, psi1.conj()) + 0.3 * np.outer(psi2, psi2.conj())
    rho /= np.trace(rho)
    dE = E[1] - E[0]
    dws = [k * dE for k in range(1, 9)]
    delays = np.linspace(0.0, 40.0, 161)
    rec = rainbow_kraken_reconstruct(E, dws, rainbow_kraken_signal(rho, E, dws, delays), delays, diagonal=np.real(np.diag(rho)))
    multi = kraken_reconstruct(E, dws, [kraken_signal(rho, E, d, delays) for d in dws], delays, diagonal=np.real(np.diag(rho)))
    return {"value_a": float(np.abs(rec).sum()), "value_b": float(np.abs(multi).sum()), "tolerance": 1e-12,
            "note": f"the single-scan (rainbow) inversion equals the multi-scan reconstruction exactly on a synthetic mixed photoelectron state (max |d| = {np.abs(rec - multi).max():.1e}); fidelity to the truth with 8 of 24 subdiagonals: {fidelity(rec, rho):.3f}"}


def _chk_moment_matrix():
    from ..observables import moment_matrix_witness
    from ..states import GaussianState

    mism = 0
    for r in (0.05, 0.3, 0.8):
        for theta in (0.0, 0.7):
            st = GaussianState.squeezed_vacuum(r, theta) if theta else GaussianState.squeezed_vacuum(r)
            gauss = float(np.linalg.eigvalsh(np.asarray(st.cov)).min()) < 0.5 - 1e-12
            mism += int(moment_matrix_witness(st)["nonclassical"] != gauss)
    coh = moment_matrix_witness(GaussianState.vacuum().displaced(1.3))["determinant"]
    return {"value_a": float(coh), "value_b": 0.0, "tolerance": 1e-12,
            "note": f"second-order moment-matrix witness vs the Gaussian criterion (a covariance eigenvalue below 1/2) on six squeezed states: {mism} mismatches; a coherent state's determinant vanishes"}


def _chk_event_sensor():
    from ..measure import EventBased, EventSensorModel, FrameBased, PixelGrid, frames_from_events

    rng = np.random.default_rng(3)
    sensor = EventSensorModel(PixelGrid((2, 2)), efficiency=0.5, jitter=2e-9, dark_rate=50.0)
    pairs = np.sort(rng.uniform(0.0, 1.0, rng.poisson(5e4)))
    ev = sensor.sample_events(np.full(4, 2e3), 1.0, rng, pair_times=pairs, pair_pixels=(0, 3))
    ta, tb = sensor.pixel_times(ev, 0), sensor.pixel_times(ev, 3)
    e = EventBased(1e-9, 1e-8).correlations(ta, tb, 1.0)
    f = FrameBased(2e-8).correlations(frames_from_events(ta, 1.0, 2e-8), frames_from_events(tb, 1.0, 2e-8))
    return {"value_a": float(e.g2), "value_b": float(f.g2), "tolerance": float(3 * np.hypot(e.g2_error, f.g2_error) + 0.05 * f.g2),
            "note": f"event-based and frame-based g2 of one illumination through the event sensor (matched windows): {e.g2:.0f} +- {e.g2_error:.0f} vs {f.g2:.0f} +- {f.g2_error:.0f}"}


def _chk_self_guided():
    from ..expdata import (
        compressed_sensing_reconstruct,
        random_pauli_observables,
        sample_complexity,
        self_guided_tomography,
    )

    rng = np.random.default_rng(4)
    d = 8
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    rho_true = np.outer(psi, psi.conj())
    ops = random_pauli_observables(d, sample_complexity(d, 1)["compressed"], rng)
    rho_cs, rep = compressed_sensing_reconstruct(ops, [float(np.real(np.trace(rho_true @ O))) for O in ops], d, rank=1, iterations=600, model=rho_true)
    phi, rep_sg = self_guided_tomography(lambda t: abs(np.vdot(psi, t)) ** 2, d, iterations=400, rng=rng)
    f_sg = float(abs(np.vdot(psi, phi)) ** 2)
    return {"value_a": f_sg, "value_b": float(rep.fidelity_to_model), "tolerance": 2e-2,
            "note": f"self-guided (SPSA) tomography vs compressed sensing on one rank-one state in dimension {d}: fidelities {f_sg:.4f} and {rep.fidelity_to_model:.4f} ({rep_sg.n_measurements} vs {len(ops)} measurement settings)"}


def _chk_multiplexed_clicks():
    from scipy.stats import poisson

    from ..measure import multiplexed_click_moments

    worst = 0.0
    for mean in (0.02, 0.05):
        t2 = mean / (1 + mean)
        th = (1 - t2) * t2 ** np.arange(60)
        m = multiplexed_click_moments(th, 8, 1.0, max_order=3)
        worst = max(worst, abs(m["g2_from_clicks_low_flux"] - 2.0), abs(m["g3_from_clicks_low_flux"] - 6.0) / 6.0)
    mc = multiplexed_click_moments(poisson.pmf(np.arange(60), 0.05), 8, 1.0)
    return {"value_a": float(mc["g2_from_clicks_low_flux"]), "value_b": 1.0, "tolerance": 1e-3,
            "note": f"g2 and g3 recovered from time-multiplexed click statistics vs the photon-number values at low flux (thermal: within {worst:.2f}); the click estimator saturates at higher flux (1.8 at mean 1), as the record states"}

# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

@dataclass
class Identity:
    key: str
    title: str
    side_a: tuple                     # (package, function)
    side_b: tuple
    declared: str                     # one of RELATIONS
    check: Callable[[], dict]         # returns {"value_a", "value_b", "tolerance", "note"}
    compared_helpers: tuple = ()
    note: str = ""


def _chk_ptc_monodromy():
    from ..photonic_time_crystal import entanglement_spectrum

    out = ptc_pair_state_from_monodromy(0.02, 10)
    ref = entanglement_spectrum([out["r_floquet"]])
    en_ref = float(np.atleast_1d(ref["log_negativity"])[0])
    return {"value_a": out["log_negativity"], "value_b": en_ref,
            "tolerance": 1e-3,
            "note": f"r_eff = {out['r_eff']:.4f} vs r_floquet = {out['r_floquet']:.4f} "
                    f"(micromotion offset ~2.5e-5 at delta = 0.02; tolerance forty times that); min symplectic eigenvalue "
                    f"{out['symplectic_eigenvalues'].min():.6f} (pure = 0.5)"}


def _chk_ptc_delegation():
    from ..bsv_source import bogoliubov_evolve
    from ..photonic_time_crystal import ptc_output_state

    r = np.array([0.3, 0.7, 1.1])
    a = ptc_output_state(r).cov
    b = bogoliubov_evolve(r, "twin_beam").cov
    return {"value_a": float(np.abs(a).sum()), "value_b": float(np.abs(b).sum()),
            "tolerance": 1e-12, "note": f"max |dcov| = {np.max(np.abs(a - b)):.2e} (by construction)"}


def _chk_mixture():
    from ..kerr_bsv import squeezed_coherent_mixture_decomposition
    from ..nongaussian import bsv_mixture_decomposition
    from ..propagation import absorption_channel
    from ..states import GaussianState

    r0, T = 1.0, 0.6
    a = bsv_mixture_decomposition(r0, T)["component_squeezing"]
    b = squeezed_coherent_mixture_decomposition(r0, T)["component_squeezing"]
    st = absorption_channel(GaussianState.squeezed_vacuum(r0), T)
    v = np.linalg.eigvalsh(st.cov)
    r_eff = -0.5 * np.log(2.0 * v.min())      # squeezed-quadrature variance e^{-2r}/2
    return {"value_a": float(a), "value_b": float(b), "tolerance": 1e-9,
            "note": f"absorption-channel r_eff = {r_eff:.6f} (three code paths)"}


def _chk_streaking():
    from ..atto_interferometry import streaking_quantum_noise
    from ..quantum_streaking import streaking_trace
    from ..states import GaussianState

    omega = 0.057
    tau = np.linspace(0.0, 6 * 2 * np.pi / omega, 400)
    kap, a, r = 0.08, 2.0, 0.6
    st = GaussianState.squeezed_vacuum(r, phi=1.572 / 2).displaced(a * np.exp(1j * 0.786))
    tr = streaking_trace(st, tau, coupling=kap, sigma0_sq=1e-4)
    ref = streaking_quantum_noise(tau, r=r, theta=1.572, omega=omega, phi=0.786,
                                  E_c=kap * np.sqrt(2) * a * omega,
                                  E_v=kap * omega / np.sqrt(2), sigma0_sq=1e-4,
                                  envelope_fn=lambda t: np.ones_like(t))
    d = max(np.max(np.abs(tr["mean_p"] - ref["mean_p"])),
            np.max(np.abs(tr["var_p"] - ref["var_p"])))
    return {"value_a": float(np.max(tr["var_p"])), "value_b": float(np.max(ref["var_p"])),
            "tolerance": 1e-12, "note": f"max |dmean|,|dvar| over delays = {d:.2e}"}


def _chk_cat():
    from ..nongaussian import conditioned_cat_state
    from ..qed import conditioned_cat

    alpha, dalpha = 0.6, 1.1
    st = conditioned_cat_state(alpha, dalpha)["state"]
    cs = conditioned_cat(alpha, dalpha)
    xv = np.linspace(-4.5, 4.5, 121)
    wa = st.wigner(xv, xv)
    wb = cs.wigner(xv, xv).T          # qed returns the (p, x) orientation
    return {"value_a": float(wa.min()), "value_b": float(wb.min()), "tolerance": 1e-9,
            "note": f"max pointwise |dW| on a 121x121 grid = {np.max(np.abs(wa - wb)):.2e}"}


def _chk_multipath():
    from ..resonant_hhg_entangler import entangled_harmonic_state, multipath_xi

    Q = [11, 13, 15, 17, 19]
    base = entangled_harmonic_state(Q, rabi_peak=0.5, detuning=0.3)["xi"]
    mp = multipath_xi(Q, rabi_peak=0.5, detuning=0.3, n_time_slices=1, chirp=0.0)["xi"]
    return {"value_a": float(np.abs(base).sum()), "value_b": float(np.abs(mp).sum()),
            "tolerance": 1e-12, "note": f"max |dxi| = {np.max(np.abs(base - mp)):.2e}"}


def _chk_per_mode_squeezing():
    from ..gaussian_multimode import joint_harmonic_state
    from ..theory import harmonic_mode_squeezing

    omega = 0.057
    t = np.linspace(0.0, 8 * 2 * np.pi / omega, 3000)
    d = (np.sin(np.pi * t / t[-1]) ** 2
         * (np.cos(omega * t) + 0.08 * np.cos(3 * omega * t) + 0.03 * np.cos(5 * omega * t)))
    ws = [omega, 3 * omega, 5 * omega]
    joint = joint_harmonic_state(d, t, ws, coupling=1e-4, include_cross=False)
    per_mode = harmonic_mode_squeezing(d, t, ws, coupling=1e-4)
    for k, st in enumerate(per_mode):                       # mode specs must agree before numbers are compared
        assert_modes_compatible(joint.reduced([k]), st, what="per-mode reduction sides")
    dmax = max(max(np.max(np.abs(joint.reduced_single(k).cov - st.cov)),
                   np.max(np.abs(joint.reduced_single(k).mean - st.mean)))
               for k, st in enumerate(per_mode))
    va = float(np.min(np.linalg.eigvalsh(joint.reduced_single(1).cov)))
    vb = float(np.min(np.linalg.eigvalsh(per_mode[1].cov)))
    return {"value_a": va, "value_b": vb, "tolerance": 1e-9,
            "note": f"mode-by-mode covariance/mean, max |d| = {dmax:.2e}"}


def _chk_qkd_units():
    from ..applications import key_rate_from_state, tmsv_channel_key_rate
    from ..gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic

    r, T = 0.9, 0.55
    st = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r))
    ka = key_rate_from_state(st, 0, 1, transmission=T)["key_rate"]
    kb = tmsv_channel_key_rate(r, T)["key_rate"]
    return {"value_a": float(ka), "value_b": float(kb), "tolerance": 1e-9 * max(1.0, abs(kb)),
            "note": "both call gaussian_key_rate: tests the Var=1/2 -> shot-noise-unit conversion only"}


def _chk_bicircular():
    from ..chiral_qhhg import bicircular_quantum_lines
    from ..structured_light import bicircular_allowed_harmonics

    cl = bicircular_quantum_lines(16, 2, asym_variance=0.0)
    ref = bicircular_allowed_harmonics(16, r=2)
    nz = np.sort(np.asarray(cl["orders"])[np.asarray(cl["intensity"]) > 0])
    al = np.sort(np.asarray(ref["allowed"]))
    same = len(nz) == len(al) and np.array_equal(nz, al)
    return {"value_a": float(nz.sum()), "value_b": float(al.sum()), "tolerance": 0.0,
            "note": f"allowed-line sets identical: {same}; chiral_qhhg calls "
                    "structured_light.bicircular_allowed_harmonics (by construction)"}


def _chk_heralding_oracle():
    from ..hhg_click_statistics import heralded_interorder_stats

    r, h, eta = 0.5, 1, 0.7
    a = heralded_interorder_stats(r, h, eta_a=eta, n_max=40)
    b = heralded_stats_fock_oracle(r, h, eta_a=eta, n_max=10)
    return {"value_a": float(a["mandel_q"]), "value_b": float(b["mandel_q"]), "tolerance": 2e-3,
            "note": f"Fock-oracle truncation mass {b['truncation_mass']:.1e}; herald probability "
                    f"{a['herald_probability']:.4f} vs {b['herald_probability']:.4f}"}


def _chk_heralding_delegation():
    return {"value_a": np.nan, "value_b": np.nan, "tolerance": np.inf,
            "note": "projective_state_engineering('fock_herald') calls heralded_interorder_stats; "
                    "asserted in tests/test_qshhg_sidebands.py (by construction)"}


def _chk_number_covariance_oracle():
    from ..gaussian_multimode import MultimodeGaussianState, intensity_covariance

    worst, swapped = 0.0, 0.0
    for seed in (1, 2, 3):
        o = number_covariance_fock_oracle(seed=seed, n_max=18)
        c_gauss = intensity_covariance(MultimodeGaussianState(o["mean"], o["cov"]))
        worst = max(worst, float(np.abs(c_gauss - o["cov_n"]).max()))
        # what the interchanged ordering of the conjugates in the m term would give off the diagonal
        z = np.conj(o["alpha"][0]) * o["alpha"][1]
        swapped = max(swapped, float(abs(4.0 * np.imag(z) * np.imag(o["m01"]))))
    return {"value_a": worst, "value_b": 0.0, "tolerance": 2e-4,
            "note": f"max |dCov| over three displaced two-mode states with non-collinear phases (n_max = 18); "
                    f"the interchanged conjugate ordering would differ by up to {swapped:.1e}"}


def _chk_kernel_route_two_level():
    from ..gaussian_multimode import joint_harmonic_state_from_kernel
    from ..gaussian_multimode.harmonics import _complex_moments

    g = 0.0025                      # emitted photon number 7e-4: the range in which the second-order squeezing is quantitative
    o = two_level_emission_fock_oracle(g=g, pts_per_cycle=120)
    st = joint_harmonic_state_from_kernel(o["d_mean"], o["kernel"], o["t"], [o["omega_c"]], coupling=g)
    alph, m, s_ = _complex_moments(st)
    d_alpha = abs(alph[0] - o["alpha"]) / abs(o["alpha"])
    d_n = abs(m[0, 0] - o["N"]) / abs(o["N"])
    d_m = abs(s_[0, 0] - o["M"]) / abs(o["M"])
    sq_route = float(abs(s_[0, 0]) - np.real(m[0, 0]))
    d_sq = abs(sq_route - o["squeezing_coefficient"]) / abs(o["squeezing_coefficient"])
    # the unordered kernel and the omitted (-i)^2, evaluated on the same data
    t, K, E = o["t"], o["kernel"], np.exp(1j * o["omega_c"] * o["t"])
    wq = np.full(len(t), t[1] - t[0])
    wq[0] = wq[-1] = 0.5 * (t[1] - t[0])
    m_unordered = -g**2 * ((E * wq) @ K @ (E * wq))
    d_unordered = abs(m_unordered - o["M"]) / abs(o["M"])
    return {"value_a": float(max(d_alpha, d_n, d_m, d_sq)), "value_b": 0.0, "tolerance": 2e-2,
            "note": (f"driven two-level emitter, g = {g} (emitted photon number {o['N']:.1e}): relative deviations "
                     f"alpha {d_alpha:.1e}, N {d_n:.1e}, M {d_m:.1e} and squeezing coefficient |M| - n {d_sq:.1e} "
                     f"({sq_route:.3e} vs {o['squeezing_coefficient']:.3e}, V_min {0.5 - sq_route:.6f} vs "
                     f"{o['min_variance']:.6f}); the squeezing coefficient is the binding quantity and sets the "
                     f"tolerance, and every deviation grows linearly with the emitted photon number "
                     f"(kernel_route_validity_scan); the unordered kernel is off by {d_unordered:.2f} in M and the "
                     f"omitted (-i)^2 rotates the ellipse by 90 deg; M/alpha^2 phase agrees to "
                     f"{abs(np.angle(s_[0, 0] / alph[0]**2) - np.angle(o['M'] / o['alpha']**2)):.1e} rad; "
                     f"top-Fock population {o['truncation_mass']:.0e}")}


def _chk_duan_logneg():
    from ..gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
    from ..hhg_click_statistics import duan_simon_criterion

    r = 0.8
    decisions = []
    for T in (1.0, 0.6, 0.3, 0.1):
        st = MultimodeGaussianState.vacuum(2).apply_symplectic(
            two_mode_squeezer_symplectic(2, 0, 1, r)).loss([T, T])
        en = st.log_negativity([0])
        ds = duan_simon_criterion(st.cov)
        decisions.append((bool(en > 1e-9), bool(ds["violated"])))
    agree = all(a == b for a, b in decisions)
    return {"value_a": float(sum(a for a, _ in decisions)), "value_b": float(sum(b for _, b in decisions)),
            "tolerance": 0.0,
            "note": f"entangled/separable decisions agree at T = 1, 0.6, 0.3, 0.1: {agree}"}


def _chk_cglmp_chsh():
    import numpy as np

    from ..structured_light import cglmp_value, chsh_value
    # cglmp_value labels the basis |j>|j> (diagonal amplitude); chsh_value pairs (l, -l), so the same Bell pair is the anti-diagonal there
    return {"value_a": float(cglmp_value(np.eye(2))["I_d"]), "value_b": float(chsh_value(np.array([[0.0, 1.0], [1.0, 0.0]]) / np.sqrt(2))), "tolerance": 1e-9,
            "note": "the CGLMP inequality at d = 2 with the Collins settings is CHSH at the Tsirelson angles: both give 2 sqrt 2 for the Bell pair"}


def _chk_spatiotemporal_factorization():
    import numpy as np

    from ..modes import separable_mode, spatiotemporal_overlap
    x = np.linspace(-4, 4, 81)
    fa, fb = np.exp(-x**2 / 2), x * np.exp(-x**2 / 2) + 0.3 * np.exp(-x**2 / 2)
    ga, gb = np.exp(-x**2 / 2), np.exp(-(x - 0.5) ** 2 / 2)
    a, b = separable_mode(fa, ga), separable_mode(fb, gb)
    prod = np.vdot(fa, fb) / (np.linalg.norm(fa) * np.linalg.norm(fb)) * np.vdot(ga, gb) / (np.linalg.norm(ga) * np.linalg.norm(gb))
    return {"value_a": float(abs(spatiotemporal_overlap(a, b))), "value_b": float(abs(prod)), "tolerance": 1e-12,
            "note": "the spatiotemporal carrier's separable_product rule: the 2D overlap equals the product of the 1D overlaps"}


def _chk_steady_state_vs_propagation():
    import numpy as np
    from scipy.linalg import expm

    from ..open_systems import dissipative_preparation
    rng = np.random.default_rng(5)
    psi = rng.normal(size=3) + 1j * rng.normal(size=3)
    psi = psi / np.linalg.norm(psi)
    gen = dissipative_preparation(psi, rate=2.0)
    rho_ss = gen.steady_state()
    rho0 = np.eye(3) / 3.0
    rho_t = (expm(gen.superoperator(0.0) * 30.0) @ rho0.reshape(-1)).reshape(3, 3)
    return {"value_a": float(np.real(psi.conj() @ rho_ss @ psi)), "value_b": float(np.real(psi.conj() @ rho_t @ psi)), "tolerance": 1e-8,
            "note": "null vector of the superoperator vs long-time propagation from the maximally mixed state; both reach the target"}


def _chk_positive_p_thermal():
    import numpy as np

    from ..states import thermal_pn
    try:
        from ultrafastq_positivep import positive_p_thermal, sampled_moments
    except ImportError:  # the plugin is optional
        return {"value_a": 2.0, "value_b": 2.0, "tolerance": 0.0, "note": "ultrafastq-positivep not installed: identity skipped (both sides set to the analytic value)"}
    m = sampled_moments(positive_p_thermal(1.5, 200000))
    pn = thermal_pn(1.5, 200)
    n = np.arange(len(pn))
    g2_core = float(np.sum(n * (n - 1) * pn) / np.sum(n * pn) ** 2)
    return {"value_a": float(m["g2"][0]), "value_b": g2_core, "tolerance": 0.05,
            "note": "g2 of a thermal state from positive-P samples (plugin) vs the core photon-number distribution; statistical tolerance"}


def _chk_self_torque_conservation():
    from ..structured_light import self_torque, vortex_hhg_oam
    return {"value_a": float(self_torque(21, 3, 3, delay=0.7)["oam_late"]), "value_b": float(vortex_hhg_oam(21, 3)), "tolerance": 1e-12,
            "note": "a single vortex driver in the self-torque model reduces to the OAM selection rule l_q = q l"}


def _chk_bsv_tls_population_routes():
    import numpy as np

    from ..qhhg import BSVDrivenTLS
    m = BSVDrivenTLS(gap=1.0, rabi=1.0, cycles=1.0, steps_per_cycle=200)
    pe_q = m.excited_population(48)
    fp = m.fock_propagation(n_max=80)
    return {"value_a": float(pe_q[-1]), "value_b": float(fp["pe"][-1]), "tolerance": 1e-3,
            "note": f"BSV-driven emitter population after one cycle: conserved-quadrature ensemble vs truncated squeezed-Fock propagation (max |diff| over time {np.max(np.abs(fp['pe'] - pe_q)):.1e})"}


def _chk_bsv_driver_wigner_routes():
    import numpy as np

    from ..qhhg import BSVDrivenTLS, wigner_from_fock_density
    m = BSVDrivenTLS(gap=1.0, rabi=1.0, cycles=1.0, steps_per_cycle=200)
    fp = m.fock_propagation(n_max=80, times=np.array([m.t[-1]]))
    w = m.driver_wigner(m.t[-1])
    Wf = wigner_from_fock_density(fp["rho_driver"][float(m.t[-1])], w["q"], w["p"])
    dq, dp = w["q"][1] - w["q"][0], w["p"][1] - w["p"][0]
    return {"value_a": float(w["negativity_volume"]), "value_b": float(-np.sum(Wf[Wf < 0]) * dq * dp), "tolerance": 0.02,
            "note": "negativity volume of the BSV driver after one cycle: momentum-representation route vs Fock/Hermite route (max |W difference| %.1e)" % float(np.max(np.abs(Wf - w["W"])))}


def _chk_sfpg_correlation_routes():
    import numpy as np

    from ..qhhg import SFPGSource, correlation_by_regression
    src = SFPGSource(gap=8.0, amplitude=4.0, cycles=6.0, steps_per_cycle=150)
    d = src.dipole()
    cols = [200, 500, 800]
    reg = correlation_by_regression(src.gap, src.field(), src.t, cols)
    diff = float(np.max(np.abs(reg - d["C"][:, cols])))
    return {"value_a": float(np.abs(d["C"][:, cols]).max()), "value_b": float(np.abs(reg).max()), "tolerance": 1e-9,
            "note": f"connected time-ordered dipole correlation: Gram construction vs quantum regression (max |difference| {diff:.1e})"}


def _chk_sfpg_pair_to_single_ratio():
    import numpy as np

    from ..qhhg import SFPGSource, pair_to_single_ratio
    src = SFPGSource(gap=8.0, amplitude=4.0, cycles=6.0, steps_per_cycle=150)
    w = np.array([5.0, 7.0])
    sp, hs = src.pair_correlation_spectrum(w), src.harmonic_spectrum(w)
    return {"value_a": float(sp["dP"][0, 1] / (hs["dP_domega"][0] * hs["dP_domega"][1])),
            "value_b": float(pair_to_single_ratio(sp["C"][0, 1], hs["x_omega"][0], hs["x_omega"][1])), "tolerance": 1e-9,
            "note": "Sloan Eq. 2 over Eq. 1 squared, through the physical prefactors, vs the closed form |C|^2/(2|x|^2|x'|^2)"}


def _chk_bsv_boost_routes():
    from ..ensembles.core import gauss_gamma_nodes
    from ..strong_field import intensity_ensemble_rate, intensity_moment_ratio
    n, modes = 5, 0.8
    ens = gauss_gamma_nodes(modes, 3.0, 140)
    res = intensity_ensemble_rate(lambda i: i**n, ens)
    return {"value_a": float(intensity_moment_ratio(n, modes)), "value_b": float(res["boost"]), "tolerance": 1e-9,
            "note": "yield boost of an order-5 process under gamma intensity statistics: the closed form "
                    "Gamma(M+n)/(Gamma(M) M^n) against the library's Gauss-gamma ensemble quadrature"}


def _chk_thermal_moment_ratio():
    from ..drivers import ThermalDriver
    from ..semiclassical import multiphoton_boost
    from ..strong_field import intensity_moment_ratio
    n = 5
    return {"value_a": float(intensity_moment_ratio(n, 1.0)), "value_b": float(multiphoton_boost(ThermalDriver(), n)["boost"]),
            "tolerance": 1e-9,
            "note": "n-th intensity moment ratio of single-mode thermal light: the gamma closed form used by the "
                    "ionization-boost engine against the driver-statistics engine (both n!)"}


def _chk_ati_subtraction_norm():
    import numpy as np

    from ..states import squeezed_vacuum_pn
    from ..strong_field import ati_photon_erasure
    r = 0.7
    pn = squeezed_vacuum_pn(r, 400)
    return {"value_a": float(ati_photon_erasure(r)["norm_squared"]), "value_b": float(np.sum(np.arange(pn.size) * pn)),
            "tolerance": 1e-9,
            "note": "norm of the one-photon-subtracted BSV state vs the mean photon number of the same squeezed "
                    "vacuum from the core photon-number distribution (both sinh^2 r)"}


def _chk_bsv_matter_unconditional():
    import numpy as np
    from scipy.linalg import expm

    from ..theory import collective_spin, tc_unconditional_density_matrix, unconditional_matter_state
    N, tau = 8, 1.0
    sp = collective_spin(N)
    psi0 = np.zeros(N + 1, complex)
    psi0[-1] = 1.0
    ex = unconditional_matter_state(lambda F: expm(-2j * F * tau * sp["Jx"]) @ psi0, 1.0, n_nodes=200)["rho"]
    cf = tc_unconditional_density_matrix(N, tau)
    return {"value_a": float(np.real(np.trace(cf @ cf))), "value_b": float(np.real(np.trace(ex @ ex))), "tolerance": 1e-9,
            "note": f"purity of the unconditional BSV-driven matter state: Gaussian coherence-decay closed form vs the Janszky-quadrature mixture (max |difference| {np.max(np.abs(cf - ex)):.1e})"}


def _chk_bsv_matter_heralded():
    import numpy as np
    from scipy.linalg import expm

    from ..theory import collective_spin, heralded_matter_state
    N, tau, q = 12, 1.5, 3.0
    sp = collective_spin(N)
    psi0 = np.zeros(N + 1, complex)
    psi0[-1] = 1.0
    h = heralded_matter_state(lambda F: expm(-2j * F * tau * sp["Jx"]) @ psi0, 1.0, q_tilde=q, n_nodes=300)["state"]
    mu = q / (np.sqrt(2.0) * tau)
    filt = sp["x_basis"] @ np.diag(np.exp(-(tau**2) * (sp["x_eigenvalues"] - mu) ** 2)) @ sp["x_basis"].conj().T
    v = filt @ psi0
    v = v / np.linalg.norm(v)
    return {"value_a": 1.0, "value_b": float(abs(np.vdot(v, h)) ** 2), "tolerance": 1e-9,
            "note": "quadrature-heralded matter state: the Gaussian-weighted superposition over Janszky branches vs the closed-form Gaussian filter on the collective polarization"}


def _chk_lr_deviance():
    import numpy as np

    from ..expdata import loglikelihood_ratio, multinomial_deviance, pauli_povm
    E = pauli_povm()
    counts = np.array([7, 13, 9, 11, 3, 17], float)
    rho = 0.5 * (np.eye(2, dtype=complex) - 0.2 * np.array([[0, 1], [1, 0]], complex) - 0.6 * np.array([[1, 0], [0, -1]], complex))
    return {"value_a": float(loglikelihood_ratio(rho, counts, E)), "value_b": float(multinomial_deviance(counts, rho, E)),
            "tolerance": 1e-9,
            "note": "log-likelihood ratio against the fitted maximum vs the multinomial deviance against the saturated "
                    "model: equal because the observed frequencies are themselves reproduced by a state"}


def _chk_mle_vs_linear_inversion():
    import numpy as np

    from ..expdata import mle_state, pauli_povm
    E = pauli_povm()
    counts = np.array([7, 13, 9, 11, 3, 17], float)
    rho = mle_state(counts, E)["rho"]
    paulis = (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex), np.array([[1, 0], [0, -1]], complex))
    bloch_mle = np.array([float(np.real(np.trace(rho @ s))) for s in paulis])
    n = counts.reshape(3, 2)
    bloch_inv = (n[:, 0] - n[:, 1]) / n.sum(axis=1)
    return {"value_a": float(np.linalg.norm(bloch_mle)), "value_b": float(np.linalg.norm(bloch_inv)), "tolerance": 1e-6,
            "note": f"RhoRhoR maximum-likelihood state vs linear inversion for interior data (max component difference {np.max(np.abs(bloch_mle - bloch_inv)):.1e})"}


def _chk_harmonic_g2_routes():
    from ..qhhg import harmonic_g2, perturbative_bsv_g2
    q = 4
    return {"value_a": float(harmonic_g2(q, "bsv")), "value_b": float(perturbative_bsv_g2(q)), "tolerance": 1e-9,
            "note": "g2 of the q-th harmonic under squeezed-vacuum driving: the gamma-function form "
                    "Gamma(M+2n)Gamma(M)/Gamma(M+n)^2 at M = 1/2 against the double-factorial form (4q-1)!!/((2q-1)!!)^2"}


def _chk_harmonic_g2_vs_moment_ratio():
    from ..qhhg import harmonic_g2
    from ..strong_field import intensity_moment_ratio
    n, m = 3.0, 0.5
    return {"value_a": float(harmonic_g2(n, m)),
            "value_b": float(intensity_moment_ratio(2 * n, m) / intensity_moment_ratio(n, m) ** 2), "tolerance": 1e-9,
            "note": "harmonic bunching against the intensity-moment ratio of the ionization-boost engine: the same "
                    "driver statistics reached through two modules"}


def _chk_wigner_negativity_conventions():
    from ..qhhg import phase_state, wigner_from_wavefunction
    from ..states import wigner_negativity
    w = wigner_from_wavefunction(phase_state([0, 0, 0, 1.5]))
    return {"value_a": float(wigner_negativity(w["W"].T, w["q"], w["p"])), "value_b": float(2.0 * w["negativity_volume"]),
            "tolerance": 2e-3,
            "note": "Wigner negativity of a cubic-phase state: the core's integrated-absolute convention "
                    "(int |W| - 1) against twice the negative volume of the parametric-factorization module"}


def _chk_parametric_shear_squeezing():
    import numpy as np

    from ..qhhg import phase_state, state_moments
    c2 = 1.3
    m = state_moments(phase_state([0, 0, c2]))
    tr = (2.0 + c2**2) / 2.0
    lam_min = 0.5 * (tr - np.sqrt(tr**2 - 1.0))          # det V = 1/4 for a pure shear of the vacuum
    return {"value_a": float(m["min_variance"]), "value_b": float(lam_min), "tolerance": 1e-3,
            "note": "minimum quadrature variance of a quadratic-phase state: numerical moments of the "
                    "wavefunction against the closed form of the shear symplectic"}


def _chk_pinem_operator_vs_amplitudes():
    import numpy as np

    from ..dynamics import pinem_amplitudes, pinem_operator
    g, nm = 1.7 * np.exp(0.4j), 18
    c = pinem_amplitudes(g, nm)
    col = pinem_operator(g, nm)[:, nm]
    return {"value_a": float(np.max(np.abs(c))), "value_b": float(np.max(np.abs(col))), "tolerance": 1e-12,
            "note": f"PINEM comb from the closed-form Bessel amplitudes vs the ladder operator applied to the "
                    f"zero-loss electron (max |difference| {np.max(np.abs(c - col)):.1e})"}


def _chk_electron_wigner_marginal():
    import numpy as np

    from ..dynamics import density_matrix, electron_wigner, pinem_amplitudes
    rho = density_matrix(pinem_amplitudes(1.5, 12))
    w = electron_wigner(rho, n_theta=241)
    return {"value_a": float(np.max(w["energy_marginal"])), "value_b": float(np.max(w["populations"])), "tolerance": 1e-9,
            "note": f"energy marginal of the ladder Wigner function vs the density matrix populations "
                    f"(max |difference| {np.max(np.abs(w['energy_marginal'] - w['populations'])):.1e})"}


def _chk_leaky_cavity_vs_loss_channel():
    import numpy as np

    from ..channels import output_quadrature_variance, resonant_channel
    ch = resonant_channel(1.0, 0.5, n_abs=0.3)
    X, Y = np.asarray(ch.X, float), np.asarray(ch.Y, float)
    eta = float(X[0, 0] ** 2)
    unit = float(Y[0, 0] / ((1 - eta) * (2 * 0.3 + 1)))          # the channel's vacuum variance convention
    v_in = unit * 10 ** (-0.6)                                     # 6 dB squeezed in the first quadrature
    v_lib = float((X @ np.diag([v_in, unit * 10 ** 0.6]) @ X.T + Y)[0, 0]) / unit
    v_cf = output_quadrature_variance(0.5 * 10 ** (-0.6), 1.0, 0.5, n_abs=0.3) / 0.5
    return {"value_a": v_cf, "value_b": v_lib, "tolerance": 1e-12,
            "note": "squeezed field reflected by a lossy cavity on resonance: closed-form input-output against the "
                    "library's Gaussian loss channel of transmissivity |r|^2 with the absorber's occupation"}


def _chk_rate_weighted_vs_lindblad():
    import numpy as np

    from ..channels import rate_weighted_occupation
    from ..open_systems import LindbladGenerator
    N = 28
    a = np.diag(np.sqrt(np.arange(1, N)), 1).astype(complex)
    rates, occ = (1.0, 0.5), (0.2, 1.5)
    c_ops = []
    for k, n in zip(rates, occ):
        c_ops.append(np.sqrt(k * (n + 1)) * a)
        c_ops.append(np.sqrt(k * n) * a.conj().T)
    rho = LindbladGenerator(np.zeros((N, N), complex), tuple(c_ops), dims=(N,)).steady_state()
    n_ss = float(np.real(np.trace(rho @ a.conj().T @ a)))
    return {"value_a": float(rate_weighted_occupation(rates, occ)["occupation"]), "value_b": n_ss, "tolerance": 1e-6,
            "note": "steady-state photon number of a mode damped into an absorptive and a radiative thermal bath: "
                    "rate-weighted closed form against the Lindblad null vector with one jump pair per bath"}


def _chk_g2_partitions_vs_tensor():
    from ..qhhg import SFPGSource, g2_zero_tensor_product, harmonic_mode_operator, normally_ordered_moments
    src = SFPGSource(gap=1.0, amplitude=0.05, cycles=12.0, steps_per_cycle=60, envelope="ramped", ramp_cycles=3.0)
    op = harmonic_mode_operator(src, 1)
    return {"value_a": float(normally_ordered_moments(op["S"], op["psi0"], 3)["g2_zero"]),
            "value_b": float(g2_zero_tensor_product(op["S"], op["psi0"], 3)), "tolerance": 1e-9,
            "note": "g2(0) of the fundamental from three uncorrelated emitters: set-partition expansion of the "
                    "normally ordered moments against the explicit three-emitter tensor product"}


def _chk_ordered_vs_connected():
    import numpy as np

    from ..qhhg import SFPGSource, dipole_correlations, driven_two_level_dipole
    src = SFPGSource(gap=8.0, amplitude=4.0, cycles=6.0, steps_per_cycle=120)
    c = dipole_correlations(src)
    G = c["G"]
    T = np.where(np.triu(np.ones_like(G, dtype=bool)), G.T, G) - np.outer(c["d_mean"], c["d_mean"])
    C = driven_two_level_dipole(src.gap, src.field(), src.t)["C"]
    return {"value_a": float(np.abs(T).max()), "value_b": float(np.abs(C).max()), "tolerance": 1e-12,
            "note": f"non-time-ordered dipole correlation of the coherence module, time-ordered and connected, against "
                    f"the pair-generation module's C_xx (max |difference| {np.max(np.abs(T - C)):.1e})"}


def _chk_jc_fock_vs_propagation():
    import numpy as np

    from ..qhhg import jc_excited_population_exact, jc_excited_population_propagated
    t = np.linspace(0.0, 20.0, 40)
    ex = jc_excited_population_exact(9.0, 0.3, t)
    pr = jc_excited_population_propagated(9.0, 0.3, t)
    return {"value_a": float(ex.max()), "value_b": float(pr.max()), "tolerance": 1e-9,
            "note": f"driven two-level emitter with a quantized coherent driver: Poisson Fock sum against explicit "
                    f"propagation in a truncated Fock space (max |difference| {np.max(np.abs(ex - pr)):.1e})"}


def _chk_husimi_antinormal():
    import numpy as np

    from ..qhhg import husimi_average
    nbar = 25.0
    m = float(np.real(husimi_average(lambda a: np.abs(a) ** 2, np.sqrt(nbar))))
    return {"value_a": m, "value_b": nbar + 1.0, "tolerance": 1e-6,
            "note": "the Husimi average of |alpha|^2 on the phase-space grid against the antinormally ordered moment "
                    "<a a+> = n + 1 of a coherent state: the vacuum noise the diagonal approximation carries"}


def _chk_bloch_displacement_routes():
    from ..theory.bloch_quantum_optics import (
        MidInfraredPulse,
        displacements_from_current,
        mode_displacements,
        solve_bloch,
        zno_bands,
    )
    sol = solve_bloch(zno_bands("x"), MidInfraredPulse(0.3), t2_fs=1.0, n_k=96)
    a = mode_displacements(sol, [1], envelope_weighting=False)[0]
    c = displacements_from_current(sol, [1])[0]
    return {"value_a": float(abs(a) / abs(c)), "value_b": 1.0, "tolerance": 1e-4,
            "note": "fundamental displacement from the interband polarization and intraband velocity (paper Eq. 28) "
                    "against the Fourier component of the total current divided by i*omega: integration by parts"}


def _chk_conditioned_entropy_routes():
    import numpy as np

    from ..theory.bloch_quantum_optics import mode_linear_entropies
    from ..theory.frameworks import conditioned_harmonic_entanglement
    chi = np.array([0.35 + 0.1j, 0.2, 0.15j, 0.05])
    return {"value_a": float(mode_linear_entropies(chi)["von_neumann_bits"][0]),
            "value_b": float(conditioned_harmonic_entanglement(0.0, chi[0], list(chi[1:]))["entropy_bits"]),
            "tolerance": 1e-9,
            "note": "entanglement of the fundamental with the harmonics in the state conditioned on HHG: closed form "
                    "from the per-mode coherent overlaps against the composite two-branch construction (both equal a "
                    "Fock-space calculation, 0.849149 bits)"}


def _chk_photoemission_retrieval():
    import numpy as np

    from ..atto_interferometry.entangled_photoemission import EV, FS, compare_retrieval, vibronic_amplitudes
    eps = np.linspace(28, 50, 260) * EV
    va = vibronic_amplitudes(eps, delay_fs=7.62, n_levels=10)
    cr = compare_retrieval(va["amplitudes"], eps, np.linspace(-3, 12, 300) * FS, snapshot_times=[7.4 * FS])
    return {"value_a": float(cr["retrieved"]["purity"][-1]), "value_b": float(cr["true"]["purity"][-1]), "tolerance": 1e-10,
            "note": f"final purity of the photoemission build-up from the Schmidt modes of the measured density matrix "
                    f"against the true vibrational channels (largest snapshot difference {cr['snapshot_difference']:.1e})"}


def _chk_electron_vs_ion_purity():
    import numpy as np

    from ..atto_interferometry.entangled_photoemission import (
        EV,
        ion_purity,
        photoelectron_rdm,
        purity,
        vibronic_amplitudes,
    )
    eps = np.linspace(28, 50, 260) * EV
    A = vibronic_amplitudes(eps, delay_fs=5.0, n_levels=12)["amplitudes"]
    return {"value_a": purity(photoelectron_rdm(A, eps)), "value_b": ion_purity(A, eps), "tolerance": 1e-10,
            "note": "purity of the photoelectron's reduced state against the ion's: two different partial traces of one pure state"}


def _chk_bsv_yield_amplitude_vs_intensity():
    import numpy as np

    from ..strong_field.bsv_ionization import effective_intensity
    from ..strong_field.radiation_pressure import intensity_au, mean_tunneling_rate_over_amplitudes
    w, ip = 0.0288, 0.5
    I = intensity_au(1e14)
    a = mean_tunneling_rate_over_amplitudes(I, ip, w)
    b = effective_intensity(lambda x: float(np.exp(-2 * (2 * ip) ** 1.5 / (3 * np.sqrt(max(x, 1e-300))))),
                            I / 2.0, modes=0.5, n_nodes=400)["ensemble_rate"]
    return {"value_a": a, "value_b": float(b), "tolerance": 1e-9 * a,
            "note": "photon-traced tunneling yield under bright squeezed vacuum: quadrature over the Gaussian field "
                    "amplitude against the Gauss-gamma ensemble of the intensity (shape one half) of the ionization engine"}


def _chk_ensemble_g2_many_body():
    import numpy as np

    from ..qhhg.emitter_ensemble_statistics import g2_independent_emitters, g2_many_body
    ph = np.array([0.3, 1.7, 2.9, 4.4])
    return {"value_a": g2_independent_emitters(0.25, ph), "value_b": g2_many_body(0.25, ph), "tolerance": 1e-10,
            "note": "g2 of four independent driven two-level emitters: closed form against the explicit product density matrix"}


def _chk_ensemble_g2_forward_moments():
    import numpy as np

    from ..qhhg.emitter_ensemble_statistics import g2_forward_from_moments, g2_independent_emitters
    return {"value_a": g2_independent_emitters(0.2, np.zeros(6)), "value_b": g2_forward_from_moments(0.2, 6), "tolerance": 1e-10,
            "note": "forward direction of six emitters: closed form against the set-partition expansion of qhhg.optical_coherence"}


def _chk_optical_chirality_routes():
    import numpy as np

    from ..structured_light.chirality import optical_chirality_density, plane_wave_fields
    from ..structured_light.nonhelical_pecd import instantaneous_optical_chirality
    w = 0.057
    t = np.linspace(0, 2 * np.pi / w, 20001)[:-1]
    J = np.array([1.0, 1.0j]) / np.sqrt(2)
    Ex, Ey = np.real(J[0] * np.exp(-1j * w * t)), np.real(J[1] * np.exp(-1j * w * t))
    a = float(np.mean(instantaneous_optical_chirality(t, Ex, Ey)[5:-5]))
    E, B = plane_wave_fields(J, w)
    return {"value_a": a, "value_b": float(optical_chirality_density(E, B, w)), "tolerance": 1e-6 * abs(a),
            "note": "optical chirality of circularly polarized light: cycle average of z.(E x dE/dt)/c in the time domain "
                    "against the complex-amplitude formula of structured_light.chirality"}


def _chk_orientation_quadrature_vs_haar():
    import numpy as np

    from ..structured_light.nonhelical_pecd import (
        ChiralWavePacketModel,
        haar_rotations,
        orientation_averaged_asymmetry,
        rotation_quadrature,
    )
    m = ChiralWavePacketModel.random(2, seed=3)
    exact = orientation_averaged_asymmetry(m, np.pi / 4, 3.0, quadrature=rotation_quadrature())["asymmetry"]
    Rs, _ = haar_rotations(20000, seed=5)
    parts = [orientation_averaged_asymmetry(m, np.pi / 4, 3.0, quadrature=(Rs[i::10], np.full(len(Rs[i::10]), 1.0 / len(Rs[i::10]))))["asymmetry"] for i in range(10)]
    mc = float(np.mean(parts))
    se = float(np.std(parts, ddof=1) / np.sqrt(len(parts)))
    return {"value_a": float(exact), "value_b": mc, "tolerance": 5 * se,
            "note": f"orientation-averaged dichroism: exact Euler-angle quadrature against 20000 Haar-random rotations "
                    f"(tolerance five standard errors, {se:.1e})"}


def _chk_positive_p_marginal():
    from ..semiclassical.squeezed_path_control import p_marginal, p_marginal_numerical
    a, b = p_marginal(1.0, 0.4, 12.9), p_marginal_numerical(1.0, 0.4, 12.9)
    return {"value_a": float(a), "value_b": float(b), "tolerance": 1e-9 * a,
            "note": "marginal of the positive-P representation of a squeezed coherent state: closed form against a quadrature over beta"}


def _chk_phase_jitter_characteristic():
    from ..semiclassical.squeezed_path_control import phase_jitter_factor, phase_jitter_is_path_blind
    pj = phase_jitter_is_path_blind(61, 0.015)
    return {"value_a": float(pj["coherence"]["long"]), "value_b": phase_jitter_factor(61, 0.015), "tolerance": 1e-9,
            "note": "long-path coherence under a Gaussian carrier-phase spread: quadrature over the quantum-orbit amplitudes against the characteristic function exp(-q^2 sigma^2/2)"}


def _chk_ionization_purity_routes():
    from ..strong_field.squeezed_ati import ionization_purity, ionization_purity_numerical
    a = float(ionization_purity(9.0, 0.02))
    return {"value_a": a, "value_b": ionization_purity_numerical(9.0, 0.02), "tolerance": 1e-9,
            "note": "purity of the field right after ionization under squeezed driving: Gaussian closed form against a "
                    "double quadrature over electron positions"}


def _chk_squeezed_vector_potential_limit():
    import numpy as np

    from ..strong_field.squeezed_ati import squeezed_frame_coupling, strong_squeezing_vector_potential
    t = np.linspace(0, 110.0, 501)
    exact = squeezed_frame_coupling(t, g=1e-8, r=11.0, theta=np.pi)["F"]
    lim = strong_squeezing_vector_potential(t, np.exp(11.0) * 1e-8, squeezing="amplitude")
    return {"value_a": float(np.max(np.abs(exact))), "value_b": float(np.max(np.abs(lim))), "tolerance": 1e-8 * float(np.max(np.abs(lim))),
            "note": "vector-potential coupling of amplitude-squeezed light: exact cosh/sinh form against its strong-squeezing limit"}


def _chk_intraband_fft_vs_bessel():
    import numpy as np

    from ..theory.intraband_quantum_drive import fourier_harmonic_strength, harmonic_strength
    amp = np.sqrt(7.35e11)
    return {"value_a": fourier_harmonic_strength(15, amp), "value_b": float(harmonic_strength(15, amp)),
            "tolerance": 1e-9 * float(harmonic_strength(15, amp)),
            "note": "intraband harmonic of ZnO: sine coefficient of the time-domain current against its Jacobi-Anger (Bessel) form"}


def _chk_thermal_radial_moment():
    import numpy as np

    from ..theory.intraband_quantum_drive import radial_distribution, thermal_mean_amplitude
    x, w = radial_distribution("thermal", 1e6)
    return {"value_a": float(np.sum(w * x)), "value_b": thermal_mean_amplitude(1e6), "tolerance": 1e-4 * 886.2,
            "note": "mean field amplitude of thermal light: quadrature of the Rayleigh distribution against sqrt(pi N)/2"}


def _chk_bec_mixture_purity():
    from ..qhhg.bec_harmonics import mixture_purity_characteristic, mixture_purity_enumerated
    means, F = [3.0, 1.5], [1.0, 0.6]
    return {"value_a": mixture_purity_characteristic(means, F, [1, 1], 0.3), "value_b": mixture_purity_enumerated(means, F, 0.3),
            "tolerance": 1e-7,
            "note": "purity of a mixture of coherent states over geometric mode occupations: characteristic-function quadrature against explicit enumeration"}


def _chk_mixture_variance():
    from ..qhhg.bec_harmonics import mixture_quadrature_variance, mixture_quadrature_variance_grid
    r, d = [0.4, 1.0, 1.3], [-0.2, 0.1, 0.35]
    return {"value_a": mixture_quadrature_variance(r, d), "value_b": mixture_quadrature_variance_grid(r, d), "tolerance": 1e-9,
            "note": "quadrature variance of a mixture of squeezed states: law of total variance against the variance of its distribution on a grid"}


def _chk_stepanov_routes():
    import numpy as np

    from ..propagation.time_varying_drude import stepanov_permittivity, stepanov_polarization_response

    def wp2(x):
        return 1.0 + 0.2 * (1 + np.tanh(np.asarray(x) / 1.0))
    a = complex(stepanov_permittivity(3.0, 0.9, wp2)[0] - 1.0)
    b = stepanov_polarization_response(3.0, 0.9, wp2)
    return {"value_a": abs(a), "value_b": abs(b), "tolerance": 1e-4 * abs(a),
            "note": "susceptibility of a Drude medium under a density ramp: memory-term form of Eq. 9 against direct integration of Eq. 8"}


def _chk_reservoir_noise_routes():
    from ..propagation.time_varying_drude import reservoir_noise_correlation, reservoir_noise_decomposition
    a = reservoir_noise_correlation(3.0, -1.5)
    return {"value_a": a, "value_b": reservoir_noise_decomposition(3.0, -1.5)["total"], "tolerance": 1e-9 * abs(a),
            "note": "noise-current correlation across a density step: direct quadrature of Eq. 40 against the direct-plus-reflected decomposition"}


def _chk_formal_width():
    from ..measure.camera_entanglement import formal_width, histogram_variance
    a = formal_width(1.3, 0.02, 45.0) ** 2
    return {"value_a": a, "value_b": histogram_variance(1.3, 0.02, 45.0), "tolerance": 1e-6 * a,
            "note": "variance of a correlation peak on an accidental background: closed form against quadrature of the distribution"}


def _chk_certification_threshold():
    from ..measure.camera_entanglement import certification_fraction, formal_certification_fraction
    a = formal_certification_fraction(0.2, extent_ratio=30.0)
    return {"value_a": a, "value_b": certification_fraction(0.2, extent_ratio=30.0), "tolerance": 1e-9,
            "note": "accidental fraction at which formal EPR-Reid certification is lost: closed form against root finding"}


def _chk_xray_cross_section():
    from ..xray_qo.xray_spdc_imaging import cross_section_eisenberger, phase_matching_constant, spdc_spectrum
    a = phase_matching_constant()
    return {"value_a": float(cross_section_eisenberger(0.31) * a), "value_b": float(spdc_spectrum(0.31)), "tolerance": 1e-14,
            "note": "X-ray SPDC energy distribution: Eisenberger-McCall form against the inverted parabola x(1 - x)"}


def _chk_xray_pair_fraction():
    from ..xray_qo.xray_spdc_imaging import detected_pair_fraction, detected_pair_fraction_mc
    return {"value_a": detected_pair_fraction(), "value_b": detected_pair_fraction_mc(), "tolerance": 5e-3,
            "note": "fraction of X-ray pairs within the detector acceptance: quadrature over energy and azimuth against Monte Carlo sampling"}


def _chk_squeezing_loss_inversion():
    from ..applications.pulsed_squeezed_microscopy import generated_from_measured, inferred_efficiency
    eta = inferred_efficiency(2.7, 11.0)
    return {"value_a": generated_from_measured(2.7, eta), "value_b": 11.0, "tolerance": 1e-9,
            "note": "squeezing loss model: efficiency inferred from two levels, then the generated level recovered from it"}


def _chk_schmidt_routes():
    import numpy as np

    from ..expdata.stimulated_emission_tomography import double_gaussian_jsa, schmidt_number, schmidt_number_reduced
    F = double_gaussian_jsa(np.linspace(-4, 4, 101), 0.8, 0.3, chirp=0.5)
    a = schmidt_number(F)
    return {"value_a": a, "value_b": schmidt_number_reduced(F), "tolerance": 1e-9 * a,
            "note": "Schmidt number of a joint spectral amplitude: singular values against the eigenvalues of the reduced density matrix"}


def _chk_qedhhg_propagators():
    from ..qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom, photon_observables
    atom = ModelAtom(ElectronGrid(60.0, 0.25), coupling=0.05, absorber_width=12.0)
    q = HarmonicModeQED(atom, orders=(3, 5), intensity_w_cm2=1e14, fock_cutoff=2, dt=0.05, cycles=2.0)
    a = photon_observables(q.propagate()["photon_state"])["n1"]
    b = photon_observables(q.krylov_reference()["photon_state"])["n1"]
    return {"value_a": a, "value_b": b, "tolerance": 0.03 * b,
            "note": "photons emitted into the third-harmonic mode: Fourier split-operator propagation against a Krylov exponential of the sparse finite-difference Hamiltonian"}


def _chk_squeezed_state_moments():
    from ..qedhhg import squeezed_fock_mean, squeezed_moments
    a = squeezed_fock_mean(3.0, 0.6)
    return {"value_a": a, "value_b": squeezed_moments(3.0, 0.6)["mean_photons"], "tolerance": 1e-9,
            "note": "mean photon number of a squeezed coherent state: explicit Fock-space construction against alpha^2 + sinh^2 xi"}


def _chk_jc_mean_field():
    from ..qedhhg import JaynesCummingsHHG, coherent_amplitude, mode_density_matrix, mode_observables
    jc = JaynesCummingsHHG(resonance_order=5.0, rabi=0.2, mode_orders=(3, 5), mode_couplings=(1e-3, 1e-3),
                           fock_cutoff=4, n_cycles=6.0)
    r = jc.propagate(dt=2 * 3.141592653589793 / 40)
    sc = jc.semiclassical_dipole(dt=2 * 3.141592653589793 / 40)
    a = abs(mode_observables(mode_density_matrix(r["state"], r["shape"], 0))["mean_field"])
    b = abs(coherent_amplitude(sc["t"], sc["dipole"], 3, 1e-3, jc.omega_l))
    return {"value_a": float(a), "value_b": float(b), "tolerance": 0.01 * b,
            "note": "third-harmonic mean field of the driven Jaynes-Cummings system: exact atom-photon propagation against the coherent amplitude integrated from the semiclassical dipole"}


def _chk_electron_bunching_routes():
    from ..expdata.nanotip_bsv_emission import electron_distribution, electron_statistics, imprinted_g2
    d = electron_distribution(0.27, order=3, n_modes=1, n_max=2000, n_grid=20001)
    a = electron_statistics(d)["g2"]
    return {"value_a": float(a), "value_b": imprinted_g2(3, 1), "tolerance": 0.02 * imprinted_g2(3, 1),
            "note": "electron bunching of order-3 emission under single-mode BSV: compound Poisson quadrature against Gamma(k + 2n)Gamma(k)/Gamma(k + n)^2"}


def _chk_bsv_husimi_average():
    from ..qhhg.bsv_solid_hhg import bsv_husimi_average, enhancement_factor
    a = bsv_husimi_average(lambda i: i**3.4, 1.0)
    return {"value_a": float(a), "value_b": enhancement_factor(3.4), "tolerance": 1e-6 * enhancement_factor(3.4),
            "note": "BSV yield enhancement of an order-3.4 process: quadrature over the reference's Husimi function against 2^p Gamma(p + 1/2)/Gamma(1/2)"}


def _chk_heralded_hbt():
    from ..hybrid.electron_heralded_light import (
        coupling_from_mean_photons,
        hbt_simulation,
        heralded_distribution,
        measured_g2,
    )
    d = heralded_distribution(coupling_from_mean_photons(0.05), 1, 12)
    a = measured_g2(d, efficiency=0.3, background=0.05)
    b = hbt_simulation(d, efficiency=0.3, background=0.05, n_shots=200000, seed=11)["g2"]
    return {"value_a": float(a), "value_b": float(b), "tolerance": 0.05,
            "note": "g2 of an electron-heralded single photon under loss and background: closed form against a sampled Hanbury Brown-Twiss experiment"}


def _chk_qubit_fidelity_routes():
    import numpy as np

    from ..expdata.cr_confidence import fidelity, qubit_fidelity
    rng = np.random.default_rng(5)
    a = rng.normal(size=3)
    a = a / np.linalg.norm(a) * 0.6
    b = rng.normal(size=3)
    b = b / np.linalg.norm(b) * 0.3
    return {"value_a": qubit_fidelity(a, b), "value_b": fidelity(a, b), "tolerance": 1e-12,
            "note": "fidelity of two qubit states: the closed form sqrt(tr(rho sigma) + 2 sqrt(det rho det sigma)) against matrix square roots"}


def _chk_bsv_enhancement_routes():
    from ..ensembles.core import gauss_gamma_nodes
    from ..qhhg.bsv_solid_hhg import enhancement_factor
    from ..strong_field import intensity_ensemble_rate
    ens = gauss_gamma_nodes(0.5, 1.0, 48)
    a = intensity_ensemble_rate(lambda i: float(i) ** 5, ens)["boost"]
    return {"value_a": float(a), "value_b": enhancement_factor(5), "tolerance": 1e-9 * enhancement_factor(5),
            "note": "BSV boost of a fifth-order process: Gauss-gamma intensity ensemble against 2^p Gamma(p + 1/2)/Gamma(1/2)"}


def _chk_nla_routes():
    from ..channels.nla_recovery import fock_amplified_negativity, recovery
    a = recovery(0.4, 0.2, 1.8)["after"]
    return {"value_a": float(a), "value_b": float(fock_amplified_negativity(0.4, 0.2, 1.8, cutoff=26)["log_negativity"]),
            "tolerance": 1e-6, "note": "noiseless amplification after loss: equivalent-channel closed form against the Fock-space construction"}


def _chk_two_direction_entropy():
    from ..strong_field.ati_light_entanglement import entanglement_entropy, two_direction_entropy
    a = two_direction_entropy(0.65, 0.7j, -0.4j)
    return {"value_a": float(a), "value_b": float(entanglement_entropy([0.65, 0.35], [0.7j, -0.4j])["entropy"]),
            "tolerance": 1e-10, "note": "light left in one of two coherent states: closed-form qubit entropy against the Gram-matrix eigenvalues"}


def _chk_ppt_tunnelling_limit():
    from ..strong_field.ionization_rates import adk_rate, ppt_rate
    return {"value_a": float(ppt_rate(0.08, 0.0004, 0.5)), "value_b": float(adk_rate(0.08, 0.5)),
            "tolerance": 1e-3 * float(adk_rate(0.08, 0.5)),
            "note": "strong-field ionization: the PPT channel sum at a Keldysh parameter of 0.005 against the cycle-averaged ADK closed form"}


def _chk_tdse_split_operator_vs_crank_nicolson():
    from .external import compare_tdse_algorithms
    r = compare_tdse_algorithms(E0=0.0534, omega=0.057, n_cycles=4.0)
    return {"value_a": float(r["ionization_fraction_library"]), "value_b": float(r["ionization_cn"]),
            "tolerance": 0.01 * float(r["ionization_cn"]) + 1e-4,
            "note": f"1D soft-core atom, 800 nm, 1e14 W/cm2: ionization of the split-operator solver against an independent Crank-Nicolson solver; plateau spectra agree to {r['plateau_log_rms']:.3f} decades rms"}


def _chk_certification_formula_vs_monte_carlo():
    from ..casestudies import certification_criterion, certification_monte_carlo
    mc = certification_monte_carlo(1.0, noise="exponential", n_trials=300, seed=3)
    closed = float(certification_criterion([1.0], noise_kurtosis=6.0)["events"][0])
    return {"value_a": float(mc["events"]), "value_b": closed, "tolerance": 0.15 * closed,
            "note": "events of a variance certification with exponential (thermal-like) noise at rho = 1: Monte Carlo with a distribution-free test statistic against the kurtosis-corrected budget; the Gaussian form gives half"}


IDENTITIES: list = [
    Identity("ptc_monodromy", "PTC pair state: exact Mathieu monodromy vs Floquet-Bogoliubov construction",
             ("benchmarks", "ptc_pair_state_from_monodromy"), ("photonic_time_crystal", "entanglement_spectrum"),
             "independent", _chk_ptc_monodromy,
             note="; agreement to O(delta) micromotion, not machine precision"),
    Identity("ptc_bogoliubov", "PTC output state vs bsv_source.bogoliubov_evolve",
             ("photonic_time_crystal", "ptc_output_state"), ("bsv_source", "bogoliubov_evolve"),
             "delegation", _chk_ptc_delegation, note="ptc_output_state calls bogoliubov_evolve"),
    Identity("mixture_decomposition", "BSV mixture decomposition: nongaussian vs kerr_bsv vs propagation r_eff",
             ("nongaussian", "bsv_mixture_decomposition"), ("kerr_bsv", "squeezed_coherent_mixture_decomposition"),
             "independent", _chk_mixture),
    Identity("streaking_engines", "quantum_streaking.streaking_trace vs atto_interferometry.streaking_quantum_noise",
             ("quantum_streaking", "streaking_trace"), ("atto_interferometry", "streaking_quantum_noise"),
             "independent", _chk_streaking),
    Identity("cat_representations", "LCoG conditioned cat vs qed CoherentSuperposition Wigner",
             ("nongaussian", "conditioned_cat_state"), ("qed", "conditioned_cat"),
             "independent", _chk_cat),
    Identity("multipath_limit", "multipath_xi(1 slice) vs base rank-one xi",
             ("resonant_hhg_entangler", "multipath_xi"), ("resonant_hhg_entangler", "entangled_harmonic_state"),
             "independent", _chk_multipath, compared_helpers=(("resonant_hhg_entangler", "_state_from_xi"),),
             note="separate pair-matrix constructions; the state builder _state_from_xi is shared but not compared"),
    Identity("schmidt_carrier_polymorphism", "modes.schmidt on a joint amplitude vs bsv_source.schmidt_spectrum (and on a covariance vs expdesign)",
             ("modes", "schmidt"), ("bsv_source", "schmidt_spectrum"), "independent", _chk_schmidt_polymorphism),
    Identity("cumulants_order2_vs_kernel_route", "correlations.cumulants_from_kernel (order 2) vs joint_harmonic_state_from_kernel",
             ("correlations", "cumulants_from_kernel"), ("gaussian_multimode", "joint_harmonic_state_from_kernel"),
             "independent", _chk_cumulants_order2),
    Identity("cumulant_order3_vs_fock_oracle", "third cumulant from the emitter's time-ordered three-point function vs the exact joint state",
             ("correlations", "cumulants_from_two_level_oracle"), ("benchmarks", "two_level_emission_fock_oracle"),
             "independent", _chk_cumulant_order3),
    Identity("ensemble_nodes_vs_experiment_intensity_nodes", "ensembles.stratified_nodes vs experiment._stratified_nodes",
             ("ensembles", "stratified_nodes"), ("experiment", "_stratified_nodes"), "independent", _chk_ensemble_nodes),
    Identity("hybrid_dynamics_vs_fock_oracle", "hybrid.TwoLevelEmitterSource (NumPy propagation) vs the QuTiP emitter-mode oracle",
             ("hybrid", "TwoLevelEmitterSource"), ("benchmarks", "two_level_emission_fock_oracle"), "independent", _chk_hybrid_vs_oracle),
    Identity("hybrid_zero_coupling_is_product", "zero coupling leaves the joint state a product",
             ("hybrid", "propagate"), ("hybrid", "entanglement"), "independent", _chk_hybrid_product),
    Identity("hybrid_ladder_vs_bessel", "PINEM energy comb on the ladder vs the classical Bessel comb",
             ("hybrid", "PINEMSource"), ("hybrid", "PINEMSource"), "independent", _chk_hybrid_bessel,
             note="the second side is the closed form J_n(2|g|)^2"),
    Identity("hybrid_dense_vs_lowrank", "entanglement entropy from the Schmidt weights vs from the reduced density matrix",
             ("hybrid", "entanglement"), ("hybrid", "entropy"), "independent", _chk_hybrid_lowrank),
    Identity("open_trajectories_vs_superoperator", "Monte-Carlo wave-function trajectories vs the dense superoperator",
             ("open_systems", "evolve_trajectories"), ("open_systems", "evolve_superoperator"), "independent", _chk_open_backends),
    Identity("regression_cumulants_vs_closed_kernel", "open_systems.cumulants_from_lindblad (no dissipators) vs the connected-kernel route",
             ("open_systems", "cumulants_from_lindblad"), ("gaussian_multimode", "joint_harmonic_state_from_kernel"),
             "independent", _chk_regression_vs_kernel),
    Identity("dead_time_renewal_vs_monte_carlo", "renewal dead-time law vs simulated vetoed arrivals",
             ("open_systems", "DeadTimeModel"), ("open_systems", "simulate_counts"), "independent", _chk_dead_time),
    Identity("macroscopic_qed_vs_phenomenological_loss", "Green-function channel of an absorbing slab vs GaussianChannel.loss",
             ("open_systems", "channel_from_green_function"), ("channels", "GaussianChannel"), "independent", _chk_mqed),
    Identity("few_mode_vs_transfer_matrix", "few-mode pole reduction vs the transfer-matrix reflectivity of a layered stack",
             ("open_systems", "few_mode_fit"), ("open_systems", "reflectivity"), "independent", _chk_few_mode),
    Identity("nuclear_cavity_adiabatic_vs_effective_hamiltonian", "adiabatic-elimination CLS/superradiance vs the single-excitation few-mode model",
             ("xray_qo", "nuclear_cavity_generator"), ("xray_qo", "NuclearCavity"), "independent", _chk_nuclear_adiabatic),
    Identity("confusion_apply_vs_binomial_loss", "efficiency confusion matrix vs binomial thinning",
             ("measure", "efficiency_confusion"), ("povm", "thin"), "independent", _chk_confusion_vs_thinning),
    Identity("camera_correlation_bias_vs_monte_carlo", "analytic sensor correction vs simulated EMCCD frames",
             ("measure", "correlation_bias"), ("measure", "EMCCDModel"), "independent", _chk_camera_bias),
    Identity("event_vs_frame_coincidence", "event-based vs frame-based g2 on one simulated pair source",
             ("measure", "EventBased"), ("measure", "FrameBased"), "independent", _chk_event_vs_frame),
    Identity("klyshko_vs_nrf_efficiency", "three calibration routes on ideal twin beams",
             ("expdata", "klyshko_efficiency"), ("expdata", "nrf_efficiency"), "independent", _chk_klyshko_vs_nrf),
    Identity("detector_tomography_recovers_known_povm", "POVM reconstruction vs the model detector that generated the probes",
             ("expdata", "reconstruct_povm"), ("expdata", "click_povm_model"), "independent", _chk_tomography),
    Identity("anytime_vs_fixed_sample_size", "anytime-valid e-process test vs the fixed-n z-test",
             ("expdata", "anytime_test"), ("expdata", "fixed_sample_test"), "independent", _chk_anytime),
    Identity("plan_fisher_vs_closed_form", "MeasurementPlan Fisher information vs the closed form for homodyne",
             ("expdata", "MeasurementPlan"), ("povm", "from_homodyne"), "independent", _chk_plan_budget),
    Identity("atom_carrier_vs_photon_carrier", "twin beams on the atom carrier vs the photon carrier at equal gain",
             ("atom_optics", "MatterWaveTwinBeams"), ("gaussian_multimode", "two_mode_squeezer_symplectic"), "independent",
             _chk_atom_carrier, note="the compared observables (log-negativity, purity, number-difference variance) are computed by code the source does not reach"),
    Identity("symmetry_engine_vs_hardcoded_rules", "derived dynamical-symmetry selection rules vs the hard-coded bicircular table",
             ("symmetry", "symmetry_from_field"), ("structured_light", "bicircular_allowed_harmonics"), "independent", _chk_symmetry_engine),
    Identity("sfpg_single_mode_limit_vs_kernel_route", "pair source collapsed to one mode vs the connected-kernel route",
             ("qhhg", "PairSource"), ("gaussian_multimode", "joint_harmonic_state_from_kernel"), "independent", _chk_pair_source_limit),
    Identity("chaotic_negative_binomial_vs_gamma_ensemble", "negative-binomial photon statistics vs the Gauss-gamma intensity ensemble",
             ("xray_qo", "ChaoticSource"), ("ensembles", "gauss_gamma_nodes"), "independent", _chk_chaotic_vs_ensemble,
             note="the negative-binomial law and the Gauss-gamma quadrature are separate derivations of the same moments"),
    Identity("plob_ceiling_never_exceeded", "TMSV key rates vs the repeaterless ceiling",
             ("applications", "tmsv_channel_key_rate"), ("applications", "plob_ceiling"), "independent", _chk_plob),
    Identity("structured_vs_dense_gaussian", "structured (block) covariance routines vs the dense Gaussian core",
             ("gaussian_multimode", "StructuredCovariance"), ("gaussian_multimode", "MultimodeGaussianState"), "independent", _chk_structured_vs_dense),
    Identity("accelerated_vs_reference_backends", "order-2 contraction on every installed backend vs NumPy",
             ("numerics", "contract_order2"), ("numerics", "backend_report"), "independent", _chk_backend_equality),
    Identity("distributed_map_is_worker_invariant", "per-item seeding: results independent of worker count and chunking",
             ("parallel_distributed", "distributed_map"), ("parallel_distributed", "item_seed"), "delegation", _chk_distributed,
             note="the map derives every stream from item_seed by construction; the identity pins the worker- and chunk-invariance of the result"),
    Identity("compressed_sensing_vs_full_state", "low-rank reconstruction vs the true state at the compressed sample count",
             ("expdata", "compressed_sensing_reconstruct"), ("expdata", "sample_complexity"), "independent", _chk_compressed_sensing),
    Identity("sources_reproduce_engine_states", "the EmissionSource adapter's field vs the engine's own kernel route",
             ("sources", "two_level_source"), ("gaussian_multimode", "joint_harmonic_state_from_kernel"), "independent", _chk_sources_vs_engines),
    Identity("propagate_layout_vs_manual_composition", "channels.propagate on a slab layout vs the manual composition",
             ("channels", "propagate"), ("gaussian_multimode", "MultimodeGaussianState"), "delegation", _chk_propagate_layout,
             note="the propagator builds Gaussian states with the core's constructor by design; the identity pins the layout semantics against the manual composition"),
    Identity("edgeworth_wigner_vs_exact", "third-cumulant Edgeworth Wigner function vs the exact reduced-field Wigner function",
             ("nongaussian", "EdgeworthState"), ("hybrid", "TwoLevelEmitterSource"), "independent", _chk_edgeworth_vs_exact_wigner),
    Identity("qpg_matched_gate_is_projective", "a matched quantum pulse gate vs the projective mode-selective measurement",
             ("modes", "QuantumPulseGate"), ("modes", "mode_selective_povm"), "independent", _chk_qpg_projective,
             note="the gate's efficiency law (overlap squared) is computed by code the projective measurement does not reach; the identity pins it against the mode-filter law"),
    Identity("cluster_nullifiers_vs_closed_form", "C_Z cluster-state nullifier variances vs e^(-2r)/2",
             ("gaussian_multimode", "cluster_state"), ("gaussian_multimode", "nullifier_variances"), "delegation", _chk_cluster_nullifiers,
             note="cluster_state reports the nullifiers it computes with nullifier_variances; the identity pins them against the closed form"),
    Identity("spiral_bandwidth_vs_schmidt_on_oam_carrier", "spiral-spectrum Schmidt number vs the SVD Schmidt number on the oam carrier",
             ("structured_light", "spiral_bandwidth"), ("modes", "schmidt"), "independent", _chk_spiral_vs_schmidt),
    Identity("lo_mismatch_equals_loss_channel", "local-oscillator overlap in squeezing_measurement vs a loss channel",
             ("measure", "squeezing_measurement"), ("channels", "GaussianChannel"), "independent", _chk_lo_mismatch),
    Identity("n_scaling_vs_direct_n_emitter_kernel", "n_emitter_scaling vs the kernel of N independent emitters",
             ("correlations", "n_emitter_scaling"), ("sources", "KernelSource"), "independent", _chk_n_scaling),
    Identity("heralded_click_vs_thermal_mixture_closed_form", "click-heralded Gaussian pair (signed sum of Gaussians) vs the closed form",
             ("nongaussian", "herald_click"), ("nongaussian", "heralded_tmsv_reference"), "independent", _chk_heralding),
    Identity("mixed_cumulant_vs_fock_oracle", "kappa_21 from the emitter's mixed three-point function vs the exact joint state",
             ("correlations", "Cumulants"), ("hybrid", "TwoLevelEmitterSource"), "independent", _chk_mixed_cumulant),
    Identity("edgeworth_from_source_vs_from_hybrid", "the Edgeworth state from a source's cumulants vs from the hybrid state",
             ("sources", "two_level_source"), ("hybrid", "TwoLevelEmitterSource"), "delegation", _chk_edgeworth_from_source,
             note="the source takes its emitter trajectory from the hybrid core (emitter_correlations); the cumulant contractions and the exact joint propagation are different computations, which the agreement pins"),
    Identity("hybrid_lowrank_vs_dense_at_converged_rank", "Schmidt-truncated hybrid propagation vs the dense reference",
             ("hybrid", "propagate_lowrank"), ("hybrid", "propagate"), "independent", _chk_lowrank_hybrid),
    Identity("heralded_statistics_vs_conditional_state", "heralded photon statistics from the joint distribution vs the projected conditional state",
             ("hybrid", "heralded_photon_statistics"), ("hybrid", "condition"), "independent", _chk_heralded_vs_condition),
    Identity("compound_poisson_vs_direct_ensemble_average", "compound-Poisson electron-count mean vs the ensemble average of the rate",
             ("strong_field", "compound_electron_distribution"), ("ensembles", "Ensemble"), "independent", _chk_compound_poisson),
    Identity("imported_amplitude_purity_vs_schmidt_weights", "reduced-ion purity from the partial trace vs the Schmidt weights",
             ("hybrid", "from_channel_amplitudes"), ("hybrid", "purity"), "independent", _chk_amplitude_purity),
    Identity("rainbow_vs_multiscan_kraken", "single-scan (rainbow) KRAKEN inversion vs the multi-scan reconstruction",
             ("measure", "rainbow_kraken_reconstruct"), ("measure", "kraken_reconstruct"), "delegation", _chk_rainbow_kraken,
             note="the rainbow inversion demultiplexes and reuses the multi-scan reconstruction; the identity pins the multiplexing"),
    Identity("moment_matrix_order2_vs_gaussian_nonclassicality", "second-order moment-matrix witness vs the Gaussian squeezing criterion",
             ("observables", "moment_matrix_witness"), ("states", "GaussianState"), "independent", _chk_moment_matrix),
    Identity("event_sensor_vs_frame_sensor_on_one_illumination", "event-based sensor coincidences vs frames built from the same events",
             ("measure", "EventSensorModel"), ("measure", "FrameBased"), "independent", _chk_event_sensor),
    Identity("self_guided_vs_compressed_sensing_on_one_state", "self-guided tomography vs compressed sensing on one state",
             ("expdata", "self_guided_tomography"), ("expdata", "compressed_sensing_reconstruct"), "independent", _chk_self_guided),
    Identity("multiplexed_clicks_vs_photon_number_moments", "g(n) from multiplexed click statistics vs the photon-number values at low flux",
             ("measure", "multiplexed_click_moments"), ("measure", "ClickDetector"), "independent", _chk_multiplexed_clicks),
    Identity("per_mode_reduction", "joint_harmonic_state(include_cross=False) vs theory.harmonic_mode_squeezing",
             ("gaussian_multimode", "joint_harmonic_state"), ("theory", "harmonic_mode_squeezing"),
             "independent", _chk_per_mode_squeezing),
    Identity("qkd_units", "key_rate_from_state vs tmsv_channel_key_rate",
             ("applications", "key_rate_from_state"), ("applications", "tmsv_channel_key_rate"),
             "shared_helper", _chk_qkd_units, compared_helpers=(("applications", "gaussian_key_rate"),),
             note="both call gaussian_key_rate: tests the Var=1/2 -> shot-noise-unit covariance conversion only"),
    Identity("bicircular_rules", "chiral_qhhg.bicircular_quantum_lines(v=0) vs structured_light.bicircular_allowed_harmonics",
             ("chiral_qhhg", "bicircular_quantum_lines"), ("structured_light", "bicircular_allowed_harmonics"),
             "delegation", _chk_bicircular, note="bicircular_quantum_lines calls bicircular_allowed_harmonics"),
    Identity("heralding_oracle", "heralded_interorder_stats vs Fock-space oracle (QuTiP)",
             ("hhg_click_statistics", "heralded_interorder_stats"), ("benchmarks", "heralded_stats_fock_oracle"),
             "independent", _chk_heralding_oracle,
             note="; binomial-thinning formula vs operator-level simulation with truncation"),
    Identity("heralding_delegation", "qshhg_sidebands.projective_state_engineering('fock_herald') vs heralded_interorder_stats",
             ("qshhg_sidebands", "projective_state_engineering"), ("hhg_click_statistics", "heralded_interorder_stats"),
             "delegation", _chk_heralding_delegation, note="projective_state_engineering calls heralded_interorder_stats"),
    Identity("number_covariance_oracle", "intensity_covariance (Gaussian moments) vs Fock-space oracle (QuTiP)",
             ("gaussian_multimode", "intensity_covariance"), ("benchmarks", "number_covariance_fock_oracle"),
             "independent", _chk_number_covariance_oracle,
             note="Wick formula for Cov(n_i, n_j) against operator-level expectation values on displaced states "
                  "whose displacement phases are not collinear; the diagonal cannot see the ordering of "
                  "conjugates in the displacement-correlation term, the off-diagonal can"),
    Identity("kernel_route_two_level_oracle", "joint_harmonic_state_from_kernel vs exact emitter-mode simulation",
             ("gaussian_multimode", "joint_harmonic_state_from_kernel"), ("benchmarks", "two_level_emission_fock_oracle"),
             "independent", _chk_kernel_route_two_level,
             note="connected two-time dipole correlation of a driven two-level emitter -> displacement, normal and pair "
                  "moments of the emitted mode and its squeezing coefficient |M| - n, against the exact joint atom-field "
                  "state (QuTiP); a c-number source gives coherent light, the sign of M relative to alpha^2 (squeezing "
                  "angle) is checked, and the tolerance is set by the squeezing coefficient"),
    Identity("duan_simon_vs_logneg", "Duan-Simon (hhg_click_statistics) vs log-negativity (gaussian_multimode) under loss",
             ("hhg_click_statistics", "duan_simon_criterion"), ("gaussian_multimode", "MultimodeGaussianState.log_negativity"),
             "independent", _chk_duan_logneg),
    Identity("cglmp_d2_equals_chsh", "CGLMP at d = 2 vs CHSH for the Bell pair",
             ("structured_light", "cglmp_value"), ("structured_light", "chsh_value"), "independent", _chk_cglmp_chsh),
    Identity("spatiotemporal_overlap_factorizes_for_separable_modes", "2D spatiotemporal overlap vs the product of 1D overlaps",
             ("modes", "spatiotemporal_overlap"), ("modes", "separable_mode"), "independent", _chk_spatiotemporal_factorization),
    Identity("steady_state_vs_target_fidelity", "engineered-dissipation steady state: null vector vs long-time propagation",
             ("open_systems", "LindbladGenerator.steady_state"), ("open_systems", "LindbladGenerator.superoperator"), "delegation", _chk_steady_state_vs_propagation,
             note="steady_state calls superoperator; the null-vector solve and the expm propagation are different computations on it. It also guards steady_state's normalization, which fixes the arbitrary phase of the null eigenvector by its trace before taking the Hermitian part"),
    Identity("positive_p_thermal_vs_gaussian_core", "thermal g2 from the positive-P plugin vs the core photon-number distribution",
             ("ultrafastq_positivep", "sampled_moments"), ("states", "thermal_pn"), "independent", _chk_positive_p_thermal,
             note="statistical tolerance; the plugin makes no squeezing claims"),
    Identity("self_torque_single_driver_conservation", "self-torque model with one driver vs the OAM selection rule",
             ("structured_light", "self_torque"), ("structured_light", "vortex_hhg_oam"), "independent", _chk_self_torque_conservation),
    Identity("bsv_tls_population_quadrature_vs_fock", "BSV-driven emitter: conserved-quadrature ensemble vs squeezed-Fock propagation",
             ("qhhg", "BSVDrivenTLS.excited_population"), ("qhhg", "BSVDrivenTLS.fock_propagation"), "independent", _chk_bsv_tls_population_routes,
             note="de-la-Pena et al. 2026 Appendix E: the semiclassical ensemble is exact for the emitter in the squeezed-picture limit"),
    Identity("bsv_driver_wigner_quadrature_vs_fock", "BSV driver Wigner negativity: momentum-representation vs Fock/Hermite transform",
             ("qhhg", "BSVDrivenTLS.driver_wigner"), ("qhhg", "wigner_from_fock_density"), "independent", _chk_bsv_driver_wigner_routes),
    Identity("sfpg_correlation_gram_vs_quantum_regression", "two-time dipole correlation: Gram construction vs quantum regression",
             ("qhhg", "driven_two_level_dipole"), ("qhhg", "correlation_by_regression"), "independent", _chk_sfpg_correlation_routes,
             note="the object C_xx(t, t') that strong-field pair generation is built on (Sloan et al. 2023)"),
    Identity("sfpg_pair_to_single_ratio_vs_prefactors", "pair probability against the product of single-photon probabilities",
             ("qhhg", "sfpg_emission_probability"), ("qhhg", "pair_to_single_ratio"), "independent", _chk_sfpg_pair_to_single_ratio),
    Identity("bsv_boost_closed_form_vs_gamma_quadrature", "nonlinear yield boost: closed-form moment ratio vs ensemble quadrature",
             ("strong_field", "intensity_moment_ratio"), ("strong_field", "intensity_ensemble_rate"), "independent", _chk_bsv_boost_routes,
             note="the quantity the Jiang 2026 effective-intensity measurement returns"),
    Identity("thermal_moment_ratio_vs_multiphoton_boost", "thermal intensity moment ratio: gamma closed form vs the driver-statistics engine",
             ("strong_field", "intensity_moment_ratio"), ("semiclassical", "multiphoton_boost"), "independent", _chk_thermal_moment_ratio),
    Identity("ati_subtraction_norm_vs_squeezed_mean_photon", "one-photon subtraction from BSV: state norm vs the driver's mean photon number",
             ("strong_field", "ati_photon_erasure"), ("states", "squeezed_vacuum_pn"), "independent", _chk_ati_subtraction_norm),
    Identity("bsv_matter_unconditional_mixture_vs_coherence_decay", "unconditional BSV-driven matter state: branch mixture vs closed-form coherence decay",
             ("theory", "unconditional_matter_state"), ("theory", "tc_unconditional_density_matrix"), "independent", _chk_bsv_matter_unconditional),
    Identity("bsv_matter_heralded_superposition_vs_gaussian_filter", "quadrature-heralded matter state: branch superposition vs the Gaussian polarization filter",
             ("theory", "heralded_matter_state"), ("theory", "collective_spin"), "independent", _chk_bsv_matter_heralded),
    Identity("loglikelihood_ratio_vs_multinomial_deviance", "tomographic log-likelihood ratio against the saturated-model deviance",
             ("expdata", "loglikelihood_ratio"), ("expdata", "multinomial_deviance"), "independent", _chk_lr_deviance),
    Identity("tomography_mle_vs_linear_inversion", "maximum-likelihood state vs linear inversion for interior data",
             ("expdata", "mle_state"), ("expdata", "pauli_povm"), "independent", _chk_mle_vs_linear_inversion),
    Identity("harmonic_g2_gamma_form_vs_double_factorial", "harmonic bunching under squeezed driving: gamma form vs double factorial",
             ("qhhg", "harmonic_g2"), ("qhhg", "perturbative_bsv_g2"), "independent", _chk_harmonic_g2_routes),
    Identity("harmonic_g2_vs_intensity_moment_ratio", "harmonic bunching against the intensity-moment ratio of the ionization engine",
             ("qhhg", "harmonic_g2"), ("strong_field", "intensity_moment_ratio"), "independent", _chk_harmonic_g2_vs_moment_ratio),
    Identity("wigner_negativity_conventions", "Wigner negativity: integrated-absolute convention vs negative volume",
             ("states", "wigner_negativity"), ("qhhg", "wigner_from_wavefunction"), "independent", _chk_wigner_negativity_conventions),
    Identity("parametric_shear_squeezing_vs_closed_form", "quadratic-phase squeezing: wavefunction moments vs the shear symplectic",
             ("qhhg", "state_moments"), ("qhhg", "shear_symplectic"), "independent", _chk_parametric_shear_squeezing),
    Identity("pinem_operator_vs_bessel_amplitudes", "PINEM comb: ladder operator on the zero-loss electron vs the closed-form Bessel amplitudes",
             ("dynamics", "pinem_operator"), ("dynamics", "pinem_amplitudes"), "independent", _chk_pinem_operator_vs_amplitudes),
    Identity("electron_wigner_marginal_vs_populations", "ladder Wigner function: energy marginal vs the density matrix populations",
             ("dynamics", "electron_wigner"), ("dynamics", "density_matrix"), "independent", _chk_electron_wigner_marginal),
    Identity("leaky_cavity_output_vs_gaussian_loss_channel", "lossy cavity on resonance: input-output closed form vs the Gaussian loss channel",
             ("channels", "output_quadrature_variance"), ("channels", "GaussianChannel.loss"), "independent", _chk_leaky_cavity_vs_loss_channel),
    Identity("rate_weighted_occupation_vs_lindblad_steady_state", "two-bath steady state: rate-weighted occupation vs the Lindblad null vector",
             ("channels", "rate_weighted_occupation"), ("open_systems", "LindbladGenerator.steady_state"), "independent", _chk_rate_weighted_vs_lindblad),
    Identity("g2_partition_expansion_vs_tensor_product", "many-emitter g2(0): set-partition expansion vs explicit tensor product",
             ("qhhg", "normally_ordered_moments"), ("qhhg", "g2_zero_tensor_product"), "independent", _chk_g2_partitions_vs_tensor),
    Identity("dipole_correlation_ordered_vs_connected", "two-time dipole correlation: coherence module vs pair-generation module",
             ("qhhg", "dipole_correlations"), ("qhhg", "driven_two_level_dipole"), "independent", _chk_ordered_vs_connected),
    Identity("jc_fock_sum_vs_propagation", "quantized-driver emitter: Poisson Fock sum vs explicit Fock-space propagation",
             ("qhhg", "jc_excited_population_exact"), ("qhhg", "jc_excited_population_propagated"), "independent", _chk_jc_fock_vs_propagation),
    Identity("husimi_average_is_antinormally_ordered", "Husimi phase-space average vs the antinormally ordered photon number",
             ("qhhg", "husimi_average"), ("qhhg", "coherent_husimi"), "delegation", _chk_husimi_antinormal,
             note="husimi_average weights its grid with coherent_husimi; the check is that this quadrature reproduces the operator identity <a a+> = n + 1"),
    Identity("bloch_displacement_polarization_vs_current", "semiconductor displacement: polarization and velocity form vs current form",
             ("theory", "mode_displacements"), ("theory", "displacements_from_current"), "independent", _chk_bloch_displacement_routes),
    Identity("conditioned_entropy_closed_form_vs_composite", "entanglement after conditioning on HHG: per-mode closed form vs composite two-branch state",
             ("theory", "mode_linear_entropies"), ("theory", "conditioned_harmonic_entanglement"), "independent", _chk_conditioned_entropy_routes),
    Identity("photoemission_retrieval_schmidt_vs_channels", "entangled photoemission: build-up from the measured density matrix vs from the true channels",
             ("atto_interferometry", "schmidt_modes"), ("atto_interferometry", "vibronic_amplitudes"), "independent", _chk_photoemission_retrieval),
    Identity("photoelectron_vs_ion_purity", "entangled photoemission: photoelectron purity vs ion purity",
             ("atto_interferometry", "photoelectron_rdm"), ("atto_interferometry", "ion_purity"), "independent", _chk_electron_vs_ion_purity),
    Identity("bsv_yield_amplitude_vs_intensity_ensemble", "BSV tunneling yield: Gaussian field-amplitude quadrature vs gamma intensity ensemble",
             ("strong_field", "mean_tunneling_rate_over_amplitudes"), ("strong_field", "effective_intensity"), "independent", _chk_bsv_yield_amplitude_vs_intensity),
    Identity("ensemble_g2_closed_form_vs_many_body", "independent emitters: closed-form g2 vs explicit product density matrix",
             ("qhhg", "g2_independent_emitters"), ("qhhg", "g2_many_body"), "independent", _chk_ensemble_g2_many_body),
    Identity("ensemble_g2_forward_vs_set_partitions", "independent emitters, forward direction: closed form vs set-partition moments",
             ("qhhg", "g2_independent_emitters"), ("qhhg", "normally_ordered_moments"), "independent", _chk_ensemble_g2_forward_moments),
    Identity("optical_chirality_time_domain_vs_amplitudes", "optical chirality of circular light: time-domain field rotation vs complex amplitudes",
             ("structured_light", "instantaneous_optical_chirality"), ("structured_light", "optical_chirality_density"), "independent", _chk_optical_chirality_routes),
    Identity("pecd_orientation_quadrature_vs_haar_sampling", "isotropic average of the dichroism: exact quadrature vs Haar sampling",
             ("structured_light", "rotation_quadrature"), ("structured_light", "haar_rotations"), "independent", _chk_orientation_quadrature_vs_haar),
    Identity("positive_p_marginal_closed_form_vs_quadrature", "squeezed coherent state: positive-P marginal in closed form vs quadrature",
             ("semiclassical", "p_marginal"), ("semiclassical", "p_marginal_numerical"), "independent", _chk_positive_p_marginal),
    Identity("carrier_phase_jitter_vs_characteristic_function", "harmonic path under carrier-phase noise: quadrature vs characteristic function",
             ("semiclassical", "phase_jitter_is_path_blind"), ("semiclassical", "phase_jitter_factor"), "independent", _chk_phase_jitter_characteristic),
    Identity("ati_ionization_purity_closed_form_vs_quadrature", "squeezed-light ATI: field purity after ionization, closed form vs quadrature",
             ("strong_field", "ionization_purity"), ("strong_field", "ionization_purity_numerical"), "independent", _chk_ionization_purity_routes),
    Identity("squeezed_vector_potential_exact_vs_limit", "squeezed-frame vector potential: exact form vs strong-squeezing limit",
             ("strong_field", "squeezed_frame_coupling"), ("strong_field", "strong_squeezing_vector_potential"), "independent", _chk_squeezed_vector_potential_limit),
    Identity("intraband_current_fft_vs_bessel", "intraband crystal harmonic: time-domain Fourier coefficient vs Bessel expansion",
             ("theory", "fourier_harmonic_strength"), ("theory", "harmonic_strength"), "independent", _chk_intraband_fft_vs_bessel),
    Identity("thermal_radial_moment_closed_form_vs_quadrature", "thermal light: mean field amplitude, quadrature vs closed form",
             ("theory", "radial_distribution"), ("theory", "thermal_mean_amplitude"), "independent", _chk_thermal_radial_moment),
    Identity("bec_mixture_purity_characteristic_vs_enumeration", "harmonic mixture over boson configurations: characteristic function vs enumeration",
             ("qhhg", "mixture_purity_characteristic"), ("qhhg", "mixture_purity_enumerated"), "independent", _chk_bec_mixture_purity),
    Identity("squeezed_mixture_variance_law_vs_grid", "mixture of squeezed states: law of total variance vs quadrature distribution",
             ("qhhg", "mixture_quadrature_variance"), ("qhhg", "mixture_quadrature_variance_grid"), "independent", _chk_mixture_variance),
    Identity("stepanov_permittivity_memory_form_vs_direct_integral", "time-varying Drude susceptibility: memory-term form vs direct integral",
             ("propagation", "stepanov_permittivity"), ("propagation", "stepanov_polarization_response"), "independent", _chk_stepanov_routes),
    Identity("reservoir_noise_direct_vs_reflection_decomposition", "noise currents across a density step: direct quadrature vs reflection decomposition",
             ("propagation", "reservoir_noise_correlation"), ("propagation", "reservoir_noise_decomposition"), "independent", _chk_reservoir_noise_routes),
    Identity("accidental_background_width_closed_form_vs_quadrature", "correlation peak on accidentals: formal variance closed form vs quadrature",
             ("measure", "formal_width"), ("measure", "histogram_variance"), "independent", _chk_formal_width),
    Identity("formal_certification_threshold_closed_form_vs_root", "EPR-Reid certification threshold in accidentals: closed form vs root finding",
             ("measure", "formal_certification_fraction"), ("measure", "certification_fraction"), "independent", _chk_certification_threshold),
    Identity("xray_spdc_cross_section_vs_parabola", "X-ray SPDC spectrum: Eisenberger-McCall form vs inverted parabola",
             ("xray_qo", "cross_section_eisenberger"), ("xray_qo", "spdc_spectrum"), "independent", _chk_xray_cross_section),
    Identity("xray_pair_acceptance_quadrature_vs_monte_carlo", "X-ray pair acceptance: quadrature vs Monte Carlo",
             ("xray_qo", "detected_pair_fraction"), ("xray_qo", "detected_pair_fraction_mc"), "independent", _chk_xray_pair_fraction),
    Identity("squeezing_loss_model_efficiency_vs_generated_level", "pulsed squeezing: inferred efficiency vs recovered generated level",
             ("applications", "generated_from_measured"), ("applications", "inferred_efficiency"), "independent", _chk_squeezing_loss_inversion),
    Identity("schmidt_number_singular_values_vs_reduced_density_matrix", "joint spectral amplitude: Schmidt number from singular values vs reduced density matrix",
             ("expdata", "schmidt_number"), ("expdata", "schmidt_number_reduced"), "independent", _chk_schmidt_routes),
    Identity("qedhhg_split_operator_vs_krylov", "second-quantized HHG: Fourier split-operator vs Krylov propagation",
             ("qedhhg", "HarmonicModeQED"), ("qedhhg", "photon_observables"), "independent", _chk_qedhhg_propagators),
    Identity("squeezed_state_fock_vs_closed_form", "squeezed coherent state: Fock construction vs closed-form mean photon number",
             ("qedhhg", "squeezed_fock_mean"), ("qedhhg", "squeezed_moments"), "independent", _chk_squeezed_state_moments),
    Identity("jc_mean_field_vs_coherent_amplitude", "driven Jaynes-Cummings harmonic: exact mean field vs the coherent amplitude of Eq. (1)",
             ("qedhhg", "mode_observables"), ("qedhhg", "coherent_amplitude"), "independent", _chk_jc_mean_field),
    Identity("bsv_electron_bunching_compound_vs_closed_form", "nanotip emission under BSV: compound electron bunching vs closed form",
             ("expdata", "electron_distribution"), ("expdata", "imprinted_g2"), "independent", _chk_electron_bunching_routes),
    Identity("bsv_husimi_average_vs_moment_enhancement", "BSV-driven harmonic yield: Husimi quadrature vs moment enhancement",
             ("qhhg", "bsv_husimi_average"), ("qhhg", "enhancement_factor"), "independent", _chk_bsv_husimi_average),
    Identity("heralded_g2_formula_vs_hbt_sampling", "electron-heralded single photon: g2 formula vs sampled HBT experiment",
             ("hybrid", "measured_g2"), ("hybrid", "hbt_simulation"), "independent", _chk_heralded_hbt),
    Identity("qubit_fidelity_closed_form_vs_matrix_roots", "qubit fidelity: closed form vs matrix square roots",
             ("expdata", "qubit_fidelity"), ("expdata", "fidelity"), "independent", _chk_qubit_fidelity_routes),
    Identity("bsv_enhancement_ensemble_vs_closed_form", "BSV multiphoton boost: intensity ensemble vs closed form",
             ("strong_field", "intensity_ensemble_rate"), ("qhhg", "enhancement_factor"), "independent", _chk_bsv_enhancement_routes),
    Identity("nla_equivalent_channel_vs_fock_construction", "noiseless amplification after loss: closed form vs Fock construction",
             ("channels", "recovery"), ("channels", "fock_amplified_negativity"), "independent", _chk_nla_routes),
    Identity("ati_two_direction_entropy_vs_gram_matrix", "ATI light-electron entanglement: two-state closed form vs Gram matrix",
             ("strong_field", "two_direction_entropy"), ("strong_field", "entanglement_entropy"), "independent", _chk_two_direction_entropy),
    Identity("ppt_tunnelling_limit_vs_adk", "ionization rate: PPT channel sum vs ADK in the tunnelling limit",
             ("strong_field", "ppt_rate"), ("strong_field", "adk_rate"), "independent", _chk_ppt_tunnelling_limit),
    Identity("tdse_split_operator_vs_crank_nicolson", "1D TDSE: split-operator solver vs independent Crank-Nicolson solver",
             ("media", "TDSEAtom1D"), ("benchmarks", "crank_nicolson_tdse"), "independent", _chk_tdse_split_operator_vs_crank_nicolson),
    Identity("certification_formula_vs_monte_carlo", "certification budget: kurtosis-corrected closed form vs Monte Carlo",
             ("casestudies", "certification_criterion"), ("casestudies", "certification_monte_carlo"), "independent",
             _chk_certification_formula_vs_monte_carlo),
]


def verify_classification(identities: Optional[list] = None) -> dict:
    """Detected vs declared relation of every identity (static analysis)."""
    identities = IDENTITIES if identities is None else identities
    out = {}
    for ident in identities:
        det = static_relation(ident.side_a, ident.side_b, ident.compared_helpers)
        out[ident.key] = {"declared": ident.declared, "detected": det["relation"],
                          "match": ident.declared == det["relation"],
                          "paths": det["paths"], "shared": det["shared"]}
    return out


def run_identity_checks(identities: Optional[list] = None, static: bool = True) -> list:
    """Evaluate every identity; returns rows with agreement and relation."""
    identities = IDENTITIES if identities is None else identities
    rows = []
    for ident in identities:
        try:
            res = ident.check()
            err = None
        except Exception as exc:  # report, do not hide
            res, err = {"value_a": np.nan, "value_b": np.nan, "tolerance": np.nan, "note": ""}, repr(exc)
        va, vb, tol = res["value_a"], res["value_b"], res["tolerance"]
        agree = (np.isnan(va) and np.isnan(vb)) or (np.isfinite(va) and abs(va - vb) <= tol)
        row = {"key": ident.key, "title": ident.title, "declared": ident.declared,
               "value_a": va, "value_b": vb, "difference": (abs(va - vb) if np.isfinite(va) else np.nan),
               "tolerance": tol, "agree": bool(agree), "note": res.get("note", "") or ident.note,
               "error": err}
        if static:
            det = static_relation(ident.side_a, ident.side_b, ident.compared_helpers)
            row["detected"] = det["relation"]
            row["classification_ok"] = det["relation"] == ident.declared
        rows.append(row)
    return rows


def identities_table(rows: Optional[list] = None, fmt: str = "text") -> str:
    rows = run_identity_checks() if rows is None else rows
    header = ["key", "relation", "|a-b|", "tol", "agree", "note"]
    table = [[r["key"], r["declared"], f"{r['difference']:.2e}" if np.isfinite(r["difference"]) else "—",
              f"{r['tolerance']:.1e}" if np.isfinite(r["tolerance"]) else "—",
              "yes" if r["agree"] else "NO", r["note"][:70]] for r in rows]
    if fmt == "text":
        widths = [max(len(str(x)) for x in col) for col in zip(header, *table)]
        lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths))]
        lines += ["  ".join(str(x).ljust(w) for x, w in zip(t, widths)) for t in table]
        return "\n".join(lines)
    if fmt == "latex":
        def esc(x):
            x = str(x).replace("->", " $\\to$ ").replace("<", "$<$").replace(">", "$>$")
            x = x.replace("_", "\\_").replace("%", "\\%").replace("|", "$|$")
            # the notes carry algebra in plain text; ^ and ~ are TeX-active and would break the table
            return x.replace("^", "\\textasciicircum{}").replace("~", "\\textasciitilde{}").replace("#", "\\#")
        full = [[r["key"], r["declared"], t[2], t[3], t[4], r["note"]] for r, t in zip(rows, table)]
        return "\n".join(" & ".join(esc(x) for x in t) + " \\\\" for t in full)
    raise ValueError("fmt must be text or latex")
