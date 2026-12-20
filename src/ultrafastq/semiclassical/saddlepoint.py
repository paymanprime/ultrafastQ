# SPDX-License-Identifier: MIT
"""Quantum-orbit (saddle-point) strong-field approximation.

For a monochromatic driver ``E(t) = E₀ cos ωt`` (``A = −(E₀/ω) sin ωt``,
``α(t) = ∫A = (E₀/ω²) cos ωt``) the Lewenstein dipole at harmonic energy
``Ω`` is evaluated by the stationary-phase approximation over the
ionization time ``t'``, recombination time ``t`` and canonical momentum
``p``.  The saddle-point equations are

    ½[p + A(t')]² + I_p = 0,     p(t − t') + α(t) − α(t') = 0,
    ½[p + A(t)]² + I_p = Ω,

whose solutions are the complex *quantum orbits*; below the cutoff two
orbits per half cycle contribute (short and long, distinguished by their
travel time), above it they merge into one.  Each orbit carries an
amplitude and a phase; the intensity derivative of the phase,
``α_s = −∂Φ_s/∂I``, is the trajectory-phase coefficient that controls
harmonic chirp and phase matching; ``τ_s/(4ω²)`` with the orbit's real
travel time ``τ_s`` estimates it well for the long orbit and overstates it
for the short one.

Bound-state matrix elements: Lewenstein's Gaussian state (``GaussianBound``,
pole-free, the model against which the amplitudes are validated with the
grid SFA), hydrogenic 1s (``Hydrogenic1s``, whose ionization matrix element
has a pole at the saddle — supported for phases and orbit geometry only),
noble gases through ``noble_gas(name)``, and the two-centre LCAO diatomic
(``LCAODiatomic``: σ_g → cos(p·R/2), σ_u → i sin(p·R/2) interference factor).  The PPT
Coulomb factor ``(2κ³/E₀)^{Z/κ}`` (κ = √(2I_p)) can multiply the ionization
amplitude (``coulomb_correction=True``); this is the standard tunnelling
correction, not a Coulomb-corrected trajectory (CQSFA), which remains out
of scope.

Under a quantum driver the intensity distribution of the ensemble turns
the intensity-dependent phase into a *distribution of harmonic phases*;
:func:`harmonic_phase_coherence` gives the ensemble coherence factor of
each orbit's emission, the quantity that phase matching and interference
with a coherent reference see.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import root

AU_INTENSITY_WCM2 = 3.50944758e16     # 1 a.u. of intensity in W/cm²

_NOBLE = {"H": 0.5, "He": 0.9036, "Ne": 0.7925, "Ar": 0.5792, "Kr": 0.5145, "Xe": 0.4458}


# ---------------------------------------------------------------------------
# bound states
# ---------------------------------------------------------------------------

@dataclass
class Hydrogenic1s:
    """1s state with effective binding energy ``Ip`` (``κ = √(2Ip)``):
    ``d(p) = i 2^{7/2} κ^{5/2} p / [π (p² + κ²)³]``."""
    Ip: float
    name: str = "hydrogenic"

    @property
    def kappa(self) -> float:
        return float(np.sqrt(2.0 * self.Ip))

    def dipole(self, p):
        p = np.asarray(p, dtype=complex)
        k = self.kappa
        return 1j * 2.0 ** 3.5 * k ** 2.5 * p / (np.pi * (p**2 + k**2) ** 3)


@dataclass
class GaussianBound:
    """Lewenstein's Gaussian bound state (PRA 49, 2117 (1994)) with
    ``α = κ² = 2Ip``: ``d(p) = i (πα)^{-3/4} (p/α) e^{−p²/(2α)}``.  It has no
    pole at the ionization saddle (the hydrogenic ``1/(p²+κ²)³`` does), so
    it is the numerically safe choice for the stationary-phase evaluation;
    the grid SFA integrates the hydrogenic pole and does not need it."""
    Ip: float
    name: str = "gaussian"

    @property
    def kappa(self) -> float:
        return float(np.sqrt(2.0 * self.Ip))

    def dipole(self, p):
        p = np.asarray(p, dtype=complex)
        a = 2.0 * self.Ip
        return 1j * (np.pi * a) ** (-0.75) * (p / a) * np.exp(-p**2 / (2 * a))


def noble_gas(name: str, model: str = "gaussian"):
    """Effective one-electron model of H, He, Ne, Ar, Kr, Xe (Ip in a.u.);
    ``model="gaussian"`` (saddle-point safe) or ``"hydrogenic"``."""
    if name not in _NOBLE:
        raise ValueError(f"unknown atom {name!r}; choose from {sorted(_NOBLE)}")
    return GaussianBound(_NOBLE[name], name) if model == "gaussian" else Hydrogenic1s(_NOBLE[name], name)


def _noble_gas_hydrogenic(name: str) -> Hydrogenic1s:
    """Effective one-electron 1s model of H, He, Ne, Ar, Kr, Xe (Ip in a.u.)."""
    if name not in _NOBLE:
        raise ValueError(f"unknown atom {name!r}; choose from {sorted(_NOBLE)}")
    return Hydrogenic1s(_NOBLE[name], name)


@dataclass
class LCAODiatomic:
    """Two-centre LCAO diatomic (internuclear distance ``R`` along the
    field): ``d(p) = d_1s(p) × cos(pR/2)`` for σ_g, ``× i sin(pR/2)`` for σ_u
    — the two-centre interference minimum sits at ``pR = π`` (σ_g), i.e.
    at harmonic energy ``Ω = π²/(2R²) + I_p``, and at ``pR = 2π`` for σ_u.
    The factor is that of plane waves in the velocity form (the length form
    moves the zero to larger p), and the dipole is not normalized: the LCAO
    norm 2/√(2(1 + S)) of the overlap S is left out."""
    Ip: float
    R: float
    symmetric: bool = True
    name: str = "LCAO diatomic"
    model: str = "gaussian"

    def dipole(self, p):
        p = np.asarray(p, dtype=complex)
        base = (GaussianBound(self.Ip) if self.model == "gaussian" else Hydrogenic1s(self.Ip)).dipole(p)
        return base * (np.cos(p * self.R / 2) if self.symmetric else 1j * np.sin(p * self.R / 2))

    def interference_minimum_energy(self) -> float:
        """The harmonic energy of the first two-centre minimum: the first zero of the interference factor at p > 0, pR =
        π for σ_g (cos(pR/2)), Ω = π²/(2R²) + I_p, and pR = 2π for σ_u (sin(pR/2)), Ω = 2π²/R² + I_p."""
        p_min = (np.pi if self.symmetric else 2 * np.pi) / self.R
        return float(p_min**2 / 2 + self.Ip)


# ---------------------------------------------------------------------------
# classical guesses and complex saddle points
# ---------------------------------------------------------------------------

def classical_return_map(n: int = 4000) -> dict:
    """Return phase ``φ`` and kinetic energy ``K/U_p = 2(sin φ − sin φ')²`` of
    the classical orbit born at phase ``φ'`` (first return)."""
    ph_i = np.linspace(0.02, np.pi / 2 - 0.02, n)
    ph_r = np.empty(n)
    for k, a in enumerate(ph_i):
        grid = np.linspace(a + 1e-3, a + 2 * np.pi - 1e-3, 4000)
        f = np.cos(grid) - np.cos(a) + np.sin(a) * (grid - a)
        sgn = np.sign(f)
        idx = np.where(sgn[:-1] * sgn[1:] < 0)[0]
        if len(idx):
            i0 = idx[0]
            ph_r[k] = grid[i0] - f[i0] * (grid[i0 + 1] - grid[i0]) / (f[i0 + 1] - f[i0])
        else:
            ph_r[k] = np.nan
    K = 2.0 * (np.sin(ph_r) - np.sin(ph_i)) ** 2
    return {"phase_ionization": ph_i, "phase_return": ph_r, "kinetic_over_up": K,
            "cutoff_over_up": float(np.nanmax(K))}


def _classical_guesses(K_over_up: float, rmap: dict) -> list:
    """(φ', φ) pairs of the short and long classical orbits with return
    kinetic energy ``K_over_up`` (in units of U_p); at or above the cutoff
    the cutoff orbit is returned once."""
    pi_, pr, K = rmap["phase_ionization"], rmap["phase_return"], rmap["kinetic_over_up"]
    ok = np.isfinite(pr)
    pi_, pr, K = pi_[ok], pr[ok], K[ok]
    imax = int(np.argmax(K))
    if K_over_up >= K[imax]:
        return [(pi_[imax], pr[imax])]
    out = []
    # long orbit: early ionization (φ' < φ'_cutoff), short orbit: late ionization
    for sl in (slice(0, imax + 1), slice(imax, None)):
        kk, a, b = K[sl], pi_[sl], pr[sl]
        order = np.argsort(kk)
        out.append((float(np.interp(K_over_up, kk[order], a[order])),
                    float(np.interp(K_over_up, kk[order], b[order]))))
    # first is long (early birth), second short
    return out[::-1]


def _saddle_residual(x, E0, omega, Ip, Omega):
    tp = x[0] + 1j * x[1]
    t = x[2] + 1j * x[3]
    def A(s):
        return -(E0 / omega) * np.sin(omega * s)
    def al(s):
        return (E0 / omega**2) * np.cos(omega * s)
    p = -(al(t) - al(tp)) / (t - tp)
    f1 = 0.5 * (p + A(tp)) ** 2 + Ip
    f3 = 0.5 * (p + A(t)) ** 2 + Ip - Omega
    return [f1.real, f1.imag, f3.real, f3.imag]


def _orbit_root(E0: float, omega: float, Ip: float, Omega: float, x0: Sequence[float], label: str) -> dict:
    """The root of the saddle equations reached from ``x0`` (scaled phases ``x0 = [Re t', Im t', Re t, Im t]``)."""
    with np.errstate(over="ignore", invalid="ignore"):
        sol = root(_saddle_residual, x0, args=(E0, omega, Ip, Omega), method="hybr", tol=1e-12)
    tp = sol.x[0] + 1j * sol.x[1]
    t = sol.x[2] + 1j * sol.x[3]
    def al(s):
        return (E0 / omega**2) * np.cos(omega * s)
    with np.errstate(over="ignore", invalid="ignore"):
        p = -(al(t) - al(tp)) / (t - tp)
    return {"t_ion": tp, "t_rec": t, "p": p, "travel_time": float((t - tp).real),
            "label": label, "converged": bool(sol.success and np.max(np.abs(sol.fun)) < 1e-8),
            "residual": float(np.max(np.abs(sol.fun)))}


def _orbit_seeds(a: float, b: float, omega: float, gamma: float, other: Optional[tuple] = None) -> list:
    """Starting points of the saddle search from the classical birth and return phases ``(a, b)``: the imaginary part
    of the birth time first at 0.2 rad, then at the quasi-static tunnelling estimate ``asinh(gamma / |cos a|)`` (the imaginary
    part of ``omega t'`` that solves ``p + A(t') = i kappa`` at ``Re omega t' = a``, ``gamma`` the Keldysh
    parameter); with the other orbit's classical phases ``other`` (near the cutoff, where the two guesses meet and
    both searches can reach the same root), last the phases moved 0.3 rad away from the other orbit's."""
    tunnel = float(np.arcsinh(gamma / max(abs(np.cos(a)), 1e-3)))
    seeds = [[a / omega, 0.2 / omega, b / omega, 0.05 / omega],
             [a / omega, tunnel / omega, b / omega, 0.05 / omega]]
    if other is not None:
        d = np.array([a - other[0], b - other[1]])
        n = float(np.hypot(*d))
        if n > 0:
            a2, b2 = a + 0.3 * d[0] / n, b + 0.3 * d[1] / n
            t2 = float(np.arcsinh(gamma / max(abs(np.cos(a2)), 1e-3)))
            seeds.append([a2 / omega, t2 / omega, b2 / omega, 0.05 / omega])
    return seeds


def _physical(o: dict) -> bool:
    """A converged root on the physical branch: Im t' > 0 and a positive travel time."""
    return bool(o["converged"] and np.isfinite(o["travel_time"]) and np.imag(o["t_ion"]) > 0 and o["travel_time"] > 0)


def _phase_distance(o: dict, omega: float, guess: tuple) -> float:
    return float(np.hypot(np.real(o["t_ion"]) * omega - guess[0], np.real(o["t_rec"]) * omega - guess[1]))


def quantum_orbits(E0: float, omega: float, Ip: float, order: float,
                   rmap: Optional[dict] = None) -> list:
    """Complex saddle points (t', t, p) of the short and long orbits at
    harmonic ``order`` (Ω = order·ω).  Each entry: dict with ``t_ion``,
    ``t_rec``, ``p``, ``travel_time`` (real part), ``label``, ``converged``.

    Below the classical cutoff the short and the long orbit are searched from their classical birth and return phases
    (``rmap``, :func:`classical_return_map`); at and above it one orbit, labelled ``"cutoff"``.  An orbit counts as
    converged when the search reaches a root of the saddle equations on the physical branch (Im t' > 0, a positive
    travel time) that lies nearer its own classical guess than the other orbit's (so that a short orbit is never
    reported on the long branch); above the classical cutoff, of the roots the seeds reach, the one whose contribution
    decays (the larger Im(Ωt − S), the saddle that the Stokes switch keeps).  Each search starts from the classical
    phases with an imaginary birth time of 0.2 rad and, where that misses, at the quasi-static tunnelling estimate
    asinh(γ/|cos ωt'|) (γ the Keldysh parameter): the fixed seed alone misses the short orbit on much of the plateau
    where γ ≈ 1 (E0 = 0.0534, ω = 0.057, Ip = 0.5: orders 9-14 and 16, residual 0.49), and the cutoff orbit at order 21.

    Far beyond the cutoff the iteration from the classical guess can wander to large imaginary times, where the
    hyperbolic functions overflow; such an orbit is reported as not converged."""
    Up = E0**2 / (4 * omega**2)
    Omega = order * omega
    K_over_up = (Omega - Ip) / Up
    rmap = classical_return_map() if rmap is None else rmap
    if K_over_up <= 0:
        return []
    guesses = _classical_guesses(K_over_up, rmap)
    labels = ["short", "long"] if len(guesses) == 2 else ["cutoff"]
    gamma = float(omega * np.sqrt(2.0 * Ip) / E0)
    orbits = []
    for i, ((a, b), lab) in enumerate(zip(guesses, labels)):
        tried = [_orbit_root(E0, omega, Ip, Omega, x0, lab) for x0 in _orbit_seeds(a, b, omega, gamma)[:1]]
        chosen = None
        if len(guesses) == 2:
            other = guesses[1 - i]
            for k, x0 in enumerate(_orbit_seeds(a, b, omega, gamma, other)):
                o = tried[0] if k == 0 else _orbit_root(E0, omega, Ip, Omega, x0, lab)
                if k > 0:
                    tried.append(o)
                if _physical(o) and _phase_distance(o, omega, (a, b)) < _phase_distance(o, omega, other):
                    chosen = o
                    break
        else:
            tried.append(_orbit_root(E0, omega, Ip, Omega, _orbit_seeds(a, b, omega, gamma)[1], lab))
            found = [o for o in tried if _physical(o)]
            if found:
                chosen = max(found, key=lambda o: float(np.imag(Omega * o["t_rec"] - _action(o["p"], o["t_rec"],
                                                                                         o["t_ion"], E0, omega, Ip))))
        if chosen is None:
            chosen = dict(tried[0], converged=False)
        orbits.append(chosen)
    return orbits


# ---------------------------------------------------------------------------
# per-orbit amplitudes and phases
# ---------------------------------------------------------------------------

def _action(p, t, tp, E0, omega, Ip):
    """S = ∫_{t'}^{t} {½[p + A(τ)]² + I_p} dτ for the monochromatic field."""
    A0 = E0 / omega
    # ∫[p + A]²/2 = p²τ/2 + p ∫A + ½∫A²;  ∫A = α(t) − α(t');  ∫A² = A0²[τ/2 − (sin2ωt − sin2ωt')/(4ω)]
    tau = t - tp
    def alpha(s):
        return (E0 / omega**2) * np.cos(omega * s)
    int_A = alpha(t) - alpha(tp)
    int_A2 = A0**2 * (tau / 2 - (np.sin(2 * omega * t) - np.sin(2 * omega * tp)) / (4 * omega))
    return 0.5 * p**2 * tau + p * int_A + 0.5 * int_A2 + Ip * tau


def action_hessian(orbit: dict, E0: float, omega: float, Ip: float) -> np.ndarray:
    """Analytic Hessian of the saddle-point action ``S(t', t) = S(p_s(t',t), t, t')``
    with ``p_s = −[α(t) − α(t')]/(t − t')``: with ``v = p_s + A(t)``,
    ``v' = p_s + A(t')``, ``τ = t − t'``, ``E = −dA/dt``,

        S_tt   = −v²/τ − v E(t),
        S_t't' = −v'²/τ + v' E(t'),
        S_tt'  =  v v'/τ.
    """
    tp, t, p = orbit["t_ion"], orbit["t_rec"], orbit["p"]
    def A(s):
        return -(E0 / omega) * np.sin(omega * s)
    def E(s):
        return E0 * np.cos(omega * s)
    tau = t - tp
    v, vp = p + A(t), p + A(tp)
    S_tt = -v**2 / tau - v * E(t)
    S_pp = -vp**2 / tau + vp * E(tp)
    S_tp = v * vp / tau
    return np.array([[S_pp, S_tp], [S_tp, S_tt]])


def orbit_amplitude(orbit: dict, E0: float, omega: float, bound, order: float,
                    coulomb_correction: bool = False, eps: float = 1e-3) -> dict:
    """Stationary-phase amplitude of one quantum orbit, evaluated consistently
    on the single physical saddle (Im t' > 0):

        D_s = i (2π/(ε + iτ))^{3/2} · (2π/√det(iS'')) · d*(p+A(t)) E(t') d(p+A(t')) · e^{i(Ωt − S)},

    where ``S'' `` is the analytic Hessian of :func:`action_hessian`: around the saddle the phase is
    ``Ωt − S ≈ Φ_s − ½ δxᵀ S'' δx``, so the integral over ``δx = (δt', δt)`` is the Gaussian integral of
    ``exp(−½ δxᵀ (iS'') δx)``.  The square root is the product of the principal roots of the eigenvalues of ``iS''``
    (the branch each Gaussian integral fixes): the birth-time eigenvalue lies near the positive real axis
    (``iS_t't' ≈ κ|E(t')|``, the tunnelling Gaussian) and the return-time eigenvalue near the imaginary axis (a Fresnel
    integral), both away from the cut of the root on the plateau and for the decaying orbit beyond the cutoff, so the
    amplitude is continuous in the harmonic order up to the cutoff.  The
    tunnelling suppression is the imaginary part of the same exponent
    (no branch mixing).  With the hydrogenic bound state the ionization
    matrix element has a pole at the saddle and this formula is not
    valid; use :class:`GaussianBound` (Lewenstein's model), against which
    the amplitudes are validated with the grid SFA.
    """
    Ip = bound.Ip
    tp, t, p = orbit["t_ion"], orbit["t_rec"], orbit["p"]
    if np.imag(tp) < 0:
        raise ValueError("orbit is on the unphysical branch (Im t' < 0)")
    Omega = order * omega
    def A(s):
        return -(E0 / omega) * np.sin(omega * s)
    def E(s):
        return E0 * np.cos(omega * s)
    tau = t - tp
    S_act = _action(p, t, tp, E0, omega, Ip)
    phase = Omega * t - S_act                                   # Φ = Ωt − S on the physical root
    H = action_hessian(orbit, E0, omega, Ip)
    det = H[0, 0] * H[1, 1] - H[0, 1] ** 2
    # The Gaussian integral of e^{i(Ωt − S)} over (t', t) is 2π/√det(iS''), and the square root must be the one each
    # one-dimensional Gaussian integral fixes: the product of the principal roots of the eigenvalues of iS''.  The
    # principal root of the determinant itself differs from it by a sign on part of the plateau (for the short orbit,
    # everywhere in the middle plateau at 1600 nm), which swaps the short-long interference in the coherent spectrum.
    # The eigenvalues of −iS'' have the same determinant, but the birth-time one lies on the cut of the root (near the
    # negative real axis), where the sign of its small imaginary part would decide the sign of the amplitude.
    root = np.prod(np.sqrt(1j * np.linalg.eigvals(H)))
    pref = 1j * (2 * np.pi / (eps + 1j * tau)) ** 1.5 * (2 * np.pi) / root
    d_rec = np.conj(bound.dipole(p + A(t)))
    d_ion = bound.dipole(p + A(tp))
    amp = pref * d_rec * E(tp) * d_ion * np.exp(1j * phase)
    if coulomb_correction:
        kappa = np.sqrt(2 * Ip)
        amp = amp * (2 * kappa**3 / E0) ** (1.0 / kappa)      # PPT factor, Z = 1
    return {"amplitude": complex(amp), "phase": float(np.angle(amp)), "action": complex(S_act),
            "hessian_det": complex(det), "hessian_root": complex(root), "tunnelling_factor": float(np.exp(-np.imag(phase))),
            "label": orbit["label"]}


def saddle_point_spectrum(E0: float, omega: float, bound, orders: Sequence[float],
                          coulomb_correction: bool = False) -> dict:
    """Per-orbit and total dipole amplitudes over harmonic orders.

    Below the classical cutoff the total is the sum of the short and the long orbit; from the classical cutoff on it is
    the cutoff orbit alone (returned in ``"short"``), the saddle whose contribution decays.  Between the classical
    cutoff and the coalescence of the saddles (:func:`~ultrafastq.semiclassical.uniform.complex_cutoff`, about
    ``0.32 I_p/omega`` orders higher) both saddles contribute and the single orbit misses their interference: at
    1600 nm and 1e14 W/cm^2 the total lies up to 5.8 dB from the periodic SFA of the same model there (H117), within
    1.9 dB over the ten orders below the classical cutoff and within 0.9 dB two orders beyond the coalescence.
    :func:`~ultrafastq.semiclassical.uniform.uniform_spectrum` is the evaluation through the cutoff.

    ``"converged"`` marks the orders whose orbits all converged (the short and the long orbit below the classical
    cutoff, the cutoff orbit above it); an orbit that did not converge contributes nothing, and a ``RuntimeWarning``
    names its orders. Below the ionization threshold (``order * omega <= Ip``) the classical map has no return and the
    sum is empty: those orders are marked ``False`` without a warning."""
    import warnings
    rmap = classical_return_map()
    out = {"orders": np.asarray(orders, float), "short": [], "long": [], "total": [],
           "phase_short": [], "phase_long": [], "travel_short": [], "travel_long": []}
    conv: list[bool] = []
    missed: dict[str, list[float]] = {}
    for q in orders:
        orbs = quantum_orbits(E0, omega, bound.Ip, q, rmap)
        amps = {}
        for o in orbs:
            if not o["converged"]:
                missed.setdefault(o["label"], []).append(float(q))
                continue
            a = orbit_amplitude(o, E0, omega, bound, q, coulomb_correction)
            amps[o["label"]] = (a["amplitude"], o["travel_time"])
        conv.append(bool(orbs) and all(o["converged"] for o in orbs))
        s = amps.get("short", amps.get("cutoff", (0j, np.nan)))
        l = amps.get("long", (0j, np.nan))
        out["short"].append(s[0])
        out["long"].append(l[0])
        out["total"].append(s[0] + l[0])
        out["phase_short"].append(np.angle(s[0]) if s[0] != 0 else np.nan)
        out["phase_long"].append(np.angle(l[0]) if l[0] != 0 else np.nan)
        out["travel_short"].append(s[1])
        out["travel_long"].append(l[1])
    for k in ("short", "long", "total"):
        out[k] = np.asarray(out[k], complex)
    for k in ("phase_short", "phase_long", "travel_short", "travel_long"):
        out[k] = np.asarray(out[k], float)
    out["cutoff_order"] = float((bound.Ip + rmap["cutoff_over_up"] * E0**2 / (4 * omega**2)) / omega)
    out["converged"] = np.asarray(conv, bool)
    if missed:
        what = "; ".join(f"the {lab} orbit at orders {', '.join(f'{q:g}' for q in qs)}" for lab, qs in missed.items())
        warnings.warn(f"saddle_point_spectrum: no converged saddle for {what}; their terms are left out (see the "
                      f"'converged' mask)", RuntimeWarning, stacklevel=2)
    return out


def _action_intensity_derivative(orbit: dict, E0: float, omega: float) -> float:
    """``Re ∂S/∂I`` of a quantum orbit (a.u.⁻¹, intensity ``I = E₀²`` in a.u.) at its fixed saddle (t', t, p): with
    ``∫A = α(t) − α(t')`` and ``∫A²`` of :func:`_action`, both homogeneous in E₀,
    ``∂S/∂I = (p ∫A + ∫A²)/(2E₀²)``.  Because the saddle is stationary, this is the intensity derivative of the
    orbit's action along the moving saddle, the share of ``−∂Φ_s/∂I`` that the action carries (the prefactor adds
    a small rest)."""
    tp, t, p = orbit["t_ion"], orbit["t_rec"], orbit["p"]
    tau = t - tp
    int_A = (E0 / omega**2) * (np.cos(omega * t) - np.cos(omega * tp))
    int_A2 = (E0 / omega) ** 2 * (tau / 2 - (np.sin(2 * omega * t) - np.sin(2 * omega * tp)) / (4 * omega))
    return float(np.real((p * int_A + int_A2) / (2 * E0**2)))


def harmonic_phase_derivative(E0: float, omega: float, bound, order: float,
                              rel_step: float = 0.01) -> dict:
    """Trajectory-phase coefficients ``α_s = −∂Φ_s/∂I`` (a.u.⁻¹ and
    10⁻¹⁴ cm²/W) by central differences in intensity over ``±rel_step``, with the
    estimate ``τ_s/(4ω²)`` from the orbit's travel time (``semiclassical_*``).  The estimate is close for the long
    orbit; for the short orbit it overstates α several-fold (Kr at 800 nm, H17: 11.0 against 1.69 × 10⁻¹⁴ cm²/W).

    The phase difference of the two amplitudes is unwrapped against the change that the action predicts, ``−∂S/∂I ΔI``
    (:func:`_action_intensity_derivative`, averaged over the two intensities); ``wraps`` is the number of 2π added."""
    I0 = E0**2
    rmap = classical_return_map()
    out = {}
    for lab in ("short", "long"):
        ph, slope = [], []
        for f in (1 - rel_step, 1 + rel_step):
            E = np.sqrt(I0 * f)
            orbs = [o for o in quantum_orbits(E, omega, bound.Ip, order, rmap) if o["label"] == lab and o["converged"]]
            if not orbs:
                ph = None
                break
            ph.append(orbit_amplitude(orbs[0], E, omega, bound, order)["amplitude"])
            slope.append(_action_intensity_derivative(orbs[0], E, omega))
        if ph is None:
            out[lab] = {"alpha_au": float("nan"), "alpha_1e-14_cm2_W": float("nan")}
            continue
        dI = I0 * 2 * rel_step
        raw = float(np.angle(ph[1] / ph[0]))                     # the difference modulo 2π
        predicted = -0.5 * (slope[0] + slope[1]) * dI            # the action's change, −∂S/∂I ΔI
        wraps = int(np.round((predicted - raw) / (2 * np.pi)))
        dphi = raw + 2 * np.pi * wraps
        alpha = -dphi / dI
        orb = [o for o in quantum_orbits(E0, omega, bound.Ip, order, rmap) if o["label"] == lab][0]
        out[lab] = {"alpha_au": float(alpha), "alpha_1e-14_cm2_W": float(alpha / AU_INTENSITY_WCM2 * 1e14),
                    "semiclassical_au": float(orb["travel_time"] / (4 * omega**2)),
                    "semiclassical_1e-14_cm2_W": float(orb["travel_time"] / (4 * omega**2) / AU_INTENSITY_WCM2 * 1e14),
                    "travel_time": orb["travel_time"], "wraps": wraps}
    return out


def harmonic_phase_coherence(driver, mean_E0: float, omega: float, bound, order: float,
                             n_samples: int = 24, max_phase_step: float = np.pi / 4,
                             cutoff_margin: float = 0.05, max_points: int = 20000) -> dict:
    """Ensemble coherence of each orbit's harmonic emission under a quantum driver,
    ``C_s = |∫ P(E) A_s(E) dE| / ∫ P(E) |A_s(E)| dE`` over the driver's field-amplitude law ``P(E)``
    (``driver.amplitude_distribution``), with the phase standard deviation ``phase_std`` (from the
    probability-weighted mean of exp(iΦ_s)).

    The integrand oscillates: the orbit's phase moves by ``α_s ΔI`` between two fields, many radians for the long orbit
    under a strongly fluctuating driver.  The integral is therefore taken on points spaced so that neither orbit's
    phase moves by more than ``max_phase_step`` between neighbours (from the analytic slope ``∂S/∂I`` of the action),
    and at least ``n_samples`` points, by the trapezoid rule.  It runs over the fields at which the harmonic lies on
    the plateau, from the field where it sits ``cutoff_margin`` (relative) below the classical cutoff of the local
    intensity (the stationary-phase amplitudes diverge where the short and long orbits merge) to the top of the law's
    grid; below that field the harmonic has no short or long orbit, and ``probability_beyond_cutoff`` is the
    probability it carries.  A coherent driver (``driver.name == "coherent"``, whose law is a regularized delta), or a
    law narrower than 5 % of the mean field across which neither orbit's phase moves by more than 0.1 rad, is
    evaluated at the mean field alone; a narrow law that moves a phase further is integrated like a broad one (the
    long orbit at 800 nm, 1.5e14 W/cm², H21 under BSV with M = 6000 has a coherence of 0.84, which the mean field alone
    put at 1 for every law narrower than 5 %).  ``resolved`` is False (with a warning) if ``max_points`` points did not
    reach the top of the law;
    per orbit, ``n_failed`` counts plateau points where the saddle-point solve did not converge (left out).

"""
    import warnings

    rmap = classical_return_map()
    Ip = float(bound.Ip)
    labels = ("short", "long")
    E_law, P_law = driver.amplitude_distribution(mean_E0)
    E_law, P_law = np.asarray(E_law, float), np.asarray(P_law, float)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P_law[1:] + P_law[:-1]) * np.diff(E_law))])
    cdf /= cdf[-1]

    def evaluate(E):
        amps, slopes = {}, {}
        for o in quantum_orbits(float(E), omega, Ip, order, rmap):
            if o["label"] in labels and o["converged"]:
                amps[o["label"]] = orbit_amplitude(o, float(E), omega, bound, order)["amplitude"]
                slopes[o["label"]] = -_action_intensity_derivative(o, float(E), omega)     # dΦ/dI of the action
        return amps, slopes

    Omega = order * omega
    E_start = 2.0 * omega * np.sqrt(max(Omega - Ip, 0.0) / ((1.0 - cutoff_margin) * rmap["cutoff_over_up"]))
    resolved = True
    spread = np.interp(0.995, cdf, E_law) - np.interp(0.005, cdf, E_law)
    coherent, rec0 = False, None
    if getattr(driver, "name", None) == "coherent":    # a coherent driver: its law is a regularized delta
        rec0, coherent = evaluate(mean_E0), True
    elif spread < 0.05 * mean_E0:                     # a narrow law: one amplitude if no orbit's phase moves across it
        rec0 = evaluate(mean_E0)
        s0 = max((abs(v) for v in rec0[1].values()), default=0.0)
        coherent = s0 * 2.0 * float(mean_E0) * spread < 0.1        # dΦ/dI times the law's intensity spread, radians
    if coherent:                                      # an effectively coherent driver
        E_pts = np.array([float(mean_E0)])
        recs = [rec0]
        w = np.array([1.0])
        p_beyond = float(mean_E0 < E_start)
    else:
        E_lo, E_hi = max(float(E_law[0]), E_start), float(E_law[-1])
        p_beyond = float(np.interp(E_start, E_law, cdf))
        pts, recs = [], []
        if E_lo < E_hi:
            h_max = (E_hi - E_lo) / max(int(n_samples) - 1, 1)
            E = E_lo
            while True:
                rec = evaluate(E)
                pts.append(E)
                recs.append(rec)
                if E >= E_hi:
                    break
                if len(pts) >= int(max_points):
                    resolved = False
                    warnings.warn(f"harmonic_phase_coherence: {max_points} points reached E = {E / mean_E0:.3g} mean "
                                  f"fields of the law's {E_hi / mean_E0:.3g}; the coherence is not converged", UserWarning,
                                  stacklevel=2)
                    break
                s = max((abs(v) for v in rec[1].values()), default=0.0)
                h = h_max if s == 0 else min(h_max, max_phase_step / (2.0 * E * s))
                E = min(E + h, E_hi)
        E_pts = np.asarray(pts, float)
        tw = np.zeros(E_pts.size)
        if E_pts.size > 1:
            d = np.diff(E_pts)
            tw[:-1] += 0.5 * d
            tw[1:] += 0.5 * d
        w = tw * np.interp(E_pts, E_law, P_law)
    I_pts = E_pts**2
    out = {}
    for lab in labels:
        found = np.array([lab in r[0] for r in recs], bool)
        amps = np.array([r[0].get(lab, 0j) for r in recs], complex)
        slope = np.array([r[1].get(lab, 0.0) for r in recs], float)
        num = abs(np.sum(w * amps))
        den = float(np.sum(w * np.abs(amps)))
        pair = found[:-1] & found[1:]
        steps = 0.5 * np.abs(slope[:-1] + slope[1:]) * np.diff(I_pts)
        wf = w[found]
        R = abs(np.sum(wf * np.exp(1j * np.angle(amps[found])))) / np.sum(wf) if wf.size and np.sum(wf) > 0 else 0.0
        out[lab] = {"coherence": float(num / den) if den > 0 else float("nan"),
                    "phase_std": float(np.sqrt(-2 * np.log(max(R, 1e-300)))) if found.any() else float("nan"),
                    "n_contributing": int(found.sum()), "n_failed": int(np.sum(~found & (E_pts >= E_start))),
                    "max_phase_step": float(steps[pair].max()) if pair.any() else 0.0}
    return {"orbits": out, "nodes": E_pts, "weights": w, "order": float(order), "probability_beyond_cutoff": p_beyond,
            "resolved": bool(resolved)}
