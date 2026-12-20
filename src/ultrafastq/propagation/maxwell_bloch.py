# SPDX-License-Identifier: MIT
"""Stochastic Maxwell-Bloch propagation of amplified spontaneous emission and superfluorescence in one dimension.

**Model.**  Two-level emitters (upper u, lower l) in N_z slices along z, in retarded time tau = t - z/c, coupled to
one forward-propagating paraxial mode.  The field E(z, tau) is in units of sqrt(photons per unit time), so |E|^2 is a
photon flux; an emitter couples to it with the rate gamma (its spontaneous emission rate into the mode).  Slice k holds
N_k emitters with the mean coherence s_k = <sigma> = rho_ul and the populations rho_uu, rho_ll, and

    E_{k+1} = E_k + sqrt(gamma) (N_k s_k + P_k)                  (the field after slice k),
    ds/dtau      = -(Gamma_2 / 2) s + sqrt(gamma) (rho_uu - rho_ll) F_k,
    drho_uu/dtau = -Gamma_u rho_uu - sqrt(gamma) (F_k^* s + s^* F_k) + p(tau) rho_ll,
    drho_ll/dtau = +Gamma_r rho_uu - Gamma_l rho_ll + sqrt(gamma) (F_k^* s + s^* F_k) - p(tau) rho_ll,

with Gamma_2 = Gamma_u + Gamma_l + 2 gamma_phi (twice the decay of the coherence), Gamma_r <= Gamma_u the radiative
decay that feeds the lower level, p an optional incoherent pump, and E_0 the input field (vacuum: zero).  The
emitters of slice k see F_k = E_k + (1 - 1/N_k)/2 sqrt(gamma) (N_k s_k + P_k): the field before their slice and half
of the others' emission in it.  A single emitter sees the incoming field alone, its radiation reaction being in Gamma_u
(the input-output relation E_out = E_in + sqrt(gamma) sigma of a chiral waveguide), so slices of one emitter form a
cascaded system; for N_k >> 1 the rule is the midpoint rule of the continuum.

**Noise.**  Spontaneous emission enters as a stochastic polarization P_k of each slice in the wave equation (Chuchurka
et al., PRA 109, 033725 (2024) and arXiv:2402.04069): an Ornstein-Uhlenbeck process

    dP = -(Gamma_2 / 2) P dtau + xi dW,   <dW dW^*> = dtau,  <dW dW> = 0,   P(0) ~ CN(0, N (rho_uu - |s|^2)),

with the multiplier xi^2 = N [d/dtau + Gamma_2] (rho_uu - |s|^2) (``variant="hermitian"``, the Hermitian stochastic
methodology of arXiv:2402.04069, the default; negative arguments are set to zero and counted) or xi^2 = N Gamma_2 rho_uu
(``variant="phenomenological"``). The atomic equations carry no noise; the fields and
coherences stay Hermitian (E^* is the conjugate), so a trajectory's photon numbers are real. Normally ordered field
moments are trajectory averages of |E|^2, |E|^4.

**Why the Hermitian multiplier is the default**.  Without a field (independent emitters, or one emitter,
which sees the incoming vacuum alone) s stays zero and the per-emitter variance V = <|P|^2>/N of the polarization obeys
dV/dtau = -Gamma_2 V + xi^2/N from V(0) = rho_uu0.  The Hermitian multiplier is the generalized Einstein relation of the
normally ordered noise: it keeps V = rho_uu - |s|^2 at every time, so N emitters radiate gamma N rho_uu, the exact
spontaneous emission (``cascaded_exact``).  The phenomenological one gives V = e^{-Gamma_2 tau} + Gamma_2 (e^{-Gamma_u tau}
- e^{-Gamma_2 tau})/(Gamma_2 - Gamma_u) for emitters starting in the upper level, Gamma_2/(Gamma_2 - Gamma_u) times
rho_uu at late times: it meets the Hermitian variant only for Gamma_2 >> Gamma_u (dephasing-dominated coherences), and
for radiatively broadened emitters (Gamma_2 = Gamma_u) it gives (1 + Gamma_u tau) e^{-Gamma_u tau}, twice the exact
photon number of one emitter (2.00 against 1 for tau -> infinity; 1.93 by tau = 4 / Gamma_u).

**Domain of the noise models**: for one emitter the Hermitian variant gives the exact output (0.9915 +- 0.0051 with
20,000 trajectories); for a cascade of n single emitters (one per slice, gamma 0.6, Gamma_u 1, all excited) it
overestimates the emitted photons by 2.8 +- 0.6 % (n = 2) and 6.1 +- 0.6 % (n = 4) (20,000 trajectories), 5.2-7.5 % for
4-7 (the independent-code runs, 256,000 trajectories), the same at 4 and 16 steps per interval: a property of the stochastic equations
(their closure of the emitters' correlations), not of the step. The phenomenological variant overestimates them by 60-85
%. Neither is a few-emitter method; for many emitters per slice the linear regime meets the two-point closure (cell
maxwell-bloch-linear-closure).

**Integration.** Stochastic Heun in tau: a predictor-corrector for the atomic drift, the polarization advanced by the
exact Ornstein-Uhlenbeck step with the multiplier at the start of the step (Ito), the field rebuilt along z at every
stage; S trajectories batched as rows. The step is explicit, so it has to resolve the fastest rate of the drift: the
decays (Gamma_2 / 2, Gamma_u, Gamma_l) and the Rabi frequency 2 sqrt(gamma) |F_k| of the emitters, at most gamma (n + 10
sqrt n) with n = sum_k N_k (the coherent field of the whole medium, |s| <= 1/2, and five standard deviations of the
noise in it). :func:`simulate` takes at least ceil(Delta tau rate / 2) steps per interval Delta tau (``substeps`` is the
minimum); beyond the bound the burst of superfluorescence diverges (for slices of many emitters at gamma n h of 3 to 4:
the populations leave [0, 1], then overflow to NaN). The bound keeps the step finite, not converged: at gamma n >~ 10^3
the burst still overshoots the populations, and slices of a few emitters with the Hermitian variant (whose multiplier
grows with the Rabi frequency) can need smaller steps; compare with a larger ``substeps``. A strong input field or pump
adds its own rate (2 sqrt(gamma) |E_0|, p), which ``substeps`` has to resolve. **Convergence in the step along one noise
path**: with ``brownian_steps`` = B every interval draws B Ornstein-Uhlenbeck increments of the polarization noise
whatever the step, and a step of m of them uses their exact aggregate sum_i e^{-Gamma_2 (m - 1 - i) h_B / 2} (the
increment i) for its multiplier, the same path at every step count that divides B: the photons of two step counts then
differ by the step error alone, without the sampling noise of independent paths (``maxwell_bloch_cascade_domain``: at 64
times C12's coupling the photons converge from 29 to 464 steps per interval). Without it (the default) every step draws
its own increment, as in the releases before. Diagnostics: the Hill tail index of the output photon numbers and the
half-sample drift of the mean intensity (``phasespace.diagnostics``), the count of clipped multipliers, the largest
output flux (spikes), and the largest number of steps per interval.

**Checks** (``benchmarks.records_engines_molecules_uq``): in the linear regime (no depletion) the mean output flux
against the two-point closure (:func:`linear_closure`: the Green's function of the linear equations, I_1 Bessel kernels,
with the same noise model, evaluated by quadrature) within the sampling error, and g2 = 2 (a Gaussian field: the
cumulant ladder stops at its second rung); a few emitters against the exact cascaded master equation
(:func:`cascaded_exact`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

__all__ = ["MaxwellBlochMedium", "simulate", "linear_closure", "cascaded_exact", "to_field_object", "VARIANTS"]

VARIANTS = ("phenomenological", "hermitian")

# the largest step of simulate in units of the fastest rate of the drift (module docstring, Integration)
_STEP_BOUND = 2.0


@dataclass(frozen=True)
class MaxwellBlochMedium:
    """The medium of the module docstring: ``atoms`` per slice (a number or one per slice), the coupling ``gamma`` to
    the mode, the decay rates ``gamma_u`` (upper, total), ``gamma_r`` (radiative, feeding the lower level; default
    gamma_u), ``gamma_l`` (lower) and the pure dephasing ``gamma_phi``; the initial populations ``rho_uu0``,
    ``rho_ll0`` and the incoming coherence ``s0`` (zero)."""
    atoms: Any
    gamma: float
    gamma_u: float
    gamma_r: Optional[float] = None
    gamma_l: float = 0.0
    gamma_phi: float = 0.0
    rho_uu0: float = 1.0
    rho_ll0: float = 0.0
    n_slices: Optional[int] = None

    @property
    def N(self) -> np.ndarray:
        a = np.asarray(self.atoms, float).reshape(-1)
        if a.size == 1 and self.n_slices is not None:
            a = np.full(int(self.n_slices), float(a[0]))
        return a

    @property
    def Gamma_2(self) -> float:
        return float(self.gamma_u + self.gamma_l + 2.0 * self.gamma_phi)

    @property
    def Gamma_r(self) -> float:
        return float(self.gamma_u if self.gamma_r is None else self.gamma_r)


def _fields(med: MaxwellBlochMedium, s: np.ndarray, P: np.ndarray, E0: np.ndarray) -> np.ndarray:
    """The field the emitters of every slice see (S, Nz) and the output (S,): the field entering slice k,
    E_k = E0 + sqrt(gamma) sum_{k'<k} (N s + P), plus the share (1 - 1/N_k)/2 of the slice's own emission (the emitters
    of an extended slice see on average half of the others' radiation: the midpoint rule of the continuum, while a slice
    of one emitter sees the incoming field alone)."""
    N = med.N
    src = np.sqrt(med.gamma) * (N[None, :] * s + P)
    cum = np.cumsum(src, axis=1)
    Ein = np.concatenate([np.zeros_like(cum[:, :1]), cum[:, :-1]], axis=1) + E0[:, None]
    share = 0.5 * np.where(N > 1.0, 1.0 - 1.0 / np.maximum(N, 1.0), 0.0)
    return Ein + share[None, :] * src, E0 + cum[:, -1]


def _drift(med: MaxwellBlochMedium, s, ruu, rll, Ein, pump):
    g = np.sqrt(med.gamma)
    work = g * 2.0 * np.real(np.conj(Ein) * s)
    ds = -0.5 * med.Gamma_2 * s + g * (ruu - rll) * Ein
    duu = -med.gamma_u * ruu - work + pump * rll
    dll = med.Gamma_r * ruu - med.gamma_l * rll + work - pump * rll
    return ds, duu, dll


def simulate(medium: MaxwellBlochMedium, tau: Sequence[float], n_traj: int, *, variant: str = "hermitian",
             seed: Any = 0, pump: Optional[Callable[[float], float]] = None, input_field: Optional[Callable[[float], complex]] = None,
             substeps: int = 1, record_every: int = 1, keep_fields: bool = False,
             brownian_steps: Optional[int] = None) -> dict[str, Any]:
    """Stochastic Maxwell-Bloch trajectories (module docstring) on the uniform grid ``tau`` (at least ``substeps`` Heun
    steps per interval, more where the step's stability bound asks for them), ``n_traj`` of them batched. Returns the
    output field E_out (S, n_tau) when ``keep_fields``, the mean output flux <|E|^2> and <|E|^4> with standard errors,
    g2 = <|E|^4> / <|E|^2>^2, the mean populations of every slice, the emitted photons per trajectory, and the
    diagnostics. ``brownian_steps`` (a multiple of every interval's step count) draws that many noise increments per
    interval and aggregates them exactly onto the steps: runs with the same seed and different step counts then follow
    one noise path (module docstring, Integration). ``variant`` is ``"hermitian"`` by default: exact for one emitter
    (0.9915 +- 0.0051 of ``cascaded_exact`` with 20,000 trajectories), 3-7 % high for cascades of 2-7 single emitters
    (module docstring, Domain); ``"phenomenological"``, the default before, doubles the photons of one radiatively
    broadened emitter (gamma 0.6, Gamma_u 1, tau 0-4: 1.967 +- 0.008 times ``cascaded_exact`` at one step per interval
    and 1.934 +- 0.008 at 16, against 1.925 of the closed form (1 + Gamma_u tau) e^{-Gamma_u tau}, which tends to 2 for
    long times; 2.04 at one step per interval over tau 0-8) and meets the Hermitian variant only for Gamma_2 >> Gamma_u."""
    from ..phasespace.diagnostics import half_sample_drift, hill_tail_index
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    tau = np.asarray(tau, float)
    rng = np.random.default_rng(seed)
    S = int(n_traj)
    N = medium.N
    Nz = N.size
    G2 = medium.Gamma_2
    s = np.zeros((S, Nz), complex)
    ruu = np.full((S, Nz), float(medium.rho_uu0))
    rll = np.full((S, Nz), float(medium.rho_ll0))
    v0 = np.maximum(N * (medium.rho_uu0 - 0.0), 0.0)
    P = np.sqrt(v0 / 2.0)[None, :] * (rng.normal(size=(S, Nz)) + 1j * rng.normal(size=(S, Nz)))
    pfun = pump if pump is not None else (lambda tt: 0.0)
    efun = input_field if input_field is not None else (lambda tt: 0.0)
    n_t = tau.size
    out_E = np.empty((S, n_t), complex) if keep_fields else None
    I1 = np.empty(n_t)
    I1e = np.empty(n_t)
    I2 = np.empty(n_t)
    I2e = np.empty(n_t)
    pop_u = np.empty((n_t, Nz))
    clipped = 0
    photons = np.zeros(S)
    prev_flux = None
    # the fastest rate of the drift: the decays and the largest Rabi frequency, gamma (n + 10 sqrt n) (module docstring)
    n_tot = float(N.sum())
    rabi = float(medium.gamma) * (n_tot + 10.0 * np.sqrt(n_tot))
    rate = max(rabi, 0.5 * G2, float(medium.gamma_u), float(medium.gamma_l))
    most_steps = int(substeps)

    def record(j: int, Eout: np.ndarray) -> None:
        f = np.abs(Eout) ** 2
        I1[j], I1e[j] = f.mean(), f.std() / np.sqrt(S)
        I2[j], I2e[j] = (f**2).mean(), (f**2).std() / np.sqrt(S)
        pop_u[j] = ruu.mean(axis=0)
        if keep_fields:
            out_E[:, j] = Eout
    E0 = np.full(S, complex(efun(float(tau[0]))))
    _, Eout = _fields(medium, s, P, E0)
    record(0, Eout)
    prev_flux = np.abs(Eout) ** 2
    for j in range(1, n_t):
        dtau = tau[j] - tau[j - 1]
        steps = max(int(substeps), int(np.ceil(rate * dtau / _STEP_BOUND - 1e-9)))   # h rate <= _STEP_BOUND
        most_steps = max(most_steps, steps)
        h = dtau / steps
        agg = None
        if brownian_steps is not None:
            nb = int(brownian_steps)
            if nb % steps:
                raise ValueError(f"brownian_steps = {nb} is not a multiple of the {steps} steps of interval {j}")
            m = nb // steps
            hb = dtau / nb
            db = np.exp(-0.5 * G2 * hb)
            sb = np.sqrt((1.0 - db**2) / G2) if G2 > 0 else np.sqrt(hb)
            dh = np.exp(-0.5 * G2 * h)
            sh = np.sqrt((1.0 - dh**2) / G2) if G2 > 0 else np.sqrt(h)
            agg = (db ** np.arange(m - 1, -1, -1)) * (sb / sh)                       # the weights of one step's increments
        for k in range(steps):
            t0 = tau[j - 1] + k * h
            E0 = np.full(S, complex(efun(t0)))
            Ein, _ = _fields(medium, s, P, E0)
            pu = float(pfun(t0))
            ds, duu, dll = _drift(medium, s, ruu, rll, Ein, pu)
            if variant == "phenomenological":
                xi2 = N[None, :] * G2 * ruu
            else:
                c = ruu - np.abs(s) ** 2
                dc = duu - 2.0 * np.real(np.conj(s) * ds)
                xi2 = N[None, :] * (dc + G2 * c)
            neg = xi2 < 0
            clipped += int(np.count_nonzero(neg))
            xi = np.sqrt(np.where(neg, 0.0, xi2))
            # the Ornstein-Uhlenbeck polarization over the step, exactly for the multiplier at the step's start
            decay = np.exp(-0.5 * G2 * h)
            spread = np.sqrt((1.0 - decay**2) / G2) if G2 > 0 else np.sqrt(h)
            if agg is None:
                eta = np.sqrt(0.5) * (rng.normal(size=(S, Nz)) + 1j * rng.normal(size=(S, Nz)))
            else:                                    # the fine increments in one order for every step count
                eta = np.zeros((S, Nz), complex)
                for wi in agg:
                    eta += wi * np.sqrt(0.5) * (rng.normal(size=(S, Nz)) + 1j * rng.normal(size=(S, Nz)))
            # predictor
            s_p, uu_p, ll_p = s + ds * h, ruu + duu * h, rll + dll * h
            P_p = P * decay + xi * spread * eta
            E1 = np.full(S, complex(efun(t0 + h)))
            Ein_p, _ = _fields(medium, s_p, P_p, E1)
            ds2, duu2, dll2 = _drift(medium, s_p, uu_p, ll_p, Ein_p, float(pfun(t0 + h)))
            s = s + 0.5 * (ds + ds2) * h
            ruu = ruu + 0.5 * (duu + duu2) * h
            rll = rll + 0.5 * (dll + dll2) * h
            P = P_p
        _, Eout = _fields(medium, s, P, np.full(S, complex(efun(float(tau[j])))))
        flux = np.abs(Eout) ** 2
        photons += 0.5 * (flux + prev_flux) * (tau[j] - tau[j - 1])
        prev_flux = flux
        record(j, Eout)
    diag = {"clipped_multipliers": clipped, "hill_tail_index": float(hill_tail_index(photons)) if S >= 40 else float("nan"),
            "half_sample_drift": float(half_sample_drift(photons)) if S >= 4 else float("nan"),
            "max_flux": float(np.max(I1)) if S else float("nan"),
            "substeps": most_steps}
    out = {"tau": tau, "flux": I1, "flux_err": I1e, "flux2": I2, "flux2_err": I2e,
           "g2": I2 / np.maximum(I1, 1e-300) ** 2, "pop_u": pop_u, "photons": photons, "diagnostics": diag,
           "variant": variant, "n_traj": S}
    if keep_fields:
        out["E_out"] = out_E
    return out


def _bessel_ratio(x: np.ndarray) -> np.ndarray:
    """F(x) = I_1(2 sqrt x)/sqrt x for x >= 0 and J_1(2 sqrt(-x))/sqrt(-x) for x < 0 (entire; F(0) = 1)."""
    from scipy.special import ive, j1
    x = np.asarray(x, float)
    out = np.ones_like(x)
    pos = x > 1e-12
    neg = x < -1e-12
    r = np.sqrt(x[pos])
    out[pos] = ive(1, 2.0 * r) * np.exp(2.0 * r) / r
    r = np.sqrt(-x[neg])
    out[neg] = j1(2.0 * r) / r
    return out


def linear_closure(medium: MaxwellBlochMedium, tau: Sequence[float], *, variant: str = "hermitian",
                   n_z: int = 48, n_fine: int = 2001) -> np.ndarray:
    """The two-point closure of the linear regime: the mean output flux <|E_out(tau)|^2> of the linearized equations
    (populations frozen at their field-free evolution, rho_uu = rho_uu0 e^{-Gamma_u tau} and rho_ll from its decay)
    driven by the stochastic polarization of ``variant``, from their Green's function in the continuum limit of a uniform
    medium of n = sum_k N_k emitters over the unit length.  With the coherence decay removed (E = e^{-Gamma_2 tau/2} E~,
    the same for s and P) and u(tau) = int_0^tau D (D = rho_uu - rho_ll):

        E~(1, tau) = sqrt(gamma) int_0^1 dz [P~(z, tau) + int_0^tau K_z(tau, tau') P~(z, tau') dtau'],
        K_z(tau, tau') = c F(c (u(tau) - u(tau'))) D(tau'),   c = gamma n (1 - z),   F(x) = I_1(2 sqrt x)/sqrt x,

    the resolvent of the Volterra equation dE~/dz = gamma n int_0^tau D E~ dtau' + sqrt(gamma) P~ (exact for any
    D(tau)).  The polarization per emitter has <P(tau1) P^*(tau2)> = e^{-Gamma_2 |tau1 - tau2|/2} V(min) with
    dV/dtau = -Gamma_2 V + xi^2, V(0) = rho_uu0, so <P~(tau1) P~^*(tau2)> = n W(min), W = e^{Gamma_2 tau} V, and

        <|E_out|^2> = gamma n e^{-Gamma_2 tau} int_0^1 dz [W(tau) + 2 int K W + int int K K W(min)],

    evaluated on ``n_fine`` points in tau (trapezoids) and ``n_z`` Gauss-Legendre nodes in z. ``variant`` is the noise
    model of :func:`simulate`, and has its default (``"hermitian"``)."""
    tau = np.asarray(tau, float)
    N = medium.N
    if not np.allclose(N, N[0]):
        raise ValueError("the closure is for a uniform medium")
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    n = float(N.sum())
    G2, Gu, Gl, Gr = medium.Gamma_2, float(medium.gamma_u), float(medium.gamma_l), medium.Gamma_r
    tf = np.linspace(0.0, float(tau[-1]), int(n_fine))
    h = tf[1] - tf[0]
    ruu = medium.rho_uu0 * np.exp(-Gu * tf)
    if abs(Gl - Gu) > 1e-14:
        rll = medium.rho_ll0 * np.exp(-Gl * tf) + Gr * medium.rho_uu0 * (np.exp(-Gu * tf) - np.exp(-Gl * tf)) / (Gl - Gu)
    else:
        rll = (medium.rho_ll0 + Gr * medium.rho_uu0 * tf) * np.exp(-Gl * tf)
    D = ruu - rll
    xi2 = G2 * ruu if variant == "phenomenological" else np.maximum((G2 - Gu) * ruu, 0.0)   # d(rho_uu)/dtau = -Gu rho_uu
    V = medium.rho_uu0 * np.exp(-G2 * tf) + np.exp(-G2 * tf) * np.concatenate(
        [[0.0], np.cumsum(0.5 * h * ((xi2 * np.exp(G2 * tf))[1:] + (xi2 * np.exp(G2 * tf))[:-1]))])
    W = np.exp(G2 * tf) * V
    u = np.concatenate([[0.0], np.cumsum(0.5 * h * (D[1:] + D[:-1]))])
    zeta, wz = np.polynomial.legendre.leggauss(int(n_z))
    zeta = 0.5 * (zeta + 1.0)           # 1 - z
    wz = 0.5 * wz
    g = float(medium.gamma)
    out = np.empty(tau.size)
    for jj, tt in enumerate(tau):
        m = int(round(tt / h)) + 1 if tf[-1] > 0 else 1
        m = min(max(m, 1), tf.size)
        if m == 1:
            out[jj] = g * n * W[0]
            continue
        wts = np.full(m, h)
        wts[0] *= 0.5
        wts[-1] *= 0.5
        du = u[m - 1] - u[:m]
        Wt = W[:m]
        total = 0.0
        for zz, w in zip(zeta, wz):
            c = g * n * zz
            KW = c * _bessel_ratio(c * du) * D[:m] * wts
            cross = 2.0 * np.sum(KW * Wt)
            cs = np.cumsum(KW[::-1])[::-1]
            double = np.sum(KW * Wt * (2.0 * cs - KW))
            total += w * (W[m - 1] + cross + double)
        out[jj] = g * n * total * np.exp(-G2 * tf[m - 1])
    return out


def cascaded_exact(n_atoms: int, gamma: float, gamma_u: float, tau: Sequence[float], *, gamma_phi: float = 0.0,
                   excited: Optional[Sequence[int]] = None) -> dict[str, np.ndarray]:
    """The exact cascaded master equation of ``n_atoms`` two-level emitters on a chiral mode (Gardiner, PRL 70, 2269
    (1993); Carmichael, PRL 70, 2273 (1993)): the output operator C = sqrt(gamma) sum_j sigma_j, the cascade Hamiltonian
    H = (i gamma / 2) sum_{j > k} (sigma_k^dag sigma_j - sigma_j^dag sigma_k) (atom j downstream of k), the decay into the
    other modes gamma_u - gamma per emitter and the dephasing gamma_phi:

        drho/dtau = -i [H, rho] + D[C] rho + sum_j (gamma_u - gamma) D[sigma_j] rho + sum_j 2 gamma_phi D[sigma_j^dag sigma_j] rho,

    from all emitters excited (or those in ``excited``); the output flux <C^dag C>(tau) and its normally ordered square
    <C^dag2 C^2>, and the upper populations.  Dense, 2^n states (n <= 7)."""
    from scipy.integrate import solve_ivp
    n = int(n_atoms)
    if n > 7:
        raise ValueError("the dense cascaded master equation is for n <= 7")
    sm = np.array([[0, 0], [1, 0]], complex)          # |g><e| with basis (e, g)
    I2 = np.eye(2)

    def op(o, j):
        out = np.array([[1.0 + 0j]])
        for k in range(n):
            out = np.kron(out, o if k == j else I2)
        return out
    S = [op(sm, j) for j in range(n)]
    C = np.sqrt(gamma) * sum(S)
    H = np.zeros_like(C)
    for j in range(n):
        for k in range(j):
            H = H + 0.5j * gamma * (S[k].conj().T @ S[j] - S[j].conj().T @ S[k])
    Ls = [C] + [np.sqrt(max(gamma_u - gamma, 0.0)) * Sj for Sj in S] + [np.sqrt(2 * gamma_phi) * (Sj.conj().T @ Sj) for Sj in S]
    dim = 2**n
    exc = list(range(n)) if excited is None else list(excited)
    psi = np.array([1.0 + 0j])
    for k in range(n):
        psi = np.kron(psi, np.array([1.0, 0.0]) if k in exc else np.array([0.0, 1.0]))
    rho0 = np.outer(psi, psi.conj())
    LdL = sum(L.conj().T @ L for L in Ls)
    Heff = H - 0.5j * LdL

    def rhs(t, y):
        r = y.reshape(dim, dim)
        d = -1j * (Heff @ r - r @ Heff.conj().T) + sum(L @ r @ L.conj().T for L in Ls)
        return d.reshape(-1)
    tau = np.asarray(tau, float)
    sol = solve_ivp(rhs, (tau[0], tau[-1]), rho0.reshape(-1), t_eval=tau, method="DOP853", rtol=1e-10, atol=1e-12)
    CdC = C.conj().T @ C
    C2 = C @ C
    flux = np.array([np.real(np.trace(CdC @ sol.y[:, i].reshape(dim, dim))) for i in range(tau.size)])
    flux2 = np.array([np.real(np.trace(C2.conj().T @ C2 @ sol.y[:, i].reshape(dim, dim))) for i in range(tau.size)])
    pops = np.array([[np.real(np.trace(S[j].conj().T @ S[j] @ sol.y[:, i].reshape(dim, dim))) for j in range(n)]
                     for i in range(tau.size)])
    return {"tau": tau, "flux": flux, "flux2": flux2, "pop_u": pops}


def to_field_object(result: dict[str, Any], *, omega: Optional[float] = None, label: str = "Maxwell-Bloch output") -> Any:
    """The output of :func:`simulate` (``keep_fields=True``) as a ``fields.FieldObject``: the envelope
    trajectories E_out(tau) as weighted samples of a non-Gaussian part in the P representation (their averages are the
    normally ordered moments), one mode per time point (the pattern of mode j is the indicator of time j: the real part
    of the envelope, or with ``omega`` the real field 2 Re[E e^{-i omega tau}]) and the moment-matched Gaussian part."""
    from ..fields import FieldObject, NonGaussianPart
    from ..phasespace import GaussianState
    if "E_out" not in result:
        raise ValueError("simulate with keep_fields=True")
    E = np.asarray(result["E_out"], complex)
    ng = NonGaussianPart("samples", E, representation="P", note="stochastic Maxwell-Bloch trajectories (normally ordered)")
    m = ng.moments()
    K = E.shape[1]
    st = GaussianState(m["mu"], m["N"] + 1e-14 * np.eye(K), m["M"])
    tau = np.asarray(result["tau"], float)
    G = np.zeros((2 * K, K))
    if omega is None:                     # the real part of the envelope
        G[np.arange(K), np.arange(K)] = 1.0
    else:                                 # the real field 2 Re[E e^{-i omega tau}] (eps = 1 per time point)
        G[np.arange(K), np.arange(K)] = 2.0 * np.cos(float(omega) * tau)
        G[K + np.arange(K), np.arange(K)] = 2.0 * np.sin(float(omega) * tau)
    carrier = st.mean_real() @ G
    return FieldObject(tau, carrier, G, st, omega, 0.0, None, None, ng, label,
                       {"units": "sqrt(photons per unit time)", "t_label": "τ (in the inverse units of the medium's rates)"})
