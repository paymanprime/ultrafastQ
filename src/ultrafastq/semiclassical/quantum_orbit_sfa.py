# SPDX-License-Identifier: MIT
"""Quantum orbits for pulses, with depletion: a fast route to the SFA spectrum of a sin^2 pulse whose cost grows
linearly with the pulse length.

The Lewenstein dipole of :func:`semiclassical.sfa.sfa_dipole_response` is, for every recombination time t,

    X(t) = i int dt' (eps + i tau/2)^{-3/2} d*(v) E(t') d(v') exp(-i S(t, t')) a(t) a(t'),

with tau = t - t', the stationary momentum p = -(alpha(t) - alpha(t'))/tau (alpha = int A), v = p + A(t),
v' = p + A(t') and S = I_p tau + p^2 tau/2 + p (alpha(t) - alpha(t')) + (int A^2)/2 over [t', t].  The grid SFA sums
the birth times on the time grid, at a cost of O(n_t^2).  Here the birth integral is taken by stationary phase at its
complex saddles, the quantum orbits: for every recombination time on the grid, the births t'_s with
v'(t'_s)^2/2 + I_p = 0, found from the classical births (v' = 0) of the first returns and continued into the complex
plane (Im t'_s > 0) by Newton's method, with continuation from neighbouring births where the field is weak.  Each orbit
contributes

    X_s(t) = i (eps + i tau_s/2)^{-3/2} d*(v) E(t'_s) d(v'_s) a(t) <a>(t'_s) sqrt(2 pi / (i S''_s)) exp(-i S_s),

S'' = d^2 S/dt'^2 at fixed t = -v'^2/tau + v' E(t') (the principal root is the steepest-descent direction of a contour
run from left to right; Re(i S'') ~ kappa |E(t'_cl)| > 0), and <a> is the survival amplitude averaged over the saddle's
width, as the birth integral of the grid SFA averages its steps at the field maxima.  The field is continued to complex
times in closed form (:class:`SinSquaredPulse`: the library's sin^2 envelope of the field with a carrier-envelope
phase); the bound state is Lewenstein's Gaussian state (the 1s dipole has a pole at the tunnelling saddle) and the
recombination element is continued analytically, d*(v) = conj(d(conj v)).

The orbits born in one half-cycle of the field form a family whose return energy rises to the family's cutoff (short
orbits) and falls after it (long orbits).  Each family's dipole is transformed on its own (Hann window, -Omega^2 D, the
grid SFA's spectrum).  Two things keep the spectrum free of the broadband floor that a sum of saddle terms on a time
grid would otherwise have:

* the scan of excursion times (``tau_min`` to ``returns`` cycles) is entered and left through Gaussian edges five widths
  from its ends (width ``taper``/10 cycles), which hold only slow returns of the lowest orders;
* beyond its cutoff a family emits only its Airy tail: from ``tail_start`` orders beyond the cutoff the transform is
  replaced (over two orders) by the stationary phase of the decaying complex saddle, followed outward to
  ``tail_orders`` orders for all families at once; a family whose saddle does not continue its transform is cut off
  smoothly instead.

Validated against the grid SFA with the same bound state (``docs/quantum_orbits.py``, record ``quantum_orbits``):
the plateau peaks, and the -25 dB end on the odd-harmonic peak envelope, from 8 to 100 cycles; the end against the median
of the dense spectrum up to 32 cycles.  At 100 cycles that median end reads the spectrum about twelve orders beyond the
cutoff, some 65 dB below the peaks, below what the saddle terms resolve.

``branch``: "short" and "long" split every family at its cutoff time (a C-infinity step of ``split_width`` cycles) and
share the tail beyond the cutoff (half the amplitude each), so short + long = all exactly; the cutoff region, where the
two orbits merge, has no separate amplitude.  A diagnostic: its low orders carry the leakage of the edges."""
from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["SinSquaredPulse", "quantum_orbit_births", "quantum_orbit_dipole_response", "QuantumOrbitJet", "BRANCHES"]

BRANCHES = ("all", "short", "long")


class SinSquaredPulse:
    """E(t) = E0 sin^2(pi t / t_end) cos(omega t + cep) on [0, t_end] in closed form, continued to complex t: three
    cosines (frequencies omega and omega +- 2 pi / t_end), with A = -int_0^t E, alpha = int_0^t A and int_0^t A^2."""

    def __init__(self, E0: float, omega: float, t_end: float, cep: float = 0.0):
        wt = 2 * np.pi / float(t_end)
        self.c = np.array([0.5, -0.25, -0.25]) * float(E0)
        self.w = np.array([omega, omega + wt, omega - wt], float)
        self.phi = float(cep)
        self.a = -self.c / self.w                                   # A = a0 + sum a_k sin(w_k t + phi)
        self.a0 = float(np.sum(self.c * np.sin(self.phi) / self.w))

    def E(self, t):
        t = np.asarray(t)
        return sum(c * np.cos(w * t + self.phi) for c, w in zip(self.c, self.w))

    def A(self, t):
        t = np.asarray(t)
        return self.a0 + sum(a * np.sin(w * t + self.phi) for a, w in zip(self.a, self.w))

    def alpha(self, t):
        t = np.asarray(t)
        return sum(-c * ((np.cos(self.phi) - np.cos(w * t + self.phi)) / w**2 - t * np.sin(self.phi) / w)
                   for c, w in zip(self.c, self.w))

    @staticmethod
    def _int_cos(om, th, t):
        """int_0^t cos(om tau + th) dtau."""
        if abs(om) < 1e-14:
            return t * np.cos(th)
        return (np.sin(om * t + th) - np.sin(th)) / om

    def intA2(self, t):
        t = np.asarray(t)
        phi, a0 = self.phi, self.a0
        out = a0 * a0 * t
        for a, w in zip(self.a, self.w):
            out = out + 2 * a0 * a * (np.cos(phi) - np.cos(w * t + phi)) / w
        for ak, wk in zip(self.a, self.w):
            for al, wl in zip(self.a, self.w):
                out = out + 0.5 * ak * al * (self._int_cos(wk - wl, 0.0, t) - self._int_cos(wk + wl, 2 * phi, t))
        return out


def _smoothstep(x):
    """0 for x <= 0, 1 for x >= 1, and exp(-1/x) / (exp(-1/x) + exp(-1/(1-x))) between: smooth to every order, with
    every derivative zero at both ends."""
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        a = np.where(x > 0, np.exp(-1.0 / np.where(x > 0, x, 1.0)), 0.0)
        b = np.where(x < 1, np.exp(-1.0 / np.where(x < 1, 1.0 - x, 1.0)), 0.0)
        out = np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, a / (a + b)))
    return out


def quantum_orbit_births(pulse: SinSquaredPulse, t: np.ndarray, Ip: float, omega: float, *, returns: float = 1.0,
                         tau_min: float = 0.15, n_tau_per_cycle: int = 160, newton_iters: int = 40) -> dict:
    """The complex birth times of every quantum orbit recombining at each real time of ``t``: the classical births
    (v' = 0) with excursion times between ``tau_min`` and ``returns`` optical cycles, found on a scan of the excursion
    time and refined by bisection, then continued to the tunnelling saddle v'^2/2 + I_p = 0 by Newton's method from
    t'_cl + i kappa/|E(t'_cl)| (Im t' > 0).  Returns flat arrays (one entry per orbit): the index of its recombination
    time, the complex birth time, the classical birth time, the return rank (1 = the first return of that
    recombination time) and a convergence flag."""
    T = 2 * np.pi / omega
    t = np.asarray(t, float)
    taus = np.linspace(float(tau_min) * T, float(returns) * T, max(8, int(n_tau_per_cycle * (float(returns) - float(tau_min)))))

    def g(tt, tau):                                       # classical birth condition p + A(t - tau) = 0
        tp = tt - tau
        p = -(pulse.alpha(tt) - pulse.alpha(tp)) / tau
        return p + pulse.A(tp)

    G = g(t[:, None], taus[None, :])
    valid = (t[:, None] - taus[None, :]) > 0.0           # births inside the pulse
    s = np.sign(G)
    cross = (s[:, :-1] * s[:, 1:] < 0) & valid[:, 1:]
    rows, cols = np.nonzero(cross)
    lo, hi = taus[cols], taus[cols + 1]
    tt = t[rows]
    glo = G[rows, cols]
    for _ in range(40):                                   # bisection on every bracket at once
        mid = 0.5 * (lo + hi)
        gm = g(tt, mid)
        left = np.sign(gm) == np.sign(glo)
        lo, glo = np.where(left, mid, lo), np.where(left, gm, glo)
        hi = np.where(left, hi, mid)
    tau_cl = 0.5 * (lo + hi)
    tp_cl = tt - tau_cl
    # return rank: the order of the excursion times at one recombination time
    order = np.lexsort((tau_cl, rows))
    rank = np.empty(rows.size, int)
    r_sorted = rows[order]
    first = np.r_[True, r_sorted[1:] != r_sorted[:-1]]
    idx = np.arange(r_sorted.size)
    start = np.maximum.accumulate(np.where(first, idx, 0))
    rank[order] = idx - start + 1
    # complex continuation to the tunnelling saddle: Newton's method from t'_cl + i kappa/|E(t'_cl)|, then, for the
    # births it leaves unconverged (weak fields late or early in the pulse, where Im t' exceeds a quarter cycle), again
    # from the solution of the nearest converged birth of the same family (continuation along the recombination time)
    kappa = np.sqrt(2.0 * Ip)
    Ecl = np.abs(pulse.E(tp_cl))
    tc = tt.astype(complex)

    def newton(tp0, sel):
        tp_ = tp0.copy()
        for _ in range(int(newton_iters)):
            tau_ = tc[sel] - tp_
            p_ = -(pulse.alpha(tc[sel]) - pulse.alpha(tp_)) / tau_
            vp_ = p_ + pulse.A(tp_)
            f_ = 0.5 * vp_ * vp_ + Ip
            df_ = vp_ * (vp_ / tau_ - pulse.E(tp_))
            step_ = f_ / np.where(np.abs(df_) > 0, df_, 1.0)
            step_ = np.where(np.abs(step_) > 0.25 * T, 0.25 * T * step_ / np.maximum(np.abs(step_), 1e-300), step_)
            tp_ = tp_ - step_
        tau_ = tc[sel] - tp_
        p_ = -(pulse.alpha(tc[sel]) - pulse.alpha(tp_)) / tau_
        vp_ = p_ + pulse.A(tp_)
        res_ = np.abs(0.5 * vp_ * vp_ + Ip)
        good_ = (res_ < 1e-9 * max(Ip, 1.0)) & (tp_.imag > 0) & (np.abs(tp_.real - tp_cl[sel]) < 0.25 * T)
        return tp_, res_, good_

    all_ = np.arange(rows.size)
    tp, resid, ok = newton(tp_cl + 1j * np.minimum(kappa / np.maximum(Ecl, 1e-12), 0.5 * T), all_)
    for _ in range(4):                                       # continuation passes
        bad = np.nonzero(~ok)[0]
        if bad.size == 0:
            break
        good = np.nonzero(ok)[0]
        if good.size == 0:
            break
        # the nearest converged birth in (recombination time, classical birth time): same family, neighbouring row
        key_g = np.stack([tt[good], tp_cl[good]], axis=1)
        guesses = np.empty(bad.size, complex)
        for k, i in enumerate(bad):
            dist = np.abs(key_g[:, 0] - tt[i]) + np.abs(key_g[:, 1] - tp_cl[i])
            j = good[int(np.argmin(dist))]
            guesses[k] = tp[j] + (tp_cl[i] - tp_cl[j])
        tp_b, res_b, ok_b = newton(guesses, bad)
        tp[bad], resid[bad], ok[bad] = tp_b, res_b, ok_b
        if not ok_b.any():
            break
    return {"row": rows, "t_birth": tp, "t_birth_classical": tp_cl, "rank": rank, "converged": ok, "residual": resid,
            "n_rows": t.size}


def quantum_orbit_dipole_response(E0: float, omega: float, Ip: float, n_cycles: float = 8.0, pts_per_cycle: int = 220, *,
                                  cep: float = 0.0, depletion: bool = False, rate_model: str = "adk", returns: float = 1.0,
                                  branch: str = "all", split_width: float = 0.1, harmonic_max: Optional[float] = None,
                                  tau_min: float = 0.15, taper: float = 0.2, n_tau_per_cycle: int = 160,
                                  tail_start: float = 3.0, tail_orders: float = 15.0) -> dict:
    """The single-atom response of :func:`semiclassical.sfa.sfa_dipole_response` (sin^2 pulse, Lewenstein's Gaussian
    bound state, optional depletion with ``rate_model``) from quantum orbits (module docstring): the same grid, window
    and spectrum, so the two are compared harmonic by harmonic.  Keys as there (``dipole`` is the sum of the orbit terms
    before the per-family tails), with ``families`` (half-cycle of birth, cutoff order and time, number of orbits, tail
    saddles) and ``orbits`` (recombination indices, complex births, ranks, half-cycles, convergence).

    ``branch`` is one of :data:`BRANCHES` or a sequence of them: then a dict of the responses by branch, from one
    computation of the orbits and their tails (the cost of one branch)."""
    from scipy.special import ndtr

    from .sfa import _sfa_setup
    wanted = (branch,) if isinstance(branch, str) else tuple(branch)
    if not wanted or any(br not in BRANCHES for br in wanted):
        raise ValueError(f"branch must be one of {BRANCHES} or a sequence of them")
    st = _sfa_setup(E0, omega, Ip, n_cycles, pts_per_cycle, "sin2", None, depletion, rate_model, cep, None, None)
    t = st["t"]
    T = 2 * np.pi / omega
    pulse = SinSquaredPulse(E0, omega, float(t[-1]), cep)
    b = quantum_orbit_births(pulse, t, Ip, omega, returns=returns, tau_min=tau_min, n_tau_per_cycle=n_tau_per_cycle)
    ok = b["converged"]
    rows, tp = b["row"], b["t_birth"]
    a_t = st["a_t"]
    xg, wg = np.polynomial.hermite_e.hermegauss(5)
    wg = wg / wg.sum()

    def a_of(tt, tpp, S2_):
        """a(t) a(t') of the depleted model at complex saddles: a at Re t; at the birth, its Gaussian average over the
        saddle's width, |exp(-i S'' dt'^2/2)| = exp(-Re(i S'') dt'^2/2) along real dt', since the survival amplitude
        falls in steps at the field maxima where the births are (a point value at Re t' puts those steps into X(t))."""
        if not depletion:
            return np.ones(np.shape(tt))
        sg_ = 1.0 / np.sqrt(np.maximum(np.real(1j * S2_), 1e-12))
        ab = sum(wk * np.interp(np.clip(np.real(tpp) + sg_ * xk, t[0], t[-1]), t, a_t) for xk, wk in zip(xg, wg))
        return np.interp(np.clip(np.real(tt), t[0], t[-1]), t, a_t) * ab

    g, Phi0, _ = _saddle_terms(pulse, Ip, 0.0, t[rows].astype(complex), tp, a_of, None)
    contrib = g * np.exp(1j * Phi0)                            # Phi at Om = 0 is -S: X_s(t) = g exp(-i S)
    v = -(pulse.alpha(t[rows]) - pulse.alpha(tp)) / (t[rows] - tp) + pulse.A(t[rows])
    # the scan of excursion times is entered and left through Gaussian edges five widths (taper/10 cycles) from its
    # ends: any step in X(t) has a broadband spectrum, a Gaussian roll-off the narrowest one, and at five widths the
    # step left at the edge is 3e-7 of the orbit's amplitude (a cos^2 roll-off, smooth to first order, left spurious
    # harmonics 55-60 dB below the plateau peaks far above the cutoff, an error function at 2.5 widths the same)
    tau_cl = (t[rows] - b["t_birth_classical"]) / T
    sg = float(taper) / 10.0
    edges = ndtr((tau_cl - tau_min - 5 * sg) / sg) * ndtr((float(returns) - 5 * sg - tau_cl) / sg)
    contrib = np.where(ok, contrib * edges, 0.0)
    # families: the orbits born in one half-cycle of the field (index of the zero of E before the classical birth),
    # each transformed on its own
    tz = np.linspace(t[0], t[-1], 64 * int(np.ceil(t[-1] / T)) + 1)
    Ez = pulse.E(tz)
    zeros = tz[1:][np.sign(Ez[1:]) != np.sign(Ez[:-1])]
    hc = np.searchsorted(zeros, b["t_birth_classical"])
    n_t, dt_ = t.size, t[1] - t[0]
    window = np.hanning(n_t)
    om = np.fft.rfftfreq(n_t, dt_) * 2 * np.pi
    energy = 0.5 * np.real(v) ** 2
    X = {br: np.zeros(n_t, complex) for br in wanted}
    fam_info, D_test, fam_cut = [], [], []
    D_fams = {br: [] for br in wanted}
    for h in np.unique(hc[ok]):
        m = np.nonzero(ok & (hc == h))[0]
        if m.size == 0:
            continue
        k_c = m[int(np.argmax(energy[m]))]
        t_c, om_c = float(t[rows[k_c]]), Ip + float(energy[k_c])
        short = _smoothstep(0.5 - (t[rows[m]] - t_c) / (float(split_width) * T))   # 1 well before t_c, 0 after
        Xa = np.zeros(n_t, complex)
        np.add.at(Xa, rows[m], contrib[m])
        Fa = np.fft.rfft(2.0 * np.real(Xa) * window) * dt_
        D_test.append(Fa)                              # the whole family's transform decides its tail for every branch
        for br in wanted:
            if br == "all":
                X[br] += Xa
                D_fams[br].append(Fa.copy())
                continue
            Xf = np.zeros(n_t, complex)
            np.add.at(Xf, rows[m], contrib[m] * (short if br == "short" else 1.0 - short))
            X[br] += Xf
            D_fams[br].append(np.fft.rfft(2.0 * np.real(Xf) * window) * dt_)
        mm = np.sort(m)
        kk = int(np.argmin(np.abs(mm - k_c)))
        lo_k, hi_k = max(0, kk - 2), min(mm.size, kk + 3)
        c2 = (np.polyfit(t[rows[mm[lo_k:hi_k]]] - t_c, energy[mm[lo_k:hi_k]], 2)[0] if hi_k - lo_k >= 3 else 0.0)
        fam_cut.append((t_c, om_c, c2, tp[k_c]))
        fam_info.append({"half_cycle": int(h), "cutoff_order": om_c / omega, "t_cut": t_c, "n_orbits": int(m.size)})
    # beyond each family's cutoff the transform is replaced by the stationary phase of the decaying complex saddle,
    # which carries the Airy tail without the broadband floor of the transform: the saddle is found two orders beyond
    # the cutoff from t_c -+ i sqrt(2 (Om - Om_c)/|K''|) (the smaller of the two amplitudes is the decaying one), then
    # followed outward in steps of a tenth of an order for all families at once; blended with the transform over two
    # orders from ``tail_start`` on, and nothing beyond ``tail_orders``.
    tail_counts = np.zeros(len(D_test), int)
    if fam_cut:
        # candidate saddles off the real axis: Newton iterations that leave the neighbourhood of a saddle overflow, and
        # every result is tested for finiteness and convergence below before it is used
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            tcs = np.array([c[0] for c in fam_cut])
            omcs = np.array([c[1] for c in fam_cut])
            c2s = np.array([c[2] for c in fam_cut])
            tpcs = np.array([c[3] for c in fam_cut])
            alive = c2s < 0
            steps = np.arange(2.0, float(tail_orders) + 0.05, 0.1)
            sol_t = np.full((steps.size, tcs.size), np.nan + 0j)
            sol_tp = np.full((steps.size, tcs.size), np.nan + 0j)
            for k, dlt in enumerate(steps):
                Om_k = omcs + dlt * omega
                if k == 0:
                    y0 = np.sqrt(2.0 * dlt * omega / np.maximum(np.abs(c2s), 1e-12))
                    cand = []
                    for sgn in (1.0, -1.0):
                        tk, tpk, okk = _saddles_2d(pulse, Ip, Om_k, tcs + 1j * sgn * y0, tpcs.copy())
                        g_, Ph_, P2_ = _saddle_terms(pulse, Ip, Om_k, tk, tpk, a_of, float(t[-1]))
                        A_ = np.abs(g_ * np.sqrt(2 * np.pi * 1j / P2_) * np.exp(1j * Ph_))
                        cand.append((tk, tpk, np.where(okk & (tpk.imag > 0) & np.isfinite(A_), A_, np.inf)))
                    pick = cand[0][2] <= cand[1][2]
                    tk = np.where(pick, cand[0][0], cand[1][0])
                    tpk = np.where(pick, cand[0][1], cand[1][1])
                    okk = np.isfinite(np.minimum(cand[0][2], cand[1][2]))
                else:
                    g_t = sol_t[k - 1] if k < 2 else 2 * sol_t[k - 1] - sol_t[k - 2]
                    g_tp = sol_tp[k - 1] if k < 2 else 2 * sol_tp[k - 1] - sol_tp[k - 2]
                    tk, tpk, okk = _saddles_2d(pulse, Ip, Om_k, np.nan_to_num(g_t), np.nan_to_num(g_tp))
                    okk = okk & (tpk.imag > 0)
                alive = alive & okk
                sol_t[k] = np.where(alive, tk, np.nan)
                sol_tp[k] = np.where(alive, tpk, np.nan)
            for f in range(len(D_test)):
                t_c, om_c = fam_cut[f][0], fam_cut[f][1]
                sel = (om > om_c + float(tail_start) * omega) & (om < om_c + float(tail_orders) * omega)
                col = np.isfinite(sol_t[:, f])
                if not sel.any() or col.sum() < 3:
                    for br in wanted:
                        D_fams[br][f][om > om_c + float(tail_start) * omega] = 0.0
                    continue
                d_sel = (om[sel] - om_c) / omega
                dk, tk_, tpk_ = steps[col], sol_t[col, f], sol_tp[col, f]
                inside = d_sel <= dk.max()
                Om_t = om[sel][inside]
                t0 = np.interp(d_sel[inside], dk, tk_.real) + 1j * np.interp(d_sel[inside], dk, tk_.imag)
                tp0 = np.interp(d_sel[inside], dk, tpk_.real) + 1j * np.interp(d_sel[inside], dk, tpk_.imag)
                tsd, tpsd, okd = _saddles_2d(pulse, Ip, Om_t, t0, tp0, iters=8)
                g_, Ph_, P2_ = _saddle_terms(pulse, Ip, Om_t, tsd, tpsd, a_of, float(t[-1]))
                A_ = g_ * np.sqrt(2 * np.pi * 1j / P2_) * np.exp(1j * Ph_)
                A_ = np.where(okd & np.isfinite(A_), A_, 0.0)
                blend = _smoothstep((d_sel - float(tail_start)) / 2.0)
                # the saddle must continue the transform where the blend starts (within a factor 3 over the first order)
                # and decay outward; a family whose tail fails either test (a lost saddle, weak fields at the ends of the
                # pulse) is cut off smoothly instead
                first = inside & (d_sel < float(tail_start) + 1.0)
                ref = np.abs(D_test[f][sel][first])                     # the whole family's transform: short + long = all
                aa = np.abs(A_[first[inside]]) if first.any() else np.array([])
                mono = np.all(np.diff(np.abs(A_)) <= 1e-12 * np.max(np.abs(A_)) + 0.0) if A_.size > 1 else True
                accept = not (aa.size == 0 or not mono or np.median(aa / np.maximum(ref, 1e-300)) > 3.0
                              or np.median(aa / np.maximum(ref, 1e-300)) < 1 / 3)
                if accept:
                    tail_counts[f] = int(okd.sum())
                for br in wanted:
                    Ff = D_fams[br][f]
                    Fs = Ff[sel] * (1.0 - blend)
                    if accept:
                        Fs[inside] += blend[inside] * np.conj(A_) * (1.0 if br == "all" else 0.5)
                    Ff[sel] = Fs
                    Ff[om >= om_c + float(tail_orders) * omega] = 0.0
    for f in range(len(D_test)):
        fam_info[f]["tail_saddles"] = int(tail_counts[f])
    harm = om / omega
    orbits = {"recombination_index": rows, "t_birth": tp, "rank": b["rank"], "half_cycle": hc, "converged": ok,
              "n_orbits": int(ok.sum()), "n_unconverged": int((~ok).sum())}
    results = {}
    for br in wanted:
        D = np.sum(D_fams[br], axis=0) if D_fams[br] else np.zeros(om.size, complex)
        amp = -(om ** 2) * D
        out = {"harmonics": harm, "spectrum": np.abs(amp) ** 2, "amplitude": amp, "t": t, "field": st["E"],
               "dipole": 2.0 * np.real(X[br]), "survival_amplitude": a_t, "ionization_fraction": st["ion_frac"]}
        if harmonic_max is not None:
            keep = harm <= harmonic_max
            for key in ("harmonics", "spectrum", "amplitude"):
                out[key] = out[key][keep]
        out.update({"branch": br, "model": "quantum orbits (stationary phase in the birth time)", "matrix_element": "gaussian",
                    "families": fam_info, "orbits": orbits})
        results[br] = out
    return results[branch] if isinstance(branch, str) else results


def _saddles_2d(pulse: SinSquaredPulse, Ip: float, Om: np.ndarray, t0: np.ndarray, tp0: np.ndarray, iters: int = 40) -> tuple:
    """Complex (t', t) with v'^2/2 + I_p = 0 and v^2/2 + I_p = Om, by Newton's method from (tp0, t0), vectorized."""
    t, tp = np.asarray(t0, complex).copy(), np.asarray(tp0, complex).copy()
    for _ in range(int(iters)):
        tau = t - tp
        p = -(pulse.alpha(t) - pulse.alpha(tp)) / tau
        v, vp = p + pulse.A(t), p + pulse.A(tp)
        f1, f3 = 0.5 * vp * vp + Ip, 0.5 * v * v + Ip - Om
        a11, a12 = vp * (vp / tau - pulse.E(tp)), -vp * v / tau        # d f1 / d(t', t)
        a21, a22 = v * vp / tau, v * (-v / tau - pulse.E(t))            # d f3 / d(t', t)
        det = a11 * a22 - a12 * a21
        det = np.where(np.abs(det) > 0, det, 1e-300)
        dtp = (a22 * f1 - a12 * f3) / det
        dt = (-a21 * f1 + a11 * f3) / det
        lim = 0.1 * 2 * np.pi / pulse.w[0]
        sc = np.maximum(1.0, np.maximum(np.abs(dtp), np.abs(dt)) / lim)
        tp, t = tp - dtp / sc, t - dt / sc
    tau = t - tp
    p = -(pulse.alpha(t) - pulse.alpha(tp)) / tau
    v, vp = p + pulse.A(t), p + pulse.A(tp)
    res = np.maximum(np.abs(0.5 * vp * vp + Ip), np.abs(0.5 * v * v + Ip - Om))
    return t, tp, res < 1e-9 * max(Ip, 1.0)


def _saddle_terms(pulse: SinSquaredPulse, Ip: float, Om, t, tp, a_of, window_end: float) -> tuple:
    """At saddles (t', t) of frequency Om: the prefactor g of the recombination-time integral (everything but
    exp(i Phi): the birth-time stationary phase of the grid SFA's integrand, the survival amplitudes and the Hann
    window), the phase Phi = Om t - S and Phi'' = d^2 Phi / dt^2 along the birth saddle."""
    tau = t - tp
    p = -(pulse.alpha(t) - pulse.alpha(tp)) / tau
    v, vp = p + pulse.A(t), p + pulse.A(tp)
    S = Ip * tau + 0.5 * p * p * tau + p * (pulse.alpha(t) - pulse.alpha(tp)) + 0.5 * (pulse.intA2(t) - pulse.intA2(tp))
    S2 = -vp * vp / tau + vp * pulse.E(tp)                     # d^2 S / dt'^2 at fixed t
    base = (np.pi * 2 * Ip) ** (-0.75) / (2 * Ip)
    d_rec_conj = -1j * base * v * np.exp(-v * v / (4 * Ip))   # d*(v) = conj(d(conj v)), Gaussian state
    d_ion = 1j * base * vp * np.exp(-vp * vp / (4 * Ip))
    win = 1.0 if window_end is None else np.sin(np.pi * t / window_end) ** 2   # np.hanning on [0, t_end], continued
    g = (1j * (1e-6 + 0.5j * tau) ** (-1.5) * d_rec_conj * pulse.E(tp) * d_ion * np.sqrt(2 * np.pi / (1j * S2))
         * a_of(t, tp, S2) * win)
    # Phi'' = -d(v^2/2)/dt along t'(t): dt'/dt = (v/tau)/(v'/tau - E(t')), dv/dt = -v/tau + (v'/tau) dt'/dt - E(t)
    dtp_dt = (v / tau) / (vp / tau - pulse.E(tp))
    dv_dt = -v / tau + (vp / tau) * dtp_dt - pulse.E(t)
    return g, Om * t - S, -v * dv_dt


class QuantumOrbitJet:
    """A medium for :func:`ultrafastq.experiment.run_experiment` and :func:`ultrafastq.casestudies.clamp_factor` whose
    single-atom response is :func:`quantum_orbit_dipole_response` (Gaussian bound state, ADK depletion by default), with
    an orbit ``branch``: the fast orbit-resolved model of the clamp scans.

    :meth:`branch_set` gives one medium per branch sharing one computation: the first branch to ask
    for a shot computes every branch of the set and keeps the others' spectra (harmonics, spectrum, ionization; the
    intensity level of the experiment layer) until they are asked for, so a branch-resolved clamp scan costs about one
    scan."""

    def __init__(self, Ip: float = 0.5, depletion: bool = True, rate_model: str = "adk", branch: str = "all",
                 returns: float = 1.0, split_width: float = 0.02):
        if branch not in BRANCHES:
            raise ValueError(f"branch must be one of {BRANCHES}")
        self.Ip, self.depletion, self.rate_model, self.branch = float(Ip), bool(depletion), rate_model, branch
        self.returns, self.split_width = float(returns), float(split_width)
        self.name = f"quantum-orbit SFA ({branch}{', depleted' if depletion else ''})"
        self._shared = None                             # (branches of the set, {branch: {key: compact response}})

    @classmethod
    def branch_set(cls, branches=BRANCHES, **kwargs) -> dict:
        """One medium per branch of ``branches``, sharing the orbit computation (keyword arguments as the constructor)."""
        branches = tuple(branches)
        shared = (branches, {br: {} for br in branches})
        jets = {}
        for br in branches:
            jet = cls(branch=br, **kwargs)
            jet._shared = shared
            jets[br] = jet
        return jets

    def response(self, E0: float, omega: float, **kwargs):
        kw = {k: kwargs[k] for k in ("n_cycles", "pts_per_cycle", "cep", "harmonic_max") if k in kwargs}
        if kwargs.get("field_fn") is not None:
            raise ValueError("the quantum-orbit medium takes the library's sin^2 pulse (closed form), not a field function")
        args = dict(depletion=self.depletion, rate_model=self.rate_model, returns=self.returns, split_width=self.split_width, **kw)
        if self._shared is None:
            return quantum_orbit_dipole_response(E0, omega, self.Ip, branch=self.branch, **args)
        branches, store = self._shared
        key = (float(E0), float(omega), tuple(sorted((k, float(v)) for k, v in kw.items())))
        if key in store[self.branch]:
            return store[self.branch].pop(key)
        res = quantum_orbit_dipole_response(E0, omega, self.Ip, branch=branches, **args)
        for br in branches:
            if br != self.branch:
                r = res[br]
                store[br][key] = {"harmonics": r["harmonics"], "spectrum": r["spectrum"], "ionization_fraction": r["ionization_fraction"],
                                  "branch": br, "model": r["model"], "matrix_element": r["matrix_element"], "families": r["families"]}
        return res[self.branch]
