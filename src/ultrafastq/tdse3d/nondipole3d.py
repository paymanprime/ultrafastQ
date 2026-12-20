# SPDX-License-Identifier: MIT
"""The first-order nondipole terms in the 3D TDSE.

**Hamiltonian.**  A plane wave polarized along z and propagating along x, E(r, t) = E(t - x/c) z^, enters the
multipolar (length) form of the Hamiltonian to first order in 1/c through its magnetic dipole and electric quadrupole
terms (electron charge -1):

    H = H_0 + E(t) z + H_ND(t),      H_ND(t) = (1/2) B(t).L - (k^.r)(r.dE/dt)/(2c) = -(E(t)/(2c)) L_y - x z (dE/dt)/(2c),

B = k^ x E / c = -E y^/c.  The terms change m by +-1 and are of order 1/c: with an m = 0 initial state, m = +-1 carry
amplitudes of order 1/c and |m| = 2 of order 1/c^2, so the channels |m| <= ``m_max`` = 1 keep the first order (the
default; ``m_max`` = 2 checks it).

**Steps.**  U = A N(h/2) G(E) N(h/2) A: A the Crank-Nicolson half steps of :class:`~ultrafastq.tdse3d.fedvr.
TDSE3DFEDVR` (shared by the channels of one l), G the dipole step of every m (the exact 2 x 2 rotations of the
l-pairs), and N(tau) = exp(-i tau H_ND) as the product of exp(i tau E L_y/(2c)) (per l, the exact exponential of L_y
restricted to |m| <= m_max) and exp(i tau (dE/dt) r^2 Omega/(2c)) with Omega = sin(theta) cos(theta) cos(phi) =
sqrt(2 pi/15)(Y_2,-1 - Y_2,1) in the channels (its eigenvectors once, the radial factor r^2 at every point), the field
and its derivative at the step's midpoint (second order in h; the two nondipole factors commute to order 1/c^2).

**Photon momentum** (Ehrenfest).  d<p_x>/dt = -<d_x V> - (E/(2c)) <p_z> + (dE/dt/(2c)) <z>, so that the momentum
the field gives to electron and ion together is the absorbed energy over c, P_e + P_ion = W/c with
P_ion = int <d_x V> dt and W = -int E d<z>/dt dt (exact to first order; the record's ``momentum_identity``).  After the
pulse the bound part keeps coherences between states of opposite x parity (the nondipole terms mix m = 0 and m = +-1),
whose momentum <p_x>_b oscillates and is mirrored in P_ion; the atom's momentum P_atom = P_ion + <p_x> - <p_x>_free (the
bound part and its cross terms with the continuum, from the projection on the solver's bound states) is smooth.  With
the ionization yield Y and the excitation energy E_exc left in bound states the photoelectrons carry
W/c - P_atom = Y (<E_kin> + r I_p)/c, so that

    r = (<p_x> - <E_kin>/c) / (I_p/c) = 1 + E_exc/(Y I_p) - c P_atom/(Y I_p)

is the fraction of I_p/c given to the photoelectron beyond its kinetic share, the quantity of Klaiber et al. (I_p/(3c)
at the peak of the distribution in the tunnelling limit) and Chelkowski et al. (0.3 I_p/c on average); cell
``nondipole-3d-longitudinal`` compares it with the nondipole SFA of :mod:`~ultrafastq.strong_field.nondipole` for the
same pulse (:func:`~ultrafastq.strong_field.nondipole.sfa_photon_momentum_share`).  It does not need the photoelectrons
on the grid (the absorber may take them): P_atom collects the momentum the ion and the bound electron received.  The
Coulomb force between the departing electron and the ion goes on after the pulse: ``post_time`` propagates field-free,
``share_every`` records r(t) on the way, and :meth:`photon_momentum_share` extrapolates r(t) = r_inf + a/t (the impulse
left on an electron receding at constant speed falls as 1/t).  Rydberg states outside the projection count as ionized:
the default projection takes every negative-energy state the box holds.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Union

import numpy as np

from .polarized import _band_cn_sweep_mapped
from .propagate import HAVE_NUMBA, _angular_numpy, coupling_coefficients

if HAVE_NUMBA:
    from .propagate import _angular_numba as _pairs
else:                                                                 # pragma: no cover
    _pairs = _angular_numpy  # type: ignore[assignment]

__all__ = ["NondipoleAtom", "C_LIGHT"]

C_LIGHT = 137.035999084


def _single_threaded_blas() -> Any:
    """One BLAS thread for the duration of a run (``threadpoolctl``, when installed): a multithreaded BLAS call in the
    nondipole step leaves its threads spinning against the numba kernels of the dipole and Crank-Nicolson steps (17
    times slower on two cores)."""
    import contextlib
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:                                               # pragma: no cover - optional
        return contextlib.nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


class NondipoleAtom:
    """The atom of :class:`~ultrafastq.tdse3d.fedvr.TDSE3DFEDVR` in the channels (l, m), |m| <= ``m_max``, with the
    first-order nondipole terms of the module docstring (``c`` the speed of light in a.u.; ``c=None`` the dipole
    approximation)."""

    def __init__(self, potential: Any = None, *, l_max: int = 20, m_max: int = 1, c: Optional[float] = C_LIGHT,
                 bounds: Optional[Union[Sequence[float], np.ndarray]] = None, order: int = 10, r_abs: float = 100.0,
                 width: float = 100.0, imag_ampl: float = 100.0, n_bound: int = 6, l_bound: int = 4,
                 bound_set: str = "all") -> None:
        from ..manybody.hartree_fock import gaunt
        from .fedvr import TDSE3DFEDVR
        base = TDSE3DFEDVR(potential, l_max=l_max, bounds=bounds, order=order, r_abs=r_abs, width=width,
                           imag_ampl=imag_ampl, m=0, n_bound=n_bound, l_bound=l_bound)
        self.base = base
        if bound_set not in ("all", "solver"):
            raise ValueError("bound_set must be 'all' or 'solver'")
        self.bound_set = bound_set
        self._bound_all: Optional[dict[int, tuple[np.ndarray, np.ndarray]]] = None
        self.l_max, self.m_max = int(l_max), int(m_max)
        self.inv_c = 0.0 if c is None else 1.0 / float(c)
        self.terms = ("magnetic", "quadrupole")
        self.channels = [(l, m) for l in range(self.l_max + 1) for m in range(-min(l, self.m_max), min(l, self.m_max) + 1)]
        self.index = {ch: i for i, ch in enumerate(self.channels)}
        self.n_ch = len(self.channels)
        self.ls = np.array([l for l, _ in self.channels], np.int64)
        self.ms = np.array([m for _, m in self.channels])
        self.r = base.grid.r
        self.m_rows = {m: np.array([self.index[(l, m)] for l in range(abs(m), self.l_max + 1)])
                       for m in range(-self.m_max, self.m_max + 1)}
        self.m_c = {m: coupling_coefficients(self.l_max + 1, m) for m in self.m_rows}
        # L_y per l on |m| <= m_max: L_y = (L+ - L-)/(2i)
        self.Ly: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for l in range(1, self.l_max + 1):
            ms = list(range(-min(l, self.m_max), min(l, self.m_max) + 1))
            n = len(ms)
            Lp = np.zeros((n, n))
            for j, mm in enumerate(ms[:-1]):
                Lp[j + 1, j] = math.sqrt(l * (l + 1) - mm * (mm + 1))
            Ly = (Lp - Lp.T) / 2j
            e, U = np.linalg.eigh(Ly)
            self.Ly[l] = (np.array([self.index[(l, mm)] for mm in ms]), e, U)
        # Omega = sin(theta) cos(theta) cos(phi) = sqrt(2 pi/15) (Y_2,-1 - Y_2,1)
        Om = np.zeros((self.n_ch, self.n_ch))
        pref = math.sqrt(2 * math.pi / 15)
        for i, (lp, mp) in enumerate(self.channels):
            for j, (l, m) in enumerate(self.channels):
                if abs(lp - l) in (0, 2) and abs(mp - m) == 1:
                    Om[i, j] = pref * (gaunt(lp, mp, 2, -1, l, m) - gaunt(lp, mp, 2, 1, l, m))
        self.Omega = 0.5 * (Om + Om.T)
        self.om_e, self.om_U = np.linalg.eigh(self.Omega)
        self.r2 = self.r**2
        # cos theta, sin theta cos phi between channels (observables)
        self.cos = np.zeros((self.n_ch, self.n_ch))
        self.sx = np.zeros((self.n_ch, self.n_ch))
        p1 = math.sqrt(4 * math.pi / 3)
        for i, (lp, mp) in enumerate(self.channels):
            for j, (l, m) in enumerate(self.channels):
                if abs(lp - l) == 1:
                    self.cos[i, j] = p1 * gaunt(lp, mp, 1, 0, l, m)
                    # sin theta cos phi = sqrt(2 pi/3) (Y_1,-1 - Y_1,1)
                    self.sx[i, j] = math.sqrt(2 * math.pi / 3) * (gaunt(lp, mp, 1, -1, l, m) - gaunt(lp, mp, 1, 1, l, m))
        import scipy.sparse as sp
        self._cos_sp, self._sx_sp = sp.csr_matrix(self.cos), sp.csr_matrix(self.sx)
        self.V_l = None

    def initial_state(self) -> np.ndarray:
        phi = np.zeros((self.n_ch, self.base.grid.n), complex)
        phi[self.index[(self.base.l_init, 0)]] = self.base.phi_init
        return phi

    # -- steps
    def _z_step(self, phi: np.ndarray, F: float, h: float) -> None:
        for m, rows in self.m_rows.items():
            if rows.size < 2:
                continue
            sub = np.ascontiguousarray(phi[rows])
            c = self.m_c[m]
            _pairs(sub, self.r, c, F, 0.5 * h, 0)
            _pairs(sub, self.r, c, F, h, 1)
            _pairs(sub, self.r, c, F, 0.5 * h, 0)
            phi[rows] = sub

    def nondipole_step(self, phi: np.ndarray, E: float, Edot: float, tau: float) -> None:
        """phi <- exp(-i tau H_ND) phi in place (module docstring)."""
        if self.inv_c == 0.0:
            return
        a = 0.5 * tau * E * self.inv_c if "magnetic" in self.terms else 0.0      # exp(+i a L_y)
        if a != 0.0:
            for l, (rows, e, U) in self.Ly.items():
                blk = phi[rows]
                phi[rows] = U @ (np.exp(1j * a * e)[:, None] * (U.conj().T @ blk))
        b = 0.5 * tau * Edot * self.inv_c if "quadrupole" in self.terms else 0.0  # exp(+i b r^2 Omega)
        if b != 0.0:
            y = self.om_U.T @ phi
            y *= np.exp(1j * b * np.outer(self.om_e, self.r2))
            phi[:] = self.om_U @ y

    def expect(self, phi: np.ndarray, M: Any, radial: np.ndarray) -> float:
        if M is self.cos:
            M = self._cos_sp
        elif M is self.sx:
            M = self._sx_sp
        return float(np.real(np.vdot(phi, M @ (phi * radial[None, :]))))

    def apply_h0(self, phi: np.ndarray) -> np.ndarray:
        """The Hermitian atomic Hamiltonian T + V + l(l+1)/(2r^2) on every channel (the absorber excluded)."""
        g, b = self.base.grid, self.base
        out = np.empty_like(phi)
        V = b.potential.V(self.r)
        for i, (l, _) in enumerate(self.channels):
            f = phi[i]
            y = (V + l * (l + 1) / (2 * self.r**2)) * f + g.T_upper[:, 0] * f
            for d in range(1, g.bandwidth + 1):
                y[:-d] += g.T_upper[:-d, d] * f[d:]
                y[d:] += g.T_upper[:-d, d] * f[:-d]
            out[i] = y
        return out

    def momentum_x(self, phi: np.ndarray) -> float:
        """<p_x> = i <[H_0, x]> = -2 Im <H_0 phi| x phi> (the canonical momentum; the kinetic one when the field is
        off)."""
        return float(-2.0 * np.imag(np.vdot(self.apply_h0(phi), self.sx @ (phi * self.r[None, :]))))

    # -- run
    def run(self, pulse: Any, *, dt: float = 0.05, pts_per_cycle: int = 100, post_time: float = 0.0,
            observe_every: int = 1, share_every: Optional[float] = None) -> dict[str, Any]:
        """Propagate through the linearly polarized ``pulse`` (``field(t)``, or the linear ``field_vector`` of a
        :class:`~ultrafastq.tdse3d.polarized.PolarizedPulse`, taken along z; ``omega``, ``n_cycles``, ``tau``) and then
        field-free for ``post_time``; records t, <z>, <x>, the x component of the Coulomb force <d_x V>, its integral P_ion,
        the absorbed energy W = -int E d<z>/dt dt, the electron's final <p_x> = d<x>/dt (field-free), the defect of
        P_e + P_ion = W/c, the norm and the populations of every m.  P_ion and W are accumulated at every step (the
        trapezoid of the force, sum E(t_mid) (z_n+1 - z_n)), second order in the step and free of the sampling of the
        records; ``W_energy`` is the absorbed energy <H_0>(T) - E_0 (exact when nothing reaches the absorber).  With
        ``share_every`` (a.u.) the photon-momentum share r(t) is recorded after the pulse at that interval
        (``share_series``: t and the keys of :meth:`photon_momentum_share`)."""
        from .fedvr import FEDVRAtomicPropagator
        b = self.base
        if hasattr(pulse, "field"):
            Ef = pulse.field
        else:                                                         # a PolarizedPulse: its linear field, along z here
            comp = 2 if getattr(pulse, "axis", "x") == "z" else 0

            def Ef(tt: np.ndarray) -> np.ndarray:
                return np.asarray(pulse.field_vector(tt))[..., comp]
        T = float(pulse.tau)
        n_t = int(round(pulse.n_cycles * pts_per_cycle))
        sample = T / n_t
        n_sub = int(np.ceil(sample / float(dt) - 1e-9))
        h = sample / n_sub
        n_post = int(np.ceil(float(post_time) / sample)) if post_time > 0 else 0
        V_l = np.array([b.potential.V(self.r) + l * (l + 1) / (2 * self.r**2) + b.V_abs for l in range(self.l_max + 1)])
        ap = FEDVRAtomicPropagator(b.grid, V_l, 0.5 * h)
        phi = self.initial_state()
        dV = b.dVdr

        def E_at(x: float) -> float:
            return float(np.asarray(Ef(np.array([x])), float)[0]) if x < T else 0.0

        def Edot_at(x: float) -> float:
            e = 1e-4
            return (E_at(x + e) - E_at(x - e)) / (2 * e) if x < T else 0.0
        rec: dict[str, list[Any]] = {"t": [], "z": [], "x": [], "fx": [], "norm": [], "pop_m": []}

        def obs(x: float) -> None:
            rec["t"].append(x)
            rec["z"].append(self.expect(phi, self.cos, self.r))
            rec["x"].append(self.expect(phi, self.sx, self.r))
            rec["fx"].append(self.expect(phi, self.sx, dV))
            rec["norm"].append(float(np.sum(np.abs(phi) ** 2)))
            pm = np.zeros(2 * self.m_max + 1)
            for m in range(-self.m_max, self.m_max + 1):
                pm[m + self.m_max] = float(np.sum(np.abs(phi[self.m_rows[m]]) ** 2))
            rec["pop_m"].append(pm)
        obs(0.0)
        x = 0.0
        z_prev, f_prev = rec["z"][0], rec["fx"][0]
        W_acc, P_acc = 0.0, 0.0
        series: list[dict[str, float]] = []
        with _single_threaded_blas():
            if share_every is None or n_post == 0:
                x, z_prev, f_prev, W_acc, P_acc = self._loop(phi, ap, n_t + n_post, n_sub, h, E_at, Edot_at, dV, obs,
                                                             int(observe_every), x, z_prev, f_prev)
            else:                                    # the pulse, then the field-free part in chunks of share_every
                chunk = max(1, int(round(float(share_every) / sample)))
                done, todo = 0, n_t + n_post
                while done < todo:
                    k = n_t if done == 0 else min(chunk, todo - done)
                    x, z_prev, f_prev, dW, dP = self._loop(phi, ap, k, n_sub, h, E_at, Edot_at, dV, obs, int(observe_every),
                                                           x, z_prev, f_prev)
                    W_acc, P_acc, done = W_acc + dW, P_acc + dP, done + k
                    series.append({"t": float(x), **self._share_at(phi, P_acc, W_acc)})
        out: dict[str, Any] = {k: np.asarray(v) for k, v in rec.items()}
        out["share_series"] = series
        out["W"] = float(W_acc)
        out["P_ion"] = float(P_acc)
        h0 = self.apply_h0(phi)
        out["W_energy"] = float(np.real(np.vdot(phi, h0))) - float(np.real(b.E_init)) * float(np.sum(np.abs(phi) ** 2))
        out["P_e"] = self.momentum_x(phi)                              # field-free at the end
        out["momentum_identity"] = float(abs(out["P_e"] + out["P_ion"] - out["W"] * self.inv_c) / max(abs(out["W"] * self.inv_c), 1e-300)) if self.inv_c else 0.0
        out["phi"] = phi
        out["pulse_end"] = T
        out["dt"] = h
        return out

    def _loop(self, phi: np.ndarray, ap: Any, n_samples: int, n_sub: int, h: float, E_at: Any, Edot_at: Any, dV: np.ndarray,
              obs: Any, every: int, x: float, z_prev: float, f_prev: float) -> tuple[float, float, float, float, float]:
        """The steps of :meth:`run`, with the step-wise accumulation of W and P_ion."""
        W_acc, P_acc = 0.0, 0.0
        for k in range(n_samples):
            for _ in range(n_sub):
                tm = x + 0.5 * h
                E, Ed = E_at(tm), Edot_at(tm)
                _band_cn_sweep_mapped(phi, ap.LU, ap.Hb, ap.a, ap.w, self.ls)
                self.nondipole_step(phi, E, Ed, 0.5 * h)
                if E != 0.0:
                    self._z_step(phi, E, h)
                self.nondipole_step(phi, E, Ed, 0.5 * h)
                _band_cn_sweep_mapped(phi, ap.LU, ap.Hb, ap.a, ap.w, self.ls)
                x += h
                z_new, f_new = self.expect(phi, self.cos, self.r), self.expect(phi, self.sx, dV)
                W_acc -= E * (z_new - z_prev)
                P_acc += 0.5 * h * (f_prev + f_new)
                z_prev, f_prev = z_new, f_new
            if (k + 1) % every == 0 or k + 1 == n_samples:
                obs(x)
        return x, z_prev, f_prev, W_acc, P_acc

    def bound_states(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """The bound states of the projections, per l: with ``bound_set="all"`` (the default) every eigenstate of the
        field-free radial Hamiltonian on the box with a negative energy, for every l of the channels (the Rydberg states
        the box holds included, so that frustrated tunnelling is not counted as ionization); with ``"solver"`` the
        solver's ``n_bound`` and ``l_bound`` states."""
        if self.bound_set == "solver":
            return self.base.bound
        if self._bound_all is None:
            from scipy.linalg import eigh as _eigh
            g, pot = self.base.grid, self.base.potential
            out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for l in range(self.l_max + 1):
                H = g.sparse_hamiltonian(pot.V(self.r) + l * (l + 1) / (2 * self.r**2)).toarray()
                e, v = _eigh(0.5 * (H + H.T), subset_by_value=[-np.inf, 0.0])
                if e.size:                         # a copy: v is a view of LAPACK's n x n array, which it would keep
                    out[l] = (e, np.array(v.T, order="C", copy=True))
            self._bound_all = out
        return self._bound_all

    def bound_projection(self, phi: np.ndarray) -> np.ndarray:
        """The projection of ``phi`` on the bound states of :meth:`bound_states` (every m of the channels)."""
        out = np.zeros_like(phi)
        for l, (E, vecs) in self.bound_states().items():
            V = np.atleast_2d(np.asarray(vecs))
            for m in range(-min(l, self.m_max), min(l, self.m_max) + 1):
                i = self.index.get((l, m))
                if i is not None:
                    out[i] = (V.conj() @ phi[i]) @ V
        return out

    def atom_momentum(self, phi: np.ndarray, P_ion: float) -> float:
        """P_atom = P_ion + <p_x> - <p_x>_free: the ion's momentum with the bound part's and its cross terms with the
        continuum (module docstring)."""
        return float(P_ion + self.momentum_x(phi) - self.momentum_x(phi - self.bound_projection(phi)))

    def bound_analysis(self, phi: np.ndarray) -> dict[str, float]:
        """The bound populations and the excitation energy of ``phi`` from the bound states of :meth:`bound_states`
        (every m of the channels): Y = 1 - sum P_n (absorbed norm counted as ionized), E_exc = sum P_n (E_n - E_0)."""
        b = self.base
        P = 0.0
        Eexc = 0.0
        for l, (E, vecs) in self.bound_states().items():
            for m in range(-min(l, self.m_max), min(l, self.m_max) + 1):
                i = self.index.get((l, m))
                if i is None:
                    continue
                amp = np.asarray(vecs) @ np.conj(phi[i]) if np.ndim(vecs) == 2 else np.array([np.vdot(vecs, phi[i])])
                pn = np.abs(amp) ** 2
                P += float(np.sum(pn))
                Eexc += float(np.sum(pn * (np.asarray(E) - b.E_init)))
        return {"bound": P, "yield": 1.0 - P, "excitation_energy": Eexc}

    def _share_at(self, phi: np.ndarray, P_ion: float, W: Optional[float] = None) -> dict[str, float]:
        Ip = -float(self.base.E_init)
        ba = self.bound_analysis(phi)
        c = 1.0 / self.inv_c if self.inv_c else math.inf
        Y = ba["yield"]
        f = phi - self.bound_projection(phi)
        p_free = self.momentum_x(f)
        Pa = float(P_ion + self.momentum_x(phi) - p_free)
        E_free = float(np.real(np.vdot(f, self.apply_h0(f))))
        d = {"share": float(1.0 + ba["excitation_energy"] / (Y * Ip) - c * Pa / (Y * Ip)),
             "share_ion_only": float(1.0 + ba["excitation_energy"] / (Y * Ip) - c * P_ion / (Y * Ip)),
             "share_direct": float((c * p_free - E_free) / (Y * Ip)), "P_ion": float(P_ion), "P_atom": Pa, "P_free": float(p_free),
             "E_free": E_free, "yield": Y, "excitation_energy": ba["excitation_energy"], "norm": float(np.sum(np.abs(phi) ** 2))}
        if W is not None and self.inv_c:
            d["W"] = float(W)
            d["momentum_defect"] = float((p_free + Pa) / (W * self.inv_c) - 1.0)
        return d

    def photon_momentum_share(self, out: dict[str, Any]) -> dict[str, Any]:
        """r = 1 + E_exc/(Y I_p) - c P_atom/(Y I_p) of the module docstring at the end of a run (``share``; with P_ion
        alone, ``share_ion_only``, which the bound part's oscillating momentum spoils), and, when the run recorded
        ``share_series``, the extrapolation r(t) = r_inf + a/t fitted to its second half (``share_extrapolated``).  While
        the photoelectrons are on the grid (``norm`` 1) their own momentum gives the same share, ``share_direct`` =
        (c <p_x>_free - <H_0>_free)/(Y I_p), and the momentum balance <p_x>_free + P_atom = W/c holds to the truncation
        of the partial waves (``momentum_defect``): the two shares differ by that defect times W/(Y I_p)."""
        d: dict[str, Any] = {**self._share_at(out["phi"], out["P_ion"], out["W"]), "Ip": -float(self.base.E_init)}
        ser = out.get("share_series") or []
        if len(ser) >= 4:
            t = np.array([x["t"] for x in ser])
            r = np.array([x["share"] for x in ser])
            k = len(ser) // 2
            A = np.column_stack([np.ones(len(ser) - k), 1.0 / t[k:]])
            coef, *_ = np.linalg.lstsq(A, r[k:], rcond=None)
            d["share_extrapolated"] = float(coef[0])
            d["share_tail_coefficient"] = float(coef[1])
            d["share_series"] = ser
        return d
