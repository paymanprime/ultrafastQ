# SPDX-License-Identifier: MIT
"""The 3D single-active-electron solver (length and velocity gauges).  See :mod:`grid`, :mod:`states`,
:mod:`propagate`.  The Ehrenfest acceleration -<cos(theta) dV/dr> - E(t) and the dipole are gauge invariant.  The
populations are those of the length gauge, whose states are the field-free ones whenever the field is off: a state of
the velocity gauge (H = H_0 + A(t) p_z) is multiplied by exp(i A(t) r cos(theta)) before it is projected, at the end
of the run and at the samples of ``record_ground``.  For an integer number of cycles A(tau) = 0 and the factor is
one; a one-cycle pulse, a flat top without ramp-down or a waveform with a net area leave A(tau) != 0."""
from __future__ import annotations

from typing import Any, Optional, cast

import numpy as np

from .grid import RadialGrid
from .potentials import Coulomb
from .propagate import AtomicPropagator, VelocityPairs, coupling_coefficients, length_gauge_step
from .states import _check_valence_level, bound_states, radial_potential

__all__ = ["TDSE3D"]

#: a vector potential below this (a.u.) is zero: the round-off of A(tau) after an integer number of cycles
_A_ZERO = 1e-12


def _grid_and_absorber(potential: Any, dr: float = 0.1, r_abs: float = 100.0, width: float = 100.0,
                       imag_ampl: float = 100.0) -> tuple[RadialGrid, np.ndarray]:
    """The uniform grid of :class:`TDSE3D` (its defaults) and the absorber -i ampl ((r - r_abs)/width)^16 on it."""
    grid = RadialGrid(float(dr), float(r_abs) + float(width), float(potential.z_origin))
    r = grid.r
    x = np.clip((r - float(r_abs)) / float(width), 0.0, None)
    return grid, -1j * float(imag_ampl) * x**16 * (r > float(r_abs))


class TDSE3D:
    """One active electron in a central potential under a field along z (m conserved), on the uniform Numerov grid with
    the Qprop absorber -i ampl ((r - r_abs)/width)^16 beyond r_abs (r_max = r_abs + width).

    A model atom (a potential with ``valence`` and ``ionization_potential``, such as ``TongLin``) starts from its
    valence level, which must lie within 2 mHa of -Ip on the grid: the uniform grid converges as dr^2 with a large
    coefficient for a deep core (argon's 3p level misses by 117 mHa at the default dr = 0.1), and the constructor raises
    ``ValueError`` for a grid that does not resolve it. :class:`~ultrafastq.tdse3d.fedvr.TDSE3DFEDVR` resolves the cores
    with a few hundred points."""

    def __init__(self, potential: Any = None, *, l_max: int = 60, dr: float = 0.1, r_abs: float = 100.0, width: float = 100.0,
                 imag_ampl: float = 100.0, m: int = 0, n_init: int = 1, l_init: int = 0, gauge: str = "length",
                 backend: str = "auto", n_bound: int = 8, l_bound: int = 7) -> None:
        if gauge not in ("length", "velocity"):
            raise ValueError("gauge must be 'length' or 'velocity'")
        self.potential = potential if potential is not None else Coulomb(1.0)
        self.m = int(m)
        self.l_values = np.arange(abs(self.m), int(l_max) + 1)
        self.r_abs, self.width, self.imag_ampl = float(r_abs), float(width), float(imag_ampl)
        self.grid, self.V_abs = _grid_and_absorber(self.potential, dr, self.r_abs, self.width, self.imag_ampl)
        self.gauge, self.backend = gauge, backend
        self.c = coupling_coefficients(int(l_max) + 1, self.m)[: len(self.l_values) - 1]
        self.kappa = (self.l_values[:-1] + 1).astype(float)              # l + 1 of each pair (velocity gauge)
        r = self.grid.r
        # initial state and the bound states for the populations (computed once).  A model atom (a potential with
        # ``valence`` and ``ionization_potential``, e.g. TongLin) starts from its valence shell: the eigenstate of the
        # valence l nearest -Ip (the core states of the model potential lie far below and are not counted).
        valence: Any = getattr(self.potential, "valence", None)
        sae = valence is not None
        self.n_init, self.l_init = (int(valence[0]), int(valence[1])) if sae else (int(n_init), int(l_init))
        if self.l_init < abs(self.m):
            raise ValueError(f"the initial l = {self.l_init} does not support m = {self.m}")
        ip = float(self.potential.ionization_potential)
        if sae:
            E, phi = bound_states(self.grid, self.potential, self.l_init, k=1, sigma=-ip)
            self.E_init, self.phi_init = float(E[0]), phi[0]
            _check_valence_level(self.potential, self.E_init, f"the uniform grid with dr = {self.grid.dr:g}")
        else:
            E, phi = bound_states(self.grid, self.potential, self.l_init, k=self.n_init - self.l_init)
            self.E_init, self.phi_init = float(E[-1]), phi[-1]
        self.n_bound, self.l_bound = int(n_bound), int(l_bound)         # the bound states kept
        self.bound: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for l in range(abs(self.m), min(int(l_bound), int(l_max)) + 1):
            k = int(n_bound) - l
            if k >= 1:
                self.bound[l] = bound_states(self.grid, self.potential, l, k=k, sigma=-1.02 * ip) if sae else \
                    bound_states(self.grid, self.potential, l, k=k)
        self.dVdr = self.potential.dVdr(r)
        self.sae = sae
        self._cos: Optional[tuple[np.ndarray, np.ndarray]] = None      # the eigenvalues and eigenvectors of cos(theta)

    def _expect_cos(self, phi: np.ndarray, f: np.ndarray) -> float:
        """<cos(theta) f(r)> = sum_l 2 Re[c_l sum_j conj(phi_{l+1}) f phi_l] dr."""
        return float(2 * np.sum(self.c * np.real(np.sum(np.conj(phi[1:]) * f[None, :] * phi[:-1], axis=1))) * self.grid.dr)

    def _cos_modes(self) -> tuple[np.ndarray, np.ndarray]:
        """cos(theta) in the partial waves kept, a symmetric tridiagonal matrix of the coupling coefficients: its
        eigenvalues x_k and orthogonal eigenvectors U, cos(theta) = U diag(x) U^T (computed once)."""
        if self._cos is None:
            n = len(self.l_values)
            if n > 1:
                from scipy.linalg import eigh_tridiagonal
                x, U = eigh_tridiagonal(np.zeros(n), np.asarray(self.c, float))
                self._cos = (np.asarray(x), np.asarray(U))
            else:
                self._cos = (np.zeros(1), np.ones((1, 1)))
        return self._cos

    def _length_gauge_state(self, phi: np.ndarray, A: float) -> np.ndarray:
        """exp(i A r cos(theta)) phi: the state ``phi`` of the velocity gauge at vector potential ``A`` in the length
        gauge. In the eigenvectors of cos(theta) the factor is a phase at each radius, so it is applied exactly within
        the partial waves kept; the norm at each radius is unchanged."""
        x, U = self._cos_modes()
        return cast(np.ndarray, U @ (np.exp(1j * float(A) * np.outer(x, self.grid.r)) * (U.T @ phi)))

    def _ground_overlap(self, phi: np.ndarray, A: float) -> float:
        """|<phi_init| exp(i A r cos(theta)) phi>|^2, on the radii where the initial state lives."""
        i0 = self.l_init - abs(self.m)
        if abs(A) <= _A_ZERO:
            return float(abs(np.sum(self.phi_init * phi[i0]) * self.grid.dr) ** 2)
        x, U = self._cos_modes()
        n = int(np.flatnonzero(np.abs(self.phi_init) > 1e-15 * np.max(np.abs(self.phi_init)))[-1]) + 1
        row = np.sum(U[i0][:, None] * np.exp(1j * float(A) * np.outer(x, self.grid.r[:n])) * (U.T @ phi[:, :n]), axis=0)
        return float(abs(np.sum(self.phi_init[:n] * row) * self.grid.dr) ** 2)

    def run(self, pulse: Any, *, dt: float = 0.05, pts_per_cycle: int = 200, omega: Optional[float] = None,
            stop_after: Optional[int] = None, resume: Optional[dict[str, Any]] = None, record_ground: bool = False,
            surface: Optional[float] = None, post_time: float = 0.0) -> dict[str, Any]:
        """Propagate through ``pulse`` (:mod:`pulses`) over [0, tau]; the observables are sampled at t_k = k
        T/pts_per_cycle (k < N_c pts_per_cycle, the library's time grid) with dt reduced so that the sample interval is
        a whole number of steps. ``record_ground`` adds |<phi_init|phi(t_k)>|^2 at every sample
        (``ground_population_t``; not kept across checkpointed segments). The populations, at the samples and at the
        end, are those of the length gauge: in the velocity gauge the state is multiplied by exp(i A r cos(theta))
        first, with A the vector potential at that time, so a pulse that leaves A(tau) != 0 gives the populations of
        the length-gauge run; ``phi`` is returned in the gauge of the run. ``surface=R`` (either gauge) records phi_l(R),
        d phi_l/dr(R) and A at every step for the tSURFF spectrum (:func:`tsurff.tsurff_spectrum`, which uses the Volkov
        waves of the run's gauge), and ``post_time`` continues field-free after the pulse so that slow electrons pass R
        (``surface_record``).

        Checkpointed segments: ``stop_after=k`` stops after k samples of this call and returns a checkpoint
        (``"complete": False``, the state, the next sample index and the records so far); ``resume=checkpoint`` continues
        it.  The result of a run split into segments is identical to the uninterrupted run."""
        omega = float(pulse.omega if omega is None else omega)
        if omega <= 0:
            omega = 1.0                                     # a static field: the time grid uses T = 2 pi
        T = 2 * np.pi / omega
        n_t = int(round(pulse.n_cycles * pts_per_cycle))
        t = np.linspace(0.0, pulse.n_cycles * T, n_t, endpoint=False)
        sample = t[1] - t[0]
        n_sub = int(np.ceil(sample / float(dt) - 1e-9))
        h = sample / n_sub
        V_full = np.array([radial_potential(self.grid, self.potential, int(l)) + self.V_abs for l in self.l_values])
        ap = AtomicPropagator(self.grid, V_full, self.l_values, 0.5 * h, backend=self.backend)
        bk = ap.backend
        vp = VelocityPairs(self.grid, self.l_values, self.c) if self.gauge == "velocity" else None
        r = self.grid.r
        if resume is None:
            phi = np.zeros((len(self.l_values), self.grid.n), complex)
            phi[self.l_init - abs(self.m)] = self.phi_init
            dip, acc, norm = np.empty(n_t), np.empty(n_t), np.empty(n_t)
            k_start = 0
        else:
            phi = np.array(resume["phi"], complex)
            dip, acc, norm = (np.array(resume[x], float) for x in ("dipole", "acceleration", "norm"))
            k_start = int(resume["next_sample"])
            if dip.size != n_t or abs(float(resume["dt"]) - h) > 1e-15:
                raise ValueError("the checkpoint belongs to a different time grid")
        k_end = n_t if stop_after is None else min(n_t, k_start + int(stop_after))
        ground_t = np.full(n_t, np.nan) if record_ground else None
        srf: Optional[dict[str, Any]] = None
        if surface is not None:
            jc = int(round(float(surface) / self.grid.dr)) - 1
            if jc < 2 or jc + 2 >= self.grid.n or r[jc] >= self.r_abs:
                raise ValueError("the surface must lie inside the grid and before the absorber")
            srf = {"R": float(r[jc]), "t": [], "phi": [], "dphi": [], "A": []}
            if resume is not None and resume.get("surface") is not None:      # continue the record of a checkpoint
                srf = {key: (list(val) if isinstance(val, (list, np.ndarray)) else val) for key, val in resume["surface"].items()}

            def rec(tt: float, Avec: float) -> None:
                srf["t"].append(tt)
                srf["phi"].append(phi[:, jc].copy())
                srf["dphi"].append((-phi[:, jc + 2] + 8 * phi[:, jc + 1] - 8 * phi[:, jc - 1] + phi[:, jc - 2]) / (12 * self.grid.dr))
                srf["A"].append(Avec)
            if resume is None or resume.get("surface") is None:
                rec(0.0, float(pulse.vector_potential(np.array([0.0]))[0]))
        for k in range(k_start, k_end):
            Ek = float(pulse.field(np.array([t[k]]))[0])
            if record_ground:
                Ak = float(pulse.vector_potential(np.array([t[k]]))[0]) if self.gauge == "velocity" else 0.0
                cast(np.ndarray, ground_t)[k] = self._ground_overlap(phi, Ak)
            dip[k] = self._expect_cos(phi, r)
            acc[k] = -self._expect_cos(phi, self.dVdr) - Ek
            norm[k] = float(np.sum(np.abs(phi) ** 2) * self.grid.dr)
            for s in range(n_sub):
                ts = t[k] + (s + 0.5) * h
                ap(phi)
                if self.gauge == "length":
                    length_gauge_step(phi, r, self.c, float(pulse.field(np.array([ts]))[0]), h, backend=bk)
                else:
                    cast(VelocityPairs, vp).step(phi, float(pulse.vector_potential(np.array([ts]))[0]), h, backend=bk)
                ap(phi)
                if srf is not None:
                    te = t[k] + (s + 1) * h
                    rec(te, float(pulse.vector_potential(np.array([te]))[0]))
        if k_end < n_t:
            return {"complete": False, "next_sample": k_end, "phi": phi, "dipole": dip, "acceleration": acc, "norm": norm,
                    "dt": h, "t": t, "gauge": self.gauge, "surface": srf}
        if srf is not None and post_time > 0:                   # field-free continuation (A constant at its final value)
            A_end = float(pulse.vector_potential(np.array([t[-1] + sample]))[0])
            t_end = srf["t"][-1]
            for s in range(int(np.ceil(post_time / h))):
                ap(phi)
                if abs(A_end) > 0 and self.gauge == "velocity":   # in the length gauge the field is zero after the pulse
                    cast(VelocityPairs, vp).step(phi, A_end, h, backend=bk)
                ap(phi)
                rec(t_end + (s + 1) * h, A_end)
        # the vector potential the pulse leaves (constant after tau); the populations are taken in the length gauge
        A_tau = float(pulse.vector_potential(np.array([t[-1] + sample]))[0]) if self.gauge == "velocity" else 0.0
        phi_len = self._length_gauge_state(phi, A_tau) if abs(A_tau) > _A_ZERO else phi
        out = {"complete": True, "t": t, "dipole": dip, "acceleration": acc, "norm": norm, "phi": phi, "dt": h, **self._final(phi_len)}
        if srf is not None:
            out["surface_record"] = {"R": srf["R"], "t": np.array(srf["t"]), "phi": np.array(srf["phi"]),
                                     "dphi": np.array(srf["dphi"]), "A": np.array(srf["A"]), "m": self.m,
                                     "l_values": self.l_values.copy(), "c": self.c.copy(), "dt": h, "gauge": self.gauge}
        if record_ground:
            out["ground_population_t"] = ground_t
        return out

    def _final(self, phi: np.ndarray) -> dict[str, Any]:
        dr = self.grid.dr
        i0 = self.l_init - abs(self.m)
        p_ground = float(abs(np.sum(self.phi_init * phi[i0]) * dr) ** 2)
        p_bound, per_l = 0.0, {}
        for l, (E, vecs) in self.bound.items():
            vecs = vecs[E < 0] if self.sae else vecs                 # bound states only (the shift may return none above)
            p = float(np.sum(np.abs(vecs @ phi[l - abs(self.m)] * dr) ** 2))
            per_l[l] = p
            p_bound += p
        inside = float(np.sum(np.abs(phi[:, self.grid.r < 20.0]) ** 2) * dr)
        norm = float(np.sum(np.abs(phi) ** 2) * dr)
        return {"ground_population": p_ground, "bound_population": p_bound, "bound_population_per_l": per_l,
                "norm_final": norm, "norm_inside_r20": inside, "ground_state_depletion": 1.0 - p_ground,
                "ionization_fraction": 1.0 - p_bound, "ionization_r20": 1.0 - inside}
