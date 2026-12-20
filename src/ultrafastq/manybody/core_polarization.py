# SPDX-License-Identifier: MIT
"""The single-active-electron TDSE with the polarization of the ionic core.

The ion left behind by the active electron is polarizable (polarizability alpha_c, an input: no value is assumed here).
In the field F at the ion, the sum of the laser field E(t) z^ and the field of the electron, the core acquires the dipole
alpha_c F and the energy -alpha_c F^2/2; the cross term and the electron's own term give the electron the potential
(Brabec, Ivanov and Corkum, Phys. Rev. A 54, R2551 (1996))

    V_pol(r) = -alpha_c / (2 (r^2 + r_c^2)^2)    (static: the electron polarizes the core),
    H_int = E(t) z (1 - alpha_c / (r^2 + r_c^2)^(3/2))   (the laser-induced core dipole screens the field at the electron),

with the bare r^-4 and r^-3 regularized at the core radius r_c (an input). :class:`CorePolarizationPotential` adds V_pol
to a central potential; :class:`PolarizedCoreSAE` propagates exactly as :class:`~ultrafastq.tdse3d.fedvr. TDSE3DFEDVR`
(the Crank-Nicolson half steps of the atomic part, the exact rotations of the l-pairs for the coupling) with the
coupling E(t) r_eff cos(theta), r_eff = r (1 - alpha_c/(r^2 + r_c^2)^(3/2)): the same floating-point operations, so that
alpha_c = 0 reproduces the plain SAE run bit for bit (IEEE x + (-0.0) = x and r (1 - 0) = r).

Observables: the dipole <z> of the electron, the total dipole of the electron and the core in the same sign convention,
<z (1 - alpha_c/(r^2 + r_c^2)^(3/2))> - alpha_c E(t) (minus the dipole moment of electron plus induced core dipole), the
Ehrenfest acceleration of <z>, -<(dV/dr + dV_pol/dr) cos(theta)> - E(t) <f + r f' cos^2(theta)> with f = r_eff/r, the
norm and the bound-state populations.  Checks: alpha_c = 0 against TDSE3DFEDVR bit for bit; the energy shift of a bound
state is <V_pol> to first order in alpha_c; the coupling stays unitary.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import numpy.typing as npt

from ..tdse3d.fedvr import TDSE3DFEDVR, FEDVRAtomicPropagator
from ..tdse3d.propagate import length_gauge_step

__all__ = ["CorePolarizationPotential", "PolarizedCoreSAE", "effective_coupling_radius"]


def effective_coupling_radius(r: npt.ArrayLike, alpha_c: float, r_c: float) -> np.ndarray:
    """r_eff = r (1 - alpha_c/(r^2 + r_c^2)^(3/2)): the radial factor of the screened coupling E(t) r_eff cos(theta)."""
    r = np.asarray(r, float)
    return np.asarray(r * (1.0 - float(alpha_c) / (r * r + float(r_c) ** 2) ** 1.5))


@dataclass(frozen=True)
class CorePolarizationPotential:
    """``base`` plus the static polarization potential -alpha_c/(2 (r^2 + r_c^2)^2) (a.u.); the other attributes
    (z_origin, ionization_potential, valence, name) are those of the base potential."""
    base: Any
    alpha_c: float
    r_c: float

    def V(self, r: npt.ArrayLike) -> np.ndarray:
        r = np.asarray(r)
        return np.asarray(self.base.V(r) + (-float(self.alpha_c) / (2.0 * (r * r + float(self.r_c) ** 2) ** 2)))

    def dVdr(self, r: npt.ArrayLike) -> np.ndarray:
        r = np.asarray(r)
        return np.asarray(self.base.dVdr(r) + 2.0 * float(self.alpha_c) * r / (r * r + float(self.r_c) ** 2) ** 3)

    @property
    def z_origin(self) -> float:
        return float(getattr(self.base, "z_origin", 1.0))

    @property
    def ionization_potential(self) -> float:
        return float(self.base.ionization_potential)

    @property
    def valence(self) -> Optional[tuple[int, int]]:
        return getattr(self.base, "valence", None)

    @property
    def name(self) -> str:
        return f"{getattr(self.base, 'name', 'potential')} + core polarization (alpha_c = {self.alpha_c}, r_c = {self.r_c})"


class PolarizedCoreSAE:
    """The SAE TDSE of ``potential`` with core polarization (module docstring) on the FE-DVR solver
    :class:`~ultrafastq.tdse3d.fedvr.TDSE3DFEDVR`, whose keyword arguments (``l_max``, ``bounds``, ``order``, ``r_abs``,
    ``width``, ``imag_ampl``, ``m``, ``n_bound``, ``l_bound``) are passed on.  ``alpha_c``: the polarizability of the
    ion (a.u.); ``r_c``: the core radius of the regularization (a.u.)."""

    def __init__(self, potential: Any, *, alpha_c: float, r_c: float, **solver: Any) -> None:
        if alpha_c < 0 or r_c <= 0:
            raise ValueError("alpha_c must be non-negative and r_c positive")
        self.alpha_c, self.r_c = float(alpha_c), float(r_c)
        self.potential = CorePolarizationPotential(potential, self.alpha_c, self.r_c)
        self.solver = TDSE3DFEDVR(self.potential, **solver)
        r = self.solver.grid.r
        self.r_eff = effective_coupling_radius(r, self.alpha_c, self.r_c)
        f = 1.0 - self.alpha_c / (r * r + self.r_c**2) ** 1.5
        fp = 3.0 * self.alpha_c * r / (r * r + self.r_c**2) ** 2.5
        self._f_minus_1 = f - 1.0
        self._r_fp = r * fp

    def _expect_cos2(self, phi: np.ndarray, g: np.ndarray) -> float:
        """<phi| g(r) cos^2(theta) |phi> over the partial waves (m of the solver)."""
        s = self.solver
        c = s.c                                   # <l+1|cos|l> for the l-values of the solver
        L = phi.shape[0]
        lv = s.l_values.astype(float)
        m2 = float(s.m) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            lower = np.where(lv > 0, (lv**2 - m2) / ((2 * lv - 1) * (2 * lv + 1)), 0.0)
        diag = ((lv + 1) ** 2 - m2) / ((2 * lv + 1) * (2 * lv + 3)) + np.clip(lower, 0.0, None)   # <l|cos^2|l>
        val = float(np.sum(diag * np.real(np.sum(np.conj(phi) * g[None, :] * phi, axis=1))))
        if L > 2:
            off = c[:-1] * c[1:]                  # <l+2|cos^2|l> = c_l c_{l+1}
            val += float(2 * np.sum(off * np.real(np.sum(np.conj(phi[2:]) * g[None, :] * phi[:-2], axis=1))))
        return val

    def run(self, pulse: Any, *, dt: float = 0.05, pts_per_cycle: int = 200, record_ground: bool = False) -> dict[str, Any]:
        """Propagate through ``pulse`` (length gauge) on the time grid of :meth:`TDSE3DFEDVR.run` (``pts_per_cycle``
        output samples per cycle, steps of at most ``dt``).  Returns ``t``, ``dipole`` (<z>), ``dipole_total``,
        ``acceleration`` (of <z>), ``norm``, the final state ``phi`` and the populations of :meth:`TDSE3DFEDVR.run`."""
        s = self.solver
        omega = float(pulse.omega) if pulse.omega > 0 else 1.0
        T = 2 * np.pi / omega
        n_t = int(round(pulse.n_cycles * pts_per_cycle))
        t = np.linspace(0.0, pulse.n_cycles * T, n_t, endpoint=False)
        sample = t[1] - t[0]
        n_sub = int(np.ceil(sample / float(dt) - 1e-9))
        h = sample / n_sub
        r = s.grid.r
        V_full = np.array([s.potential.V(r) + l * (l + 1) / (2 * r**2) + s.V_abs for l in s.l_values])
        ap = FEDVRAtomicPropagator(s.grid, V_full, 0.5 * h)
        i0 = s.l_init - abs(s.m)
        phi = np.zeros((len(s.l_values), s.grid.n), complex)
        phi[i0] = s.phi_init
        dip, acc, norm, dtot = np.empty(n_t), np.empty(n_t), np.empty(n_t), np.empty(n_t)
        ground_t = np.empty(n_t) if record_ground else None
        for k in range(n_t):
            Ek = float(pulse.field(np.array([t[k]]))[0])
            dip[k] = s._expect_cos(phi, r)
            corr = s._expect_cos(phi, self._f_minus_1 * r)
            dtot[k] = dip[k] + corr - self.alpha_c * Ek
            nk = float(np.sum(np.abs(phi) ** 2))
            extra = float(np.sum(self._f_minus_1[None, :] * np.abs(phi) ** 2)) + self._expect_cos2(phi, self._r_fp)
            acc[k] = -s._expect_cos(phi, s.dVdr) - Ek - Ek * extra
            norm[k] = nk
            if ground_t is not None:
                ground_t[k] = float(abs(np.vdot(s.phi_init, phi[i0])) ** 2)
            for j in range(n_sub):
                ts = t[k] + (j + 0.5) * h
                ap(phi)
                length_gauge_step(phi, self.r_eff, s.c, float(pulse.field(np.array([ts]))[0]), h)
                ap(phi)
        p_ground = float(abs(np.vdot(s.phi_init, phi[i0])) ** 2)
        p_bound, per_l = 0.0, {}
        for l, (E, vecs) in s.bound.items():
            vecs = vecs[E < 0]
            per_l[l] = float(np.sum(np.abs(vecs.conj() @ phi[l - abs(s.m)]) ** 2))
            p_bound += per_l[l]
        out: dict[str, Any] = {"t": t, "dipole": dip, "dipole_total": dtot, "acceleration": acc, "norm": norm, "phi": phi, "dt": h,
                               "ground_population": p_ground, "bound_population": p_bound, "bound_population_per_l": per_l,
                               "ground_state_depletion": 1 - p_ground, "ionization_fraction": 1 - p_bound,
                               "norm_final": float(np.sum(np.abs(phi) ** 2)), "alpha_c": self.alpha_c, "r_c": self.r_c}
        if ground_t is not None:
            out["ground_population_t"] = ground_t
        return out
