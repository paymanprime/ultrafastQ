# SPDX-License-Identifier: MIT
"""Band models with dipoles for the band-basis semiconductor Bloch equations.

A :class:`BandModel` is one line in k-space along the field direction: N bands with energies eps_n(k), velocities
v_n(k) = d eps_n/dk and the Hermitian dipole matrix D_nm(k) = i <u_n | d_k u_m>. All three are tabulated over one
period of the line and interpolated periodically (linearly, element by element). The velocity matrix in the band
basis is

    v_nm(k) = delta_nm v_n(k) + (1 - delta_nm) i (eps_n - eps_m) D_nm(k).

**Constructors:**
* :meth:`BandModel.from_kp_two_band`: a valence and a conduction band from cosine series with the k.p dipole
  d(k) = sqrt(E_p / (2 eps_g(k)^2)), real, with no Berry connection. ZnO from Rivera-Dean et al., PRB 109, 035203
  (2024), Table I (``theory.bloch_quantum_optics.zno_bands``) is this form.
* :meth:`BandModel.from_tight_binding`: the bands of a :class:`TightBinding` along a line through k_perp. The
  eigenvectors are fixed by parallel transport along the closed loop, and each band's Berry (Zak) phase is spread
  evenly over the loop, so that the gauge is smooth and periodic and the diagonal connections are constants
  (phi_n / period). D_nm then follows by central differences. ``meta["zak_phases"]`` holds the phases phi_n, the
  loop integrals of D_nn (for one occupied band, the value of ``topology.zak_phase``). In the orbital-phase convention of ``TightBinding`` the
  position operator is i grad_k, so these dipoles include the intracell positions, and the band-basis length gauge
  describes the same physics as the velocity-gauge Wannier solver (``solids.sbe.sbe_velocity_gauge``). Models with
  off-diagonal Wannier position elements are not supported here; use the velocity-gauge solver for them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

__all__ = ["BandModel"]


@dataclass
class BandModel:
    name: str
    k: np.ndarray                    # (n_tab,) one period, endpoint excluded
    energies: np.ndarray             # (n_tab, N)
    velocities: np.ndarray           # (n_tab, N)
    dipoles: np.ndarray              # (n_tab, N, N) complex, Hermitian
    period: float
    n_occupied: int = 1
    meta: dict = field(default_factory=dict)

    @property
    def n_bands(self) -> int:
        return int(self.energies.shape[1])

    def _interp(self, tab: np.ndarray, kq: np.ndarray) -> np.ndarray:
        """Periodic linear interpolation of a table (n_tab, ...) at the momenta kq (any shape)."""
        kq = np.asarray(kq, float)
        x = (kq - self.k[0]) / (self.k[1] - self.k[0])
        n = self.k.size
        i0 = np.floor(x).astype(int)
        f = x - i0
        i0 %= n
        i1 = (i0 + 1) % n
        f = f.reshape(f.shape + (1,) * (tab.ndim - 1))
        return (1 - f) * tab[i0] + f * tab[i1]

    def at(self, kq: np.ndarray) -> tuple:
        """(energies, velocities, dipoles) at the momenta kq."""
        return self._interp(self.energies, kq), self._interp(self.velocities, kq), self._interp(self.dipoles, kq)

    def velocity_matrix(self, kq: np.ndarray) -> np.ndarray:
        e, v, d = self.at(kq)
        N = self.n_bands
        vm = 1j * (e[..., :, None] - e[..., None, :]) * d
        idx = np.arange(N)
        vm[..., idx, idx] = v
        return vm

    def gap_range(self) -> tuple:
        g = self.energies[:, self.n_occupied] - self.energies[:, self.n_occupied - 1]
        return float(g.min()), float(g.max())

    # ------------------------------------------------------------------------------------------------ constructors
    @classmethod
    def from_kp_two_band(cls, bands, n_tab: int = 4096, name: Optional[str] = None) -> "BandModel":
        """From ``theory.bloch_quantum_optics.TightBindingBands`` (cosine series and the k.p dipole)."""
        a = float(bands.lattice)
        period = 2 * np.pi / a
        k = -np.pi / a + period * np.arange(int(n_tab)) / int(n_tab)
        ev, ec = bands.energies(k)
        vv, vc = bands.velocities(k)
        d = bands.dipole(k)
        D = np.zeros((k.size, 2, 2), complex)
        D[:, 0, 1] = D[:, 1, 0] = d
        return cls(name or getattr(bands, "name", "k.p two-band"), k, np.stack([ev, ec], 1), np.stack([vv, vc], 1), D, period, 1,
                   {"source": "k.p two-band (cosine series, d = sqrt(E_p / 2 eps_g^2))", "lattice": a, "kane": float(bands.kane)})

    @classmethod
    def from_tight_binding(cls, model, direction=None, *, n_tab: int = 2048, k_perp=None, n_occupied: int = 1,
                           name: Optional[str] = None) -> "BandModel":
        """The bands of a ``TightBinding`` along the line k = k_perp + s e, s over one period of the line (the
        lattice must be periodic along e: the period is the length of the shortest reciprocal vector along e)."""
        if getattr(model, "has_connection", False):
            raise ValueError("off-diagonal Wannier position elements: use solids.sbe.sbe_velocity_gauge")
        d = model.dim
        e = np.zeros(d)
        if direction is None:
            e[0] = 1.0
        else:
            e = np.asarray(direction, float)
        e = e / np.linalg.norm(e)
        B = 2 * np.pi * np.linalg.inv(model.lattice).T                  # reciprocal vectors (rows)
        # the period along e: the smallest s > 0 with s e a reciprocal lattice vector
        coeff = np.linalg.solve(B.T, e)                                  # e = coeff @ B
        nz = np.abs(coeff) > 1e-9
        if not np.all(np.abs(coeff[nz] / np.min(np.abs(coeff[nz])) - np.round(coeff[nz] / np.min(np.abs(coeff[nz])))) < 1e-6):
            raise ValueError("the field direction is not along a reciprocal lattice vector")
        period = float(1.0 / np.min(np.abs(coeff[nz])))
        kp = np.zeros(d) if k_perp is None else np.asarray(k_perp, float)
        s = -0.5 * period + period * np.arange(int(n_tab)) / int(n_tab)
        ks = kp[None, :] + s[:, None] * e[None, :]
        H = model.H(ks)
        w, U = np.linalg.eigh(H)                                         # (n, N), (n, b, N)
        n = s.size
        # parallel transport along the loop, then spread the Berry phase evenly
        for j in range(1, n):
            ov = np.einsum("bi,bi->i", U[j - 1].conj(), U[j])
            U[j] = U[j] * np.exp(-1j * np.angle(ov))[None, :]
        # close the loop: u(k + G) equals u(k) up to the orbital phases exp(-i G . tau) of the convention
        Gv = period * e
        phase_tau = np.exp(-1j * (model.positions @ Gv))                 # (b,)
        u_end = phase_tau[:, None] * U[0]
        ov = np.einsum("bi,bi->i", U[-1].conj(), u_end)
        zak = np.angle(ov)                                               # the phase still missing to close the loop: minus the band's Zak phase
        U = U * np.exp(1j * np.outer(np.arange(n) / n, zak))[:, None, :]
        # central differences, wrapping through the closing condition
        Up = np.concatenate([U[1:], (phase_tau[:, None] * U[0])[None]], 0)
        Um = np.concatenate([(np.conj(phase_tau)[:, None] * U[-1])[None], U[:-1]], 0)
        dU = (Up - Um) / (2 * (s[1] - s[0]))
        D = 1j * np.einsum("kbn,kbm->knm", U.conj(), dU)
        D = 0.5 * (D + np.conj(np.swapaxes(D, 1, 2)))                    # Hermitian part (removes O(dk^2) noise)
        gH = model.grad_H(ks)                                            # (n, d, b, b) or (n, b, b, d)
        if gH.shape[-1] == d and gH.shape[-2] == model.n_bands:
            gHe = np.einsum("kabd,d->kab", gH, e)
        else:
            gHe = np.einsum("kdab,d->kab", gH, e)
        v = np.real(np.einsum("kbn,kbc,kcn->kn", U.conj(), gHe, U))
        return cls(name or "tight-binding line", s, w, v, D, period, int(n_occupied),
                   {"source": "TightBinding (parallel transport, Zak phase spread over the loop)", "zak_phases": (-zak).tolist(),
                    "direction": e.tolist(), "k_perp": kp.tolist()})
