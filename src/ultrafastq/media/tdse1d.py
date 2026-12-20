# SPDX-License-Identifier: MIT
"""One-dimensional TDSE atom and photoelectron spectra (A.4).

``TDSEAtom1D`` solves ``i∂_tψ = [−½∂_x² + V(x) + xE(t)]ψ`` (length gauge,
dipole approximation) with the soft-core potential ``V = −Z/√(x² + a²)``
by a second-order split-operator scheme on an FFT grid, starting from the
imaginary-time ground state, with a cos^{1/8} absorbing mask.  It exposes
the same ``response(E0, omega, n_cycles, pts_per_cycle, field_fn)``
interface as the other media (dipole and acceleration time series,
harmonic spectrum from the acceleration, ionization fraction as the norm
lost to the mask plus the continuum population), so it can be used as an
*oracle* for the SFA and as an ensemble medium in
:func:`ultrafastq.experiment.run_experiment`.  It is slow compared with
the SFA (seconds per pulse) and is meant for convergence figures.

``photoelectron_spectrum`` gives the ATI momentum distribution by the mask method: every piece of the wavefunction that
the mask removes is projected onto the Volkov states of the field at the moment of its removal, and these amplitudes are
summed coherently with the projection of the outgoing part (outside a radius ``r0``) left on the grid at the end; the
electrons that reach the mask while the field is on are thereby counted at their final momentum, with their
interference. The removed pieces are taken to move freely: the potential beyond the mask is left out, which moves the
slow electrons' ATI peaks by up to about a tenth of a photon (0.04 omega forward and 0.11 omega backward against a
+-600-bohr box).

The direct-electron SFA amplitude ``ati_direct_amplitude``,
``M(p) = −i ∫ dt E(t) d(p + A(t)) exp[i S(p,t)]`` with
``S = ∫^t {½[p + A]² + I_p}``, gives the 2U_p direct plateau on the same
time grid as the dipole SFA (no rescattering: the 10U_p plateau is out of
scope).  :func:`ati_spectrum_quantum_driver` in :mod:`ultrafastq.experiment`
averages either over the driver ensemble.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .targets import Medium

_VOLKOV_FLOOR = 1e-14       # removed amplitudes below this (the ground state's tail in the mask) are not projected


class TDSEAtom1D(Medium):
    """Soft-core 1D atom on an FFT grid.

    Parameters
    ----------
    soft_core_a : float
        Softening parameter; ``a = √2`` with ``Z = 1`` gives the ground-state
        energy −0.5 a.u. (the standard hydrogen-like model).
    x_max, n_x : float, int
        Grid half-width and number of points.
    dt : float
        Time step (a.u.) for the split-operator propagation (sub-steps of the
        field grid are taken automatically).
    """

    #: the batch of shots runs in one thread: an ensemble with a process pool (n_jobs > 1) does not use it
    batch_parallel = False

    def __init__(self, soft_core_a: float = np.sqrt(2.0), Z: float = 1.0, x_max: float = 200.0,
                 n_x: int = 2048, dt: float = 0.05, mask_fraction: float = 0.2,
                 damage_threshold_wcm2: Optional[float] = None):
        self.name = "tdse1d"
        self.damage_threshold_wcm2 = damage_threshold_wcm2
        # the constructor's parameters, kept as given (the grid and the mask below are built from them)
        self.soft_core_a, self.x_max, self.n_x, self.mask_fraction = soft_core_a, x_max, n_x, mask_fraction
        self.a, self.Z = float(soft_core_a), float(Z)
        self.x = np.linspace(-x_max, x_max, int(n_x), endpoint=False)
        self.dx = float(self.x[1] - self.x[0])
        self.k = 2 * np.pi * np.fft.fftfreq(int(n_x), d=self.dx)
        self.V = -self.Z / np.sqrt(self.x**2 + self.a**2)
        self.dt = float(dt)
        m = np.ones_like(self.x)
        w = mask_fraction * x_max
        edge = np.abs(self.x) > x_max - w
        # clipped at zero: at the grid's first point, |x| = x_max, rounding can put the cosine a hair below zero, and
        # its eighth root would be NaN
        m[edge] = np.clip(np.cos(0.5 * np.pi * (np.abs(self.x[edge]) - (x_max - w)) / w), 0.0, 1.0) ** 0.125
        self.mask = m
        self.psi0, self.E0_bound = self._ground_state()

    # ------------------------------------------------------------------
    def _ground_state(self, n_iter: int = 4000, tau: float = 0.05):
        psi = np.exp(-self.x**2 / 4.0).astype(complex)
        expV = np.exp(-0.5 * tau * self.V)
        expT = np.exp(-tau * 0.5 * self.k**2)
        for _ in range(n_iter):
            psi = expV * psi
            psi = np.fft.ifft(expT * np.fft.fft(psi))
            psi = expV * psi
            psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * self.dx)
        T = np.fft.ifft(0.5 * self.k**2 * np.fft.fft(psi))
        E = float(np.real(np.sum(np.conj(psi) * (T + self.V * psi)) * self.dx))
        return psi, E

    @property
    def Ip(self) -> float:
        return -self.E0_bound

    # ------------------------------------------------------------------
    def propagate(self, field: np.ndarray, t: np.ndarray, record_flux: bool = True, record_volkov: bool = False) -> dict:
        """Propagate the ground state through ``field(t)`` (a.u.); returns the
        dipole ⟨x⟩, acceleration ⟨−dV/dx − E⟩, norm, final ψ and the
        absorbed momentum-space flux.  ``record_volkov=True``
        also projects every piece the mask removes onto the Volkov states at
        the moment of its removal (``absorbed_volkov_k``, with the Volkov phase
        ``volkov_phase_k`` and ``vector_potential_final``), which
        :meth:`photoelectron_spectrum` needs; it costs about half a propagation
        more, so it is off unless photoelectrons are asked for."""
        n_sub = max(1, int(np.ceil((t[1] - t[0]) / self.dt)))
        dt = (t[1] - t[0]) / n_sub
        expT = np.exp(-1j * dt * 0.5 * self.k**2)
        psi = self.psi0.copy()
        dVdx = np.gradient(self.V, self.dx)
        dip, acc, norm = [], [], []
        absorbed = np.zeros_like(self.k, dtype=float)
        volkov = np.zeros(self.k.size, complex)       # Volkov amplitudes of the removed pieces, per canonical momentum
        A, S = 0.0, np.zeros(self.k.size)              # A(t) = -int E, and the Volkov phase int (k + A)^2 / 2
        for i in range(len(t)):
            for j in range(n_sub):
                E_now = field[i] + (field[min(i + 1, len(t) - 1)] - field[i]) * (j + 0.5) / n_sub
                expV = np.exp(-1j * 0.5 * dt * (self.V + self.x * E_now))
                psi = expV * psi
                psi = np.fft.ifft(expT * np.fft.fft(psi))
                psi = expV * psi
                if record_volkov:
                    S += 0.5 * (self.k + (A - 0.5 * E_now * dt)) ** 2 * dt
                    A -= E_now * dt
                if record_flux or record_volkov:
                    removed = psi * (1.0 - self.mask)
                    mx = np.abs(removed).max()
                    if record_flux and mx > 0:
                        absorbed += np.abs(np.fft.fft(removed)) ** 2
                    if record_volkov and mx > _VOLKOV_FLOOR:
                        volkov += np.fft.fft(removed * np.exp(-1j * A * self.x)) * np.exp(1j * S)
                psi = psi * self.mask
            rho = np.abs(psi) ** 2
            dip.append(float(np.sum(rho * self.x) * self.dx))
            acc.append(float(-np.sum(rho * dVdx) * self.dx - field[i]))
            norm.append(float(np.sum(rho) * self.dx))
        out = {"dipole": np.array(dip), "acceleration": np.array(acc), "norm": np.array(norm),
               "psi": psi, "absorbed_flux_k": absorbed, "t": np.asarray(t, float)}
        if record_volkov:
            out.update(absorbed_volkov_k=volkov, volkov_phase_k=S, vector_potential_final=float(A))
        return out

    def propagate_magnus(self, field: np.ndarray, t: np.ndarray, scheme: str = "cfm4", *, krylov_tol: float = 1e-10,
                         dt: Optional[float] = None, m_max: int = 40) -> dict:
        """:meth:`propagate` with a Magnus integrator of :mod:`ultrafastq.numerics.propagators` instead of the
        second-order split operator: ``"midpoint"`` (order 2), ``"cfm4"`` or ``"cfm6"``, each exponential
        by Lanczos with the defect bound ``krylov_tol``.  The conventions are those of :meth:`propagate`: record i follows
        the interval [t_i, t_i + dt] with the field linear from field[i] to field[i + 1] (constant after the last sample),
        the same sub-steps (``dt``, default the atom's) and the same mask after every sub-step.  Returns the records of
        :meth:`propagate` (without the absorbed flux) and the summed Krylov error bound: the reference against which the
        split operator's time-step error is measured."""
        from ..numerics.propagators import FieldHamiltonian, magnus_step
        t = np.asarray(t, float)
        field = np.asarray(field, float)
        step = self.dt if dt is None else float(dt)
        n_sub = max(1, int(np.ceil((t[1] - t[0]) / step)))
        h = (t[1] - t[0]) / n_sub
        half_k2 = 0.5 * self.k**2

        def H0(psi):
            return np.fft.ifft(half_k2 * np.fft.fft(psi)) + self.V * psi

        span = float(t[1] - t[0])
        cur = {"i": 0}

        def Ex(tt):
            i = cur["i"]
            a, b = field[i], field[min(i + 1, len(t) - 1)]
            return float(a + (b - a) * (tt - t[i]) / span)
        H = FieldHamiltonian(H0, (lambda psi: self.x * psi,), (Ex,))
        psi = self.psi0.astype(complex).copy()
        dVdx = np.gradient(self.V, self.dx)
        dip, acc, norm = [], [], []
        err, nmv = 0.0, 0
        for i in range(len(t)):
            cur["i"] = i
            for j in range(n_sub):
                psi, e, n = magnus_step(H, psi, float(t[i] + j * h), h, scheme, tol=krylov_tol, m_max=m_max)
                psi = psi * self.mask
                err += e
                nmv += n
            rho = np.abs(psi) ** 2
            dip.append(float(np.sum(rho * self.x) * self.dx))
            acc.append(float(-np.sum(rho * dVdx) * self.dx - field[i]))
            norm.append(float(np.sum(rho) * self.dx))
        return {"dipole": np.array(dip), "acceleration": np.array(acc), "norm": np.array(norm), "psi": psi, "t": t,
                "krylov_error_bound": err, "matvecs": nmv, "scheme": scheme}

    def propagate_batch(self, fields: np.ndarray, t: np.ndarray, record_flux: bool = True, record_volkov: bool = False) -> list:
        """:meth:`propagate` for every row of ``fields`` (shots on one grid): the wavefunctions of all shots are the
        rows of one array, with one FFT per step for all of them, and each shot equals its single propagation bit
        for bit (elementwise operations, transforms and sums row by row)."""
        fields = np.atleast_2d(np.asarray(fields, dtype=float))
        nb, n_t = fields.shape
        n_sub = max(1, int(np.ceil((t[1] - t[0]) / self.dt)))
        dt = (t[1] - t[0]) / n_sub
        expT = np.exp(-1j * dt * 0.5 * self.k**2)
        psi = np.repeat(self.psi0[None, :], nb, axis=0)
        dVdx = np.gradient(self.V, self.dx)
        dip, acc, norm = np.zeros((nb, n_t)), np.zeros((nb, n_t)), np.zeros((nb, n_t))
        absorbed = np.zeros((nb, len(self.k)), dtype=float)
        volkov = np.zeros((nb, len(self.k)), dtype=complex)
        A, S = np.zeros(nb), np.zeros((nb, len(self.k)))
        for i in range(n_t):
            for j in range(n_sub):
                E_now = fields[:, i] + (fields[:, min(i + 1, n_t - 1)] - fields[:, i]) * (j + 0.5) / n_sub
                expV = np.exp(-1j * 0.5 * dt * (self.V[None, :] + self.x[None, :] * E_now[:, None]))
                psi = expV * psi
                psi = np.fft.ifft(expT * np.fft.fft(psi, axis=1), axis=1)
                psi = expV * psi
                if record_volkov:
                    S += 0.5 * (self.k[None, :] + (A - 0.5 * E_now * dt)[:, None]) ** 2 * dt
                    A -= E_now * dt
                if record_flux or record_volkov:
                    removed = psi * (1.0 - self.mask)
                    mx = np.abs(removed).max(axis=1)
                    rows = mx > 0
                    if record_flux and rows.any():
                        absorbed[rows] += np.abs(np.fft.fft(removed[rows], axis=1)) ** 2
                    rows = mx > _VOLKOV_FLOOR
                    if record_volkov and rows.any():
                        volkov[rows] += (np.fft.fft(removed[rows] * np.exp(-1j * A[rows, None] * self.x[None, :]), axis=1)
                                         * np.exp(1j * S[rows]))
                psi = psi * self.mask
            rho = np.abs(psi) ** 2
            dip[:, i] = np.sum(rho * self.x, axis=1) * self.dx
            acc[:, i] = -np.sum(rho * dVdx, axis=1) * self.dx - fields[:, i]
            norm[:, i] = np.sum(rho, axis=1) * self.dx
        outs = [{"dipole": dip[b], "acceleration": acc[b], "norm": norm[b], "psi": psi[b], "absorbed_flux_k": absorbed[b],
                 "t": np.asarray(t, float)} for b in range(nb)]
        if record_volkov:
            for b, o in enumerate(outs):
                o.update(absorbed_volkov_k=volkov[b], volkov_phase_k=S[b], vector_potential_final=float(A[b]))
        return outs

    def _grid(self, E0: float, omega: float, n_cycles: float, pts_per_cycle: int, field_fn: Optional[Callable]):
        T = 2 * np.pi / omega
        n_t = int(n_cycles * pts_per_cycle)
        t = np.linspace(0.0, n_cycles * T, n_t, endpoint=False)
        if field_fn is None:
            field = E0 * np.sin(np.pi * t / (n_cycles * T)) ** 2 * np.cos(omega * t)
        else:
            field = np.asarray(field_fn(t), dtype=float)
        return t, field

    def response(self, E0: float, omega: float, n_cycles: float = 8.0, pts_per_cycle: int = 200,
                 field_fn: Optional[Callable] = None, photoelectrons: bool = False, **kwargs) -> dict:
        """The record of one shot (harmonics, ionization, the final ψ, ...); ``photoelectrons=True`` also records the
        Volkov amplitudes that :meth:`photoelectron_spectrum` needs, which it otherwise computes by propagating again."""
        t, field = self._grid(E0, omega, n_cycles, pts_per_cycle, field_fn)
        return self._record(t, field, self.propagate(field, t, record_volkov=photoelectrons), omega)

    def response_batch(self, E0s, omega: float, n_cycles: float = 8.0, pts_per_cycle: int = 200,
                       field_fn: Optional[Callable] = None, photoelectrons: bool = False, **kwargs) -> list:
        """:meth:`response` at the field amplitudes ``E0s`` (the nodes of an ensemble, on one grid), the shots
        propagated together (:meth:`propagate_batch`); each equals :meth:`response` bit for bit."""
        if field_fn is not None:
            return [self.response(e, omega, n_cycles, pts_per_cycle, field_fn, photoelectrons=photoelectrons) for e in E0s]
        grids = [self._grid(float(e), omega, n_cycles, pts_per_cycle, None) for e in E0s]
        t = grids[0][0]
        outs = self.propagate_batch(np.stack([g[1] for g in grids]), t, record_volkov=photoelectrons)
        return [self._record(t, g[1], out, omega) for g, out in zip(grids, outs)]

    def _record(self, t: np.ndarray, field: np.ndarray, out: dict, omega: float) -> dict:
        acc = out["acceleration"]
        from ..numerics.spectra import spectrum_from_acceleration
        sp = spectrum_from_acceleration(t, acc, omega)          # the measure shared with the 3D solver
        # ionization: norm lost plus population outside the core region
        rho = np.abs(out["psi"]) ** 2
        outside = float(np.sum(rho[np.abs(self.x) > 20.0]) * self.dx)
        ion = float(1.0 - out["norm"][-1] + outside)
        # ground-state depletion 1 - |<psi_0|psi(tau)>|^2: the quantity the SFA's survival amplitude describes, and the
        # definition of saturation used when models are compared
        depletion = float(1.0 - abs(np.sum(np.conj(self.psi0) * out["psi"]) * self.dx) ** 2)
        return {"harmonics": sp["harmonics"], "spectrum": sp["spectrum"], "amplitude": sp["amplitude"],
                "ionization_fraction": ion, "ground_state_depletion": depletion, "convention": "dipole_acceleration",
                "dipole": out["dipole"], "acceleration": acc, "t": t,
                "field": field, "norm": out["norm"], "psi": out["psi"], "absorbed_flux_k": out["absorbed_flux_k"],
                **{k: out[k] for k in ("absorbed_volkov_k", "volkov_phase_k", "vector_potential_final") if k in out}}

    def photoelectron_spectrum(self, resp: dict, p_grid: np.ndarray, r0: float = 20.0, method: str = "mask",
                               edge_width: float = 2.0) -> np.ndarray:
        """ATI momentum distribution dP/dp at the final momenta ``p_grid`` (a.u.).

        ``method="mask"`` (the default): the Volkov amplitudes of the pieces removed by the mask (recorded by
        :meth:`propagate` at the moment of their removal) plus the Volkov projection of the outgoing part of the final
        wavefunction, ``|x| > r0`` with a tanh edge of width ``edge_width`` bohr, summed coherently; the momenta are the
        final kinetic ones (``k + A`` at the end of the grid). ``method="flux"`` is the simpler estimate: the
        plane-wave projection of the outgoing part (with a sharp edge) plus the incoherent sum of the removed pieces'
        momentum distributions at the moment of removal. It counts the electrons absorbed while the field is on at their
        momentum at that time and without their interference, so where the mask absorbs during the pulse (the default
        box at 1e14 W/cm², 800 nm, 8 cycles) it flattens the ATI comb and fills the spectrum beyond 2 U_p with a floor
        instead of the rescattering plateau.

        The Volkov records come from ``response(..., photoelectrons=True)``; for a response without them the shot is
        propagated again from its ``field`` and ``t`` (the same final ψ, checked) and the records are stored in
        ``resp`` for the next call."""
        if method not in ("mask", "flux"):
            raise ValueError("method must be 'mask' or 'flux'")
        order = np.argsort(self.k)
        if method == "mask" and "absorbed_volkov_k" not in resp:
            if "field" not in resp or "t" not in resp:
                raise ValueError("the mask method needs the Volkov records (response(..., photoelectrons=True) or "
                                 "propagate(..., record_volkov=True)) or the response's field and t; method='flux' gives the simpler estimate")
            again = self.propagate(np.asarray(resp["field"], float), np.asarray(resp["t"], float), record_flux=False, record_volkov=True)
            if not np.array_equal(again["psi"], resp["psi"]):
                raise ValueError("this response was not computed by this atom (its final wavefunction differs)")
            resp.update({k: again[k] for k in ("absorbed_volkov_k", "volkov_phase_k", "vector_potential_final")})
        if method == "flux":
            psi = resp["psi"] * (np.abs(self.x) > r0)
            phi_k = np.abs(np.fft.fft(psi) * self.dx) ** 2 / (2 * np.pi)
            total = phi_k + resp["absorbed_flux_k"] * self.dx**2 / (2 * np.pi)
            return np.interp(p_grid, self.k[order], total[order])
        A = float(resp["vector_potential_final"])
        edge = 0.5 * (1.0 + np.tanh((np.abs(self.x) - r0) / edge_width))
        amp = resp["absorbed_volkov_k"] + np.fft.fft(resp["psi"] * edge * np.exp(-1j * A * self.x)) * np.exp(1j * resp["volkov_phase_k"])
        dens = np.abs(amp) ** 2 * self.dx**2 / (2 * np.pi)
        return np.interp(np.asarray(p_grid, float) - A, self.k[order], dens[order])


def ati_direct_amplitude(field: np.ndarray, t: np.ndarray, p_grid: np.ndarray, Ip: float) -> np.ndarray:
    """Direct-electron SFA amplitude ``M(p)`` on the field grid (hydrogenic
    1s dipole), vectorized over ``p_grid``."""
    dt = t[1] - t[0]
    A = -np.cumsum(field) * dt
    A = A - A[-1]                     # A(t_final) = 0 (measured momenta are canonical)
    kappa = np.sqrt(2 * Ip)
    p = np.asarray(p_grid, float)[:, None]
    v = p + A[None, :]
    d = 1j * 2 ** 3.5 * kappa ** 2.5 * v / (np.pi * (v**2 + kappa**2) ** 3)
    S = np.cumsum(0.5 * v**2 + Ip, axis=1) * dt
    M = -1j * np.sum(field[None, :] * d * np.exp(1j * S), axis=1) * dt
    return M
