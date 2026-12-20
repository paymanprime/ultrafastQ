# SPDX-License-Identifier: MIT
"""Maxwell propagation through thick crystals: multi-pole dispersion, instantaneous chi(2) and chi(3), perfectly matched
layers and batched SBE cells.

The grid, units and source are those of :mod:`ultrafastq.solids.maxwell_film`: one dimension, normal
incidence, E along x and B along y, Gaussian atomic units, a Yee grid with E on the nodes at the integer steps and B on
the half nodes at the half steps, c dt = S dz (S = 1/2 by default), and the incident pulse ``incident(t)`` (its field at
the front face in vacuum) entering through a total-field/scattered-field boundary.  The crystal is a stack of nodes,
each carrying its own polarization:

    dD/dt = -c dB/dz - 4 pi J,      dB/dt = -c dE/dz,      D = eps_inf E + 4 pi (chi2 E^2 + chi3 E^3),

where J is the current of the dispersive medium (the time derivative of its polarization) and the bracket the
instantaneous nonlinear polarization P_NL, entered through its current dP_NL/dt.

* **Multi-pole dispersion** (:class:`LorentzPoleMedium`): any number of Lorentz poles, P_j'' + gamma_j P_j' +
  omega_j^2 P_j = (Delta_j omega_j^2 / 4 pi) E, J = sum_j P_j', advanced by the auxiliary-differential-equation
  update of ``maxwell_film.LorentzMedium`` for every pole; the poles come from a Sellmeier formula (exactly) or from a
  fit (:mod:`ultrafastq.solids.sellmeier`).  The scheme's own dielectric function is the continuum one with omega^2
  replaced by Omega^2 = (2 / dt)^2 sin^2(omega dt / 2) and gamma omega by gamma sin(omega dt) / dt
  (:func:`discrete_epsilon`), and its plane waves obey sin(k dz / 2) = sqrt(eps_d) sin(omega dt / 2) / S
  (:func:`grid_wavenumber`): the exact dispersion of the grid, second order in dz.
* **Instantaneous chi(2) and chi(3)** (functions of the depth) and the background eps_inf: the crystal's nodes carry
  D = eps_inf E + 4 pi P_NL(E), updated exactly, D^{n+1} = D^n - S (B_{i+1/2} - B_{i-1/2}) - 4 pi dt J^{n+1/2}, and
  E^{n+1} solves D(E^{n+1}) = D^{n+1} node by node by Newton's method (vectorized, from E^n; it stops when the
  correction is below sqrt(``newton_tol``) of the field, which leaves a relative error of about ``newton_tol`` by the
  quadratic convergence).  The total current of a node, dispersive and instantaneous, is (E_v^{n+1} - E^{n+1}) /
  (4 pi dt) with E_v^{n+1} = E^n - S (B_{i+1/2} - B_{i-1/2}) the vacuum update; it enters the work on the medium.
* **Perfectly matched layers** (:func:`cpml_coefficients`): the convolutional PML of Roden and Gedney (Microw. Opt.
  Technol. Lett. 27, 334 (2000)), d/dz -> (1/s) d/dz with s = kappa + sigma / (alpha - i omega), polynomial grading
  sigma = sigma_max (depth / thickness)^m with sigma_max = -(m + 1) c ln(R_0) / (2 thickness) for the normal-incidence
  reflection R_0 of the continuous layer, recursive convolution psi^n = b psi^{n-1} + a dF^n (b = exp(-(sigma / kappa
  + alpha) dt), a = sigma (b - 1) / (sigma kappa + kappa^2 alpha)), PEC walls behind.  kappa = 1 and alpha = 0 (the
  defaults) give Berenger's layer.  The stretching acts on the derivative only, so the layer is matched to any medium
  in it: with ``back="medium"`` the crystal runs into the right layer (a semi-infinite crystal, no back face).
  :func:`pml_reflection` measures what it reflects (against a reference grid on which nothing returns in time).
* **Batched SBE cells** (:class:`BatchedSBEMedium`): the velocity-gauge SBE of ``maxwell_film.SBEMedium`` at every
  node (same constructor, same step: the exact unitary of H(k + A e) with the node's own vector potential, relaxation
  in the band basis, ``n_sub`` sub-steps), with all (node, k) points advanced as one batch: one batched diagonalization
  per sub-step instead of one per node, in chunks of ``chunk_points`` (node, k) points.  Each node equals the film's
  to round-off.  :class:`CompositeMedium` adds currents (e.g. a Sellmeier background and SBE cells).

**Driver** (:func:`propagate_thick`).  The layout of ``maxwell_film.propagate_film`` with the layers outside: [PML |
reflected recorder | ``margin`` | source | ``margin`` | crystal | ``margin`` | transmitted recorder | ``margin`` |
PML].  The bookkeeping is the film's: the fluences of the incident, transmitted and reflected fields (c / 4 pi int E^2
dt per unit area; with ``back="medium"`` the transmitted one is the Poynting flux c / 4 pi int E B dt in the crystal),
and the work on the medium, int dt sum dz J E with J the total current (dispersive, SBE and instantaneous); their
balance closes to the discretization error.  With ``boundary="mur"`` and no layers the grid, the updates and the order
of the operations are those of ``propagate_film``: for the same medium the two give the same fields to round-off (cell
maxwell-thick-film-limit, the thin film as the limit of the thick crystal).

**Closed forms.**  :func:`discrete_epsilon` and :func:`grid_wavenumber` (above); :func:`harmonic_steady_state`, the
undepleted plane-wave harmonic of order q in a uniform medium of the grid whose nodes carry a nonlinear coefficient
profile c_j: the grid's equation for the harmonic, E_{n+1} - 2 E_n + E_{n-1} + 4 sin^2(k_q dz / 2) E_n = -s P_n, has
the Green function G_m = exp(i k_q |m| dz) / (2 i sin(k_q dz)), so the steady state is sum_j G_{n-j} c_j
exp(i q k_1 j dz) up to a constant (exact for the grid); a vacuum face before node 0 adds its reflection of the
backward harmonic with the grid's exact coefficient (``k_front``).  Inside a region that starts at node a, far from its
end and with the end tapered over several wavelengths, the modulus squared is that of L^2 sinc^2(Delta k L / 2)
(:func:`phase_matching_law`, Delta k = k_q - q k_1, L = (n - a + 1/2) dz the depth into the region) up to a constant
background of relative size (Delta k / 2 k_q)^2 / 4 (the backward emission of the nodes just ahead, which also scales
the curve by 1 + O(Delta k / k_q)), and, for a region that starts at a vacuum face, ((Delta k / (k_q + k_0))^2 / 4
from the face's free wave; an abrupt end radiates a backward harmonic of relative amplitude Delta k / (2 (k_q + q k_1))
that beats with the forward one, and a region that starts inside the crystal sends its backward harmonic to the front
face, which reflects it into a forward free wave (a shift of the fringes by a fraction of a node).  A switched-on pump
reaches this steady state at a probe only after the backward emission of the whole region has crossed it (a forward and
a backward transit).  :func:`lockin` gives the complex amplitude of a steady-state component.

**Cases** (the validation record and the SM run them): :func:`slab_vs_fresnel` (a pulse through a slab against the
closed-form slab, with the grid's phase error and the energy balance), :func:`harmonic_vs_closed_form` (the steady-state
harmonic at many depths against the grid's exact solution and the phase-matching law) and :func:`film_limit` (the thick
solver against maxwell_film.propagate_film for a film of one node).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from .maxwell_film import C_AU, LorentzMedium, SBEMedium, propagate_film, slab_transmission
from .sellmeier import (
    BOHR_PER_MICRON,
    LINBO3_E_ZELMON,
    LorentzPoles,
    Sellmeier,
    omega_from_wavelength,
    wavelength_from_omega,
)

__all__ = ["LorentzPoleMedium", "CompositeMedium", "BatchedSBEMedium", "cpml_coefficients", "propagate_thick",
           "pml_reflection", "discrete_epsilon", "grid_wavenumber", "harmonic_steady_state", "phase_matching_law", "lockin",
           "slab_vs_fresnel", "harmonic_vs_closed_form", "film_limit"]

_FOUR_PI = 4 * np.pi


# ------------------------------------------------------------------------------------------------------------ media
class LorentzPoleMedium:
    """Lorentz poles at every node of the crystal (module docstring), from a :class:`~.sellmeier.LorentzPoles`, a
    :class:`~.sellmeier.Sellmeier` (its exact poles) or ``(eps_inf, omega0, strength, gamma)``.  ``eps_inf`` is
    read by :func:`propagate_thick` (the instantaneous background)."""

    def __init__(self, poles: Union[LorentzPoles, Sellmeier, tuple[Any, ...]]):
        if isinstance(poles, Sellmeier):
            poles = poles.poles()
        elif not isinstance(poles, LorentzPoles):
            poles = LorentzPoles(*poles)
        self.poles = poles
        self.eps_inf = float(poles.eps_inf)
        self.w0 = np.asarray(poles.omega0, float)[:, None]
        self.g = np.asarray(poles.gamma, float)[:, None]
        self.wp2 = (np.asarray(poles.strength, float) * np.asarray(poles.omega0, float) ** 2)[:, None]

    def start(self, n_nodes: int, dt: float) -> None:
        self.P = np.zeros((self.w0.shape[0], int(n_nodes)))
        self.Jp = np.zeros((self.w0.shape[0], int(n_nodes)))
        self.dt = dt = float(dt)
        den = 1 + 0.5 * self.g * dt
        self._ca = (1 - 0.5 * self.g * dt) / den                       # the film's update with its constants folded
        self._cw = dt * self.w0**2 / den
        self._ce = dt * self.wp2 / (4 * np.pi) / den

    def step(self, E: np.ndarray) -> np.ndarray:
        """Each pole's current at t + dt/2 from its current at t - dt/2, P and E at t (the update of
        ``maxwell_film.LorentzMedium``); then P at t + dt.  Returns the summed current."""
        self.Jp = self._ca * self.Jp + (self._ce * E - self._cw * self.P)
        self.P += self.dt * self.Jp
        return self.Jp[0] if self.Jp.shape[0] == 1 else self.Jp.sum(axis=0)

    def epsilon(self, omega: Any) -> np.ndarray:
        """The continuum dielectric function of the poles."""
        return self.poles.epsilon(omega)

    def epsilon_discrete(self, omega: Any, dt: float) -> np.ndarray:
        """The dielectric function of the update on a time step ``dt`` (:func:`discrete_epsilon`)."""
        return discrete_epsilon(self.poles, omega, dt)


class CompositeMedium:
    """Several media at the same nodes: their currents add, and so do their backgrounds (eps_inf - 1)."""

    def __init__(self, *media: Any):
        self.media = [m for m in media if m is not None]
        self.eps_inf = 1.0 + sum(float(getattr(m, "eps_inf", 1.0)) - 1.0 for m in self.media)

    def start(self, n_nodes: int, dt: float) -> None:
        for m in self.media:
            m.start(n_nodes, dt)

    def step(self, E: np.ndarray) -> np.ndarray:
        J = self.media[0].step(E)
        for m in self.media[1:]:
            J = J + m.step(E)
        return np.asarray(J, float)


def _dag(X: np.ndarray) -> np.ndarray:
    return np.conj(np.swapaxes(X, -1, -2))


class BatchedSBEMedium(SBEMedium):
    """``maxwell_film.SBEMedium`` with all nodes advanced as one batch of (node, k) points (module docstring).  The
    constructor takes the film's arguments and ``chunk_points``, the largest batch (default 2e5 points)."""

    def __init__(self, model: Any, *, chunk_points: int = 200_000, **kw: Any):
        super().__init__(model, **kw)
        self.chunk_points = int(chunk_points)

    def _chunks(self, n_nodes: int) -> list[tuple[int, int]]:
        per = max(1, self.chunk_points // max(1, len(self.k)))
        return [(a, min(n_nodes, a + per)) for a in range(0, n_nodes, per)]

    def _current(self, rho: np.ndarray, A: np.ndarray) -> np.ndarray:
        m = self.model
        nn, K = rho.shape[0], rho.shape[1]
        out = np.empty(nn)
        for a, b in self._chunks(nn):
            ks = (self.k[None, :, :] + (A[a:b, None] * self.e[None, :])[:, None, :]).reshape(-1, m.dim)
            v = np.einsum("d,kdab->kab", self.e, m.grad_H(ks)).reshape(b - a, K, m.n_bands, m.n_bands)
            out[a:b] = -np.real(np.einsum("k,nkab,nkba->n", self.w, rho[a:b], v))
        return out

    def step(self, E: np.ndarray) -> np.ndarray:
        """rho and A of every node from t - dt/2 to t + dt/2 with the node's field E(t); returns J(t + dt/2)."""
        m = self.model
        nb = m.n_bands
        E = np.asarray(E, float)
        h = self.dt / self.n_sub
        A0 = self.A
        nn, K = self.rho.shape[0], self.rho.shape[1]
        off = ~np.eye(nb, dtype=bool)
        idx = np.arange(nb)
        for a, b in self._chunks(nn):
            r = self.rho[a:b].reshape(-1, nb, nb)
            for s in range(self.n_sub):
                Am = A0[a:b] - E[a:b] * h * (s + 0.5)
                ks = (self.k[None, :, :] + (Am[:, None] * self.e[None, :])[:, None, :]).reshape(-1, m.dim)
                Em, Vm = m.bands(ks)
                U = (Vm * np.exp(-1j * Em * h)[:, None, :]) @ _dag(Vm)
                r = U @ r @ _dag(U)
                if self.T2 is not None or self.T1 is not None:
                    rb = _dag(Vm) @ r @ Vm
                    if self.T2 is not None:
                        rb[:, off] *= np.exp(-h / float(self.T2))
                    if self.T1 is not None:
                        dg = np.einsum("kbb->kb", rb)
                        rb[:, idx, idx] = self.occ + (dg - self.occ) * np.exp(-h / float(self.T1))
                    r = Vm @ rb @ _dag(Vm)
            self.rho[a:b] = r.reshape(b - a, K, nb, nb)
        self.A = A0 - E * self.dt
        return self.n_cell * self._current(self.rho, self.A)


# ------------------------------------------------------------------------------------------------------------- PML
def cpml_coefficients(depth: np.ndarray, thickness: float, dt: float, *, order: float = 3.0, reflection: float = 1e-8,
                      kappa_max: float = 1.0, alpha_max: float = 0.0) -> dict[str, np.ndarray]:
    """The recursive-convolution coefficients of the CPML (module docstring) at ``depth`` (bohr, from the inner face
    of a layer of ``thickness``): ``b``, ``a``, ``inv_kappa`` and ``sigma`` (1/a.u. of time), with sigma_max from the
    continuous layer's normal-incidence ``reflection``; ``alpha_max`` is reached at the inner face and falls linearly
    to zero at the wall."""
    d = np.clip(np.asarray(depth, float) / float(thickness), 0.0, 1.0)
    smax = -(order + 1) * C_AU * math.log(float(reflection)) / (2 * float(thickness))
    sig = smax * d**order
    kap = 1.0 + (float(kappa_max) - 1.0) * d**order
    alp = float(alpha_max) * (1.0 - d)
    b = np.exp(-(sig / kap + alp) * float(dt))
    den = sig * kap + kap**2 * alp
    a = np.where(sig > 0, sig * (b - 1.0) / np.where(den > 0, den, 1.0), 0.0)
    return {"b": b, "a": a, "inv_kappa": 1.0 / kap, "sigma": sig, "sigma_max": np.asarray(smax)}


def _sample(f: Callable[..., Any], t: np.ndarray) -> np.ndarray:
    """f on the array ``t`` (vectorized when f accepts arrays, else point by point)."""
    try:
        v = np.asarray(f(t), float)
        if v.shape == t.shape:
            return v
    except (TypeError, ValueError):
        pass
    return np.array([float(f(x)) for x in t])


def _profile(chi: Union[float, Callable[..., Any], None], z: np.ndarray) -> Optional[np.ndarray]:
    """4 pi chi at the depths ``z`` (None where chi is zero everywhere)."""
    if chi is None:
        return None
    v = np.broadcast_to(np.asarray(chi(z) if callable(chi) else chi, float), z.shape)
    return None if not np.any(v) else _FOUR_PI * np.array(v, float)


# ---------------------------------------------------------------------------------------------------------- driver
def propagate_thick(medium: Any, incident: Callable[..., Any], t_end: float, *, thickness: float, dz: float,
                    eps_inf: Optional[float] = None, chi2: Union[float, Callable[..., Any], None] = 0.0,
                    chi3: Union[float, Callable[..., Any], None] = 0.0, margin: int = 20, courant: float = 0.5, boundary: str = "pml",
                    pml_cells: int = 20, pml_order: float = 3.0, pml_reflection: float = 1e-8, pml_kappa: float = 1.0,
                    pml_alpha: float = 0.0, back: str = "vacuum", probes: Optional[Union[Sequence[float], np.ndarray]] = None,
                    record_layers: bool = False, newton_tol: float = 1e-14, newton_max: int = 50) -> dict[str, Any]:
    """The incident pulse ``incident(t)`` (the field at the front face in vacuum, travelling +z) through a crystal of
    ``thickness`` (bohr) on a grid of spacing ``dz`` with c dt = ``courant`` dz, until ``t_end`` (a.u.).

    ``medium``: any object with ``start(n_nodes, dt)`` and ``step(E) -> J`` (:class:`LorentzPoleMedium`,
    :class:`BatchedSBEMedium`, :class:`CompositeMedium`, the media of ``maxwell_film``) or None (vacuum apart from the
    instantaneous terms).  ``eps_inf``: the instantaneous background (default the medium's ``eps_inf``, else 1).
    ``chi2``, ``chi3``: P_NL = chi2 E^2 + chi3 E^3 (Gaussian a.u.), numbers or functions of the depth z (bohr from the
    front face; node j of the crystal lies at z = (j + 1/2) dz).  ``boundary``: ``"pml"`` (``pml_cells`` cells of the
    CPML at both ends, grading ``pml_order``, design reflection ``pml_reflection``, ``pml_kappa``, ``pml_alpha``) or
    ``"mur"`` (first-order Mur, the film's ends).  ``back``: ``"vacuum"`` (a slab) or ``"medium"`` (the crystal
    continues through the right layer; the transmitted field is then recorded inside it).  ``probes``: depths (bohr)
    where E is recorded at every step.

    Returns t, the incident, transmitted and reflected fields (referred to the front face as in ``propagate_film``; with
    ``back="medium"`` the transmitted field is the raw record at its depth), ``probe_fields`` (steps x probes) with
    ``probe_nodes`` and ``probe_depths``, the total current of the crystal's nodes (``record_layers``), the fluences and
    the work on the medium (module docstring), the grid and the number of Newton iterations used."""
    dz = float(dz)
    S = float(courant)
    dt = S * dz / C_AU
    if boundary not in ("pml", "mur"):
        raise ValueError("boundary must be 'pml' or 'mur'")
    if back not in ("vacuum", "medium"):
        raise ValueError("back must be 'vacuum' or 'medium'")
    if boundary == "mur" and back == "medium":
        raise ValueError("the Mur ends are those of vacuum: a crystal that runs into the boundary needs boundary='pml'")
    if boundary == "pml" and int(pml_cells) < 2:
        raise ValueError("a perfectly matched layer needs at least two cells")
    n_film = max(int(round(float(thickness) / dz)), 1)
    n_pml = int(pml_cells) if boundary == "pml" else 0
    M = int(margin)
    i_ref = n_pml + 2
    i_src = i_ref + M
    i_f0 = i_src + M
    i_f1 = i_f0 + n_film                                             # crystal nodes i_f0 .. i_f1 - 1
    i_tr = i_f1 + M
    N = i_tr + M + 2 + n_pml
    m0, m1 = i_f0, (i_f1 if back == "vacuum" else N - 1)              # nodes that carry the medium
    n_med = m1 - m0
    z_med = (np.arange(n_med) + 0.5) * dz
    E = np.zeros(N)
    B = np.zeros(N - 1)                                              # B[i] at node i + 1/2
    n_t = int(np.ceil(float(t_end) / dt)) + 1
    t = np.arange(n_t) * dt
    inc_front = _sample(incident, t)
    inc_B = _sample(incident, t - (i_src - i_f0) * dz / C_AU)          # e_inc(i_src, t_n)
    inc_E = _sample(incident, (t + 0.5 * dt) - (i_src - 0.5 - i_f0) * dz / C_AU)
    if medium is not None:
        medium.start(n_med, dt)
    e_inf = float(getattr(medium, "eps_inf", 1.0)) if eps_inf is None else float(eps_inf)
    c2, c3 = _profile(chi2, z_med), _profile(chi3, z_med)
    general = (e_inf != 1.0) or c2 is not None or c3 is not None
    zero = np.zeros(n_med)
    c2v = zero if c2 is None else c2
    c3v = zero if c3 is None else c3
    c2x2, c3x3 = 2.0 * c2v, 3.0 * c3v
    nl = c2 is not None or c3 is not None
    Dm = np.zeros(n_med)                                             # D at the medium nodes (general path)
    mur = (S - 1.0) / (S + 1.0)
    sigma_max = None
    if n_pml:
        # the left layer: B[0 : n_pml] and E[1 : n_pml]; the right one: B[iR : N - 1] and E[iR + 1 : N - 1], iR = N - 1 - n_pml
        iR = N - 1 - n_pml
        kw = dict(order=pml_order, reflection=pml_reflection, kappa_max=pml_kappa, alpha_max=pml_alpha)
        D_pml = n_pml * dz
        cBL = cpml_coefficients((n_pml - np.arange(0, n_pml) - 0.5) * dz, D_pml, dt, **kw)
        cBR = cpml_coefficients((np.arange(iR, N - 1) + 0.5 - iR) * dz, D_pml, dt, **kw)
        cEL = cpml_coefficients((n_pml - np.arange(1, n_pml)) * dz, D_pml, dt, **kw)
        cER = cpml_coefficients((np.arange(iR + 1, N - 1) - iR) * dz, D_pml, dt, **kw)
        bBL, aBL, kBL, bBR, aBR, kBR = cBL["b"], cBL["a"], cBL["inv_kappa"] - 1, cBR["b"], cBR["a"], cBR["inv_kappa"] - 1
        bEL, aEL, kEL, bER, aER, kER = cEL["b"], cEL["a"], cEL["inv_kappa"] - 1, cER["b"], cER["a"], cER["inv_kappa"] - 1
        psBL, psBR, psEL, psER = np.zeros(n_pml), np.zeros(n_pml), np.zeros(n_pml - 1), np.zeros(n_pml - 1)
        kap = float(pml_kappa) != 1.0
        sigma_max = float(cBL["sigma_max"])
    p_nodes = None if probes is None else np.floor(np.asarray(probes, float) / dz).astype(int)
    if p_nodes is not None and (np.any(p_nodes + i_f0 < 1) or np.any(p_nodes + i_f0 > N - 2)):
        raise ValueError("a probe lies outside the grid")
    rec_t, rec_r = np.zeros(n_t), np.zeros(n_t)
    rec_p = None if p_nodes is None else np.zeros((n_t, p_nodes.size))
    p_idx = None if p_nodes is None else p_nodes + i_f0
    work = 0.0
    flux_t = 0.0
    n_w = n_med if back == "vacuum" else max(0, min(n_med, i_tr - m0))  # nodes behind the transmitted recorder do not count
    layers: Optional[list[np.ndarray]] = [] if record_layers else None
    J = np.zeros(n_med)
    newton_it = 0
    four_pi_dt = 4 * np.pi * dt
    for n in range(n_t):
        rec_t[n] = E[i_tr]
        rec_r[n] = E[i_ref]
        if rec_p is not None:
            rec_p[n] = E[p_idx]
        Ef = E[m0:m1].copy()
        J_lin = medium.step(Ef) if medium is not None else None
        if not general:
            J_new = J_lin if J_lin is not None else zero
            if n_w == n_med:
                work += float(np.sum(0.5 * (J + J_new) * Ef)) * dz * dt
            else:
                work += float(np.sum(0.5 * (J[:n_w] + J_new[:n_w]) * Ef[:n_w])) * dz * dt
            J = J_new
            if layers is not None:
                layers.append(J.copy())
        if not n_pml:
            B -= S * (E[1:] - E[:-1])                                 # B to t + dt/2
        else:                                                         # CPML: psi = b psi + a dE, B -= S (dE / kappa + psi)
            dE = E[1:] - E[:-1]
            B -= S * dE
            psBL = bBL * psBL + aBL * dE[:n_pml]
            psBR = bBR * psBR + aBR * dE[iR:]
            if kap:
                B[:n_pml] -= S * (psBL + kBL * dE[:n_pml])
                B[iR:] -= S * (psBR + kBR * dE[iR:])
            else:
                B[:n_pml] -= S * psBL
                B[iR:] -= S * psBR
        B[i_src - 1] += S * inc_B[n]                                  # TF/SF: B at i_src - 1/2 sees the scattered field
        E0_old, E1_old, EN_old, EM_old = E[0], E[1], E[-1], E[-2]
        if not n_pml:
            E[1:-1] -= S * (B[1:] - B[:-1])                           # E to t + dt
        else:
            dB = B[1:] - B[:-1]                                       # dB[i - 1] is the curl at E node i
            E[1:-1] -= S * dB
            psEL = bEL * psEL + aEL * dB[:n_pml - 1]
            psER = bER * psER + aER * dB[iR:]
            if kap:
                E[1:n_pml] -= S * (psEL + kEL * dB[:n_pml - 1])
                E[iR + 1:-1] -= S * (psER + kER * dB[iR:])
            else:
                E[1:n_pml] -= S * psEL
                E[iR + 1:-1] -= S * psER
        E[i_src] += S * inc_E[n]                                      # the incident B (= E for +z) at i_src - 1/2
        if not general:
            if J_lin is not None:
                E[m0:m1] -= 4 * np.pi * dt * J_lin
        else:                                     # D^{n+1} = D^n - S dB - 4 pi dt J; E^{n+1} from D = eps_inf E + 4 pi P_NL(E)
            Ev = E[m0:m1]                                             # (a view) the vacuum update E^n - S dB
            Dm += Ev - Ef
            if J_lin is not None:
                Dm -= four_pi_dt * J_lin
            if not nl:
                x = Dm / e_inf
            else:                     # Newton from E^n; after a correction dx the error is ~ (D'' / 2 D') dx^2 (quadratic)
                x = Ef
                tol = math.sqrt(newton_tol) * (float(np.max(np.abs(Dm))) / e_inf + 1e-300)
                for it in range(int(newton_max)):
                    if c3 is None:
                        f, fp = (e_inf + c2v * x) * x - Dm, e_inf + c2x2 * x
                    elif c2 is None:
                        x2 = x * x
                        f, fp = (e_inf + c3v * x2) * x - Dm, e_inf + c3x3 * x2
                    else:
                        f, fp = (e_inf + (c2v + c3v * x) * x) * x - Dm, e_inf + (c2x2 + c3x3 * x) * x
                    dx = f / fp
                    x = x - dx
                    if float(np.max(np.abs(dx))) <= tol:
                        break
                else:
                    raise FloatingPointError(f"Newton's method did not converge in {newton_max} iterations")
                newton_it = max(newton_it, it + 1)
                if np.any(fp <= 0):
                    raise FloatingPointError("dD/dE <= 0: the field is beyond the range of the instantaneous model")
            J_new = (Ev - x) / four_pi_dt                             # the total current: E^{n+1} = E^n - S dB - 4 pi dt J
            E[m0:m1] = x
            work += float(np.dot(J[:n_w] + J_new[:n_w], Ef[:n_w])) * (0.5 * dz * dt)
            J = J_new
            if layers is not None:
                layers.append(J.copy())
        if not n_pml:
            E[0] = E1_old + mur * (E[1] - E0_old)                     # first-order Mur (exact at S = 1)
            E[-1] = EM_old + mur * (E[-2] - EN_old)
        else:                                                         # PEC walls behind the layers
            E[0] = 0.0
            E[-1] = 0.0
        if back == "medium":
            flux_t += 0.25 * (B[i_tr - 1] + B[i_tr]) * (rec_t[n] + E[i_tr])
    flu = C_AU / (4 * np.pi) * dt
    shift_r = (i_f0 - i_ref) * dz / C_AU
    R = np.interp(t, t - shift_r, rec_r, left=0.0, right=0.0)
    if back == "vacuum":
        shift_t = (i_tr - i_f0) * dz / C_AU
        T = np.interp(t, t - shift_t, rec_t, left=0.0, right=0.0)
        f_t = flu * float(np.sum(rec_t**2))
    else:
        T = rec_t.copy()
        f_t = flu * float(flux_t)
    out = {"t": t, "incident": inc_front, "transmitted": T, "reflected": R, "dz": dz, "dt": dt, "courant": S,
           "n_film_nodes": n_film, "n_medium_nodes": n_med, "eps_inf": e_inf, "newton_iterations": newton_it,
           "grid": {"N": N, "i_ref": i_ref, "i_src": i_src, "i_f0": i_f0, "i_f1": i_f1, "i_tr": i_tr, "n_pml": n_pml,
                    "boundary": boundary, "back": back, "sigma_max": sigma_max},
           "fluence": {"incident": flu * float(np.sum(inc_front**2)), "transmitted": f_t,
                       "reflected": flu * float(np.sum(rec_r**2)), "work_on_medium": work}}
    if rec_p is not None and p_nodes is not None:
        out["probe_fields"] = rec_p
        out["probe_nodes"] = p_nodes
        out["probe_depths"] = (p_nodes + 0.5) * dz
    if layers is not None:
        out["layer_current"] = np.array(layers)
    return out


def pml_reflection(incident: Callable[..., Any], t_end: float, *, dz: float, courant: float = 0.5, margin: int = 20,
                   reference_extension: Optional[int] = None, **pml: Any) -> dict[str, Any]:
    """The field the right-hand layer reflects of the pulse ``incident`` in vacuum: the reflected record of a run with
    the layer (keyword arguments ``pml_cells``, ``pml_order``, ... of :func:`propagate_thick`) minus that of a run whose
    right end lies ``reference_extension`` nodes further (default: beyond the reach of any reflection before
    ``t_end``), on the same left part of the grid.  Returns the largest reflected field relative to the incident peak,
    the reflected over the incident fluence, the reflected field (the difference of the two records) and the times."""
    dz = float(dz)
    run = propagate_thick(None, incident, t_end, thickness=dz, dz=dz, margin=margin, courant=courant, **pml)
    ext = int(reference_extension) if reference_extension is not None else int(np.ceil(C_AU * float(t_end) / (2 * dz))) + 10
    ref = propagate_thick(None, incident, t_end, thickness=dz * (1 + ext), dz=dz, margin=margin, courant=courant, **pml)
    r = run["reflected"] - ref["reflected"]
    peak = float(np.max(np.abs(run["incident"])))
    return {"max_relative": float(np.max(np.abs(r))) / peak, "fluence_ratio": float(np.sum(r**2) / np.sum(run["incident"] ** 2)),
            "reflected": r, "t": run["t"], "sigma_max": run["grid"]["sigma_max"]}


# ------------------------------------------------------------------------------------------------------ closed forms
def discrete_epsilon(poles: LorentzPoles, omega: Any, dt: float) -> np.ndarray:
    """The dielectric function of the leapfrog pole update on the time step ``dt``: eps_inf + sum_j Delta_j w_j^2 /
    (w_j^2 - Omega^2 - i gamma_j sin(omega dt) / dt), Omega = (2 / dt) sin(omega dt / 2)."""
    w = np.asarray(omega, float)[..., None]
    w0, s, g = (np.asarray(x) for x in (poles.omega0, poles.strength, poles.gamma))
    Om2 = (2.0 / dt * np.sin(0.5 * w * dt)) ** 2
    return poles.eps_inf + np.sum(s * w0**2 / (w0**2 - Om2 - 1j * g * np.sin(w * dt) / dt), axis=-1)


def grid_wavenumber(eps: Any, omega: Any, dz: float, dt: float) -> np.ndarray:
    """The wavenumber of the Yee grid's plane wave at ``omega`` in a medium of (discrete) dielectric function ``eps``:
    sin(k dz / 2) = sqrt(eps) sin(omega dt / 2) / S with S = c dt / dz (complex for an absorbing medium)."""
    S = C_AU * float(dt) / float(dz)
    n = np.sqrt(np.asarray(eps, complex))
    n = np.where(n.imag < 0, -n, n)
    k = 2.0 / float(dz) * np.arcsin(n * np.sin(0.5 * np.asarray(omega, float) * float(dt)) / S)
    return k if np.any(np.abs(np.imag(k)) > 0) else np.real(k)


def harmonic_steady_state(order: int, k_pump: complex, k_harmonic: complex, profile: Any, nodes: Any, dz: float, *,
                          k_front: Optional[complex] = None) -> np.ndarray:
    """The undepleted steady-state field of harmonic ``order`` (up to a constant factor) at the medium nodes ``nodes``
    of a uniform medium of the grid carrying the nonlinear coefficient ``profile`` (one value per node, from node 0),
    pumped by the forward plane wave of grid wavenumber ``k_pump``: sum_j G(n, j) profile_j exp(i q k_1 j dz) with the
    harmonic's discrete Green function G(n, j) = [exp(i k |n - j| dz) + r exp(i k (n + j) dz)] / (2 i sin(k dz)),
    k = ``k_harmonic`` (module docstring).  With ``k_front`` (the harmonic's grid wavenumber in the medium before node 0,
    e.g. ``grid_wavenumber(1.0, ...)`` for vacuum) the front face reflects the backward harmonic with the grid's exact
    coefficient r = (e^{i k dz} - e^{i k_f dz}) / (e^{i k_f dz} - e^{-i k dz}) (both recursions matched at nodes -1 and
    0; (n - 1) / (n + 1) in the continuum); without it r = 0 (a medium without a front face).  The sum is exact for
    the Yee grid: forward and backward emission and the free waves of the region's edges included."""
    c = np.asarray(profile, float)
    j = np.arange(c.size)
    n = np.asarray(nodes, float)
    K, k = complex(order) * complex(k_pump), complex(k_harmonic)
    G = np.exp(1j * k * np.abs(n[:, None] - j[None, :]) * dz)
    if k_front is not None:
        ek, ef = np.exp(1j * k * dz), np.exp(1j * complex(k_front) * dz)
        G = G + (ek - ef) / (ef - 1.0 / ek) * np.exp(1j * k * (n[:, None] + j[None, :]) * dz)
    return np.asarray(np.asarray(G @ (c * np.exp(1j * K * j * dz))) / (2j * np.sin(k * dz)))


def phase_matching_law(L: Any, dk: float) -> np.ndarray:
    """L^2 sinc^2(dk L / 2) = sin^2(dk L / 2) / (dk / 2)^2: the plane-wave, undepleted harmonic intensity after a length
    L of a medium with phase mismatch dk (up to a constant factor)."""
    L = np.asarray(L, float)
    x = 0.5 * float(dk) * L
    return np.asarray(L**2 * np.sinc(x / np.pi) ** 2)


def lockin(t: Any, signal: Any, omega: float, t0: float, t1: float, *, order: int = 2) -> np.ndarray:
    """The complex amplitude a of the component Re[a e^{-i omega t}] of ``signal`` (one column per channel) over
    [t0, t1] with the window w = sin^{2 order}(pi (t - t0) / (t1 - t0)): a = 2 sum w x e^{i omega t} / sum w.  The
    window is a sum of 2 order + 1 shifted rectangular ones, so for a window of M >= order periods of the fundamental the
    other harmonics of a periodic signal do not leak in; components at other frequencies leak with sidelobes that fall as
    the frequency offset to the power -(2 order + 1) (order 1 is the Hann window)."""
    t = np.asarray(t, float)
    x = np.asarray(signal, float)
    sel = (t >= t0) & (t <= t1)
    w = np.sin(np.pi * (t[sel] - t0) / (t1 - t0)) ** (2 * int(order))
    ph = w * np.exp(1j * omega * t[sel])
    return np.asarray(2.0 * np.tensordot(ph, x[sel], axes=(0, 0)) / np.sum(w))


# ------------------------------------------------------------------------------------------------------------ cases
def slab_vs_fresnel(medium: Union[LorentzPoles, Sellmeier], wavelength_um: float, thickness_um: float, dz: float, *,
                    E0: float = 0.01, tau: float = 300.0, t0: float = 1300.0, t_end: float = 4200.0, chi2: float = 0.0,
                    chi3: float = 0.0) -> dict[str, Any]:
    """The pulse E0 exp(-((t - t0) / tau)^2) sin(omega (t - t0)) at ``wavelength_um`` through a slab of ``medium`` of
    ``thickness_um`` on a grid of spacing ``dz`` (bohr), with the instantaneous ``chi2`` and ``chi3``.  Returns, for the
    frequencies where the incident spectrum exceeds 1e-2 of its peak (``band_um``, ``n_freq``), the largest |t_grid -
    t_slab| (``error``; t_slab the closed-form slab of maxwell_film.slab_transmission with the continuum dielectric
    function, meaningful without chi2 and chi3) and the grid's phase error max |k_grid - k| d across the slab
    (``phase_error``, the leading error); the energy balance |incident - transmitted - reflected - work| / incident, the
    transmitted and reflected fractions, the work left in the medium, the shares of the transmitted energy at 1.5-2.5 and
    2.5-3.5 omega, and the Newton iterations used."""
    poles = medium.poles() if isinstance(medium, Sellmeier) else medium
    w0 = float(omega_from_wavelength(wavelength_um))

    def pulse(t: Any) -> np.ndarray:
        t = np.asarray(t, float)
        return np.asarray(E0 * np.exp(-((t - t0) / tau) ** 2) * np.sin(w0 * (t - t0)))
    r = propagate_thick(LorentzPoleMedium(poles), pulse, t_end, thickness=thickness_um * BOHR_PER_MICRON, dz=dz, chi2=chi2, chi3=chi3)
    f = np.fft.rfftfreq(len(r["t"]), r["dt"]) * 2 * np.pi
    inc = np.fft.rfft(r["incident"])
    tr = np.fft.rfft(r["transmitted"])
    band = np.abs(inc) > 1e-2 * np.abs(inc).max()
    d = r["n_film_nodes"] * dz
    t_slab = np.conj(slab_transmission(poles.epsilon(f[band]), f[band], d))          # numpy's FFT is e^{+i omega t}
    kg = grid_wavenumber(discrete_epsilon(poles, f[band], r["dt"]), f[band], dz, r["dt"])
    fl = r["fluence"]
    power = np.abs(tr) ** 2
    return {"error": float(np.max(np.abs(tr[band] / inc[band] - t_slab))),
            "phase_error": float(np.max(np.abs(kg - f[band] / C_AU * np.sqrt(poles.epsilon(f[band]).real))) * d),
            "band_um": (float(wavelength_from_omega(f[band].max())), float(wavelength_from_omega(f[band].min()))),
            "n_freq": int(band.sum()), "thickness_bohr": float(d), "dz": float(dz), "steps": int(len(r["t"])),
            "balance": abs(fl["incident"] - fl["transmitted"] - fl["reflected"] - fl["work_on_medium"]) / fl["incident"],
            "transmitted": fl["transmitted"] / fl["incident"], "reflected": fl["reflected"] / fl["incident"],
            "work": fl["work_on_medium"] / fl["incident"],
            "share_2w": float(np.sum(power[(f > 1.5 * w0) & (f < 2.5 * w0)])) / float(np.sum(power)),
            "share_3w": float(np.sum(power[(f > 2.5 * w0) & (f < 3.5 * w0)])) / float(np.sum(power)),
            "newton_iterations": int(r["newton_iterations"])}


def harmonic_vs_closed_form(order: int, wavelength_um: float, chi: float, E0: float, *,
                            medium: Union[LorentzPoles, Sellmeier] = LINBO3_E_ZELMON, ppw: float = 18.0, span: float = 3.3,
                            n_probes: int = 41, taper_wavelengths: float = 4.0, switch_periods: float = 1.5,
                            window_periods: int = 8) -> dict[str, Any]:
    """Harmonic ``order`` (2: chi2 = ``chi``; 3: chi3 = ``chi``) of a plane wave of amplitude ``E0`` at ``wavelength_um`` in a
    semi-infinite crystal of ``medium`` (back="medium"), the nonlinear region running from the front face over ``span``
    coherence lengths of the grid and ending in a cos^2 taper of ``taper_wavelengths`` harmonic wavelengths.  The grid has
    ``ppw`` points per harmonic wavelength in the crystal; the pump is switched on by an erf of width ``switch_periods``
    periods (its spectrum at the harmonic and at the poles is negligible); the steady state is read by :func:`lockin`
    over ``window_periods`` periods after a forward and a backward transit of the region, at ``n_probes`` depths from the
    face to the end of the region.

    Returns ``exact``, the largest deviation of the complex amplitudes from the grid's exact undepleted solution
    (:func:`harmonic_steady_state` with the vacuum face), after the best complex constant, relative to the largest
    amplitude; ``law`` and ``law_medium``, the largest deviations of the intensities from L^2 sinc^2(Delta k L / 2) with
    the grid's and with the medium's Delta k, after the best constant, relative to the largest intensity (L = (n + 1/2)
    dz); ``harmonic_over_pump``; the phase mismatches and coherence lengths of the grid and the medium; and the curves:
    the probe depths (um) and intensities, the closed form at the probes, and the closed form and both laws at every node
    of the region, all normalized to the largest probe intensity."""
    from scipy.special import erf
    poles = medium.poles() if isinstance(medium, Sellmeier) else medium
    q = int(order)
    if q not in (2, 3):
        raise ValueError("order 2 (chi2) or 3 (chi3)")
    w = float(omega_from_wavelength(wavelength_um))
    T = 2 * np.pi / w
    lam_q = 2 * np.pi * C_AU / (q * w) / float(np.sqrt(poles.epsilon(q * w).real))
    dz = lam_q / float(ppw)
    dt = 0.5 * dz / C_AU

    def kg(W: float) -> Any:
        return grid_wavenumber(discrete_epsilon(poles, W, dt), W, dz, dt)
    k1, kq, k0 = kg(w), kg(q * w), grid_wavenumber(1.0, q * w, dz, dt)
    ngq = C_AU * (kg(q * w * (1 + 1e-7)) - kg(q * w * (1 - 1e-7))) / (2e-7 * q * w)
    dk = float(kq - q * k1)
    dk_medium = float(q * w / C_AU * (np.sqrt(poles.epsilon(q * w).real) - np.sqrt(poles.epsilon(w).real)))
    n_max = int(float(span) * np.pi / dk / dz)
    nodes = np.unique(np.linspace(0, n_max, int(n_probes)).astype(int))
    b, ell = (n_max + 1) * dz, float(taper_wavelengths) * lam_q

    def prof(z: Any) -> np.ndarray:
        z = np.asarray(z, float)
        return np.asarray(chi * np.where(z > b, np.cos(0.5 * np.pi * np.clip((z - b) / ell, 0, 1)) ** 2, 1.0))
    tau = float(switch_periods) * T

    def incident(t: Any) -> np.ndarray:
        t = np.asarray(t, float)
        return np.asarray(E0 * 0.5 * (1 + erf((t - 4 * tau) / tau)) * np.where(t > 0, np.sin(w * t), 0.0))
    t_w = 8 * tau + 2 * (b + ell) * 1.05 * ngq / C_AU
    t_end = t_w + int(window_periods) * T
    r = propagate_thick(LorentzPoleMedium(poles), incident, t_end, thickness=int((b + ell) / dz + 30) * dz, dz=dz,
                        back="medium", probes=(nodes + 0.5) * dz, chi2=prof if q == 2 else 0.0, chi3=prof if q == 3 else 0.0)
    a = lockin(r["t"], r["probe_fields"], q * w, t_w, t_end)
    profile = prof((np.arange(r["n_medium_nodes"]) + 0.5) * dz)
    F = harmonic_steady_state(q, complex(k1), complex(kq), profile, r["probe_nodes"], dz, k_front=complex(k0))
    c = np.vdot(F, a) / np.vdot(F, F)
    I = np.abs(a) ** 2
    L = (nodes + 0.5) * dz
    all_nodes = np.arange(n_max + 1)
    L_all = (all_nodes + 0.5) * dz
    F_all = harmonic_steady_state(q, complex(k1), complex(kq), profile, all_nodes, dz, k_front=complex(k0))
    out: dict[str, Any] = {"exact": float(np.max(np.abs(a - c * F)) / np.max(np.abs(a))),
                           "harmonic_over_pump": float(np.max(np.abs(a)) / E0)}
    curves = {}
    for name, dkk in (("law", dk), ("law_medium", dk_medium)):
        P = phase_matching_law(L, dkk)
        K = np.dot(I, P) / np.dot(P, P)
        out[name] = float(np.max(np.abs(I - K * P)) / I.max())
        curves[name] = K * phase_matching_law(L_all, dkk) / I.max()
    out.update({"dk_grid": dk, "dk_medium": dk_medium, "coherence_length_grid_um": float(np.pi / dk / BOHR_PER_MICRON),
                "coherence_length_medium_um": float(np.pi / dk_medium / BOHR_PER_MICRON), "dz": float(dz), "ppw": float(ppw),
                "n_max": int(n_max), "span": float(span), "steps": int(len(r["t"])), "newton_iterations": int(r["newton_iterations"]),
                "depth_um": L / BOHR_PER_MICRON, "intensity": I / I.max(), "closed_form": np.abs(c * F) ** 2 / I.max(),
                "depth_all_um": L_all / BOHR_PER_MICRON, "closed_form_all": np.abs(c * F_all) ** 2 / I.max(),
                "law_all": curves["law"], "law_medium_all": curves["law_medium"]})
    return out


def film_limit(*, dz: float = 40.0, t_end: float = 460.0, E0: float = 0.003, omega: float = 0.057, t0: float = 200.0,
               tau: float = 60.0, n_k: int = 8, T2: float = 200.0, cell_density: float = 1e-4) -> dict[str, Any]:
    """Cell maxwell-thick-film-limit: a film of one node (thickness ``dz``) driven by E0 exp(-((t - t0) / tau)^2)
    sin(omega (t - t0)), as maxwell_film's Lorentz medium (0.1, 0.01, 0.05) and as the SBE of the Rice-Mele chain
    (``n_k`` points, ``T2``, ``cell_density`` cells per bohr^3), through maxwell_film.propagate_film and through
    :func:`propagate_thick` with the film's grid and Mur ends (the SBE as :class:`BatchedSBEMedium`), then with the CPML
    ends. Returns the largest differences of the transmitted and reflected fields (``lorentz``, ``fields``; a.u.), of
    the layer currents relative to their largest value (``currents``), the film's Mur error (the vacuum runs,
    ``mur_error``), the difference of the SBE film's transmitted fields with CPML ends (``pml_difference``), the film's
    radiated field (``radiated``) and the thickness over the vacuum wavelength."""
    from .tight_binding import rice_mele

    def pulse(t: Any) -> np.ndarray:
        t = np.asarray(t, float)
        return np.asarray(E0 * np.exp(-((t - t0) / tau) ** 2) * np.sin(omega * (t - t0)))
    def sbe(batched: bool) -> Any:
        cls = BatchedSBEMedium if batched else SBEMedium
        return cls(rice_mele(), cell_density=cell_density, n_k=n_k, T2=T2)
    a = propagate_film(LorentzMedium(0.1, 0.01, 0.05), pulse, t_end, thickness=dz, dz=dz)
    b = propagate_thick(LorentzMedium(0.1, 0.01, 0.05), pulse, t_end, thickness=dz, dz=dz, boundary="mur")
    film = propagate_film(sbe(False), pulse, t_end, thickness=dz, dz=dz, record_layers=True)
    thick = propagate_thick(sbe(True), pulse, t_end, thickness=dz, dz=dz, boundary="mur", record_layers=True)
    vac_film = propagate_film(LorentzMedium(0.1, 0.01, 0.0), pulse, t_end, thickness=dz, dz=dz)
    vac_thick = propagate_thick(None, pulse, t_end, thickness=dz, dz=dz)
    pml = propagate_thick(sbe(True), pulse, t_end, thickness=dz, dz=dz)
    keys = ("transmitted", "reflected")
    return {"lorentz": max(float(np.max(np.abs(a[k] - b[k]))) for k in keys),
            "fields": max(float(np.max(np.abs(film[k] - thick[k]))) for k in keys),
            "currents": float(np.max(np.abs(film["layer_current"] - thick["layer_current"])) / np.max(np.abs(film["layer_current"]))),
            "mur_error": float(np.max(np.abs(vac_thick["transmitted"] - vac_film["transmitted"]))),
            "pml_difference": float(np.max(np.abs(pml["transmitted"] - film["transmitted"]))),
            "radiated": float(np.max(np.abs(film["transmitted"] - vac_film["transmitted"]))),
            "thickness_over_wavelength": float(dz * omega / (2 * np.pi * C_AU)), "incident": float(E0)}
