# SPDX-License-Identifier: MIT
"""Microscopic dephasing for the velocity-gauge semiconductor Bloch equations.

:func:`solids.sbe.sbe_velocity_gauge` relaxes the density matrix in the instantaneous band basis of H(k + A(t) e):
interband coherences decay with 1/T2 and populations relax with 1/T1 towards the occupations of the ``n_occupied``
lowest bands.  That operator is ill defined where bands are degenerate (the band basis inside a degenerate subspace is
arbitrary) and nearly discontinuous where they almost cross (the basis turns by a finite angle over a vanishing range of
k).  This module provides three remedies and a propagator with the outputs of ``sbe_velocity_gauge``.

**(a) Relaxation reduced inside near-degenerate subspaces** (:func:`intraband_weights`, :func:`relax_band_basis`).  In
the band basis of the step's Hamiltonian (energies E_m, sorted) every pair of bands gets an intraband weight g_mn in
[0, 1], and the step multiplies

    rho_mn  ->  delta_mn nbar_m + (rho_mn - delta_mn nbar_m) exp(-dt [(1 - g_mn)/T2 + g_mn/T1]),
    nbar_m = sum_n g_mn f_n / sum_n g_mn,

with f_n the equilibrium occupations (1 for the ``n_occupied`` lowest bands); 1/T = 0 for a time not given.

* ``"plain"``: g = delta_mn, the operator of ``sbe_velocity_gauge`` (reproduced bit for bit).
* ``"subspace"``: g_mn = 1 when m and n belong to one near-degenerate subspace, the maximal runs of sorted bands whose
  neighbouring gaps are below ``tolerance``, else 0.  Coherences inside a subspace count as intraband (relaxed with T1,
  not dephased); the operator then depends only on the subspace projectors P_I, rho -> sum_I P_I rho P_I +
  exp(-dt/T2) sum_{I != J} P_I rho P_J (for T1 = None), and is basis independent at exact degeneracies.
* ``"smooth"``: g_mn = exp(-((E_m - E_n)/w)^2), the soothed dephasing operator of Thuemmler, Lettau, Croy, Peschel and
  Graefe (Comput. Phys. Commun. 320, 109958 (2026), Eqs. 28-29; w_S = 25 meV, the default ``width``): the dephasing rate
  (1 - g_mn)/T2 vanishes for degenerate bands, and nbar is their Gaussian-averaged occupation.  The superoperator is
  exp(-L_H^2/w^2) with L_H = [H, .], an entire function of H: it is continuous, indeed analytic, through crossings.

Both reduced operators are diagonal in the band basis of the step's Hamiltonian, so they commute with its exact
unitary: the step (unitary, then relaxation over dt, both frozen at the mid-step Hamiltonian) stays the exponential
midpoint rule of ``sbe_velocity_gauge``, second order in dt.

**(b) Distance-dependent dephasing in the Wannier basis** (``dephasing="distance"``; :class:`WannierGrid`).  On the
Monkhorst-Pack grid of n_1 x ... x n_d points the orbital-basis density matrix is a lattice Fourier series,
rho_ab(k) = sum_R exp(i k . (R + tau_b - tau_a)) rho_ab(R), with R in the Born-von Karman supercell (minimum-image
convention for the separation r = R + tau_b - tau_a; images at equal distance are averaged).  The coherence between
orbital a in cell 0 and orbital b in cell R decays with a rate gamma(|r|) (an input function, 1/a.u. of time, of the
distance in bohr), applied by FFT over the grid:

* ``target="equilibrium"`` (Cardenas, Purschke, Brown, San-Jose, Silva and Jimenez-Galan, arXiv:2512.01712 (2025); journal version not verified): d rho_ab(R)/dt = -gamma(|r|) [rho - rho_eq]_ab(R);
* ``target="interband"`` (the orbital-basis form of Brown, Jimenez-Galan, Silva and Ivanov, Phys. Rev. Research 6,
  043005 (2024), Eq. 10, who damp the interband coherences of the bands' Wannier functions): only the interband part
  Q[rho] = rho - sum_I P_I rho P_I decays, d rho/dt = -Q M_gamma Q [rho], M_gamma the real-space multiplication.

In the velocity gauge the field-free ground state is rho_eq(k + A(t) e) (the length-gauge ground state at the kinetic
momentum), the target of the relaxation.  The real-space multiplication does not commute with the unitary, so the step
is the Strang splitting D(dt/2) U(dt) D(dt/2) (second order); the interband form is exponentiated by its Taylor series
(||dt Q M Q|| <= dt max gamma).  Closed form: with gamma constant, M_gamma = gamma 1, and the equilibrium form is the
band-basis operator with T1 = T2 = 1/gamma, the interband form the one with T2 = 1/gamma (round-off).

**(c) Phonon-jitter ensemble** (:func:`phonon_jitter_ensemble`).  Frozen optical-phonon displacements (Cardenas et
al., ibid.: per realization a static distortion; the currents averaged over realizations before the spectrum is formed)
in the k-space form of one coordinate u ~ N(0, 1) per shot: rigid band shifts delta_n = s_n u (``kind="bands"``,
:class:`BandShifted`: H' = sum_n (E_n + delta_n) P_n, whose velocity in the band basis is
(grad H)_mn (E'_m - E'_n)/(E_m - E_n) off the diagonal), on-site orbital shifts (``kind="onsite"``) or any
``perturb(model, u)``.  Shots are Gauss-Hermite nodes of u (exact for polynomials of degree 2 n - 1) or random draws.
Returned: the coherent average <j(t)> and its spectrum, and the incoherent average of the shots' spectra.  Closed form:
for an ensemble of two-level systems (a crystal of isolated dimers) the coherently averaged linear response is the
Gaussian (inhomogeneous) dephasing of the free-induction decay, chi(tau) -> chi(tau) exp(-sigma^2 tau^2 / 2).

:func:`high_order_floor` measures the spectral floor far above the cutoff (mean of |omega j(omega)|^2 over an order
window relative to the spectrum's maximum): the plain operator at a narrowly avoided crossing turns the coherent passage
into kinks of the density matrix (one-step jumps when the passage is faster than a step), which raise a flat floor; the
reduced operators leave the passage coherent.

Atomic units throughout; electron charge -1, A(t) = -int E dt, as in ``solids.sbe``.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from .tight_binding import TightBinding, monkhorst_pack

__all__ = ["DEPHASING_KINDS", "THUEMMLER_WIDTH", "band_clusters", "intraband_weights", "averaged_occupations",
           "relax_band_basis", "WannierGrid", "sbe_velocity_gauge_dephasing", "BandShifted", "phonon_jitter_ensemble",
           "high_order_floor"]

DEPHASING_KINDS = ("plain", "subspace", "smooth", "distance")
#: w_S = 25 meV of Thuemmler et al. (Comput. Phys. Commun. 320, 109958 (2026)), in hartree
THUEMMLER_WIDTH = 0.025 / 27.211386245988


def _dag(X: np.ndarray) -> np.ndarray:
    return np.conj(np.swapaxes(X, -1, -2))


# --------------------------------------------------------------------------------------------- (a) band-basis operators
def band_clusters(E: np.ndarray, tolerance: float) -> np.ndarray:
    """Labels (n_k, b) of the near-degenerate subspaces of sorted energies E (n_k, b): bands m and m + 1 share a label
    when E_{m+1} - E_m < ``tolerance`` (hartree), so a subspace is a maximal run of such bands."""
    E = np.atleast_2d(np.asarray(E, float))
    gaps = np.diff(E, axis=-1) >= float(tolerance)
    return np.concatenate([np.zeros(E.shape[:-1] + (1,), int), np.cumsum(gaps, axis=-1)], axis=-1)


def intraband_weights(E: np.ndarray, kind: str = "plain", *, tolerance: float = THUEMMLER_WIDTH,
                      width: float = THUEMMLER_WIDTH) -> np.ndarray:
    """The intraband weights g_mn (n_k, b, b) of the module docstring for band energies E (n_k, b), sorted:
    ``"plain"`` delta_mn, ``"subspace"`` 1 inside a near-degenerate subspace (``tolerance``), ``"smooth"``
    exp(-((E_m - E_n)/``width``)^2)."""
    E = np.atleast_2d(np.asarray(E, float))
    b = E.shape[-1]
    if kind == "plain":
        return np.broadcast_to(np.eye(b), E.shape + (b,)).copy()
    if kind == "subspace":
        lab = band_clusters(E, tolerance)
        return (lab[..., :, None] == lab[..., None, :]).astype(float)
    if kind == "smooth":
        if not width > 0:
            raise ValueError("the smooth operator needs a positive width (hartree)")
        return np.exp(-(((E[..., :, None] - E[..., None, :]) / float(width)) ** 2))
    raise ValueError(f"kind must be one of 'plain', 'subspace', 'smooth' (got {kind!r})")


def averaged_occupations(g: np.ndarray, occ: np.ndarray) -> np.ndarray:
    """nbar_m = sum_n g_mn f_n / sum_n g_mn (Thuemmler et al., Eq. 29 for the Gaussian weights; the subspace mean for
    the subspace weights; f itself for the plain operator)."""
    return np.einsum("...mn,n->...m", g, np.asarray(occ, float)) / np.sum(g, axis=-1)


def relax_band_basis(rb: np.ndarray, E: np.ndarray, dt: float, *, T2: Optional[float] = None, T1: Optional[float] = None,
                     occ: Optional[np.ndarray] = None, kind: str = "plain", tolerance: float = THUEMMLER_WIDTH,
                     width: float = THUEMMLER_WIDTH) -> np.ndarray:
    """One relaxation step of length ``dt`` (a.u.) of the band-basis density matrix ``rb`` (n_k, b, b) at energies
    ``E`` (n_k, b): the map of the module docstring, (a).  ``occ`` (b,) are the equilibrium occupations (needed with
    T1).  The plain kind repeats the arithmetic of ``sbe.sbe_velocity_gauge``; ``rb`` is modified in place and
    returned.  The times must satisfy T2 <= 2 T1, the condition for a positive density matrix
    (``sbe.check_relaxation_times``)."""
    from .sbe import check_relaxation_times
    check_relaxation_times(T2, T1)
    nb = rb.shape[-1]
    if T2 is None and T1 is None:
        return rb
    if T1 is not None and occ is None:
        raise ValueError("relaxation with T1 needs the equilibrium occupations")
    if kind == "plain":
        if T2 is not None:
            off = ~np.eye(nb, dtype=bool)
            rb[:, off] *= np.exp(-dt / float(T2))
        if T1 is not None:
            d = np.einsum("kbb->kb", rb)
            d_new = occ + (d - occ) * np.exp(-dt / float(T1))
            idx = np.arange(nb)
            rb[:, idx, idx] = d_new
        return rb
    g = intraband_weights(E, kind, tolerance=tolerance, width=width)
    rate = np.zeros(g.shape)
    if T2 is not None:
        rate += (1.0 - g) / float(T2)
    if T1 is not None:
        rate += g / float(T1)
    fac = np.exp(-float(dt) * rate)
    if T1 is None:
        rb *= fac
        return rb
    idx = np.arange(nb)
    nbar = averaged_occupations(g, np.asarray(occ, float))
    rb[:, idx, idx] -= nbar
    rb *= fac
    rb[:, idx, idx] += nbar
    return rb


# ------------------------------------------------------------------------------------- (b) the real-space (Wannier) grid
class WannierGrid:
    """The Monkhorst-Pack grid of a crystal with its Born-von Karman supercell: the k points (C order of the grid
    indices, as ``tight_binding.monkhorst_pack``), and for every supercell index m and orbital pair (a, b) the
    minimum-image separation r = R_m + tau_b - tau_a (bohr; ``vectors``, averaged over images at equal distance) and its
    length (``distance``).  :meth:`multiply` applies a real-space factor f_ab(m) to a k-space array,

        X_ab(k) -> sum_R exp(i k . r) f_ab(R) X_ab(R),   X_ab(R) = (1/N) sum_k' exp(-i k' . r) X_ab(k'),

    i.e. the convolution with the kernel sum_R f_ab(R) exp(i q . r), by one FFT pair."""

    def __init__(self, model: Any, n_k: Union[int, Sequence[int]]) -> None:
        d = int(model.dim)
        n = np.atleast_1d(np.asarray(n_k, int))
        n = np.full(d, int(n[0])) if n.size != d else n
        self.shape = tuple(int(x) for x in n)
        self.dim = d
        self.n_bands = int(model.n_bands)
        self.k, self.weights = monkhorst_pack(model, n)
        B = np.asarray(model.reciprocal(), float)                         # rows b_i
        lat = np.asarray(model.lattice, float)                             # rows a_i
        tau = np.asarray(model.positions, float)
        dtau = tau[None, :, :] - tau[:, None, :]                           # (b, b, d): tau_b - tau_a
        frac = np.stack(np.meshgrid(*[np.arange(m) / m for m in n], indexing="ij"), -1).reshape(-1, d)
        kappa = frac @ B                                                   # k - k_0 on the grid
        self.phase = np.exp(-1j * np.einsum("kd,abd->kab", kappa, dtau))   # exp(-i kappa . (tau_b - tau_a))
        idx = np.stack(np.meshgrid(*[np.arange(m) for m in n], indexing="ij"), -1).reshape(-1, d)       # m (FFT order)
        shifts = np.array(np.meshgrid(*[np.arange(-2, 2)] * d, indexing="ij")).reshape(d, -1).T            # images
        cand = (idx[:, None, :] + shifts[None, :, :] * n[None, None, :]) @ lat                             # (N, c, d)
        vec = cand[:, :, None, None, :] + dtau[None, None, :, :, :]                                         # (N, c, b, b, d)
        dist = np.linalg.norm(vec, axis=-1)
        dmin = dist.min(axis=1)
        tied = np.abs(dist - dmin[:, None]) <= 1e-9 * np.maximum(1.0, dmin[:, None])
        self.distance = dmin.reshape(self.shape + (self.n_bands, self.n_bands))
        self.vectors = (np.sum(vec * tied[..., None], axis=1) / np.sum(tied, axis=1)[..., None]).reshape(
            self.shape + (self.n_bands, self.n_bands, d))
        self.n_points = int(np.prod(n))

    def to_real(self, X: np.ndarray) -> np.ndarray:
        """The supercell coefficients (up to the fixed phase of the grid offset, which :meth:`from_real` removes)."""
        Y = (np.asarray(X) * self.phase).reshape(self.shape + X.shape[-2:])
        return np.fft.fftn(Y, axes=tuple(range(self.dim)))

    def from_real(self, F: np.ndarray) -> np.ndarray:
        Y = np.fft.ifftn(F, axes=tuple(range(self.dim))).reshape((self.n_points,) + F.shape[-2:])
        return Y * np.conj(self.phase)

    def multiply(self, X: np.ndarray, factor: np.ndarray) -> np.ndarray:
        """The k-space array (N, b, b) after the real-space multiplication by ``factor`` (grid shape + (b, b))."""
        return self.from_real(self.to_real(X) * factor)


# ------------------------------------------------------------------------------------------------------ the propagator
def _direction(model: Any, direction: Any) -> np.ndarray:
    e = np.zeros(model.dim) if direction is None else np.asarray(direction, float)
    if direction is None:
        e[0] = 1.0
    return e / np.linalg.norm(e)


def _interband_part(X: np.ndarray, V: np.ndarray, same: Optional[np.ndarray]) -> np.ndarray:
    """Q[X] = X - sum_I P_I X P_I in the band basis V (columns); ``same`` (n_k, b, b) marks pairs of one subspace
    (None: the plain band diagonal)."""
    Xb = _dag(V) @ X @ V
    if same is None:
        idx = np.arange(Xb.shape[-1])
        Xb[:, idx, idx] = 0.0
    else:
        Xb = np.where(same, 0.0, Xb)
    return V @ Xb @ _dag(V)


def sbe_velocity_gauge_dephasing(model: Any, field: Callable, t: np.ndarray, *, dephasing: str = "plain",
                                 T2: Optional[float] = None, T1: Optional[float] = None, tolerance: Optional[float] = None,
                                 width: float = THUEMMLER_WIDTH, rate: Optional[Callable] = None, target: str = "equilibrium",
                                 direction: Any = None, n_k: Any = 96, n_occupied: int = 1, k_points: Optional[np.ndarray] = None,
                                 k_weights: Optional[np.ndarray] = None, record_every: int = 1,
                                 projectors: Optional[dict] = None) -> dict:
    """The velocity-gauge SBE of :func:`solids.sbe.sbe_velocity_gauge` with the relaxation of the module docstring:
    ``dephasing`` = ``"plain"`` (bit for bit ``sbe_velocity_gauge``), ``"subspace"`` (``tolerance``, hartree, default 25
    meV), ``"smooth"`` (``width``, hartree, default 25 meV) or ``"distance"`` (``rate`` gamma(d) in 1/a.u. of time of
    the distance in bohr, ``target`` ``"equilibrium"`` or ``"interband"``, on the Monkhorst-Pack grid of ``n_k``; T2 and
    T1 then act in the band basis as well, plain or by subspaces of ``tolerance``, default 0). Returns the outputs of
    ``sbe_velocity_gauge`` (t, current along ``direction``, conduction population, trace, and ``current_vector`` /
    ``current_split`` where it gives them) and the settings."""
    if dephasing not in DEPHASING_KINDS:
        raise ValueError(f"dephasing must be one of {DEPHASING_KINDS} (got {dephasing!r})")
    e = _direction(model, direction)
    grid: Optional[WannierGrid] = None
    if dephasing == "distance":
        if rate is None:
            raise ValueError("distance-dependent dephasing needs rate(d)")
        if k_points is not None or k_weights is not None:
            raise ValueError("distance-dependent dephasing needs the full Monkhorst-Pack grid (n_k), not k_points/k_weights")
        if target not in ("equilibrium", "interband"):
            raise ValueError("target must be 'equilibrium' or 'interband'")
        grid = WannierGrid(model, n_k)
        k, w = grid.k, grid.weights
        gam = np.asarray(rate(grid.distance), float) * np.ones(grid.distance.shape)
        if not np.all(np.isfinite(gam)) or np.any(gam < 0):
            raise ValueError("rate(d) must be finite and non-negative")
        tol = 0.0 if tolerance is None else float(tolerance)
    else:
        k, w = (monkhorst_pack(model, n_k) if k_points is None
                else (np.atleast_2d(k_points), np.full(len(k_points), 1.0 / len(k_points))))
        tol = THUEMMLER_WIDTH if tolerance is None else float(tolerance)
    if k_weights is not None:
        w = np.asarray(k_weights, float) / float(np.sum(k_weights))
    band_kind = "subspace" if (dephasing == "distance" and tol > 0) else ("plain" if dephasing == "distance" else dephasing)
    t = np.asarray(t, float)
    dt = t[1] - t[0]
    Et = np.asarray(field(t), float)
    A = -np.concatenate([[0.0], np.cumsum(0.5 * (Et[1:] + Et[:-1]) * dt)])
    nb = int(model.n_bands)
    E0, V0 = model.bands(k)
    occ = np.zeros(nb)
    occ[: int(n_occupied)] = 1.0
    rho = np.einsum("kab,b,kcb->kac", V0, occ, V0.conj())
    cur: list = []
    pop: list = []
    tr: list = []
    tt: list = []
    curv: list = []
    split: dict = {name_: [] for name_ in (projectors or {})}
    conn = bool(getattr(model, "has_connection", False))

    def h_step(ks: np.ndarray, Ef: float) -> tuple:
        H = model.H(ks)
        if conn:
            H = H + Ef * np.einsum("d,kdab->kab", e, model.connection(ks))
        return np.linalg.eigh(H)

    def dissipate(r: np.ndarray, tau: float, Em: np.ndarray, Vm: np.ndarray) -> np.ndarray:
        """exp(-tau D) of the distance-dependent operator, frozen at the mid-step basis (Em, Vm)."""
        assert grid is not None
        same = None if tol <= 0 else (lambda lab: lab[:, :, None] == lab[:, None, :])(band_clusters(Em, tol))
        if target == "equilibrium":
            g = intraband_weights(Em, band_kind, tolerance=tol, width=width)
            nbar = averaged_occupations(g, occ)
            req = (Vm * nbar[:, None, :]) @ _dag(Vm)
            return req + grid.multiply(r - req, np.exp(-tau * gam))
        Y = _interband_part(r, Vm, same)
        out = r.copy()
        term = Y
        scale = float(np.max(np.abs(Y))) + 1e-300
        for n_ in range(1, 60):
            term = -(tau / n_) * _interband_part(grid.multiply(term, gam), Vm, same)
            out = out + term
            if float(np.max(np.abs(term))) <= 1e-17 * scale:
                break
        return out

    for i in range(len(t)):
        if i % record_every == 0:
            ks = k + A[i] * e
            gH = model.grad_H(ks)
            v = np.einsum("d,kdab->kab", e, gH)
            if conn:
                Hk, Ak = model.H(ks), np.einsum("d,kdab->kab", e, model.connection(ks))
                v = v + 1j * (np.einsum("kab,kbc->kac", Hk, Ak) - np.einsum("kab,kbc->kac", Ak, Hk))
            cur.append(-float(np.real(np.einsum("k,kab,kba->", w, rho, v))))
            if projectors:
                for name_, mask in projectors.items():
                    mm = np.asarray(mask, float)
                    rv = rho * np.swapaxes(v, 1, 2)
                    split[name_].append(-float(np.real(np.einsum("k,kab,ab->", w, rv, 0.5 * (mm[:, None] + mm[None, :])))))
            if not conn:
                curv.append(-np.real(np.einsum("k,kab,kdba->d", w, rho, gH)))
            Ei, Vi = model.bands(ks)
            rb = _dag(Vi) @ rho @ Vi
            pop.append(float(np.real(np.einsum("k,kbb->", w, rb[:, int(n_occupied):, int(n_occupied):]))))
            tr.append(float(np.real(np.einsum("k,kbb->", w, rho))))
            tt.append(t[i])
        if i == len(t) - 1:
            break
        ks = k + 0.5 * (A[i] + A[i + 1]) * e
        Em, Vm = h_step(ks, 0.5 * (Et[i] + Et[i + 1])) if conn else model.bands(ks)
        if grid is not None:
            rho = dissipate(rho, 0.5 * dt, Em, Vm)
        U = (Vm * np.exp(-1j * Em * dt)[:, None, :]) @ _dag(Vm)
        rho = U @ rho @ _dag(U)
        if T2 is not None or T1 is not None:
            rb = _dag(Vm) @ rho @ Vm
            rb = relax_band_basis(rb, Em, dt, T2=T2, T1=T1, occ=occ, kind=band_kind, tolerance=tol, width=width)
            rho = Vm @ rb @ _dag(Vm)
        if grid is not None:
            rho = dissipate(rho, 0.5 * dt, Em, Vm)
    out = {"t": np.array(tt), "current": np.array(cur), "conduction_population": np.array(pop), "trace": np.array(tr),
           "k_points": len(k), "gauge": "velocity", "dephasing": dephasing, "T2": T2, "T1": T1,
           "tolerance": tol if dephasing in ("subspace", "distance") else None, "width": width if dephasing == "smooth" else None}
    if dephasing == "distance":
        out["target"] = target
    if curv:
        out["current_vector"] = np.array(curv)
    if projectors:
        out["current_split"] = {k_: np.array(v_) for k_, v_ in split.items()}
    return out


# --------------------------------------------------------------------------------------- (c) the phonon-jitter ensemble
class BandShifted:
    """A crystal with rigidly shifted bands, H'(k) = sum_n (E_n(k) + delta_n) P_n(k) (bands labelled by their order in
    ``model``): the interface of the velocity-gauge solvers (``bands``, ``H``, ``grad_H``, ``reciprocal``).  The
    eigenvectors are those of ``model``; the velocity in the band basis is (grad H)_mn (E'_m - E'_n)/(E_m - E_n) for
    m != n and (grad H)_nn on the diagonal.  The bands must stay non-degenerate where their shifts differ."""

    has_connection = False

    def __init__(self, model: Any, shifts: Sequence[float]) -> None:
        if getattr(model, "has_connection", False):
            raise ValueError("rigid band shifts of a model with off-diagonal position elements are not implemented")
        self.model = model
        self.shifts = np.asarray(shifts, float).reshape(-1)
        if self.shifts.size != int(model.n_bands):
            raise ValueError("one shift per band")
        self.dim, self.n_bands = int(model.dim), int(model.n_bands)
        self.positions = getattr(model, "positions", np.zeros((self.n_bands, self.dim)))
        self.lattice = getattr(model, "lattice", None)
        self.name = f"{getattr(model, 'name', 'model')} (bands shifted by {np.round(self.shifts, 6).tolist()})"
        self._last: Optional[tuple] = None                                  # the last (k, E, V) of the unshifted model

    def reciprocal(self) -> np.ndarray:
        return np.asarray(self.model.reciprocal())

    def _base(self, k: np.ndarray) -> tuple:
        k = np.atleast_2d(np.asarray(k, float))
        if self._last is not None and self._last[0].shape == k.shape and np.array_equal(self._last[0], k):
            return self._last[1], self._last[2]
        E, V = self.model.bands(k)
        self._last = (k.copy(), E, V)
        return E, V

    def bands(self, k: np.ndarray) -> tuple:
        E, V = self._base(k)
        return E + self.shifts, V

    def H(self, k: np.ndarray) -> np.ndarray:
        E, V = self.bands(k)
        return (V * E[:, None, :]) @ _dag(V)

    def grad_H(self, k: np.ndarray) -> np.ndarray:
        E, V = self._base(k)
        G = np.asarray(self.model.grad_H(k))                                  # (n, d, b, b)
        Gb = _dag(V)[:, None] @ G @ V[:, None]
        dE = E[:, :, None] - E[:, None, :]
        dS = self.shifts[:, None] - self.shifts[None, :]
        scale = max(1.0, float(np.max(np.abs(E))))
        small = np.abs(dE) <= 1e-12 * scale
        if np.any(small & (np.abs(dS) > 0)[None]):
            raise ValueError("rigid shifts that differ between degenerate bands are ill defined")
        R = np.where(small, 1.0, (dE + dS[None]) / np.where(small, 1.0, dE))
        return V[:, None] @ (Gb * R[:, None]) @ _dag(V)[:, None]

    def connection(self, k: np.ndarray) -> np.ndarray:
        n = np.atleast_2d(k).shape[0]
        return np.zeros((n, self.dim, self.n_bands, self.n_bands), complex)


def _onsite_shifted(model: TightBinding, shifts: np.ndarray) -> TightBinding:
    zero = tuple([0] * int(model.dim))
    hop = {n: np.array(np.atleast_2d(np.asarray(h, complex))) for n, h in model.hoppings.items()}
    hop[zero] = hop.get(zero, np.zeros((model.n_bands, model.n_bands), complex)) + np.diag(np.asarray(shifts, float))
    return TightBinding(hop, model.lattice, positions=model.positions, name=f"{model.name} (on-site shifts)",
                        meta=dict(model.meta), position_elements=model.position_elements)


def phonon_jitter_ensemble(model: Any, field: Callable, t: np.ndarray, *, shifts: Any = None, kind: Any = "bands",
                           n_shots: int = 16, sampling: str = "hermite", seed: int = 0, omega: Optional[float] = None,
                           keep_shots: bool = False, **sbe_kwargs: Any) -> dict:
    """Frozen-phonon ensemble of the module docstring, (c): shots at coordinates u_i (Gauss-Hermite nodes of N(0, 1)
    with their weights for ``sampling="hermite"``; ``n_shots`` draws with equal weights for ``"random"``, ``seed``),
    each propagated by :func:`sbe_velocity_gauge_dephasing` (keyword arguments ``sbe_kwargs``).  ``kind``: ``"bands"``
    (band n shifted by ``shifts[n]`` u hartree), ``"onsite"`` (orbital a by ``shifts[a]`` u) or a function
    ``perturb(model, u)`` returning the shot's model.  Returns t, the coherent average ``current`` = sum_i w_i j_i(t),
    the ``nodes`` and ``weights``, the per-shot currents with ``keep_shots``, and with ``omega`` the harmonic
    ``orders``, ``spectrum_coherent`` (of the average current) and ``spectrum_incoherent`` (the average of the shots'
    spectra), both |omega j(omega)|^2 with the window of ``sbe.harmonic_spectrum``."""
    from .sbe import harmonic_spectrum
    if sampling == "hermite":
        u, wts = np.polynomial.hermite_e.hermegauss(int(n_shots))
        wts = wts / math.sqrt(2.0 * math.pi)
    elif sampling == "random":
        u = np.random.default_rng(int(seed)).standard_normal(int(n_shots))
        wts = np.full(u.size, 1.0 / u.size)
    else:
        raise ValueError("sampling must be 'hermite' or 'random'")
    if callable(kind):
        make = kind
    elif kind in ("bands", "onsite"):
        s = np.asarray(shifts, float).reshape(-1)
        if s.size != int(model.n_bands):
            raise ValueError("shifts: one deformation shift per band (kind='bands') or per orbital (kind='onsite')")
        make = (lambda m, x: BandShifted(m, s * x)) if kind == "bands" else (lambda m, x: _onsite_shifted(m, s * x))
    else:
        raise ValueError("kind must be 'bands', 'onsite' or a function perturb(model, u)")
    runs = [sbe_velocity_gauge_dephasing(make(model, float(x)), field, t, **sbe_kwargs) for x in u]
    J = np.array([r["current"] for r in runs])
    out: dict = {"t": runs[0]["t"], "current": wts @ J, "nodes": u, "weights": wts, "sampling": sampling,
                 "conduction_population": wts @ np.array([r["conduction_population"] for r in runs])}
    if keep_shots:
        out["currents"] = J
    if omega is not None:
        tt = np.asarray(out["t"], float)
        q, s_coh = harmonic_spectrum(tt, out["current"], float(omega))
        out["orders"], out["spectrum_coherent"] = q, s_coh
        out["spectrum_incoherent"] = np.sum([wi * harmonic_spectrum(tt, ji, float(omega))[1] for wi, ji in zip(wts, J)], axis=0)
    return out


def high_order_floor(t: np.ndarray, current: np.ndarray, omega: float, orders: tuple = (40.0, 80.0)) -> dict:
    """The spectral floor of a current: the mean and the median of |omega j(omega)|^2 (``sbe.harmonic_spectrum``,
    Hann window) over the harmonic orders in ``orders``, relative to the largest value of the spectrum above order 0.5."""
    from .sbe import harmonic_spectrum
    q, S = harmonic_spectrum(np.asarray(t, float), np.asarray(current, float), float(omega))
    peak = float(np.max(S[q >= 0.5]))
    sel = (q >= orders[0]) & (q <= orders[1])
    if not np.any(sel):
        raise ValueError("no frequency of the spectrum lies in the order window")
    return {"mean": float(np.mean(S[sel])) / peak, "median": float(np.median(S[sel])) / peak, "peak": peak,
            "orders": (float(orders[0]), float(orders[1])), "n_points": int(np.sum(sel))}
