# SPDX-License-Identifier: MIT
"""Continuum states of a central potential on the FE-DVR grid.

The bound states of :mod:`~ultrafastq.tdse3d.fedvr` live on a radial grid with Dirichlet conditions at both ends.  A
scattering state of energy E > 0 and angular momentum l is the regular solution of the same discretized radial equation
with the outer end left free: the Galerkin equations of the interior points are solved with the value at r_max fixed
(one banded solve), and the solution is matched by least squares, over a region where the potential is a pure Coulomb
tail -Z/r, to alpha F_l(kr) + beta G_l(kr) (the regular and irregular Coulomb functions of eta = -Z/k).  That gives the
short-range phase shift delta_l = atan2(beta, alpha) on top of the Coulomb phase sigma_l = arg Gamma(l + 1 + i eta), and
the normalization: a unit-amplitude solution tends to sin(kr - eta ln 2kr - l pi/2 + sigma_l + delta_l), the
energy-normalized one is sqrt(2/(pi k)) times it.  For Z = 0 the Coulomb functions are the Riccati-Bessel functions.
The Coulomb functions at the matching radii come from their asymptotic expansion (Abramowitz and Stegun 14.5), which
the matching region is placed to make exact to round-off (rho > 30 + 2 eta^2 + l(l+1)).

Because the continuum lives on the points and weights of the bound states, the radial integrals are quadratures of the
same basis, and the dipoles are those of exact eigenstates of one discretized Hamiltonian: the length and the
acceleration forms agree to the accuracy of the grid (a check of every result).

* :func:`coulomb_phase`, :func:`coulomb_functions`, :func:`riccati_bessel` — the reference functions.
* :func:`continuum_grid` — an FE-DVR grid sized for a set of energies (points per wavelength, matching radius).
* :func:`scattering_state` and :func:`phase_shifts` — energy-normalized radial functions and phase shifts.
* :func:`radial_dipole`, :func:`photoionization_cross_section` — bound-continuum dipoles (length or acceleration form)
  and the subshell cross-section; hydrogen gives Stobbe's closed form.
* :func:`recombination_dipole` — the complex dipole <0|z|psi_k^(+)> of an electron arriving with momentum k along the
  axis, momentum-normalized, from the exact continuum or from plane waves on the same quadrature (the dipole of the
  strong-field approximation): the input of quantitative rescattering (:mod:`ultrafastq.semiclassical.qrs`).
* :func:`elastic_amplitude` — the scattering amplitude f(theta) of the potential (the Coulomb amplitude plus the
  partial waves of the short-range phases): the elastic cross-section of rescattering photoelectrons.
* :func:`quantum_defects` — the Rydberg quantum defects of the bound spectrum; Seaton's theorem ties their limit to the
  threshold phase shift, delta_l(0+) = pi mu_l (mod pi).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, cast

import numpy as np
import numpy.typing as npt
from scipy.linalg import solve_banded
from scipy.special import eval_legendre, loggamma, spherical_jn

from .fedvr import FEDVRGrid, _gauss_lobatto, _lobatto_derivative, fedvr_bound_states

__all__ = ["coulomb_phase", "coulomb_functions", "riccati_bessel", "asymptotic_charge", "continuum_grid", "ScatteringState",
           "scattering_state", "phase_shifts", "radial_dipole", "photoionization_cross_section", "recombination_dipole",
           "elastic_amplitude", "quantum_defects", "FINE_STRUCTURE"]

FINE_STRUCTURE = 7.2973525693e-3


# ------------------------------------------------------------------------------------------------ reference functions
def coulomb_phase(l: int, eta: Any) -> Any:
    """The Coulomb phase sigma_l = arg Gamma(l + 1 + i eta) (eta = -Z/k for the attractive -Z/r)."""
    return np.imag(loggamma(int(l) + 1 + 1j * np.asarray(eta, float)))


def coulomb_functions(l: int, eta: float, rho: Any, *, tol: float = 1e-16, max_terms: int = 400) -> dict[str, np.ndarray]:
    """F_l, G_l and their rho-derivatives from the asymptotic expansion of Abramowitz and Stegun: F = g cos(theta) + f
    sin(theta), G = f cos(theta) - g sin(theta), theta = rho - eta ln(2 rho) - l pi/2 + sigma_l, summed until the terms
    fall below ``tol`` or start to grow. ``"error"`` is the size of the last term kept: the expansion is exact to
    round-off where rho exceeds about 30 + 2 eta^2 + l(l+1)."""
    rho = np.atleast_1d(np.asarray(rho, float))
    eta = float(eta)
    L = int(l)
    f = np.ones_like(rho)
    g = np.zeros_like(rho)
    fs = np.zeros_like(rho)
    gs = 1.0 - eta / rho
    fk, gk, fsk, gsk = f.copy(), g.copy(), fs.copy(), gs.copy()
    active = np.ones(rho.size, bool)
    last = np.full(rho.size, np.inf)
    err = np.zeros(rho.size)
    for k in range(int(max_terms)):
        a = (2 * k + 1) * eta / ((2 * k + 2) * rho)
        b = (L * (L + 1) - k * (k + 1) + eta * eta) / ((2 * k + 2) * rho)
        fk1 = a * fk - b * gk
        gk1 = a * gk + b * fk
        fsk1 = a * fsk - b * gsk - fk1 / rho
        gsk1 = a * gsk + b * fsk - gk1 / rho
        size = np.max(np.abs(np.stack([fk1, gk1, fsk1, gsk1])), axis=0)
        grow = size > last                                     # the asymptotic series starts to diverge: stop there
        stop = active & grow
        err[stop] = last[stop]
        active &= ~grow
        f = np.where(active, f + fk1, f)
        g = np.where(active, g + gk1, g)
        fs = np.where(active, fs + fsk1, fs)
        gs = np.where(active, gs + gsk1, gs)
        conv = active & (size < tol)
        err[conv] = size[conv]
        active &= ~conv
        last = np.where(active, size, last)
        fk, gk, fsk, gsk = fk1, gk1, fsk1, gsk1
        if not active.any():
            break
    err[active] = last[active]
    th = rho - eta * np.log(2 * rho) - L * np.pi / 2 + float(coulomb_phase(L, eta))
    c, s = np.cos(th), np.sin(th)
    return {"F": g * c + f * s, "G": f * c - g * s, "dF": gs * c + fs * s, "dG": fs * c - gs * s, "theta": th, "error": err}


def riccati_bessel(l: int, x: Any) -> tuple[np.ndarray, np.ndarray]:
    """psi_l(x) = x j_l(x) and its derivative (the regular free-wave radial function, -> sin(x - l pi/2))."""
    x = np.asarray(x, float)
    j = spherical_jn(int(l), x)
    dj = spherical_jn(int(l), x, derivative=True)
    return x * j, j + x * dj


def asymptotic_charge(potential: Any) -> float:
    """Z of the Coulomb tail -Z/r: ``potential.charge`` if set, the Tong-Lin Zc, Coulomb's Z, else 0 (short range)."""
    if hasattr(potential, "charge"):
        return float(potential.charge)
    if hasattr(potential, "params"):
        return float(potential.params[0])
    if hasattr(potential, "Z") and type(potential).__name__ == "Coulomb":
        return float(potential.Z)
    meta = getattr(potential, "meta", None)
    if isinstance(meta, dict) and "charge" in meta:
        return float(meta["charge"])
    return 0.0


# ------------------------------------------------------------------------------------------------------- the grid
def _short_range_radius(potential: Any, Z: float, tol: float = 1e-13) -> float:
    """The radius beyond which |V(r) + Z/r| stays below ``tol`` (the potential is its Coulomb tail)."""
    r = np.linspace(1.0, 400.0, 4000)
    dev = np.abs(np.asarray(potential.V(r), float) + Z / r)
    bad = np.nonzero(dev > tol)[0]
    return float(r[bad[-1]] + 1.0) if bad.size else 1.0


def continuum_grid(potential: Any, energies: npt.ArrayLike, *, lmax: int = 3, order: int = 10, inner: float = 2.0,
                   h_inner: float = 0.2, points_per_wavelength: float = 12.0, wavelengths: float = 4.0,
                   r_min: float = 60.0, h_max: float = 4.0) -> FEDVRGrid:
    """An FE-DVR grid for scattering states at ``energies`` (a.u.) and l up to ``lmax``: elements of h_inner up to
    ``inner``, growing by 1.3 to a size that gives ``points_per_wavelength`` at the largest energy (the local wavelength
    including the Coulomb tail), and r_max beyond the matching radius of the smallest energy (the short-range radius of
    the potential, rho > 30 + 2 eta^2 + l(l+1)) by ``wavelengths`` wavelengths."""
    E = np.asarray(energies, float)
    if np.any(E <= 0):
        raise ValueError("energies must be positive")
    Z = asymptotic_charge(potential)
    k_lo = float(np.sqrt(2 * E.min()))
    eta = Z / k_lo
    r_match = max(_short_range_radius(potential, Z), (30.0 + 2.0 * eta * eta + lmax * (lmax + 1)) / k_lo, r_min)
    r_max = r_match + wavelengths * 2 * np.pi / k_lo
    pts = order - 1

    def h_at(r: float) -> float:                             # element size for the local momentum at r
        k_loc = np.sqrt(2.0 * (E.max() + Z / max(r, inner)))
        return float(min(h_max, pts * 2 * np.pi / (k_loc * points_per_wavelength)))
    b = [0.0]
    while b[-1] < inner - 1e-12:
        b.append(min(inner, b[-1] + h_inner))
    h = h_inner
    while b[-1] < r_max - 1e-12:
        h = min(h * 1.3, h_at(b[-1]))
        b.append(min(r_max, b[-1] + max(h, h_inner)))
    return FEDVRGrid(np.asarray(b), order)


def _full_band(grid: FEDVRGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The kinetic band of the grid's basis with the outer point kept: points (r_1 .. r_{N-1}), weights and
    T[i, d] = T_full[i, i + d] in the normalized basis (the same construction as :class:`FEDVRGrid`), cached on the
    grid."""
    cached = getattr(grid, "_continuum_band", None)
    if cached is not None:
        return cast(tuple[np.ndarray, np.ndarray, np.ndarray], cached)
    band = _build_full_band(grid)
    grid._continuum_band = band                                   # type: ignore[attr-defined]
    return band


def _build_full_band(grid: FEDVRGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, bounds = grid.order, grid.bounds
    x, w = _gauss_lobatto(n)
    D = _lobatto_derivative(x)
    ne = bounds.size - 1
    N = ne * (n - 1) + 1
    r = np.zeros(N)
    W = np.zeros(N)
    K = np.zeros((N, n))
    for e in range(ne):
        a, b = bounds[e], bounds[e + 1]
        h = 0.5 * (b - a)
        idx = e * (n - 1) + np.arange(n)
        r[idx] = a + h * (x + 1)
        W[idx] += h * w
        Ke = 0.5 / h * (D.T * w[None, :]) @ D
        for i in range(n):
            for j in range(i, n):
                K[idx[i], j - i] += Ke[i, j]
    keep = np.arange(1, N)
    s = 1.0 / np.sqrt(W)
    T = np.zeros((keep.size, n))
    for i_new, i in enumerate(keep.tolist()):
        for d in range(n):
            j = i + d
            if j <= N - 1:
                T[i_new, d] = K[i, d] * s[i] * s[j]
    return r[keep], W[keep], T


# ------------------------------------------------------------------------------------------------ scattering states
@dataclass(frozen=True)
class ScatteringState:
    """An energy-normalized radial scattering state on the points of an FE-DVR grid.

    ``c`` holds u_E(r_a) sqrt(W_a) on ``grid.r`` (the bound states' points and weights), so that radial integrals with
    bound states are dot products; u_E -> sqrt(2/(pi k)) sin(kr - eta ln 2kr - l pi/2 + sigma + delta)."""
    E: float
    l: int
    k: float
    eta: float
    sigma: float                  # Coulomb phase arg Gamma(l + 1 + i eta)
    delta: float                  # short-range phase shift, in (-pi/2, pi/2]
    c: np.ndarray
    grid: FEDVRGrid
    match_residual: float         # rms of the least-squares match over the matching region, relative to the amplitude
    r_match: float

    @property
    def total_phase(self) -> float:
        return float(self.sigma + self.delta)

    def u(self) -> np.ndarray:
        """u_E at the grid points."""
        return self.c / np.sqrt(self.grid.W)


def scattering_state(potential: Any, E: float, l: int, *, grid: Optional[FEDVRGrid] = None, charge: Optional[float] = None,
                     r_match: Optional[float] = None) -> ScatteringState:
    """The energy-normalized regular scattering state of ``potential`` at energy ``E`` > 0 and angular momentum ``l``
    (see the module docstring).  ``grid`` defaults to :func:`continuum_grid` for this energy; ``charge`` (Z of the -Z/r
    tail) to :func:`asymptotic_charge`; ``r_match`` (start of the matching region) to the larger of the short-range
    radius and rho = 30 + 2 eta^2 + l(l+1), and at most the last third of the grid."""
    E = float(E)
    l = int(l)
    if E <= 0:
        raise ValueError("E must be positive")
    if grid is None:
        grid = continuum_grid(potential, [E], lmax=max(l, 3))
    Z = asymptotic_charge(potential) if charge is None else float(charge)
    k = math.sqrt(2 * E)
    eta = -Z / k
    r, W, T = _full_band(grid)
    n_pts = r.size
    w = T.shape[1] - 1
    V = np.asarray(potential.V(r), float) + l * (l + 1) / (2 * r * r)
    # banded storage for solve_banded: ab[w + i - j, j] = A[i, j], the equations of points 0 .. n_pts - 2 (interior)
    m = n_pts - 1
    ab = np.zeros((2 * w + 1, m))
    for d in range(w + 1):
        v = T[: m - d, d] if d else T[:m, 0] + V[:m] - E
        ab[w - d, d:] = v                                       # upper diagonal d
        if d:
            ab[w + d, : m - d] = v                              # lower diagonal d (symmetric)
    rhs = np.zeros(m)
    for d in range(1, w + 1):                                   # the fixed outer value c_{N-1} = 1 moved to the right side
        i = n_pts - 1 - d
        if 0 <= i < m:
            rhs[i] = -T[i, d]
    c_int = solve_banded((w, w), ab, rhs)
    c = np.concatenate([c_int, [1.0]])
    u = c / np.sqrt(W)
    # least-squares match to the Coulomb (or Riccati-Bessel) functions over the outer region
    if r_match is None:
        rho_min = 30.0 + 2.0 * eta * eta + l * (l + 1)
        r_match = max(_short_range_radius(potential, Z), rho_min / k)
        r_match = min(r_match, r[0] + (r[-1] - r[0]) * 2.0 / 3.0)
    sel = r >= float(r_match)
    if sel.sum() < 8:
        raise ValueError("the grid ends before the matching region; enlarge r_max (continuum_grid with this energy)")
    if Z != 0.0:
        cf = coulomb_functions(l, eta, k * r[sel])
        F, G = cf["F"], cf["G"]
        if float(np.max(cf["error"])) > 1e-9:
            raise ValueError(f"the Coulomb expansion is not converged at the matching radius (error {np.max(cf['error']):.1e}); "
                             "enlarge r_match")
    else:
        F, _ = riccati_bessel(l, k * r[sel])
        G = -np.asarray(_riccati_neumann(l, k * r[sel]))
    M = np.column_stack([F, G])
    coef, *_ = np.linalg.lstsq(M, u[sel], rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    amp = math.hypot(alpha, beta)
    resid = float(np.sqrt(np.mean((M @ coef - u[sel]) ** 2)) / amp)
    delta = math.atan2(beta, alpha)
    sign = 1.0
    if delta > np.pi / 2:                                      # phase shifts are defined modulo pi
        delta -= np.pi
        sign = -1.0
    elif delta <= -np.pi / 2:
        delta += np.pi
        sign = -1.0
    norm = math.sqrt(2.0 / (np.pi * k)) * sign / amp
    sigma = float(coulomb_phase(l, eta)) if Z != 0.0 else 0.0
    return ScatteringState(E, l, k, eta, sigma, float(delta), c[:-1] * norm, grid, resid, float(r_match))


def _riccati_neumann(l: int, x: Any) -> np.ndarray:
    """chi_l(x) = x y_l(x) (-> -cos(x - l pi/2)); G_l(eta = 0) = -chi_l."""
    from scipy.special import spherical_yn
    x = np.asarray(x, float)
    return np.asarray(x * spherical_yn(int(l), x), float)


def phase_shifts(potential: Any, energies: npt.ArrayLike, l: int, *, grid: Optional[FEDVRGrid] = None) -> np.ndarray:
    """Short-range phase shifts delta_l(E) on a common grid, unwrapped along the energies (continuous in E)."""
    E = np.asarray(energies, float)
    g = grid if grid is not None else continuum_grid(potential, E, lmax=max(int(l), 3))
    d = np.array([scattering_state(potential, e, l, grid=g).delta for e in E])
    return np.unwrap(2 * d) / 2 if d.size > 1 else d


# -------------------------------------------------------------------------------------------------------- dipoles
def _bound(potential: Any, grid: FEDVRGrid, n: int, l: int, n_ground: Optional[int] = None) -> tuple[float, np.ndarray]:
    """The (n, l) bound state on ``grid``: the (n - n_ground)-th eigenstate of H_l above the lowest one, with n_ground the
    principal number of the lowest l state (l + 1 unless the potential's valence says otherwise)."""
    lowest = int(l) + 1 if n_ground is None else int(n_ground)
    idx = int(n) - lowest
    if idx < 0:
        raise ValueError(f"no state n = {n} below the lowest l = {l} state n = {lowest}")
    z0 = float(getattr(potential, "z_origin", 1.0) or 1.0)
    vals, vecs = fedvr_bound_states(grid, potential, int(l), k=idx + 1, sigma=-0.75 * z0 * z0 - 1.0)   # below the lowest state
    return float(vals[idx]), vecs[idx]


def radial_dipole(bound_c: np.ndarray, state: ScatteringState, *, form: str = "length", potential: Any = None,
                  bound_energy: Optional[float] = None) -> float:
    """The radial integral int u_E(r) X u_b(r) dr on the common quadrature: X = r (``"length"``), or the acceleration
    form dV/dr / (E - E_b)^2 (``"acceleration"``; needs ``potential`` and ``bound_energy``), equal to the length form
    for exact eigenstates."""
    r = state.grid.r
    if form == "length":
        return float(np.dot(state.c, r * bound_c))
    if form == "acceleration":
        if potential is None or bound_energy is None:
            raise ValueError("the acceleration form needs the potential and the bound energy")
        dV = np.asarray(potential.dVdr(r), float)
        return float(np.dot(state.c, dV * bound_c)) / (state.E - float(bound_energy)) ** 2
    raise ValueError("form must be 'length' or 'acceleration'")


def _cos_coupling(l: int, lp: int, m: int) -> float:
    """<Y_{lp m}|cos theta|Y_{l m}>."""
    if lp == l + 1:
        return math.sqrt(((l + 1) ** 2 - m * m) / ((2 * l + 1) * (2 * l + 3)))
    if lp == l - 1 and l > 0:
        return math.sqrt((l * l - m * m) / ((2 * l - 1) * (2 * l + 1)))
    return 0.0


def photoionization_cross_section(potential: Any, n: int, l: int, photon_energies: npt.ArrayLike, *,
                                  grid: Optional[FEDVRGrid] = None, n_ground: Optional[int] = None,
                                  form: str = "length") -> dict[str, Any]:
    """The photoionization cross-section (a.u., a_0^2) of the (n, l) subshell per electron, averaged over m:
    sigma = (4 pi^2 alpha omega / 3) (2l + 1)^-1 sum_{l' = l +- 1} max(l, l') |R_{l'}|^2 with energy-normalized
    continua.  Returns ``sigma``, the radial integrals ``R`` (per l'), the phases ``delta`` and ``sigma_coulomb``,
    the bound energy and the photoelectron energies."""
    w_ph = np.asarray(photon_energies, float)
    pot_ip = None
    gr = grid
    if gr is None:
        Eb_guess = -float(getattr(potential, "ionization_potential", 0.5) or 0.5)
        gr = continuum_grid(potential, np.maximum(w_ph + Eb_guess, 1e-3), lmax=l + 1)
    Eb, cb = _bound(potential, gr, n, l, n_ground)
    pot_ip = -Eb
    E = w_ph - pot_ip
    if np.any(E <= 0):
        raise ValueError(f"photon energies must exceed the binding energy {pot_ip:.6f}")
    out: dict[str, Any] = {"sigma": np.zeros(E.size), "R": {}, "delta": {}, "sigma_coulomb": {}, "bound_energy": Eb, "E": E}
    for lp in (l - 1, l + 1):
        if lp < 0:
            continue
        R = np.zeros(E.size)
        dl = np.zeros(E.size)
        sc = np.zeros(E.size)
        for i, e in enumerate(E):
            st = scattering_state(potential, float(e), lp, grid=gr)
            R[i] = radial_dipole(cb, st, form=form, potential=potential, bound_energy=Eb)
            dl[i], sc[i] = st.delta, st.sigma
        du = np.unwrap(2 * dl) / 2                              # continuous in E; a shift by pi flips the radial function
        R = R * np.where(np.round((du - dl) / np.pi).astype(int) % 2 == 0, 1.0, -1.0)
        out["R"][lp], out["delta"][lp], out["sigma_coulomb"][lp] = R, du, sc
        out["sigma"] += max(l, lp) * R**2
    out["sigma"] *= 4 * np.pi**2 * FINE_STRUCTURE * w_ph / (3 * (2 * l + 1))
    return out


def recombination_dipole(potential: Any, n: int, l: int, energies: npt.ArrayLike, *, m: int = 0,
                         grid: Optional[FEDVRGrid] = None, n_ground: Optional[int] = None, plane_wave: bool = False,
                         form: str = "length") -> dict[str, Any]:
    """The dipole <psi_0|z|psi_k^(+)> (a.u., momentum normalization) of an electron arriving with momentum k along
    the axis (k = sqrt(2E)) and the bound state (n, l, m), psi_k^(+) = (2 pi)^-3/2 4 pi sum i^l' e^{i(sigma + delta)}
    (u/kr) Y*(k) Y(r) with unit-amplitude radial functions.  Only m = 0 couples to an electron along the axis.  With
    ``plane_wave`` the radial functions are the Riccati-Bessel functions (no phases) on the same quadrature: the
    dipole of the strong-field approximation for the same bound state.  Returns ``d`` (complex), the per-channel
    radial integrals and phases, and the bound energy."""
    E = np.asarray(energies, float)
    gr = grid if grid is not None else continuum_grid(potential, E, lmax=l + 1)
    Eb, cb = _bound(potential, gr, n, l, n_ground)
    d = np.zeros(E.size, complex)
    chans: dict[int, dict[str, Any]] = {}
    if m != 0:
        return {"d": d, "channels": chans, "bound_energy": Eb, "E": E}
    pref = (2 * np.pi) ** -1.5 * 4 * np.pi
    for lp in (l - 1, l + 1):
        if lp < 0:
            continue
        ang = math.sqrt((2 * lp + 1) / (4 * np.pi)) * _cos_coupling(l, lp, 0)
        R = np.zeros(E.size)
        ph = np.zeros(E.size)
        for i, e in enumerate(E):
            k = math.sqrt(2 * e)
            if plane_wave:
                psi, _ = riccati_bessel(lp, k * gr.r)
                R[i] = float(np.dot(np.sqrt(gr.W) * psi, gr.r * cb)) if form == "length" else np.nan
            else:
                st = scattering_state(potential, float(e), lp, grid=gr)
                R[i] = radial_dipole(cb, st, form=form, potential=potential, bound_energy=Eb) / math.sqrt(2.0 / (np.pi * k))
                ph[i] = st.total_phase
        if not plane_wave and E.size > 1:                         # phases continuous in E (the product e^{i ph} R is unchanged)
            pu = np.unwrap(2 * ph) / 2
            R = R * np.where(np.round((pu - ph) / np.pi).astype(int) % 2 == 0, 1.0, -1.0)
            ph = pu
        k_arr = np.sqrt(2 * E)
        d += pref * (1j**lp) * np.exp(1j * ph) * ang * R / k_arr
        chans[lp] = {"R_unit_amplitude": R, "phase": ph, "angular": ang}
    return {"d": d, "channels": chans, "bound_energy": Eb, "E": E}


# ------------------------------------------------------------------------------------------------ elastic scattering
def elastic_amplitude(potential: Any, E: float, theta: Any, *, lmax: Optional[int] = None, grid: Optional[FEDVRGrid] = None,
                      tol: float = 1e-8) -> dict[str, Any]:
    """The elastic scattering amplitude f(theta) of ``potential`` at energy ``E``: the Coulomb amplitude of the tail
    plus sum_l (2l + 1)/(2ik) e^{2 i sigma_l} (e^{2 i delta_l} - 1) P_l(cos theta) over the short-range phase shifts,
    summed until |delta_l| < ``tol`` (or to ``lmax``).  Returns ``f``, the cross-section ``dcs`` = |f|^2 (a.u.) and the
    phase shifts."""
    th = np.atleast_1d(np.asarray(theta, float))
    Z = asymptotic_charge(potential)
    k = math.sqrt(2 * float(E))
    eta = -Z / k
    x = np.cos(th)
    s2 = np.sin(th / 2) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        fC = (-eta / (2 * k * s2)) * np.exp(-1j * eta * np.log(s2) + 2j * float(coulomb_phase(0, eta))) if Z != 0 else np.zeros(th.size, complex)
    L = int(lmax) if lmax is not None else 60
    gr = grid if grid is not None else continuum_grid(potential, [float(E)], lmax=min(L, 30))
    f = np.array(fC, complex)
    deltas = []
    small = 0
    for l in range(L + 1):
        st = scattering_state(potential, float(E), l, grid=gr)
        dl = st.delta
        deltas.append(dl)
        f += (2 * l + 1) / (2j * k) * np.exp(2j * st.sigma) * (np.exp(2j * dl) - 1.0) * eval_legendre(l, x)
        small = small + 1 if abs(dl) < tol else 0
        if lmax is None and small >= 3:
            break
    return {"f": f, "dcs": np.abs(f) ** 2, "delta": np.array(deltas), "k": k, "eta": eta, "theta": th}


# ------------------------------------------------------------------------------------------------ quantum defects
def quantum_defects(potential: Any, l: int, n_states: int = 6, *, r_max: float = 1500.0, order: int = 10) -> dict[str, np.ndarray]:
    """The effective quantum numbers n* = Z/sqrt(-2 E) of the lowest ``n_states`` bound states of angular momentum ``l``
    and their defects modulo one, mu = -n* mod 1 (the principal numbers need not be known): Seaton's theorem gives
    delta_l(E -> 0+) = pi lim mu (mod pi)."""
    Z = asymptotic_charge(potential)
    if Z <= 0:
        raise ValueError("quantum defects need an attractive Coulomb tail")
    b = [0.0]
    while b[-1] < 2.0 - 1e-12:
        b.append(min(2.0, b[-1] + 0.2))
    h = 0.2
    while b[-1] < r_max - 1e-12:
        h = min(h * 1.3, 4.0)
        b.append(min(r_max, b[-1] + h))
    g = FEDVRGrid(np.asarray(b), order)
    vals, _ = fedvr_bound_states(g, potential, int(l), k=int(n_states))
    vals = np.sort(vals)
    nstar = Z / np.sqrt(-2.0 * vals)
    return {"energies": vals, "n_star": nstar, "mu_mod_1": np.mod(-nstar, 1.0)}
