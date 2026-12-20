# SPDX-License-Identifier: MIT
"""Coulomb orbits for photoelectrons: the semiclassical two-step model and Coulomb quantum orbits.

The strong-field approximation (SFA) propagates the photoelectron as a plane wave in the laser field alone.  This module
keeps its first step (tunnelling at the complex saddle of the SFA action, or its quasi-static limit) and replaces the
plane-wave continuum by classical orbits in the laser field plus the ionic potential, with the semiclassical phase of
each orbit, so that the orbits interfere.  Linear polarization along z, length gauge, atomic units; electron charge -1,
E = -dA/dt, A(t) = -int_0^t E, and the kinetic momentum is v = p + A(t) for a free electron of drift (canonical) momentum
p.  The pulse is the library's sin^2 field pulse (:class:`Sin2Pulse`, the field of ``tdse3d.LibraryPulse`` and of
``semiclassical.quantum_orbit_sfa.SinSquaredPulse``, continued to complex times in closed form) or the sin^2
vector-potential pulse of ``tdse3d.VectorPotentialPulse``, with an optional ellipticity for the quasi-static model.

**Saddle-point SFA for direct electrons** (:func:`sfa_saddle_amplitudes`; the Z = 0 reference of the orbits).  The
amplitude of :func:`semiclassical.sfa_photoelectrons.sfa_photoelectron_amplitudes`, M0(p) = -i int dt E(t).d(p + A(t))
exp(i S_p(t)) with S_p(t) = int_0^t [(p + A)^2/2 + I_p], is evaluated at the saddles (p + A(t_s))^2 = -2 I_p
(Im t_s > 0), one per half-cycle of the field: M0 = sum_s D_s exp(i S_p(t_s)).  For a bound state without a pole at the
saddle (Lewenstein's Gaussian state) D_s = -i E.d(v_s) sqrt(2 pi i / S''), S'' = -v_s.E(t_s).  The hydrogen-like s
state of the library's SFA, d(v) = i 2^{7/2} kappa^{5/2} v / (pi (v^2 + kappa^2)^3) (kappa = sqrt(2 I_p)), has a pole of
third order at the saddle.  Since E.v = -S'' and v^2 + kappa^2 = 2 S', two integrations by parts give
M0 = -i (sqrt(2) kappa^{5/2} / 2 pi) int dt exp(i S) / S' (plus edge terms), whose integrand has a simple pole at the
saddle; the real-time contour, deformed through the saddle, passes below it and picks up i pi times the residue:

    D_s = kappa^{5/2} / (sqrt(2) S''(t_s)) [1 + (2 i S''' / (3 pi S'')) sqrt(2 pi i / S'')],    S''' = E.E - v_s.dE/dt,

the bracket being the first correction of the expansion in S'''/S''^{3/2} (``order=1``; ``order=0`` drops it; the
principal value of the pole term vanishes to this order, and the next terms are of second order).  Gribakin and Kuchiev
(Phys. Rev. A 55, 3760 (1997)) met the same coincidence of the saddle with the singularity of the bound state's
momentum wave function in negative ions.  The correction is of relative order eps = sqrt((1 + gamma^2) F / kappa^3)
(gamma the Keldysh parameter, F the peak field), the asymptotic parameter of the stationary-phase evaluation.

**Semiclassical two-step model** (SCTS; Shvetsov-Shilovski, Lein, Madsen, Rasanen, Lemell, Burgdorfer, Arbo and
Tokesi, Phys. Rev. A 94, 013415 (2016)), :func:`scts_ensemble` and :func:`momentum_map`.  Initial conditions:

* ``initial="adk"`` (quasi-static, their Eq. (8)): birth times t0 and transverse velocities v0 (perpendicular to the
  field, v0_par = 0) with the rate w = exp(-2 kappa^3 / (3 F)) exp(-kappa v0^2 / F), F = |E(t0)|; the electron starts on
  the field axis at the exit r_e on the side opposite to the field: ``exit="field"`` r_e = I_p / F (the triangular
  barrier), ``exit="parabolic"`` the outer turning point of the separated static problem in parabolic coordinates
  (their Eqs. (10)-(12)), r_e = eta / 2 with F eta^3 - 2 I_p(F) eta^2 + 4 beta_2 eta - (m^2 - 1) = 0,
  beta_2 = Z - (1 + |m|) sqrt(2 I_p(F)) / 2, I_p(F) = I_p + (alpha_N - alpha_I) F^2 / 2 (polarizabilities of the atom
  and the ion, zero by default).
* ``initial="nonadiabatic"`` (the SFA saddle, as in Brennecke, Eicke and Lein, Phys. Rev. Lett. 124, 153202 (2020)): for
  a birth time t0 and transverse momentum p_perp, the saddle t' = t0 + i tau of the SFA with Re t' = t0 fixes the drift
  momentum p'_par = -Re A(t'), the exit z0 = Re int_{t'}^{t0} A = alpha(t0) - Re alpha(t') (alpha = int A; Lai, Poli,
  Schomerus and Figueira de Morisson Faria, Phys. Rev. A 92, 043407 (2015), Eq. (25)) and the initial velocity
  v0 = p' + A(t0); the complex amplitude is the saddle-point SFA term D exp(i S_tun) with the Coulomb correction below.

The orbits obey dv/dt = -E(t) - V'(r) r / r in the potential V of the ion (Coulomb -Z/r, optionally soft-cored, the
Tong-Lin potentials of ``tdse3d``, the truncated Coulomb potential of the 3D TDSE with tSURFF, or any central
potential), integrated by an embedded Runge-Kutta method of order 8(5,3) (Dormand and Prince's DOP853 tableau, from
``scipy.integrate.DOP853``, with scipy's error norm) with a step size of its own for every orbit, vectorized over the
orbits.  Orbits without tangent vectors run in the Sundman time s, dt/ds = r^{3/2} / (1 + r^{3/2}), in which a close
collision with the nucleus takes a few steps; with numba installed, planar orbits in the closed-form potentials run
through a compiled kernel with the same step control (``run_orbits(backend=...)``; the numpy path is the reference).
The phase (their Eqs. (22), (23), (28), (38)) is

    Phi = -v0.r0 + I_p t0 - int_{t0}^{t_f} [v^2/2 + V - r.grad V] dt + E t_f - (Z/k) [ln g + arsinh(k r.v / (Z g))],

the last two terms being the Kepler hyperbola from t_f to infinity (energy E = k^2/2, g = sqrt(1 + 2 E L^2 / Z^2), the
terms that grow with the final time dropped: they are the same for all orbits of one final momentum).  For -Z/r,
V - r.grad V = -2Z/r.  The asymptotic momentum follows from the Kepler invariants at t_f (their Eqs. (24)-(27), here for
any Z): L = r x v, a = v x L - Z r / r, p_inf = k [k (L x a) - Z a] / (Z^2 + k^2 L^2).  With a potential whose tail is
not yet pure Coulomb at the end of the pulse (Tong-Lin, truncated), the orbit continues field-free until ``r_far``.
For the nonadiabatic start the phase is Re S_tun + (the real-time part) instead of -v0.r0 + I_p t0.  All phases carry
the constant p_f.alpha(t_end) + int_0^{t_end} A^2 / 2 of the final momentum, so that with Z = 0 the phase of an orbit
born at t is exactly the SFA's S_p(t).

Momentum maps (linear polarization: planar orbits in the (x, z) plane, folded to (p_par, p_perp = |p_x|) with the
measure of the rings they represent): ``"incoherent"`` the classical trajectory Monte Carlo density; ``"coherent"`` the
SCTS sum |sum sqrt(w) exp(i Phi)|^2 over the orbits of a bin (their Eq. (14), without preexponential factor);
``"semiclassical"`` the sum with the prefactor of the semiclassical propagator, |J|^{-1/2} exp(-i nu pi / 2), J the
Jacobian of the map from the initial to the final momentum and nu the Maslov index (Brennecke, Eicke and Lein 2020:
J_3D = (p_perp / p'_perp) J_2D; nu jumps by sgn(dr.Hess(V).dr) at each zero of det dp(t)/dp' with the zero mode dr, and
by one at each zero of the transverse velocity, where the orbit is focused on the polarization axis).  The coherent
maps need bins in which the phase of an orbit changes little, |p| T_pulse dp << 2 pi, unless each orbit's phase is moved
to the bin centre with the gradient of its free asymptote (``transport``).  Maps are on (p_par, p_perp) or on
(energy, angle) as densities per dE dOmega, the grid of ``tdse3d.tsurff_spectrum``.  Orbits with hard recollisions put
a whole cell of final momenta (|J| >> 1) into one bin of the semiclassical sum; ``r_min_cut`` leaves them out.

**Coulomb quantum orbits** (CQSFA; Lai et al. 2015; Maxwell, Al-Jawahiry, Das and Figueira de Morisson Faria, Phys. Rev.
A 96, 023420 (2017)), :func:`coulomb_quantum_orbits`.  For a final momentum p_f the orbits are found by a Newton solve on
(t0, p'_perp) with p_inf(t0, p'_perp) = p_f, seeded by a forward map of every half-cycle family on a grid (the cells
whose image contains p_f).  The action is S = I_p t' - (1/2) int_{t'}^{t0} (p' + A)^2 - int_{t'}^{t0} V(r_0(tau)) dtau
+ (the real-time part), with the sub-barrier orbit r_0(tau) = int_{t'}^{tau} (p' + A) (Maxwell et al. Eqs. (16)-(19)).
The sub-barrier Coulomb integral runs along t0 + i s, s from Im t' to 0; its logarithmic singularity at t' (where
r_0 ~ i kappa (tau - t')) is integrated in closed form from t' + 1/kappa^2 on, the rest by Gauss-Legendre with the
branch of sqrt(r_0.r_0) followed from the start.  In a constant field this gives exp(i S) the factor (2 kappa^3 / F)^{Z/kappa},
the Coulomb factor of the ADK rate (Ammosov, Delone and Krainov, Sov. Phys. JETP 64, 1191 (1986)); the lower limit
1/kappa^2 fixes only an orbit-independent constant.  Each orbit contributes D(p', t') exp(i S) |det dp_f/dp'|^{-1/2}
exp(-i nu pi / 2), with D the saddle-point SFA prefactor at the initial momentum, the Jacobian of the full forward map
(the start time and exit move with p'; Brennecke et al. Eq. (4)) and the signed Maslov index above.  Orbit types (Maxwell
et al. 2017, Sec. III B): 1, z0 p_f,par > 0 and p'_perp p_f,perp > 0; 2, z0 p_f,par < 0 and p'_perp p_f,perp > 0;
3, z0 p_f,par < 0 and p'_perp p_f,perp < 0; 4, z0 p_f,par > 0 and p'_perp p_f,perp < 0.  With Z = 0 the forward map is
the identity, J = 1, nu = 0, and every orbit is the saddle-point SFA term of its half-cycle: the identity of cell coulomb-orbits-sfa-identity.

**Closed-form checks** (``tests/test_coulomb_orbits.py``): the Z = 0 orbits against :func:`sfa_saddle_amplitudes` term by
term, and the approach to it as Z ln(1/Z); the saddle-point SFA against the numerical SFA within the stationary-phase
error (first and second order in eps); the energy of a field-free orbit and the return of an orbit integrated forward
and back; the Kepler map and its phase against long integration; the Sundman time and the compiled kernel against the
plain integration; the SCTS orbits with Z = 0 against the simple-man drift p = -A(t0) and the SFA action; the
sub-barrier Coulomb factor against (2 kappa^3 / F)^{Z/kappa}; the parabolic exit against its weak-field expansion.

Limits: planar orbits (linear polarization) for the nonadiabatic start, the prefactor and the quantum orbits; the
quasi-static model also runs in 3D (elliptical polarization). The ionic potential is neglected under the barrier except
for its Coulomb tail, and the sub-barrier orbit with a large transverse momentum (in a constant field p_perp > kappa /
sqrt(3)) passes through r_0 = 0 inside the barrier, where the branch followed is one of two choices (the branch-cut
problem of these models). At a fold of the final-momentum map, where |J| -> 0 and the plain orbit sum diverges,
``coulomb_quantum_orbits(caustics="uniform")`` adds each fold pair by its uniform (Airy) sum
(:func:`uniform_caustic_sum`); the evanescent side of a caustic (complex orbits) and the axial (glory) focus are not
treated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable, Optional, Sequence

import numpy as np

__all__ = ["Sin2Pulse", "CentralPotential", "coulomb_potential", "truncated_coulomb_potential", "tong_lin_potential", "as_central_potential",
           "propagate", "kepler_asymptotics", "parabolic_exit", "field_bent_potential", "half_cycle_families", "tunnel_saddles",
           "subbarrier_coulomb", "sfa_saddle_amplitudes", "run_orbits", "scts_ensemble", "momentum_map",
           "coulomb_quantum_orbits", "uniform_caustic_sum", "orbit_type"]


# ------------------------------------------------------------------------------------------------------------ pulse
@dataclass(frozen=True)
class Sin2Pulse:
    """E(t) = E0 sin^2(pi t / t_end) [cos(omega t + cep) z + eps sin(omega t + cep) x] / sqrt(1 + eps^2) on
    [0, t_end], t_end = 2 pi n_cycles / omega, zero outside (eps = ``ellipticity``; eps = 0 is the library's linearly
    polarized field pulse, ``tdse3d.LibraryPulse``).  ``definition="vector_potential"``: instead
    A(t) = -(E0 / omega) sin^2(pi t / t_end) [sin(omega t + cep) z - eps cos(omega t + cep) x] / sqrt(1 + eps^2) and
    E = -dA/dt (``tdse3d.VectorPotentialPulse``; the cos^2 pulses of eTraj.jl are of this kind).  ``Ez``, ``Az``,
    ``alpha_z`` (= int_0^t A_z) and ``intA2`` (= int_0^t A.A) are continued to complex t in closed form; for real t they
    are clamped to the pulse (constant beyond t_end)."""
    E0: float
    omega: float
    n_cycles: float = 4.0
    cep: float = 0.0
    ellipticity: float = 0.0
    definition: str = "field"

    @property
    def t_end(self) -> float:
        return 2.0 * math.pi * float(self.n_cycles) / float(self.omega)

    @property
    def Up(self) -> float:
        """The ponderomotive energy E0^2 / (4 omega^2) of the peak field."""
        return float(self.E0) ** 2 / (4.0 * float(self.omega) ** 2)

    @cached_property
    def _parts(self) -> tuple[Any, Any]:
        from ..semiclassical.quantum_orbit_sfa import SinSquaredPulse
        eps = float(self.ellipticity)
        n = math.sqrt(1.0 + eps * eps)
        if self.definition not in ("field", "vector_potential"):
            raise ValueError("definition must be 'field' or 'vector_potential'")

        def part(amp: float, phase: float) -> Any:
            p = SinSquaredPulse(amp, float(self.omega), self.t_end, phase)
            if self.definition == "vector_potential":
                # A = -(amp/omega) sin^2(pi t/T) sin(omega t + phase) = sum a_k sin(w_k t + phase), a = -(amp/omega)(1/2, -1/4, -1/4);
                # E = -dA/dt = sum c_k cos(...), c_k = -a_k w_k; the constant a0 = sum c_k sin(phase)/w_k vanishes
                p.a = -(amp / float(self.omega)) * np.array([0.5, -0.25, -0.25])
                p.c = -p.a * p.w
                p.a0 = float(np.sum(p.c * np.sin(p.phi) / p.w))
            return p
        z = part(float(self.E0) / n, float(self.cep))
        x = part(eps * float(self.E0) / n, float(self.cep) - 0.5 * math.pi) if eps else None
        return z, x

    @cached_property
    def _ends(self) -> dict[str, Any]:
        te = self.t_end
        z, x = self._parts
        out = {"Az": float(z.A(te)), "alz": float(z.alpha(te)), "I2": float(z.intA2(te))}
        out["Ax"] = float(x.A(te)) if x is not None else 0.0
        out["alx"] = float(x.alpha(te)) if x is not None else 0.0
        out["I2"] += float(x.intA2(te)) if x is not None else 0.0
        return out

    @staticmethod
    def _cos_sum(part: Any, t: Any, derivative: bool = False) -> Any:
        ph = np.multiply.outer(t, part.w) + part.phi
        if derivative:
            return -(np.sin(ph) * part.w) @ part.c
        return np.cos(ph) @ part.c

    def _comp(self, i: int, t: Any, what: str) -> Any:
        part = self._parts[i]
        t = np.asarray(t)
        if part is None:
            return np.zeros(t.shape, complex if np.iscomplexobj(t) else float)
        if np.iscomplexobj(t):
            if what == "E":
                return self._cos_sum(part, t)
            if what == "dE":
                return self._cos_sum(part, t, True)
            return getattr(part, {"A": "A", "al": "alpha", "I2": "intA2"}[what])(t)
        te = self.t_end
        tc = np.clip(t.astype(float), 0.0, te)
        if what in ("E", "dE"):
            return np.where((t >= 0.0) & (t <= te), self._cos_sum(part, tc, what == "dE"), 0.0)
        e = self._ends
        key = "z" if i == 0 else "x"
        over = np.maximum(t - te, 0.0)
        if what == "A":
            return part.A(tc) + 0.0 * over
        if what == "al":
            return part.alpha(tc) + e["A" + key] * over
        return part.intA2(tc) + e["A" + key] ** 2 * over

    def Ez(self, t: Any) -> Any:
        return self._comp(0, t, "E")

    def dEz(self, t: Any) -> Any:
        """dE_z/dt."""
        return self._comp(0, t, "dE")

    def Az(self, t: Any) -> Any:
        return self._comp(0, t, "A")

    def alpha_z(self, t: Any) -> Any:
        return self._comp(0, t, "al")

    def Ex(self, t: Any) -> Any:
        return self._comp(1, t, "E")

    def Ax(self, t: Any) -> Any:
        return self._comp(1, t, "A")

    def alpha_x(self, t: Any) -> Any:
        return self._comp(1, t, "al")

    def intA2(self, t: Any) -> Any:
        """int_0^t A.A (both components)."""
        return self._comp(0, t, "I2") + (self._comp(1, t, "I2") if self._parts[1] is not None else 0.0)

    def field(self, t: Any) -> np.ndarray:
        """E(t) as (..., 3) in the order (x, y, z)."""
        t = np.asarray(t)
        out = np.zeros(t.shape + (3,), complex if np.iscomplexobj(t) else float)
        out[..., 2] = self.Ez(t)
        out[..., 0] = self.Ex(t)
        return out

    def vector_potential(self, t: Any) -> np.ndarray:
        """A(t) as (..., 3) in the order (x, y, z)."""
        t = np.asarray(t)
        out = np.zeros(t.shape + (3,), complex if np.iscomplexobj(t) else float)
        out[..., 2] = self.Az(t)
        out[..., 0] = self.Ax(t)
        return out

    def end_constant(self, p: np.ndarray) -> np.ndarray:
        """p.alpha(t_end) + int_0^{t_end} A^2 / 2 for final momenta p ((..., 2) planar (x, z) or (..., 3)): the phase
        constant that makes an orbit's phase the SFA's S_p(t) for Z = 0 (module docstring)."""
        e = self._ends
        p = np.asarray(p, float)
        if p.shape[-1] == 2:
            return p[..., 0] * e["alx"] + p[..., 1] * e["alz"] + 0.5 * e["I2"]
        return p[..., 0] * e["alx"] + p[..., 2] * e["alz"] + 0.5 * e["I2"]


# ------------------------------------------------------------------------------------------------------- potentials
class CentralPotential:
    """A central potential V(r) with V' and V'' (a.u.).  ``charge`` is the Z of its -Z/r tail beyond ``r_free`` (0 for
    a short-range or truncated potential: then it vanishes there); ``inner_charge`` the ionic charge that the tunnelling
    electron sees (the tunnel exit and the sub-barrier Coulomb correction).  ``spec`` (kind, parameters) identifies the
    closed forms that the compiled orbit kernel evaluates (0 soft-core Coulomb, 1 Tong-Lin, 2 truncated Coulomb)."""

    def __init__(self, V: Callable[[np.ndarray], np.ndarray], dV: Callable[[np.ndarray], np.ndarray],
                 d2V: Callable[[np.ndarray], np.ndarray], *, charge: float, inner_charge: Optional[float] = None,
                 r_free: float = 0.0, name: str = "central potential", spec: Optional[tuple[int, tuple[float, ...]]] = None) -> None:
        self.V, self.dV, self.d2V = V, dV, d2V
        self.charge = float(charge)
        self.inner_charge = float(charge if inner_charge is None else inner_charge)
        self.r_free = float(r_free)
        self.name = name
        self.spec = spec

    def __repr__(self) -> str:
        return f"CentralPotential({self.name!r}, charge={self.charge}, r_free={self.r_free})"


def coulomb_potential(Z: float = 1.0, soft_core: float = 0.0) -> CentralPotential:
    """-Z / sqrt(r^2 + a^2) (a = ``soft_core``; a = 0 is the Coulomb potential, whose Kepler map applies anywhere)."""
    Z, a2 = float(Z), float(soft_core) ** 2
    if a2 == 0.0:
        return CentralPotential(lambda r: -Z / r, lambda r: Z / r**2, lambda r: -2.0 * Z / r**3, charge=Z,
                                name=f"Coulomb Z={Z:g}", spec=(0, (Z, 0.0)))
    r_free = (Z * a2 / 2e-13) ** (1.0 / 3.0) if Z else 0.0          # |V + Z/r| < 1e-13 beyond
    return CentralPotential(lambda r: -Z / np.sqrt(r**2 + a2), lambda r: Z * r / (r**2 + a2) ** 1.5,
                            lambda r: Z * (a2 - 2.0 * r**2) / (r**2 + a2) ** 2.5, charge=Z, r_free=r_free,
                            name=f"soft-core Coulomb Z={Z:g} a={math.sqrt(a2):g}", spec=(0, (Z, a2)))


def tong_lin_potential(atom: Any = "Ar", tail_screening: Optional[float] = None) -> CentralPotential:
    """The Tong-Lin potential V = -[Zc + a1 e^{-a2 r} + a3 r e^{-a4 r} + a5 e^{-a6 r}] / r (Tong and Lin, J. Phys. B 38,
    2593 (2005); the parameters of ``tdse3d.TONG_LIN_PARAMETERS`` for an atom name, or seven numbers).  With
    ``tail_screening`` s the Coulomb tail Zc / r becomes Zc e^{-r/s} / r (the core of the SFA's first-Born
    rescattering): the potential is then short-ranged (``charge`` 0, ``inner_charge`` Zc)."""
    if isinstance(atom, str):
        from ..tdse3d.potentials import TONG_LIN_PARAMETERS
        params = tuple(float(v) for v in TONG_LIN_PARAMETERS[atom]["params"])
        name = f"Tong-Lin {atom}"
    else:
        params = tuple(float(v) for v in atom)
        name = "Tong-Lin"
    if len(params) != 7:
        raise ValueError("the Tong-Lin potential has seven parameters (Zc, a1, ..., a6)")
    Zc, a1, a2, a3, a4, a5, a6 = params
    s_inv = 0.0 if tail_screening is None else 1.0 / float(tail_screening)

    def f(r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        e0, e2, e4, e6 = np.exp(-s_inv * r), np.exp(-a2 * r), np.exp(-a4 * r), np.exp(-a6 * r)
        f0 = Zc * e0 + a1 * e2 + a3 * r * e4 + a5 * e6
        f1 = -Zc * s_inv * e0 - a1 * a2 * e2 + a3 * (1.0 - a4 * r) * e4 - a5 * a6 * e6
        f2 = Zc * s_inv**2 * e0 + a1 * a2**2 * e2 + a3 * (a4 * a4 * r - 2.0 * a4) * e4 + a5 * a6**2 * e6
        return f0, f1, f2

    def V(r: np.ndarray) -> np.ndarray:
        return -f(r)[0] / r

    def dV(r: np.ndarray) -> np.ndarray:
        f0, f1, _ = f(r)
        return f0 / r**2 - f1 / r

    def d2V(r: np.ndarray) -> np.ndarray:
        f0, f1, f2 = f(r)
        return -2.0 * f0 / r**3 + 2.0 * f1 / r**2 - f2 / r
    # beyond r_free every short-range term is below 1e-13 of the tail at r (Zc / r)
    terms = [(abs(a1), a2, 0.0), (abs(a3), a4, 1.0), (abs(a5), a6, 0.0)]
    r_free = 1.0
    for _ in range(50):
        new = max([1.0] + [(math.log(max(c, 1e-300) * max(r_free, 1.0) ** k / 1e-13) / d) for c, d, k in terms if c > 0 and d > 0])
        if abs(new - r_free) < 1e-6:
            break
        r_free = new
    spec = (1, (Zc, a1, a2, a3, a4, a5, a6, s_inv))
    if s_inv:
        return CentralPotential(V, dV, d2V, charge=0.0, inner_charge=Zc, r_free=max(r_free, 30.0 / s_inv),
                                name=name + f" (tail screened at {tail_screening:g})", spec=spec)
    return CentralPotential(V, dV, d2V, charge=Zc, r_free=r_free, name=name, spec=spec)


def truncated_coulomb_potential(Z: float, r_cut: float, width: float) -> CentralPotential:
    """-Z s(r) / r with the switch of ``tdse3d.TruncatedPotential``: s = 1 below r_cut - width, cos^2(pi x / 2),
    x = (r - r_cut + width) / width, up to r_cut, 0 beyond (the potential of the 3D TDSE with tSURFF), with closed-form
    V' and V''; free beyond r_cut (``charge`` 0, ``inner_charge`` Z)."""
    Z, rc, w = float(Z), float(r_cut), float(width)

    def sw(r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.clip((r - (rc - w)) / w, 0.0, 1.0)
        mid = (x > 0) & (x < 1)
        s = np.where(x >= 1.0, 0.0, np.cos(0.5 * np.pi * x) ** 2)
        s1 = np.where(mid, -np.pi / (2 * w) * np.sin(np.pi * x), 0.0)
        s2 = np.where(mid, -np.pi**2 / (2 * w * w) * np.cos(np.pi * x), 0.0)
        return s, s1, s2

    def V(r: np.ndarray) -> np.ndarray:
        return -Z * sw(r)[0] / r

    def dV(r: np.ndarray) -> np.ndarray:
        s, s1, _ = sw(r)
        return Z * s / r**2 - Z * s1 / r

    def d2V(r: np.ndarray) -> np.ndarray:
        s, s1, s2 = sw(r)
        return -2.0 * Z * s / r**3 + 2.0 * Z * s1 / r**2 - Z * s2 / r
    return CentralPotential(V, dV, d2V, charge=0.0, inner_charge=Z, r_free=rc, name=f"Coulomb Z={Z:g} truncated at {rc:g}",
                            spec=(2, (Z, rc, w)))


def as_central_potential(potential: Any = None, Z: float = 1.0) -> CentralPotential:
    """A :class:`CentralPotential` from ``None`` (Coulomb of charge ``Z``), a number (Coulomb of that charge), a
    :class:`CentralPotential`, or a potential of ``tdse3d`` (``Coulomb``, ``TongLin``, ``TruncatedPotential``,
    ``CustomPotential``; V'' by central differences of dV/dr where no closed form is known)."""
    if potential is None:
        return coulomb_potential(Z)
    if isinstance(potential, CentralPotential):
        return potential
    if isinstance(potential, (int, float)):
        return coulomb_potential(float(potential))
    kind = type(potential).__name__
    if kind == "Coulomb" and hasattr(potential, "Z"):
        return coulomb_potential(float(potential.Z))
    if kind == "TongLin":
        return tong_lin_potential(potential.atom)
    V_fn, dV_fn = potential.V, potential.dVdr

    def d2V(r: np.ndarray) -> np.ndarray:
        h = 1e-5 * np.maximum(r, 1e-3)
        return (np.asarray(dV_fn(r + h), float) - np.asarray(dV_fn(r - h), float)) / (2.0 * h)
    if kind == "TruncatedPotential" and type(potential.base).__name__ == "Coulomb":
        return truncated_coulomb_potential(float(potential.base.Z), float(potential.r_cut), float(potential.width))
    if kind == "TruncatedPotential":
        inner = as_central_potential(potential.base)
        return CentralPotential(lambda r: np.asarray(V_fn(r), float), lambda r: np.asarray(dV_fn(r), float), d2V,
                                charge=0.0, inner_charge=inner.inner_charge, r_free=float(potential.r_cut),
                                name=f"{inner.name} truncated at {float(potential.r_cut):g}")
    from ..tdse3d.continuum import asymptotic_charge
    Zt = float(asymptotic_charge(potential))
    return CentralPotential(lambda r: np.asarray(V_fn(r), float), lambda r: np.asarray(dV_fn(r), float), d2V, charge=Zt,
                            r_free=100.0, name=str(getattr(potential, "name", kind)))


# ------------------------------------------------------------------------------------------------------- integrator
def _tableau() -> tuple[np.ndarray, ...]:
    from scipy.integrate import DOP853
    return (np.asarray(DOP853.A, float), np.asarray(DOP853.B, float), np.asarray(DOP853.C, float),
            np.asarray(DOP853.E3, float), np.asarray(DOP853.E5, float))


def _dop853(rhs: Callable[[np.ndarray, np.ndarray], np.ndarray], t: np.ndarray, y: np.ndarray, t_stop: np.ndarray, *,
            rtol: float, atol: Any, h0: float = 0.05, max_steps: int = 2_000_000,
            hook: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Optional[np.ndarray]]] = None) -> dict[str, Any]:
    """Integrate dy/dt = rhs(t, y) for every row from t to t_stop (either direction) with the DOP853 pair and a step size
    of its own per row (scipy's error norm and step control).  ``hook(rows, t, y)`` sees every accepted step and may
    return a mask of rows to stop there.  Returns t, y, the step counts and ``ok`` (False where the step size collapsed
    or the step limit was reached)."""
    A, B, C, E3, E5 = _tableau()
    t = np.array(t, float)
    y = np.array(y, float)
    t_stop = np.broadcast_to(np.asarray(t_stop, float), t.shape).copy()
    N, n = y.shape
    sgn = np.where(t_stop >= t, 1.0, -1.0)
    h = np.full(N, float(h0))
    atol_v = np.broadcast_to(np.asarray(atol, float), (n,))
    f = rhs(t, y) if N else np.zeros_like(y)
    steps = np.zeros(N, int)
    ok = np.ones(N, bool)
    tiny = 1e-13 * np.maximum(1.0, np.abs(t_stop))
    active = np.abs(t_stop - t) > tiny
    rejected = np.zeros(N, bool)
    while True:
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        ti, yi, fi, s = t[idx], y[idx], f[idx], sgn[idx]
        hi = np.minimum(h[idx], np.abs(t_stop[idx] - ti))
        hs = hi * s
        K = np.empty((13,) + yi.shape)
        K[0] = fi
        for st in range(1, 12):
            dy = np.tensordot(A[st, :st], K[:st], axes=(0, 0))
            K[st] = rhs(ti + C[st] * hs, yi + hs[:, None] * dy)
        yn = yi + hs[:, None] * np.tensordot(B, K[:12], axes=(0, 0))
        fn = rhs(ti + hs, yn)
        K[12] = fn
        scale = atol_v + rtol * np.maximum(np.abs(yi), np.abs(yn))
        e5 = np.tensordot(E5, K, axes=(0, 0)) / scale
        e3 = np.tensordot(E3, K, axes=(0, 0)) / scale
        n5, n3 = np.sum(e5 * e5, axis=1), np.sum(e3 * e3, axis=1)
        den = n5 + 0.01 * n3
        err = np.where(den > 0, hi * n5 / np.sqrt(np.where(den > 0, den, 1.0) * n), 0.0)
        good = np.isfinite(err) & (err < 1.0) & np.all(np.isfinite(yn), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            fac = np.where(err > 0, 0.9 * err ** (-1.0 / 8.0), 10.0)
        fac = np.where(np.isfinite(fac), fac, 0.2)
        fac = np.where(good, np.clip(fac, 0.2, np.where(rejected[idx], 1.0, 10.0)), np.clip(fac, 0.2, 1.0))
        h[idx] = hi * fac
        rejected[idx] = ~good
        acc = idx[good]
        t[acc] = ti[good] + hs[good]
        y[acc] = yn[good]
        f[acc] = fn[good]
        steps[acc] += 1
        done = np.abs(t_stop[acc] - t[acc]) <= tiny[acc]
        t[acc[done]] = t_stop[acc[done]]
        if hook is not None and acc.size:
            stop = hook(acc, t[acc], y[acc])
            if stop is not None:
                done = done | np.asarray(stop, bool)
        active[acc[done]] = False
        dead = idx[(h[idx] < 1e-12 * np.maximum(1.0, np.abs(t[idx]))) | (steps[idx] >= max_steps)]
        ok[dead] = False
        active[dead] = False
    return {"t": t, "y": y, "steps": steps, "ok": ok}


def _rhs(pulse: Optional[Sin2Pulse], pot: CentralPotential, dim: int, n_tangent: int) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The equations of motion r' = v, v' = -E(t) - V'(r) r/r, the phase Phi' = -(v^2/2 + V - r V') and ``n_tangent``
    tangent vectors (dr' = dv, dv' = -Hess(V) dr); planar rows (x, z, vx, vz, Phi, ...) for dim = 2, (x, y, z, ...)
    for dim = 3.  ``pulse=None``: field-free."""
    base = 2 * dim + 1

    def rhs(t: np.ndarray, y: np.ndarray) -> np.ndarray:
        r = y[:, :dim]
        v = y[:, dim:2 * dim]
        rr = np.sqrt(np.einsum("ij,ij->i", r, r))
        dV = pot.dV(rr)
        g = dV / rr
        out = np.empty_like(y)
        out[:, :dim] = v
        acc = -g[:, None] * r
        if pulse is not None:
            acc[:, dim - 1] -= pulse.Ez(t)
            if pulse.ellipticity:
                acc[:, 0] -= pulse.Ex(t)
        out[:, dim:2 * dim] = acc
        out[:, 2 * dim] = -(0.5 * np.einsum("ij,ij->i", v, v) + pot.V(rr) - rr * dV)
        if n_tangent:
            d2V = pot.d2V(rr)
            rh = r / rr[:, None]
            for j in range(n_tangent):
                o = base + 2 * dim * j
                dr = y[:, o:o + dim]
                pr = np.einsum("ij,ij->i", rh, dr)
                out[:, o:o + dim] = y[:, o + dim:o + 2 * dim]
                out[:, o + dim:o + 2 * dim] = -(((d2V - g) * pr)[:, None] * rh + g[:, None] * dr)
        return out
    return rhs


def _rhs_regularized(pulse: Optional[Sin2Pulse], pot: CentralPotential, dim: int) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The equations of :func:`_rhs` (no tangents) in the Sundman time s, dt/ds = g(r) = r^{3/2} / (1 + r^{3/2}), with t
    as the last component: the pericentre of a close collision, whose duration in t shrinks as r_min^{3/2}, takes a
    fixed span of s, so that a step-size controlled integrator passes it in a few steps."""
    base = _rhs(pulse, pot, dim, 0)

    def rhs(s: np.ndarray, Y: np.ndarray) -> np.ndarray:
        r = Y[:, :dim]
        r32 = np.einsum("ij,ij->i", r, r) ** 0.75
        g = r32 / (1.0 + r32)
        out = np.empty_like(Y)
        out[:, :-1] = g[:, None] * base(Y[:, -1], Y[:, :-1])
        out[:, -1] = g
        return out
    return rhs


def propagate(pulse: Optional[Sin2Pulse], potential: Any, t0: Any, r0: Any, v0: Any, t1: Any, *, phase0: Any = 0.0,
              tangents: Optional[np.ndarray] = None, rtol: float = 1e-9, atol: float = 1e-11, h0: float = 0.05) -> dict[str, Any]:
    """Classical orbits from (t0, r0, v0) to t1 (either direction) in the field of ``pulse`` (None: field-free) and the
    central ``potential`` (any input of :func:`as_central_potential`), with the SCTS phase integral
    -int (v^2/2 + V - r.grad V) dt added to ``phase0``.  r0, v0: (n, 2) planar (x, z) or (n, 3); ``tangents`` (n, k, 2 dim)
    initial tangent vectors (dr, dv), propagated with the Hessian of V.  Returns t, r, v, phase, tangents, steps, ok."""
    pot = as_central_potential(potential)
    r0 = np.atleast_2d(np.asarray(r0, float))
    v0 = np.atleast_2d(np.asarray(v0, float))
    n, dim = r0.shape
    t0 = np.broadcast_to(np.asarray(t0, float), (n,))
    k = 0 if tangents is None else int(np.asarray(tangents).shape[1])
    y = np.zeros((n, 2 * dim + 1 + 2 * dim * k))
    y[:, :dim], y[:, dim:2 * dim] = r0, v0
    y[:, 2 * dim] = np.broadcast_to(np.asarray(phase0, float), (n,))
    if k:
        y[:, 2 * dim + 1:] = np.asarray(tangents, float).reshape(n, -1)
    res = _dop853(_rhs(pulse, pot, dim, k), t0, y, np.broadcast_to(np.asarray(t1, float), (n,)), rtol=rtol, atol=atol, h0=h0)
    yy = res["y"]
    out = {"t": res["t"], "r": yy[:, :dim], "v": yy[:, dim:2 * dim], "phase": yy[:, 2 * dim], "steps": res["steps"], "ok": res["ok"]}
    if k:
        out["tangents"] = yy[:, 2 * dim + 1:].reshape(n, k, 2 * dim)
    return out


# ----------------------------------------------------------------------------------------------------- Kepler map
def _kepler_core(r: np.ndarray, v: np.ndarray, Z: float) -> tuple[np.ndarray, ...]:
    """p_inf, E, k, L^2, g and the Coulomb phase -(Z/k)[ln g + arsinh(k r.v / (Z g))] for 3D rows (complex-safe)."""
    rr = np.sqrt(np.sum(r * r, axis=-1))
    E = 0.5 * np.sum(v * v, axis=-1) - Z / rr
    k = np.sqrt(2.0 * E)
    L = np.cross(r, v)
    L2 = np.sum(L * L, axis=-1)
    a = np.cross(v, L) - Z * r / rr[..., None]
    p = k[..., None] * (k[..., None] * np.cross(L, a) - Z * a) / (Z * Z + k * k * L2)[..., None]
    g = np.sqrt(1.0 + 2.0 * E * L2 / (Z * Z))
    ph = -(Z / k) * (np.log(g) + np.arcsinh(k * np.sum(r * v, axis=-1) / (Z * g)))
    return p, E, k, L2, g, ph


def kepler_asymptotics(r: Any, v: Any, Z: float, *, t: Any = 0.0, jacobian: bool = False) -> dict[str, Any]:
    """The asymptotic momentum of the Kepler hyperbola through (r, v) in -Z/r (Shvetsov-Shilovski et al. 2016, Eqs.
    (24)-(27) with the charge Z): p_inf = k [k (L x a) - Z a] / (Z^2 + k^2 L^2), L = r x v, a = v x L - Z r/r,
    k = sqrt(2E), E = v^2/2 - Z/r; and the phase from time ``t`` to infinity, E t - (Z/k) [ln g + arsinh(k r.v /
    (Z g))], g = sqrt(1 + 2 E L^2 / Z^2) (their Eq. (38)), without the terms that grow with the final time.  Rows with
    E <= 0 are ``bound`` (NaN momenta).  Planar rows are (x, z).  ``jacobian``: d p_inf / d(r, v) (n, d, 2d) by the
    complex step (exact to round-off).  Z = 0: p_inf = v and the phase E t."""
    r = np.atleast_2d(np.asarray(r, float))
    v = np.atleast_2d(np.asarray(v, float))
    n, dim = r.shape
    t = np.broadcast_to(np.asarray(t, float), (n,))
    E = 0.5 * np.sum(v * v, axis=1) - (Z / np.sqrt(np.sum(r * r, axis=1)) if Z else 0.0)
    bound = E <= 0.0
    out: dict[str, Any] = {"energy": E, "bound": bound}
    if Z == 0.0:
        out.update({"p": v.copy(), "phase": E * t, "k": np.sqrt(np.maximum(2 * E, 0.0))})
        if jacobian:
            Jm = np.zeros((n, dim, 2 * dim))
            Jm[:, :, dim:] = np.eye(dim)
            out["jacobian"] = Jm
        return out

    def to3(x: np.ndarray) -> np.ndarray:
        if dim == 3:
            return x
        z = np.zeros(x.shape[:-1] + (3,), x.dtype)
        z[..., 0], z[..., 2] = x[..., 0], x[..., 1]
        return z

    def back(x: np.ndarray) -> np.ndarray:
        return x if dim == 3 else x[..., [0, 2]]
    with np.errstate(invalid="ignore", divide="ignore"):
        p, _, k, _, g, ph = _kepler_core(to3(r), to3(v), float(Z))
    p = back(p)
    p[bound] = np.nan
    out.update({"p": p, "phase": E * t + np.where(bound, np.nan, ph), "k": np.where(bound, np.nan, k), "g": g})
    if jacobian:
        x = np.concatenate([r, v], axis=1).astype(complex)
        h = 1e-30
        Jm = np.zeros((n, dim, 2 * dim))
        for j in range(2 * dim):
            xc = x.copy()
            xc[:, j] += 1j * h
            with np.errstate(invalid="ignore", divide="ignore"):
                pc = _kepler_core(to3(xc[:, :dim]), to3(xc[:, dim:]), float(Z))[0]
            Jm[:, :, j] = np.imag(back(pc)) / h
        Jm[bound] = np.nan
        out["jacobian"] = Jm
    return out


# ------------------------------------------------------------------------------------------------- tunnel saddles
def field_bent_potential(x: Any, F: float, Z: float = 1.0, soft_core: float = 0.0) -> np.ndarray:
    """The potential energy of the electron along the field axis in a static field: V(x) = −Z/√(x² + a²) − F x, with x
    measured from the nucleus towards the side the electron leaves (against the field; ``F`` the field's magnitude,
    ``a`` = ``soft_core``). The barrier's top lies at x = √(Z/F) at −2√(ZF) for a = 0, which falls to −I_p at the
    barrier-suppression field I_p²/4Z (:func:`~ultrafastq.strong_field.barrier_suppression_field`); the tunnel exit of
    :func:`parabolic_exit` lies on the cut where it meets −I_p in a weak field (the triangular barrier, x_e = I_p/F, in
    the limit)."""
    xx = np.asarray(x, float)
    with np.errstate(divide="ignore"):
        return -float(Z) / np.sqrt(xx**2 + float(soft_core) ** 2) - float(F) * xx


def parabolic_exit(F: Any, Ip: float, Z: float = 1.0, m: int = 0, alpha_N: float = 0.0, alpha_I: float = 0.0) -> np.ndarray:
    """The distance r_e = eta / 2 of the tunnel exit from the nucleus in the static field F (Shvetsov-Shilovski et al.
    2016, Eqs. (10)-(12)): the outer root of F eta^3 - 2 I_p(F) eta^2 + 4 beta_2 eta - (m^2 - 1) = 0 with
    beta_2 = Z - (1 + |m|) sqrt(2 I_p(F)) / 2 and I_p(F) = I_p + (alpha_N - alpha_I) F^2 / 2.  NaN where the field is
    above the barrier (no outer root)."""
    F = np.abs(np.asarray(F, float))
    IpF = float(Ip) + 0.5 * (float(alpha_N) - float(alpha_I)) * F**2
    b2 = float(Z) - (1 + abs(int(m))) * np.sqrt(2.0 * IpF) / 2.0
    c0 = float(m * m - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = 2.0 * IpF / F + 4.0                            # beyond the outer root: Newton descends to it
        for _ in range(200):
            f = F * eta**3 - 2.0 * IpF * eta**2 + 4.0 * b2 * eta - c0
            df = 3.0 * F * eta**2 - 4.0 * IpF * eta + 4.0 * b2
            step = f / df
            eta = eta - step
            if np.all(np.abs(step[np.isfinite(step)]) < 1e-13 * np.maximum(1.0, np.abs(eta[np.isfinite(step)]))):
                break
        f = F * eta**3 - 2.0 * IpF * eta**2 + 4.0 * b2 * eta - c0
        df = 3.0 * F * eta**2 - 4.0 * IpF * eta + 4.0 * b2
        good = np.isfinite(eta) & (eta > 0) & (df > 0) & (np.abs(f) < 1e-8 * np.maximum(1.0, IpF * eta**2))
    return np.where(good, 0.5 * eta, np.nan)


def _solve_tau(pulse: Sin2Pulse, t0: np.ndarray, sigma: np.ndarray, tau_max: float,
               tau0: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """tau > 0 with Im A_z(t0 + i tau) = s sigma, s = -sign E_z(t0) (the SFA saddle with Re t' = t0), by Newton's method
    safeguarded by a bracket (from ``tau0`` if given); ``valid`` False where the root lies beyond ``tau_max`` or the
    field vanishes."""
    t0 = np.asarray(t0, float)
    sigma = np.broadcast_to(np.asarray(sigma, float), t0.shape)
    E0 = pulse.Ez(t0)
    s = -np.sign(E0)
    lo = np.zeros(t0.shape)
    hi = np.full(t0.shape, float(tau_max))
    g_hi = np.imag(pulse.Az(t0 + 1j * hi)) - s * sigma
    valid = (s != 0) & (s * g_hi > 0)
    tau = sigma / np.maximum(np.abs(E0), 1e-300) if tau0 is None else np.asarray(tau0, float)
    tau = np.clip(np.where(np.isfinite(tau), tau, 0.5 * tau_max), 1e-6, 0.999 * tau_max)
    for _ in range(100):
        tc = t0 + 1j * tau
        g = np.imag(pulse.Az(tc)) - s * sigma
        dg = -np.real(pulse.Ez(tc))
        below = s * g < 0
        lo = np.where(below, tau, lo)
        hi = np.where(below, hi, tau)
        with np.errstate(divide="ignore", invalid="ignore"):
            new = tau - g / dg
        bad = ~np.isfinite(new) | (new <= lo) | (new >= hi)
        new = np.where(bad, 0.5 * (lo + hi), new)
        delta = np.abs(new - tau)
        tau = new
        if np.all((delta <= 1e-15 * (1.0 + tau)) | ~valid):
            break
    return tau, valid


def tunnel_saddles(pulse: Sin2Pulse, t0: Any, p_perp: Any, Ip: float, *, omega_tau_max: float = 2.5,
                   derivatives: bool = False) -> dict[str, Any]:
    """The nonadiabatic start of an orbit (linear polarization) born at the real time ``t0`` with transverse momentum
    ``p_perp``: the SFA saddle t' = t0 + i tau, (p' + A(t'))^2 = -2 I_p, with Re t' = t0, which fixes the drift momentum
    p'_par = -Re A_z(t'); the exit z0 = alpha_z(t0) - Re alpha_z(t') on the polarization axis (Lai et al. 2015, Eq.
    (25)) and the initial velocity v0 = (p_perp, p'_par + A_z(t0)) (planar (x, z)).  ``valid`` is False where
    omega tau exceeds ``omega_tau_max`` (the saddle's weight is negligible there).  With ``derivatives`` also
    d(t', p'_par, z0, v0_z) / d(t0, p_perp) from the implicit function Im A(t0 + i tau) = s sqrt(2 I_p + p_perp^2)."""
    t0 = np.asarray(t0, float)
    pp = np.broadcast_to(np.asarray(p_perp, float), t0.shape)
    sigma = np.sqrt(2.0 * Ip + pp**2)
    tau, valid = _solve_tau(pulse, t0, sigma, float(omega_tau_max) / float(pulse.omega))
    ts = t0 + 1j * tau
    Az = pulse.Az(ts)
    p_par = -np.real(Az)
    z0 = pulse.alpha_z(t0) - np.real(pulse.alpha_z(ts))
    v0 = np.stack([pp, p_par + pulse.Az(t0)], axis=-1)
    out = {"t_s": ts, "tau": tau, "p_par": p_par, "p_perp": pp, "z0": z0, "v0": v0, "valid": valid,
           "s": -np.sign(pulse.Ez(t0))}
    if derivatives:
        Es = pulse.Ez(ts)
        with np.errstate(divide="ignore", invalid="ignore"):
            dtau_dt0 = -np.imag(Es) / np.real(Es)
            dtau_dpp = -out["s"] * pp / (sigma * np.real(Es))
        dts = np.stack([1.0 + 1j * dtau_dt0, 1j * dtau_dpp], axis=-1)           # dt'/d(t0, p_perp)
        dp_par = np.real(Es[..., None] * dts)
        dz0 = np.stack([pulse.Az(t0), np.zeros(t0.shape)], axis=-1) - np.real(Az[..., None] * dts)
        dv0z = dp_par - np.stack([pulse.Ez(t0), np.zeros(t0.shape)], axis=-1)
        out.update({"dts": dts, "dp_par": dp_par, "dz0": dz0, "dv0z": dv0z})
    return out


def half_cycle_families(pulse: Sin2Pulse, Ip: float, *, omega_tau_max: float = 2.5, pts_per_cycle: int = 400) -> list[dict[str, Any]]:
    """The half-cycles of E_z on [0, t_end] whose saddles (p_perp = 0) stay within omega tau <= ``omega_tau_max``: for
    each, the birth-time interval [t_lo, t_hi] around the crest where they do, the crest and the sign of the field.
    Every orbit of the saddle-point SFA and of the quantum orbits belongs to one family."""
    te = pulse.t_end
    n = int(max(200, pts_per_cycle * float(pulse.n_cycles)))
    tg = np.linspace(0.0, te, n + 1)
    Eg = pulse.Ez(tg)
    sg = np.sign(Eg)
    cuts = [0.0]
    for i in np.nonzero(sg[1:-1] * sg[2:] < 0)[0] + 1:
        a, b = tg[i], tg[i + 1]
        for _ in range(60):
            c = 0.5 * (a + b)
            if np.sign(pulse.Ez(np.array([c]))[0]) == np.sign(Eg[i]):
                a = c
            else:
                b = c
        cuts.append(0.5 * (a + b))
    cuts.append(te)
    tau_max = float(omega_tau_max) / float(pulse.omega)
    sig0 = np.array([math.sqrt(2.0 * Ip)])
    fams = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        inside = (tg > a) & (tg < b)
        if not inside.any():
            continue
        tc = float(tg[inside][np.argmax(np.abs(Eg[inside]))])
        _, ok = _solve_tau(pulse, np.array([tc]), sig0, tau_max)
        if not ok[0]:
            continue
        ends = []
        for edge in (a, b):
            lo, hi = tc, edge                                   # valid at lo, the edge is not
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                _, okm = _solve_tau(pulse, np.array([mid]), sig0, tau_max)
                lo, hi = (mid, hi) if okm[0] else (lo, mid)
            ends.append(lo)
        fams.append({"t_lo": min(ends), "t_hi": max(ends), "t_crest": tc, "sign": float(np.sign(pulse.Ez(np.array([tc]))[0])),
                     "zeros": (float(a), float(b))})
    return fams


def subbarrier_coulomb(pulse: Sin2Pulse, t_s: Any, p_perp: Any, p_par: Any, Ip: float, Z: float, *, n_nodes: int = 48) -> np.ndarray:
    """The Coulomb part of the sub-barrier action, C = -int_{t'}^{t0} V(r_0(tau)) dtau with V = -Z/r and the sub-barrier
    orbit r_0(tau) = p'(tau - t') + alpha(tau) - alpha(t') (planar), along tau = t0 + i s, s from Im t' to 0 (module
    docstring): C = i int_0^{Im t'} [V - V_sing] ds - i (Z/kappa) ln(kappa^2 Im t'), V_sing = -Z / (kappa (Im t' - s)),
    the branch of r = sqrt(r_0.r_0) followed from r ~ kappa (Im t' - s) at the saddle.  exp(i C) multiplies the
    amplitude; in a constant field F with p_perp = 0 it is (2 kappa^3 / F)^{Z/kappa} exactly."""
    ts = np.asarray(t_s, complex)
    shape = ts.shape
    ts = ts.ravel()
    px = np.broadcast_to(np.asarray(p_perp, float), shape).ravel()
    pz = np.broadcast_to(np.asarray(p_par, float), shape).ravel()
    kappa = math.sqrt(2.0 * Ip)
    if Z == 0.0:
        return np.zeros(shape, complex)
    t0, ti = ts.real, ts.imag
    x, w = np.polynomial.legendre.leggauss(int(n_nodes))
    order = np.argsort(-x)                                       # from the saddle (s = Im t') towards the real axis
    x, w = x[order], w[order]
    s = 0.5 * ti[:, None] * (1.0 + x[None, :])
    tau = t0[:, None] + 1j * s
    dt = tau - ts[:, None]
    rx = px[:, None] * dt
    rz = pz[:, None] * dt + pulse.alpha_z(tau) - pulse.alpha_z(ts)[:, None]
    root = np.sqrt(rx * rx + rz * rz)
    prev = kappa * (ti - s[:, 0])
    for j in range(root.shape[1]):                              # continuous branch along the path
        flip = np.abs(root[:, j] + prev) < np.abs(root[:, j] - prev)
        root[flip, j] = -root[flip, j]
        prev = root[:, j]
    V = -Z / root
    Vs = -Z / (kappa * (ti[:, None] - s))
    R = 0.5 * ti * np.sum(w[None, :] * (V - Vs), axis=1)
    C = 1j * R - 1j * (Z / kappa) * np.log(kappa * kappa * ti)
    return C.reshape(shape)


# ------------------------------------------------------------------------------------------ saddle-point SFA (Z = 0)
def _sfa_prefactor(pulse: Sin2Pulse, Ip: float, ts: np.ndarray, p_par: np.ndarray, p_perp: np.ndarray, bound: str,
                   order: int) -> np.ndarray:
    """D of the saddle-point SFA term D exp(i S) (module docstring) at the saddle ``ts`` of drift momentum (p_perp, p_par)."""
    kappa = math.sqrt(2.0 * Ip)
    vz = p_par + pulse.Az(ts)
    E = pulse.Ez(ts)
    a = -vz * E                                                 # S''
    if bound == "hydrogenic":
        D = kappa**2.5 / (math.sqrt(2.0) * a)
        if order >= 1:
            b = E * E - vz * pulse.dEz(ts)                      # S'''
            D = D * (1.0 + (2j * b / (3.0 * math.pi * a)) * np.sqrt(2j * math.pi / a))
        return D
    if bound == "gaussian":
        al = 2.0 * Ip
        v2 = vz * vz + p_perp * p_perp
        d = 1j * (math.pi * al) ** (-0.75) * (vz / al) * np.exp(-v2 / (2.0 * al))
        return -1j * E * d * np.sqrt(2j * math.pi / a)
    raise ValueError("bound must be 'hydrogenic' (the library's SFA) or 'gaussian' (Lewenstein)")


def _sfa_action(pulse: Sin2Pulse, Ip: float, ts: np.ndarray, p_par: np.ndarray, p_perp: np.ndarray) -> np.ndarray:
    """S_p(t) = (p^2/2 + I_p) t + p_par alpha_z(t) + int_0^t A^2 / 2 (planar, A along z)."""
    return (0.5 * (p_par**2 + p_perp**2) + Ip) * ts + p_par * pulse.alpha_z(ts) + 0.5 * pulse.intA2(ts)


def _family_births(pulse: Sin2Pulse, Ip: float, fam: dict[str, Any], p_par: np.ndarray, p_perp: np.ndarray,
                   omega_tau_max: float) -> tuple[np.ndarray, np.ndarray]:
    """The birth times t0 in the family with p'_par(t0; p_perp) = p_par (the Illinois variant of regula falsi in t0 to
    1e-6 of the interval, then Newton on the complex saddle equation); NaN where the saddle lies outside the family's
    interval."""
    tau_max = float(omega_tau_max) / float(pulse.omega)
    sigma = np.sqrt(2.0 * Ip + p_perp**2)

    def f(tt: np.ndarray, tau0: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        tau, _ = _solve_tau(pulse, tt, sigma, tau_max, tau0)
        return -np.real(pulse.Az(tt + 1j * tau)) - p_par, tau
    lo = np.full(p_par.shape, fam["t_lo"])
    hi = np.full(p_par.shape, fam["t_hi"])
    f_lo, tau_lo = f(lo)
    f_hi, tau_hi = f(hi)
    has = np.sign(f_lo) * np.sign(f_hi) < 0
    side = np.zeros(p_par.shape, int)
    tol = 1e-6 * (fam["t_hi"] - fam["t_lo"])
    tau_m = 0.5 * (tau_lo + tau_hi)
    for _ in range(60):
        with np.errstate(divide="ignore", invalid="ignore"):
            mid = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
        mid = np.where(np.isfinite(mid) & (mid > lo) & (mid < hi), mid, 0.5 * (lo + hi))
        f_mid, tau_m = f(mid, tau_m)
        left = np.sign(f_mid) == np.sign(f_lo)
        lo, f_lo = np.where(left, mid, lo), np.where(left, f_mid, f_lo)
        hi, f_hi = np.where(left, hi, mid), np.where(left, f_hi, f_mid)
        f_hi = np.where(left & (side == 1), 0.5 * f_hi, f_hi)          # Illinois: halve the stale end
        f_lo = np.where(~left & (side == -1), 0.5 * f_lo, f_lo)
        side = np.where(left, 1, -1)
        if np.all(((hi - lo) < tol) | ~has):
            break
    t0 = np.where(np.abs(f_lo) < np.abs(f_hi), lo, hi)
    tau, _ = _solve_tau(pulse, t0, sigma, tau_max, tau_m)
    ts0 = t0 + 1j * tau
    ts = ts0.copy()
    k2 = 2.0 * Ip + p_perp**2
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(8):                                      # polish on (p + A(t))^2 = -2 Ip
            u = p_par[has] + pulse.Az(ts[has])
            ts[has] = ts[has] - (u * u + k2[has]) / (-2.0 * u * pulse.Ez(ts[has]))
    near = np.isfinite(ts) & (np.abs(ts - ts0) < 1e-3 * (fam["t_hi"] - fam["t_lo"]))
    ts = np.where(near, ts, ts0)                                # a polish that wanders keeps the bracketed root
    t0 = ts.real
    good = has & np.isfinite(ts) & (ts.imag > 0) & (t0 >= fam["t_lo"]) & (t0 <= fam["t_hi"])
    return np.where(good, t0, np.nan), np.where(good, ts, np.nan + 0j)


def sfa_saddle_amplitudes(pulse: Sin2Pulse, Ip: float, p_par: Any, p_perp: Any, *, bound: str = "hydrogenic", order: int = 1,
                          omega_tau_max: float = 2.5) -> dict[str, Any]:
    """The direct SFA amplitude M0(p) of :func:`semiclassical.sfa_photoelectrons.sfa_photoelectron_amplitudes` (same
    phase convention) by the saddle-point method: the sum over the half-cycle families (:func:`half_cycle_families`)
    of D exp(i S_p(t_s)) (module docstring; ``bound`` "hydrogenic" with the residue rule and, for ``order=1``, its first
    correction, or "gaussian").  Momenta (a.u.) along (``p_par``) and across (``p_perp``) the polarization axis,
    broadcast together.  Returns ``M`` and per family the ``terms``, saddles ``t_s`` and birth times ``t0`` (NaN where
    a family has no saddle within omega tau <= ``omega_tau_max``)."""
    p_par, p_perp = np.broadcast_arrays(np.asarray(p_par, float), np.asarray(p_perp, float))
    shape = p_par.shape
    pz, px = p_par.ravel(), np.abs(p_perp.ravel())
    fams = half_cycle_families(pulse, Ip, omega_tau_max=omega_tau_max)
    terms = np.zeros((pz.size, len(fams)), complex)
    T_s = np.full((pz.size, len(fams)), np.nan + 0j)
    T_0 = np.full((pz.size, len(fams)), np.nan)
    for h, fam in enumerate(fams):
        t0, ts = _family_births(pulse, Ip, fam, pz, px, omega_tau_max)
        ok = np.isfinite(t0)
        if ok.any():
            D = _sfa_prefactor(pulse, Ip, ts[ok], pz[ok], px[ok], bound, order)
            terms[ok, h] = D * np.exp(1j * _sfa_action(pulse, Ip, ts[ok], pz[ok], px[ok]))
        T_s[:, h], T_0[:, h] = ts, t0
    return {"M": terms.sum(axis=1).reshape(shape), "terms": terms.reshape(shape + (len(fams),)),
            "t_s": T_s.reshape(shape + (len(fams),)), "t0": T_0.reshape(shape + (len(fams),)), "families": fams,
            "bound": bound, "order": int(order)}


# ------------------------------------------------------------------------------------------------- orbits to infinity
class _FocalTracker:
    """The Maslov index along planar orbits with two tangent vectors (columns of d(r, v)/dq): at each zero of
    det dv/dq between two accepted steps (interpolated linearly), nu changes by sgn(dr.Hess(V).dr) for the zero mode
    (Brennecke et al. 2020, Eq. (6) with m = 1); at each zero of v_x the axial index grows by sgn(V'/r) (their Eq. (8));
    also the closest approach to the nucleus."""

    def __init__(self, n: int, pot: CentralPotential, y0: np.ndarray, with_tangents: bool) -> None:
        self.pot = pot
        self.tan = with_tangents
        self.r_min = np.sqrt(np.sum(y0[:, :2] ** 2, axis=1))
        self.vx = y0[:, 2].copy()
        self.nu2 = np.zeros(n, int)
        self.nu_ax = np.zeros(n, int)
        if with_tangents:
            self.J, self.R = self._jr(y0)
            self.r = y0[:, :2].copy()

    @staticmethod
    def _jr(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T = y[:, 5:13].reshape(-1, 2, 4)                          # (row, vector q, (dx, dz, dvx, dvz))
        return np.transpose(T[:, :, 2:], (0, 2, 1)), np.transpose(T[:, :, :2], (0, 2, 1))

    def _sign_g(self, J: np.ndarray, R: np.ndarray, r: np.ndarray) -> np.ndarray:
        row = np.where((np.abs(J[:, 0, :]).sum(1) >= np.abs(J[:, 1, :]).sum(1))[:, None], J[:, 0, :], J[:, 1, :])
        d = np.stack([row[:, 1], -row[:, 0]], axis=1)
        dr = np.einsum("nij,nj->ni", R, d)
        rr = np.sqrt(np.sum(r * r, axis=1))
        rh = r / rr[:, None]
        dV, d2V = self.pot.dV(rr), self.pot.d2V(rr)
        pr = np.sum(rh * dr, axis=1)
        g = (d2V - dV / rr) * pr * pr + (dV / rr) * np.sum(dr * dr, axis=1)
        return np.sign(g).astype(int)

    def __call__(self, rows: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        rr = np.sqrt(np.sum(y[:, :2] ** 2, axis=1))
        self.r_min[rows] = np.minimum(self.r_min[rows], rr)
        vx = y[:, 2]
        cross = np.sign(vx) * np.sign(self.vx[rows]) < 0
        if cross.any():
            dV = self.pot.dV(rr[cross])
            self.nu_ax[rows[cross]] += np.sign(dV / rr[cross]).astype(int)
        self.vx[rows] = vx
        if not self.tan:
            return
        J, R = self._jr(y)
        J0, R0, r0 = self.J[rows], self.R[rows], self.r[rows]
        d0, d1 = np.linalg.det(np.nan_to_num(J0)), np.linalg.det(np.nan_to_num(J))
        zc = np.sign(d0) * np.sign(d1) < 0
        if zc.any():
            f = (d0[zc] / (d0[zc] - d1[zc]))[:, None, None]
            Jc = J0[zc] + f * (J[zc] - J0[zc])
            Rc = R0[zc] + f * (R[zc] - R0[zc])
            rc = r0[zc] + f[:, :, 0] * (y[zc, :2] - r0[zc])
            self.nu2[rows[zc]] += self._sign_g(Jc, Rc, rc)
        self.J[rows], self.R[rows], self.r[rows] = J, R, y[:, :2]


def _leg(rhs: Callable[[np.ndarray, np.ndarray], np.ndarray], regularized: bool, t: np.ndarray, y: np.ndarray,
         t_stop: np.ndarray, sel: np.ndarray, rtol: float, atol: float, tracker: Optional[_FocalTracker],
         stop_extra: Optional[Callable[[np.ndarray], np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the rows ``sel`` of (t, y) in place up to t_stop (in the Sundman time, ending at the first step past
    t_stop; otherwise exactly) or until ``stop_extra(y)``; the tracker sees every accepted step."""
    if regularized:
        Y = np.concatenate([y[sel], t[sel][:, None]], axis=1)
        ts = t_stop[sel]

        def hook(rows: np.ndarray, s: np.ndarray, YY: np.ndarray) -> np.ndarray:
            if tracker is not None:
                tracker(sel[rows], YY[:, -1], YY[:, :-1])
            stop = YY[:, -1] >= ts[rows]
            return stop if stop_extra is None else stop | stop_extra(YY[:, :-1])
        res = _dop853(rhs, np.zeros(sel.size), Y, np.full(sel.size, 1e30), rtol=rtol, atol=atol, hook=hook)
        y[sel], t[sel] = res["y"][:, :-1], res["y"][:, -1]
    else:
        def hook2(rows: np.ndarray, tt: np.ndarray, yy: np.ndarray) -> Optional[np.ndarray]:
            if tracker is not None:
                tracker(sel[rows], tt, yy)
            return None if stop_extra is None else stop_extra(yy)
        res = _dop853(rhs, t[sel], y[sel], t_stop[sel], rtol=rtol, atol=atol, hook=hook2)
        y[sel], t[sel] = res["y"], res["t"]
    return res["ok"], res["steps"]


# ----------------------------------------------------------------------------------------- compiled orbits (numba)
try:  # an optional accelerator: the same DOP853 step control per orbit, for planar orbits without tangents
    import numba as _nb

    @_nb.njit(cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _pot_nb(kind: int, prm: np.ndarray, r: float) -> tuple[float, float]:  # pragma: no cover - numba
        if kind == 0:
            Z, a2 = prm[0], prm[1]
            if a2 == 0.0:
                return -Z / r, Z / (r * r)
            q = r * r + a2
            s = math.sqrt(q)
            return -Z / s, Z * r / (q * s)
        if kind == 1:
            e0, e2 = math.exp(-prm[7] * r), math.exp(-prm[2] * r)
            e4, e6 = math.exp(-prm[4] * r), math.exp(-prm[6] * r)
            f0 = prm[0] * e0 + prm[1] * e2 + prm[3] * r * e4 + prm[5] * e6
            f1 = (-prm[0] * prm[7] * e0 - prm[1] * prm[2] * e2 + prm[3] * (1.0 - prm[4] * r) * e4
                  - prm[5] * prm[6] * e6)
            return -f0 / r, f0 / (r * r) - f1 / r
        Z, rc, w = prm[0], prm[1], prm[2]
        x = (r - (rc - w)) / w
        if x <= 0.0:
            return -Z / r, Z / (r * r)
        if x >= 1.0:
            return 0.0, 0.0
        s = math.cos(0.5 * math.pi * x) ** 2
        s1 = -math.pi / (2.0 * w) * math.sin(math.pi * x)
        return -Z * s / r, Z * s / (r * r) - Z * s1 / r

    @_nb.njit(cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _deriv_nb(Y: np.ndarray, out: np.ndarray, kind: int, prm: np.ndarray, cz: np.ndarray, wz: np.ndarray, phz: float,  # pragma: no cover - numba
                  te: float, field: bool) -> None:
        x, z, vx, vz, t = Y[0], Y[1], Y[2], Y[3], Y[5]
        r = math.sqrt(x * x + z * z)
        V, dV = _pot_nb(kind, prm, r)
        g = dV / r
        r32 = r * math.sqrt(r)
        sg = r32 / (1.0 + r32)
        E = 0.0
        if field and t >= 0.0 and t <= te:
            E = cz[0] * math.cos(wz[0] * t + phz) + cz[1] * math.cos(wz[1] * t + phz) + cz[2] * math.cos(wz[2] * t + phz)
        out[0] = sg * vx
        out[1] = sg * vz
        out[2] = -sg * g * x
        out[3] = -sg * (g * z + E)
        out[4] = -sg * (0.5 * (vx * vx + vz * vz) + V - r * dV)
        out[5] = sg

    @_nb.njit(cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _orbit_nb(Y: np.ndarray, kind: int, prm: np.ndarray, cz: np.ndarray, wz: np.ndarray, phz: float, te: float,  # pragma: no cover - numba
                  t_stop: float, field: bool, r_far: float, rtol: float, atol: float, A: np.ndarray, B: np.ndarray,
                  E3: np.ndarray, E5: np.ndarray, max_steps: int) -> tuple[bool, int, float, int]:
        n = 6
        K = np.empty((13, n))
        yt = np.empty(n)
        yn = np.empty(n)
        f = np.empty(n)
        _deriv_nb(Y, f, kind, prm, cz, wz, phz, te, field)
        h = 0.05
        steps = 0
        rejected = False
        rmin = math.sqrt(Y[0] * Y[0] + Y[1] * Y[1])
        nax = 0
        while Y[5] < t_stop:
            for j in range(n):
                K[0, j] = f[j]
            for st in range(1, 12):
                for j in range(n):
                    acc = 0.0
                    for q in range(st):
                        acc += A[st, q] * K[q, j]
                    yt[j] = Y[j] + h * acc
                _deriv_nb(yt, K[st], kind, prm, cz, wz, phz, te, field)
            for j in range(n):
                acc = 0.0
                for q in range(12):
                    acc += B[q] * K[q, j]
                yn[j] = Y[j] + h * acc
            _deriv_nb(yn, K[12], kind, prm, cz, wz, phz, te, field)
            n5 = 0.0
            n3 = 0.0
            fin = True
            for j in range(n):
                if not math.isfinite(yn[j]):
                    fin = False
                sc = atol + rtol * max(abs(Y[j]), abs(yn[j]))
                e5 = 0.0
                e3 = 0.0
                for q in range(13):
                    e5 += E5[q] * K[q, j]
                    e3 += E3[q] * K[q, j]
                n5 += (e5 / sc) ** 2
                n3 += (e3 / sc) ** 2
            den = n5 + 0.01 * n3
            err = h * n5 / math.sqrt(den * n) if den > 0.0 else 0.0
            if fin and math.isfinite(err) and err < 1.0:
                fac = 10.0 if err == 0.0 else 0.9 * err ** (-0.125)
                fac = min(max(fac, 0.2), 1.0 if rejected else 10.0)
                vx0 = Y[2]
                for j in range(n):
                    Y[j] = yn[j]
                    f[j] = K[12, j]
                steps += 1
                rejected = False
                rr = math.sqrt(Y[0] * Y[0] + Y[1] * Y[1])
                if rr < rmin:
                    rmin = rr
                if vx0 * Y[2] < 0.0:
                    dVc = _pot_nb(kind, prm, rr)[1]
                    nax += 1 if dVc > 0.0 else (-1 if dVc < 0.0 else 0)
                h *= fac
                if r_far > 0.0 and rr >= r_far:
                    break
            else:
                fac = 0.9 * err ** (-0.125) if (math.isfinite(err) and err > 0.0) else 0.2
                h *= min(max(fac, 0.2), 1.0)
                rejected = True
            if h < 1e-12 * max(1.0, abs(Y[5])) or steps >= max_steps:
                return False, steps, rmin, nax
        return True, steps, rmin, nax

    @_nb.njit(parallel=True, cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _orbits_nb(Y0: np.ndarray, kind: int, prm: np.ndarray, cz: np.ndarray, wz: np.ndarray, phz: float, te: float,  # pragma: no cover - numba
                   r_far: float, post_max: float, rtol: float, atol: float, A: np.ndarray, B: np.ndarray, E3: np.ndarray,
                   E5: np.ndarray, max_steps: int, ok: np.ndarray, steps: np.ndarray, rmin: np.ndarray, nax: np.ndarray) -> None:
        for i in _nb.prange(Y0.shape[0]):
            Y = Y0[i]
            o1, s1, m1, a1 = True, 0, math.sqrt(Y[0] * Y[0] + Y[1] * Y[1]), 0
            if Y[5] < te:
                o1, s1, m1, a1 = _orbit_nb(Y, kind, prm, cz, wz, phz, te, te, True, 0.0, rtol, atol, A, B, E3, E5, max_steps)
            r = math.sqrt(Y[0] * Y[0] + Y[1] * Y[1])
            V = _pot_nb(kind, prm, r)[0]
            o2, s2, m2, a2 = True, 0, m1, 0
            if o1 and 0.5 * (Y[2] * Y[2] + Y[3] * Y[3]) + V > 0.0 and r < r_far:
                o2, s2, m2, a2 = _orbit_nb(Y, kind, prm, cz, wz, phz, te, Y[5] + post_max, False, r_far, rtol, atol, A, B, E3, E5,
                                           max_steps)
            ok[i] = o1 and o2
            steps[i] = s1 + s2
            rmin[i] = min(m1, m2)
            nax[i] = a1 + a2
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False


def _run_compiled(pulse: Sin2Pulse, pot: CentralPotential, t0: np.ndarray, r0: np.ndarray, v0: np.ndarray, rtol: float, atol: float,
                  r_far: float, post_max: float) -> dict[str, np.ndarray]:
    """Planar orbits without tangents by the compiled kernel: final (x, z, vx, vz, phase, t), ok, steps, r_min, axial index."""
    A, B, _, E3, E5 = _tableau()
    part = pulse._parts[0]
    kind, prm = pot.spec  # type: ignore[misc]
    n = t0.size
    Y = np.zeros((n, 6))
    Y[:, :2], Y[:, 2:4], Y[:, 5] = r0, v0, t0
    ok, steps, rmin, nax = np.zeros(n, np.bool_), np.zeros(n, np.int64), np.zeros(n), np.zeros(n, np.int64)
    _orbits_nb(Y, int(kind), np.asarray(prm, float), np.asarray(part.c, float), np.asarray(part.w, float), float(part.phi),
               float(pulse.t_end), float(r_far), float(post_max), float(rtol), float(atol), np.ascontiguousarray(A), np.asarray(B),
               np.asarray(E3), np.asarray(E5), 2_000_000, ok, steps, rmin, nax)
    return {"Y": Y, "ok": ok, "steps": steps, "r_min": rmin, "nu_axial": nax}


def run_orbits(pulse: Sin2Pulse, potential: Any, t0: Any, r0: Any, v0: Any, *, tangents: Optional[np.ndarray] = None,
               rtol: float = 1e-9, atol: float = 1e-11, r_far: Optional[float] = None, post_max: Optional[float] = None,
               regularize: Optional[bool] = None, batch: int = 20000, backend: str = "auto") -> dict[str, Any]:
    """Orbits from their births (t0, r0, v0) through the rest of the pulse, field-free until r >= ``r_far`` (default:
    where the potential is its Coulomb tail, ``r_free``; at least 150 a.u. for planar orbits with tangents, so that the
    focal points are counted) or ``post_max`` after the pulse, then to infinity by the Kepler map.  ``regularize`` (the
    default without tangents) integrates in the Sundman time of :func:`_rhs_regularized`.  ``backend`` "auto" runs
    planar orbits without tangents in the closed-form potentials of this module through a compiled kernel (numba, the
    same step control orbit by orbit) when numba is installed, "numpy" always vectorized.  Returns the final momenta
    ``p``, the phase from t0 on (the SCTS integral, the Kepler phase and the SFA constant of the final momentum; module
    docstring), the energy, ``bound`` (E <= 0: Rydberg states), ``ok``, the closest approach ``r_min`` and, for planar
    orbits, the axial Maslov index ``nu_axial``; with ``tangents`` (n, 2, 4) (planar) also ``dp_dq`` = d p_inf / dq
    (n, 2, 2) and the in-plane index ``nu_2d``."""
    pot = as_central_potential(potential)
    r0 = np.atleast_2d(np.asarray(r0, float))
    v0 = np.atleast_2d(np.asarray(v0, float))
    n, dim = r0.shape
    t0 = np.broadcast_to(np.asarray(t0, float), (n,))
    k = 0 if tangents is None else 2
    if k and dim != 2:
        raise ValueError("tangents are supported for planar orbits (linear polarization)")
    reg = (k == 0) if regularize is None else bool(regularize)
    if reg and k:
        raise ValueError("the Sundman time is used without tangents only")
    if r_far is None:
        r_far = max(pot.r_free, 150.0 if k else 0.0)
    if post_max is None:
        post_max = 40.0 * 2 * math.pi / float(pulse.omega)
    te = pulse.t_end
    out: dict[str, Any] = {key: np.zeros(n) for key in ("phase", "energy", "t_final", "r_min")}
    out.update({"p": np.full((n, dim), np.nan), "r_final": np.zeros((n, dim)), "v_final": np.zeros((n, dim)),
                "bound": np.zeros(n, bool), "ok": np.zeros(n, bool), "nu_axial": np.zeros(n, int), "steps": np.zeros(n, int)})
    if k:
        out.update({"dp_dq": np.full((n, 2, 2), np.nan), "nu_2d": np.zeros(n, int)})
    if backend not in ("auto", "numba", "numpy"):
        raise ValueError("backend must be 'auto', 'numba' or 'numpy'")
    compiled = (backend != "numpy" and HAVE_NUMBA and k == 0 and reg and dim == 2 and pot.spec is not None
                and not float(pulse.ellipticity))
    if backend == "numba" and not compiled:
        raise ValueError("the compiled kernel needs numba, planar orbits without tangents and a closed-form potential")
    out["backend"] = "numba" if compiled else "numpy"
    rhs_on = _rhs_regularized(pulse, pot, dim) if reg else _rhs(pulse, pot, dim, k)
    rhs_off = _rhs_regularized(None, pot, dim) if reg else _rhs(None, pot, dim, k)
    for b0 in range(0, n, int(batch)):
        sl = slice(b0, min(n, b0 + int(batch)))
        m = sl.stop - sl.start
        y = np.zeros((m, 2 * dim + 1 + 2 * dim * k))
        y[:, :dim], y[:, dim:2 * dim] = r0[sl], v0[sl]
        if k:
            y[:, 2 * dim + 1:] = np.asarray(tangents, float)[sl].reshape(m, -1)
        tt = np.array(t0[sl], float)
        if compiled:
            cr = _run_compiled(pulse, pot, tt, r0[sl], v0[sl], rtol, atol, r_far, post_max)
            y[:, :5], tt = cr["Y"][:, :5], cr["Y"][:, 5]
            okb, steps = cr["ok"], cr["steps"]
            tr = None
        else:
            tr = _FocalTracker(m, pot, y, bool(k)) if dim == 2 else None
            okb, steps = np.ones(m, bool), np.zeros(m, int)
            first = np.nonzero(tt < te)[0]
            if first.size:
                o1, s1 = _leg(rhs_on, reg, tt, y, np.full(m, te), first, rtol, atol, tr, None)
                okb[first] &= o1
                steps[first] += s1
            rr = np.sqrt(np.sum(y[:, :dim] ** 2, axis=1))
            E1 = 0.5 * np.sum(y[:, dim:2 * dim] ** 2, axis=1) + pot.V(rr)
            go = np.nonzero(okb & (E1 > 0) & (rr < r_far))[0]
            if go.size:
                def far(yy: np.ndarray) -> np.ndarray:
                    return np.sqrt(np.sum(yy[:, :dim] ** 2, axis=1)) >= r_far
                o2, s2 = _leg(rhs_off, reg, tt, y, tt + post_max, go, rtol, atol, tr, far)
                okb[go] &= o2
                steps[go] += s2
        rf, vf = y[:, :dim], y[:, dim:2 * dim]
        kep = kepler_asymptotics(rf, vf, pot.charge, t=tt, jacobian=bool(k))
        rr = np.sqrt(np.sum(rf**2, axis=1))
        E = 0.5 * np.sum(vf**2, axis=1) + pot.V(rr)
        bound = (E <= 0) | kep["bound"]
        p = kep["p"]
        out["p"][sl] = p
        out["phase"][sl] = y[:, 2 * dim] + kep["phase"] + pulse.end_constant(np.nan_to_num(p))
        out["energy"][sl], out["bound"][sl], out["ok"][sl] = E, bound, okb
        out["t_final"][sl], out["r_final"][sl], out["v_final"][sl], out["steps"][sl] = tt, rf, vf, steps
        if dim == 2:
            # a last zero of v_x between the end of the integration and infinity
            late = (np.sign(vf[:, 0]) * np.sign(np.nan_to_num(p[:, 0])) < 0).astype(int)
            if compiled:
                out["r_min"][sl], out["nu_axial"][sl] = cr["r_min"], cr["nu_axial"] + late
            else:
                tr.nu_ax += late                                     # type: ignore[union-attr]
                out["r_min"][sl], out["nu_axial"][sl] = tr.r_min, tr.nu_ax  # type: ignore[union-attr]
        else:
            out["r_min"][sl] = np.nan
        if k:
            T = y[:, 2 * dim + 1:].reshape(m, 2, 2 * dim)                  # (row, q, (dr, dv))
            G = np.einsum("nij,nqj->niq", kep["jacobian"], T)               # d p_inf / dq
            out["dp_dq"][sl] = G
            Jt = np.transpose(T[:, :, dim:], (0, 2, 1))
            with np.errstate(invalid="ignore"):
                late = np.sign(np.linalg.det(np.nan_to_num(Jt))) * np.sign(np.linalg.det(np.nan_to_num(G))) < 0
            late &= np.all(np.isfinite(G), axis=(1, 2))
            if late.any() and tr is not None:
                Rt = np.transpose(T[late][:, :, :dim], (0, 2, 1))
                tr.nu2[late] += tr._sign_g(G[late], Rt, rf[late])
            out["nu_2d"][sl] = tr.nu2 if tr is not None else 0
    return out


# ------------------------------------------------------------------------------------------------------------- SCTS
def _initial_adk(pulse: Sin2Pulse, Ip: float, t0: np.ndarray, vperp: np.ndarray, exit: str, pot: CentralPotential,
                 m: int, alphas: tuple[float, float]) -> dict[str, Any]:
    """Quasi-static planar start: exit on the axis opposite to the field, v0 perpendicular to it (module docstring)."""
    kappa = math.sqrt(2.0 * Ip)
    E = pulse.Ez(t0)
    F = np.abs(E)
    Zi = pot.inner_charge

    def r_exit(tt: np.ndarray) -> np.ndarray:
        Ft = np.abs(pulse.Ez(tt))
        if exit == "field":
            return Ip / Ft
        if exit == "etraj":                                  # eTraj.jl's ADK sampler: the transverse energy added
            return (Ip + 0.5 * vperp**2) / Ft
        if exit == "parabolic":
            re = parabolic_exit(Ft, Ip, Zi, m, *alphas)
            return np.where(np.isfinite(re), re, Ip / Ft)
        raise ValueError("exit must be 'field', 'parabolic' or 'etraj'")
    re = r_exit(t0)
    z0 = -np.sign(E) * re
    h = 1e-4
    dz0 = -(np.sign(E) * (r_exit(t0 + h) - r_exit(t0 - h)) / (2 * h))
    if exit == "etraj":                                      # eTraj.jl's ADK rate without prefactor (rate_prefix :Exp)
        w = np.exp(-2.0 * (kappa**2 + vperp**2) ** 1.5 / (3.0 * F))
    else:
        w = np.exp(-2.0 * kappa**3 / (3.0 * F) - kappa * vperp**2 / F)
    return {"r0": np.stack([np.zeros_like(z0), z0], axis=1), "v0": np.stack([vperp, np.zeros_like(z0)], axis=1),
            "rate": w, "amp0": np.sqrt(w / F) * np.exp(1j * Ip * t0), "phase_exp": Ip * t0, "dpz_dt0": E,
            "dpz_dpp": np.zeros_like(E), "dz0": np.stack([dz0, np.zeros_like(dz0)], axis=1),
            "dv0z": np.zeros((t0.size, 2)), "p_init": np.stack([vperp, -pulse.Az(t0)], axis=1)}


def _initial_nonadiabatic(pulse: Sin2Pulse, Ip: float, t0: np.ndarray, pperp: np.ndarray, pot: CentralPotential, bound: str,
                          order: int, coulomb: bool) -> dict[str, Any]:
    """The SFA-saddle start (module docstring): complex amplitude D exp(i S_tun) [exp(i C)] per d^3p'."""
    sd = tunnel_saddles(pulse, t0, pperp, Ip, derivatives=True)
    ts, pz = sd["t_s"], sd["p_par"]
    # S_tun = I_p t' - (1/2) int_{t'}^{t0} (p' + A)^2
    p2 = pz * pz + pperp * pperp
    S = Ip * ts - 0.5 * (p2 * (t0 - ts) + 2.0 * pz * (pulse.alpha_z(t0) - pulse.alpha_z(ts)) + pulse.intA2(t0) - pulse.intA2(ts))
    if coulomb and pot.inner_charge:
        S = S + subbarrier_coulomb(pulse, ts, pperp, pz, Ip, pot.inner_charge)
    D = _sfa_prefactor(pulse, Ip, ts, pz, pperp, bound, order)
    expo = np.exp(1j * S)
    dpz = sd["dp_par"]
    return {"r0": np.stack([np.zeros_like(t0), sd["z0"]], axis=1), "v0": sd["v0"], "valid": sd["valid"],
            "rate": np.abs(expo) ** 2 * np.abs(dpz[:, 0]), "amp0": D * expo, "action": S, "prefactor": D, "phase_exp": np.real(S),
            "dpz_dt0": dpz[:, 0], "dpz_dpp": dpz[:, 1], "dz0": sd["dz0"], "dv0z": sd["dv0z"], "t_s": ts,
            "p_init": np.stack([pperp, pz], axis=1)}


def _initial_tangents(pulse: Sin2Pulse, pot: CentralPotential, t0: np.ndarray, ic: dict[str, Any]) -> np.ndarray:
    """Tangent vectors d(x, z, vx, vz)/d(t0, p_perp) at the start, with the flow subtracted for the moving start time
    (the state at a later fixed time is what varies): delta_q = dX0/dq - f(X0, t0) dt0/dq."""
    r0, v0 = ic["r0"], ic["v0"]
    rr = np.sqrt(np.sum(r0**2, axis=1))
    a0 = -(pot.dV(rr) / rr)[:, None] * r0
    a0[:, 1] -= pulse.Ez(t0)
    n = t0.size
    T = np.zeros((n, 2, 4))
    T[:, 0, 0] = -v0[:, 0]
    T[:, 0, 1] = ic["dz0"][:, 0] - v0[:, 1]
    T[:, 0, 2] = -a0[:, 0]
    T[:, 0, 3] = ic["dv0z"][:, 0] - a0[:, 1]
    T[:, 1, 1] = ic["dz0"][:, 1]
    T[:, 1, 2] = 1.0
    T[:, 1, 3] = ic["dv0z"][:, 1]
    return T


def scts_ensemble(pulse: Sin2Pulse, Ip: float, n_traj: int, *, potential: Any = None, initial: str = "adk", exit: str = "field",
                  sampling: str = "sqrt", prefactor: bool = False, bound: str = "hydrogenic", order: int = 1,
                  coulomb_correction: bool = True, v_max: float = 1.5, polarizabilities: tuple[float, float] = (0.0, 0.0),
                  m: int = 0, rng: Optional[np.random.Generator] = None, rtol: float = 1e-8, atol: float = 1e-10,
                  r_far: Optional[float] = None, t_windows: Optional[Sequence[tuple[float, float]]] = None,
                  batch: int = 20000) -> dict[str, Any]:
    """An ensemble of ``n_traj`` SCTS orbits (module docstring).  ``initial`` "adk" (quasi-static; ``exit`` "field",
    "parabolic", with ``polarizabilities`` (alpha_N, alpha_I) and ``m``, or "etraj": eTraj.jl's ADK sampler, v1.0.0 with
    rate_prefix :Exp, the exit (I_p + v^2/2)/F and the rate exp(-2 (kappa^2 + v^2)^(3/2) / (3F)) without prefactor, v the
    transverse velocity) or "nonadiabatic" (the SFA saddle with the
    prefactor of ``bound`` and ``order`` and, with ``coulomb_correction``, the sub-barrier Coulomb factor).  Birth times
    are drawn with density proportional to w_t^beta, w_t = exp(-2 kappa^3 / 3F), and each transverse velocity
    component from a normal law of variance F / (2 beta kappa) (``sampling`` "sqrt": beta = 1/2, the SCTS paper's
    choice for coherent sums; "weight": beta = 1; "uniform": t0 uniform on the pulse or on the union of ``t_windows``,
    |v| < ``v_max``: importance sampling of a region of the initial conditions, such as the births of backscattered
    electrons); every estimator
    divides by the sampling density, so the choice changes only the variance.  ``prefactor`` (planar only) integrates
    two tangent vectors for the Jacobian and the Maslov index.  ``potential``: any input of :func:`as_central_potential`.

    Returns per orbit the birth time, start, final momentum ``p`` (planar (x, z) for linear polarization, else
    (x, y, z)), the phase, ``bound``, and the three bin weights of :func:`momentum_map`: ``weight`` (probability of the
    sample, classical), ``a_scts`` (sqrt(w) exp(i Phi) times the sample's measure) and, with ``prefactor``, ``a_sc``
    (the semiclassical amplitude times the measure)."""
    pot = as_central_potential(potential)
    rng = np.random.default_rng(0) if rng is None else rng
    kappa = math.sqrt(2.0 * Ip)
    n = int(n_traj)
    planar = float(pulse.ellipticity) == 0.0
    if not planar and (initial != "adk" or prefactor):
        raise ValueError("elliptical polarization: the quasi-static start ('adk') without prefactor")
    te = pulse.t_end
    tg = np.linspace(0.0, te, int(max(4000, 400 * float(pulse.n_cycles))) + 1)
    Fg = np.sqrt(pulse.Ez(tg) ** 2 + pulse.Ex(tg) ** 2)
    with np.errstate(divide="ignore", over="ignore"):
        wt = np.where(Fg > 0, np.exp(-2.0 * kappa**3 / (3.0 * np.where(Fg > 0, Fg, 1.0))), 0.0)
    nv = 1 if planar else 2
    if sampling in ("sqrt", "weight"):
        beta = 0.5 if sampling == "sqrt" else 1.0
        g = wt**beta
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(tg))])
        norm = cdf[-1]
        t0 = np.interp(rng.random(n) * norm, cdf, tg)
        rho = np.interp(t0, tg, g) / norm
        F0 = np.sqrt(pulse.Ez(t0) ** 2 + pulse.Ex(t0) ** 2)
        sd = np.sqrt(F0 / (2.0 * beta * kappa))
        v = rng.standard_normal((n, nv)) * sd[:, None]
        rho = rho * np.prod(np.exp(-0.5 * (v / sd[:, None]) ** 2) / (math.sqrt(2 * math.pi) * sd[:, None]), axis=1)
    elif sampling == "uniform":
        win = np.array([(0.0, te)] if t_windows is None else list(t_windows), float).reshape(-1, 2)
        lens = np.clip(win[:, 1], 0.0, te) - np.clip(win[:, 0], 0.0, te)
        if np.any(lens <= 0):
            raise ValueError("t_windows must be intervals inside the pulse")
        u = rng.random(n) * lens.sum()
        k = np.searchsorted(np.cumsum(lens), u, side="right")
        t0 = np.clip(win[k, 0], 0.0, te) + u - np.concatenate([[0.0], np.cumsum(lens)])[k]
        v = (2.0 * rng.random((n, nv)) - 1.0) * float(v_max)
        rho = np.full(n, 1.0 / (lens.sum() * (2.0 * float(v_max)) ** nv))
    else:
        raise ValueError("sampling must be 'sqrt', 'weight' or 'uniform'")
    keep = np.sqrt(pulse.Ez(t0) ** 2 + pulse.Ex(t0) ** 2) > 0
    if planar:
        vp = v[:, 0]
        if initial == "adk":
            ic = _initial_adk(pulse, Ip, t0, vp, exit, pot, m, polarizabilities)
        elif initial == "nonadiabatic":
            ic = _initial_nonadiabatic(pulse, Ip, t0, vp, pot, bound, order, coulomb_correction)
            keep &= ic["valid"]
        else:
            raise ValueError("initial must be 'adk' or 'nonadiabatic'")
        tang = _initial_tangents(pulse, pot, t0, ic) if prefactor else None
        mu = math.pi * np.abs(vp) / (n * rho)                     # ring measure per sample (folded, see momentum_map)
    else:
        E = np.stack([pulse.Ex(t0), np.zeros(n), pulse.Ez(t0)], axis=1)
        F0 = np.sqrt(np.sum(E**2, axis=1))
        Fh = E / F0[:, None]
        e1 = np.zeros((n, 3))
        e1[:, 1] = 1.0
        e2 = np.cross(Fh, e1)
        v2 = np.sum(v**2, axis=1)
        if exit == "field":
            re = Ip / F0
        elif exit == "etraj":
            re = (Ip + 0.5 * v2) / F0
        else:
            pe = parabolic_exit(F0, Ip, pot.inner_charge, m, *polarizabilities)
            re = np.where(np.isfinite(pe), pe, Ip / F0)
        w = (np.exp(-2.0 * (kappa**2 + v2) ** 1.5 / (3.0 * F0)) if exit == "etraj"
             else np.exp(-2.0 * kappa**3 / (3.0 * F0) - kappa * v2 / F0))
        ic = {"r0": -Fh * re[:, None], "v0": v[:, :1] * e1 + v[:, 1:] * e2, "rate": w, "amp0": np.sqrt(w / F0) * np.exp(1j * Ip * t0),
              "phase_exp": Ip * t0, "dpz_dt0": F0}
        tang = None
        mu = 1.0 / (n * rho)
    idx = np.nonzero(keep)[0]
    orb = run_orbits(pulse, pot, t0[idx], ic["r0"][idx], ic["v0"][idx], tangents=None if tang is None else tang[idx],
                     rtol=rtol, atol=atol, r_far=r_far, batch=batch)
    dim = 2 if planar else 3
    p = np.full((n, dim), np.nan)
    p[idx] = orb["p"]
    phase = np.full(n, np.nan)
    phase[idx] = orb["phase"]
    good = np.zeros(n, bool)
    good[idx] = orb["ok"] & ~orb["bound"]
    v0 = ic["v0"]
    # -v0.r0 (zero for the quasi-static start) and the exponent's real part
    phase_tot = ic["phase_exp"] - np.sum(v0 * ic["r0"], axis=1) * (initial == "adk") + phase
    rate = np.where(good, ic["rate"], 0.0)
    out: dict[str, Any] = {"t0": t0, "r0": ic["r0"], "v0": v0, "p": p, "phase": phase_tot, "good": good, "planar": planar,
                           "bound": np.isin(np.arange(n), idx[orb["bound"]]), "rho": rho, "n": n, "initial": initial,
                           "potential": pot.name, "Ip": float(Ip)}
    # the phase gradient d Phi / d p_f of the free asymptote, p t_f - r(t_f) + alpha(t_end) (exact for Z = 0): the
    # transport of each orbit's phase to the centre of its bin (momentum_map)
    grad = np.full((n, dim), np.nan)
    grad[idx] = orb["p"] * orb["t_final"][:, None] - orb["r_final"]
    grad[:, -1] += pulse.alpha_z(pulse.t_end)
    if not planar:
        grad[:, 0] += pulse.alpha_x(pulse.t_end)
    out["phase_gradient"] = grad
    if planar:
        dpz = np.abs(ic["dpz_dt0"])
        prob = np.where(good, np.abs(ic["amp0"]) ** 2, 0.0)          # per d^3 p'
        out["weight"] = prob * mu * dpz
        out["a_scts"] = np.where(good, np.sqrt(rate) * mu * np.exp(1j * np.nan_to_num(phase_tot)), 0.0)
        rmin = np.full(n, np.nan)
        rmin[idx] = orb["r_min"]
        out["r_min"] = rmin
        if prefactor:
            G = np.full((n, 2, 2), np.nan)
            G[idx] = orb["dp_dq"]
            det_pq = -ic["dpz_dt0"]                                 # det d(p'_x, p'_z)/d(t0, p_perp)
            J2 = np.linalg.det(np.nan_to_num(G)) / det_pq
            with np.errstate(divide="ignore", invalid="ignore"):
                J3 = J2 * p[:, 0] / ic["p_init"][:, 0]
            nu = np.zeros(n, int)
            nu[idx] = orb["nu_2d"] + orb["nu_axial"]
            amp = ic["amp0"] * np.exp(1j * np.nan_to_num(phase))
            ok3 = good & np.isfinite(J3) & (J3 != 0)
            out["a_sc"] = np.where(ok3, amp * np.sqrt(np.abs(np.where(ok3, J3, 1.0))) * np.exp(-0.5j * math.pi * nu) * mu * dpz, 0.0)
            out.update({"J3D": J3, "nu": nu, "dp_dq": G})
    else:
        out["weight"] = np.where(good, ic["rate"], 0.0) * mu
        out["a_scts"] = np.where(good, np.sqrt(np.where(good, ic["rate"], 0.0)) * mu * np.exp(1j * np.nan_to_num(phase_tot)), 0.0)
    return out


def momentum_map(ens: dict[str, Any], par_edges: Any, perp_edges: Any, *, mode: str = "incoherent", py_slice: Optional[float] = None,
                 transport: bool = False, coords: str = "cylindrical", r_min_cut: float = 0.0) -> dict[str, Any]:
    """Bin an ensemble of :func:`scts_ensemble` on (p_par, p_perp) (a.u.). Planar ensembles are folded (p_perp = |p_x|;
    an orbit and its mirror image each carry half the measure of the ring they represent) and divided by the ring volume
    2 pi p_perp dp_par dp_perp: the density per d^3p. ``coords="spherical"``: the edges are energies (a.u.) and angles
    from the polarization axis (rad), the bins rings of volume p dE 2 pi d(cos theta), and the map the density per dE
    dOmega (that of :func:`tdse3d.tsurff_spectrum`). ``mode``: "incoherent" (the classical density), "coherent" (the
    SCTS sum over the bin, |sum a|^2), "semiclassical" (with the prefactor; the ensemble needs ``prefactor=True``).
    ``transport`` moves the phase of each orbit to the bin centre with the gradient of its free asymptote
    (``phase_gradient``: exact without the ion's field, approximate within the Coulomb logarithm otherwise), which
    allows bins wider than 2 pi / (|p| T_pulse). 3D ensembles (elliptical polarization): bins in the polarization plane
    (p_par = p_z, p_perp = p_x, signed) with |p_y| < ``py_slice`` / 2. ``r_min_cut`` leaves out the orbits that pass
    closer to the nucleus (hard recollisions: in the semiclassical sum their large Jacobians put a whole cell of final
    momenta into one bin). Returns the ``map`` (n_par, n_perp), the bin centres and the counts."""
    keep = ens["good"] & np.all(np.isfinite(ens["p"]), axis=1)
    if r_min_cut > 0 and "r_min" in ens:
        keep &= np.nan_to_num(ens["r_min"], nan=np.inf) >= float(r_min_cut)
    if coords == "spherical":
        if not ens["planar"]:
            raise ValueError("energy-angle bins are for planar (linear polarization) ensembles")
        Ee, Ae = np.asarray(par_edges, float), np.asarray(perp_edges, float)
        p = ens["p"]
        good = keep
        pp = np.sqrt(np.sum(p[good] ** 2, axis=1))
        en, th = 0.5 * pp**2, np.arccos(np.clip(p[good, 1] / np.where(pp > 0, pp, 1.0), -1.0, 1.0))
        if mode not in ("incoherent", "coherent", "semiclassical"):
            raise ValueError("mode must be 'incoherent', 'coherent' or 'semiclassical'")
        if mode == "semiclassical" and "a_sc" not in ens:
            raise ValueError("the semiclassical map needs an ensemble with prefactor=True")
        val = ens[{"incoherent": "weight", "coherent": "a_scts", "semiclassical": "a_sc"}[mode]][good]
        Ec, Ac = 0.5 * (Ee[1:] + Ee[:-1]), 0.5 * (Ae[1:] + Ae[:-1])
        if transport and mode != "incoherent":
            ie = np.clip(np.searchsorted(Ee, en) - 1, 0, Ec.size - 1)
            ia = np.clip(np.searchsorted(Ae, th) - 1, 0, Ac.size - 1)
            pc = np.sqrt(2.0 * Ec[ie])
            dpar = pc * np.cos(Ac[ia]) - p[good, 1]
            dperp = pc * np.sin(Ac[ia]) - np.abs(p[good, 0])
            grad = ens["phase_gradient"][good]
            val = val * np.exp(1j * (grad[:, -1] * dpar + grad[:, 0] * dperp * np.sign(p[good, 0])))
        vol = np.outer(np.sqrt(2.0 * Ec) * np.diff(Ee), 2.0 * math.pi * np.abs(np.diff(np.cos(Ae))))
        counts, _, _ = np.histogram2d(en, th, [Ee, Ae])
        H_re, _, _ = np.histogram2d(en, th, [Ee, Ae], weights=np.real(val))
        if mode == "incoherent":
            mp = H_re / vol
        else:
            H_im, _, _ = np.histogram2d(en, th, [Ee, Ae], weights=np.imag(val))
            mp = np.abs(H_re + 1j * H_im) ** 2 / vol**2
        return {"map": mp * np.sqrt(2.0 * Ec)[:, None], "energy": Ec, "angle": Ac, "counts": counts, "mode": mode}
    pe = np.asarray(par_edges, float)
    qe = np.asarray(perp_edges, float)
    p = ens["p"]
    good = keep
    if ens["planar"]:
        par, perp = p[:, 1], np.abs(p[:, 0])
        vol_w = 1.0
    else:
        par, perp = p[:, 2], p[:, 0]
        if py_slice is None:
            raise ValueError("3D ensembles need py_slice (the width of the |p_y| slice)")
        good = good & (np.abs(p[:, 1]) < 0.5 * float(py_slice))
        vol_w = float(py_slice)
    sign_x = np.sign(p[good, 0]) if ens["planar"] else np.ones(int(good.sum()))
    grad = ens["phase_gradient"][good]
    par, perp = par[good], perp[good]
    if mode == "incoherent":
        val = ens["weight"][good]
    elif mode == "coherent":
        val = ens["a_scts"][good]
    elif mode == "semiclassical":
        if "a_sc" not in ens:
            raise ValueError("the semiclassical map needs an ensemble with prefactor=True")
        val = ens["a_sc"][good]
    else:
        raise ValueError("mode must be 'incoherent', 'coherent' or 'semiclassical'")
    if transport and mode != "incoherent":
        ip = np.clip(np.searchsorted(pe, par) - 1, 0, pe.size - 2)
        iq = np.clip(np.searchsorted(qe, perp) - 1, 0, qe.size - 2)
        dpar = 0.5 * (pe[ip] + pe[ip + 1]) - par
        dperp = 0.5 * (qe[iq] + qe[iq + 1]) - perp
        # planar orbits: the folded p_perp = |p_x|, so the shift of p_x carries the sign of p_x
        val = val * np.exp(1j * (grad[:, -1] * dpar + grad[:, 0] * dperp * sign_x))
    H_re, _, _ = np.histogram2d(par, perp, [pe, qe], weights=np.real(val))
    counts, _, _ = np.histogram2d(par, perp, [pe, qe])
    pc, qc = 0.5 * (pe[1:] + pe[:-1]), 0.5 * (qe[1:] + qe[:-1])
    vol = np.outer(np.diff(pe), np.diff(qe)) * (2.0 * math.pi * np.abs(qc)[None, :] if ens["planar"] else vol_w)
    if mode == "incoherent":
        mp = H_re / vol
    else:
        H_im, _, _ = np.histogram2d(par, perp, [pe, qe], weights=np.imag(val))
        mp = np.abs(H_re + 1j * H_im) ** 2 / vol**2
    return {"map": mp, "p_par": pc, "p_perp": qc, "counts": counts, "mode": mode}


# ------------------------------------------------------------------------------------------ Coulomb quantum orbits
def orbit_type(z0: Any, p_par_f: Any, p0_perp: Any, p_perp_f: Any) -> np.ndarray:
    """The orbit types of Maxwell et al. (2017), Sec. III B: 1 (z0 p_f,par > 0, p'_perp p_f,perp > 0), 2 (z0 p_f,par < 0,
    p'_perp p_f,perp > 0), 3 (z0 p_f,par < 0, p'_perp p_f,perp < 0), 4 (z0 p_f,par > 0, p'_perp p_f,perp < 0)."""
    same_side = np.asarray(z0) * np.asarray(p_par_f) > 0
    same_perp = np.asarray(p0_perp) * np.asarray(p_perp_f) > 0
    return np.where(same_side, np.where(same_perp, 1, 4), np.where(same_perp, 2, 3)).astype(int)


def _orbit_starts(pulse: Sin2Pulse, Ip: float, pot: CentralPotential, t0: np.ndarray, pp: np.ndarray, bound: str, order: int,
                  coulomb: bool, omega_tau_max: float, tangents: bool) -> dict[str, Any]:
    """Nonadiabatic starts with their complex amplitude D exp(i S_tun) (exp(i C)) and, optionally, tangent vectors."""
    ic = _initial_nonadiabatic(pulse, Ip, t0, pp, pot, bound, order, coulomb) if tangents else None
    if ic is None:
        sd = tunnel_saddles(pulse, t0, pp, Ip, omega_tau_max=omega_tau_max)
        return {"r0": np.stack([np.zeros_like(t0), sd["z0"]], axis=1), "v0": sd["v0"], "valid": sd["valid"]}
    ic["tangents"] = _initial_tangents(pulse, pot, t0, ic)
    return ic


def coulomb_quantum_orbits(pulse: Sin2Pulse, Ip: float, p_par: Any, p_perp: Any, *, potential: Any = None,
                           bound: str = "hydrogenic", order: int = 1, coulomb_correction: bool = True,
                           n_t0: int = 40, n_pperp: int = 48, pperp_max: Optional[float] = None, newton_tol: float = 1e-9,
                           max_newton: int = 30, rtol: float = 1e-10, atol: float = 1e-12, omega_tau_max: float = 2.5,
                           r_far: Optional[float] = None, families: Optional[Sequence[int]] = None,
                           r_min_cut: float = 0.0, caustics: str = "spa", pair_cells: float = 3.0,
                           seed_check: bool = False, seed_refine: float = 1.5, seed_rtol: float = 1e-3) -> dict[str, Any]:
    """The Coulomb quantum orbits of the final momenta (``p_par``, ``p_perp`` > 0; a.u., broadcast together) and their
    coherent sum M (module docstring; the phase convention of :func:`sfa_saddle_amplitudes`, which it equals for Z = 0).

    For every half-cycle family (or those listed in ``families``) the forward map (t0, p'_perp) -> p_inf is computed on
    an ``n_t0`` x ``n_pperp`` grid (|p'_perp| <= ``pperp_max``, default 1.5 max p_perp + 0.5); every grid cell whose
    image contains a target seeds a damped Newton iteration with the Jacobian of the tangent vectors, converged to
    |p_inf - p_f| < ``newton_tol`` (a seed whose residual has not halved in six iterations is dropped).  Orbits that
    pass closer to the nucleus than ``r_min_cut`` (hard recollisions, the rescattering of the plateau, which the
    quantum-orbit papers leave out) are not followed (cells whose corners all come that close) and not kept.  Returns
    ``M`` and the orbits as flat arrays: ``target`` index, ``family``,
    ``type`` (:func:`orbit_type`), ``t_s``, the initial momentum ``p0`` (p'_perp, p'_par), the exit ``z0``, ``J3D``,
    the Maslov index ``nu``, the closest approach ``r_min``, the ``amplitude`` and the Newton residual, and the complex ``action`` (the sub-barrier action plus the real-time phase) and the ``prefactor``
    (``amplitude = prefactor exp(i action)``).

    ``caustics="uniform"`` replaces every fold pair of orbits by its uniform (Airy) sum, :func:`uniform_caustic_sum`,
    where the stationary-phase sum diverges as |J| -> 0; ``M_spa`` keeps the plain sum and ``caustic_pairs`` the pairs.
    ``"spa"`` (the default) is the stationary-phase sum.

    The search finds only the orbits whose start cells map around their target, so the seed grid must resolve the
    forward map.  For slow electrons, which pass near the ion where the map folds and stretches, a coarse grid misses
    orbits without any other sign: for hydrogen at 800 nm, 1e14 W/cm^2, 4 cycles (``r_min_cut=1``), along
    ``p_perp = 0.15`` a.u., grids of 24 x 24 and 40 x 48 starts find different orbits for |p_par| < 0.65 a.u. (|M|^2
    differs by up to a factor of about 3) and identical ones beyond, while ``converged_fraction`` and the Newton
    residuals look the same.  40 x 48 starts do not resolve it either: a grid of 60 x 72 changes |M|^2 by up to 1.8
    times at |p_par| <= 0.5 a.u., and on the stored hydrogen map of the TDCIS, UPPE and orbit runs (40 x 48 starts) 208 of
    336 momenta, carrying 46 % of the yield, are flagged, while the map's measures move by at most 0.015.
    ``seed_check=True`` repeats the search on a grid refined by ``seed_refine`` in both directions and returns, per momentum, ``seed_converged`` (the same number of orbits and
    |M - M_refined| <= ``seed_rtol`` |M_refined|), ``seed_change``, ``n_orbits``, ``n_orbits_refined`` and
    ``M_refined``; it costs a second, larger search."""
    if caustics not in ("spa", "uniform"):
        raise ValueError("caustics must be 'spa' or 'uniform'")
    if seed_check:
        kw = dict(potential=potential, bound=bound, order=order, coulomb_correction=coulomb_correction, pperp_max=pperp_max,
                  newton_tol=newton_tol, max_newton=max_newton, rtol=rtol, atol=atol, omega_tau_max=omega_tau_max, r_far=r_far,
                  families=families, r_min_cut=r_min_cut, caustics=caustics, pair_cells=pair_cells)
        res = coulomb_quantum_orbits(pulse, Ip, p_par, p_perp, n_t0=n_t0, n_pperp=n_pperp, **kw)
        fine = coulomb_quantum_orbits(pulse, Ip, p_par, p_perp, n_t0=int(math.ceil(n_t0 * seed_refine)),
                                      n_pperp=int(math.ceil(n_pperp * seed_refine)), **kw)
        shape_ = np.shape(res["M"])
        size = int(np.prod(shape_)) if shape_ else 1
        n_c = np.bincount(np.asarray(res["target"], int), minlength=size)
        n_f = np.bincount(np.asarray(fine["target"], int), minlength=size)
        Mc, Mf = np.ravel(res["M"]), np.ravel(fine["M"])
        change = np.abs(Mc - Mf) / np.maximum(np.abs(Mf), 1e-300)
        res.update(seed_converged=((n_c == n_f) & (change <= seed_rtol)).reshape(shape_), seed_change=change.reshape(shape_),
                   n_orbits=n_c.reshape(shape_), n_orbits_refined=n_f.reshape(shape_), M_refined=fine["M"])
        return res
    pot = as_central_potential(potential)
    pz_t, px_t = np.broadcast_arrays(np.asarray(p_par, float), np.asarray(p_perp, float))
    shape = pz_t.shape
    pz_t, px_t = pz_t.ravel(), px_t.ravel()
    if np.any(px_t <= 0):
        raise ValueError("p_perp must be positive (on the axis the azimuthal Jacobian is 0/0; use a small p_perp)")
    fams = half_cycle_families(pulse, Ip, omega_tau_max=omega_tau_max)
    use = range(len(fams)) if families is None else [int(f) for f in families]
    pmax = float(1.5 * px_t.max() + 0.5) if pperp_max is None else float(pperp_max)
    seeds_t, seeds_f, seeds_q = [], [], []
    for h in use:
        fam = fams[h]
        tg = np.linspace(fam["t_lo"], fam["t_hi"], int(n_t0))
        qg = np.linspace(-pmax, pmax, int(n_pperp))
        T0, QP = np.meshgrid(tg, qg, indexing="ij")
        st = _orbit_starts(pulse, Ip, pot, T0.ravel(), QP.ravel(), bound, order, coulomb_correction, omega_tau_max, False)
        okv = st["valid"]
        pf = np.full((T0.size, 2), np.nan)
        if okv.any():
            fw = run_orbits(pulse, pot, T0.ravel()[okv], st["r0"][okv], st["v0"][okv], rtol=1e-7, atol=1e-9)
            hard = fw["r_min"] < r_min_cut if r_min_cut > 0 else np.zeros(fw["r_min"].size, bool)
            pf[okv] = np.where((fw["ok"] & ~fw["bound"] & ~hard)[:, None], fw["p"], np.nan)
        P = pf.reshape(T0.shape + (2,))
        # cells -> two triangles; the targets inside each (barycentric coordinates in final-momentum space)
        tri = []
        for (a, b, c) in (((0, 0), (1, 0), (0, 1)), ((1, 1), (0, 1), (1, 0))):
            ia, ja = slice(a[0], P.shape[0] - 1 + a[0]), slice(a[1], P.shape[1] - 1 + a[1])
            ib, jb = slice(b[0], P.shape[0] - 1 + b[0]), slice(b[1], P.shape[1] - 1 + b[1])
            ic_, jc = slice(c[0], P.shape[0] - 1 + c[0]), slice(c[1], P.shape[1] - 1 + c[1])
            tri.append((P[ia, ja].reshape(-1, 2), P[ib, jb].reshape(-1, 2), P[ic_, jc].reshape(-1, 2),
                        np.stack([T0[ia, ja].ravel(), QP[ia, ja].ravel()], 1), np.stack([T0[ib, jb].ravel(), QP[ib, jb].ravel()], 1),
                        np.stack([T0[ic_, jc].ravel(), QP[ic_, jc].ravel()], 1)))
        X = np.stack([px_t, pz_t], axis=1)
        for A_, B_, C_, qa, qb, qc in tri:
            fin = np.all(np.isfinite(A_) & np.isfinite(B_) & np.isfinite(C_), axis=1)
            A_, B_, C_, qa, qb, qc = A_[fin], B_[fin], C_[fin], qa[fin], qb[fin], qc[fin]
            if not len(A_):
                continue
            u, w = B_ - A_, C_ - A_
            det = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
            nz = np.abs(det) > 1e-300
            for i0 in range(0, X.shape[0], 256):
                d = X[i0:i0 + 256, None, :] - A_[None, :, :]
                with np.errstate(divide="ignore", invalid="ignore"):
                    l1 = (d[..., 0] * w[None, :, 1] - d[..., 1] * w[None, :, 0]) / det[None, :]
                    l2 = (u[None, :, 0] * d[..., 1] - u[None, :, 1] * d[..., 0]) / det[None, :]
                inside = nz[None, :] & (l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)
                it, ic2 = np.nonzero(inside)
                if it.size:
                    q = (1 - l1[it, ic2] - l2[it, ic2])[:, None] * qa[ic2] + l1[it, ic2][:, None] * qb[ic2] + l2[it, ic2][:, None] * qc[ic2]
                    seeds_t.append(i0 + it)
                    seeds_f.append(np.full(it.size, h))
                    seeds_q.append(q)
    out_keys = ("target", "family", "type", "t_s", "p0", "z0", "J3D", "nu", "r_min", "amplitude", "residual")
    if not seeds_t:
        empty = {k: np.zeros(0) for k in out_keys}
        return {"M": np.zeros(shape, complex), "families": fams, **empty}
    tgt = np.concatenate(seeds_t)
    fam_i = np.concatenate(seeds_f)
    q = np.concatenate(seeds_q)
    ns = tgt.size
    t_lo = np.array([fams[h]["t_lo"] for h in fam_i])
    t_hi = np.array([fams[h]["t_hi"] for h in fam_i])
    active = np.ones(ns, bool)
    conv = np.zeros(ns, bool)
    R: dict[str, np.ndarray] = {"t_s": np.zeros(ns, complex), "p0": np.zeros((ns, 2)), "z0": np.zeros(ns), "p": np.zeros((ns, 2)),
                                "G": np.zeros((ns, 2, 2)), "dpz": np.zeros(ns), "nu": np.zeros(ns, int), "r_min": np.zeros(ns),
                                "amp0": np.zeros(ns, complex), "phase": np.zeros(ns), "res": np.zeros(ns), "S": np.zeros(ns, complex)}
    best = np.full(ns, np.inf)
    stall = np.zeros(ns, int)
    for _ in range(int(max_newton)):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        st = _orbit_starts(pulse, Ip, pot, q[idx, 0], q[idx, 1], bound, order, coulomb_correction, omega_tau_max, True)
        orb = run_orbits(pulse, pot, q[idx, 0], st["r0"], st["v0"], tangents=st["tangents"], rtol=rtol, atol=atol, r_far=r_far)
        res = orb["p"] - np.stack([px_t[tgt[idx]], pz_t[tgt[idx]]], axis=1)
        good = st["valid"] & orb["ok"] & ~orb["bound"] & np.all(np.isfinite(res), axis=1)
        if r_min_cut > 0:
            good &= orb["r_min"] >= r_min_cut
        err = np.max(np.abs(np.nan_to_num(res, nan=np.inf)), axis=1)
        better = err < 0.5 * best[idx]
        stall[idx] = np.where(better, 0, stall[idx] + 1)
        best[idx] = np.where(better, err, best[idx])
        good &= stall[idx] < 6
        done = good & (err < newton_tol)
        if done.any():
            d_, j_ = idx[done], done
            R["t_s"][d_], R["p0"][d_], R["z0"][d_] = st["t_s"][j_], st["p_init"][j_], st["r0"][j_, 1]
            R["p"][d_], R["G"][d_], R["dpz"][d_] = orb["p"][j_], orb["dp_dq"][j_], st["dpz_dt0"][j_]
            R["nu"][d_], R["r_min"][d_] = orb["nu_2d"][j_] + orb["nu_axial"][j_], orb["r_min"][j_]
            R["amp0"][d_], R["phase"][d_], R["res"][d_] = st["amp0"][j_], orb["phase"][j_], err[j_]
            R["S"][d_] = st["action"][j_]
        conv[idx[done]] = True
        active[idx[done | ~good]] = False
        step = good & ~done
        if not step.any():
            break
        G = orb["dp_dq"][step]
        r_ = res[step]
        det = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] * G[:, 1, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            dq = -np.stack([G[:, 1, 1] * r_[:, 0] - G[:, 0, 1] * r_[:, 1], -G[:, 1, 0] * r_[:, 0] + G[:, 0, 0] * r_[:, 1]], axis=1) / det[:, None]
        ii = idx[step]
        span = t_hi[ii] - t_lo[ii]
        sc = np.maximum(1.0, np.maximum(np.abs(dq[:, 0]) / (0.05 * span), np.abs(dq[:, 1]) / 0.2))
        newq = q[ii] + dq / sc[:, None]
        fin = np.all(np.isfinite(newq), axis=1)
        active[ii[~fin]] = False
        newq[:, 0] = np.clip(newq[:, 0], t_lo[ii], t_hi[ii])
        q[ii[fin]] = newq[fin]
    ids = np.nonzero(conv)[0]
    if ids.size == 0:
        empty = {k: np.zeros(0) for k in out_keys}
        return {"M": np.zeros(shape, complex), "families": fams, **empty}
    # one orbit per (target, family, converged start)
    key = np.stack([tgt[ids], fam_i[ids], np.round(q[ids, 0], 6), np.round(q[ids, 1], 7)], axis=1)
    _, first = np.unique(key, axis=0, return_index=True)
    ids = ids[np.sort(first)]
    p0, pf = R["p0"][ids], R["p"][ids]                            # (p'_perp, p'_par), (p_perp, p_par)
    J2 = np.linalg.det(R["G"][ids]) / (-R["dpz"][ids])            # det d(p'_x, p'_z)/d(t0, p_perp) = -dp'_z/dt0
    J3 = J2 * pf[:, 0] / p0[:, 0]
    nu = R["nu"][ids]
    amp = R["amp0"][ids] * np.exp(1j * R["phase"][ids]) / np.sqrt(np.abs(J3)) * np.exp(-0.5j * math.pi * nu)
    action = R["S"][ids] + R["phase"][ids]
    tg_ = tgt[ids]
    M = np.zeros(pz_t.size, complex)
    np.add.at(M, tg_, amp)
    out = {"M": M.reshape(shape), "target": tg_, "family": fam_i[ids], "type": orbit_type(R["z0"][ids], pf[:, 1], p0[:, 0], pf[:, 0]),
           "t_s": R["t_s"][ids], "p0": p0, "z0": R["z0"][ids], "J3D": J3, "nu": nu, "r_min": R["r_min"][ids],
           "amplitude": amp, "action": action, "prefactor": amp * np.exp(-1j * action), "residual": R["res"][ids],
           "families": fams, "n_seeds": int(ns), "converged_fraction": float(conv.mean())}
    if caustics == "uniform":
        cells = {h: ((fams[h]["t_hi"] - fams[h]["t_lo"]) / max(int(n_t0) - 1, 1), 2 * pmax / max(int(n_pperp) - 1, 1)) for h in use}
        u = uniform_caustic_sum(out, pz_t.size, cells, pair_cells=pair_cells)
        out.update(M_spa=out["M"], M=u["M"].reshape(shape), caustic_pairs=u["pairs"])
    return out


def uniform_caustic_sum(orbits: dict[str, Any], n_targets: int, cells: dict[int, tuple[float, float]], *,
                        pair_cells: float = 3.0) -> dict[str, Any]:
    """The coherent sum of :func:`coulomb_quantum_orbits` with its fold pairs replaced by the uniform (Airy) sum of
    :func:`~ultrafastq.semiclassical.saddles.uniform_pair`.

    Where the final-momentum map folds, two orbits of one half-cycle family coalesce: their Jacobians J3D go to zero
    with opposite signs, their Maslov indices differ by one and their actions approach each other, and the
    stationary-phase sum diverges as |J|^-1/2.  A pair is two orbits of the same target, family and type with J3D of
    opposite signs, Maslov indices one apart and starts (Re t_s, p'_perp) within ``pair_cells`` cells of the forward
    grid (``cells[family]`` = (dt0, dp'_perp)); orbits are paired greedily by increasing |Re of the action difference|.
    The pair's contributions C = g exp(i phi) (phi the complex ``action``, g the ``prefactor``) are mapped onto the Airy
    normal form with phi_+ the smaller real action: I = sqrt(pi) exp(iA) [zeta^(1/4) (P_+ + P_-) Ai(-zeta) -
    i zeta^(-1/4) (P_+ - P_-) Ai'(-zeta)], P_+ = g_+ exp(-i pi/4), P_- = g_- exp(i pi/4), (4/3) zeta^(3/2) = phi_- -
    phi_+ (principal branches), which returns C_+ + C_- when the orbits are far apart and stays finite at the
    coalescence.  It needs g_-/g_+ to carry the phase -pi/2 of one more focal point (the Maslov index of the
    larger-action orbit one higher); a pair whose indices run the other way keeps its stationary-phase sum and is
    reported (``maslov_order`` False).  Only the bright side of a caustic is covered: beyond it the real orbits are
    gone and the evanescent Airy tail, carried by complex orbits, is not added.

    Returns ``M`` (n_targets,), ``pairs`` (per pair: the two orbit indices, the target, zeta, the uniform sum, the
    stationary-phase sum and ``maslov_order``) and ``n_pairs``."""
    from ..semiclassical.saddles import _pair_formula
    tgt, fam, typ = (np.asarray(orbits[k]) for k in ("target", "family", "type"))
    J, nu = np.asarray(orbits["J3D"], float), np.asarray(orbits["nu"], int)
    phi, g, amp = (np.asarray(orbits[k], complex) for k in ("action", "prefactor", "amplitude"))
    t0, pp = np.real(np.asarray(orbits["t_s"])), np.asarray(orbits["p0"], float)[:, 0]
    M = np.zeros(int(n_targets), complex)
    np.add.at(M, tgt, amp)
    cand = []
    order = np.lexsort((typ, fam, tgt))
    keys = np.stack([tgt[order], fam[order], typ[order]], axis=1)
    start = 0
    for i in range(1, order.size + 1):
        if i < order.size and np.array_equal(keys[i], keys[start]):
            continue
        grp = order[start:i]
        start = i
        if grp.size < 2:
            continue
        for ia in range(grp.size):
            for ib in range(ia + 1, grp.size):
                a, b = int(grp[ia]), int(grp[ib])
                if J[a] * J[b] >= 0 or abs(int(nu[a]) - int(nu[b])) != 1:
                    continue
                dt0, dpp = cells[int(fam[a])]
                if abs(t0[a] - t0[b]) > pair_cells * dt0 or abs(pp[a] - pp[b]) > pair_cells * dpp:
                    continue
                cand.append((abs(float(np.real(phi[a] - phi[b]))), a, b))
    used = np.zeros(tgt.size, bool)
    pairs = []
    for _, a, b in sorted(cand):
        if used[a] or used[b]:
            continue
        used[a] = used[b] = True
        lo, hi = (a, b) if np.real(phi[a]) <= np.real(phi[b]) else (b, a)
        ok = int(nu[hi]) == int(nu[lo]) + 1
        spa = amp[a] + amp[b]
        zeta = complex(np.exp((2.0 / 3.0) * np.log(0.75 * (phi[hi] - phi[lo])))) if phi[hi] != phi[lo] else 0j
        quarter = complex(np.exp(0.25 * np.log(zeta))) if zeta != 0 else 0j
        uni = _pair_formula(g[lo], g[hi], phi[lo], phi[hi], zeta, quarter) if (ok and zeta != 0) else spa
        M[tgt[a]] += uni - spa
        pairs.append({"orbits": (int(lo), int(hi)), "target": int(tgt[a]), "family": int(fam[a]), "type": int(typ[a]),
                      "zeta": zeta, "uniform": complex(uni), "spa": complex(spa), "maslov_order": bool(ok)})
    return {"M": M, "pairs": pairs, "n_pairs": len(pairs)}
