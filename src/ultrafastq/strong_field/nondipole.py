# SPDX-License-Identifier: MIT
"""Direct photoelectrons beyond the dipole approximation: the strong-field approximation with the first-order nondipole
vector potential.

**Field and conventions.**  Atomic units, electron charge -1.  The laser propagates along +z and is polarized in the
x-y plane: A = A(eta), eta = t - z/c, E = -dA/dt, B = z^ x E / c.  The final momentum p = (p_x, p_y, p_z) is measured
after the pulse (A = 0 there).  :class:`PlaneWavePulse` holds A as a sum of complex exponentials, A(eta) = sum_k a_k
exp(i w_k eta), so that A, its integrals alpha = int A and beta = int A.A, and the field continue in closed form to the
complex times of the saddle points; its constructors give sin^2 pulses (defined by A or, as
:class:`ultrafastq.tdse3d.polarized.PolarizedPulse`, by the field) and monochromatic fields of any ellipticity, with the
convention of ``PolarizedPulse``: the components are divided by sqrt(1 + eps^2), so that the amplitude is the peak value
of a linearly polarized field of the same intensity (for circular polarization |A| = A0 / sqrt(2) and I = 2 omega^2 |A|^2,
the convention of :mod:`~ultrafastq.strong_field.radiation_pressure`).

**The nondipole Volkov wave.**  H = (p + A(t - z/c))^2 / 2 + V(r) without V has the Volkov solutions
exp(i p.r - i p^2 t/2 - i int^(t - z/c) [p_perp.A + A^2/2] / (1 - p_z/c)) (a term of order 1/c^2 neglected), whose
kinetic momentum near the atom is, to first order in 1/c,

    v(t) = (p_perp + A(t), p_z + [p_perp.A(t) + A(t)^2 / 2] / c)

(the light-front momentum v^2/2 - c v_z is conserved: the magnetic drift).  The phase of the SFA integrand is the
action of the electron that ends with momentum p,

    S(t) = int^t [v^2/2 + I_p] = (p^2/2 + I_p) t + (1 + p_z/c) [p_perp.alpha(t) + beta(t)/2]

(first order in 1/c; c = inf is the dipole SFA), and the saddle-point equation dS/dt = 0 reads

    (p_perp + A(t_s))^2 + p_z^2 + kappa^2 + (2 p_z / c) [p_perp.A(t_s) + A(t_s)^2 / 2] = 0,      kappa = sqrt(2 I_p).

Every term of dS/dt is an exponential of t, so for commensurate frequencies (sin^2 pulses of an integer number of
cycles, monochromatic fields) it is a polynomial in z = exp(i w_0 t), and all its zeros come from one companion-matrix
eigenvalue problem (refined by Newton's method); otherwise Newton's method starts from a grid of real times.  The saddles
with Im t_s > 0 and Re t_s inside the pulse (or the given window) contribute.

**Amplitude.**  For a short-range s state, psi_0 = sqrt(kappa / 2 pi) exp(-kappa r) / r, the matrix element of the SFA
in the form M = -i int dt <psi_p^V(t)|V|psi_0(t)> does not depend on the momentum ((V psi_0)~ = -sqrt(kappa) / (2 pi)),
the same in every gauge (Gribakin and Kuchiev, Phys. Rev. A 55, 3760 (1997)), and the stationary-phase evaluation gives

    M(p) = i sqrt(kappa / (2 pi)) sum_s [-i S''(t_s)]^(-(1 + nu)/2) exp(i S(t_s)),     S'' = (1 + p_z/c) (p_perp + A).dA/dt,

with nu = 0 (principal branch: the contour passes each saddle from left to right) and d^3P/dp^3 = |M|^2. ``nu`` > 0 is
the prefactor of a bound state with the Coulomb tail (kappa r)^(nu - 1) exp(-kappa r) (nu = Z / kappa), whose pole the
stationary phase takes in the way of Gribakin and Kuchiev; the normalization is then fixed only up to a constant
independent of p and of the field. The Coulomb interaction of the continuum electron is not included (the
Coulomb orbits of ``strong_field.orbits`` include it).

**What the references predict, and what this module checks** (the tests and the level atoms/nondipole):

* Klaiber, Yakaboylu and Hatsagortsyan, Phys. Rev. A 87, 023417 (2013) (part I) is the Coulomb-corrected SFA in the
  *dipole* approximation, linear polarization: its saddle sin(omega t_s) = -p_E/A0 + i sqrt(gamma^2 + p_perp^2 / A0^2)
  (Eq. 11) and its negative-ion rate (Eq. 15, sqrt(3/pi) F^(3/2) / (2 kappa^(5/2)) exp(-2 kappa^3 / 3F), the cycle
  average of the static rate F / (2 kappa) exp(-2 kappa^3 / 3F) of the zero-range s state) are the c -> inf limit here;
  it says nothing about the propagation direction.  The nondipole offset is in part II (Phys. Rev. A 87, 023418 (2013),
  the text after Eq. 74): for linear polarization the distribution peaks at p_E = 0, p_k = I_p / (3c), on the ridge
  p_k = I_p/(3c) + p_E^2 / (2c) (1 + I_p / (3c^2)), the sub-barrier momentum of Klaiber, Yakaboylu, Bauke,
  Hatsagortsyan and Keitel, Phys. Rev. Lett. 110, 153004 (2013).
* Chelkowski, Bandrauk and Corkum, Phys. Rev. Lett. 113, 263005 (2014) fit their nondipole SFA (circular polarization,
  Ne at 800 nm, Ar at 1400 nm, 15 fs Gaussian pulses) with <p_z> = <E>/c + 0.3 I_p/c (Eqs. 2 and 21): the mean over
  the distribution, with a fitted 0.3 rather than 1/3; for one-photon ionization <p_z> = (8/5) E/c (Eq. 13).
* For circular polarization (monochromatic, |A| = A) the exponent of this module has the closed form
  Im S = (B/omega)(X y - sinh y), B = (1 + p_z/c) p A, X = cosh y = (p^2 + p_z^2 + kappa^2 + (1 + p_z/c) A^2) / (2 B),
  whose longitudinal maximum at transverse momentum p is p_z = [p A sinh(y)/y - A^2/2] / c to first order in 1/c
  (:func:`circular_ridge_exponent`).  At p = A, y = 2 arcsinh(gamma/2) (gamma = kappa / A) and
  p_z = A^2/(2c) + (I_p/(3c)) (1 - gamma^2/30 + O(gamma^4)): the coherent law A^2/(2c) + I_p/(3c) of
  :func:`~ultrafastq.strong_field.radiation_pressure.radiation_pressure_coherent` in the tunnelling limit.  The radial
  maximum, however, lies at p = A sinh(y)/y (the nonadiabatic exit velocity kappa^2 / (6A) of circular polarization; Ni, Saalmann and Rost, Phys. Rev. A 97, 013426 (2018), Eq. A14), p^2 = A^2 + 2 I_p / 3 + O(gamma^2 I_p), where
  p_z = p^2/(2c) + I_p/(3c) = A^2/(2c) + 2 I_p/(3c): the form <E>/c + I_p/(3c) of the references holds along the ridge
  with the electron's own energy, and the ring |p_perp| = A carries the coherent law.
* For linear polarization (A = A0 sin(omega t) x^) at p_x = p_y = 0, the exponent's maximum is
  p_z = (A0^2 / c) [sinh(2x) / (8x) - 1/4], sinh x = gamma (:func:`linear_offset_exponent`), that is
  (I_p/(3c)) (1 - 2 gamma^2 / 15 + O(gamma^4)): Klaiber et al.'s I_p / (3c) in the tunnelling limit.
* The prefactor moves these maxima by a relative amount of order F / kappa^3: at the exponent's maximum Im t_s is
  stationary in p_z, so only the explicit 1/c of S'' acts, and the maximum moves by -(1 + nu) F / (3 kappa c) for both
  polarizations (:func:`prefactor_shift`), that is by -2 (1 + nu) F / kappa^3 times I_p/(3c).
* The maximum of the first-order action also contains terms of second order in 1/c: for circular polarization they
  move it by -A^2 (A^2 + 2 kappa^2) / (24 c^3), a fraction A^4 / (4 c^2 kappa^2) of I_p/(3c) (1 % for hydrogen at
  gamma = 0.2 and c = 137; the offset itself once A > sqrt(2 c kappa)).  The tunnelling-limit statements are statements
  about the coefficient of 1/c (checked at large c), the limits taken in that order: first 1/c, then gamma.

**Closed-form checks** (tests): with c = inf the saddle times, actions, second derivatives and amplitudes of monochromatic
circular and linear fields equal their closed forms, and at finite c the closed forms with the 1/c terms; the amplitude
of a sin^2 pulse converges to the dipole one as 1/c; the longitudinal maxima equal the closed forms above and tend to
the light-front values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .radiation_pressure import C_LIGHT

__all__ = ["PlaneWavePulse", "SaddleSet", "saddle_points", "direct_amplitude", "momentum_distribution",
           "log_density_gradient", "longitudinal_peak", "radial_peak", "distribution_peak", "sub_barrier_offset",
           "light_front_ridge", "circular_ridge_exponent", "linear_offset_exponent", "prefactor_shift",
           "light_front_moments", "C_LIGHT", "sfa_photon_momentum_share"]


def _inv_c(c: Optional[float]) -> float:
    if c is None or not np.isfinite(c):
        return 0.0
    if c <= 0:
        raise ValueError("c must be positive (None or inf for the dipole approximation)")
    return 1.0 / float(c)


# ----------------------------------------------------------------------------------------------------------- pulses
class PlaneWavePulse:
    """A(eta) = sum_k a_k exp(i w_k eta) in the x-y plane (eta = t - z/c), with the coefficients a_k (complex 2-vectors)
    closed under conjugation (w -> -w, a -> conj a) so that A is real for real eta.  ``support`` = (t_start, t_end) is
    where the pulse acts (A = 0 outside for real times; infinite for a monochromatic field), ``t_ref`` the lower limit of
    alpha = int A and beta = int A.A, ``omega`` the carrier and ``base_frequency`` w_0 a frequency of which every w_k is
    an integer multiple (None if there is none: the saddles then come from Newton's method).  All methods continue
    analytically to complex times."""

    def __init__(self, frequencies: Sequence[float] | np.ndarray, coefficients: np.ndarray, *, omega: float,
                 support: tuple = (-math.inf, math.inf), t_ref: float = 0.0, base_frequency: Optional[float] = None,
                 label: str = "") -> None:
        w = np.atleast_1d(np.asarray(frequencies, float))
        a = np.asarray(coefficients, complex).reshape(w.size, 2)
        uw, inv = np.unique(np.round(w, 12), return_inverse=True)
        a_sum = np.zeros((uw.size, 2), complex)
        np.add.at(a_sum, inv, a)
        keep = np.max(np.abs(a_sum), axis=1) > 0
        self.w, self.a = uw[keep], a_sum[keep]
        for wk, ak in zip(self.w, self.a):                       # A real on the real axis
            j = np.nonzero(np.abs(self.w + wk) < 1e-12 * max(1.0, abs(wk)))[0]
            if j.size != 1 or np.max(np.abs(self.a[j[0]] - np.conj(ak))) > 1e-12 * max(1.0, float(np.max(np.abs(ak)))):
                raise ValueError("the coefficients must come in conjugate pairs (w, a), (-w, conj a)")
        W = (self.w[:, None] + self.w[None, :]).ravel()
        Q = np.einsum("jc,kc->jk", self.a, self.a).ravel()          # a_j . a_k (no conjugation)
        uW, invW = np.unique(np.round(W, 12), return_inverse=True)
        q = np.zeros(uW.size, complex)
        np.add.at(q, invW, Q)
        scale = float(np.max(np.abs(self.a))) ** 2
        keep2 = np.abs(q) > 1e-14 * scale                            # e.g. the carrier terms of circular polarization
        self.w2, self.q2 = uW[keep2], q[keep2]
        self.omega = float(omega)
        self.support = (float(support[0]), float(support[1]))
        self.t_ref = float(t_ref)
        self.label = label
        self.base_frequency = None if base_frequency is None else float(base_frequency)
        if self.base_frequency is not None:
            n1, n2 = self.w / self.base_frequency, self.w2 / self.base_frequency
            if np.max(np.abs(n1 - np.round(n1)), initial=0.0) > 1e-9 or np.max(np.abs(n2 - np.round(n2)), initial=0.0) > 1e-9:
                raise ValueError("base_frequency must divide every frequency")
            self._n = np.round(n1).astype(int)
            self._n2 = np.round(n2).astype(int)
            lo = min(0, int(self._n.min()), int(self._n2.min()) if self._n2.size else 0)
            hi = max(0, int(self._n.max()), int(self._n2.max()) if self._n2.size else 0)
            self._n_min = lo
            self._X = np.zeros((hi - lo + 1, 2), complex)
            self._Q = np.zeros(hi - lo + 1, complex)
            np.add.at(self._X, self._n - lo, self.a)
            np.add.at(self._Q, self._n2 - lo, self.q2)

    # -- constructors
    @classmethod
    def sin2(cls, amplitude: float, omega: float, n_cycles: float, *, ellipticity: float = 0.0, helicity: int = 1,
             cep: float = 0.0, angle: float = 0.0, defined_by: str = "vector_potential") -> "PlaneWavePulse":
        """A sin^2 pulse on [0, tau], tau = 2 pi n_cycles / omega.  ``defined_by="vector_potential"``:
        A = amplitude sin^2(pi t/tau) [cos(omega t + cep) e1 + eps h sin(omega t + cep) e2] / sqrt(1 + eps^2);
        ``"field"``: the field has that form (as ``tdse3d.polarized.PolarizedPulse``, amplitude E0) and
        A = -int_0^t E (A(tau) = 0 needs an integer number of cycles >= 2).  e1 = (cos angle, sin angle) is the major axis,
        e2 the minor one; eps the ellipticity, h = +-1 the helicity."""
        tau = 2 * np.pi * float(n_cycles) / float(omega)
        w1 = 2 * np.pi / tau
        e1 = np.array([math.cos(angle), math.sin(angle)])
        e2 = np.array([-math.sin(angle), math.cos(angle)])
        eps = float(ellipticity)
        s = float(amplitude) / math.sqrt(1 + eps * eps)
        vp = np.exp(1j * cep) * (e1 - 1j * eps * int(helicity) * e2) / 2          # coefficient of exp(+i omega t)
        freqs, coefs = [], []
        for ce, we in ((0.5, 0.0), (-0.25, w1), (-0.25, -w1)):
            for vc, wc in ((vp, float(omega)), (np.conj(vp), -float(omega))):
                freqs.append(we + wc)
                coefs.append(s * ce * vc)
        f = np.array(freqs)
        c = np.array(coefs)
        integer = abs(n_cycles - round(n_cycles)) < 1e-9
        if defined_by == "field":
            if np.any(np.abs(f) < 1e-12 * omega):
                raise ValueError("a field-defined sin^2 pulse of one cycle has a zero-frequency term; use n_cycles >= 2")
            a = -c / (1j * f[:, None])
            f = np.concatenate([f, [0.0]])
            c = np.concatenate([a, [np.sum(c / (1j * f[:-1, None]), axis=0)]])
        elif defined_by != "vector_potential":
            raise ValueError("defined_by must be 'vector_potential' or 'field'")
        pulse = cls(f, c, omega=omega, support=(0.0, tau), t_ref=0.0, base_frequency=w1 if integer else None,
                    label=f"sin2 {defined_by} n={n_cycles} eps={eps}")
        A_end = pulse.vector_potential(np.array([tau]))[0]
        if np.max(np.abs(A_end)) > 1e-9 * float(amplitude) / max(omega, 1e-300):
            raise ValueError(f"A(tau) = {A_end} != 0: the final momentum would not be the canonical one")
        return pulse

    @classmethod
    def monochromatic(cls, amplitude: float, omega: float, *, ellipticity: float = 0.0, helicity: int = 1, cep: float = 0.0,
                      angle: float = 0.0) -> "PlaneWavePulse":
        """A = amplitude [cos(omega t + cep) e1 + eps h sin(omega t + cep) e2] / sqrt(1 + eps^2) at all times (integrals
        from t = 0)."""
        e1 = np.array([math.cos(angle), math.sin(angle)])
        e2 = np.array([-math.sin(angle), math.cos(angle)])
        eps = float(ellipticity)
        vp = float(amplitude) / math.sqrt(1 + eps * eps) * np.exp(1j * cep) * (e1 - 1j * eps * int(helicity) * e2) / 2
        return cls([omega, -omega], np.array([vp, np.conj(vp)]), omega=omega, base_frequency=omega,
                   label=f"monochromatic eps={eps}")

    # -- closed forms (complex t)
    def _e(self, t: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.exp(1j * w * np.asarray(t, complex)[..., None])

    def vector_potential(self, t: np.ndarray) -> np.ndarray:
        """A(t), shape t.shape + (2,) (complex; real parts for real t)."""
        return self._e(t, self.w) @ self.a

    def dA(self, t: np.ndarray) -> np.ndarray:
        """dA/dt = -E."""
        return self._e(t, self.w) @ (1j * self.w[:, None] * self.a)

    def d2A(self, t: np.ndarray) -> np.ndarray:
        return self._e(t, self.w) @ (-(self.w**2)[:, None] * self.a)

    def field(self, t: np.ndarray) -> np.ndarray:
        """E = -dA/dt (x, y)."""
        return -self.dA(t)

    def a_dot_a(self, t: np.ndarray) -> np.ndarray:
        """A.A (no conjugation)."""
        return self._e(t, self.w2) @ self.q2

    def _G(self, t: np.ndarray, w: np.ndarray) -> np.ndarray:
        """int_{t_ref}^t exp(i w s) ds for every w (the limit t - t_ref at w = 0)."""
        t = np.asarray(t, complex)[..., None]
        zero = np.abs(w) < 1e-300
        ws = np.where(zero, 1.0, w)
        return np.where(zero, t - self.t_ref, (np.exp(1j * ws * t) - np.exp(1j * ws * self.t_ref)) / (1j * ws))

    def alpha(self, t: np.ndarray) -> np.ndarray:
        """int_{t_ref}^t A, shape t.shape + (2,)."""
        return self._G(t, self.w) @ self.a

    def beta(self, t: np.ndarray) -> np.ndarray:
        """int_{t_ref}^t A.A."""
        return self._G(t, self.w2) @ self.q2

    def peak_field(self, n: int = 4001) -> float:
        """The largest |E| over the support (one cycle for a monochromatic field), sampled on ``n`` points."""
        lo, hi = self.window()
        t = np.linspace(lo, hi, int(n))
        return float(np.max(np.linalg.norm(np.real(self.field(t)), axis=-1)))

    def peak_vector_potential(self, n: int = 4001) -> float:
        lo, hi = self.window()
        t = np.linspace(lo, hi, int(n))
        return float(np.max(np.linalg.norm(np.real(self.vector_potential(t)), axis=-1)))

    def window(self) -> tuple:
        """The default range of Re t_s: the support, or one cycle [0, 2 pi / omega) of a monochromatic field."""
        lo, hi = self.support
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return (0.0, 2 * np.pi / self.omega)
        return (lo, hi)


# ------------------------------------------------------------------------------------------------------------ saddles
@dataclass(frozen=True)
class SaddleSet:
    """The saddle points of the momenta ``momenta`` (M, 3): times (M, S) padded with nan where ``valid`` is False, the
    action S, S'' and S''' there, and the inverse speed of light used."""
    momenta: np.ndarray
    times: np.ndarray
    valid: np.ndarray
    action: np.ndarray
    s2: np.ndarray
    s3: np.ndarray
    Ip: float
    inv_c: float


def _momenta(p: np.ndarray) -> np.ndarray:
    P = np.asarray(p, float)
    if P.ndim == 1:
        P = P[None, :]
    if P.shape[-1] == 2:
        P = np.concatenate([P, np.zeros(P.shape[:-1] + (1,))], axis=-1)
    return P.reshape(-1, 3)


def _sprime(pulse: PlaneWavePulse, t: np.ndarray, P: np.ndarray, kappa2: float, inv_c: float) -> tuple:
    """S'(t), S''(t), S'''(t) at times t (M, R) for momenta P (M, 3)."""
    A = pulse.vector_potential(t)
    dA = pulse.dA(t)
    d2A = pulse.d2A(t)
    AA = pulse.a_dot_a(t)
    pp = P[:, None, :2]
    g = (1.0 + P[:, 2] * inv_c)[:, None]
    p2 = np.sum(P * P, axis=1)[:, None]
    v = pp + A
    s1 = 0.5 * (p2 + kappa2) + g * (np.sum(pp * A, axis=-1) + 0.5 * AA)
    s2 = g * np.sum(v * dA, axis=-1)
    s3 = g * (np.sum(dA * dA, axis=-1) + np.sum(v * d2A, axis=-1))
    return s1, s2, s3


def _action(pulse: PlaneWavePulse, t: np.ndarray, P: np.ndarray, Ip: float, inv_c: float) -> np.ndarray:
    g = (1.0 + P[:, 2] * inv_c)[:, None]
    p2 = np.sum(P * P, axis=1)[:, None]
    al = pulse.alpha(t)
    return (0.5 * p2 + Ip) * (t - pulse.t_ref) + g * (np.sum(P[:, None, :2] * al, axis=-1) + 0.5 * pulse.beta(t))


def _polish(pulse: PlaneWavePulse, t: np.ndarray, P: np.ndarray, kappa2: float, inv_c: float, n: int) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):                    # zeros far from the real axis overflow; dropped later
        for _ in range(int(n)):
            s1, s2, _ = _sprime(pulse, t, P, kappa2, inv_c)
            step = np.where(np.abs(s2) > 0, s1 / np.where(np.abs(s2) > 0, s2, 1.0), 0.0)
            t = t - step
    return t


def _images(t0: np.ndarray, per: float, lo: float, hi: float) -> np.ndarray:
    """The translates t0 + m per (rows of t0, Re t0 in (-per/2, per/2]) with real parts in [lo, hi] (nan elsewhere)."""
    m_lo = math.floor(lo / per) - 1
    m_hi = math.ceil(hi / per) + 1
    m = np.arange(m_lo, m_hi + 1)
    cand = t0[:, :, None] + m[None, None, :] * per
    inside = (cand.real >= lo - 1e-12 * per) & (cand.real <= hi + 1e-12 * per)
    out = np.where(inside, cand, np.nan + 0j).reshape(t0.shape[0], -1)
    keep = np.any(np.isfinite(out), axis=0)
    return out[:, keep] if keep.any() else np.full((t0.shape[0], 0), np.nan + 0j)


def _roots_polynomial_batch(pulse: PlaneWavePulse, P: np.ndarray, kappa2: float, inv_c: float, lo: float,
                            hi: float) -> np.ndarray:
    """All zeros of S'(t) (a polynomial in z = exp(i w_0 t)) for every momentum (rows of P), from one batch of
    companion-matrix eigenvalue problems; rows whose extreme coefficients vanish (e.g. p_perp = 0 in circular
    polarization) go through np.roots.  Returns the times with real parts in [lo, hi] (M, R), nan padded."""
    if pulse.base_frequency is None:
        raise ValueError("the polynomial method needs a pulse with a base frequency")
    w0 = float(pulse.base_frequency)
    g = (1.0 + P[:, 2] * inv_c)[:, None]
    S = g * (P[:, :2] @ pulse._X.T + 0.5 * pulse._Q[None, :])
    S[:, -pulse._n_min] += 0.5 * (np.sum(P * P, axis=1) + kappa2)
    scale = np.max(np.abs(S), axis=1, keepdims=True)
    S = np.where(np.abs(S) > 1e-14 * scale, S, 0.0)
    cols = np.nonzero(np.any(S != 0, axis=0))[0]
    S = S[:, cols[0]: cols[-1] + 1]                                       # z^k factors common to all rows
    d = S.shape[1] - 1
    if d < 1:
        return np.full((P.shape[0], 0), np.nan + 0j)
    z = np.full((P.shape[0], d), np.nan + 0j)
    good = (np.abs(S[:, -1]) > 1e-12 * scale[:, 0]) & (np.abs(S[:, 0]) > 1e-12 * scale[:, 0])
    if good.any():
        Sg = S[good]
        C = np.zeros((Sg.shape[0], d, d), complex)
        C[:, 0, :] = -Sg[:, -2::-1] / Sg[:, -1:]                         # monic, highest power first
        if d > 1:
            C[:, np.arange(1, d), np.arange(d - 1)] = 1.0
        z[good] = np.linalg.eigvals(C)
    for i in np.nonzero(~good)[0]:
        s = S[i]
        nz = np.nonzero(s)[0]
        if nz.size < 2:
            continue
        r = np.roots(s[nz[0]: nz[-1] + 1][::-1])
        z[i, : r.size] = r
    ok = np.isfinite(z) & (np.abs(z) > 0)
    t0 = np.where(ok, -1j * np.log(np.where(ok, z, 1.0)) / w0, np.nan + 0j)
    return _images(t0, 2 * np.pi / w0, lo, hi)


def _roots_newton(pulse: PlaneWavePulse, p: np.ndarray, kappa2: float, inv_c: float, lo: float, hi: float) -> np.ndarray:
    T = 2 * np.pi / pulse.omega
    n = max(int(np.ceil((hi - lo) / T * 32)), 16)
    tr = np.linspace(lo, hi, n)
    F = np.maximum(np.linalg.norm(np.real(pulse.field(tr)), axis=-1), 1e-300)
    v = p[None, :2] + np.real(pulse.vector_potential(tr))
    ti = np.clip(np.sqrt(kappa2 + np.sum(v * v, axis=1) + p[2] ** 2) / F, 1e-3 * T, 0.5 * T)
    seeds = np.concatenate([tr + 1j * ti, tr + 0.3j * ti])[None, :]
    P = p[None, :]
    t = seeds
    for _ in range(60):
        s1, s2, _ = _sprime(pulse, t, P, kappa2, inv_c)
        step = np.where(np.abs(s2) > 0, s1 / np.where(np.abs(s2) > 0, s2, 1.0), 0.0)
        step = step / np.maximum(1.0, np.abs(step) / (0.1 * T))           # damped far from a root
        t = t - step
    s1, _, _ = _sprime(pulse, t, P, kappa2, inv_c)
    ok = np.isfinite(t) & (np.abs(s1) < 1e-8 * (1 + kappa2 + float(p @ p)))
    roots: list[complex] = []
    for tt in t[ok]:
        if not any(abs(tt - r) < 1e-7 * T for r in roots):
            roots.append(tt)
    return np.array(roots, complex)


def saddle_points(pulse: PlaneWavePulse, momenta: np.ndarray, Ip: float, *, c: Optional[float] = C_LIGHT,
                  window: Optional[tuple] = None, max_imag: Optional[float] = None, method: str = "auto") -> SaddleSet:
    """The saddle points t_s of S(t) (module docstring) for every final momentum (rows of ``momenta``, a.u.; a 2-vector
    is p_z = 0) with Im t_s > 0 and Re t_s in ``window`` (default: the support, or one cycle of a monochromatic field)
    and Im t_s < ``max_imag`` (default one optical cycle).  ``c`` = None or inf: the dipole approximation.  ``method``:
    ``"polynomial"`` (all zeros from the companion matrix; needs ``pulse.base_frequency``), ``"newton"`` (from a grid of
    real times) or ``"auto"``."""
    P = _momenta(momenta)
    inv_c = _inv_c(c)
    kappa2 = 2.0 * float(Ip)
    lo, hi = pulse.window() if window is None else (float(window[0]), float(window[1]))
    T = 2 * np.pi / pulse.omega
    imax = T if max_imag is None else float(max_imag)
    if method == "auto":
        method = "polynomial" if pulse.base_frequency is not None else "newton"
    if method == "polynomial":
        times = _roots_polynomial_batch(pulse, P, kappa2, inv_c, lo, hi)
    elif method == "newton":
        found = [_roots_newton(pulse, p, kappa2, inv_c, lo, hi) for p in P]
        times = np.full((P.shape[0], max([r.size for r in found] + [1])), np.nan + 0j)
        for i, r in enumerate(found):
            times[i, : r.size] = r
    else:
        raise ValueError("method must be 'auto', 'polynomial' or 'newton'")
    t = np.where(np.isfinite(times), times, 0.0)
    t = _polish(pulse, t, P, kappa2, inv_c, 3)
    valid = np.isfinite(times) & (t.imag > 1e-12 * T) & (t.imag < imax) & (t.real >= lo - 1e-9 * T) & (t.real <= hi + 1e-9 * T)
    keep = np.any(valid, axis=0)
    if keep.any():                                                       # drop the columns no momentum uses
        t, valid = t[:, keep], valid[:, keep]
    else:
        t, valid = t[:, :1], valid[:, :1]
    t = np.where(valid, t, np.nan + 0j)
    tz = np.where(valid, t, 0.0)
    _, s2, s3 = _sprime(pulse, tz, P, kappa2, inv_c)
    S = _action(pulse, tz, P, float(Ip), inv_c)
    return SaddleSet(P, t, valid, np.where(valid, S, np.nan), np.where(valid, s2, np.nan), np.where(valid, s3, np.nan),
                     float(Ip), inv_c)


# --------------------------------------------------------------------------------------------------------- amplitudes
def _log_terms(ss: SaddleSet, nu: float, prefactor: bool) -> np.ndarray:
    """log of every saddle's contribution (nan where not valid)."""
    kappa = math.sqrt(2.0 * ss.Ip)
    lt = 1j * ss.action
    if prefactor:
        lt = lt + math.log(math.sqrt(kappa / (2 * np.pi))) + 0.5j * np.pi - 0.5 * (1.0 + float(nu)) * np.log(-1j * ss.s2)
    return np.where(ss.valid, lt, np.nan)


def direct_amplitude(pulse: PlaneWavePulse, momenta: np.ndarray, Ip: float, *, c: Optional[float] = C_LIGHT, nu: float = 0.0,
                     window: Optional[tuple] = None, coherent: bool = True, prefactor: bool = True,
                     max_imag: Optional[float] = None, saddles: Optional[SaddleSet] = None) -> dict:
    """The direct SFA amplitude M(p) (module docstring) at the momenta (M, 3), a.u.  ``coherent=False`` sums the
    saddles' probabilities instead of their amplitudes (the envelope of the ATI rings); ``prefactor=False`` keeps only
    exp(i S) (the tunnelling exponent).  Returns ``amplitude`` (coherent sum), ``density`` (d^3P/dp^3 = |M|^2, or the
    incoherent sum), ``log_density`` (its logarithm, free of underflow), ``terms`` (per saddle) and ``saddles``."""
    ss = saddles if saddles is not None else saddle_points(pulse, momenta, Ip, c=c, window=window, max_imag=max_imag)
    lt = _log_terms(ss, nu, prefactor)
    re = np.where(ss.valid, lt.real, -np.inf)
    lmax = np.max(re, axis=1, initial=-np.inf)
    lref = np.where(np.isfinite(lmax), lmax, 0.0)
    terms = np.where(ss.valid, np.exp(np.where(ss.valid, lt, 0.0) - lref[:, None]), 0.0)
    if coherent:
        ssum = np.sum(terms, axis=1)
        log_density = 2 * lref + np.log(np.maximum(np.abs(ssum) ** 2, 1e-300))
    else:
        ssum = np.sum(terms, axis=1)
        log_density = 2 * lref + np.log(np.maximum(np.sum(np.abs(terms) ** 2, axis=1), 1e-300))
    log_density = np.where(np.isfinite(lmax), log_density, -np.inf)
    amp = np.where(np.isfinite(lmax), ssum * np.exp(lref), 0.0)
    return {"amplitude": amp, "density": np.exp(log_density), "log_density": log_density,
            "terms": np.where(ss.valid, np.exp(np.where(ss.valid, lt, -np.inf)), 0.0), "saddles": ss}


def momentum_distribution(pulse: PlaneWavePulse, px: np.ndarray, py: np.ndarray, pz: np.ndarray, Ip: float, **kw: Any) -> dict:
    """d^3P/dp^3 on the grid px x py x pz (a.u.; arrays of shape (nx, ny, nz)); keywords go to :func:`direct_amplitude`."""
    X, Y, Z = np.meshgrid(np.asarray(px, float), np.asarray(py, float), np.asarray(pz, float), indexing="ij")
    out = direct_amplitude(pulse, np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1), Ip, **kw)
    shape = X.shape
    return {"px": np.asarray(px, float), "py": np.asarray(py, float), "pz": np.asarray(pz, float),
            "density": out["density"].reshape(shape), "log_density": out["log_density"].reshape(shape)}


def log_density_gradient(pulse: PlaneWavePulse, momenta: np.ndarray, Ip: float, *, c: Optional[float] = C_LIGHT, nu: float = 0.0,
                         window: Optional[tuple] = None, coherent: bool = True, prefactor: bool = True,
                         max_imag: Optional[float] = None) -> dict:
    """The gradient of ln d^3P/dp^3 with respect to p (M, 3), in closed form: d ln m_s / dp = i dS/dp - (1 + nu)/2
    (dS''/dp) / S'' along each saddle (dS/dp = dS/dp at fixed t_s, since S' = 0; dt_s/dp = -(dS'/dp) / S'').  Returns
    ``gradient``, ``log_density`` and ``saddles``."""
    P = _momenta(momenta)
    inv_c = _inv_c(c)
    ss = saddle_points(pulse, P, Ip, c=c, window=window, max_imag=max_imag)
    t = np.where(ss.valid, ss.times, 0.0)
    g = (1.0 + P[:, 2] * inv_c)[:, None]
    A, dA = pulse.vector_potential(t), pulse.dA(t)
    al, be, AA = pulse.alpha(t), pulse.beta(t), pulse.a_dot_a(t)
    pp = P[:, None, :2]
    dt0 = (t - pulse.t_ref)
    dS = np.empty(t.shape + (3,), complex)
    dS[..., :2] = pp * dt0[..., None] + g[..., None] * al
    dS[..., 2] = P[:, None, 2] * dt0 + inv_c * (np.sum(pp * al, axis=-1) + 0.5 * be)
    dS1 = np.empty_like(dS)                                             # dS'/dp at fixed t
    dS1[..., :2] = pp + g[..., None] * A
    dS1[..., 2] = P[:, None, 2] + inv_c * (np.sum(pp * A, axis=-1) + 0.5 * AA)
    dS2 = np.empty_like(dS)                                             # dS''/dp at fixed t
    dS2[..., :2] = g[..., None] * dA
    dS2[..., 2] = inv_c * np.sum((pp + A) * dA, axis=-1)
    s2 = np.where(ss.valid, ss.s2, 1.0)
    s3 = np.where(ss.valid, ss.s3, 0.0)
    dts = -dS1 / s2[..., None]
    dlog = 1j * dS
    if prefactor:
        dlog = dlog - 0.5 * (1.0 + float(nu)) * (dS2 + s3[..., None] * dts) / s2[..., None]
    amp = direct_amplitude(pulse, P, Ip, c=c, nu=nu, coherent=coherent, prefactor=prefactor, saddles=ss)
    lt = _log_terms(ss, nu, prefactor)
    re = np.where(ss.valid, lt.real, -np.inf)
    lref = np.max(re, axis=1, initial=-np.inf)
    lref = np.where(np.isfinite(lref), lref, 0.0)
    w = np.where(ss.valid, np.exp(np.where(ss.valid, lt, 0.0) - lref[:, None]), 0.0)
    if coherent:
        M = np.sum(w, axis=1)
        grad = 2 * np.real(np.sum(w[..., None] * dlog, axis=1) / np.where(np.abs(M) > 0, M, 1.0)[:, None])
    else:
        q = np.abs(w) ** 2
        grad = np.sum(q[..., None] * 2 * np.real(dlog), axis=1) / np.maximum(np.sum(q, axis=1), 1e-300)[:, None]
    return {"gradient": grad, "log_density": amp["log_density"], "saddles": ss}


# ------------------------------------------------------------------------------------------------------------- maxima
def _bracket_root(f, x0: float, step: float, n: int = 60) -> tuple:
    """A bracket (a, b) with f(a) > 0 > f(b) around x0 (expanding geometrically)."""
    a, b = x0 - step, x0 + step
    fa, fb = f(a), f(b)
    for _ in range(n):
        if fa > 0 > fb:
            return a, b
        if fa <= 0:
            a, b, fb = a - 2 * (b - a), a, fa
            fa = f(a)
        else:
            a, b, fa = b, b + 2 * (b - a), fb
            fb = f(b)
    raise RuntimeError("no maximum found near the starting point")


def longitudinal_peak(pulse: PlaneWavePulse, p_perp: Sequence[float], Ip: float, *, c: Optional[float] = C_LIGHT, nu: float = 0.0,
                      window: Optional[tuple] = None, coherent: bool = False, prefactor: bool = True,
                      max_imag: Optional[float] = None, start: Optional[float] = None) -> float:
    """The p_z of the maximum of d^3P/dp^3 at the transverse momentum ``p_perp`` (a.u.): the zero of the closed-form
    derivative of :func:`log_density_gradient` (Brent's method; ``coherent=False`` by default, the envelope of the ATI
    rings of a pulse), starting from ``start`` (default the light-front ridge |p_perp|^2/(2c) + I_p/(3c))."""
    from scipy.optimize import brentq
    pp = np.asarray(p_perp, float)
    inv_c = _inv_c(c)
    x0 = float(start) if start is not None else (float(pp @ pp) / 2 + Ip / 3) * inv_c
    width = math.sqrt(max(pulse.peak_field(), 1e-12) / math.sqrt(2 * Ip))

    def f(pz: float) -> float:
        return float(log_density_gradient(pulse, np.array([pp[0], pp[1], pz]), Ip, c=c, nu=nu, window=window, coherent=coherent,
                                          prefactor=prefactor, max_imag=max_imag)["gradient"][0, 2])
    a, b = _bracket_root(f, x0, 0.05 * width)
    return float(brentq(f, a, b, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=200))


def radial_peak(pulse: PlaneWavePulse, phi: float, pz: float, Ip: float, *, c: Optional[float] = C_LIGHT, nu: float = 0.0,
                window: Optional[tuple] = None, coherent: bool = False, prefactor: bool = True, max_imag: Optional[float] = None,
                start: Optional[float] = None) -> float:
    """The |p_perp| of the maximum of d^3P/dp^3 along the direction ``phi`` of the polarization plane at fixed ``pz``
    (default start: the largest |A| of the pulse)."""
    from scipy.optimize import brentq
    u = np.array([math.cos(phi), math.sin(phi)])
    x0 = float(start) if start is not None else pulse.peak_vector_potential()

    def f(p: float) -> float:
        g = log_density_gradient(pulse, np.array([p * u[0], p * u[1], pz]), Ip, c=c, nu=nu, window=window, coherent=coherent,
                                 prefactor=prefactor, max_imag=max_imag)["gradient"][0]
        return float(g[0] * u[0] + g[1] * u[1])
    a, b = _bracket_root(f, x0, 0.02 * x0)
    return float(brentq(f, a, b, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=200))


def distribution_peak(pulse: PlaneWavePulse, phi: float, Ip: float, *, tol: float = 1e-13, max_iter: int = 60, **kw: Any) -> dict:
    """The maximum of d^3P/dp^3 in the half plane of the direction ``phi`` (|p_perp|, p_z), by alternating
    :func:`radial_peak` and :func:`longitudinal_peak`; keywords go to both.  Returns ``p_perp``, ``pz`` and the
    number of iterations."""
    inv_c = _inv_c(kw.get("c", C_LIGHT))
    pz = Ip / 3 * inv_c
    p = radial_peak(pulse, phi, pz, Ip, **kw)
    for it in range(int(max_iter)):
        pz_new = longitudinal_peak(pulse, [p * math.cos(phi), p * math.sin(phi)], Ip, start=pz, **kw)
        p_new = radial_peak(pulse, phi, pz_new, Ip, start=p, **kw)
        done = abs(p_new - p) < tol * max(1.0, p) and abs(pz_new - pz) < tol
        p, pz = p_new, pz_new
        if done:
            return {"p_perp": p, "pz": pz, "iterations": it + 1}
    raise RuntimeError("the alternating search did not converge")


# ------------------------------------------------------------------------------------------------- closed-form limits
def sub_barrier_offset(Ip: float, c: float = C_LIGHT) -> float:
    """I_p / (3c): the longitudinal momentum at the tunnel exit (Klaiber et al., PRL 110, 153004 (2013))."""
    return float(Ip) / (3.0 * float(c))


def light_front_ridge(p_perp: np.ndarray, Ip: float, c: float = C_LIGHT) -> np.ndarray:
    """p_z = p_perp^2 / (2c) + I_p / (3c) at the transverse momentum magnitude ``p_perp``: the light-front ridge of the
    tunnelling limit."""
    p = np.asarray(p_perp, float)
    return p * p / (2.0 * float(c)) + float(Ip) / (3.0 * float(c))


def circular_ridge_exponent(p: float, A: float, Ip: float, c: float = C_LIGHT, *, linearized: bool = False) -> float:
    """The longitudinal maximum of the tunnelling exponent exp(-2 Im S) of a monochromatic circular field (|A| = A) at
    transverse momentum p: the root of d Im S / d p_z = [(p_z + A^2/(2c)) y - (p A / c) sinh y] / omega = 0 with
    cosh y = (p^2 + p_z^2 + 2 I_p + (1 + p_z/c) A^2) / (2 (1 + p_z/c) p A) (the closed form of the module docstring), that is
    p_z = [p A sinh(y)/y - A^2/2] / c solved self-consistently (``linearized=True``: with y at p_z = 0, the strict first
    order in 1/c)."""
    p, A, c = float(p), float(A), float(c)
    pz = 0.0
    for _ in range(200):
        g = 1.0 + pz / c
        y = math.acosh((p * p + pz * pz + 2 * Ip + g * A * A) / (2 * g * p * A))
        new = (p * A * math.sinh(y) / y - 0.5 * A * A) / c
        if linearized or abs(new - pz) <= 1e-16 * max(abs(new), 1e-300):
            return new
        pz = new
    return pz


def linear_offset_exponent(A0: float, Ip: float, c: float = C_LIGHT, p_y: float = 0.0, *, linearized: bool = False) -> float:
    """The longitudinal maximum of the tunnelling exponent of a monochromatic linear field (amplitude A0 of A) at p_x = 0
    and transverse momentum p_y: the root of d Im S / d p_z = p_z tau + (A0^2/c) [tau/4 - sinh(2 omega tau)/(8 omega)] = 0,
    sinh^2(omega tau) = (p_y^2 + p_z^2 + 2 I_p) / ((1 + p_z/c) A0^2), that is p_z = (A0^2/c) [sinh(2x)/(8x) - 1/4] (x = omega tau)
    solved self-consistently (``linearized=True``: x at p_z = 0)."""
    A0, c = float(A0), float(c)
    pz = 0.0
    for _ in range(200):
        x = math.asinh(math.sqrt((p_y * p_y + pz * pz + 2 * Ip) / ((1.0 + pz / c) * A0 * A0)))
        new = A0 * A0 / c * (math.sinh(2 * x) / (8 * x) - 0.25)
        if linearized or abs(new - pz) <= 1e-16 * max(abs(new), 1e-300):
            return new
        pz = new
    return pz


def prefactor_shift(Ip: float, F: float, c: float = C_LIGHT, nu: float = 0.0) -> float:
    """The leading shift of the longitudinal maximum caused by the prefactor [-i S'']^(-(1+nu)/2) in the tunnelling limit,
    the same for circular (at |p_perp| = |A|, field magnitude F) and linear polarization (p_x = p_y = 0, peak field F):
    -(1 + nu) F / (3 kappa c), that is -2 (1 + nu) F / kappa^3 times I_p/(3c).  At the exponent's maximum the saddle's
    Im t_s is stationary in p_z, and the prefactor keeps only its explicit 1/c dependence."""
    kappa = math.sqrt(2 * Ip)
    return -(1 + nu) * float(F) / (3 * kappa * float(c))


def light_front_moments(density: np.ndarray, px: np.ndarray, py: np.ndarray, pz: np.ndarray, Ip: float,
                        c: float = C_LIGHT) -> dict:
    """<p_z>, <E> = <p^2>/2 and the offset (<p_z> - <E>/c) / (I_p / c) of a density on the grid px x py x pz (uniform
    spacings; the form <p_z> = <E>/c + 0.3 I_p/c of Chelkowski et al. 2014)."""
    X, Y, Z = np.meshgrid(np.asarray(px, float), np.asarray(py, float), np.asarray(pz, float), indexing="ij")
    w = np.asarray(density, float)
    n = float(np.sum(w))
    mz = float(np.sum(w * Z) / n)
    mE = float(np.sum(w * 0.5 * (X * X + Y * Y + Z * Z)) / n)
    return {"pz": mz, "energy": mE, "offset_over_Ip_c": (mz - mE / c) / (Ip / c), "norm": n}


def sfa_photon_momentum_share(E0: float, omega: float, n_cycles: float, Ip: float, *, c: float = C_LIGHT,
                              p_max: Optional[float] = None, n: int = 41, nu: float = 0.0, check: bool = True,
                              tol: float = 0.01) -> dict[str, Any]:
    """The nondipole SFA's share (<p_k> - <E>/c)/(I_p/c) of the direct electrons for the sin^2 pulse defined by its field
    (as :class:`~ultrafastq.tdse3d.polarized.PolarizedPulse`), linear polarization, from the momentum distribution of
    :mod:`~ultrafastq.strong_field.nondipole` on a grid of n^3 momenta up to ``p_max`` (default 1.2 A0 along the
    polarization, A0/2 across).

    The moments converge only once the grid resolves the distribution's above-threshold rings, and the number of points
    that takes grows with U_p/omega: for hydrogen in a four-cycle pulse at 800 nm, n = 41 gives 0.226 at 1e14 W/cm^2
    (0.219 at n = 31) but 0.157 at 2e14 W/cm^2 (0.387 at n = 31, 0.240 at n = 61, 0.220 at n = 81, the grid of the
    stored cell); at 1600 nm and 1e14 W/cm^2, 0.009, 0.497 and 0.251 at n = 31, 41 and 61. The cost grows as n^3
    (7 s at n = 41, 61 s at n = 81). With ``check`` (the default) the share is
    computed again on the grid of round(0.75 n) points: ``change`` is the difference, ``converged`` whether it is below
    ``tol``, and a ``RuntimeWarning`` reports an unconverged share (the check adds about 40 % to the cost)."""
    import warnings

    def share(m: int) -> tuple[float, Any, Any]:
        pulse = PlaneWavePulse.sin2(E0, omega, n_cycles, defined_by="field")
        A0 = E0 / omega
        pm = 1.2 * A0 if p_max is None else float(p_max)
        px = np.linspace(-pm, pm, int(m))
        py = np.linspace(-0.5 * A0, 0.5 * A0, max(11, int(m) // 2))
        pz = np.linspace(-0.5 * A0, 0.5 * A0, max(11, int(m) // 2)) + Ip / (3 * c)
        dens = momentum_distribution(pulse, px, py, pz, Ip, c=c, nu=nu)
        d = dens["density"] if isinstance(dens, dict) else dens
        mom = light_front_moments(d, px, py, pz, Ip, c=c)
        return float(mom["offset_over_Ip_c"]), mom["pz"], mom["energy"]

    value, pz_mean, energy = share(int(n))
    out: dict[str, Any] = {"share": value, "pz": pz_mean, "energy": energy, "n": int(n)}
    if check:
        coarse = max(11, int(round(0.75 * int(n))))
        change = value - share(coarse)[0]
        out.update({"n_coarse": coarse, "change": float(change), "converged": bool(abs(change) < float(tol))})
        if not out["converged"]:
            warnings.warn(f"sfa_photon_momentum_share: the share {value:.4g} on n = {int(n)} changes by {change:+.3g} from "
                          f"n = {coarse} (tolerance {tol:g}); the momentum grid does not resolve the above-threshold rings "
                          f"at these field parameters: raise n", RuntimeWarning, stacklevel=2)
    return out
