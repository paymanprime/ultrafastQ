# SPDX-License-Identifier: MIT
"""Molecular multichannel quantitative rescattering.

Quantitative rescattering (QRS) for molecules (Le, Lucchese, Tonzani, Morishita and Lin, Phys. Rev. A 80, 013401
(2009)) writes the harmonic dipole of a molecule whose axis makes the angle theta with a linearly polarized field as the
returning wave packet times the photorecombination dipole, D(omega, theta) = W(E, theta) d(E, theta), E = omega - I_p,
with |W(E, theta)|^2 = N(theta) |W~(E)|^2: the orientation enters the wave packet only through the ionization
probability N(theta), and the energy dependence is that of a reference with the same I_p (their Eqs. (58) and (63)).  A
molecule has several ionization channels c (states of the cation, Dyson orbitals psi_c, ionization potentials I_p^c).
They start and end in the same neutral state, so their harmonic amplitudes add (Smirnova, Mairesse, Patchkovskii,
Dudovich, Villeneuve, Corkum and Ivanov, Nature 460, 972 (2009); the Dyson-orbital channels of strong-field ionization:
Spanner and Patchkovskii, Phys. Rev. A 80, 063411 (2009)):

    D(omega, theta) = sum_c g_c a_c(theta) W_c(omega) d_c(k_c, theta) exp(i phi_c(omega)),   k_c = sqrt(2 (omega - I_p^c)),
    phi_c(omega) = -(I_p^c - I_p^0) tau(E),   E = omega - I_p^0,

with a_c(theta) the ionization amplitude of channel c (:func:`mo_adk_amplitude` or any function of theta), W_c the wave
packet (one reference shared by the channels, or each channel's own from the SFA, :func:`sfa_wave_packet`), g_c a
constant, and tau(E) the excursion time of the short orbit that returns with energy E.  While the electron travels the
hole of channel c evolves as exp(-i E_c^+ t), so it falls behind channel 0 by (I_p^c - I_p^0) tau (Smirnova, Patchkovskii,
Mairesse, Dudovich and Ivanov, Proc. Natl. Acad. Sci. USA 106, 16556 (2009)).  In the strong-field approximation the
same phase is the first-order change of the action: at fixed omega, d(omega t - S)/dI_p = -(t - t') at the saddle point
(stationarity removes the implicit derivatives), so per-channel SFA wave packets already carry it and the explicit phase
is then left out (``channel_phase``).  Channel 0 is the first channel given; a channel contributes above its own
threshold, omega > I_p^c.  Atomic units throughout; harmonic amplitudes are complex.

**Dyson orbitals** (:class:`LCAOOrbital`, :func:`two_centre_orbital`, :class:`PySCFOrbital`, :func:`pyscf_channels`).
An analytic orbital is a combination of Gaussian (exp(-a r^2)) or Slater (exp(-a r)) primitives of s or p type (times
x, y or z) on any centres, each normalized; the combination is normalized unless ``normalize=False`` (the overlaps by
the Gaussian product theorem, a Slater function written as e^{-a r} = (a/(2 sqrt(pi))) int s^{-3/2} e^{-a^2/(4s)}
e^{-s r^2} ds on a trapezoid rule in ln s: round-off accurate), and ``norm`` sets its norm (the square root of a pole
strength for a correlated Dyson orbital).  With PySCF the Dyson orbitals of :mod:`ultrafastq.tdse3d.molecular_dyson` (Koopmans or
full CI) enter through its analytic Fourier transform (``gto.ft_ao``) and its fourth-order momentum derivative.

**Recombination dipoles.**  With <r|k> = (2 pi)^-3/2 e^{i k.r} and F(k) = int psi*(r) e^{i k.r} d^3r,

    length form    d(k) = <psi| r |k> = -i (2 pi)^-3/2 grad_k F(k)        (the SFA's; semiclassical.qrs uses it for atoms),
    velocity form  d_v(k) = i <psi| p |k> / omega = i k (2 pi)^-3/2 F(k) / (k^2/2 + I_p),

which are equal for exact continuum states (p = i [H, r]) and differ for plane waves (for hydrogen 1s, d_v = d/2).  A
primitive chi at A contributes e^{i k.A} G(k), G its transform at the origin; the gradient adds i A G(k), the term that
makes the length form depend on the origin of the molecular frame (the midpoint of a homonuclear molecule; for a
heteronuclear one the choice is part of the model).  The molecular axis is z; the field makes the
angle theta with it in the xz plane: the field direction in the molecular frame is u = (-sin theta, 0, cos theta), the
lab x axis w = (cos theta, 0, sin theta) (the molecule turned by theta about y), and the electron returns along the field
with momentum k u.  The parallel component is d_par = u.d(k u), the perpendicular one d_perp = w.d(k u).  A degenerate
pi pair enters as its member in the plane of the field and the axis (p_x): the other is odd under y -> -y and has no
dipole along the field.

**QRS factor** (:func:`molecular_qrs_factor`).  C_c(omega, theta) = d_exact / d_SFA for any exact dipole given as a
function of (k, theta) (an exact molecular continuum when one exists).  The plane-wave function itself gives C = 1 for
every channel and orientation (cell qrs-sfa-identity for molecules); a one-centre (n, l, m = 0) orbital with the exact continuum of
:mod:`ultrafastq.tdse3d.continuum` (:func:`atomic_exact_dipole`) is the atomic factor of :mod:`~ultrafastq.semiclassical.qrs`.

**Two-centre interference** (:func:`dipole_zeros`).  For psi = N [chi(r - R/2) +- chi(r + R/2)] of an s-type primitive
with transform g(k), F = 2 N g(k) cos(k.R/2) (gerade) or 2 i N g(k) sin(k.R/2) (ungerade).  With x = k R cos(theta)/2:

    velocity form:  sigma_g zero at  cos x = 0, k R cos(theta) = pi;   sigma_u zero at  sin x = 0, k R cos(theta) = 2 pi;
    length form:    sigma_g zero at  tan x = 2 g'(k) / (R cos(theta) g(k))    (x between pi/2 and pi),
                    sigma_u zero at  tan x = -R cos(theta) g(k) / (2 g'(k))    (x between 0 and pi/2),

with g'/g = -k/(2a) for a Gaussian and -4k/(k^2 + a^2) for a Slater primitive: the velocity form has the double-slit
condition of Lein, Hay, Velotta, Marangos and Knight (Phys. Rev. Lett. 88, 183903 (2002)) exactly, the length form's
i A G term (linear in R) moves the minimum by the atomic form factor (Figueira de Morisson Faria, arXiv:0706.2148).

**Ionization amplitudes** (:func:`mo_adk_rate`).  MO-ADK (Tong, Zhao and Lin, Phys. Rev. A 66, 033402 (2002)) in the form
of Zhao, Xu, Jin, Le and Lin, J. Phys. B 44, 035601 (2011), Eqs. (1)-(10): psi -> sum_lm C_lm r^(Z_c/kappa - 1)
e^(-kappa r) Y_lm, kappa = sqrt(2 I_p); B(m') = sum_lm C_lm d^l_{m'm}(theta) Q(l, m'),
Q(l, m) = (-1)^((m + |m|)/2) sqrt((2l + 1)(l + |m|)! / (2 (l - |m|)!)), and the static rate

    w(F, theta) = sum_m' |B(m')|^2 / (2^|m'| |m'|!) kappa^(1 - 2 Z_c/kappa) (2 kappa^3/F)^(2 Z_c/kappa - |m'| - 1) e^(-2 kappa^3/(3F)),

with Wigner's d^l_{m'm} (d^j_{m'm}(beta) = <j m'|exp(-i beta J_y)|j m>, :func:`wigner_small_d`).  For hydrogen 1s
(C_00 = 2) it is the Landau-Lifshitz rate 4/F exp(-2/(3F)) of ``sfa.adk_rate_absolute``.  The coefficients C_lm come
from tables or from :func:`asymptotic_coefficients`, a projection of the orbital at one radius: an orbital with the exact
Coulomb tail gives the same C_lm at every radius, an LCAO orbital does not (its tail is that of its primitives).

**Excursion times** (:func:`return_phases`, :func:`excursion_time`).  An electron born at rest at phase phi_b of
E0 cos(omega t) returns at the first phi_r > phi_b with cos phi_r - cos phi_b + (phi_r - phi_b) sin phi_b = 0, with energy
2 U_p (sin phi_r - sin phi_b)^2 (the map of :func:`~ultrafastq.semiclassical.qrs.backscatter_map`); tau = (phi_r - phi_b)
/ omega on the short branch (births after the cutoff orbit), clamped at the cutoff orbit above 3.17 U_p.  With
``model="quantum"`` tau is the real part of t - t' of the short quantum orbit of :mod:`~ultrafastq.semiclassical.saddlepoint`.

**Orientation averages** (:func:`orientation_average`).  The coherent average over the distribution rho(gamma) of the
angle gamma between the axis and the pump polarization (Le et al. 2009, Eqs. (49)-(53)): with the probe at the angle
alpha to the pump, cos gamma = cos theta' cos alpha + sin theta' sin alpha cos phi' for the axis at (theta', phi') about
the probe; the parallel response is <rho D_par(theta')>, the perpendicular one (in the plane of pump and probe)
<rho D_perp(theta') cos phi'>, both over rho.  Gauss-Legendre nodes in cos theta' and a uniform rule in phi' make the
average exact for polynomials in the axis direction up to degree min(2 n_theta - 1, n_phi - 1).  :func:`aligned_response`
averages the multichannel response and reads the minima of its intensity (:func:`minimum_positions`): for an isotropic
ensemble the sigma_g zero at k R cos(theta) = pi of the velocity form becomes the zero of j0(kR/2) at k R = 2 pi.

**Closed-form checks** (tests/test_qrs_molecular.py): the plane-wave identity C = 1; the one-centre hydrogen 1s reduces
to ``qrs.qrs_factor`` and its plane-wave dipole to ``Hydrogenic1s`` (d_v = d/2) and the Gaussian to ``GaussianBound``;
the analytic transforms against a Gauss-Hermite quadrature, the FE-DVR plane waves of hydrogen 2p and PySCF's ``ft_ao``;
the normalization against e^{-aR}(1 + aR + (aR)^2/3) (Slater 1s), e^{-aR^2/2} (Gaussian) and a prolate-spheroidal
quadrature (Slater p); the four interference conditions; MO-ADK against Landau-Lifshitz and the p-state ratio cos^2
theta + sin^2 theta F/(2 kappa^3); the return map against ``backscatter_map``; d(omega t - S)/dI_p = -(t - t'); the
exact orientation average of polynomials and the isotropic j0 form factor; the SFA wave packet giving back the SFA; and
a two-channel interference with constant amplitudes against |A_0 + A_1 e^{i(beta - Delta I_p tau)}|^2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

__all__ = ["Primitive", "LCAOOrbital", "two_centre_orbital", "PySCFOrbital", "field_directions", "plane_wave_dipole",
           "channel_dipole", "plane_wave_dipole_function", "atomic_exact_dipole", "Channel", "molecular_qrs_factor",
           "return_phases", "excursion_time", "sfa_wave_packet", "multichannel_response", "wigner_small_d",
           "asymptotic_coefficients", "mo_adk_rate", "mo_adk_amplitude", "orientation_nodes", "orientation_average",
           "aligned_response", "minimum_positions", "dipole_zeros", "pyscf_channels"]

_TWO_PI_M32 = (2.0 * np.pi) ** -1.5
_AXIS = {"s": -1, "px": 0, "py": 1, "pz": 2}


# ------------------------------------------------------------------------------------------------ analytic orbitals
@dataclass(frozen=True)
class Primitive:
    """One primitive chi(r - A) of an LCAO orbital: ``radial`` "gaussian" (exp(-a |r - A|^2)) or "slater"
    (exp(-a |r - A|)), ``angular`` "s", "px", "py" or "pz" (times that component of r - A), ``centre`` A (bohr),
    ``exponent`` a and ``coefficient`` (it multiplies the normalized primitive)."""
    centre: tuple[float, float, float]
    exponent: float
    angular: str = "s"
    radial: str = "gaussian"
    coefficient: complex = 1.0

    def __post_init__(self) -> None:
        if self.angular not in _AXIS:
            raise ValueError("angular is 's', 'px', 'py' or 'pz'")
        if self.radial not in ("gaussian", "slater"):
            raise ValueError("radial is 'gaussian' or 'slater'")
        if not self.exponent > 0:
            raise ValueError("the exponent must be positive")


def _primitive_norm(p: Primitive) -> float:
    a = float(p.exponent)
    if p.radial == "gaussian":
        n = float((2.0 * a / np.pi) ** 0.75)
        return n if p.angular == "s" else 2.0 * math.sqrt(a) * n
    return math.sqrt(a**3 / np.pi) if p.angular == "s" else math.sqrt(a**5 / np.pi)


def _primitive_transform(p: Primitive, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """G(k) = int chi(r) e^{i k.r} d^3r of the unnormalized primitive at the origin and its k-gradient (k: (n, 3), real
    or complex; analytic in k)."""
    a = float(p.exponent)
    k2 = np.sum(k * k, axis=1)
    i = _AXIS[p.angular]
    if p.radial == "gaussian":
        base = (np.pi / a) ** 1.5 * np.exp(-k2 / (4.0 * a))
        dbase = -k / (2.0 * a) * base[:, None]
        if i < 0:
            return base, dbase
        G = 1j * k[:, i] / (2.0 * a) * base
        dG = 1j / (2.0 * a) * (k[:, i][:, None] * dbase)
        dG[:, i] += 1j / (2.0 * a) * base
        return G, dG
    den = k2 + a * a
    if i < 0:
        return 8.0 * np.pi * a / den**2, (-32.0 * np.pi * a / den**3)[:, None] * k
    G = 32j * np.pi * a * k[:, i] / den**3
    dG = (-192j * np.pi * a * k[:, i] / den**4)[:, None] * k
    dG[:, i] += 32j * np.pi * a / den**3
    return G, dG


def _primitive_value(p: Primitive, r: np.ndarray) -> np.ndarray:
    x = r - np.asarray(p.centre, float)[None, :]
    rr = np.sum(x * x, axis=1)
    rad = np.exp(-p.exponent * rr) if p.radial == "gaussian" else np.exp(-p.exponent * np.sqrt(rr))
    i = _AXIS[p.angular]
    return rad if i < 0 else x[:, i] * rad


def _gaussian_expansion(p: Primitive, step: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Exponents s and weights w with chi = sum w exp(-s r^2) (times the angular factor): the primitive itself for a
    Gaussian; for a Slater primitive the trapezoid rule in u = ln s of e^{-a r} = (a / (2 sqrt(pi))) int s^{-3/2}
    e^{-a^2/(4s)} e^{-s r^2} ds.  The integrand is analytic in the strip |Im u| < pi/2 (error e^{-pi^2/step}) and peaks
    at s = a/(2r) with width 1/sqrt(a r) in u (error 2 e^{-2 pi^2/(a r step^2)}): round-off for a r up to about 20 at the
    default step, and beyond it the function itself is below e^{-20}."""
    a = float(p.exponent)
    if p.radial == "gaussian":
        return np.array([a]), np.array([1.0])
    u0 = math.log(0.25 * a * a)
    u = np.arange(u0 - 6.0, u0 + 40.0, float(step))
    sv = np.exp(u)
    return sv, float(step) * a / (2.0 * math.sqrt(np.pi)) * np.exp(-0.5 * u - 0.25 * a * a / sv)


def _primitive_overlap(p: Primitive, q: Primitive) -> float:
    """<chi_p|chi_q> of two normalized primitives of s or p type: the Gaussian product theorem, under the Gaussian
    expansion of :func:`_gaussian_expansion` for Slater primitives."""
    s1, w1 = _gaussian_expansion(p)
    s2, w2 = _gaussian_expansion(q)
    S, T = np.meshgrid(s1, s2, indexing="ij")
    A, B = np.asarray(p.centre, float), np.asarray(q.centre, float)
    tot = S + T
    base = np.exp(-S * T * float(np.sum((A - B) ** 2)) / tot) * (np.pi / tot) ** 1.5
    i, j = _AXIS[p.angular], _AXIS[q.angular]
    if i < 0 and j < 0:
        v = base
    elif j < 0:
        v = base * (T * (B - A)[i] / tot)
    elif i < 0:
        v = base * (S * (A - B)[j] / tot)
    else:
        v = base * ((T * (B - A)[i] / tot) * (S * (A - B)[j] / tot) + (0.5 / tot if i == j else 0.0))
    return float(np.sum(w1[:, None] * w2[None, :] * v) * _primitive_norm(p) * _primitive_norm(q))


class LCAOOrbital:
    """psi(r) = sum_j c_j chi_j(r - A_j) of normalized primitives (:class:`Primitive`), scaled to the norm ``norm``
    (``normalize=True``; otherwise the coefficients are taken as given).  The overlaps of the primitives are analytic
    for Gaussians (Gaussian product theorem) and integrals over the Gaussian expansion of a Slater function otherwise
    (:func:`_gaussian_expansion`), both exact to round-off."""

    def __init__(self, primitives: Sequence[Primitive], *, normalize: bool = True, norm: float = 1.0) -> None:
        self.primitives = tuple(primitives)
        if not self.primitives:
            raise ValueError("an orbital needs at least one primitive")
        self._norms = np.array([_primitive_norm(p) for p in self.primitives])
        self._coef = np.array([complex(p.coefficient) for p in self.primitives])
        self._centres = np.array([p.centre for p in self.primitives], float)
        self._scale = 1.0
        S = 0.0
        for i, (p, cp) in enumerate(zip(self.primitives, self._coef)):          # the overlap matrix is real symmetric
            S += abs(cp) ** 2 * _primitive_overlap(p, p)
            for q, cq in zip(self.primitives[i + 1:], self._coef[i + 1:]):
                S += 2.0 * float(np.real(np.conj(cp) * cq)) * _primitive_overlap(p, q)
        self.overlap = float(S)
        if normalize:
            self._scale = float(norm) / math.sqrt(self.overlap)

    def _transform_raw(self, k: np.ndarray) -> np.ndarray:
        F = np.zeros(k.shape[0], complex)
        for p, n, c, A in zip(self.primitives, self._norms, self._coef, self._centres):
            G, _ = _primitive_transform(p, k)
            F += np.conj(c) * n * np.exp(1j * (k @ A)) * G
        return F

    @property
    def norm(self) -> float:
        """sqrt(<psi|psi>) of the orbital as scaled."""
        return float(abs(self._scale) * math.sqrt(self.overlap))

    def value(self, r: Any) -> np.ndarray:
        """psi at the points ``r`` (rows, bohr)."""
        r = np.atleast_2d(np.asarray(r, float))
        out = np.zeros(r.shape[0], complex)
        for p, n, c in zip(self.primitives, self._norms, self._coef):
            out += c * n * _primitive_value(p, r)
        return self._scale * out

    def transform(self, k: Any) -> np.ndarray:
        """F(k) = int psi*(r) e^{i k.r} d^3r at the momenta ``k`` (rows; real or complex)."""
        k = np.atleast_2d(np.asarray(k))
        return self._scale * self._transform_raw(k)

    def transform_gradient(self, k: Any) -> np.ndarray:
        """grad_k F(k), shape (n, 3)."""
        k = np.atleast_2d(np.asarray(k))
        out = np.zeros((k.shape[0], 3), complex)
        for p, n, c, A in zip(self.primitives, self._norms, self._coef, self._centres):
            G, dG = _primitive_transform(p, k)
            out += (np.conj(c) * n * np.exp(1j * (k @ A)))[:, None] * (1j * A[None, :] * G[:, None] + dG)
        return self._scale * out


def two_centre_orbital(R: float, exponent: float, *, parity: str = "g", angular: str = "s", radial: str = "slater",
                       norm: float = 1.0) -> LCAOOrbital:
    """The homonuclear LCAO chi(r - R/2 z) +- chi(r + R/2 z) of one primitive type on the two nuclei at +-R/2 on the z
    axis, the sign chosen to give the inversion ``parity`` "g" or "u": s and pz give sigma orbitals, px pi orbitals
    (s: + for g; pz, px: - for g)."""
    if parity not in ("g", "u"):
        raise ValueError("parity is 'g' or 'u'")
    odd = angular != "s"                                      # p primitives change sign under inversion
    sign = 1.0 if (parity == "g") != odd else -1.0
    h = 0.5 * float(R)
    return LCAOOrbital([Primitive((0.0, 0.0, h), exponent, angular, radial, 1.0),
                        Primitive((0.0, 0.0, -h), exponent, angular, radial, sign)], norm=norm)


class PySCFOrbital:
    """An orbital given by atomic-orbital coefficients on a PySCF ``Mole`` (a Dyson orbital of
    :func:`~ultrafastq.tdse3d.molecular_dyson.dyson_orbitals`): F(k) = conj(phi~(k)) from ``orbital_fourier`` and its
    gradient from ``orbital_dipole`` (fourth-order differences with step ``h``); real momenta only."""

    def __init__(self, mol: Any, coeff_ao: Any, *, h: float = 2e-3) -> None:
        self.mol = mol
        self.coeff = np.asarray(coeff_ao)
        self.h = float(h)

    def value(self, r: Any) -> np.ndarray:
        """psi at the points ``r`` (rows, bohr)."""
        r = np.atleast_2d(np.asarray(r, float))
        return np.asarray(self.mol.eval_gto("GTOval", r) @ self.coeff)

    def transform(self, k: Any) -> np.ndarray:
        """F(k) = int psi*(r) e^{i k.r} d^3r at the real momenta ``k`` (rows)."""
        from ..tdse3d.molecular_dyson import orbital_fourier
        return np.conj(orbital_fourier(self.mol, self.coeff, _real_momenta(k)))

    def transform_gradient(self, k: Any) -> np.ndarray:
        """grad_k F(k), shape (n, 3), by the differences of ``orbital_dipole``."""
        from ..tdse3d.molecular_dyson import orbital_dipole
        return np.asarray(1j * (2.0 * np.pi) ** 1.5 * np.conj(orbital_dipole(self.mol, self.coeff, _real_momenta(k), h=self.h)))


def _real_momenta(k: Any) -> np.ndarray:
    k = np.atleast_2d(np.asarray(k))
    if np.iscomplexobj(k):
        if np.max(np.abs(k.imag)) > 0:
            raise ValueError("a PySCF orbital is transformed at real momenta only")
        k = k.real
    return np.asarray(k, float)


# ------------------------------------------------------------------------------------------------ dipoles
def field_directions(theta: Any) -> tuple[np.ndarray, np.ndarray]:
    """(u, w): the field direction (-sin theta, 0, cos theta) and the lab x axis (cos theta, 0, sin theta) in the
    molecular frame, rows for each angle ``theta`` between the molecular axis (z) and the field."""
    th = np.atleast_1d(np.asarray(theta, float))
    z = np.zeros_like(th)
    return (np.stack([-np.sin(th), z, np.cos(th)], axis=1), np.stack([np.cos(th), z, np.sin(th)], axis=1))


def plane_wave_dipole(orbital: Any, k: Any, *, form: str = "length", Ip: Optional[float] = None) -> np.ndarray:
    """The plane-wave recombination dipole at the momenta ``k`` (rows, molecular frame), shape (n, 3): the length form
    <psi|r|k> = -i (2 pi)^-3/2 grad_k F(k), or the velocity form i k (2 pi)^-3/2 F(k) / (k^2/2 + ``Ip``)."""
    k = np.atleast_2d(np.asarray(k))
    if form == "length":
        return np.asarray(-1j * _TWO_PI_M32 * orbital.transform_gradient(k))
    if form == "velocity":
        if Ip is None:
            raise ValueError("the velocity form needs the ionization potential")
        F = np.asarray(orbital.transform(k))
        return np.asarray(1j * _TWO_PI_M32 * k * (F / (0.5 * np.sum(k * k, axis=1) + float(Ip)))[:, None])
    raise ValueError("form must be 'length' or 'velocity'")


def channel_dipole(orbital: Any, k: Any, theta: Any, *, form: str = "length", Ip: Optional[float] = None
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Parallel and perpendicular plane-wave dipoles u.d(k u) and w.d(k u) (:func:`field_directions`) for an electron
    returning along the field with momenta ``k`` at the orientations ``theta``; each of shape (n_k, n_theta)."""
    kk = np.atleast_1d(np.asarray(k, float))
    u, w = field_directions(theta)
    kv = kk[:, None, None] * u[None, :, :]
    d = plane_wave_dipole(orbital, kv.reshape(-1, 3), form=form, Ip=Ip).reshape(kk.size, u.shape[0], 3)
    return np.einsum("ktj,tj->kt", d, u), np.einsum("ktj,tj->kt", d, w)


def plane_wave_dipole_function(orbital: Any, *, form: str = "length", Ip: Optional[float] = None
                               ) -> Callable[[Any, Any], tuple[np.ndarray, np.ndarray]]:
    """The plane-wave dipole as a function of (k, theta) returning (parallel, perpendicular): the 'exact' dipole that
    makes the QRS factor one."""
    def f(k: Any, theta: Any) -> tuple[np.ndarray, np.ndarray]:
        return channel_dipole(orbital, k, theta, form=form, Ip=Ip)
    return f


def atomic_exact_dipole(potential: Any, n: int, l: int, *, grid: Any = None, n_ground: Optional[int] = None
                        ) -> Callable[[Any, Any], np.ndarray]:
    """The exact recombination dipole <psi_0|z|psi_k^(+)> of the (n, l, m = 0) state of a central potential
    (:func:`~ultrafastq.tdse3d.continuum.recombination_dipole`) as a function of (k, theta) for the orbital's axis at
    theta to the field: P_l(cos theta) d(k), the m = 0 part of the turned orbital (parallel component only)."""
    from scipy.special import eval_legendre

    from ..tdse3d.continuum import continuum_grid, recombination_dipole

    def f(k: Any, theta: Any) -> np.ndarray:
        E = 0.5 * np.atleast_1d(np.asarray(k, float)) ** 2
        gr = grid if grid is not None else continuum_grid(potential, E, lmax=int(l) + 1)
        d = recombination_dipole(potential, int(n), int(l), E, grid=gr, n_ground=n_ground)["d"]
        P = eval_legendre(int(l), np.cos(np.atleast_1d(np.asarray(theta, float))))
        return np.asarray(d[:, None] * P[None, :])
    return f


def _components(value: Any, shape: tuple[int, int]) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """(parallel, perpendicular or None) from what an exact-dipole function returned."""
    if isinstance(value, tuple):
        par = np.broadcast_to(np.asarray(value[0], complex), shape)
        perp = None if len(value) < 2 or value[1] is None else np.broadcast_to(np.asarray(value[1], complex), shape)
        return np.array(par), (None if perp is None else np.array(perp))
    return np.array(np.broadcast_to(np.asarray(value, complex), shape)), None


# ------------------------------------------------------------------------------------------------ channels and QRS
@dataclass(frozen=True)
class Channel:
    """One ionization channel: its Dyson ``orbital`` (:class:`LCAOOrbital`, :class:`PySCFOrbital` or anything with
    ``transform`` and ``transform_gradient``), its ionization potential ``Ip`` (hartree), its ionization amplitude
    a(theta) (``ionization``, a function of the orientation angles; one when None) and a constant complex ``weight``."""
    orbital: Any
    Ip: float
    ionization: Optional[Callable[[np.ndarray], Any]] = None
    weight: complex = 1.0
    name: str = ""


def molecular_qrs_factor(channel: Channel, harmonics: Any, omega: float, theta: Any,
                         exact_dipole: Callable[[Any, Any], Any], *, form: str = "length") -> dict[str, Any]:
    """The recombination factor C(q, theta) = d_exact / d_SFA of one channel at the harmonic orders ``harmonics`` of
    ``omega`` and the orientations ``theta``, k = sqrt(2 (q omega - I_p)), parallel components.  ``exact_dipole(k,
    theta)`` returns the parallel dipole (n_k, n_theta) or a tuple (parallel, perpendicular); d_SFA is the plane-wave
    dipole of the channel's orbital in the given ``form``.  Returns ``C`` (zero below the threshold, where ``above`` is
    False), ``C_perp`` (when the perpendicular component is given), the dipoles and the energies."""
    q = np.atleast_1d(np.asarray(harmonics, float))
    th = np.atleast_1d(np.asarray(theta, float))
    E = q * float(omega) - float(channel.Ip)
    above = E > 1e-12
    shape = (q.size, th.size)
    out: dict[str, Any] = {"C": np.zeros(shape, complex), "C_perp": np.full(shape, np.nan + 0j), "d_exact": np.full(shape, np.nan + 0j),
                           "d_sfa": np.full(shape, np.nan + 0j), "E": E, "k": np.sqrt(np.maximum(2 * E, 0.0)), "above": above, "theta": th}
    if not above.any():
        return out
    k = np.sqrt(2.0 * E[above])
    sp, sp_perp = channel_dipole(channel.orbital, k, th, form=form, Ip=channel.Ip)
    ex, ex_perp = _components(exact_dipole(k, th), (k.size, th.size))
    out["C"][above] = ex / sp
    out["d_exact"][above], out["d_sfa"][above] = ex, sp
    if ex_perp is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["C_perp"][above] = ex_perp / sp_perp
    return out


# ------------------------------------------------------------------------------------------------ excursion times
def _first_return(phi_b: np.ndarray) -> np.ndarray:
    """The first return phi_r of a birth at phi_b in (0, pi/2]: the root of cos phi - cos phi_b + (phi - phi_b) sin phi_b
    in [pi - phi_b, 2 pi], where the function rises monotonically from its minimum (bisection to round-off)."""
    lo = np.pi - phi_b
    hi = np.full_like(phi_b, 2.0 * np.pi)
    sb, cb = np.sin(phi_b), np.cos(phi_b)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        neg = np.cos(mid) - cb + (mid - phi_b) * sb < 0
        lo = np.where(neg, mid, lo)
        hi = np.where(neg, hi, mid)
    return np.asarray(0.5 * (lo + hi))


def _return_energy(phi_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pr = _first_return(phi_b)
    return 2.0 * (np.sin(pr) - np.sin(phi_b)) ** 2, pr


_CUTOFF: dict[str, float] = {}
_RETURN_MAP: dict[str, Any] = {}


def _cutoff_orbit() -> tuple[float, float]:
    """(birth phase, E / U_p) of the cutoff orbit (the largest return energy)."""
    if not _CUTOFF:
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(lambda b: -float(_return_energy(np.array([b]))[0][0]), bounds=(0.05, 1.2), method="bounded",
                            options={"xatol": 1e-12})
        _CUTOFF["phi"] = float(r.x)
        _CUTOFF["eps"] = float(_return_energy(np.array([r.x]))[0][0])
    return _CUTOFF["phi"], _CUTOFF["eps"]


def return_phases(eps: Any, *, orbit: str = "short") -> dict[str, np.ndarray]:
    """Birth and return phases of the classical orbit of E0 cos(omega t) that returns with energy ``eps`` U_p (``orbit``
    "short": births after the cutoff orbit; "long": before it).  Energies beyond the cutoff (``beyond``) take the cutoff
    orbit, energies at or below zero the limit of the branch.  Returns ``phi_birth``, ``phi_return``, ``omega_tau`` =
    phi_return - phi_birth, the energies used, ``beyond`` and the cutoff energy ``eps_cutoff`` (3.1731 U_p)."""
    e = np.atleast_1d(np.asarray(eps, float))
    phi_c, eps_c = _cutoff_orbit()
    beyond = e >= eps_c
    target = np.clip(e, 0.0, eps_c)
    if orbit == "short":
        lo, hi = np.full_like(target, phi_c), np.full_like(target, 0.5 * np.pi)
    elif orbit == "long":
        lo, hi = np.full_like(target, 1e-12), np.full_like(target, phi_c)
    else:
        raise ValueError("orbit is 'short' or 'long'")
    for _ in range(60):                                       # the energy falls from the cutoff on the short branch, rises on the long one
        mid = 0.5 * (lo + hi)
        en, _ = _return_energy(mid)
        move_lo = (en > target) if orbit == "short" else (en < target)
        lo = np.where(move_lo, mid, lo)
        hi = np.where(move_lo, hi, mid)
    pb = 0.5 * (lo + hi)
    pb = np.where(beyond, phi_c, pb)
    en, pr = _return_energy(pb)
    return {"phi_birth": pb, "phi_return": pr, "omega_tau": pr - pb, "eps": en, "beyond": beyond, "eps_cutoff": np.array(eps_c)}


def excursion_time(E: Any, Up: float, omega: float, *, orbit: str = "short", model: str = "classical",
                   Ip: Optional[float] = None, E0: Optional[float] = None) -> np.ndarray:
    """The excursion time tau (a.u.) of the orbit returning with energy ``E`` (a.u.) in E0 cos(omega t) with
    ponderomotive energy ``Up``: classical (:func:`return_phases`), or ``model="quantum"``: Re(t - t') of the
    quantum orbit of :func:`~ultrafastq.semiclassical.saddlepoint.quantum_orbits` at the harmonic (E + ``Ip``)/omega
    (needs ``Ip``; E0 defaults to 2 omega sqrt(Up); the cutoff orbit beyond it; NaN where the root search from the
    classical guess fails, as it does a few tenths of U_p above the threshold)."""
    e = np.atleast_1d(np.asarray(E, float))
    if model == "classical":
        return np.asarray(return_phases(e / float(Up), orbit=orbit)["omega_tau"] / float(omega))
    if model != "quantum":
        raise ValueError("model is 'classical' or 'quantum'")
    if Ip is None:
        raise ValueError("the quantum orbits need the ionization potential")
    from .saddlepoint import classical_return_map, quantum_orbits
    F0 = 2.0 * float(omega) * math.sqrt(float(Up)) if E0 is None else float(E0)
    if "map" not in _RETURN_MAP:
        _RETURN_MAP["map"] = classical_return_map()
    rmap = _RETURN_MAP["map"]
    out = np.full(e.size, np.nan)
    for i, ei in enumerate(e):
        if ei <= 0:
            continue
        for o in quantum_orbits(F0, float(omega), float(Ip), (float(ei) + float(Ip)) / float(omega), rmap):
            if o["label"] in (orbit, "cutoff") and o["converged"]:
                out[i] = float(o["travel_time"])
    return out


# ------------------------------------------------------------------------------------------------ the response
def sfa_wave_packet(E0: float, omega: float, Ip: float, harmonics: Any, *, orbit: str = "short",
                    pts_per_cycle: int = 512, n_tau: int = 1600) -> dict[str, Any]:
    """The SFA's returning wave packet W(q) = A(q) / d_G(k) of a reference with ionization potential ``Ip``: A the
    harmonic amplitudes (dipole acceleration) of :func:`~ultrafastq.semiclassical.sfa.periodic_sfa_amplitudes` in the
    monochromatic field E0 cos(omega t) with the Gaussian state of Lewenstein, Balcou, Ivanov, L'Huillier and Corkum
    (Phys. Rev. A 49, 2117 (1994)), the excursions weighted by the ``orbit``
    ("short" or "all") partition of :func:`~ultrafastq.semiclassical.sfa.orbit_partition`, and d_G = GaussianBound(Ip).
    dipole, its recombination dipole (the plane-wave dipole of the Gaussian exp(-Ip r^2)).  Zero below the threshold."""
    from .saddlepoint import GaussianBound
    from .sfa import orbit_partition, periodic_sfa_amplitudes
    q = np.atleast_1d(np.asarray(harmonics, float))
    part = orbit_partition(float(omega), Ip=float(Ip), E0=float(E0))
    if orbit == "short":
        weight, tau_max = part["short"], part["tau_max_short"]
    elif orbit == "all":
        weight, tau_max = part["total"], part["tau_max"]
    else:
        raise ValueError("orbit is 'short' or 'all'")
    A = periodic_sfa_amplitudes(float(E0), float(omega), float(Ip), q, excursion_weight=weight, tau_max=tau_max,
                                matrix_element="gaussian", pts_per_cycle=int(pts_per_cycle), n_tau=int(n_tau))
    E = q * float(omega) - float(Ip)
    above = E > 1e-12
    W = np.zeros(q.size, complex)
    d_G: Callable[[np.ndarray], np.ndarray] = GaussianBound(float(Ip)).dipole
    W[above] = A[above] / d_G(np.sqrt(2.0 * E[above]))
    return {"W": W, "amplitude": A, "E": E, "above": above}


def multichannel_response(channels: Sequence[Channel], harmonics: Any, omega: float, E0: float, theta: Any, *,
                          wave_packet: Union[None, str, Any] = None, channel_phase: Optional[bool] = None,
                          dipoles: Optional[Sequence[Optional[Callable[[Any, Any], Any]]]] = None, form: str = "length",
                          tau_model: str = "classical") -> dict[str, Any]:
    """D(q, theta) = sum_c g_c a_c(theta) W_c(q) d_c(k_c, theta) exp(i phi_c(q)) at the harmonic orders ``harmonics`` of
    the field E0 cos(omega t) and the orientations ``theta`` (module docstring).  The first channel is channel 0, whose
    return energy sets tau; it should have the lowest I_p.

    ``wave_packet``: None (one), an array over the harmonics shared by the channels, a sequence of such arrays (one per
    channel) or "sfa" (:func:`sfa_wave_packet` of each channel's I_p).  ``channel_phase``: multiply channel c by
    exp(-i (I_p^c - I_p^0) tau(E)); by default only with a shared wave packet (the per-channel SFA carries it).
    ``dipoles``: per channel None (the plane-wave dipole of its orbital) or an exact dipole function of (k, theta) as in
    :func:`molecular_qrs_factor`.  Returns ``D`` and ``D_perp`` (n_q, n_theta), ``D_sfa`` (plane-wave dipoles), ``tau``,
    the return energy ``E`` of channel 0, ``beyond_cutoff`` and per channel its ``D``, ``D_perp`` (NaN when its exact
    dipole has no perpendicular part), ``d``, ``d_sfa``, ``C``, ``phase``, ``amplitude``, ``wave_packet`` and ``above``."""
    chans = list(channels)
    if not chans:
        raise ValueError("no channels")
    q = np.atleast_1d(np.asarray(harmonics, float))
    th = np.atleast_1d(np.asarray(theta, float))
    w = float(omega)
    Up = float(E0) ** 2 / (4.0 * w * w)
    Om = q * w
    Ip0 = float(chans[0].Ip)
    E_ret = Om - Ip0
    if wave_packet is None:
        packets: Optional[np.ndarray] = None
        shared = True
    elif isinstance(wave_packet, str):
        if wave_packet != "sfa":
            raise ValueError("wave_packet is None, 'sfa', an array or a sequence of arrays")
        packets = np.array([sfa_wave_packet(float(E0), w, float(ch.Ip), q)["W"] for ch in chans])
        shared = False
    else:
        arr = np.asarray(wave_packet, complex)
        shared = arr.ndim <= 1
        packets = np.broadcast_to(arr, (len(chans), q.size)) if shared else arr
        if packets.shape != (len(chans), q.size):
            raise ValueError("a per-channel wave packet needs one row of the harmonics' length per channel")
    use_phase = shared if channel_phase is None else bool(channel_phase)
    if tau_model == "classical":
        sop = return_phases(np.maximum(E_ret, 0.0) / Up)
        tau, beyond = sop["omega_tau"] / w, sop["beyond"]
    else:
        tau = excursion_time(np.maximum(E_ret, 0.0), Up, w, model=tau_model, Ip=Ip0, E0=float(E0))
        beyond = E_ret / Up >= _cutoff_orbit()[1]
    shape = (q.size, th.size)
    D, D_perp, D_sfa = np.zeros(shape, complex), np.zeros(shape, complex), np.zeros(shape, complex)
    per: list[dict[str, Any]] = []
    for c, ch in enumerate(chans):
        W = np.ones(q.size, complex) if packets is None else np.array(packets[c], complex)
        E_c = Om - float(ch.Ip)
        above = E_c > 1e-12
        dIp = float(ch.Ip) - Ip0
        phase = -dIp * tau if (use_phase and dIp != 0.0) else np.zeros(q.size)
        amp = np.ones(th.size, complex) if ch.ionization is None else np.broadcast_to(np.asarray(ch.ionization(th), complex), th.shape)
        rec: dict[str, Any] = {"D": np.zeros(shape, complex), "D_perp": np.zeros(shape, complex), "d": np.full(shape, np.nan + 0j),
                               "d_sfa": np.full(shape, np.nan + 0j), "C": np.zeros(shape, complex), "phase": phase,
                               "amplitude": amp, "wave_packet": W, "above": above, "name": ch.name}
        if above.any():
            k = np.sqrt(2.0 * E_c[above])
            sp, sp_perp = channel_dipole(ch.orbital, k, th, form=form, Ip=ch.Ip)
            fn = None if dipoles is None else dipoles[c]
            if fn is None:
                ex, ex_perp = sp, sp_perp
            else:
                ex, ex_perp_opt = _components(fn(k, th), (k.size, th.size))
                ex_perp = np.full((k.size, th.size), np.nan + 0j) if ex_perp_opt is None else ex_perp_opt
            fac = complex(ch.weight) * (W[above] * np.exp(1j * phase[above]))[:, None] * amp[None, :]
            rec["D"][above], rec["D_perp"][above] = fac * ex, fac * ex_perp
            rec["d"][above], rec["d_sfa"][above] = ex, sp
            with np.errstate(divide="ignore", invalid="ignore"):        # 0/0 where a dipole vanishes by symmetry
                rec["C"][above] = ex / sp
            D_sfa[above] += fac * sp
        D += rec["D"]
        D_perp += rec["D_perp"]
        per.append(rec)
    return {"D": D, "D_perp": D_perp, "D_sfa": D_sfa, "channels": per, "tau": tau, "E": E_ret, "beyond_cutoff": beyond,
            "harmonics": q, "theta": th, "Up": Up, "channel_phase": use_phase}


# ------------------------------------------------------------------------------------------------ MO-ADK
def wigner_small_d(l: int, m1: int, m2: int, beta: Any) -> np.ndarray:
    """Wigner's d^l_{m1 m2}(beta) = <l m1|exp(-i beta J_y)|l m2> from his sum formula (the convention of Sakurai)."""
    b = np.asarray(beta, float)
    l, m1, m2 = int(l), int(m1), int(m2)
    if abs(m1) > l or abs(m2) > l:
        return np.zeros_like(b)
    c, s = np.cos(0.5 * b), np.sin(0.5 * b)
    f = math.factorial
    pref = math.sqrt(f(l + m1) * f(l - m1) * f(l + m2) * f(l - m2))
    out = np.zeros_like(b)
    for j in range(max(0, m2 - m1), min(l + m2, l - m1) + 1):
        coef = (-1) ** (m1 - m2 + j) / (f(l + m2 - j) * f(j) * f(m1 - m2 + j) * f(l - m1 - j))
        out = out + coef * c ** (2 * l + m2 - m1 - 2 * j) * s ** (m1 - m2 + 2 * j)
    return np.asarray(pref * out)


def _ylm(l: int, m: int, x: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Y_lm (Condon-Shortley) on the grid cos(theta) = ``x`` (rows) times ``phi`` (columns)."""
    from scipy.special import gammaln, lpmv
    am = abs(int(m))
    nrm = math.sqrt((2 * l + 1) / (4 * np.pi) * math.exp(float(gammaln(l - am + 1) - gammaln(l + am + 1))))
    base = nrm * lpmv(am, int(l), x)[:, None] * np.exp(1j * am * phi)[None, :]
    return np.asarray(base if m >= 0 else (-1) ** am * np.conj(base))


def asymptotic_coefficients(orbital: Any, Ip: float, r_match: float, *, l_max: int = 6, Zc: float = 1.0, n_theta: int = 64,
                            n_phi: int = 64, threshold: float = 0.0) -> dict[tuple[int, int], complex]:
    """MO-ADK coefficients C_lm = <Y_lm|psi(r_match)> / (r_match^(Zc/kappa - 1) e^(-kappa r_match)), kappa = sqrt(2 Ip),
    of the orbital about the origin of its frame (Gauss-Legendre x uniform quadrature on the sphere), l up to ``l_max``;
    coefficients below ``threshold`` (absolute) are dropped."""
    kappa = math.sqrt(2.0 * float(Ip))
    x, wx = np.polynomial.legendre.leggauss(int(n_theta))
    ph = 2.0 * np.pi * np.arange(int(n_phi)) / int(n_phi)
    st = np.sqrt(1.0 - x * x)
    r = float(r_match)
    pts = r * np.stack([np.outer(st, np.cos(ph)).ravel(), np.outer(st, np.sin(ph)).ravel(), np.repeat(x, int(n_phi))], axis=1)
    psi = np.asarray(orbital.value(pts)).reshape(int(n_theta), int(n_phi))
    radial = r ** (float(Zc) / kappa - 1.0) * math.exp(-kappa * r)
    out: dict[tuple[int, int], complex] = {}
    for l in range(int(l_max) + 1):
        for m in range(-l, l + 1):
            proj = complex(np.sum(wx[:, None] * np.conj(_ylm(l, m, x, ph)) * psi) * (2.0 * np.pi / int(n_phi)))
            if abs(proj / radial) > threshold:
                out[(l, m)] = proj / radial
    return out


def mo_adk_rate(F: float, Ip: float, coefficients: dict[tuple[int, int], complex], theta: Any, *, Zc: float = 1.0) -> np.ndarray:
    """The static MO-ADK rate w(F, theta) (a.u.) of the orbital with asymptotic coefficients ``coefficients`` {(l, m):
    C_lm} in its own frame, turned by ``theta`` about y against the field of strength ``F`` (module docstring)."""
    th = np.atleast_1d(np.asarray(theta, float))
    kappa = math.sqrt(2.0 * float(Ip))
    Fa = abs(float(F))
    n = float(Zc) / kappa
    l_top = max(l for l, _ in coefficients)
    rate = np.zeros(th.shape)
    for mp in range(-l_top, l_top + 1):
        B = np.zeros(th.shape, complex)
        for (l, m), C in coefficients.items():
            if abs(mp) > l:
                continue
            Q = (-1) ** ((mp + abs(mp)) // 2) * math.sqrt((2 * l + 1) * math.factorial(l + abs(mp)) / (2.0 * math.factorial(l - abs(mp))))
            B += complex(C) * wigner_small_d(l, mp, m, th) * Q
        rate += np.abs(B) ** 2 / (2 ** abs(mp) * math.factorial(abs(mp))) * (2.0 * kappa**3 / Fa) ** (2 * n - abs(mp) - 1)
    return np.asarray(rate * kappa ** (1.0 - 2.0 * n) * math.exp(-2.0 * kappa**3 / (3.0 * Fa)))


def mo_adk_amplitude(F: float, Ip: float, coefficients: dict[tuple[int, int], complex], *, Zc: float = 1.0
                     ) -> Callable[[np.ndarray], np.ndarray]:
    """theta -> sqrt(w(F, theta)): the ionization amplitude a_c(theta) of a :class:`Channel` from MO-ADK."""
    def a(theta: np.ndarray) -> np.ndarray:
        return np.sqrt(mo_adk_rate(F, Ip, coefficients, theta, Zc=Zc))
    return a


# ------------------------------------------------------------------------------------------------ orientation averages
def orientation_nodes(n_theta: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Angles theta_i between the axis and the probe field at the Gauss-Legendre nodes in cos theta, and their weights
    (adding up to 2): the orientations at which :func:`orientation_average` reads a response given as an array."""
    x, w = np.polynomial.legendre.leggauss(int(n_theta))
    return np.arccos(x), w


def orientation_average(values: Any, rho: Callable[[np.ndarray], Any], *, n_theta: Optional[int] = None,
                        pump_probe_angle: float = 0.0, n_phi: int = 64, perpendicular: Any = None) -> dict[str, Any]:
    """The coherent average of a response over the axis distribution ``rho(gamma)`` (gamma: the angle between the axis
    and the pump polarization, any normalization) with the probe at ``pump_probe_angle`` to the pump (module docstring,
    Le et al. 2009, Eqs. (49)-(53)).  ``values`` (parallel component) and ``perpendicular`` are functions of theta
    (the angle to the probe) or arrays whose last axis holds the nodes of :func:`orientation_nodes` (``n_theta`` taken
    from it).  Returns ``parallel``, ``perpendicular`` (None without it), the effective weights and the nodes."""
    if callable(values):
        nt = int(n_theta or 64)
    else:
        nt = int(np.shape(values)[-1]) if n_theta is None else int(n_theta)
    th, wx = orientation_nodes(nt)
    x = np.cos(th)
    a = float(pump_probe_angle)
    if a == 0.0:
        r = np.asarray(rho(th), float) * np.ones(nt)
        w_par, w_perp = wx * r, np.zeros(nt)
    else:
        ph = 2.0 * np.pi * np.arange(int(n_phi)) / int(n_phi)
        cg = np.clip(np.outer(x, np.ones(int(n_phi))) * math.cos(a) + np.outer(np.sqrt(1.0 - x * x), np.cos(ph)) * math.sin(a), -1.0, 1.0)
        r2 = np.asarray(rho(np.arccos(cg)), float) * np.ones_like(cg)
        w_par = wx * np.mean(r2, axis=1)
        w_perp = wx * np.mean(r2 * np.cos(ph)[None, :], axis=1)
    norm = float(np.sum(w_par))
    w_par, w_perp = w_par / norm, w_perp / norm
    v = np.asarray(values(th) if callable(values) else values)
    out: dict[str, Any] = {"parallel": np.tensordot(v, w_par, axes=([-1], [0])), "perpendicular": None, "theta": th,
                           "weights_parallel": w_par, "weights_perpendicular": w_perp}
    if perpendicular is not None:
        vp = np.asarray(perpendicular(th) if callable(perpendicular) else perpendicular)
        out["perpendicular"] = np.tensordot(vp, w_perp, axes=([-1], [0]))
    return out


def aligned_response(channels: Sequence[Channel], harmonics: Any, omega: float, E0: float, rho: Callable[[np.ndarray], Any], *,
                     n_theta: int = 48, pump_probe_angle: float = 0.0, n_phi: int = 64, log: bool = False,
                     **kwargs: Any) -> dict[str, Any]:
    """The multichannel response (:func:`multichannel_response`, keyword arguments passed on) at the orientation nodes,
    averaged coherently over the axis distribution ``rho`` (:func:`orientation_average`), its intensity
    |D_par|^2 + |D_perp|^2 and the harmonic orders of the intensity minima (:func:`minimum_positions`; ``log`` for
    minima that are not zeros).  With the probe along the pump the perpendicular average vanishes and is not formed."""
    th, _ = orientation_nodes(int(n_theta))
    r = multichannel_response(channels, harmonics, omega, E0, th, **kwargs)
    a = float(pump_probe_angle)
    avg = orientation_average(r["D"], rho, pump_probe_angle=a, n_phi=n_phi, perpendicular=r["D_perp"] if a != 0.0 else None)
    par = np.asarray(avg["parallel"])
    perp = np.zeros_like(par) if avg["perpendicular"] is None else np.asarray(avg["perpendicular"])
    inten = np.abs(par) ** 2 + np.abs(perp) ** 2
    return {"parallel": par, "perpendicular": perp, "intensity": inten, "minima": minimum_positions(r["harmonics"], inten, log=log),
            "response": r, "theta": th}


# ------------------------------------------------------------------------------------------------ minima
def minimum_positions(x: Any, y: Any, *, log: bool = True) -> np.ndarray:
    """Interior local minima of y(x) sampled on increasing x, each refined to the vertex of the parabola through it and
    its two neighbours (of log y with ``log`` and y > 0; of y otherwise, the choice for exact zeros).  The vertex
    differs from the minimum by at most |f'''/(6 f'')| h^2 for spacing h."""
    xa = np.asarray(x, float)
    ya = np.asarray(y, float)
    f = np.log(ya) if (log and np.all(ya > 0)) else ya
    out = []
    for i in range(1, xa.size - 1):
        if f[i] < f[i - 1] and f[i] <= f[i + 1]:
            x0, x1, x2 = xa[i - 1], xa[i], xa[i + 1]
            f0, f1, f2 = f[i - 1], f[i], f[i + 1]
            den = (x0 - x1) * (x0 - x2) * (x1 - x2)
            A = (x2 * (f1 - f0) + x1 * (f0 - f2) + x0 * (f2 - f1)) / den
            B = (x2 * x2 * (f0 - f1) + x1 * x1 * (f2 - f0) + x0 * x0 * (f1 - f2)) / den
            out.append(-B / (2.0 * A) if A > 0 else x1)
    return np.asarray(out)


def dipole_zeros(orbital: Any, theta: float, k_range: tuple[float, float], *, form: str = "length", Ip: Optional[float] = None,
                 component: str = "parallel", n_scan: int = 400) -> np.ndarray:
    """The momenta in ``k_range`` where the parallel (or perpendicular) plane-wave dipole at orientation ``theta``
    vanishes: the dipole of an orbital of definite parity has one phase, and its sign changes are refined by Brent's
    method.  Raises when the phase varies along the scan (no real zeros: use :func:`minimum_positions` on |d|^2)."""
    from scipy.optimize import brentq
    idx = 0 if component == "parallel" else 1
    ks = np.linspace(float(k_range[0]), float(k_range[1]), int(n_scan))

    def comp(k: Any) -> np.ndarray:
        return channel_dipole(orbital, np.atleast_1d(k), [float(theta)], form=form, Ip=Ip)[idx][:, 0]
    d = comp(ks)
    if not np.max(np.abs(d)) > 0:
        raise ValueError("the dipole vanishes identically at this orientation")
    ph = 0.5 * float(np.angle(np.sum(d * d)))
    z = d * np.exp(-1j * ph)
    if np.max(np.abs(z.imag)) > 1e-8 * np.max(np.abs(z)):
        raise ValueError("the dipole's phase varies with k: it has no real zeros here")
    zr = z.real
    roots = [float(ks[i]) for i in np.flatnonzero(zr == 0.0)]
    for i in np.flatnonzero(zr[:-1] * zr[1:] < 0):
        roots.append(float(brentq(lambda k: float((comp(k)[0] * np.exp(-1j * ph)).real), ks[i], ks[i + 1], xtol=1e-14, rtol=1e-15)))
    return np.sort(np.asarray(roots))


# ------------------------------------------------------------------------------------------------ PySCF channels
def pyscf_channels(mol: Any, *, method: str = "koopmans", n_states: int = 2, max_determinants: float = 4e6) -> list[Channel]:
    """The ionization channels of the closed-shell molecule ``mol`` (PySCF ``Mole``): the Dyson orbitals and ionization
    energies of :func:`~ultrafastq.tdse3d.molecular_dyson.dyson_orbitals` (``method`` "koopmans" or "fci"; the norm of a
    Dyson orbital is the square root of its pole strength), lowest ionization energy first."""
    from ..tdse3d.molecular_dyson import dyson_orbitals
    r = dyson_orbitals(mol, method=method, n_states=int(n_states), max_determinants=max_determinants)
    order = np.argsort(np.asarray(r["ionization_energies"], float))
    return [Channel(PySCFOrbital(mol, np.asarray(r["ao_coefficients"])[i]), float(r["ionization_energies"][i]), name=f"{method}-{j}")
            for j, i in enumerate(order)]
