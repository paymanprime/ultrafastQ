# SPDX-License-Identifier: MIT
"""Records of the atom and medium engines: atoms and molecules.

* ``engines_pearcey``  -- the Pearcey integral by quadrature, series and Picard-Lefschetz thimbles, the uniform
  three-saddle approximation through a cusp, and cell uniform-sfa-two-colour-cusp (the uniform cluster against the two-colour grid SFA).
* ``engines_qrs_molecular``  -- multichannel quantitative rescattering of linear molecules: cell qrs-sfa-identity for molecules,
  the atomic limit, the two-centre interference zeros, MO-ADK, two interfering channels, and aligned H2+ against its
  stored 3D run.
* ``engines_krylov``  -- the Arnoldi exponential of numerics.propagators against dense exponentials, its error
  estimate, and the irECS step on it (bit for bit the solver's private step).
* ``engines_source3d``  -- the 3D atom as an emission source: the solver reproduced, the field-free kernel against
  the sum over states, positivity with the absorber, the aliasing floor of the source times and the accumulator route.
* ``engines_manybody``  -- Hartree-Fock, TDCIS and the polarized core: xenon's Hartree-Fock limit and the cells sae-polarization-zero,
  tdcis-single-orbital and tdcis-xenon-giant-resonance (xenon's 4d giant resonance with and without interchannel coupling).
* ``engines_orbits``  -- Coulomb orbits: cell coulomb-orbits-sfa-identity (the SFA identity, the saddle-point SFA, hydrogen against the 3D
  TDSE, a limit of validity, and argon's back-rescattered plateau).
* ``engines_nondipole``  -- the nondipole SFA and the attoclock: the dipole limit, the sub-barrier offset I_p/(3c),
  the maximum of the distribution, and backpropagation to the tunnel exit.

Registered with the method records (``benchmarks.records_methods`` calls :func:`register`).  The long computations are
the parts of docs/engine_numbers_atoms_media.py, whose results ship in benchmarks/data/engines/<part>.json; the checks that read
them recompute a piece live.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .datasets import BenchmarkDataset, _register
from .validation import ValidationResult

__all__ = ["register", "ENGINES_ATOMS_META"]

AU_EV = 27.211386245988
AU_FS = 0.02418884326585747
_COMMON = dict(year=2026, doi="", quantities={})
_ANALYTIC, _NA = "analytic", "n/a"
_CHOSEN = "chosen: representative parameters stated in the check"


def _engine_data(key: str) -> dict:
    """The shipped results of a part of docs/engine_numbers_atoms_media.py (benchmarks/data/engines/<key>.json), {} if absent."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "engines", f"{key}.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ----------------------------------------------------------------------------------- pearcey
_register(BenchmarkDataset(
    key="engines_pearcey", library_record=True,
    paper="ultrafastq: three coalescing saddles -- the Pearcey integral, Picard-Lefschetz "
          "thimbles and the uniform cusp approximation",
    reference="semiclassical.pearcey, semiclassical.two_colour; Pearcey, Phil. Mag. 37, 311 (1946); Connor and Farrelly, "
              "J. Chem. Phys. 75, 2831 (1981); NIST DLMF chapter 36 (Berry and Howls)",
    platform="closed forms of the Pearcey and Airy integrals, thimble sums against quadratures, the uniform approximation "
             "against the exact thimble value through the cusp, and the cusp of the harmonic orbits of an omega + 2 omega "
             "driver against the grid lines of the periodic Lewenstein model (hydrogen, 2000 nm, 2e14 W/cm^2), computed in "
             "the run",
    missing_for_quantitative=["none: closed forms and the library's own grid model"], **_COMMON))


def _pearcey_cauchy(fun, z0, r, n, k_max) -> list:
    """Derivatives 0..k_max of an entire function at z0 from Cauchy integrals on a circle (trapezoidal rule)."""
    th = 2 * np.pi * np.arange(n) / n
    F = fun(z0 + r * np.exp(1j * th))
    return [complex(np.mean(F * np.exp(-1j * k * th))) * math.factorial(k) / r**k for k in range(k_max + 1)]


def _pearcey_equations(fun, x0, y0, r, n) -> float:
    """The largest residual of the three Pearcey equations at (x0, y0) over the largest term, from Cauchy derivatives
    of P alone: P_x = -i P_yy, 4 P_yyy - 2x P_y - i y P = 0, 4 P_xx + 2i x P_x + i y P_y + i P = 0."""
    dx = _pearcey_cauchy(lambda z: fun(z, y0 + 0 * z), x0, r, n, 2)
    dy = _pearcey_cauchy(lambda z: fun(x0 + 0 * z, z), y0, r, n, 3)
    P, Px, Pxx, Py, Pyy, Pyyy = dy[0], dx[1], dx[2], dy[1], dy[2], dy[3]
    scale = max(abs(P), abs(Px), abs(4 * Pyyy), abs(x0 * Py), abs(4 * Pxx), abs(y0 * P))
    return max(abs(Px + 1j * Pyy), abs(4 * Pyyy - 2 * x0 * Py - 1j * y0 * P),
               abs(4 * Pxx + 2j * x0 * Px + 1j * y0 * Py + 1j * P)) / scale


def _pearcey_quintic(a, b, lam):
    """The three cluster saddles and the phase coefficients of int (1 + 0.3 t) exp(i lam (t^4/4 + a t^2/2 + b t +
    0.05 t^5)) dt (the fourth saddle lies near t = -4)."""
    r = np.roots([0.25, 1.0, 0.0, a, b])
    return r[np.argsort(np.abs(r))][:3], lam * np.array([0.0, b, a / 2, 0.0, 0.25, 0.05])


def _pearcey_c4b_field():
    """Cell uniform-sfa-two-colour-cusp: omega + 2 omega with E2/E1 = 0.5 at the relative phase of the classical cusp
    (2.0621 rad), 2000 nm, 2e14 W/cm^2, hydrogen (I_p = 0.5)."""
    from ..semiclassical.two_colour import TwoColourField
    return TwoColourField(float(np.sqrt(2e14 / 3.50944758e16)), 1239.84193 / 2000 / AU_EV, 0.5, 2.0621), 0.5


def _pearcey_validator() -> list:
    from scipy.integrate import quad
    from scipy.special import airy, gamma

    from ..semiclassical.pearcey import pearcey, thimble_integral, uniform_three_saddle
    from ..semiclassical.two_colour import cusp_comparison, line_deviations
    key, out = "engines_pearcey", []
    p00 = 0.5 * gamma(0.25) * np.exp(1j * np.pi / 8)
    px00 = 0.5j * gamma(0.75) * np.exp(3j * np.pi / 8)
    err = max(max(abs(P - p00), abs(Px - px00), abs(Py))
              for P, Px, Py in (pearcey(0.0, 0.0, derivatives=True, method=m) for m in ("quad", "series", "thimble")))
    d2 = _pearcey_cauchy(lambda z: pearcey(z, 0 * z, method="quad"), 0.0, 0.6, 48, 2)
    err2 = abs(d2[2] + 0.5 * gamma(1.25) * np.exp(5j * np.pi / 8))
    out.append(ValidationResult(key, "pearcey_closed_forms_at_the_origin", bool(err < 1e-14 and err2 < 1e-12), float(err),
                                "P(0,0) = Gamma(1/4) e^{i pi/8}/2, dP/dx(0,0) = (i/2) Gamma(3/4) e^{3i pi/8}, dP/dy(0,0) = 0 within "
                                "1e-14 by the rotated quadrature, the series and the thimbles; d2P/dx2(0,0) = -(1/2) Gamma(5/4) "
                                "e^{5i pi/8} within 1e-12 from a Cauchy integral",
                                detail=f"largest error {err:.1e} over the three methods; second derivative {err2:.1e}"))
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(5):
        x0 = complex(rng.uniform(-3, 3), rng.uniform(-1, 1))
        y0 = complex(rng.uniform(-3, 3), rng.uniform(-1, 1))
        worst = max(worst, _pearcey_equations(lambda x, y: pearcey(x, y, method="quad"), x0, y0, 0.6, 48))
    out.append(ValidationResult(key, "pearcey_obeys_its_differential_equations", bool(worst < 1e-11), float(worst),
                                "P_x = -i P_yy, 4 P_yyy - 2x P_y - i y P = 0 and 4 P_xx + 2i x P_x + i y P_y + i P = 0 (DLMF 36.10 "
                                "for this convention) at five random complex points, every derivative a Cauchy integral of P, "
                                "within 1e-11 of the largest term",
                                detail=f"largest relative residual {worst:.1e}"))
    worst, cons, stokes = 0.0, True, True
    for x in (-6.0, -1.5, -0.2, 0.0, 0.4, 1.0, 3.0, 1.0 + 1.0j):
        r = thimble_integral([0, x, 0, 1 / 3])
        ai = airy(x)[0]
        worst = max(worst, abs(r["value"] / (2 * np.pi) - ai) / abs(ai))
        if x != 0:
            cons = cons and r["consistent"] and r["ok"]
        if np.isreal(x) and x > 0:
            k = int(np.argmax(r["saddles"].imag))
            stokes = stokes and r["n"][k] == 1 and r["n"][1 - k] == 0 and r["perturbed"]
    out.append(ValidationResult(key, "thimbles_give_airy_through_the_stokes_line", bool(worst < 1e-13 and cons and stokes),
                                float(worst),
                                "int exp(i(t^3/3 + x t)) dt/(2 pi) = Ai(x) within 1e-13 relative from the thimble sum for x from "
                                "-6 to 3 and x = 1 + i; the intersection numbers from the ascent paths equal those of the valley "
                                "tree, and on the Stokes line x > 0 only the saddle i sqrt(x) contributes",
                                detail=f"largest relative error {worst:.1e}; ascent and tree numbers agree: {cons}; Stokes line "
                                       f"handled: {stokes}"))
    w8 = np.exp(1j * np.pi / 8)
    worst = 0.0
    for x, y in ((-25.0, 49.0), (-20.0, 5.0), (-12.0, 3.0)):
        t1, _, t3 = np.sort(np.roots([4.0, 0.0, 2 * x, y]).real)

        def S(t, x=x, y=y):
            return t**4 + x * t**2 + y * t
        ref = (quad(lambda s: np.exp(1j * S(t3 + s * w8)) * w8, 0, 8, complex_func=True, limit=400, epsabs=1e-13)[0]
               + quad(lambda s: np.exp(1j * S(t1 - s * w8)) * w8, 0, 8, complex_func=True, limit=400, epsabs=1e-13)[0]
               + quad(lambda t: np.exp(1j * S(t)), t1, t3, complex_func=True, limit=2000, epsabs=1e-13, epsrel=1e-13)[0])
        worst = max(worst, abs(thimble_integral([0, y, x, 0, 1])["value"] - ref))
    eq = _pearcey_equations(lambda x, y: pearcey(x, y, method="thimble"), 14.0, -70.0, 0.3, 24)
    out.append(ValidationResult(key, "thimbles_at_large_arguments", bool(worst < 1e-10 and eq < 1e-9), float(worst),
                                "inside the cusp the thimble sum equals the integral along the rays from the outer saddles into "
                                "their valleys and the real segment between them (no cancellation; scipy quad) within 1e-10 at "
                                "three points with x down to -25, and at (14, -70), where the dominant thimble meets the Stokes set, "
                                "thimble values obey the Pearcey equations within 1e-9",
                                detail=f"largest difference {worst:.1e}; equations at (14, -70): {eq:.1e}"))
    lam = np.array([5.0, 50.0, 400.0])
    worst = 0.0
    for a, b in ((-1.0, 0.2), (0.0, 0.0), (0.5, -0.3), (-1.0, 0.0)):
        u = uniform_three_saddle(lambda t, a=a, b=b: t**4 / 4 + a * t**2 / 2 + b * t, lambda t: 1 + 0.3 * t,
                                 np.roots([1.0, 0.0, a, b]), lam, order=1, spa=False)
        ex = np.array([s["value"] for s in thimble_integral(np.outer(lam, [0, b, a / 2, 0, 0.25]), [1, 0.3], ascent=False)])
        worst = max(worst, float(np.max(np.abs(u["uniform"] - ex) / np.abs(ex))))
    out.append(ValidationResult(key, "uniform_is_exact_for_a_quartic_phase", bool(worst < 1e-11), float(worst),
                                "for f = t^4/4 + a t^2/2 + b t and g = 1 + 0.3 t the map is linear and the amplitude linear, so the "
                                "uniform formula equals the thimble sum within 1e-11 for every lam, the cusp point and y = 0 included",
                                detail=f"largest relative difference {worst:.1e} (lam = 5, 50, 400; four (a, b))"))
    grid = ((-4.0, 1.0), (-2.0, 2.0), (0.0, 0.0), (1.0, -1.0), (-3.0, 2.8))
    w0, w1, near, cusp_nan = [], [], [], True
    for lm in (40.0, 160.0, 640.0):
        ab = [(X0 / np.sqrt(lm), Y0 / (np.sqrt(2) * lm**0.75)) for X0, Y0 in grid]
        exact = thimble_integral(np.array([_pearcey_quintic(a, b, lm)[1] for a, b in ab]), [1, 0.3], ascent=False)
        e0, e1 = [], []
        for (X0, Y0), (a, b), th in zip(grid, ab, exact):
            ref = th["value"] - th["contributions"][int(np.argmin(np.abs(th["saddles"] + 4.0)))]
            u = uniform_three_saddle(lambda t, a=a, b=b: t**4 / 4 + a * t**2 / 2 + b * t + 0.05 * t**5, lambda t: 1 + 0.3 * t,
                                     _pearcey_quintic(a, b, lm)[0], lm, order=1)
            e0.append(abs(u["leading"][0] - ref) / abs(ref))
            e1.append(abs(u["uniform"][0] - ref) / abs(ref))
            if (X0, Y0) == (-2.0, 2.0):
                near.append(abs(u["spa"][0] - ref) / abs(ref))
            if (X0, Y0) == (0.0, 0.0):
                cusp_nan = cusp_nan and bool(np.isnan(u["spa"][0]))
        w0.append(max(e0))
        w1.append(max(e1))
    r0 = [w0[k] / w0[k + 1] for k in range(2)]
    r1 = [w1[k] / w1[k + 1] for k in range(2)]
    ok = bool(all(4**0.85 <= x <= 4**1.15 for x in r0) and all(4**1.7 <= x <= 4**2.3 for x in r1)
              and all(e < 1.0 / lm for e, lm in zip(w0, (40.0, 160.0, 640.0))) and near[-1] >= 0.5 * near[0] and cusp_nan)
    out.append(ValidationResult(key, "uniform_error_falls_as_one_over_lambda_through_the_cusp", ok, float(w0[-1]),
                                "for int (1 + 0.3 t) exp(i lam (t^4/4 + a t^2/2 + b t + 0.05 t^5)) dt on five scaled points through "
                                "the cusp, against the exact thimble value of the cluster: the worst order-0 error stays below 1/lam "
                                "and falls by 4^(1 +- 0.15) per factor 4 in lam (order 1: 4^(2 +- 0.3)), while the plain sum near "
                                "the caustic does not fall (at lam = 640 at least half its value at 40) and is undefined at the cusp",
                                detail="worst order-0 error " + ", ".join(f"{x:.2e}" for x in w0) + " and order-1 "
                                       + ", ".join(f"{x:.2e}" for x in w1) + " at lam = 40, 160, 640 (ratios "
                                       + ", ".join(f"{x:.2f}" for x in r0 + r1) + "); plain sum at (X, Y) = (-2, 2): "
                                       + ", ".join(f"{x:.3f}" for x in near)))
    field, Ip = _pearcey_c4b_field()
    q = np.arange(250, 301)
    c = cusp_comparison(field, Ip, q, 286.0)
    Y = c["Y"].real
    dev = {k: line_deviations(q, c[k], c["grid"]) for k in ("uniform", "spa")}
    flagged = ~np.isfinite(c["ambiguity"])
    cusp = (np.abs(Y) <= 2.0) & ~flagged
    away = (Y < -2.0) & (q >= 252) & ~flagged
    rms = {k: float(np.sqrt(np.mean(v[cusp] ** 2))) for k, v in dev.items()}
    base = {k: float(np.sqrt(np.mean(v[away] ** 2))) for k, v in dev.items()}
    four = int(q[flagged].min()) if flagged.any() else -1
    out.append(ValidationResult(key, "uniform_cluster_follows_the_two_colour_grid", bool(rms["uniform"] <= 0.15),
                                rms["uniform"],
                                "cell uniform-sfa-two-colour-cusp: through the cusp of three orbits of an omega + 2 omega driver (E2/E1 = 0.5, phase 2.0621 "
                                "rad, hydrogen, 2000 nm, 2e14 W/cm^2, U_p/omega = 120.5) the uniform cluster plus the plain terms of "
                                "the family's other orbit follows the grid lines of the same periodic model within 15 % rms (complex "
                                "deviation over the local amplitude, the measure of cell uniform-sfa-cutoff) on the lines where the normal-form "
                                "|Y| <= 2",
                                detail=f"uniform rms {rms['uniform']:.3f} (max {float(dev['uniform'][cusp].max()):.3f}) on q = "
                                       f"{int(q[cusp].min())}-{int(q[cusp].max())} (largest root-continuation ambiguity "
                                       f"{float(c['ambiguity'][cusp].max()):.2f}); plain saddle sum rms {rms['spa']:.3f} (max "
                                       f"{float(dev['spa'][cusp].max()):.3f}); away from the cusp (Y < -2) uniform {base['uniform']:.3f}"
                                       f" and plain sum {base['spa']:.3f}; a fourth saddle joins from q = {four}"))
    return out


META_PEARCEY = {
    ("engines_pearcey", "pearcey_closed_forms_at_the_origin"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_pearcey", "pearcey_obeys_its_differential_equations"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_pearcey", "thimbles_give_airy_through_the_stokes_line"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_pearcey", "thimbles_at_large_arguments"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_pearcey", "uniform_is_exact_for_a_quartic_phase"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_pearcey", "uniform_error_falls_as_one_over_lambda_through_the_cusp"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_pearcey", "uniform_cluster_follows_the_two_colour_grid"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
}

VALIDATORS_PEARCEY = {"engines_pearcey": _pearcey_validator}


# ----------------------------------------------------------------------------- qrs_molecular
_register(BenchmarkDataset(
    key="engines_qrs_molecular", library_record=True,
    paper="ultrafastq: molecular multichannel quantitative rescattering with Dyson orbitals "
          "and channel phases",
    reference="semiclassical.qrs_molecular; Le et al., PRA 80, 013401 (2009); Smirnova et al., Nature 460, 972 (2009); "
              "Smirnova et al., PNAS 106, 16556 (2009); Tong, Zhao and Lin, PRA 66, 033402 (2002)",
    platform="analytic LCAO Dyson orbitals (Gaussian and Slater primitives) with plane-wave and exact recombination dipoles, "
             "MO-ADK, the classical short orbit's excursion time, and the stored 3D run of aligned H2+ "
             "(benchmarks/data/h2plus/h2plus_r2_gated.npz), computed in the run",
    missing_for_quantitative=["an exact two-centre (molecular) continuum for the QRS factor",
                              "published molecular harmonic minima with stated alignment (N2, CO2)"], **_COMMON))


def _qrs_molecular_h2plus() -> dict:
    """Cell qrs-molecular-3d-h2plus-minimum: the minimum of the gated molecule/atom burst ratio of the stored 3D run of
    aligned H2+ (the measure of record molecules: the natural log of the ratio smoothed over 0.05 a.u., its minimum
    in 1-2.6 a.u.) and the plane-wave zeros of the LCAO sigma_g of hydrogen 1s functions (k R = pi in the velocity form)."""
    from ..semiclassical import qrs_molecular as qm
    from ..tdse3d.molecular_spectra import gated_burst
    g = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "h2plus", "h2plus_r2_gated.npz"))
    Ip, R = -float(g["energy_molecule"]), float(g["R"])
    tdse = {}
    for gate in (0.95, 0.90):
        om, Bm = gated_burst(g["t"], g["dipole_molecule"], float(g["omega"]), float(g["E0"]), gate)
        _, Ba = gated_burst(g["t"], g["dipole_atom"], float(g["omega"]), float(g["E0"]), gate)
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.log(np.abs(Bm) ** 2 / np.abs(Ba) ** 2)
        k = max(1, int(0.05 / (om[1] - om[0])))
        sm = np.convolve(lr, np.ones(k) / k, mode="same")
        band = (om >= 1.0) & (om <= 2.6)
        i = int(np.flatnonzero(band)[np.argmin(sm[band])])
        tdse[gate] = (float(om[i]), float(np.exp(np.median(sm[band]) - sm[i])))
    orb = qm.two_centre_orbital(R, 1.0, parity="g", radial="slater")
    pred = {}
    for form in ("velocity", "length"):
        k0 = float(qm.dipole_zeros(orb, 0.0, (0.3, 4.0), form=form, Ip=Ip, n_scan=300)[0])
        pred[form] = (k0, k0 * k0 / 2 + Ip, k0 * k0 / 2)
    return {"tdse": tdse, "pred": pred, "Ip": Ip, "R": R}


def _qrs_molecular_validator() -> list:
    from scipy.optimize import brentq

    from ..semiclassical import qrs_molecular as qm
    from ..semiclassical.qrs import qrs_factor
    from ..semiclassical.sfa import adk_rate_absolute
    from ..tdse3d.continuum import continuum_grid
    from ..tdse3d.potentials import Coulomb
    key, out, w = "engines_qrs_molecular", [], 0.057
    q, th = np.arange(11.0, 41.0, 4.0), np.linspace(0.05, 3.0, 7)
    chans = [qm.Channel(qm.two_centre_orbital(2.0, 0.6, parity="g", radial="gaussian"), 0.6),
             qm.Channel(qm.two_centre_orbital(2.2, 1.1, parity="u", angular="px", radial="slater"), 0.8)]
    ident = 0.0
    for c in chans:
        for form in ("length", "velocity"):
            f = qm.molecular_qrs_factor(c, q, w, th, qm.plane_wave_dipole_function(c.orbital, form=form, Ip=c.Ip), form=form)
            ident = max(ident, float(np.max(np.abs(f["C"][f["above"]] - 1))))
    out.append(ValidationResult(key, "molecular_qrs_identity_with_plane_waves", bool(ident < 1e-14), ident,
                                "cell qrs-sfa-identity for molecules: with the plane-wave dipole as the exact one the multichannel QRS factor is one "
                                "for every channel, harmonic and orientation, in the length and the velocity form, within 1e-14",
                                detail=f"Gaussian sigma_g (R = 2, I_p = 0.6) and Slater pi_u (R = 2.2, I_p = 0.8), H11-H39 at 800 nm, "
                                       f"7 orientations: max |C - 1| = {ident:.1e}"))
    grid = continuum_grid(Coulomb(1.0), q * w - 0.5, lmax=1)
    h1s = qm.LCAOOrbital([qm.Primitive((0.0, 0.0, 0.0), 1.0, "s", "slater")])
    fm = qm.molecular_qrs_factor(qm.Channel(h1s, 0.5), q, w, [0.0, 0.7, 2.0], qm.atomic_exact_dipole(Coulomb(1.0), 1, 0, grid=grid))
    fa = qrs_factor(Coulomb(1.0), 1, 0, q, w, Ip=0.5, grid=grid)
    red = float(np.max(np.abs(fm["C"] / fa["C"][:, None] - 1)))
    out.append(ValidationResult(key, "molecular_qrs_reduces_to_atomic_hydrogen", bool(red < 1e-10), red,
                                "one channel with the one-centre hydrogen 1s Dyson orbital and the exact Coulomb continuum of "
                                "tdse3d.continuum gives the factor of qrs.qrs_factor (hydrogenic SFA dipole) at every orientation "
                                "within 1e-10",
                                detail=f"H11-H39 at 800 nm, theta = 0, 0.7, 2.0: {red:.1e}; |C| from {np.min(np.abs(fa['C'])):.3f} to "
                                       f"{np.max(np.abs(fa['C'])):.3f}"))
    worst, R = 0.0, 2.0
    for radial, a in (("gaussian", 0.6), ("slater", 1.2)):
        gr = (lambda k, a=a: -k / (2 * a)) if radial == "gaussian" else (lambda k, a=a: -4 * k / (k * k + a * a))
        for parity in ("g", "u"):
            orb = qm.two_centre_orbital(R, a, parity=parity, radial=radial)
            for t in (0.0, 0.4, 0.8):
                Rp = R * math.cos(t)
                zl = qm.dipole_zeros(orb, t, (0.05, 3.8 * np.pi / Rp), form="length")
                zv = qm.dipole_zeros(orb, t, (0.05, 3.8 * np.pi / Rp), form="velocity", Ip=0.6)
                if parity == "g":
                    x0 = brentq(lambda x: math.sin(x) - 2 * gr(2 * x / Rp) / Rp * math.cos(x), np.pi / 2 + 1e-12, np.pi - 1e-12,
                                xtol=1e-15)
                    worst = max(worst, abs(zv[0] * Rp - np.pi))
                else:
                    x0 = brentq(lambda x: 2 * gr(2 * x / Rp) / Rp * math.sin(x) + math.cos(x), 1e-9, np.pi / 2 - 1e-12, xtol=1e-15)
                    worst = max(worst, abs(zv[0] * Rp - 2 * np.pi))
                worst = max(worst, abs(zl[0] - 2 * x0 / Rp))
    out.append(ValidationResult(key, "two_centre_zeros_follow_the_interference_conditions", bool(worst < 1e-10), worst,
                                "the parallel plane-wave dipole of s-type sigma_g / sigma_u LCAOs vanishes at k R cos(theta) = pi / "
                                "2 pi in the velocity form and, with x = k R cos(theta)/2 and g the atomic form factor, at tan x = "
                                "2 g'/(R cos theta g) / -R cos theta g/(2 g') in the length form, within 1e-10",
                                detail=f"Gaussian a = 0.6 and Slater a = 1.2, R = 2, theta = 0, 0.4, 0.8 (12 cases): largest deviation "
                                       f"{worst:.1e}; the length form's sigma_g zero lies beyond the double-slit one"))
    mo = max(float(np.max(np.abs(qm.mo_adk_rate(F, 0.5, {(0, 0): 2.0}, [0.0, 1.0, 2.5]) / adk_rate_absolute(np.array([F]), 0.5) - 1)))
             for F in (0.03, 0.05, 0.1))
    out.append(ValidationResult(key, "mo_adk_reduces_to_landau_lifshitz", bool(mo < 1e-13), mo,
                                "MO-ADK with C_00 = 2 (hydrogen 1s) is the Landau-Lifshitz rate 4/F exp(-2/(3F)) of "
                                "sfa.adk_rate_absolute at every orientation within 1e-13",
                                detail=f"F = 0.03, 0.05, 0.1 a.u., theta = 0, 1, 2.5: {mo:.1e}"))
    E0, wl = 0.0534, 0.0285
    Up = E0**2 / (4 * wl * wl)
    dummy = qm.LCAOOrbital([qm.Primitive((0.0, 0.0, 0.0), 1.0, "s")])
    consts = [lambda k, t: np.ones((np.size(k), np.size(t))), lambda k, t: 0.6 * np.exp(0.4j) * np.ones((np.size(k), np.size(t)))]
    qg = np.linspace(0.9 / wl, (0.5 + 2.5 * Up) / wl, 3001)
    r = qm.multichannel_response([qm.Channel(dummy, 0.5), qm.Channel(dummy, 0.9)], qg, wl, E0, [0.3], dipoles=consts)
    expected = []
    for n in range(20):
        tn = (0.4 + (2 * n + 1) * np.pi) / 0.4
        if r["tau"][1] < tn < r["tau"][-1]:                     # the return energy whose short orbit has omega tau = omega tn
            eps = brentq(lambda e, tn=tn: float(qm.return_phases([e])["omega_tau"][0]) - wl * tn, 1e-9, 2.6, xtol=1e-15)
            expected.append((Up * eps + 0.5) / wl)
    found = qm.minimum_positions(qg, np.abs(r["D"][:, 0]) ** 2)
    dev = float(np.max(np.abs(found - np.array(expected)))) if len(found) == len(expected) and expected else float("inf")
    out.append(ValidationResult(key, "two_channel_interference_minima", bool(dev < 1e-4 and len(expected) >= 3), dev,
                                "two channels with constant dipoles (I_p 0.5 and 0.9, A_1/A_0 = 0.6 e^{0.4i}) interfere through "
                                "exp(-i Delta I_p tau): the minima of |D|^2 lie where 0.4 - 0.4 tau = -(2n + 1) pi, read from the "
                                "sampled spectrum within 1e-4 orders (the parabola vertex errs by at most 1.2e-5 orders here)",
                                detail=f"1600 nm, 1e14 W/cm^2, 3001 orders from H31.6 to 2.5 U_p: minima at "
                                       f"H{', H'.join(f'{x:.4f}' for x in found)}; largest deviation {dev:.1e} orders"))
    h = _qrs_molecular_h2plus()
    t95, t90 = h["tdse"][0.95][0], h["tdse"][0.90][0]
    v, ln = h["pred"]["velocity"], h["pred"]["length"]
    diff = float(v[1] - t95)
    out.append(ValidationResult(key, "h2plus_minimum_documented", bool(np.isfinite(diff) and 1.0 < t95 < 2.6), diff,
                                "documented, no tolerance until an exact two-centre continuum enters the QRS factor: the plane-wave "
                                "zero of the LCAO sigma_g (hydrogen 1s functions, velocity form, the SFA's momentum k = sqrt(2 (w - "
                                "I_p))) minus the minimum of the 3D molecule/atom ratio of aligned H2+ (R = 2, 780 nm, 2e14 W/cm^2, "
                                "one short trajectory gated at 0.95 T)",
                                detail=f"3D minimum {t95:.4f} a.u. ({t90:.4f} gated at 0.90 T); plane-wave zeros with the SFA's "
                                       f"momentum: velocity form {v[1]:.4f}, length form {ln[1]:.4f} a.u.; with k = sqrt(2 w): "
                                       f"{v[2]:.4f} and {ln[2]:.4f} a.u."))
    return out


META_QRS_MOLECULAR = {
    ("engines_qrs_molecular", "molecular_qrs_identity_with_plane_waves"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_qrs_molecular", "molecular_qrs_reduces_to_atomic_hydrogen"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_qrs_molecular", "two_centre_zeros_follow_the_interference_conditions"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_qrs_molecular", "mo_adk_reduces_to_landau_lifshitz"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_qrs_molecular", "two_channel_interference_minima"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_qrs_molecular", "h2plus_minimum_documented"): dict(
        kind="reference", parameter_source="stored: benchmarks/data/h2plus/h2plus_r2_gated.npz (docs/h2plus_hhg.py gated)"),
}

VALIDATORS_QRS_MOLECULAR = {"engines_qrs_molecular": _qrs_molecular_validator}


# ------------------------------------------------------------------------------------- irecs
_register(BenchmarkDataset(
    key="engines_krylov", library_record=True,
    paper="ultrafastq: the irECS coupling step on the shared Krylov exponential "
          "(numerics.propagators.arnoldi_expm, Arnoldi with the defect estimate)",
    reference="numerics.propagators, tdse3d.irecs, tdse3d.flux; Saad, SIAM J. Numer. Anal. 29, 209 (1992); Hochbruck and "
              "Lubich, SIAM J. Numer. Anal. 34, 1911 (1997)",
    platform="random non-normal, complex skew-symmetric, triangular and dissipative matrices and the scaled p_z of an irECS "
             "grid against scipy's dense exponential; hydrogen on the irECS grid (the atom of engines_numerics) with the "
             "shared step against a private Arnoldi step of the irECS atom; computed in the run",
    missing_for_quantitative=["none: closed forms and two routes of the library"], **_COMMON))


def _irecs_matrices(seed: int, n: int = 60) -> tuple:
    """Random complex matrices of four kinds (spectral radius about 1) and a start vector: non-normal, complex
    skew-symmetric (S^T = -S, the symmetry of the irECS coupling), upper triangular with a real diagonal, and
    dissipative (H - 0.3i C C^H: exp(-i s A) a contraction for s >= 0)."""
    rng = np.random.default_rng(seed)

    def gauss():
        return (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2 * n)
    G, B = gauss(), gauss()
    T = np.triu(np.sqrt(2.0) * gauss(), 1) + np.diag(rng.uniform(-1, 1, n))
    X, C = gauss(), gauss()
    D = 0.5 * (X + X.conj().T) - 0.3j * (C @ C.conj().T)
    v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    return {"non-normal": G, "skew-symmetric": B - B.T, "triangular": T, "dissipative": D}, v


def _irecs_expv_reference(self, phi, coef, m_max=40, tol=1e-12):
    """A private Arnoldi step of the irECS atom, exp(coef p_z) phi with scipy's exponential of the Hessenberg matrix: the
    reference route of the check irecs_shared_step_reproduces_the_private_step."""
    from scipy.linalg import expm
    v0 = phi.ravel()
    beta = np.linalg.norm(v0)
    if beta == 0.0 or coef == 0.0:
        return phi.copy()
    shape = phi.shape
    Vb = np.zeros((m_max + 1, v0.size), complex)
    Hh = np.zeros((m_max + 1, m_max), complex)
    Vb[0] = v0 / beta
    for j in range(m_max):
        w = (coef * self._p_matvec(Vb[j].reshape(shape))).ravel()
        for i in range(j + 1):
            Hh[i, j] = np.vdot(Vb[i], w)
            w = w - Hh[i, j] * Vb[i]
        Hh[j + 1, j] = np.linalg.norm(w)
        Em = expm(Hh[: j + 1, : j + 1])
        err = abs(Hh[j + 1, j]) * abs(Em[j, 0]) * beta
        if err < tol * beta or abs(Hh[j + 1, j]) < 1e-300:
            return (beta * (Em[:, 0] @ Vb[: j + 1])).reshape(shape)
        Vb[j + 1] = w / Hh[j + 1, j]
    half = _irecs_expv_reference(self, phi, 0.5 * coef, m_max, tol)          # not converged: two half steps
    return _irecs_expv_reference(self, half, 0.5 * coef, m_max, tol)


def _irecs_atom():
    """The irECS atom of engines_numerics: hydrogen with the potential cut at 14 bohr, l <= 2, order 8, scaled
    (theta = 0.3) beyond 22 bohr, 20 infinite-element functions (alpha = 0.6)."""
    from ..tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom
    from ..tdse3d.potentials import Coulomb, TruncatedPotential
    b = list(np.round(np.arange(0, 2.0001, 0.25), 10)) + list(np.arange(3.0, 28.0001, 1.0))
    bs = ECSRadialBasis(np.array(b), 8, R0=22.0, theta=0.3, n_inf=20, alpha=0.6)
    return ECSVelocityAtom(TruncatedPotential(Coulomb(1.0), r_cut=14.0, width=4.0), basis=bs, l_max=2, m=0, l_init=0, n_bound=1)


def _irecs_counted(atom, step) -> dict:
    """Route the atom's Arnoldi step through ``step`` (a function of (phi, coef, m_max, tol)) and count the steps and
    the products of p_z; the numerics are untouched (the wrappers return what they are given)."""
    pm = atom._p_matvec
    n = {"steps": 0, "products": 0}

    def products(x):
        n["products"] += 1
        return pm(x)

    def expv(phi, coef, m_max=40, tol=1e-12):
        n["steps"] += 1
        return step(phi, coef, m_max, tol)
    atom._p_matvec, atom._expv = products, expv
    return n


def _irecs_same_bits(a, b) -> bool:
    """Bit for bit (signed zeros included)."""
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes())


def _irecs_validator() -> list:
    import types

    from scipy.linalg import expm

    from ..numerics.propagators import arnoldi_expm
    from ..tdse3d.flux import irecs_surface_run
    from ..tdse3d.pulses import VectorPotentialPulse
    key, out = "engines_krylov", []
    dense, single, split, growing = [], [], [], []
    for seed in (0, 1, 2):
        M, v = _irecs_matrices(seed)
        for name, A in M.items():
            for tau in (0.3, 1.0, 3.0, 6.0, 1.0 - 0.5j):
                ref = expm(-1j * tau * A) @ v
                w, _, _ = arnoldi_expm(lambda x, A=A: A @ x, v, tau)
                dense.append(float(np.linalg.norm(w - ref) / np.linalg.norm(ref)))
                if isinstance(tau, complex):
                    continue
                halved = split if name in ("dissipative", "triangular") else growing
                for tol in (1e-3, 1e-5, 1e-7, 1e-9):
                    w, est, nmv = arnoldi_expm(lambda x, A=A: A @ x, v, tau, tol=tol)
                    (single if nmv <= 40 else halved).append(float(np.linalg.norm(w - ref) / est))
                    w, est, nmv = arnoldi_expm(lambda x, A=A: A @ x, v, tau, tol=tol, m_max=8)
                    (single if nmv <= 8 else halved).append(float(np.linalg.norm(w - ref) / est))
    atom = _irecs_atom()
    shape = (len(atom.l_values), atom.basis.n)
    P = np.array([atom._p_matvec(e.reshape(shape)).ravel() for e in np.eye(shape[0] * shape[1], dtype=complex)]).T
    skew = float(np.max(np.abs(P + P.T)) / np.max(np.abs(P)))
    rng = np.random.default_rng(5)
    psi = np.zeros(shape, complex)
    psi[0] = atom.phi_init
    rnd = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    dense_ir, ratio_ir, nmv_split = [], [], 0
    for Af in (0.5, 3.0, 25.0):
        U = expm(-0.04j * Af * P)
        for s in (psi, rnd, psi + 1e-3 * rnd):
            ref = (U @ s.ravel()).reshape(shape)
            w, _, nmv = arnoldi_expm(atom._p_matvec, s, 0.04 * Af)
            dense_ir.append(float(np.linalg.norm(w - ref) / np.linalg.norm(ref)))
            nmv_split = max(nmv_split, nmv)
            for tol in (1e-3, 1e-6, 1e-9):
                w, est, _ = arnoldi_expm(atom._p_matvec, s, 0.04 * Af, tol=tol)
                ratio_ir.append(float(np.linalg.norm(w - ref) / est))
    worst = max(max(dense), max(dense_ir))
    out.append(ValidationResult(key, "arnoldi_expm_equals_the_dense_exponential", bool(worst < 1e-11 and skew < 1e-14), worst,
                                "exp(-i tau A) v from numerics.propagators.arnoldi_expm (tolerance 1e-12) equals scipy's dense "
                                "expm within 1e-11 relative for random 60 x 60 non-normal, complex skew-symmetric, triangular and "
                                "dissipative matrices (tau = 0.3, 1, 3, 6 and 1 - 0.5i) and for the p_z of the irECS atom of "
                                "engines_numerics (complex skew-symmetric to round-off), with tau up to 1, where the step splits",
                                detail=f"largest relative error {max(dense):.1e} over {len(dense)} random cases (three seeds), "
                                       f"{max(dense_ir):.1e} for the irECS p_z ({P.shape[0]} unknowns, tau = 0.02, 0.12, 1; "
                                       f"up to {nmv_split} products with the split steps); |P + P^T| / max |P| = {skew:.0e}"))
    worst = max(max(single), max(split), max(ratio_ir))
    out.append(ValidationResult(key, "arnoldi_estimate_bounds_the_error", bool(worst < 1.0), worst,
                                "the a-posteriori estimate of arnoldi_expm (the defect of the Krylov solution at the end of the "
                                "step) is never below the true error: on single steps of the four random kinds (tau = 0.3-6, "
                                "tolerances 1e-3 to 1e-9), on split steps (m_max = 8) where the exponential does not amplify "
                                "the earlier substeps (the dissipative and triangular kinds), and on the irECS p_z",
                                detail=f"largest error over estimate {max(single):.2f} on {len(single)} single steps (median "
                                       f"{float(np.median(single)):.2f}), {max(split):.2f} on {len(split)} split steps, "
                                       f"{max(ratio_ir):.2f} on {len(ratio_ir)} irECS steps; outside the criterion, split steps of "
                                       f"the growing kinds (non-normal, skew-symmetric) reach {max(growing):.1f}: their summed "
                                       f"estimate is no bound"))
    new, old = _irecs_atom(), _irecs_atom()
    cn = _irecs_counted(new, types.MethodType(type(new)._expv, new))
    co = _irecs_counted(old, types.MethodType(_irecs_expv_reference, old))
    pulse = VectorPotentialPulse(E0=0.05, omega=1.0, n_cycles=2)
    pairs = []
    a, b = new.run(pulse, dt=0.04, pts_per_cycle=25), old.run(pulse, dt=0.04, pts_per_cycle=25)
    pairs += [(a[k], b[k]) for k in ("t", "dipole", "acceleration", "norm_inner", "phi")]
    pairs += [(np.array(a["populations"][l]), np.array(b["populations"][l])) for l in sorted(a["populations"])]
    sa, sb = irecs_surface_run(new, pulse, 16.0, dt=0.04, pts_per_cycle=25), irecs_surface_run(old, pulse, 16.0, dt=0.04, pts_per_cycle=25)
    pairs += [(sa["phi"], sb["phi"])] + [(sa["record"][k], sb["record"][k]) for k in ("t", "phi", "dphi", "A")]
    same = all(_irecs_same_bits(x, y) for x, y in pairs) and cn == co
    diff = float(max(np.max(np.abs(np.asarray(x) - np.asarray(y))) for x, y in pairs))
    numbers = int(sum(np.asarray(x).size for x, _ in pairs))
    out.append(ValidationResult(key, "irecs_shared_step_reproduces_the_private_step", bool(same and diff == 0.0), diff,
                                "ECSVelocityAtom.run and flux.irecs_surface_run with the irECS step on arnoldi_expm reproduce the "
                                "same runs with the private Arnoldi step bit for bit: every output array "
                                "(dipole, acceleration, inner norm, final state, populations, surface record) and the number of "
                                "steps and products",
                                detail=f"hydrogen on the irECS grid of engines_numerics, 27 eV, E0 = 0.05 a.u., two cycles, steps of "
                                       f"{a['dt']:.4f} a.u.: {numbers} numbers compared, largest difference {diff:.1e}; "
                                       f"{cn['steps']} Arnoldi steps with {cn['products']} products of p_z in both routes"))
    return out


META_IRECS = {
    ("engines_krylov", "arnoldi_expm_equals_the_dense_exponential"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_krylov", "arnoldi_estimate_bounds_the_error"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_krylov", "irecs_shared_step_reproduces_the_private_step"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
}

VALIDATORS_IRECS = {"engines_krylov": _irecs_validator}


# ---------------------------------------------------------------------------------- source3d
_register(BenchmarkDataset(
    key="engines_source3d", library_record=True,
    paper="ultrafastq: the connected dipole kernel of the 3D atom as an emission source",
    reference="sources.atomic3d; Gorlach et al., Nat. Commun. 11, 4598 (2020); Stammer et al., Phys. Rev. Lett. 132, 143603 "
              "(2024); Bauer and Koval, Comput. Phys. Commun. 174, 396 (2006); Halmos, Summa Brasil. Math. 2, 125 (1950)",
    platform="hydrogen on small 3D grids (uniform Numerov and FE-DVR) against the solver's run, the sum over states of the "
             "same discretized Hamiltonian, an independent backward route and the accumulator route, computed in the run; "
             "the aliasing floor of the contraction on the production grid (stored: docs/engine_numbers_atoms_media.py source3d)",
    missing_for_quantitative=["the driven 3D hydrogen photon statistics at production settings (the accumulator route, "
                              "about one core-hour per run; a task of the TDCIS, UPPE and orbit runs)"], **_COMMON))


def _source3d_rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _source3d_eig_bound(kd, ref) -> float:
    """10 eps [n (1 + h E_max/4) + tau E_max]: n Crank-Nicolson steps of condition number 1 + h E_max/4 and the Weyl
    bound eps E_max on every eigenvalue over the span tau (E_max the spectral radius of the grid's Hamiltonian)."""
    n, h, E = kd["n_sub"] * (kd["t_full"].size - 1), kd["dt"], ref["spectral_radius"]
    return float(10 * np.finfo(float).eps * (n * (1 + h * E / 4) + (kd["t_full"][-1] - kd["t_full"][0]) * E))


def _source3d_scale(t_src, orders, omega, env, kmax):
    """The Cauchy-Schwarz scale X_q = (sum_k |P_qk|)^2 max K(t, t) of a contraction (|N|, |M| <= X; coupling 1)."""
    from ..numerics import quadrature
    P = np.exp(1j * np.outer(np.asarray(orders) * omega, t_src)) * (quadrature.weights(t_src) * env)[None, :]
    return np.sum(np.abs(P), axis=1) ** 2 * kmax


def _source3d_driven():
    """The driven setting of the checks: hydrogen (l_max 8, dr 0.2, absorber from 20 a.u.), one cycle of 400 nm at
    E0 = 0.1 a.u. (3.5e14 W/cm^2), 40 samples per cycle; kernels with source times every 3 and every 13 samples."""
    from ..sources.atomic3d import dipole_kernel_3d
    from ..tdse3d.pulses import LibraryPulse
    from ..tdse3d.solver import TDSE3D
    p = LibraryPulse(0.1, 0.114, 1)
    s = TDSE3D(l_max=8, dr=0.2, r_abs=20.0, width=15.0, n_bound=3, l_bound=2)
    run = s.run(p, dt=0.05, pts_per_cycle=40)
    kd = dipole_kernel_3d(s, p, run["t"], stride=3, dt=0.05)
    ka = dipole_kernel_3d(s, p, run["t"], stride=13, dt=0.05, operator="acceleration")
    return p, s, run, kd, ka


def _source3d_backward(p):
    """The forward kernel and the Gram matrix of d psi(t_j) back-propagated to t = 0 with S^-1 = conj S conj (no
    absorber; hydrogen l_max 6), with the largest deviation over the largest |K|."""
    from ..sources.atomic3d import StackPropagator, dipole_kernel_3d
    from ..tdse3d.solver import TDSE3D
    s = TDSE3D(l_max=6, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=2, l_bound=1)
    t = s.run(p, dt=0.05, pts_per_cycle=40, stop_after=1)["t"]
    kd = dipole_kernel_3d(s, p, t, stride=5, dt=0.05)
    n_sub, h = kd["n_sub"], kd["dt"]
    prop = StackPropagator(s, h)
    keep = np.arange(0, t.size, 5)
    psi = np.zeros((1, len(s.l_values), s.grid.n), complex)
    psi[0, 0] = s.phi_init
    dpsi, mean = [], []
    for k in range(keep[-1] + 1):
        if k in keep:
            dpsi.append(prop.apply_cos(psi[0], prop.r))
            mean.append(prop.expect_cos(psi, prop.r)[0])
        if k < keep[-1]:
            for j in range(n_sub):
                prop.step(psi, float(p.field(np.array([t[k] + (j + 0.5) * h]))[0]))
    R = keep.size
    back = np.zeros((R, len(s.l_values), s.grid.n), complex)
    n_in = 0
    for k in range(keep[-1], -1, -1):
        if k in keep:
            back[n_in] = np.conj(dpsi[int(np.searchsorted(keep, k))])
            n_in += 1
        if k > 0:
            for j in range(n_sub - 1, -1, -1):
                prop.step(back[:n_in], float(p.field(np.array([t[k - 1] + (j + 0.5) * h]))[0]))
    X = np.conj(back[::-1]).reshape(R, -1)
    gram = (np.conj(X) @ X.T) * s.grid.dr - np.outer(mean, mean)
    return float(np.max(np.abs(kd["kernel"] - gram)) / np.max(np.abs(gram))), R


def _source3d_reduced_floor() -> dict:
    """The aliasing floor on a reduced grid (hydrogen, dr 0.2, r_max 100; 800 nm, two cycles, sin^2 switching, H3-H21):
    source times every 2.2 and 0.55 a.u. and the limit; the live regression of the stored production table."""
    from ..sources.atomic3d import field_free_photon_numbers
    from ..tdse3d.solver import TDSE3D
    w = 1239.84193 / 800 / AU_EV
    T = 2 * np.pi / w
    tau, h, orders = 2 * T, T / 2400, list(range(3, 22, 2))
    s = TDSE3D(l_max=1, dr=0.2, r_abs=50.0, width=50.0, imag_ampl=0.0, n_bound=1, l_bound=0)
    out = {"limit": [float(x) for x in field_free_photon_numbers(s, orders=orders, omega=w, tau=tau, h=h)["N"]]}
    for npc in (50, 200):
        t = np.linspace(0.0, tau, 2 * npc + 1)
        out[str(npc)] = [float(x) for x in field_free_photon_numbers(s, t, orders=orders, omega=w, h=h,
                                                                     envelope=np.sin(np.pi * t / tau) ** 2)["N"]]
    return out


def _source3d_every_step():
    """Field-free 1s (hydrogen, l_max 1, dr 0.2, r_max 40), 800 nm, two cycles, sin^2 switching, H3, H9, H21: the
    accumulator route with a source time at every step against the closed form on those times, its time integral and the
    floor of source times every 2.2 a.u."""
    from ..sources.atomic3d import field_free_photon_numbers, mode_moments_3d, sum_over_states_kernel
    from ..tdse3d.solver import TDSE3D
    w = 1239.84193 / 800 / AU_EV
    tau = 2 * 2 * np.pi / w
    s = TDSE3D(l_max=1, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=1, l_bound=0)
    t = np.linspace(0.0, tau, 4801)
    env = np.sin(np.pi * t / tau) ** 2
    orders = [3, 9, 21]
    ref = sum_over_states_kernel(s, t[:2])
    acc = mode_moments_3d(s, np.zeros_like(t), t, orders=orders, omega=w, dt=0.05, envelope=env, psi0=ref["psi0"])
    N = np.real(np.diag(acc["normal"]))
    step = field_free_photon_numbers(s, t, orders=orders, omega=w, h=acc["dt"], envelope=env)["N"]
    limit = field_free_photon_numbers(s, orders=orders, omega=w, tau=tau, h=acc["dt"])["N"]
    coarse = field_free_photon_numbers(s, t[::48], orders=orders, omega=w, h=acc["dt"], envelope=env[::48])["N"]
    ident = float(np.max(np.abs(N - step) / _source3d_scale(t, orders, w, env, ref["sum_rule"])))
    return {"identity": ident, "limit_rel": float(np.max(np.abs(N / limit - 1))), "coarse_over_limit": float(np.min(coarse / limit)),
            "n_sub": int(acc["n_sub"]), "n_sources": int(acc["n_sources"]), "steps": int(t.size - 1)}


def _source3d_validator() -> list:
    from ..correlations import cumulants_from_kernel
    from ..modes import harmonic_spec
    from ..sources.atomic3d import (
        dipole_kernel_3d,
        kernel_budget_3d,
        mode_moments_3d,
        run_stack,
        sum_over_states_kernel,
    )
    from ..tdse3d.fedvr import TDSE3DFEDVR
    from ..tdse3d.propagate import HAVE_NUMBA
    from ..tdse3d.solver import TDSE3D
    key, out = "engines_source3d", []
    p, s, run, kd, ka = _source3d_driven()
    psi = np.zeros((len(s.l_values), s.grid.n), complex)
    psi[0] = s.phi_init
    one = run_stack(s, psi, p, run["t"], dt=0.05)
    names = ("dipole", "acceleration", "norm", "phi")
    dev = max(_source3d_rel(one[k][0], run[k]) for k in names)
    bit = all(np.array_equal(one[k][0], run[k]) for k in names)
    out.append(ValidationResult(key, "stack_reproduces_the_solver", bool(dev <= 1e-12), dev,
                                "one state of the stack (StackPropagator, run_stack) reproduces TDSE3D.run: the dipole, the "
                                "acceleration, the norm and the final state within 1e-12 relative",
                                detail=f"hydrogen, l_max 8, dr 0.2, absorber from 20 a.u.; 400 nm, one cycle, E0 = 0.1 a.u., "
                                       f"1,120 steps: largest relative difference {dev:.1e}"
                                       + (" (bit for bit)" if bit else "")))
    dev = max(_source3d_rel(kd["mean_full"], run["dipole"]), _source3d_rel(ka["mean_full"], run["acceleration"]))
    bit = np.array_equal(kd["mean_full"], run["dipole"]) and np.array_equal(ka["mean_full"], run["acceleration"])
    out.append(ValidationResult(key, "kernel_mean_is_the_solver_dipole", bool(dev <= 1e-12), dev,
                                "cell atomic-kernel-3d: the mean dipole and acceleration of a kernel run (dipole_kernel_3d, "
                                "psi and the injected states propagated together) equal those of TDSE3D.run within 1e-12 "
                                "relative",
                                detail=f"the same setting, 14 and 4 source times: largest relative difference {dev:.1e}"
                                       + (" (bit for bit)" if bit else "")))
    cases = []
    t = np.linspace(0.0, 20.0, 101)
    g1 = TDSE3D(l_max=2, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=2, l_bound=1)
    g2 = TDSE3D(l_max=3, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_init=2, l_init=1, n_bound=2, l_bound=1)
    runs = [("1s, dipole", g1, "dipole"), ("1s, acceleration", g1, "acceleration"), ("2p, dipole (s and d blocks)", g2, "dipole")]
    if HAVE_NUMBA:
        runs.append(("1s, dipole, FE-DVR", TDSE3DFEDVR(l_max=2, order=8, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=2,
                                                        l_bound=1), "dipole"))
    for name, g, op in runs:
        k0 = dipole_kernel_3d(g, np.zeros_like(t), t, stride=5, dt=0.05, operator=op,
                              psi0=sum_over_states_kernel(g, t[:2], operator=op)["psi0"])
        ref = sum_over_states_kernel(g, k0["t"], h=k0["dt"], operator=op)
        cases.append((name, float(np.max(np.abs(k0["kernel"] - ref["kernel"])) / ref["sum_rule"]), _source3d_eig_bound(k0, ref)))
    worst = max(d / b for _, d, b in cases)
    out.append(ValidationResult(key, "field_free_kernel_is_the_sum_over_states", bool(worst <= 1.0), float(worst),
                                "the field-free kernel equals sum_n |<n|O|0>|^2 exp(-i (w_n - w_0)(t - t')), w = (4/h) "
                                "arctan(h E/4), over the eigenstates of the same discretized Hamiltonian within the round-off "
                                "bound 10 eps [n (1 + h E_max/4) + tau E_max] of the sum rule (computed: the largest deviation "
                                "over its bound)",
                                detail="; ".join(f"{n} {d:.1e} (bound {b:.1e})" for n, d, b in cases)))
    ratios, herm = [], True
    for k in (kd, ka):
        ev = np.linalg.eigvalsh(k["kernel"])
        ratios.append(float(ev.min() / ev.max()))
        herm = herm and bool(np.array_equal(k["kernel"], k["kernel"].conj().T))
    absorbed = 1.0 - float(run["norm"][-1])
    out.append(ValidationResult(key, "driven_kernel_is_a_covariance", bool(herm and min(ratios) >= -1e-10 and absorbed > 0.01),
                                float(min(ratios)),
                                "the driven kernel is Hermitian and positive semidefinite (smallest over largest eigenvalue at "
                                "least -1e-10) while the absorber removes more than 1 % of the norm: every step is a "
                                "contraction, and Halmos's dilation makes the kernel a Gram matrix",
                                detail=f"dipole kernel {ratios[0]:.1e}, acceleration kernel {ratios[1]:.1e}; the absorber removes "
                                       f"{100 * absorbed:.1f} % of the norm"))
    dev, R = _source3d_backward(p)
    out.append(ValidationResult(key, "upper_triangle_is_the_backward_propagation", bool(dev <= 1e-11), dev,
                                "K(t_j, t_k) = conj K(t_k, t_j) by an independent route: without the absorber the kernel equals "
                                "the Gram matrix of d psi(t_j) back-propagated to t = 0 with S^-1 = conj S conj, within 1e-11 "
                                "of its largest element",
                                detail=f"hydrogen, l_max 6, no absorber, the same pulse, {R} source times: {dev:.1e}"))
    L, N, n_t = len(s.l_values), s.grid.n, run["t"].size
    diffs = []
    for k in (kd, ka):
        b = kernel_budget_3d(L, N, n_t, k["n_sub"], k["stride"])
        diffs += [abs(k["state_steps"] - b["state_steps"]), abs(k["memory_bytes"] - b["memory_bytes"] - b["kernel_bytes"]),
                  abs(k["single_runs"] - (1 + k["n_sources"] / 2))]
    dev = float(max(diffs))
    out.append(ValidationResult(key, "operation_count_is_linear_in_the_source_times", bool(dev == 0.0), dev,
                                "the propagated single-state steps equal n_sub [(n_t - 1) + stride R (R - 1)/2] "
                                "(kernel_budget_3d), R/2 + 1 single runs when stride (R - 1) = n_t - 1, and the memory "
                                "16 [(R + 1) n_l n_r + R^2] bytes, exactly",
                                detail=f"R = {kd['n_sources']} and {ka['n_sources']}: {kd['state_steps']} and {ka['state_steps']} "
                                       f"steps, {kd['single_runs']:.1f} and {ka['single_runs']:.1f} single runs"))
    d = _engine_data("source3d").get("aliasing")
    if d:
        live = _source3d_reduced_floor()
        reg = max(abs(a / b - 1) for k in ("limit", "50", "200") for a, b in zip(live[k], d["reduced"][k]))
        rows = {nc: d[f"cycles_{nc}"] for nc in (2, 8)}
        alias = all(f > 10 * r["limit_max"] for r in rows.values() for x, f in zip(r["spacing"], r["floor_max"]) if x > 0.5)
        falls = all(all(a > b for a, b in zip(r["floor_max"], r["floor_max"][1:])) for r in rows.values())
        two = rows[2]
        i55 = int(np.argmin(np.abs(np.array(two["spacing"]) - 0.552)))
        i22 = int(np.argmin(np.abs(np.array(two["spacing"]) - 2.206)))
        val = float(two["floor_max"][i55])
        ok = bool(alias and falls and reg <= 1e-9)
        detail = (f"hydrogen (dr 0.1, r_max 200), 800 nm, coupling switched with sin^2, largest over H3-H21: two cycles "
                  f"{two['floor_max'][i22]:.1e} g^2 at 2.2 a.u., {val:.1e} at 0.55 a.u., limit {two['limit_max']:.1e}; eight "
                  f"cycles {rows[8]['floor_max'][i22]:.1e}, {rows[8]['floor_max'][i55]:.1e}, limit {rows[8]['limit_max']:.1e}; "
                  f"live regression on the reduced grid {reg:.1e}")
    else:
        val, ok, detail = -1.0, False, "no stored data (run docs/engine_numbers_atoms_media.py source3d)"
    out.append(ValidationResult(key, "aliasing_floor_of_the_source_times", ok, val,
                                "the trapezoid contraction of the kernel with the modes aliases the ground state's continuum "
                                "fluctuations: the field-free photon numbers exceed their limit (the time integral) by more "
                                "than ten times at every source spacing above 0.5 a.u. and fall as the spacing falls, for two- "
                                "and eight-cycle pulses; the reduced grid recomputed within 1e-9 (computed: the largest "
                                "over H3-H21 at 0.55 a.u., two cycles, in units of g^2)",
                                detail=detail))
    modes = harmonic_spec(0.114, [3, 5])
    worst = 0.0
    for k, op, env_full in ((kd, "dipole", np.sin(np.pi * run["t"] / p.tau) ** 2), (ka, "acceleration", np.ones(run["t"].size))):
        e = env_full[::k["stride"]]
        ref = cumulants_from_kernel(e * k["mean"], k["kernel"] * np.outer(e, e), k["t"], modes, 1.0).moments()
        acc = mode_moments_3d(s, p, run["t"], orders=[3, 5], omega=0.114, stride=k["stride"], dt=0.05, operator=op,
                              envelope=env_full)
        X = _source3d_scale(k["t"], [3, 5], 0.114, e, max(np.max(np.real(np.diag(k["kernel"]))), np.max(k["mean"] ** 2)))
        XX = np.sqrt(np.outer(X, X))
        worst = max(worst, float(np.max(np.abs(acc["normal"] - ref.normal) / XX)), float(np.max(np.abs(acc["pair"] - ref.pair) / XX)),
                    float(np.max(np.abs(acc["alpha"] - ref.alpha) / np.sqrt(X))))
    out.append(ValidationResult(key, "accumulator_route_equals_the_kernel_route", bool(worst <= 1e-11), worst,
                                "the moments of the modes from one accumulator per mode (mode_moments_3d) equal those of the "
                                "kernel on the same source times (cumulants_from_kernel) within 1e-11 of their Cauchy-Schwarz "
                                "scale g^2 (sum_k |P_qk|)^2 max K(t, t)",
                                detail=f"H3 and H5 of the driven setting: the dipole with the sin^2 envelope (14 source times) "
                                       f"and the acceleration (4), the absorber on: {worst:.1e}"))
    e = _source3d_every_step()
    ok = e["identity"] <= 1e-11 and e["limit_rel"] <= 1e-3 and e["coarse_over_limit"] > 10 and e["n_sub"] == 1
    out.append(ValidationResult(key, "accumulator_route_at_every_step_does_not_alias", bool(ok), e["limit_rel"],
                                "with a source time at every step the accumulator photon numbers equal the closed form on those "
                                "times within 1e-11 of the Cauchy-Schwarz scale and its time integral within 1e-3, while source "
                                "times every 2.2 a.u. alias them to more than ten times the integral",
                                detail=f"field-free hydrogen 1s, 800 nm, two cycles, sin^2 switching, H3, H9, H21, "
                                       f"{e['n_sources']} source times: closed form {e['identity']:.1e}, integral {e['limit_rel']:.1e}, "
                                       f"floor at 2.2 a.u. at least {e['coarse_over_limit']:.1e} times the integral"))
    return out


META_SOURCE3D = {
    ("engines_source3d", "stack_reproduces_the_solver"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_source3d", "kernel_mean_is_the_solver_dipole"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_source3d", "field_free_kernel_is_the_sum_over_states"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_source3d", "driven_kernel_is_a_covariance"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_source3d", "upper_triangle_is_the_backward_propagation"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_source3d", "operation_count_is_linear_in_the_source_times"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_source3d", "aliasing_floor_of_the_source_times"): dict(
        kind="reference", parameter_source="stored: benchmarks/data/engines/source3d.json (docs/engine_numbers_atoms_media.py source3d)"),
    ("engines_source3d", "accumulator_route_equals_the_kernel_route"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_source3d", "accumulator_route_at_every_step_does_not_alias"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
}
VALIDATORS_SOURCE3D = {"engines_source3d": _source3d_validator}


# ------------------------------------------------------------------------------------ manybody
_register(BenchmarkDataset(
    key="engines_manybody", library_record=True,
    paper="ultrafastq: closed-shell Hartree-Fock, TDCIS with intra- and interchannel "
          "coupling, and the single active electron with core polarization",
    reference="manybody.hartree_fock, manybody.tdcis, manybody.core_polarization; Saito, At. Data Nucl. Data Tables 95, 836 "
              "(2009); Rohringer, Gordon and Santra, PRA 74, 043420 (2006); Greenman et al., PRA 82, 023406 (2010); Chen, "
              "Pabst, Karamatskou and Santra, PRA 91, 032503 (2015); Brabec, Ivanov and Corkum, PRA 54, R2551 (1996)",
    platform="xenon's Hartree-Fock energies against the published limit; the one-electron TDCIS against the SAE solvers, the "
             "continuum states of tdse3d.continuum and first-order perturbation theory; the singlet against the spin-orbital "
             "form; the xenon 4d giant resonance on a reduced grid in the run and at production settings (stored: "
             "docs/engine_numbers_atoms_media.py manybody)",
    missing_for_quantitative=["TDCIS against an R-matrix or surface-flux many-electron code (RMT or tRecX)",
                              "the measured xenon 4d cross-section in absolute units (the height of the resonance is not "
                              "scored: CIS is not gauge invariant)"], **_COMMON))


def _manybody_peak(w_ev, s) -> dict:
    """The maximum of a curve sampled on a uniform grid (the parabola through the largest sample and its neighbours) and
    its full width at half maximum (the half-maximum crossings nearest to the maximum, interpolated linearly; None when a
    crossing lies outside the window)."""
    w, s = np.asarray(w_ev, float), np.asarray(s, float)
    i = int(np.argmax(s))
    peak, height = float(w[i]), float(s[i])
    if 0 < i < s.size - 1:
        den = s[i - 1] - 2 * s[i] + s[i + 1]
        x = 0.5 * (s[i - 1] - s[i + 1]) / den if den != 0 else 0.0
        peak, height = float(w[i] + x * (w[1] - w[0])), float(s[i] - 0.25 * (s[i - 1] - s[i + 1]) * x)
    half = 0.5 * height
    j = i
    while j > 0 and s[j - 1] >= half:
        j -= 1
    k = i
    while k < s.size - 1 and s[k + 1] >= half:
        k += 1
    lo = None if j == 0 else float(w[j - 1] + (half - s[j - 1]) / (s[j] - s[j - 1]) * (w[j] - w[j - 1]))
    hi = None if k == s.size - 1 else float(w[k] + (s[k] - half) / (s[k] - s[k + 1]) * (w[k + 1] - w[k]))
    return {"peak_ev": peak, "height_mb": height, "lo_ev": lo, "hi_ev": hi,
            "fwhm_ev": None if lo is None or hi is None else hi - lo}


def _manybody_g2(m: dict) -> bool:
    """Gate G2's criterion for one model: the maximum within 15 eV of 100 eV and the full width at half maximum within
    15 eV of 40 eV (the measured hump as described by Chen et al., Phys. Rev. A 91, 032503 (2015))."""
    return bool(m["fwhm_ev"] is not None and abs(m["peak_ev"] - 100.0) <= 15.0 and abs(m["fwhm_ev"] - 40.0) <= 15.0)


def _manybody_txt(m: dict) -> str:
    w = "open" if m["fwhm_ev"] is None else f"{m['fwhm_ev']:.0f} eV"
    return f"{m['peak_ev']:.0f} eV, FWHM {w}, {m['height_mb']:.0f} Mb"


def _manybody_first_order(TP, p, E, Ip):
    """dP/dE = sigma(omega) |E(omega)|^2 / (4 pi^2 alpha omega), omega = E + I_p, with sigma from the continuum states of
    tdse3d.continuum (first-order perturbation theory for the pulse p)."""
    from ..tdse3d.continuum import FINE_STRUCTURE, photoionization_cross_section
    om = np.asarray(E) + Ip
    sig = photoionization_cross_section(TP, 1, 0, om)["sigma"]
    tt = np.linspace(0.0, p.tau, 20001)
    Ew = np.array([np.trapezoid(p.field(tt) * np.exp(1j * x * tt), tt) for x in om])
    return sig * np.abs(Ew) ** 2 / (4 * np.pi**2 * FINE_STRUCTURE * om)


def _manybody_tsurff_first_order() -> tuple:
    """Hydrogen with its Coulomb tail cut at 20 a.u., a weak four-cycle pulse (E0 = 0.005 a.u., omega = 2 a.u.): the
    channel tSURFF of the one-electron TDCIS (surface at 25 a.u., 90 a.u. after the pulse) over first-order theory."""
    from ..manybody.hartree_fock import CentralPotentialReference
    from ..manybody.tdcis import TDCIS, channel_spectra
    from ..tdse3d.fedvr import FEDVRGrid
    from ..tdse3d.potentials import Coulomb, TruncatedPotential
    from ..tdse3d.pulses import LibraryPulse
    TP = TruncatedPotential(Coulomb(1.0), 20.0, 5.0)
    ref = CentralPotentialReference(TP, FEDVRGrid(np.arange(0, 100.0 + 1e-9, 2.0), 10))
    e = TDCIS(ref, hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=2, e_cut=15.0,
              cap=(40.0, 5e-4, 2))
    p = LibraryPulse(0.005, 2.0, 4.0)
    T = p.tau + 90.0
    run = e.run(p, np.linspace(0.0, T, int(round(T / 0.2)) + 1), surface=25.0, observe_every=100000)
    E = np.linspace(1.0, 2.0, 11)
    dP = list(channel_spectra(run["surface"], E, n_theta=12, refine=4)["channels"].values())[0]["dPdE"]
    return dP / _manybody_first_order(TP, p, E, -ref.energies[(1, 0)]) - 1, E


def _manybody_xenon_reduced(hf) -> dict:
    """The 4d giant resonance on the reduced grid of the check: xenon on the default Hartree-Fock grid, holes 4d, 5s and
    5p, waves l <= 3, particle orbitals below 6 hartree, the CAP from 25 a.u. (eta 1e-2), 60-200 eV in 2 eV steps."""
    from ..manybody.tdcis import TDCIS
    w_ev = np.arange(60.0, 200.0 + 1e-9, 2.0)
    out = {}
    for cp in ("none", "intra", "full"):
        e = TDCIS(hf, [(4, 2), (5, 0), (5, 1)], l_max=3, parity=-1, coupling=cp, e_cut=6.0, cap=(25.0, 1e-2, 2))
        out[cp] = _manybody_peak(w_ev, e.cross_section(w_ev / AU_EV)["sigma_mb"])
        out["dim"] = int(e.dim)
    return out


def _manybody_validator() -> list:
    from ..manybody.core_polarization import PolarizedCoreSAE
    from ..manybody.hartree_fock import HF_REFERENCE, CentralPotentialReference, atomic_grid, hartree_fock
    from ..manybody.tdcis import TDCIS, SAEEigenbasis
    from ..tdse3d.continuum import photoionization_cross_section
    from ..tdse3d.fedvr import TDSE3DFEDVR, FEDVRGrid
    from ..tdse3d.potentials import Coulomb, TongLin
    from ..tdse3d.pulses import LibraryPulse
    key, out = "engines_manybody", []
    # (1) xenon at the Hartree-Fock limit
    xe = hartree_fock("Xe")
    ref = HF_REFERENCE["Xe"]
    dE = float(xe.total_energy - ref["E"])
    deps = {f"{n}{'spdf'[l]}": float(xe.energies[(n, l)] - v) for (n, l), v in ref["eps"].items()}
    worst = max(abs(v) for v in deps.values())
    vir = float(xe.virial_ratio - 2.0)
    out.append(ValidationResult(key, "hf_xenon_reproduces_the_hartree_fock_limit",
                                bool(abs(dE) <= 1e-5 and worst <= 1e-6 and abs(vir) <= 1e-6), dE,
                                "closed-shell Hartree-Fock of xenon on the default FE-DVR grid: the total energy within 1e-5 "
                                "hartree of the Hartree-Fock limit of Saito (2009), the 4d, 5s and 5p orbital energies within "
                                "1e-6 hartree (the table's six decimals) and the virial ratio -V/T within 1e-6 of 2 (computed: "
                                "E - E_limit, hartree)",
                                detail=f"{xe.grid.n} grid points to r = 40 a.u. (order 10): E = {xe.total_energy:.9f} hartree "
                                       f"({dE:+.1e}); orbital energies "
                                       + ", ".join(f"{k} {xe.energies[(int(k[0]), 'spdf'.index(k[1]))]:.6f} ({v:+.1e})"
                                                   for k, v in deps.items())
                                       + f" hartree; -V/T - 2 = {vir:+.1e}; {xe.info['iterations']} SCF iterations"))
    # (2) cell sae-polarization-zero: zero polarizability is the SAE run
    kw = dict(l_max=3, bounds=np.arange(0, 30.0 + 1e-9, 2.0), order=10, r_abs=20.0, width=10.0, imag_ampl=10.0)
    p = LibraryPulse(0.05, 0.3, 2.0)
    a = TDSE3DFEDVR(TongLin("Ar"), **kw).run(p, dt=0.1, pts_per_cycle=16)
    b = PolarizedCoreSAE(TongLin("Ar"), alpha_c=0.0, r_c=1.0, **kw).run(p, dt=0.1, pts_per_cycle=16)
    names = ("dipole", "acceleration", "norm", "phi")
    dev = max(float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))) for k in names)
    bit = all(bool(np.array_equal(a[k], b[k])) for k in names)
    out.append(ValidationResult(key, "zero_polarizability_is_the_sae_run_bit_for_bit", bool(bit and dev == 0.0), dev,
                                "cell sae-polarization-zero: the single active electron with core polarization at alpha_c = 0 "
                                "(PolarizedCoreSAE) reproduces TDSE3DFEDVR.run bit for bit: the dipole, the acceleration, the "
                                "norm and the final state (computed: the largest absolute difference)",
                                detail=f"argon (Tong-Lin), l_max 3, FE-DVR to r = 30 a.u. (order 10), absorber from 20 a.u.; "
                                       f"E0 = 0.05 a.u., omega = 0.3 a.u., two cycles, {np.asarray(a['dipole']).size} samples: "
                                       + ("bit for bit" if bit else f"largest difference {dev:.1e}")))
    # (3) cell tdcis-single-orbital: one hole of a one-electron potential is the SAE TDSE in the same eigenbasis and
    # propagator
    bounds = np.arange(0, 30.0 + 1e-9, 2.0)
    g = FEDVRGrid(bounds, 10)
    p = LibraryPulse(0.05, 0.5, 2.0)
    n_t = 40
    sample = p.tau / n_t
    n_sub = int(np.ceil(sample / 0.32 - 1e-9))
    ts = np.arange(n_t * n_sub + 1) * (sample / n_sub)
    e = TDCIS(CentralPotentialReference(Coulomb(1.0), g), hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital",
              coupling="none", l_max=3, e_cut=30.0)
    dc = e.run(p, ts, observe_every=n_sub)["dipole"][:n_t]
    ds = SAEEigenbasis(Coulomb(1.0), g, l_max=3, e_cut=30.0).run(p, ts, observe_every=n_sub)["dipole"][:n_t]
    ident, dmax = float(np.max(np.abs(dc - ds))), float(np.max(np.abs(ds)))
    out.append(ValidationResult(key, "one_electron_tdcis_is_the_sae_tdse", bool(ident <= 1e-11 and dmax > 0.1), ident,
                                "cell tdcis-single-orbital: TDCIS for one electron in a central potential (the occupied set "
                                "its ground state, the Fock operator T + V, one spin-orbital hole, no coupling) reproduces the "
                                "SAE TDSE in the same eigenbasis with the same CFM4 propagator (SAEEigenbasis) within 1e-11 "
                                "on dipoles above 0.1",
                                detail=f"hydrogen, l_max 3, FE-DVR to r = 30 a.u. (order 10), the eigenbasis below 30 hartree; "
                                       f"E0 = 0.05 a.u., omega = 0.5 a.u., two cycles, {n_t} samples, CFM4 steps of "
                                       f"{sample / n_sub:.3f} a.u.: largest difference {ident:.1e} on dipoles up to {dmax:.2f}"))
    # (4) the independent routes: Crank-Nicolson on the grid, the continuum states of tdse3d.continuum
    errs, hs = [], []
    for dt in (0.1, 0.05):
        r = TDSE3DFEDVR(Coulomb(1.0), l_max=3, bounds=bounds, order=10, r_abs=30.0, width=1.0).run(p, dt=dt,
                                                                                                   pts_per_cycle=n_t // 2)
        errs.append(float(np.max(np.abs(np.asarray(r["dipole"]) - dc))))
        hs.append(float(r["dt"]))
    order = abs(errs[0] / errs[1] / (hs[0] / hs[1]) ** 2 - 1)
    w = np.array([0.8, 1.0, 1.5, 2.0])
    k6 = photoionization_cross_section(Coulomb(1.0), 1, 0, w)["sigma"]
    eh = TDCIS(CentralPotentialReference(Coulomb(1.0), FEDVRGrid(np.arange(0, 150.0 + 1e-9, 2.0), 10)),
               hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=1, parity=-1, e_cut=10.0,
               cap=(80.0, 3e-4, 2))
    Hm = eh.hamiltonian_matrix()
    sl = float(np.max(np.abs(eh.cross_section(w, H=Hm)["sigma"] / k6 - 1)))
    sv = float(np.max(np.abs(eh.cross_section(w, form="velocity", H=Hm)["sigma"] / k6 - 1)))
    ps = eh.partial_cross_sections(w, H=Hm, method="solve")
    fl = float(np.max(np.abs(ps["sigma_total"] - ps["sigma_resonant"])) / np.max(k6))
    out.append(ValidationResult(key, "one_electron_tdcis_meets_the_grid_tdse_and_the_continuum_states",
                                bool(order <= 0.1 and max(sl, sv) <= 1e-3 and fl <= 1e-10), max(sl, sv),
                                "the one-electron TDCIS against independent routes of the library: TDSE3DFEDVR (Crank-Nicolson) "
                                "within its second-order error (the deviations at two steps scale as the step ratio squared "
                                "within 10 %); sigma = 4 pi alpha omega Im alpha(omega) of the CAP resolvent equal to the "
                                "cross-section of the continuum states of tdse3d.continuum within 1e-3 in the length and the "
                                "velocity form for photoelectron momenta 0.77-1.73, and the CAP-flux decomposition equal to "
                                "the resolvent's resonant part within 1e-10 of the cross-section (computed: the largest "
                                "relative deviation of sigma)",
                                detail=f"Crank-Nicolson: {errs[0]:.2e} and {errs[1]:.2e} at steps {hs[0]:.4f} and {hs[1]:.4f} "
                                       f"(ratio over the squared step ratio - 1: {order:.1e}); hydrogen in a box of 150 a.u., "
                                       f"the CAP from 80 a.u. (eta 3e-4), omega 0.8-2.0 a.u.: length {sl:.1e}, velocity "
                                       f"{sv:.1e}, CAP flux {fl:.1e}"))
    # (5) the spin-orbital form with zero splitting is the singlet form
    neon = hartree_fock("Ne", grid=atomic_grid(10, 20.0, order=8, growth=1.5, h_max=2.0))
    p = LibraryPulse(0.1, 1.0, 1.0)
    t = np.linspace(0, p.tau, 31)
    kw = dict(l_max=2, coupling="full", e_cut=10.0)
    o1 = TDCIS(neon, [(2, 0), (2, 1)], mirror=True, **kw).run(p, t)
    o2 = TDCIS(neon, [(2, 0), (2, 1)], spin="spin_orbital", **kw).run(p, t)
    dev = float(np.max(np.abs(o1["dipole"] - o2["dipole"])))
    dpop = abs(float(o1["hole_populations"][-1].sum() - o2["hole_populations"][-1].sum()))
    dnorm = max(float(np.max(np.abs(o["norm"] - 1))) for o in (o1, o2))
    dmax = float(np.max(np.abs(o1["dipole"])))
    out.append(ValidationResult(key, "spin_orbital_form_with_zero_splitting_is_the_singlet_form",
                                bool(dev <= 1e-10 and dpop <= 1e-10 and dmax > 1e-2 and dnorm <= 1e-9), dev,
                                "neon (holes 2s and 2p, interchannel coupling, l_max 2) in a one-cycle pulse: the spin-orbital "
                                "form with zero splitting gives the dipole and the hole populations of the singlet form (m >= 0 "
                                "by the mirror symmetry) within 1e-10 on dipoles above 1e-2, and the norm stays 1 within 1e-9 "
                                "without absorption",
                                detail=f"E0 = 0.1 a.u., omega = 1 a.u., 30 CFM4 steps: dipole {dev:.1e} (largest dipole "
                                       f"{dmax:.2f}), hole populations {dpop:.1e}, norm {dnorm:.1e}"))
    # (6) channel tSURFF against first-order perturbation theory
    rel, E = _manybody_tsurff_first_order()
    dev = float(np.max(np.abs(rel)))
    out.append(ValidationResult(key, "channel_tsurff_gives_first_order_photoionization", bool(dev <= 5e-3), dev,
                                "hydrogen with its Coulomb tail cut at 20 a.u. (TruncatedPotential) in a weak four-cycle pulse "
                                "(E0 = 0.005 a.u., omega = 2 a.u.): the channel tSURFF of the one-electron TDCIS (surface at "
                                "25 a.u., 90 a.u. after the pulse) equals first-order perturbation theory, dP/dE = "
                                "sigma |E(omega)|^2/(4 pi^2 alpha omega) with sigma from the continuum states of "
                                "tdse3d.continuum, within 5e-3 for E = 1-2 hartree",
                                detail=f"{E.size} energies: largest deviation {dev:.1e}, mean {float(np.mean(rel)):+.1e}"))
    # (7) cell tdcis-xenon-giant-resonance: the xenon 4d giant resonance needs the interchannel coupling
    red = _manybody_xenon_reduced(xe)
    live = _manybody_g2(red["full"]) and not _manybody_g2(red["intra"])
    d = _engine_data("manybody").get("xenon")
    if d:
        m = {k: d["models"][k]["length"] for k in ("none", "intra", "full")}
        val = float(m["intra"]["peak_ev"] - m["full"]["peak_ev"])
        ok = bool(live and _manybody_g2(m["full"]) and not _manybody_g2(m["intra"]))
        detail = (f"production (Hartree-Fock on {d['hf']['n_points']} points, CIS dimension {d['models']['full']['dim']}, "
                  f"length form): full {_manybody_txt(m['full'])}; intra {_manybody_txt(m['intra'])}; none "
                  f"{_manybody_txt(m['none'])}; reduced grid of the check (CIS dimension {red['dim']}, 2 eV steps): full "
                  f"{_manybody_txt(red['full'])}; intra {_manybody_txt(red['intra'])}; none {_manybody_txt(red['none'])}; "
                  f"measured near 100 eV, about 40 eV wide")
    else:
        val, ok = float(red["intra"]["peak_ev"] - red["full"]["peak_ev"]), False
        detail = "no stored data (run docs/engine_numbers_atoms_media.py manybody)"
    out.append(ValidationResult(key, "xenon_giant_resonance_needs_interchannel_coupling", ok, val,
                                "cell tdcis-xenon-giant-resonance: with interchannel coupling the xenon cross-section "
                                "(TDCIS, holes 4d, 5s and 5p) peaks within 15 eV of 100 eV with a full width at half maximum "
                                "within 15 eV of 40 eV (the measured hump), and with the coupling restricted to the active hole "
                                "it does not; at production settings (stored) and on a reduced grid computed in the check "
                                "(computed: the intrachannel peak minus the interchannel peak at production settings, eV)",
                                detail=detail))
    return out


META_MANYBODY = {
    ("engines_manybody", "hf_xenon_reproduces_the_hartree_fock_limit"): dict(
        kind="reference", parameter_source="published: S. L. Saito, At. Data Nucl. Data Tables 95, 836 (2009), as listed "
                                           "in Table 1 of arXiv:2108.05850"),
    ("engines_manybody", "zero_polarizability_is_the_sae_run_bit_for_bit"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_manybody", "one_electron_tdcis_is_the_sae_tdse"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_manybody", "one_electron_tdcis_meets_the_grid_tdse_and_the_continuum_states"): dict(
        kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_manybody", "spin_orbital_form_with_zero_splitting_is_the_singlet_form"): dict(
        kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_manybody", "channel_tsurff_gives_first_order_photoionization"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_manybody", "xenon_giant_resonance_needs_interchannel_coupling"): dict(
        kind="reference", parameter_source="stored: benchmarks/data/engines/manybody.json (docs/engine_numbers_atoms_media.py manybody)"),
}
VALIDATORS_MANYBODY = {"engines_manybody": _manybody_validator}


# -------------------------------------------------------------------------------------- orbits
_register(BenchmarkDataset(
    key="engines_orbits", library_record=True,
    paper="ultrafastq: Coulomb orbits for photoelectrons, the semiclassical two-step model "
          "and Coulomb quantum orbits",
    reference="strong_field.orbits; Shvetsov-Shilovski et al., PRA 94, 013415 (2016); Lai et al., PRA 92, 043407 (2015); "
              "Maxwell et al., PRA 96, 023420 (2017); Brennecke, Eicke and Lein, PRL 124, 153202 (2020)",
    platform="closed forms and two routes of the library (the saddle-point SFA for Z = 0 and as Z -> 0, the numerical SFA of "
             "sfa_photoelectrons, the Kepler map, the ADK Coulomb factor); hydrogen at 800 nm, 1e14 W/cm^2, four cycles, "
             "against the library's 3D TDSE (stored: docs/engine_numbers_atoms_media.py orbits_tdse3d); argon's back-rescattered "
             "plateau of the photoelectron and bunching runs from classical ensembles (stored: docs/engine_numbers_atoms_media.py orbits_argon)",
    missing_for_quantitative=["hydrogen's momentum map against a 3D TDSE with the full Coulomb tail (iSURF on irECS, a "
                              "cluster run) and against eTraj.jl",
                              "argon's plateau with quantum orbits (the classical ensembles carry no interference) and at "
                              "2 % statistical precision (about 1e6 orbits per run)"], **_COMMON))


def _orbits_pulse(n_cycles: float):
    """The pulse of the checks: sin^2 field envelope, omega = 0.057 a.u. (800 nm), 1e14 W/cm^2, CEP 0."""
    from ..strong_field.orbits import Sin2Pulse
    return Sin2Pulse(math.sqrt(1e14 / 3.50944758e16), 0.057, n_cycles)


def _orbits_measures(E, x, w, S, omega, lo, hi, ref=None) -> dict:
    """The measures of the hydrogen study, fixed before the comparison, on the direct region lo <= E <= hi: the spectrum
    dP/dE = 2 pi sum_x w S normalized to unit area, its envelope (running mean over one photon energy), its ATI peaks
    (local maxima), the forward-backward asymmetry, <cos^2 theta> and the normalized (E, theta) density.  With ``ref``
    (the 3D TDSE) also M1, the rms of log10 of the envelopes' ratio away from the edges of the running mean; M2, the mean
    distance of each reference peak to the nearest peak; M3 and M4, the asymmetry and <cos^2 theta>; M5, the Hellinger
    distance of the densities.  E (n_E,), x = cos(theta) nodes (ascending), w their weights in cos(theta), S = dP/dE
    dOmega (n_E, n_x)."""
    E, x, w, S = (np.asarray(a, float) for a in (E, x, w, S))
    m = (E >= lo) & (E <= hi)
    Eg, S = E[m], np.clip(S[m], 0.0, None)
    dPdE = 2 * np.pi * (S * w[None, :]).sum(1)
    dE = np.gradient(Eg)
    spec = dPdE / np.sum(dPdE * dE)
    k = max(int(round(omega / np.mean(np.diff(Eg)))), 1)
    env = np.convolve(spec, np.ones(k) / k, mode="same")
    pk = np.nonzero((spec[1:-1] > spec[:-2]) & (spec[1:-1] > spec[2:]))[0] + 1
    fw = (S[:, x > 0] * w[None, x > 0]).sum(1) @ dE
    bw = (S[:, x < 0] * w[None, x < 0]).sum(1) @ dE
    P2 = S * w[None, :] * dE[:, None]
    P2 = P2 / P2.sum()
    out = {"E": Eg, "spec": spec, "env": env, "peaks": Eg[pk], "asym": float((fw - bw) / (fw + bw)),
           "cos2": float(np.sum(P2 * x[None, :] ** 2)), "P2": P2}
    if ref is not None:
        sl = slice(k, -k)
        out["M1"] = float(np.sqrt(np.mean(np.log10(env[sl] / ref["env"][sl]) ** 2)))
        out["M2"] = (float(np.mean([np.min(np.abs(out["peaks"] - e)) for e in ref["peaks"]])) if out["peaks"].size
                     else None)
        out["M3"], out["M4"] = out["asym"], out["cos2"]
        out["M5"] = float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(P2 * ref["P2"])))))
    return out


def _orbits_kepler_starts() -> tuple:
    """Twelve unbound Coulomb orbits without close collisions (|L| > 0.5, E > 0.05; seed 1)."""
    rng = np.random.default_rng(1)
    r0 = rng.normal(size=(400, 2)) * 5
    v0 = rng.normal(size=(400, 2)) * 0.6
    L = r0[:, 0] * v0[:, 1] - r0[:, 1] * v0[:, 0]
    E = 0.5 * np.sum(v0**2, 1) - 1 / np.linalg.norm(r0, axis=1)
    sel = (np.abs(L) > 0.5) & (E > 0.05)
    return r0[sel][:12], v0[sel][:12]


def _orbits_identity() -> dict:
    """Cell coulomb-orbits-sfa-identity: the quantum orbits of Z = 0 against the saddle-point SFA, term by term (two cycles, three momenta)."""
    from ..strong_field.orbits import coulomb_potential, coulomb_quantum_orbits, sfa_saddle_amplitudes
    P = _orbits_pulse(2)
    pz, px = np.array([0.3, -0.5, 0.6]), np.array([0.2, 0.1, 0.05])
    spa = sfa_saddle_amplitudes(P, 0.5, pz, px)
    cq = coulomb_quantum_orbits(P, 0.5, pz, px, potential=coulomb_potential(0.0), n_t0=12, n_pperp=12)
    worst, single, n_terms = 0.0, True, 0
    for i in range(pz.size):
        for h in range(spa["terms"].shape[1]):
            b = spa["terms"][i, h]
            sel = (cq["target"] == i) & (cq["family"] == h)
            if abs(b) > 1e-8 * abs(spa["M"][i]):
                n_terms += 1
                single = single and int(sel.sum()) == 1
                if sel.any():
                    worst = max(worst, float(np.max(np.abs(cq["amplitude"][sel] / b - 1))))
    return {"term_max_rel": worst, "one_orbit_per_term": bool(single), "n_terms": n_terms,
            "M_max_rel": float(np.max(np.abs(cq["M"] / spa["M"] - 1))),
            "J3D_minus_1": float(np.max(np.abs(cq["J3D"] - 1))), "types": sorted({int(v) for v in cq["type"]}),
            "nu": sorted({int(v) for v in cq["nu"]}), "n_orbits": int(cq["target"].size)}


def _orbits_z_limit() -> dict:
    """The quantum orbits as Z -> 0 against the saddle-point SFA (two cycles, two momenta, Z = 1e-2, 1e-3, 1e-4)."""
    from ..strong_field.orbits import coulomb_quantum_orbits, sfa_saddle_amplitudes
    P = _orbits_pulse(2)
    pz, px = np.array([0.3, -0.5]), np.array([0.2, 0.1])
    spa = sfa_saddle_amplitudes(P, 0.5, pz, px)["M"]
    dev = []
    for Z in (1e-2, 1e-3, 1e-4):
        cq = coulomb_quantum_orbits(P, 0.5, pz, px, potential=Z, n_t0=12, n_pperp=12, r_min_cut=1.0)
        dev.append(float(np.max(np.abs(cq["M"] / spa - 1))))
    return {"Z": [1e-2, 1e-3, 1e-4], "deviation": dev, "ratio": dev[1] / dev[2]}


def _orbits_spa_numerical() -> dict:
    """Cell saddle-sfa-numerical-sfa: the saddle-point SFA of the hydrogenic state (orders 0 and 1 at the pole of the dipole) against the
    numerical SFA of semiclassical.sfa_photoelectrons (three cycles, 0.05-1.6 U_p, angles 0, 1 and pi rad)."""
    from ..semiclassical.sfa_photoelectrons import sfa_photoelectron_amplitudes
    from ..strong_field.orbits import sfa_saddle_amplitudes
    P = _orbits_pulse(3)
    t = np.linspace(0, P.t_end, 12001)
    en = np.linspace(0.05, 1.6, 10) * P.Up
    an = np.array([0.0, 1.0, np.pi])
    num = sfa_photoelectron_amplitudes(P.Ez(t), t, 0.5, en, an, rescattering=False)["M0"]
    p = np.sqrt(2 * en)[:, None]
    err = []
    for order in (0, 1):
        M = sfa_saddle_amplitudes(P, 0.5, p * np.cos(an), p * np.sin(an), order=order)["M"]
        err.append(float(np.sqrt(np.sum(np.abs(M - num) ** 2) / np.sum(np.abs(num) ** 2))))
    E0 = math.sqrt(1e14 / 3.50944758e16)
    eps = math.sqrt((1 + (0.057 / E0) ** 2) * E0)
    return {"order0": err[0], "order1": err[1], "eps": eps, "tol_order0": eps, "tol_order1": 0.5 * eps**2}


def _orbits_kepler() -> dict:
    """The integrator and the Kepler asymptote: invariance of the map and of the asymptotic phase along 1e3 and 1e4 a.u.
    of integration, the 1/T approach, the complex-step Jacobian, energy conservation and time reversal."""
    from ..strong_field.orbits import kepler_asymptotics, propagate
    r0, v0 = _orbits_kepler_starts()
    k0 = kepler_asymptotics(r0, v0, 1.0, t=0.0)
    inv, ph, dev = [], [], []
    for T in (1e3, 1e4):
        o = propagate(None, 1.0, 0.0, r0, v0, T, rtol=1e-12, atol=1e-14)
        kT = kepler_asymptotics(o["r"], o["v"], 1.0, t=T)
        inv.append(float(np.max(np.abs(kT["p"] - k0["p"]))))
        ph.append(float(np.max(np.abs(o["phase"] + kT["phase"] - k0["phase"]))))
        dev.append(np.abs(o["v"] - k0["p"]).max(axis=1))
    J = kepler_asymptotics(r0, v0, 1.0, jacobian=True)["jacobian"]
    h, x = 1e-6, np.concatenate([r0, v0], 1)
    jac = 0.0
    for j in range(4):
        xp, xm = x.copy(), x.copy()
        xp[:, j] += h
        xm[:, j] -= h
        fd = (kepler_asymptotics(xp[:, :2], xp[:, 2:], 1.0)["p"] - kepler_asymptotics(xm[:, :2], xm[:, 2:], 1.0)["p"]) / (2 * h)
        jac = max(jac, float(np.max(np.abs(fd - J[:, :, j]))))

    def energy(r, v):
        return 0.5 * np.sum(v**2, 1) - 1 / np.linalg.norm(r, axis=1)
    o = propagate(None, 1.0, 0.0, r0, v0, 300.0, rtol=1e-11, atol=1e-13)
    P = _orbits_pulse(2)
    fw = propagate(P, 1.0, 20.0, r0, v0, P.t_end, rtol=1e-11, atol=1e-13)
    bw = propagate(P, 1.0, P.t_end, fw["r"], fw["v"], 20.0, phase0=fw["phase"], rtol=1e-11, atol=1e-13)
    return {"invariant": max(inv), "phase": max(ph), "ratio": float(np.median(dev[0] / dev[1])), "jacobian": jac,
            "jacobian_scale": max(1.0, float(np.abs(J).max())),
            "energy": float(np.max(np.abs(energy(o["r"], o["v"]) / energy(r0, v0) - 1))),
            "reversal_r": float(np.max(np.abs(bw["r"] - r0))), "reversal_v": float(np.max(np.abs(bw["v"] - v0))),
            "reversal_phase": float(np.max(np.abs(bw["phase"])))}


def _orbits_subbarrier() -> dict:
    """The sub-barrier Coulomb integral in a constant field (p_perp = 0) against the ADK factor (2 kappa^3/F)^(Z/kappa)."""
    from ..strong_field.orbits import subbarrier_coulomb

    class Static:
        """A constant field F along z: A_z = -F t, alpha_z = -F t^2 / 2 (complex t)."""

        def __init__(self, F):
            self.F = F

        def Az(self, t):
            return -self.F * np.asarray(t)

        def alpha_z(self, t):
            return -0.5 * self.F * np.asarray(t) ** 2
    cases = ((0.5, 1.0, 0.05), (0.9036, 1.0, 0.08), (0.5792, 2.0, 0.04))
    dev = []
    for Ip, Z, F in cases:
        kappa = math.sqrt(2 * Ip)
        C = subbarrier_coulomb(Static(F), np.array([10.0 + 1j * kappa / F]), 0.0, F * 10.0, Ip, Z)
        dev.append(float(abs(np.exp(1j * C[0]) / (2 * kappa**3 / F) ** (Z / kappa) - 1)))
    return {"cases": [list(c) for c in cases], "deviation": dev, "max": max(dev)}


def _orbits_drift() -> dict:
    """SCTS with Z = 0 (two cycles, 40 orbits per start): the simple-man drift, J = 1, nu = 0 and the SFA action."""
    from ..strong_field.orbits import coulomb_potential, scts_ensemble
    P = _orbits_pulse(2)
    out = {}
    for init in ("adk", "nonadiabatic"):
        ens = scts_ensemble(P, 0.5, 40, potential=coulomb_potential(0.0), initial=init, prefactor=True, rtol=1e-11,
                            atol=1e-13, rng=np.random.default_rng(3))
        g = ens["good"]
        drift = np.stack([ens["v0"][:, 0], ens["v0"][:, 1] - P.Az(ens["t0"])], 1)
        r = {"n_good": int(g.sum()), "drift": float(np.max(np.abs(ens["p"][g] - drift[g]))),
             "J3D_minus_1": float(np.max(np.abs(ens["J3D"][g] - 1))), "nu_zero": bool(np.all(ens["nu"][g] == 0))}
        if init == "adk":
            p, t0 = ens["p"][g], ens["t0"][g]
            S = (0.5 * np.sum(p**2, 1) + 0.5) * t0 + p[:, 1] * P.alpha_z(t0) + 0.5 * P.intA2(t0)
            r["p_par"] = float(np.max(np.abs(p[:, 1] + P.Az(t0))))
            r["phase"] = float(np.max(np.abs(ens["phase"][g] - S)))
        out[init] = r
    return out


def _orbits_hydrogen_measures(tdse: dict, h: dict) -> dict:
    """The measures of the quantum orbits (full and truncated Coulomb potential) and of the saddle-point SFA against the
    3D TDSE on the orbits' grid (the TDSE's energies and angles, every third and fourth; weights by np.gradient of
    cos(theta)), from the shipped maps; and the TDSE's asymmetry and <cos^2 theta> on its full grid."""
    E = np.asarray(tdse["energies"], float)
    x = np.asarray(tdse["cos_theta"], float)
    S = np.asarray(tdse["dPdE_dOmega"], float)
    ie, ia = np.asarray(h["ie"], int), np.asarray(h["ia"], int)
    lo, hi, om = float(h["window"][0]), float(h["window"][1]), float(h["omega"])
    full = _orbits_measures(E, x, np.asarray(tdse["weights"], float), S, om, lo, hi)
    xs = x[ia]
    o = np.argsort(xs)
    xs = xs[o]
    ws = np.gradient(xs)
    ref = _orbits_measures(E[ie], xs, ws, S[np.ix_(ie, ia)][:, o], om, lo, hi)
    out = {"tdse": {"asym": ref["asym"], "cos2": ref["cos2"], "n_peaks": int(ref["peaks"].size)},
           "tdse_full_grid": {"asym": full["asym"], "cos2": full["cos2"], "n_peaks": int(full["peaks"].size)}}
    for name in ("cqsfa_full", "cqsfa_truncated", "sfa"):
        M = np.asarray(h["models"][name]["M_re"], float) + 1j * np.asarray(h["models"][name]["M_im"], float)
        dens = (np.sqrt(2 * E[ie])[:, None] * np.abs(M) ** 2)[:, o]
        r = _orbits_measures(E[ie], xs, ws, dens, om, lo, hi, ref)
        out[name] = {k: r[k] for k in ("M1", "M2", "M3", "M4", "M5")}
    return out


def _orbits_argon_rows(ar: dict, r8: dict, plateau: dict) -> dict:
    """Argon's plateau over direct electrons (4-8 U_p over <= 2 U_p) in the cones of 10 and 20 degrees about the axis,
    with the full Tong-Lin potential and with its tail screened at 1 a.u., against the 3D TDSE of the photoelectron and
    bunching runs and the gap that quantitative rescattering leaves."""
    rows = {}
    for key, run in ar["runs"].items():
        k8 = f"x{run['x']:g}_length_dt1"
        td = float(r8["runs"][k8]["plateau_over_direct_4_8"])
        row = {"x": run["x"], "tdse3d": td, "gap_3d_over_qrs": float(plateau[k8]["ratio_3d_over_qrs"]),
               "sfa_tonglin": float(r8["sfa"][f"x{run['x']:g}_tonglin_depl"]["plateau_over_direct_4_8"])}
        for c in ("cone10", "cone20"):
            a, b = run["full"][c], run["screened"][c]
            ea, eb = math.hypot(a["plateau_rel_err"], a["direct_rel_err"]), math.hypot(b["plateau_rel_err"], b["direct_rel_err"])
            row[c] = {"full": a["ratio"], "full_rel_err": ea, "screened": b["ratio"], "screened_rel_err": eb,
                      "enhancement": a["ratio"] / b["ratio"], "enhancement_rel_err": math.hypot(ea, eb),
                      "plateau_yield_ratio": a["plateau"] / b["plateau"], "direct_yield_ratio": a["direct"] / b["direct"],
                      "full_over_3d": a["ratio"] / td, "screened_over_3d": b["ratio"] / td}
        rows[key] = row
    return rows


def _orbits_regression(d: dict) -> dict:
    """The shipped runs recomputed: the dominant half-cycle family's quantum orbits at three momenta of the hydrogen map
    (full Coulomb potential, the map's forward grid) and a small classical ensemble of argon (the photoelectron and
    bunching runs' x = 0.5)."""
    from ..strong_field.orbits import Sin2Pulse, coulomb_quantum_orbits, scts_ensemble, tong_lin_potential
    rg = d["hydrogen"]["regression"]
    cq = coulomb_quantum_orbits(_orbits_pulse(4), 0.5, np.asarray(rg["p_par"], float), np.asarray(rg["p_perp"], float),
                                potential=1.0, n_t0=40, n_pperp=48, r_min_cut=1.0, pperp_max=float(rg["pperp_max"]),
                                families=[int(rg["family"])])
    ref = np.asarray(rg["partial_re"], float) + 1j * np.asarray(rg["partial_im"], float)
    cq_dev = float(np.max(np.abs(cq["M"] / ref - 1)))
    n_cq = [int(np.sum(cq["target"] == i)) for i in range(ref.size)]
    ae = d["argon"]["regression"]
    P = Sin2Pulse(math.sqrt(float(ae["intensity"]) / 3.50944758e16), 0.057, 8)
    ens = scts_ensemble(P, 0.5792, int(ae["n"]), potential=tong_lin_potential("Ar"), initial="adk", sampling="weight",
                        rng=np.random.default_rng(int(ae["seed"])), rtol=1e-8, atol=1e-10)
    good = np.asarray(ae["good"], bool)
    same_good = bool(np.array_equal(np.asarray(ens["good"], bool), good))
    w_ref = np.asarray(ae["weight"], float)
    w_dev = float(np.max(np.abs(np.asarray(ens["weight"], float)[good] / w_ref[good] - 1)))
    r_ref = np.array([np.nan if v is None else v for v in ae["r_min"]], float)
    soft = good & (np.nan_to_num(r_ref, nan=0.0) >= 1.0)
    p_ref = np.array([[np.nan, np.nan] if v is None else v for v in ae["p"]], float)
    p_dev = float(np.max(np.abs(np.asarray(ens["p"], float)[soft] - p_ref[soft]))) if soft.any() else 0.0
    return {"cq_dev": cq_dev, "n_orbits": n_cq, "n_orbits_shipped": [int(v) for v in rg["n_orbits"]],
            "same_good": same_good, "weight_dev": w_dev, "p_dev": p_dev, "n_soft": int(soft.sum()), "n_good": int(good.sum()),
            "n": int(ae["n"])}


def _orbits_validator() -> list:
    key, out = "engines_orbits", []
    # (1) cell coulomb-orbits-sfa-identity: the identity for Z = 0
    c = _orbits_identity()
    ok = bool(c["term_max_rel"] <= 1e-6 and c["one_orbit_per_term"] and c["M_max_rel"] <= 1e-6
              and c["J3D_minus_1"] <= 1e-9 and set(c["types"]) <= {1, 2} and c["nu"] == [0])
    out.append(ValidationResult(key, "quantum_orbits_equal_the_saddle_point_sfa_for_zero_charge", ok, c["term_max_rel"],
                                "cell coulomb-orbits-sfa-identity: with Z = 0 the Coulomb quantum orbits (forward map, Newton "
                                "boundary solve, stability prefactor) are the saddle-point SFA term by term, one orbit per "
                                "half-cycle family, within 1e-6 relative (the integrator's rtol 1e-10 on phases up to 1e3 rad), "
                                "and their sum within 1e-6; J = 1 within 1e-9, no focal point, only types 1 and 2 (computed: "
                                "the largest relative deviation of an orbit term)",
                                detail=f"hydrogen, 800 nm, 1e14 W/cm^2, two cycles, three momenta, forward grid 12 x 12: "
                                       f"{c['n_orbits']} orbits for {c['n_terms']} terms, terms {c['term_max_rel']:.1e}, sum "
                                       f"{c['M_max_rel']:.1e}, J - 1 {c['J3D_minus_1']:.1e}, types {c['types']}, Maslov "
                                       f"indices {c['nu']}"))
    # (2) the limit Z -> 0
    z = _orbits_z_limit()
    dv = z["deviation"]
    out.append(ValidationResult(key, "quantum_orbits_approach_the_sfa_as_z_ln_z",
                                bool(5.0 < z["ratio"] < 12.0 and dv[2] < 1e-2), z["ratio"],
                                "as Z -> 0 the quantum orbits approach the saddle-point SFA as Z ln(1/Z) (the Kepler phase "
                                "(Z/k) ln(k L/Z) and the sub-barrier factor (Z/kappa) ln(2 kappa^3/F) lead): the deviation falls "
                                "by 5-12 from Z = 1e-3 to 1e-4 (about 8 predicted) and is below 1e-2 at Z = 1e-4 (computed: the "
                                "ratio)",
                                detail="largest relative deviation of M from the SFA " + ", ".join(
                                    f"{v:.3g} at Z = {Z:g}" for Z, v in zip(z["Z"], dv)) + f"; ratio {z['ratio']:.2f}"))
    # (3) cell saddle-sfa-numerical-sfa: the saddle-point SFA against the numerical SFA
    s = _orbits_spa_numerical()
    out.append(ValidationResult(key, "saddle_point_sfa_within_second_order_of_the_numerical_sfa",
                                bool(s["order0"] < s["tol_order0"] and s["order1"] < s["tol_order1"]
                                     and s["order1"] < s["order0"] / 5), s["order1"],
                                "cell saddle-sfa-numerical-sfa: the saddle-point SFA of the hydrogenic state against the "
                                "numerical SFA of semiclassical.sfa_photoelectrons (relative L2 deviation of the direct "
                                "amplitudes, 0.05-1.6 U_p, angles 0, 1 and pi rad): below eps = sqrt((1 + gamma^2) F/kappa^3) "
                                "at order 0 (the pole of the dipole errs at first order) and below eps^2/2 with the first "
                                "correction, at least five times below order 0 (computed: order 1)",
                                detail=f"hydrogen, 800 nm, 1e14 W/cm^2, three cycles, 12001 time points: order 0 "
                                       f"{s['order0']:.4f}, order 1 {s['order1']:.4f}; eps = {s['eps']:.4f}, eps^2/2 = "
                                       f"{s['tol_order1']:.4f}"))
    # (4) the integrator and the Kepler asymptote
    k = _orbits_kepler()
    ok = bool(k["invariant"] < 1e-9 and k["phase"] < 1e-7 and 7.0 < k["ratio"] < 13.0
              and k["jacobian"] < 1e-7 * k["jacobian_scale"] and k["energy"] < 1e-9
              and max(k["reversal_r"], k["reversal_v"], k["reversal_phase"]) < 1e-7)
    out.append(ValidationResult(key, "kepler_map_and_phase_equal_long_integration", ok, k["phase"],
                                "twelve unbound Coulomb orbits: the Kepler map is the same at t = 0 and after 1e3 and 1e4 a.u. "
                                "of integration (1e-9, rtol 1e-12), the integrated SCTS phase plus the Kepler phase at T equals "
                                "the Kepler phase at 0 (1e-7 rad), v(T) approaches the map as 1/T (deviation ratio 7-13), the "
                                "complex-step Jacobian equals central differences (1e-7 of its scale); field-free energy within "
                                "1e-9 relative and time reversal through a two-cycle pulse within 1e-7 (computed: the phase "
                                "consistency, rad)",
                                detail=f"map {k['invariant']:.1e}, phase {k['phase']:.1e} rad, 1/T ratio {k['ratio']:.2f}, "
                                       f"Jacobian {k['jacobian']:.1e}, energy {k['energy']:.1e}, reversal r "
                                       f"{k['reversal_r']:.1e}, v {k['reversal_v']:.1e}, phase {k['reversal_phase']:.1e}"))
    # (5) the sub-barrier Coulomb factor
    b = _orbits_subbarrier()
    out.append(ValidationResult(key, "subbarrier_coulomb_factor_is_the_adk_factor", bool(b["max"] < 1e-10), b["max"],
                                "in a constant field (p_perp = 0) the sub-barrier Coulomb integral gives exp(i C) = "
                                "(2 kappa^3/F)^(Z/kappa), the Coulomb factor of the ADK rate, within 1e-10 (Gauss-Legendre on "
                                "the smooth remainder after the closed-form logarithm)",
                                detail="(I_p, Z, F) = " + ", ".join(f"({a:g}, {zz:g}, {f:g}): {v:.1e}" for (a, zz, f), v in
                                                                   zip(b["cases"], b["deviation"]))))
    # (6) SCTS without charge
    r = _orbits_drift()
    a_, n_ = r["adk"], r["nonadiabatic"]
    worst = max(a_["drift"], n_["drift"])
    ok = bool(min(a_["n_good"], n_["n_good"]) > 30 and worst < 1e-8 and max(a_["J3D_minus_1"], n_["J3D_minus_1"]) < 1e-8
              and a_["nu_zero"] and n_["nu_zero"] and a_["p_par"] < 1e-8 and a_["phase"] < 1e-6)
    out.append(ValidationResult(key, "scts_without_charge_is_the_simple_man_drift", ok, worst,
                                "SCTS with Z = 0 from the quasi-static and the nonadiabatic start: every orbit ends with the "
                                "simple-man drift p = v0 - A(t0) within 1e-8 (rtol 1e-11), the quasi-static ones with p_par = "
                                "-A(t0); J = 1 within 1e-8 and no focal point; the SCTS phase is the SFA action S_p(t0) within "
                                "1e-6 rad (computed: the largest drift deviation)",
                                detail=f"quasi-static: {a_['n_good']} orbits, drift {a_['drift']:.1e}, J - 1 "
                                       f"{a_['J3D_minus_1']:.1e}, phase {a_['phase']:.1e} rad; nonadiabatic: {n_['n_good']} "
                                       f"orbits, drift {n_['drift']:.1e}, J - 1 {n_['J3D_minus_1']:.1e}"))
    d = _engine_data("orbits")
    tdse = _engine_data("orbits_tdse3d")
    # (7) cell coulomb-orbits-3d-hydrogen: hydrogen against the 3D TDSE (criteria stated before the comparison)
    if d and tdse:
        m = _orbits_hydrogen_measures(tdse, d["hydrogen"])
        cf, ct, sf, td = m["cqsfa_full"], m["cqsfa_truncated"], m["sfa"], m["tdse"]
        val = float(cf["M5"])
        ok = bool(cf["M1"] <= 0.3 and abs(cf["M3"] - td["asym"]) <= 0.1 and cf["M5"] <= 0.2)
        detail = (f"336 final momenta (28 energies, 12 angles), E <= 2 U_p: full Coulomb potential: envelope "
                  f"{cf['M1']:.3f} decades, asymmetry {cf['M3']:.3f} (3D {td['asym']:.3f}), Hellinger {cf['M5']:.3f}, "
                  f"<cos^2> {cf['M4']:.3f} (3D {td['cos2']:.3f}), ATI peaks {cf['M2']:.4f} a.u.; the TDSE's truncated "
                  f"potential: {ct['M1']:.3f}, {ct['M3']:.3f}, {ct['M5']:.3f}, <cos^2> {ct['M4']:.3f}; saddle-point SFA: "
                  f"{sf['M1']:.3f}, {sf['M3']:.3f}, {sf['M5']:.3f}, <cos^2> {sf['M4']:.3f}; on the TDSE's full grid "
                  f"asymmetry {m['tdse_full_grid']['asym']:.3f}, <cos^2> {m['tdse_full_grid']['cos2']:.3f}")
    else:
        val, ok, detail = -1.0, False, "no stored data (run docs/engine_numbers_atoms_media.py orbits_tdse3d and orbits)"
    out.append(ValidationResult(key, "quantum_orbits_against_the_3d_tdse_for_hydrogen", ok, val,
                                "cell coulomb-orbits-3d-hydrogen: the Coulomb quantum orbits of hydrogen (full Coulomb "
                                "potential; 800 nm, 1e14 W/cm^2, four cycles, CEP 0) against the library's 3D TDSE (tSURFF) on "
                                "the direct electrons, 0.02 a.u. <= E <= 2 U_p, with the three criteria stated before the "
                                "comparison: the envelopes of the normalized angle-integrated spectra within "
                                "0.3 decades rms, the forward-backward asymmetry within 0.1, and the Hellinger distance of the "
                                "normalized (E, theta) densities at most 0.2 (computed: the Hellinger distance)", detail=detail))
    # (8) cell coulomb-orbits-argon-plateau: argon's back-rescattered plateau from classical ensembles against the 3D TDSE
    ar = _engine_data("orbits_argon")
    if ar:
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        with open(os.path.join(base, "long_runs/2026-10-10_bunching_photoelectrons.json"), encoding="utf-8") as fh:
            r8 = json.load(fh)["r8_2"]
        with open(os.path.join(base, "engine_cells_sfa.json"), encoding="utf-8") as fh:
            pl = json.load(fh)["qrs"]["plateau_rescore"]
        rows = _orbits_argon_rows(ar, r8, pl)
        val = max(abs(math.log10(rw[c]["full_over_3d"])) for rw in rows.values() for c in ("cone10", "cone20"))
        ok = bool(val <= math.log10(3.0))
        detail = "; ".join(
            f"x = {rw['x']:g}: classical over 3D {rw['cone20']['full_over_3d']:.2f} (20 deg), "
            f"{rw['cone10']['full_over_3d']:.2f} (10 deg); the tail raises the measure {rw['cone20']['enhancement']:.2f} "
            f"+- {rw['cone20']['enhancement'] * rw['cone20']['enhancement_rel_err']:.2f} times (20 deg; "
            f"{rw['cone10']['enhancement']:.2f} at 10 deg) against the gap 3D/QRS {rw['gap_3d_over_qrs']:.1f}"
            for rw in rows.values())
    else:
        val, ok, detail = -1.0, False, "no stored data (run docs/engine_numbers_atoms_media.py orbits_argon)"
    out.append(ValidationResult(key, "classical_argon_plateau_within_a_factor_3_of_3d", ok, float(val),
                                "cell coulomb-orbits-argon-plateau: argon's back-rescattered plateau (the photoelectron and bunching runs of 2026-10-10: "
                                "800 nm, eight cycles, 0.35, 0.5 and 0.7 x 4.25e14 W/cm^2), the yield at 4-8 U_p over the yield "
                                "below 2 U_p along the axis, from classical ensembles in the full Tong-Lin potential "
                                "(quasi-static ADK start, 4e4-6e4 orbits) in cones of 10 and 20 degrees, within a factor 3 of "
                                "the 3D TDSE (the tolerance of cell sfa-3d-photoelectron-plateau) (computed: the largest "
                                "|log10 classical/3D|)", detail=detail))
    # (9) regression: the shipped runs recomputed live
    if d:
        g = _orbits_regression(d)
        ok = bool(g["cq_dev"] <= 1e-6 and g["n_orbits"] == g["n_orbits_shipped"] and g["same_good"]
                  and g["weight_dev"] <= 1e-12 and g["p_dev"] <= 1e-6)
        val = g["cq_dev"]
        detail = (f"quantum orbits of the dominant family at three momenta: {g['n_orbits']} orbits (shipped "
                  f"{g['n_orbits_shipped']}), largest relative deviation of their sums {g['cq_dev']:.1e}; argon ensemble "
                  f"of {g['n']} orbits: {'the same' if g['same_good'] else 'not the same'} {g['n_good']} good orbits, "
                  f"weights {g['weight_dev']:.1e}, final momenta of the {g['n_soft']} orbits without close collision "
                  f"{g['p_dev']:.1e}")
    else:
        val, ok, detail = -1.0, False, "no stored data (run docs/engine_numbers_atoms_media.py orbits)"
    out.append(ValidationResult(key, "shipped_orbit_runs_are_reproduced_live", ok, float(val),
                                "the shipped runs recomputed in the check: the quantum orbits of hydrogen's dominant half-cycle "
                                "family at three momenta of the map (same forward grid) give the shipped partial sums within "
                                "1e-6 relative with the same number of orbits; a 100-orbit classical ensemble of argon (the photoelectron and bunching runs' "
                                "x = 0.5, full potential, seed 5) gives the same good orbits, their weights within 1e-12 and "
                                "the final momenta of the orbits that stay beyond 1 a.u. of the nucleus within 1e-6 (computed: "
                                "the relative deviation of the partial sums)", detail=detail))
    return out


_orbits_stored = "stored: benchmarks/data/engines/{} (docs/engine_numbers_atoms_media.py {})"
META_ORBITS = {
    ("engines_orbits", "quantum_orbits_equal_the_saddle_point_sfa_for_zero_charge"): dict(
        kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_orbits", "quantum_orbits_approach_the_sfa_as_z_ln_z"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_orbits", "saddle_point_sfa_within_second_order_of_the_numerical_sfa"): dict(
        kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_orbits", "kepler_map_and_phase_equal_long_integration"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_orbits", "subbarrier_coulomb_factor_is_the_adk_factor"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_orbits", "scts_without_charge_is_the_simple_man_drift"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_orbits", "quantum_orbits_against_the_3d_tdse_for_hydrogen"): dict(
        kind="reference", parameter_source=_orbits_stored.format("orbits_tdse3d.json and orbits.json",
                                                                 "orbits_tdse3d, orbits")),
    ("engines_orbits", "classical_argon_plateau_within_a_factor_3_of_3d"): dict(
        kind="reference", parameter_source=_orbits_stored.format("orbits_argon.json", "orbits_argon")
        + "; the 3D TDSE of the photoelectron and bunching runs"),
    ("engines_orbits", "shipped_orbit_runs_are_reproduced_live"): dict(
        kind="reference", parameter_source=_orbits_stored.format("orbits.json", "orbits")),
}
VALIDATORS_ORBITS = {"engines_orbits": _orbits_validator}


# ----------------------------------------------------------------------------------- nondipole
_register(BenchmarkDataset(
    key="engines_nondipole", library_record=True,
    paper="ultrafastq: photoelectrons beyond the dipole approximation and the attoclock by "
          "backpropagation",
    reference="strong_field.nondipole, tdse3d.attoclock; Klaiber, Yakaboylu and Hatsagortsyan, PRA 87, 023417 and 023418 "
              "(2013); Klaiber, Yakaboylu, Bauke, Hatsagortsyan and Keitel, PRL 110, 153004 (2013); Chelkowski, Bandrauk and "
              "Corkum, PRL 113, 263005 (2014); Ni, Saalmann and Rost, PRL 117, 023002 (2016)",
    platform="the saddle-point SFA of a zero-range s state with the first-order nondipole vector potential A(t - z/c), for "
             "monochromatic and sin^2 fields of any ellipticity, against its closed forms; classical backpropagation of "
             "trajectories in laser plus Coulomb fields (2-cycle circular 800 nm pulse) to known exits, computed in the run",
    missing_for_quantitative=["the 3D TDSE with the first-order nondipole term (longitudinal momenta against the SFA)",
                              "a converged backpropagated 3D TDSE of hydrogen against the attoclock of Sainadh et al., Nature "
                              "568, 75 (2019) (cluster)"], **_COMMON))


def _nondipole_validator() -> list:
    from scipy.integrate import solve_ivp

    from ..strong_field.nondipole import (
        PlaneWavePulse,
        circular_ridge_exponent,
        direct_amplitude,
        distribution_peak,
        linear_offset_exponent,
        longitudinal_peak,
        saddle_points,
    )
    from ..strong_field.radiation_pressure import C_LIGHT, radiation_pressure_coherent
    from ..tdse3d.attoclock import (
        asymptotic_momentum,
        attoclock_analysis,
        backpropagate,
        field_peak_time,
        offset_angle,
        rotation_sense,
        vector_potential_from_field,
    )
    from ..tdse3d.polarized import PolarizedPulse
    key, out = "engines_nondipole", []
    Ip, kappa = 0.5, 1.0
    # 1. cell nondipole-dipole-limit: c -> inf against the closed forms of the dipole SFA of a monochromatic circular
    #    field, c = 137 against the closed forms with the 1/c terms
    w, F = 0.057, 0.06
    A = F / w
    pul = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
    w_dip, w_137 = 0.0, 0.0
    for c in (None, math.inf, 137.0):
        g_c = 0.0 if c is None or math.isinf(c) else 1.0 / c
        for p in ([0.9, 0.2, 0.05], [1.3, -0.4, -0.1], [-0.5, 0.8, 0.2]):
            pp, php, pz = math.hypot(p[0], p[1]), math.atan2(p[1], p[0]), p[2]
            g = 1 + pz * g_c
            y = math.acosh((pp**2 + pz**2 + kappa**2 + g * A * A) / (2 * g * pp * A))
            t = (php + math.pi + 1j * y) / w
            t = (t.real % (2 * math.pi / w)) + 1j * t.imag
            S = (pp**2 + pz**2 + kappa**2) / 2 * t + g * (A * A / 2 * t + pp * A / w * (np.sin(w * t - php) + math.sin(php)))
            S2 = 1j * g * pp * A * w * math.sinh(y)
            amp = 1j * math.sqrt(kappa / (2 * math.pi)) * (-1j * S2) ** -0.5 * np.exp(1j * S)
            ss = saddle_points(pul, np.array(p), Ip, c=c)
            M = direct_amplitude(pul, np.array(p), Ip, c=c)["amplitude"][0]
            dev = max(abs(ss.times[ss.valid][0] - t) / abs(t), abs(ss.action[ss.valid][0] - S) / abs(S),
                      abs(ss.s2[ss.valid][0] - S2) / abs(S2), abs(M - amp) / abs(amp))
            if g_c == 0.0:
                w_dip = max(w_dip, dev)
            else:
                w_137 = max(w_137, dev)
    worst = max(w_dip, w_137)
    out.append(ValidationResult(key, "nondipole_dipole_limit_is_the_closed_form_sfa", bool(worst <= 1e-11), worst,
                                "cell nondipole-dipole-limit: with c = inf (and c = None) the saddle time, action, S'' and "
                                "amplitude of a monochromatic circular field equal the closed forms of the dipole saddle-point "
                                "SFA, and at c = 137 the closed forms with the 1/c terms, within 1e-11 relative",
                                detail=f"worst relative deviation {w_dip:.1e} for c -> inf and {w_137:.1e} for c = 137 over "
                                       "three momenta (F = 0.06, omega = 0.057, I_p = 0.5)"))
    # 2. first-order convergence of the amplitude in 1/c
    rng = np.random.default_rng(1)
    P = np.column_stack([rng.uniform(-1.0, 1.0, 12), rng.uniform(-1.0, 1.0, 12), rng.uniform(-0.3, 0.3, 12)])
    ratios = []
    for eps, how, a0 in ((0.0, "field", 0.08), (0.5, "vector_potential", 0.08 / 0.057), (1.0, "field", 0.08)):
        p2 = PlaneWavePulse.sin2(a0, 0.057, 3, ellipticity=eps, defined_by=how)
        M0 = direct_amplitude(p2, P, Ip, c=None)["amplitude"]
        e1, e2 = (np.max(np.abs(direct_amplitude(p2, P, Ip, c=c)["amplitude"] - M0) / np.abs(M0)) for c in (1e3, 2e3))
        ratios.append(float(e1 / e2))
    dev = max(abs(r - 2) for r in ratios)
    out.append(ValidationResult(key, "nondipole_amplitude_converges_as_one_over_c", bool(dev < 0.02), dev,
                                "the amplitude of 3-cycle sin^2 pulses (linear, elliptical 0.5, circular) converges to the dipole "
                                "one at first order: |M(c) - M(inf)| halves when c doubles from 1000 (ratio 2 within 0.02)",
                                detail="ratios " + ", ".join(f"{r:.4f}" for r in ratios) + " at 12 random momenta"))
    # 3. the circular maximum on the ring |p| = |A| and the coherent law
    c, gam, F = 1e6, 0.2, 0.05
    w = gam * F / kappa
    A = F / w
    pul = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
    pz = longitudinal_peak(pul, [A, 0.0], Ip, c=c, prefactor=False)
    off = (c * pz - A * A / 2) / (Ip / 3)
    coh = (pz - radiation_pressure_coherent(2 * w**2 * A**2, Ip, w) * C_LIGHT / c) / (Ip / (3 * c))
    ident = abs(pz - circular_ridge_exponent(A, A, Ip, c))
    ok = bool(ident < 1e-14 and abs(off - (1 - gam**2 / 30)) < 0.005 * gam**4 and abs(coh) < gam**2 / 25)
    out.append(ValidationResult(key, "circular_longitudinal_maximum_is_the_coherent_law", ok, off,
                                "circular polarization, |p_perp| = |A|, first order in 1/c: the longitudinal maximum of the "
                                "tunnelling exponent is A^2/(2c) + (I_p/3c)(1 - gamma^2/30) (within 0.005 gamma^4 of I_p/3c), the "
                                "coherent law of strong_field.radiation_pressure within gamma^2/25 of I_p/(3c), and the closed "
                                "form within 1e-14 in p_z",
                                detail=f"gamma = {gam}: (c p_z - A^2/2)/(I_p/3) = {off:.7f} (1 - gamma^2/30 = "
                                       f"{1 - gam**2 / 30:.7f}); against the coherent law {coh:+.5f} I_p/(3c); closed form "
                                       f"{ident:.1e}"))
    # 4. linear polarization: Klaiber et al.'s I_p/(3c)
    gam = 0.1
    w = gam * F / kappa
    A0 = F / w
    lin = PlaneWavePulse.monochromatic(A0, w, cep=-math.pi / 2)
    pz = longitudinal_peak(lin, [0.0, 0.0], Ip, c=c, prefactor=False, window=(-0.5 * math.pi / w, 0.5 * math.pi / w))
    off = c * pz / (Ip / 3)
    ident = abs(pz - linear_offset_exponent(A0, Ip, c))
    ok = bool(ident < 1e-14 and abs(off - (1 - 2 * gam**2 / 15)) < 0.07 * gam**4)
    out.append(ValidationResult(key, "linear_offset_is_klaiber_ip_over_3c", ok, off,
                                "linear polarization, p_x = p_y = 0: the longitudinal maximum of the tunnelling exponent is "
                                "(I_p/3c)(1 - 2 gamma^2/15) within 0.07 gamma^4, the I_p/(3c) of Klaiber et al. (PRA 87, 023418, "
                                "after Eq. 74) in the tunnelling limit, and the closed form within 1e-14 in p_z",
                                detail=f"gamma = {gam}: c p_z/(I_p/3) = {off:.7f} (1 - 2 gamma^2/15 = {1 - 2 * gam**2 / 15:.7f}); "
                                       f"closed form {ident:.1e}"))
    # 5. the joint maximum of the circular distribution
    gam = 0.2
    w = gam * F / kappa
    A = F / w
    pul = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
    d = distribution_peak(pul, 0.3, Ip, c=c, prefactor=False)
    r = (d["p_perp"] ** 2 - A * A) / (2 * Ip / 3)
    out.append(ValidationResult(key, "circular_joint_maximum_one_third_above_the_coherent_law", bool(abs(r - 1) < gam**2 / 10), r,
                                "the maximum of the circular distribution lies at p^2 = A^2 + 2 I_p/3 (nonadiabatic exit "
                                "velocity), within gamma^2/10, where p_z = A^2/(2c) + 2 I_p/(3c): I_p/(3c) above the coherent law "
                                "on the ring |p| = A",
                                detail=f"gamma = {gam}: (p^2 - A^2)/(2 I_p/3) = {r:.6f}; (c p_z - A^2/2)/(I_p/3) = "
                                       f"{(c * d['pz'] - A * A / 2) / (Ip / 3):.5f}"))
    # 6. normalization: the static rate of the zero-range state
    devs = []
    for F6, g6 in ((0.04, 0.1), (0.02, 0.1 / math.sqrt(2))):
        w = g6 * F6 / kappa
        A = F6 / w
        pc = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
        wid = math.sqrt(F6 / (2 * kappa))
        x, wx = np.polynomial.legendre.leggauss(41)
        Pp, Pz = np.meshgrid(A + 8 * wid * x, 8 * wid * x, indexing="ij")
        dens = direct_amplitude(pc, np.stack([Pp.ravel(), 0 * Pp.ravel(), Pz.ravel()], 1), Ip, c=None)["density"].reshape(Pp.shape)
        rate = 2 * math.pi * np.sum(dens * Pp * (8 * wid * wx)[:, None] * (8 * wid * wx)[None, :]) / (2 * math.pi / w)
        devs.append(float(rate / (F6 / (2 * kappa) * math.exp(-2 * kappa**3 / (3 * F6) * (1 - g6**2 / 15))) - 1))
    q = devs[1] / devs[0]
    out.append(ValidationResult(key, "zero_range_rate_is_the_static_rate", bool(abs(devs[0]) < 0.1 and abs(q - 0.5) < 0.1), q,
                                "the yield of a circular field per cycle over the cycle is the static rate F/(2 kappa) "
                                "exp(-2 kappa^3/3F) (Klaiber et al. PRA 87, 023417, Eq. 15) times the nonadiabatic "
                                "exp((2 kappa^3/3F) gamma^2/15), with a remainder of first order (halving F and gamma^2 halves it: "
                                "1/2 within 0.1)",
                                detail=f"remainders {devs[0]:+.4f} (F = 0.04, gamma = 0.1), {devs[1]:+.4f} (F = 0.02, gamma = 0.071)"))
    # 7-8. backpropagation of trajectories with known exits
    pulse = PolarizedPulse(0.0755, 0.057, 2, eps=1.0)
    tp = field_peak_time(pulse, 0.0, pulse.tau)
    sense = rotation_sense(pulse, tp)

    def forward(Z: float, te: np.ndarray, ve: np.ndarray):
        Fe = pulse.field_vector(te)
        nF = np.linalg.norm(Fe, axis=1)
        re = -(Ip / nF)[:, None] * Fe / nF[:, None]

        def rhs(t, yy):
            Fv = pulse.field_vector(np.array([t]))[0]
            return np.concatenate([yy[3:6], -Fv - Z * yy[:3] / np.linalg.norm(yy[:3]) ** 3, -Fv])
        fin = []
        for i in range(te.size):
            y0 = np.concatenate([re[i], ve[i], vector_potential_from_field(pulse, [te[i]], 0.0)[0]])
            fin.append(solve_ivp(rhs, (te[i], pulse.tau + 40.0), y0, method="DOP853", rtol=1e-13, atol=1e-13).y[:, -1])
        return re, np.array(fin)
    errs = {}
    te = tp + np.array([-20.0, -7.0, 0.0, 6.0, 18.0])
    perp = np.cross(np.array([0.0, 0.0, 1.0]), pulse.field_vector(te) / np.linalg.norm(pulse.field_vector(te), axis=1)[:, None])
    ve = np.linspace(-0.2, 0.2, te.size)[:, None] * perp
    for Z in (0.0, 1.0):
        re, fin = forward(Z, te, ve)
        res = backpropagate(fin[:, :3], fin[:, 3:6], pulse.tau + 40.0, pulse, t_stop=0.0, charge=Z, rtol=1e-11, atol=1e-13,
                            vector_potential_final=fin[:, 6:9])
        th = offset_angle(asymptotic_momentum(fin[:, :3], fin[:, 3:6], Z), res.drift_momentum, sense)
        errs[Z] = (float(np.max(np.abs(res.time - te))), float(np.max(np.linalg.norm(res.position - re, axis=1))),
                   float(np.max(np.abs(th))), float(np.min(th)))
    worst = max(errs[0.0][0], errs[0.0][1], errs[1.0][0], errs[1.0][1])
    out.append(ValidationResult(key, "backpropagation_recovers_known_exits", bool(worst < 1e-7 and errs[1.0][3] > 0), worst,
                                "trajectories propagated forward (scipy DOP853) from known exits through a 2-cycle circular "
                                "800 nm pulse are backpropagated to the same exit times and points within 1e-7 a.u., with and "
                                "without the Coulomb force; with it every offset angle is positive (the field's rotation sense)",
                                detail=f"max |d tau|, |d r|: {errs[0.0][0]:.1e}, {errs[0.0][1]:.1e} (Z = 0); {errs[1.0][0]:.1e}, "
                                       f"{errs[1.0][1]:.1e} (Z = 1); Coulomb offsets {np.degrees(errs[1.0][3]):.2f}-"
                                       f"{np.degrees(errs[1.0][2]):.2f} deg"))
    te = tp + np.array([-15.0, -5.0, 5.0, 15.0])
    re, fin = forward(0.0, te, np.zeros((4, 3)))
    res = backpropagate(fin[:, :3], fin[:, 3:6], pulse.tau + 40.0, pulse, t_stop=0.0, charge=0.0, rtol=1e-11, atol=1e-13,
                        vector_potential_final=fin[:, 6:9])
    a = attoclock_analysis(res, fin[:, 3:6], pulse, t_start=0.0, t_end=pulse.tau, omega=0.057, bins=8)
    ok = bool(errs[0.0][2] < 1e-9 and abs(a["delay"]) < 1e-7 and abs(a["tau_fit_delay"]) < 1e-6)
    out.append(ValidationResult(key, "coulomb_free_attoclock_has_zero_offset", ok, errs[0.0][2],
                                "without the ion every trajectory's offset angle vanishes (1e-9 rad), and zero-velocity exits "
                                "symmetric about the field maximum give zero delay (1e-7 a.u.) and zero tau_fit - t_peak (1e-6 a.u.)",
                                detail=f"max |offset| {errs[0.0][2]:.1e} rad; delay {a['delay']:.1e} a.u.; tau_fit - t_peak "
                                       f"{a['tau_fit_delay']:.1e} a.u."))
    return out


META_NONDIPOLE = {
    ("engines_nondipole", "nondipole_dipole_limit_is_the_closed_form_sfa"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_nondipole", "nondipole_amplitude_converges_as_one_over_c"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_nondipole", "circular_longitudinal_maximum_is_the_coherent_law"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_nondipole", "linear_offset_is_klaiber_ip_over_3c"): dict(
        kind=_ANALYTIC, parameter_source="published: Klaiber, Yakaboylu and Hatsagortsyan, PRA 87, 023418 (2013)"),
    ("engines_nondipole", "circular_joint_maximum_one_third_above_the_coherent_law"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("engines_nondipole", "zero_range_rate_is_the_static_rate"): dict(
        kind=_ANALYTIC, parameter_source="published: Klaiber, Yakaboylu and Hatsagortsyan, PRA 87, 023417 (2013), Eq. 15"),
    ("engines_nondipole", "backpropagation_recovers_known_exits"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("engines_nondipole", "coulomb_free_attoclock_has_zero_offset"): dict(kind=_ANALYTIC, parameter_source=_NA),
}

VALIDATORS_NONDIPOLE = {"engines_nondipole": _nondipole_validator}


ENGINES_ATOMS_META = {**META_PEARCEY, **META_QRS_MOLECULAR, **META_IRECS, **META_SOURCE3D, **META_MANYBODY, **META_ORBITS, **META_NONDIPOLE}
_VALIDATORS = {**VALIDATORS_PEARCEY, **VALIDATORS_QRS_MOLECULAR, **VALIDATORS_IRECS, **VALIDATORS_SOURCE3D, **VALIDATORS_MANYBODY, **VALIDATORS_ORBITS, **VALIDATORS_NONDIPOLE}


def register(validators: dict, meta: dict) -> None:
    """Add the records of the atom and medium engines: atoms and molecules."""
    validators.update(_VALIDATORS)
    meta.update(ENGINES_ATOMS_META)
