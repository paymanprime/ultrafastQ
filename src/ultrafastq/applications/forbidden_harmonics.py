# SPDX-License-Identifier: MIT
"""Forbidden harmonics of quantum materials as probes of the driver's
quantum fluctuations.

For a C₃-symmetric two-dimensional crystal driven by a counter-rotating
ω/2ω bicircular field the orders 3n are forbidden by the dynamical
symmetry of the field.  When one component is a quantum mode, its
Husimi samples break the symmetry shot by shot: the forbidden orders
appear in the photon-counting spectrum ⟨|J(Ω)|²⟩ but not in the mean-field
spectrum |⟨J(Ω)⟩|², their helicity is set by the profile of the quantum
mode and switches with the relative phase of the two components, and
their photon statistics inherit the super-Poissonian statistics of the
quantum mode.  These observables make the forbidden orders sensors of the
driver's quantum state (Prabhu and Dixit, Phys. Rev. B, 2026,
doi:10.1103/v886-ypf7; circular quantum light in graphene and MoS₂:
arXiv:2605.28236).

The functions here run the vector semiconductor-Bloch engine over the
driver's Husimi samples (``experiment``-style ensemble, stratified in the
squeezed quadratures) and return the yields of forbidden and allowed
orders, helicity contrasts, the mixture-of-coherent-components g⁽²⁾ and a
design estimate of the sensor's response to the squeezing.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..media.quantum_material import BicircularDriver, helicity_spectrum, vector_response
from ..media.sbe_multiband import SBEMedium

FORBIDDEN_MULTIPLE = 3


def _time_grid(driver: BicircularDriver, n_cycles: float, pts_per_cycle: int) -> np.ndarray:
    T = 2 * np.pi / driver.omega
    return np.linspace(0.0, n_cycles * T, int(n_cycles * pts_per_cycle), endpoint=False)


def forbidden_harmonic_spectrum(driver: BicircularDriver, medium: SBEMedium, orders: Sequence[int] = range(1, 10),
                                n_samples: int = 8, n_cycles: float = 8.0, pts_per_cycle: int = 60,
                                rng: Optional[np.random.Generator] = None, typed: bool = False) -> dict:
    """Photon-counting (ensemble-averaged) and mean-field spectra of a
    bicircular driver with a quantum component; forbidden-order yields
    relative to their allowed neighbours, helicity contrasts and the
    per-order mixture g⁽²⁾."""
    rng = np.random.default_rng(0) if rng is None else rng
    t = _time_grid(driver, n_cycles, pts_per_cycle)
    fields, amps = driver.sample_fields(max(1, n_samples), t, n_cycles, rng) if driver.quantum_component else ([driver.classical_field(t, n_cycles)], np.zeros(1, complex))
    orders = [int(q) for q in orders]
    per_sample = []
    Jx_mean = np.zeros(len(t))
    Jy_mean = np.zeros(len(t))
    S_mean = None
    for f in fields:
        r = vector_response(medium, f, t, driver.omega, orders)
        per_sample.append(r)
        Jx_mean += r["current_x"] / len(fields)
        Jy_mean += r["current_y"] / len(fields)
        S_mean = r["spectrum"] if S_mean is None else S_mean + r["spectrum"]
    S_mean = S_mean / len(fields)
    mf = helicity_spectrum(Jx_mean, Jy_mean, t, driver.omega, orders)
    yields = {q: float(np.mean([r["yield"][q] for r in per_sample])) for q in orders}
    yields_mf = {q: mf["yield"][q] for q in orders}
    contrast = {q: float(np.mean([r["yield_plus"][q] for r in per_sample]) - np.mean([r["yield_minus"][q] for r in per_sample])) / max(yields[q], 1e-300) for q in orders}
    g2 = {q: float(np.mean([r["yield"][q] ** 2 for r in per_sample]) / max(np.mean([r["yield"][q] for r in per_sample]) ** 2, 1e-300)) for q in orders}
    forbidden = [q for q in orders if q % FORBIDDEN_MULTIPLE == 0]
    ratios = {}
    for q in forbidden:
        neighbours = [p for p in (q - 1, q + 1) if p in yields]
        ref = max(yields[p] for p in neighbours) if neighbours else float("nan")
        ratios[q] = {"photon_counting": yields[q] / ref if ref > 0 else float("nan"),
                     "mean_field": yields_mf[q] / max(yields_mf.get(q - 1, 0.0), yields_mf.get(q + 1, 0.0), 1e-300)}
    out = {"orders": orders, "yield_photon_counting": yields, "yield_mean_field": yields_mf, "helicity_contrast": contrast,
           "g2_mixture": g2, "forbidden_orders": forbidden, "forbidden_ratio": ratios, "frequency": per_sample[0]["frequency"],
           "spectrum_photon_counting": S_mean, "spectrum_mean_field": mf["spectrum"], "n_samples": len(fields),
           "sample_amplitudes": amps, "t": t,
           "scope": ("photon-statistics ensemble over Husimi samples of the quantum component; forbidden orders vanish "
                     "for the classical bicircular field up to envelope leakage; g2 is the mixture-of-coherent-components "
                     "value (exact to O(1/nbar) for squeezed vacuum); no propagation")}
    if typed:
        from ..results import HelicitySpectrum
        return HelicitySpectrum.from_dict(out)
    return out


def forbidden_harmonic_g2(driver: BicircularDriver, medium: SBEMedium, orders: Sequence[int] = (2, 3, 4, 6), **kw) -> dict:
    """Mixture-of-coherent-components g⁽²⁾ of forbidden and allowed orders
    (forbidden orders inherit the quantum component's super-Poissonian
    statistics; allowed orders are dominated by the classical component)."""
    out = forbidden_harmonic_spectrum(driver, medium, orders=orders, **kw)
    forb = [q for q in orders if q % FORBIDDEN_MULTIPLE == 0]
    allowed = [q for q in orders if q % FORBIDDEN_MULTIPLE != 0]
    return {"g2": out["g2_mixture"], "g2_forbidden_mean": float(np.mean([out["g2_mixture"][q] for q in forb])) if forb else float("nan"),
            "g2_allowed_mean": float(np.mean([out["g2_mixture"][q] for q in allowed])) if allowed else float("nan"),
            "n_samples": out["n_samples"]}


def helicity_switching_map(driver: BicircularDriver, medium: SBEMedium, phi_grid: Sequence[float], orders: Sequence[int] = (3, 6), **kw) -> dict:
    """Helicity contrast of the lowest forbidden orders versus the relative
    phase of the two components (the trefoil orientation)."""
    rows = []
    for phi in phi_grid:
        d = BicircularDriver(**{**driver.__dict__, "phi_rel": float(phi)})
        out = forbidden_harmonic_spectrum(d, medium, orders=sorted(set(list(orders) + [max(orders) + 1, 1, 2])), **kw)
        rows.append({"phi_rel": float(phi), **{f"contrast_{q}": out["helicity_contrast"][q] for q in orders},
                     **{f"yield_{q}": out["yield_photon_counting"][q] for q in orders}})
    return {"rows": rows, "orders": list(orders)}


def fluctuation_sensitivity(driver: BicircularDriver, medium: SBEMedium, sigma_grid: Sequence[float], order: int = 3,
                            n_samples: int = 8, **kw) -> dict:
    """Forbidden-order yield versus the rms field fluctuation of the quantum
    component: the sensor calibration curve, its small-fluctuation slope
    (yield ∝ variance) and the Fisher information of a photon-counting
    measurement of the forbidden order for the variance."""
    from ..results import DesignEstimate
    rows = []
    for s in sigma_grid:
        d = BicircularDriver(**{**driver.__dict__, "sigma_max": float(s), "sigma_min": float(s) * (driver.sigma_min / driver.sigma_max if driver.sigma_max > 0 else 0.0)})
        out = forbidden_harmonic_spectrum(d, medium, orders=(order - 1, order, order + 1), n_samples=n_samples, **kw)
        rows.append({"sigma": float(s), "variance": float(s) ** 2, "yield": out["yield_photon_counting"][order],
                     "ratio": out["forbidden_ratio"][order]["photon_counting"], "g2": out["g2_mixture"][order]})
    v = np.array([r["variance"] for r in rows])
    y = np.array([r["yield"] for r in rows])
    slope = float(np.polyfit(v[:2], y[:2], 1)[0]) if len(v) >= 2 else float("nan")
    # Fisher information for the variance from a Poisson-like photon count N ∝ yield: F = (dN/dV)² / N
    fisher = [float((slope ** 2) / max(r["yield"], 1e-300)) for r in rows]
    est = DesignEstimate.from_band(quantity=f"forbidden-order H{order} yield per unit field variance", value=slope,
                                   band=(slope, slope), unit="a.u. of yield per a.u.^2 of field variance",
                                   method="Husimi ensemble of the squeezed component, small-variance slope",
                                   parameters={"order": order, "n_samples": n_samples, "sigma_grid": list(map(float, sigma_grid))},
                                   scope="photon-statistics ensemble; slope from the two smallest variances")
    return {"rows": rows, "slope": slope, "fisher_per_photon_unit": fisher, "design": est}


def gaussian_yield_moments(J0: np.ndarray, dJ_dq: np.ndarray, dJ_dp: np.ndarray, sigma_q: float, sigma_p: float,
                           n_samples: int = 0, rng: Optional[np.random.Generator] = None) -> dict:
    """Exact first two moments of a harmonic yield that is quadratic in
    Gaussian quadrature fluctuations.

    With ``z = (q, p) ~ N(0, diag(sigma_q^2, sigma_p^2))`` and the masked
    spectral amplitudes ``J_k(z) = J0_k + q A_k + p B_k``, the yield
    ``Y(z) = sum_k |J_k|^2 = Y0 + b.z + z^T M z`` with ``b = 2 Re(sum J0* A,
    sum J0* B)`` and ``M = [[sum|A|^2, Re sum A* B], [., sum|B|^2]]``, so that
    ``<Y> = Y0 + tr(M S)`` and ``Var Y = b^T S b + 2 tr((M S)^2)`` (Isserlis).
    The activated part ``dY = Y - Y0`` has mean ``tr(M S)`` and the same
    variance, hence ``g2_activated = 1 + Var/tr(M S)^2``; when one
    quadrature dominates and the interference term ``b`` is negligible this is
    the chi-square(1) value 3, which is reported separately as the limit.
    ``n_samples > 0`` adds a Monte-Carlo evaluation of the same quadratic
    model as a check of the algebra.
    """
    J0 = np.asarray(J0, complex)
    A = np.asarray(dJ_dq, complex)
    B = np.asarray(dJ_dp, complex)
    S = np.diag([float(sigma_q) ** 2, float(sigma_p) ** 2])
    Y0 = float(np.sum(np.abs(J0) ** 2))
    b = 2.0 * np.array([np.real(np.sum(np.conj(J0) * A)), np.real(np.sum(np.conj(J0) * B))])
    M = np.array([[np.sum(np.abs(A) ** 2), np.real(np.sum(np.conj(A) * B))],
                  [np.real(np.sum(np.conj(A) * B)), np.sum(np.abs(B) ** 2)]], float)
    MS = M @ S
    mean_dY = float(np.trace(MS))
    var_interference = float(b @ S @ b)
    var_quadratic = float(2.0 * np.trace(MS @ MS))
    var = var_interference + var_quadratic
    mean_Y = Y0 + mean_dY
    lam = np.sort(np.linalg.eigvalsh(np.sqrt(S) @ M @ np.sqrt(S)))[::-1]
    eig_ratio = float(lam[1] / lam[0]) if lam[0] > 0 else float("nan")
    limit_valid = bool(eig_ratio < 0.05 and var_interference < 0.05 * var_quadratic)
    out = {"floor_yield": Y0, "mean_yield": float(mean_Y), "mean_activated": mean_dY,
           "var_yield": float(var), "var_interference": var_interference, "var_quadratic": var_quadratic,
           "g2_total": float(1.0 + var / max(mean_Y ** 2, 1e-300)),
           "g2_activated": float(1.0 + var / max(mean_dY ** 2, 1e-300)),
           "g2_activated_one_quadrature_limit": 3.0, "one_quadrature_limit_valid": limit_valid,
           "eigenvalue_ratio": eig_ratio, "yield_slope_q": float(M[0, 0]), "yield_slope_p": float(M[1, 1]),
           "cross_slope": float(M[0, 1]), "interference_b": b}
    if n_samples > 0:
        rng = np.random.default_rng(0) if rng is None else rng
        q = rng.normal(0.0, float(sigma_q), int(n_samples))
        pp = rng.normal(0.0, float(sigma_p), int(n_samples))
        Y = np.sum(np.abs(J0[None, :] + q[:, None] * A[None, :] + pp[:, None] * B[None, :]) ** 2, axis=1)
        out["mc"] = {"mean_yield": float(Y.mean()), "var_yield": float(Y.var()), "g2_total": float(np.mean(Y ** 2) / np.mean(Y) ** 2),
                     "g2_activated": float(np.mean((Y - Y0) ** 2) / max(np.mean(Y - Y0) ** 2, 1e-300)), "n_samples": int(n_samples)}
    return out


def fluctuation_response_linear(driver: BicircularDriver, medium: SBEMedium, order: int = 6, eps: Optional[float] = None,
                                n_cycles: float = 8.0, pts_per_cycle: int = 60, n_mc: int = 20000) -> dict:
    """Perturbative route to the fluctuation-activated forbidden yield.

    Deterministic runs with the quantum mode's amplitude displaced by 0, ±eps and ±2 eps along each quadrature (the
    axes of the Husimi samples, rotated by ``theta``) give, on the masked frequencies of the order, the amplitude's
    expansion along that quadrature, J(x) = J0 + x J1 + x^2 J2 + x^3 J3 + x^4 J4 (five-point differences; nine runs).
    For Gaussian fluctuations of widths ``(sigma_max, sigma_min)`` the predictions are the exact moments of the yield
    Y = sum_k |J_k|^2 of the expanded amplitude J0 + sum_n (q^n J_n,q + p^n J_n,p), by Gauss-Hermite quadrature in
    both quadratures:

    * the mean ``predicted_yield`` is exact to fourth order in the fluctuation, <Y> = Y0 + sum_i sigma_i^2 y2_i +
      3 sum_i sigma_i^4 y4_i + ..., with y2 = |J1|^2 + 2 Re J0*.J2 and y4 = |J2|^2 + 2 Re (J1*.J3 + J0*.J4) (sums over
      the masked frequencies). The term 2 Re J0*.J2 is the interference of the second-order response with the
      classical floor J0, of the same order as |J1|^2;
    * the variance contains every term that the expanded amplitude generates. Its series converges more slowly than
      the mean's: in a cubic test medium at order 6, where the fourth-order term changes the mean by 3 %, the series
      truncated at sigma^4 misses 19 % of the variance.

    The mixed responses beyond the linear one (q p, q^2 p, ...) are left out, smaller by (sigma_min / sigma_max)^2 for
    a squeezed mode. ``expansion_residual`` is the largest relative change of the activated mean and of the variance
    when the expansion stops at the third order instead of the fourth; ``expansion_valid`` requires it below 0.05. On
    the reproducer (gapped graphene, H6) and on test media a residual below 0.05 kept the mean within 0.3 % and the
    variance within 1.5 % of exact Gaussian averages; at residuals of 0.18-0.29 the variance was off by 0.8-13 %, and
    at 0.5 (sigma_max = 0.004 with a classical 2 omega field of 0.012) by a factor 25, where a linear amplitude
    gives the mean 21 % too large and a g2 near 3 instead of 2.2.

    ``expansion_q`` and ``expansion_p`` hold (J1, J2, J3, J4). ``yield_slope_q`` and ``yield_slope_p`` are y2, the
    coefficients of sigma^2 in the mean yield (already squared response norms: they must not be squared again);
    ``linear_slope_q``/``_p`` are their |J1|^2 parts, ``interference_slope_q``/``_p`` the 2 Re J0*.J2 parts and
    ``fourth_order_q``/``_p`` the y4. ``var_interference`` is the leading term b^T S b of the variance (b_i = 2 Re
    J0*.J1_i, S = diag(sigma_max^2, sigma_min^2)) and ``var_quadratic`` the rest. ``g2_total_predicted`` =
    <Y^2>/<Y>^2 and ``g2_activated_exact`` = <(Y - Y0)^2>/<Y - Y0>^2 = 1 + Var/<Y - Y0>^2: with a floor its leading
    term b^T S b / <Y - Y0>^2 grows as 1/sigma^2, and it equals the chi-square(1) value 3 only when one quadrature
    dominates and the interference with the floor is negligible (``one_quadrature_limit_valid``). ``mc_check`` samples
    the same expanded amplitudes (a check of the quadrature). This route is the independent cross-check of the
    Husimi-sampling route :func:`forbidden_harmonic_spectrum`.
    """
    t = _time_grid(driver, n_cycles, pts_per_cycle)
    eps = 0.1 * max(driver.sigma_max, 0.01 * driver.E2) if eps is None else float(eps)
    orders = (order - 1, order, order + 1)
    rot = np.exp(1j * float(driver.theta))                  # the quadrature axes of sample_amplitudes

    def amp(delta):
        r = vector_response(medium, driver.field(t, n_cycles, delta=delta), t, driver.omega, orders)
        win = np.hanning(len(t))
        dt = float(t[1] - t[0])
        F = np.fft.fftfreq(len(t), dt) * 2 * np.pi
        J = np.fft.fft((r["current_x"] + 1j * r["current_y"]) * win) * dt
        mask = np.abs(np.abs(F) / driver.omega - order) < 0.3
        return J[mask], r["yield"][order], F[mask]
    J0, Y0, Fm = amp(0.0)

    def expansion(axis):
        p1, m1, p2, m2 = (amp(c * eps * axis)[0] for c in (1.0, -1.0, 2.0, -2.0))
        J1 = (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * eps)
        J2 = (-(p2 + m2) + 16.0 * (p1 + m1) - 30.0 * J0) / (24.0 * eps**2)
        J3 = ((p2 - m2) - 2.0 * (p1 - m1)) / (12.0 * eps**3)
        J4 = ((p2 + m2) - 4.0 * (p1 + m1) + 6.0 * J0) / (24.0 * eps**4)
        res = float(np.linalg.norm(p1 + m1 - 2 * J0) / max(np.linalg.norm(p1 - m1), 1e-300))
        return (J1, J2, J3, J4), res
    (A, Cq, Eq, Gq), lin_res = expansion(rot)
    (B, Cp, Ep, Gp), _ = expansion(1j * rot)
    sig = np.array([float(driver.sigma_max), float(driver.sigma_min)])
    S = np.diag(sig**2)

    def re(x, y):
        return float(np.real(np.sum(np.conj(x) * y)))
    Y0m = re(J0, J0)
    lin = np.array([re(A, A), re(B, B)])
    intf = np.array([2 * re(J0, Cq), 2 * re(J0, Cp)])
    y2 = lin + intf
    y4 = np.array([re(Cq, Cq) + 2 * (re(A, Eq) + re(J0, Gq)), re(Cp, Cp) + 2 * (re(B, Ep) + re(J0, Gp))])
    b = 2.0 * np.array([re(J0, A), re(J0, B)])
    M = np.array([[y2[0], re(A, B)], [re(A, B), y2[1]]])
    Jq, Jp = np.array([A, Cq, Eq, Gq]), np.array([B, Cp, Ep, Gp])
    xs, ws = np.polynomial.hermite.hermgauss(12)                 # exact for the yield's square up to degree 23
    W = np.outer(ws, ws) / np.pi

    def moments(deg):
        """Mean and variance of the yield of the amplitude expanded to degree ``deg`` along each quadrature."""
        qn, pn = np.sqrt(2.0) * sig[0] * xs, np.sqrt(2.0) * sig[1] * xs
        fq = sum(qn[:, None] ** (n + 1) * Jq[n][None, :] for n in range(deg))
        fp = sum(pn[:, None] ** (n + 1) * Jp[n][None, :] for n in range(deg))
        Y = np.sum(np.abs(J0[None, None, :] + fq[:, None, :] + fp[None, :, :]) ** 2, axis=-1)
        m1 = float(np.sum(W * Y))
        return m1, float(np.sum(W * Y**2) - m1**2)
    Y_pred, var = moments(4)
    m3, v3 = moments(3)
    mean_dY = Y_pred - Y0m
    residual = float(max(abs(mean_dY - (m3 - Y0m)) / max(abs(mean_dY), 1e-300), abs(var - v3) / max(abs(var), 1e-300)))
    var_interference = float(b @ S @ b)
    var_quadratic = float(var - var_interference)
    g2_act = float(1.0 + var / max(mean_dY**2, 1e-300))
    MS = M @ S
    lam = np.sort(np.linalg.eigvalsh(np.sqrt(S) @ M @ np.sqrt(S)))[::-1]
    eig_ratio = float(lam[1] / lam[0]) if lam[0] > 0 else float("nan")
    limit_valid = bool(eig_ratio < 0.05 and var_interference < 0.05 * float(2.0 * np.trace(MS @ MS)))
    mc = None
    if n_mc > 0:
        rng = np.random.default_rng(0)
        q = rng.normal(0.0, sig[0], int(n_mc))[:, None]
        pp = rng.normal(0.0, sig[1], int(n_mc))[:, None]
        Jz = J0[None, :] + sum(q ** (n + 1) * Jq[n] + pp ** (n + 1) * Jp[n] for n in range(4))
        Y = np.sum(np.abs(Jz) ** 2, axis=1)
        mc = {"mean_yield": float(Y.mean()), "var_yield": float(Y.var()), "g2_total": float(np.mean(Y**2) / np.mean(Y) ** 2),
              "g2_activated": float(np.mean((Y - Y0m) ** 2) / max(np.mean(Y - Y0m) ** 2, 1e-300)), "n_samples": int(n_mc)}
    return {"order": order, "floor_yield": float(Y0), "floor_yield_masked": Y0m,
            "yield_slope_q": float(y2[0]), "yield_slope_p": float(y2[1]), "cross_slope": float(M[0, 1]),
            "linear_slope_q": float(lin[0]), "linear_slope_p": float(lin[1]),
            "interference_slope_q": float(intf[0]), "interference_slope_p": float(intf[1]),
            "fourth_order_q": float(y4[0]), "fourth_order_p": float(y4[1]),
            "response_q": float(y2[0]), "response_p": float(y2[1]),        # deprecated aliases of the slopes
            "dJ_dq": A, "dJ_dp": B, "second_order_q": Cq, "second_order_p": Cp, "J0_masked": J0, "frequencies_masked": Fm,
            "expansion_q": np.array([A, Cq, Eq, Gq]), "expansion_p": np.array([B, Cp, Ep, Gp]),
            "expansion_valid": bool(residual < 0.05),
            "predicted_yield": float(Y_pred), "activated_fraction": float(mean_dY / max(Y_pred, 1e-300)),
            "expansion_residual": residual,
            "g2_activated_part": g2_act, "g2_activated_exact": g2_act,
            "g2_activated_one_quadrature_limit": 3.0, "one_quadrature_limit_valid": limit_valid,
            "g2_total_predicted": float(1.0 + var / max(Y_pred**2, 1e-300)), "var_interference": var_interference,
            "var_quadratic": var_quadratic, "eigenvalue_ratio": eig_ratio, "mc_check": mc, "eps": eps, "linearity_residual": lin_res,
            "scope": ("expansion of the forbidden order's amplitude to fourth order along each quadrature of the quantum mode; "
                      "mean and variance of the yield exact to fourth order in each quadrature's fluctuation (interference "
                      "with the classical floor included), mixed higher-order responses left out")}
