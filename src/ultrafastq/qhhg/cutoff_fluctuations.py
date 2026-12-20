# SPDX-License-Identifier: MIT
"""Shot-to-shot cutoff fluctuations as a self-calibrating witness.

The plateau cutoff is set by the ponderomotive energy, ``E_cut = I_p +
3.17 U_p``, so it is linear in the driving intensity with a slope
``s = 3.17 U_p / I`` fixed by the medium and the wavelength.  A driver
whose intensity fluctuates therefore produces a *distribution* of
cutoffs, and the width of that distribution inherits the driver's photon
statistics: with ``Var(E_cut) = s² Var(I)`` and ``Var(I)/I² = F/\\bar n``
for a driver of Fano factor ``F``, the variance ratio

    R = Var(E_cut) / Var(E_cut)|_coherent = F

is the driver's Fano factor read off the harmonic spectrum.  A coherent
driver gives ``R = 1``, a thermal driver ``R = 1 + \\bar n``, an ``M``-mode
bright squeezed vacuum ``R = 2 + 2\\bar n/M``, and an amplitude-squeezed
driver of ``\\bar n`` photons ``R = e^{−2r}(1 − sinh²r/\\bar n) + 2 sinh²r
cosh²r/\\bar n``, which tends to ``e^{−2r} < 1`` for a bright driver and is
below one only while the photons of the squeezing are few against those of
the mean field; a ratio below one has no positive Glauber–Sudarshan
representation.

The witness is *self-calibrating*: the coherent reference is not a
separate measurement but is fixed by the mean cutoff and the mean photon
number, because a coherent state's intensity variance is its mean.  That
removes the external shot-noise calibration that every other
squeezing-certification route in the library needs.

Attribution.  The variance ratio ``e^{−2r}`` of a displaced, amplitude-
squeezed driver and its self-calibration are the result of Khurelbaatar,
Sang and Litvinyuk (arXiv:2605.21925, preprint), who treat a displaced
squeezed state and the ratio of quadrature variances.  Reading the ratio
as the driver's Fano factor, and with it the thermal and the zero-mean
bright-squeezed-vacuum values and the finite-photon-number form above, is
this library's generalization and not a statement of that work.

The library's classical intensity ensembles carry the *excess* noise of a
driver and not the vacuum contribution, so the shot-noise floor
``1/\\bar n`` is added analytically here; without it a coherent driver
would appear to have no cutoff fluctuation at all.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

#: the transduction range of :func:`cutoff_variance` is never narrower than this many knee steps (see there)
KNEE_STEPS_FLOOR = 3.0


def cutoff_slope(medium, E0: float, omega: float, rel_step: float = 0.2, n_points: int = 5, **kw) -> dict:
    """Slope of the plateau cutoff in the intensity, measured from the
    medium and compared with the ponderomotive closed form ``3.17 U_p / I``.

    The plateau knee (:func:`ultrafastq.semiclassical.plateau_knee`) is a
    staircase in the intensity: it locks onto harmonic peaks and jumps by
    about one harmonic order at intervals of several per cent of the
    intensity, with gentle ramps in between.  A slope therefore means something only together
    with the range it is taken over.  The slope returned here
    (``"slope_orders_per_relative_intensity"``, harmonic orders per unit of
    ``I/Ī``) is the least-squares slope of the knee against the relative
    intensity at ``n_points`` intensities spread evenly over
    ``1 ± rel_step``.  The default, ±20 % with five points, spans several
    steps of the staircase: it is the range for comparing with the smooth
    law.  ``n_points=2`` is the two-point derivative ``(knee₊ − knee₋) /
    (2 rel_step)``.

    ``"slope_stderr"`` is the standard error of the least-squares slope
    from the residuals of the fit (``n_points >= 3``; NaN for two points,
    which leave no residual).  ``"within_bound"`` means "not significantly
    above the bound": ``slope <= bound + 2 slope_stderr``, which for
    ``n_points=2`` is the plain comparison ``slope <= bound``.
    ``"below_bound_strictly"`` is that plain comparison for any
    ``n_points``, without the fit's uncertainty, and
    ``"depletion_factor"`` is ``slope / bound``.  The intensities used and
    their knees are returned as ``"relative_intensities"`` and
    ``"knees"``.

    The default gives 18.34 ± 0.11 and 10.5.
    """
    from ..semiclassical import plateau_knee
    n_points = int(n_points)
    rel_step = float(rel_step)
    if n_points < 2:
        raise ValueError("n_points must be at least 2 (n_points=2 is the two-point derivative)")
    if not 0.0 < rel_step < 1.0:
        raise ValueError("rel_step must lie strictly between 0 and 1 (the intensities are 1 ± rel_step of the mean)")
    f = np.linspace(1.0 - rel_step, 1.0 + rel_step, n_points)     # intensities relative to the mean
    knees = []
    for fk in f:
        r = medium.response(float(E0 * np.sqrt(fk)), omega, **kw)
        knees.append(float(plateau_knee(r["harmonics"], r["spectrum"])))
    k = np.asarray(knees, dtype=float)
    df = f - f.mean()
    sxx = float(np.sum(df**2))
    slope_orders = float(np.sum(df * (k - k.mean())) / sxx)       # d(knee in harmonic orders)/d(I/I), least squares
    if n_points >= 3:
        resid = k - (k.mean() + slope_orders * df)
        stderr = float(np.sqrt(np.sum(resid**2) / (n_points - 2) / sxx))
    else:
        stderr = float("nan")
    Up = E0**2 / (4.0 * omega**2)
    bound = float(3.17 * Up / omega)
    strictly = bool(slope_orders <= bound * (1.0 + 1e-9))
    within = strictly if n_points < 3 else bool(slope_orders <= bound * (1.0 + 1e-9) + 2.0 * stderr)
    return {"slope_orders_per_relative_intensity": slope_orders, "slope_stderr": stderr, "ponderomotive_bound": bound,
            "closed_form": bound, "within_bound": within, "below_bound_strictly": strictly,
            "depletion_factor": float(slope_orders / bound) if bound > 0 else float("nan"),
            "knees": knees, "relative_intensities": [float(x) for x in f], "rel_step": rel_step,
            "n_points": n_points, "Up": float(Up),
            "scope": ("least-squares slope of the plateau knee over n_points intensities in 1 ± rel_step of the mean "
                      "(the knee is a staircase in the intensity, so the slope belongs to that range); the "
                      "ponderomotive law 3.17 U_p / hbar omega is an upper bound that depletion pulls the measured "
                      "slope below, and within_bound allows two standard errors of the fit")}


def squeezed_fano(r: float, n_photons: float, quadrature: str = "amplitude") -> float:
    """Fano factor of the displaced squeezed state D(α)S(r)|0⟩ with ``n_photons`` photons in all, squeezed in the
    amplitude quadrature (``"amplitude"``) or in the phase quadrature (``"phase"``, anti-squeezed in amplitude):
    with |α|² = n̄ − sinh²r, Var n = |α|² e^{∓2r} + 2 sinh²r cosh²r, so

        F = e^{∓2r} (1 − sinh²r/n̄) + 2 sinh²r cosh²r / n̄ .

    The bright limit is e^{∓2r}; at a fixed photon number the noise of the squeezing itself takes over as r grows
    (F = 2.76 at r = 2.5 and 10³ photons).  ``ValueError`` when the photons of the squeezing exceed ``n_photons``."""
    if quadrature not in ("amplitude", "phase"):
        raise ValueError("quadrature is 'amplitude' or 'phase'")
    n, r = float(n_photons), float(r)
    sh2 = float(np.sinh(r) ** 2)
    if not n > 0 or sh2 > n:
        raise ValueError(f"a squeezing of r = {r:g} holds sinh^2 r = {sh2:.4g} photons, more than the {n:g} of the driver")
    sign = -2.0 if quadrature == "amplitude" else 2.0
    return float(np.exp(sign * r) * (1.0 - sh2 / n) + 2.0 * sh2 * (1.0 + sh2) / n)


def driver_fano(driver, n_photons: float = 1e6) -> dict:
    """Fano factor of a driver's photon-number distribution.

    Coherent 1; thermal ``1 + n̄``; ``M``-mode bright squeezed vacuum
    ``2 + 2n̄/M`` (its ``g2 = 1 + 2/M + 1/n̄``); amplitude- and phase-squeezed
    ``e^{∓2r}(1 − sinh²r/n̄) + 2 sinh²r cosh²r/n̄`` (:func:`squeezed_fano`: the state D(α)S(r)|0⟩ with ``n̄`` photons in
    all, whose bright limit is ``e^{∓2r}``).  A driver that exposes ``g2`` or ``squeezing`` is read
    directly, otherwise the class name decides."""
    n = float(n_photons)
    name = type(driver).__name__
    r = float(getattr(driver, "squeezing", getattr(driver, "r", 0.0)) or 0.0)
    if name == "CoherentDriver":
        F, why = 1.0, "coherent: Poissonian"
    elif name == "ThermalDriver":
        F, why = 1.0 + n, "thermal: g2 = 2"
    elif name == "BSVDriver":
        M = max(float(getattr(driver, "n_modes", 1)), 1e-12)
        F, why = 2.0 + 2.0 * n / M, f"bright squeezed vacuum, g2 = 1 + 2/M + 1/n with M = {M:g}"
    elif name == "AmplitudeSqueezedDriver":
        F, why = squeezed_fano(r, n, "amplitude"), f"amplitude squeezed, r = {r:g}, {n:g} photons"
    elif name == "PhaseSqueezedDriver":
        F, why = squeezed_fano(r, n, "phase"), f"phase squeezed, r = {r:g}, {n:g} photons"
    else:
        g2 = float(getattr(driver, "g2", 1.0))
        F, why = 1.0 + n * (g2 - 1.0), f"from g2 = {g2:g}"
    return {"fano": float(F), "n_photons": n, "sub_poissonian": bool(F < 1.0), "reason": why,
            "relative_intensity_variance": float(F / n),
            "scope": "photon-number Fano factor of the driving mode; the classical ensembles carry only its super-Poissonian part"}


def cutoff_variance(driver, medium, E0: float, omega: float, n_photons: float = 1e6,
                    n_samples: int = 24, slope: Optional[float] = None, **kw) -> dict:
    """Mean cutoff, the variance the driver's Fano factor implies, and the
    variance the classical ensemble samples (the test of linearity).

    The variance is the linear transduction ``s² Var(I/Ī)`` of the driver's
    intensity fluctuations through the cutoff slope ``s``.  Because the
    plateau knee is a staircase in the intensity (see :func:`cutoff_slope`),
    ``s`` depends on the range it is taken over.

    The driver's intensity spread is ``σ_I``, the standard deviation of its
    relative intensity: ``√(F/n̄)`` from its Fano factor, or the spread of
    the ensemble's nodes if that is larger (``"intensity_spread"``).  One
    knee step is ``2 / (3.17 U_p/ω)`` in relative intensity
    (``"knee_step"``): the intensity change that moves the ponderomotive
    cutoff by two harmonic orders, the spacing of the odd harmonics that the
    knee of the discrete spectrum locks onto.

    With ``slope=None`` the slope is taken over the driver's own range.  It
    is the least-squares slope of :func:`cutoff_slope` over ``1 ±
    rel_step``, where ``rel_step = 2 σ_I`` is floored at
    :data:`KNEE_STEPS_FLOOR` knee steps across the full range and capped at
    0.9.  The range used is returned as ``"slope_rel_step"``, with
    ``"slope_range_floored"`` True where the floor applied.  A ``slope``
    given explicitly is used as it is (``"slope_rel_step"`` None).

    ``"knee_resolved"`` is False when the spread ``2 σ_I`` is below one knee
    step.  The knee then cannot resolve the driver's fluctuations: a narrow
    driver's shots fall on one step of the staircase.  This is a limit of
    the knee as a detector, not a failure of linear response, and
    ``"linear_response_valid"`` is False with the reason in
    ``"linear_response_reason"``.  This holds in particular for coherent and
    squeezed drivers of bright light, whose shot noise ``1/√n̄`` lies far
    below a knee step.  For a resolved driver, ``"linear_response_valid"``
    holds when the variance that the ensemble samples agrees with the
    linear transduction within 25 % (``"linearity_ratio"``).  An ensemble
    without intensity spread passes trivially.
    """
    from ..experiment import _stratified_nodes
    from ..semiclassical import plateau_knee
    nodes, weights, _, _ = _stratified_nodes(driver, E0, int(n_samples))
    nodes = np.asarray(nodes, float)
    weights = np.asarray(weights, float)
    knees = []
    for E in nodes:
        r = medium.response(float(E), omega, **kw)
        knees.append(float(plateau_knee(r["harmonics"], r["spectrum"])))
    knees = np.asarray(knees, float)
    mean = float(np.sum(weights * knees))
    var_classical = float(np.sum(weights * (knees - mean) ** 2))
    u = nodes**2 / E0**2                                           # the nodes' intensities relative to the mean
    I_rel_var = float(np.sum(weights * (u - np.sum(weights * u)) ** 2))
    f = driver_fano(driver, n_photons)
    spread = float(max(np.sqrt(f["relative_intensity_variance"]), np.sqrt(I_rel_var)))   # sigma_I
    bound = 3.17 * E0**2 / (4.0 * omega**2) / omega                    # orders per unit relative intensity
    knee_step = float(2.0 / bound) if bound > 0 else float("inf")
    knee_resolved = bool(2.0 * spread >= knee_step)
    if slope is not None:
        s, rel, floored, stderr = float(slope), None, False, float("nan")
    else:
        floor = KNEE_STEPS_FLOOR * knee_step / 2.0
        rel = float(min(max(2.0 * spread, floor), 0.9))
        floored = bool(2.0 * spread < floor)
        sl = cutoff_slope(medium, E0, omega, rel_step=rel, **kw)
        s, stderr = sl["slope_orders_per_relative_intensity"], sl["slope_stderr"]
    var_total = float(s**2 * f["relative_intensity_variance"])
    var_sql = float(s**2 / max(float(n_photons), 1e-300))
    var_linear = float(s**2 * I_rel_var)
    ratio_lin = float(var_classical / var_linear) if var_linear > 0 else 1.0
    if not knee_resolved:
        valid = False
        why = (f"the driver's intensity spread 2 sigma_I = {2.0 * spread:.3g} of the mean is below one knee step "
               f"({knee_step:.3g}) of the discrete spectrum, so the knee cannot resolve the fluctuations")
    elif var_linear == 0:
        valid, why = True, "the classical ensemble has no intensity spread; nothing to test"
    else:
        valid = bool(abs(ratio_lin - 1.0) < 0.25)
        why = (f"the sampled cutoff variance is {ratio_lin:.3g} times the linear transduction "
               f"({'within' if valid else 'outside'} the 25 % tolerance)")
    return {"mean_cutoff": mean, "variance": var_total, "variance_sql": var_sql,
            "variance_classical_sampled": var_classical, "variance_classical_linear": var_linear,
            "linearity_ratio": ratio_lin, "linear_response_valid": valid, "linear_response_reason": why,
            "knee_resolved": knee_resolved, "knee_step": knee_step, "intensity_spread": spread,
            "fano": f["fano"], "slope": s, "slope_stderr": stderr, "slope_rel_step": rel,
            "slope_range_floored": floored, "n_photons": float(n_photons),
            "nodes": nodes, "weights": weights, "knees": knees, "n_samples": int(n_samples),
            "scope": ("the variance follows from the driver's Fano factor through a linear transduction of the intensity, "
                      "with the cutoff slope taken over the range the driver explores unless given; the sampled ensemble "
                      "tests that linearity over that range, and a driver narrower than one knee step is not resolved")}


def sub_sql_witness(driver, medium, E0: float, omega: float, n_photons: float = 1e6, n_samples: int = 24,
                    **kw) -> dict:
    """Cutoff-variance ratio against the coherent-driver reference.

    ``R < 1`` certifies a sub-Poissonian driver without an external
    shot-noise calibration; the reference is fixed by the mean photon
    number, which the mean cutoff and the slope already determine.

    Where the ratio comes from is stated in ``"ratio_source"``:

    * ``"sampled cutoffs"``: the driver's fluctuations span at least one knee step (``"knee_resolved"``), so the
      ensemble of sampled cutoffs measures them through the medium.  The ratio is the sampled cutoff variance over
      the coherent reference ``s²/n̄``, plus one for the shot noise that a classical ensemble does not carry; it
      depends on the medium's actual knee response and can differ from the driver's Fano factor (``"fano_input"``),
      which it is to be compared with.  It carries the quadrature error of the ensemble's nodes on the driver's
      intensity variance (stratified nodes underweight the tail: 0.71 of a thermal law's variance with 8 nodes, 0.83
      with 16), and for a bright squeezed vacuum the classical ensemble also omits the ``1/n̄`` of ``g2`` (``1 +
      2n̄/M`` against ``F = 2 + 2n̄/M``).
    * ``"driver's Fano factor (input)"``: the fluctuations lie below one knee step, as for every bright coherent or
      squeezed driver, and the sampled cutoffs hold no information on them.  The ratio is then the Fano factor that
      :func:`driver_fano` assigns to the driver, an input of the calculation and not a result of it: the medium does
      not enter, and the verdicts ``"sub_sql"`` and ``"p_function_negative"`` restate the driver's class.

    The witness is a design calculation on quadrature nodes, not on shots: it carries no statistical error
    (``"stderr"`` is None) and no significance (``"significance"`` is None where the ratio is the input, and 0.0
    for a sampled ratio, which a classical ensemble never puts below one).  :func:`shots_to_certify_sub_sql` gives
    the shots a measurement of the ratio needs."""
    cv = cutoff_variance(driver, medium, E0, omega, n_photons=n_photons, n_samples=n_samples, **kw)
    fano = float(cv["fano"])
    measured = bool(cv["knee_resolved"] and cv["variance_classical_sampled"] > 0 and cv["variance_sql"] > 0)
    sampled = float(cv["variance_classical_sampled"] / cv["variance_sql"] + 1.0) if cv["variance_sql"] > 0 else float("nan")
    R = sampled if measured else fano
    return {"ratio": R, "fano_inferred": R, "fano_input": fano, "ratio_sampled": sampled if measured else float("nan"),
            "ratio_source": "sampled cutoffs" if measured else "driver's Fano factor (input)",
            "threshold": 1.0, "sub_sql": bool(R < 1.0),
            "p_function_negative": bool(R < 1.0), "stderr": None,
            "significance": 0.0 if measured else None,
            "variance": cv["variance"], "variance_sql": cv["variance_sql"], "mean_cutoff": cv["mean_cutoff"],
            "linear_response_valid": cv["linear_response_valid"], "linearity_ratio": cv["linearity_ratio"],
            "linear_response_reason": cv["linear_response_reason"], "knee_resolved": cv["knee_resolved"],
            "slope": cv["slope"], "slope_rel_step": cv["slope_rel_step"],
            "n_photons": float(n_photons), "n_samples": int(n_samples),
            "scope": ("the ratio is measured on the sampled cutoffs where the driver spans a knee step and is the "
                      "driver's Fano factor, an input, where it does not; the coherent reference is set by the mean "
                      "photon number rather than by a separate calibration run")}


def fano_reference(kind: str = "coherent", n_photons: float = 1e6, n_modes: int = 1,
                   squeezing: float = 0.0) -> dict:
    """Closed-form cutoff-variance ratio for the standard drivers:
    coherent 1, thermal ``1 + n̄``, ``M``-mode bright squeezed vacuum
    ``2 + 2n̄/M``, amplitude-squeezed ``e^{−2r}(1 − sinh²r/n̄) + 2 sinh²r cosh²r/n̄`` (:func:`squeezed_fano`; ``e^{−2r}``
    for a bright driver)."""
    n = float(n_photons)
    kinds = ("amplitude_squeezed", "bsv", "coherent", "thermal")
    if kind not in kinds:
        raise ValueError(f"kind must be one of {sorted(kinds)}")
    table = {"coherent": 1.0, "thermal": 1.0 + n, "bsv": 2.0 + 2.0 * n / max(int(n_modes), 1)}
    if kind == "amplitude_squeezed":
        table[kind] = squeezed_fano(float(squeezing), n, "amplitude")
    return {"kind": kind, "ratio": float(table[kind]), "sub_sql": bool(table[kind] < 1.0),
            "n_photons": n, "n_modes": int(n_modes), "squeezing": float(squeezing),
            "scope": "Fano factor of the driver's photon-number distribution, which the cutoff variance transduces"}


def shots_to_certify_sub_sql(ratio: float, confidence: float = 0.95) -> "object":
    """Shots needed to place the cutoff-variance ratio below one.

    A variance estimated from ``M`` shots of Gaussian fluctuations follows a chi-square law with ``M − 1`` degrees of
    freedom, ``(M − 1) R̂/R ~ χ²_{M−1}``.  The budget is the smallest ``M`` for which the upper confidence bound at
    the expected estimate lies below one, ``(M − 1) R / χ²_{M−1}(1 − q) ≤ 1``, with ``q`` the one-sided level of the
    two-sided quantile ``z`` of ``confidence`` (``z`` = 1.96, ``q`` = 0.975 at 95 %: the library's convention for its
    certification budgets, conservative for the one-sided claim R < 1).

    The normal approximation of the same budget, ``1 + 2 (z R / (1 − R))²`` from the relative error ``√(2/(M−1))``,
    is returned as ``extra["normal_approximation"]``.  It is the large-M limit and underestimates a small budget,
    where the chi-square law is skewed: 3.6 against 14 shots at R = 1/e, 124 against 174 at R = 0.8.  The estimate
    records ``z`` among its inputs."""
    from scipy.stats import chi2, norm
    R = float(ratio)
    if not 0.0 < R < 1.0:
        raise ValueError("the ratio must lie strictly between zero and one to be certifiable")
    z = {0.68: 1.0, 0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(round(float(confidence), 2), 1.96)
    normal = 1.0 + 2.0 * (z * R / (1.0 - R)) ** 2
    q = float(norm.cdf(z))

    def certified(M: int) -> bool:
        return bool((M - 1) * R <= chi2.ppf(1.0 - q, M - 1))

    lo, hi = 2, max(4, int(4.0 * normal) + 8)
    while not certified(hi):
        hi *= 2
    while hi - lo > 1:                                        # the bound falls monotonically with the shots
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if certified(mid) else (mid, hi)
    m = float(lo if certified(lo) else hi)
    import dataclasses

    from ..results import DesignEstimate
    est = DesignEstimate.from_band("shots to certify a sub-shot-noise cutoff variance", m, (m, 4.0 * m), "repetitions",
                                   "chi-square law of a variance estimate, self-calibrated reference",
                                   {"ratio": R, "confidence": float(confidence), "z_two_sided": float(z)},
                                   scope="no technical noise; the band is not an uncertainty: its lower edge is the "
                                         "budget and its upper edge (4x) the budget at doubled resolution")
    return dataclasses.replace(est, extra={"normal_approximation": float(normal), "one_sided_level": q})
