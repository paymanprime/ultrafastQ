# SPDX-License-Identifier: MIT
"""Experiment orchestrator: compose any driver with any medium and measurement.

The central entry point is :func:`run_experiment`, which averages a medium's
single-shot response over the quantum statistics of the driver.

Scope of the ensemble picture
-----------------------------
The photon-statistics-ensemble description of quantum-driver strong-field
physics (Gorlach et al. 2023) computes photon-counting observables of the
emission as an average of classical responses over the driver's phase-space
distribution.  ``run_experiment`` offers three levels of that average; each
is exact only under the conditions listed.

``mode="intensity"`` — ``S_q(Ω) = ∫ dI P(I) S_cl(Ω; I)``
    One cycle-averaged intensity per shot, fixed pulse envelope.  Exact for
    (i) drivers whose phase-space distribution has a well-defined
    intensity law (a *single* temporal mode, or ``M`` equal modes for the
    pulse energy only), (ii) media whose response depends on the field
    *amplitude* alone (single-color, long pulses: no carrier-envelope or
    two-color relative-phase sensitivity), and (iii) observables that are
    incoherent over the ensemble (photon-counting spectra), which is the
    exact form of ``⟨E⁻E⁺⟩`` for any driver with a positive
    Glauber–Sudarshan P function (thermal, phase-diffused) and the
    bright-limit form for squeezed vacuum.
``mode="amplitude"`` — ``∫ d²α P(α) S_cl(Ω; α)``
    Samples the complex slowly varying amplitude, so the medium sees the
    driver's phase statistics (fixed phase for coherent light; fixed
    squeezing phase with random sign for degenerate BSV; uniform phase for
    thermal light).  Required for phase-sensitive waveforms: two-color
    pump–probe drivers (only the *quantum* component fluctuates, the
    classical probe is fixed) and CEP-sensitive few-cycle pulses.  Also
    returns the coherent mean-field spectrum ``|⟨D(ω)⟩|²``, which is what
    a homodyne/interferometric measurement of the *mean* field sees and
    which vanishes for phase-diffused ensembles while the photon-counting
    spectrum ``⟨|D(ω)|²⟩`` does not.
``mode="trajectory"`` — stochastic waveforms of the multimode Gaussian process
    Samples ``E(t) = Re Σ_k c_k u_k(t) e^{iωt}`` on envelope-weighted
    temporal modes (:mod:`ultrafastq.drivers.ensemble_sampling`), so the
    intra-pulse structure of an ``M``-mode source (sub-pulse bursts,
    duration jitter) reaches the medium.  For ``M = 1`` it reproduces the
    intensity ensemble exactly (regression anchor); for ``M > 1`` the
    difference from the intensity ensemble *is* the error of the
    single-temporal-mode approximation.

What no mode includes: back-action of the medium on the driver
(displacement/phase shift of the driving mode; see
:mod:`ultrafastq.qed`) and propagation (see :mod:`ultrafastq.propagation`).
Ground-state depletion is included whenever the medium includes it
(:class:`ultrafastq.media.GasJet` does by default, through the absolute
ADK rate); heavy-tailed drivers are clipped to a medium's
``damage_threshold_wcm2`` when one is set.  A coherent driver collapses onto
its mean and returns the medium's classical response — a consistency
check *by construction*, not a validation of the ensemble physics.

Example::

    from ultrafastq.drivers import BSVDriver
    from ultrafastq.media import GasJet
    from ultrafastq.experiment import run_experiment

    out = run_experiment(BSVDriver(n_modes=1), GasJet(Ip=0.5), 0.065, 0.057,
                         n_samples=12)                       # intensity mode
    traj = run_experiment(BSVDriver(n_modes=3), GasJet(Ip=0.5), 0.065, 0.057,
                          n_samples=24, mode="trajectory")   # sub-pulse structure
"""

from __future__ import annotations

import inspect
from typing import Optional

import numpy as np

from .drivers.sources import Driver
from .gaussian_multimode.core import symplectic_eigenvalues
from .media.targets import Medium
from .semiclassical.sfa import ground_state_survival, plateau_knee, spectrum_cutoff

_MODES = ("auto", "intensity", "amplitude", "trajectory")


def _accepts_field_fn(medium: Medium) -> bool:
    """Whether the medium's single-shot response takes a waveform: a ``field_fn`` parameter (or ``**kwargs``) of
    ``spectrum`` or, for media with only the ``response`` interface of the model hierarchy, of ``response``."""
    fn = getattr(medium, "spectrum", None) or getattr(medium, "response", None)
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "field_fn" in params or any(p.kind == p.VAR_KEYWORD for p in params.values())


NODE_SCHEME = "stratified"


def set_node_scheme(scheme: str) -> None:
    """Choose how ensemble intensity nodes are placed: ``"stratified"``
    (CDF midpoints of the driver's amplitude distribution; the default,
    with an O(n_samples⁻¹) tail-undersampling error of the intensity
    moments) or ``"gauss"`` (Gauss–generalized-Laguerre nodes of the gamma
    intensity law of thermal and M-mode BSV drivers, exact for polynomial
    moments up to order 2·n_samples − 1; falls back to stratified for
    drivers without a gamma law).

    The stratified error converges slowly for moments dominated by the
    tail of a heavy intensity law: for single-mode BSV the midpoint strata
    miss 39 % of ⟨I⁴⟩ at 64 nodes and 28 % at 128, and give g² 19 %, 8 %
    and 3 % low at 8, 32 and 128 nodes, where 8 Gauss–Laguerre nodes give
    ⟨I⁴⟩ = 105⟨I⟩⁴ and g² = 3 to round-off (Gauss nodes are exact for every
    polynomial moment up to order 2·n_samples − 1).  The default is kept;
    :func:`ensemble_node_statistics_error` states the node error of a
    driver, and the convergence certificates of the question layer
    (``ask(..., certify=True)`` repeats the answer with twice the nodes or
    shots) flag an answer that has not converged in the node number."""
    global NODE_SCHEME
    if scheme not in ("stratified", "gauss"):
        raise ValueError("scheme must be 'stratified' or 'gauss'")
    NODE_SCHEME = scheme


def _gamma_shape(driver) -> Optional[float]:
    """Shape parameter k of the driver's intensity gamma law (I = I₀ x/k, x ~ Gamma(k)): thermal k = 1, M-mode
    degenerate BSV k = M/2, one arm of an M-mode twin beam k = M; None otherwise."""
    name = type(driver).__name__
    if name == "ThermalDriver":
        return 1.0
    if name == "BSVDriver":
        m = float(getattr(driver, "n_modes", 1))
        return m if getattr(driver, "statistics", "degenerate") == "twin_beam" else 0.5 * m
    return None


def _gauss_gamma_nodes(driver, mean_E0: float, n_samples: int):
    """Amplitude nodes and weights from Gauss–generalized-Laguerre
    quadrature of the gamma intensity law (∫ x^{k−1}e^{−x}/Γ(k) f(x) dx)."""
    from scipy.special import gammaln, roots_genlaguerre
    k = _gamma_shape(driver)
    n_samples = min(int(n_samples), 200)          # Laguerre roots lose precision beyond ~200 nodes
    x, w = roots_genlaguerre(int(n_samples), k - 1.0)
    w = w / np.exp(gammaln(k))
    I = mean_E0**2 * x / k
    return np.sqrt(I), w / w.sum()


def _statistics_of(driver) -> str:
    """The statistics of a driver as ``ensembles.ordering.average_validity`` reads them: one arm of a twin beam is
    thermal light (each arm of two-mode squeezed vacuum is a thermal state, whose P function is positive), whatever the
    class that carries it; otherwise the driver's class."""
    if getattr(driver, "statistics", None) == "twin_beam":
        return "thermal (one arm of a twin beam)"
    return type(driver).__name__


def _check_driver_supported(driver) -> None:
    """``run_experiment`` averages the waveform of a linearly polarized driver over its ensemble: a driver without a
    field function is refused with the reason."""
    if hasattr(driver, "field_fn"):
        return
    name = type(driver).__name__
    if name == "BicircularDriver":
        raise TypeError("run_experiment does not take a BicircularDriver: its field rotates in the plane, while "
                        "run_experiment's media respond to a linearly polarized field (GasJet's SFA is one-dimensional). "
                        "Drive a two-dimensional medium instead: applications.forbidden_harmonic_spectrum with "
                        "media.SBEMedium on a two-dimensional lattice, or media.vector_response")
    raise TypeError(f"run_experiment does not take a {name}: it has no field function (field_fn) for the ensemble")


def _check_moments_finite(driver) -> None:
    """Refuse an intensity quadrature over a driver whose intensity law has
    no finite mean or variance: the node weights and every moment built
    from them would be artefacts of the truncation rather than properties
    of the source (Manceau et al., PRL 123, 123606 (2019))."""
    if getattr(driver, "heavy_tail", False) and not getattr(driver, "moments_finite", True):
        raise ValueError(
            f"{getattr(driver, 'name', type(driver).__name__)} has a power-law intensity law whose mean and variance "
            "diverge; an ensemble quadrature over intensity nodes is not meaningful. Sample the distribution "
            "explicitly (bsv_source.sample_pareto_photons) and report medians and quantiles, or use a driver with "
            "finite moments.")


def _stratified_nodes(driver: Driver, mean_E0: float, n_samples: int):
    """CDF-stratified amplitude nodes of ``driver.amplitude_distribution``
    (or Gauss–generalized-Laguerre nodes when ``NODE_SCHEME == "gauss"`` and
    the driver has a gamma intensity law)."""
    _check_moments_finite(driver)
    if NODE_SCHEME == "gauss" and _gamma_shape(driver) is not None and n_samples > 1:
        nodes, weights = _gauss_gamma_nodes(driver, mean_E0, n_samples)
        E_grid, P = driver.amplitude_distribution(mean_E0)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(E_grid))])
        cdf /= cdf[-1]
        return nodes, weights, (E_grid, cdf), False
    E_grid, P = driver.amplitude_distribution(mean_E0)
    cdf = np.concatenate(
        [[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(E_grid))]
    )
    cdf /= cdf[-1]
    spread = np.interp(0.995, cdf, E_grid) - np.interp(0.005, cdf, E_grid)
    if spread < 0.05 * mean_E0:
        return np.array([mean_E0]), np.array([1.0]), (E_grid, cdf), True
    probs = (np.arange(n_samples) + 0.5) / n_samples
    nodes = np.interp(probs, cdf, E_grid)
    nodes = np.maximum(nodes, 1e-3 * mean_E0)
    return nodes, np.full(n_samples, 1.0 / n_samples), (E_grid, cdf), False


def ensemble_nodes(driver: Driver, mean_E0: float, n_samples: int, scheme: Optional[str] = None) -> dict:
    """The intensity-ensemble nodes of a driver: the amplitude nodes and weights over which :func:`run_experiment`
    averages a medium's response in ``mode="intensity"`` (``estimator=None``; before a medium's damage threshold clips
    or excludes nodes) and the ``ensemble_*`` functions of this module, from the same private routine.

    Parameters
    ----------
    driver : Driver
        A driver with ``amplitude_distribution``; a law without a finite mean or variance is refused, as in
        :func:`run_experiment`.
    mean_E0 : float
        Field amplitude (a.u.) at the mean intensity.
    n_samples : int
        Number of nodes requested (a positive integer).
    scheme : {"stratified", "gauss"}, optional
        The node scheme for this call only (:func:`set_node_scheme` sets it for the module; the module's scheme is
        restored afterwards, also when the call raises). None: the module's current scheme.

    Returns
    -------
    dict
        ``"E0"``: the amplitude nodes (a.u.); ``"intensity"``: ``E0**2`` (a.u. of E²; the mean intensity is
        ``mean_E0**2``); ``"weights"``: the node weights (sum 1); ``"scheme"``: the scheme the nodes come from, which
        is ``"stratified"`` also when ``"gauss"`` was asked for a driver without a gamma intensity law (coherent,
        squeezed coherent, pump-probe, heavy-tailed laws) or for one node: the stratified CDF midpoints of
        ``driver.amplitude_distribution``, equal weights ``1/n_samples``, nodes floored at ``1e-3 mean_E0``; with
        ``"gauss"`` the Gauss-generalized-Laguerre nodes of the gamma law (thermal light, M-mode BSV), at most 200
        nodes; ``"collapsed"``: True when the law is narrower than 5 % of ``mean_E0`` (99 % of its probability) and
        the nodes collapse onto the single node ``mean_E0`` with weight 1 (a coherent driver); ``"E_grid"``,
        ``"cdf"``: the amplitude grid of ``driver.amplitude_distribution(mean_E0)`` and its cumulative distribution,
        from which the stratified nodes are read.
    """
    global NODE_SCHEME
    if scheme is not None and scheme not in ("stratified", "gauss"):
        raise ValueError(f"scheme must be 'stratified', 'gauss' or None, not {scheme!r}")
    if isinstance(n_samples, bool) or not float(n_samples) == int(n_samples) or int(n_samples) < 1:
        raise ValueError(f"n_samples must be a positive integer, not {n_samples!r}")
    n = int(n_samples)
    saved = NODE_SCHEME
    try:
        if scheme is not None:
            NODE_SCHEME = scheme
        active = NODE_SCHEME
        nodes, weights, (E_grid, cdf), collapsed = _stratified_nodes(driver, mean_E0, n)
    finally:
        NODE_SCHEME = saved
    used = "gauss" if (active == "gauss" and _gamma_shape(driver) is not None and n > 1) else "stratified"
    nodes = np.asarray(nodes, float)
    return {"E0": nodes, "intensity": nodes**2, "weights": np.asarray(weights, float), "scheme": used,
            "collapsed": bool(collapsed), "E_grid": np.asarray(E_grid, float), "cdf": np.asarray(cdf, float)}


class _RespondJob:
    """Picklable per-node response evaluation for parallel ensembles."""

    def __init__(self, medium, omega, medium_kwargs):
        self.medium, self.omega, self.kw = medium, omega, dict(medium_kwargs)

    def __call__(self, job):
        E_k, ffn = job
        kw = dict(self.kw)
        if ffn is not None:
            kw["field_fn"] = ffn
        if hasattr(self.medium, "response"):
            return self.medium.response(E_k, self.omega, **kw)
        h, s_ = self.medium.spectrum(E_k, self.omega, **kw)
        return {"harmonics": h, "spectrum": s_, "amplitude": None, "ionization_fraction": 0.0}


def _run_experiment_core(
    driver: Driver,
    medium: Medium,
    mean_E0: float,
    omega: float,
    n_samples: int = 16,
    mode: str = "auto",
    rng: Optional[np.random.Generator] = None,
    damage_policy: str = "clip",
    n_jobs: int = 1,
    typed: bool = False,
    estimator=None,
    **medium_kwargs,
) -> dict:
    """Ensemble-averaged harmonic response for a (driver, medium) pair.

    ``estimator`` (intensity level, drivers with a Gamma intensity law: BSV and thermal light): ``None`` keeps the
    stratified nodes (the default, for the reproducibility of published numbers); ``"plain"``, ``"importance"``,
    ``"stratified"`` or ``"qmc"``, or a dict ``{"method", "kappa", "self_normalized", "n_boot"}``, draws ``n_samples``
    shots from :mod:`ensembles.estimators` with their weights. The result then carries ``"estimate"``: the method, the
    effective sample size, the tilt and bootstrap replicas of the ensemble spectrum (resampled shots), from which the
    caller reads the end and its interval with its own plateau band.

    ``typed=True`` returns a :class:`ultrafastq.results.Spectrum` (frozen
    dataclass with units, scope, provenance and version; dictionary-style
    read access is preserved) instead of the plain dictionary.

    ``n_jobs > 1`` evaluates the per-node medium responses in parallel
    (joblib processes when available, else a process pool); results are
    combined in node order, so the output is backend independent.

    Parameters
    ----------
    driver : Driver
        Any light source from :mod:`ultrafastq.drivers` (or a user subclass
        implementing ``amplitude_distribution`` and optionally the sampling
        hooks ``sample_amplitudes`` / ``sample_waveforms`` / ``field_fn``).
    medium : Medium
        Any target from :mod:`ultrafastq.media` (or a user subclass
        implementing ``spectrum`` and optionally ``response``).
    mean_E0 : float
        Field amplitude (a.u.) at the mean intensity.
    omega : float
        Carrier frequency (a.u.).
    n_samples : int
        Number of ensemble nodes/shots.  In ``"intensity"`` and
        ``"amplitude"`` mode the nodes are CDF-stratified (a delta-like
        coherent distribution collapses onto the mean); in
        ``"trajectory"`` mode they are stratified for single-mode drivers
        and Monte-Carlo (``rng``) otherwise.
    mode : {"auto", "intensity", "amplitude", "trajectory"}
        Level of the ensemble average (module docstring).  ``"auto"``
        selects ``"amplitude"`` for drivers with a custom (phase-sensitive)
        waveform and ``"intensity"`` otherwise.
    rng : numpy.random.Generator, optional
        Random generator for the sampling modes (default ``default_rng(0)``).
    damage_policy : {"clip", "exclude"}
        What to do with nodes above the medium's damage threshold: saturate
        them at the threshold field (the sample survives with a saturated
        response) or drop them (renormalizing the weights).
    **medium_kwargs
        Forwarded to ``medium.spectrum`` (``n_cycles``, ``pts_per_cycle``,
        ``harmonic_max``, ...).

    Returns
    -------
    dict
        ``"harmonics"``, ``"spectrum"`` — incoherent (photon-counting)
        ensemble spectrum ``⟨|D|²⟩``;
        ``"mean_field_spectrum"`` — coherent ``|⟨D⟩|²`` when the medium
        provides complex amplitudes and the mode carries phases, else None;
        ``"classical_spectrum"``, ``"classical_cutoff"`` — same medium at
        fixed ``mean_E0``;
        ``"cutoff"``/``"classical_cutoff"`` — end of the fall-off region
        (−25 dB criterion) and ``"cutoff_knee"``/``"classical_cutoff_knee"``
        — plateau end from the two-segment fit (consistent with
        ``I_p + 3.17 U_p``); see :func:`ultrafastq.semiclassical.plateau_knee`;
        ``"cutoff_knee_at_boundary"``/``"classical_cutoff_knee_at_boundary"``
        — ``"low"``/``"high"`` when that knee is a boundary of
        the fitted orders (no knee in range, e.g. the few orders of a solid),
        else None;
        ``"cutoff_at_range_end"``/``"classical_cutoff_at_range_end"`` — True
        when the −25 dB end lies within one harmonic order of the top of the
        computed range (the ``cap_margin`` of the ``capped`` flag of
        :func:`ultrafastq.semiclassical.sfa.measured_end`): the spectrum
        stays above the threshold to the top of the range, so the value is
        the range's end, not a cutoff (heavy-tailed thermal and
        bright-squeezed-vacuum ensembles, for example single-mode BSV on argon
        at 1.5e14 W/cm², 8 cycles, 200 points per cycle: H99.9 of a range
        ending at H99.9).  Widen the range (``pts_per_cycle``) to find the
        end, or compare spectra at fixed orders;
        ``"amplitude_nodes"`` (|α| per node), ``"phases"``, ``"weights"``,
        ``"mode"``;
        ``"ionization_fraction_nodes"``/``"ionization_fraction"`` — per-node
        and ensemble-averaged ground-state depletion (GasJet);
        ``"damage_fraction"`` — probability mass of the driver above the
        damage threshold (0 if none); ``"relative_energies"`` and
        ``"m_eff_from_energies"`` (trajectory mode);
        ``"driver"``/``"medium"`` names.
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}")
    _check_driver_supported(driver)
    _check_moments_finite(driver)                    # every mode: a law without a finite mean has no ensemble average
    rng = np.random.default_rng(0) if rng is None else rng
    T = 2 * np.pi / omega
    # the waveforms built here must span the window the medium integrates over; without n_cycles that is the medium's
    # own default (GasJet: the SFA's 8 cycles; the solids: 10), not a separate one
    n_cycles = float(medium_kwargs.get("n_cycles", _medium_default_cycles(medium)))
    t_total = n_cycles * T
    if mode == "auto":
        custom = driver.field_fn(mean_E0, omega, t_total) is not None
        mode = "amplitude" if custom else "intensity"
    if estimator is not None and mode not in ("intensity", "trajectory"):
        raise ValueError("estimators are available at the intensity and trajectory levels")
    if mode != "intensity" and not _accepts_field_fn(medium):
        raise ValueError(
            f"{medium.name} does not accept a waveform (field_fn); only "
            "mode='intensity' is available for it"
        )

    def respond(E_k: float, ffn=None) -> dict:
        kw = dict(medium_kwargs)
        if ffn is not None:
            kw["field_fn"] = ffn
        if hasattr(medium, "response"):
            return medium.response(E_k, omega, **kw)
        h, s = medium.spectrum(E_k, omega, **kw)      # duck-typed media
        return {"harmonics": h, "spectrum": s, "amplitude": None,
                "ionization_fraction": 0.0}

    # ---------------------------------------------------------------- nodes
    E_max = (medium.max_field_amplitude()
             if hasattr(medium, "max_field_amplitude") else None)
    damage_fraction = 0.0
    phases = None
    rel_energies = None
    field_fns = None
    estimate_info = None

    if mode == "intensity":
        if estimator is not None:                     # Shots from an estimator, with their weights
            from scipy import stats as _st

            from .ensembles.estimators import GammaIntensityLaw, sample_intensities
            shape = _gamma_shape(driver)
            if shape is None:
                raise ValueError("estimators need a Gamma intensity law (BSV or thermal drivers)")
            spec = {"method": estimator} if isinstance(estimator, str) else dict(estimator)
            spec.setdefault("kappa", 2.0)
            spec.setdefault("self_normalized", False)
            spec.setdefault("n_boot", 200)
            law = GammaIntensityLaw(1.0, 2.0 * shape)          # intensities in units of the mean
            shots = sample_intensities(law, n_samples, spec["method"], rng=rng if rng is not None else np.random.default_rng(),
                                       kappa=float(spec["kappa"]), self_normalized=bool(spec["self_normalized"]))
            nodes = mean_E0 * np.sqrt(shots.intensities)
            weights = shots.weights
            if E_max is not None:
                damage_fraction = float(_st.gamma.sf((E_max / mean_E0) ** 2, shape, scale=1.0 / shape))
            estimate_info = {"method": spec["method"], "n": int(n_samples), "ess": shots.ess, "kappa": float(spec["kappa"]),
                             "self_normalized": bool(spec["self_normalized"]), "n_boot": int(spec["n_boot"])}
        else:
            nodes, weights, (E_grid, cdf), collapsed = _stratified_nodes(
                driver, mean_E0, n_samples)
            if E_max is not None:
                damage_fraction = float(1.0 - np.interp(E_max, E_grid, cdf))
        field_fns = [driver.field_fn(float(E_k), omega, t_total) for E_k in nodes]
    elif mode == "amplitude":
        base_nodes, weights, (E_grid, cdf), collapsed = _stratified_nodes(
            driver, mean_E0, n_samples)
        if collapsed:
            a0 = driver.sample_amplitudes(1, mean_E0, rng)[0]
            # delta-like distribution: keep the mean modulus exactly
            alphas = np.array([mean_E0 * np.exp(1j * np.angle(a0))])
        else:
            alphas = driver.sample_amplitudes(len(base_nodes), mean_E0, rng)
        if E_max is not None:
            damage_fraction = float(1.0 - np.interp(E_max, E_grid, cdf))
        nodes = np.abs(alphas)
        phases = np.angle(alphas)
        weights = np.full(len(nodes), 1.0 / len(nodes))
        field_fns = [driver.field_fn_complex(a, mean_E0, omega, t_total)
                     for a in alphas]
    elif estimator is not None:  # trajectory level with an estimator: BSV waveforms
        from .drivers.ensemble_sampling import temporal_modes
        from .ensembles.estimators import sample_waveform_coefficients
        stat = getattr(driver, "statistics", "degenerate")
        if type(driver).__name__ != "BSVDriver" or stat not in ("degenerate", "twin_beam"):
            raise ValueError("trajectory-level estimators are for BSV drivers (degenerate or one arm of a twin beam)")
        spec = {"method": estimator} if isinstance(estimator, str) else dict(estimator)
        spec.setdefault("kappa", 2.0)
        spec.setdefault("n_boot", 200)
        spec.setdefault("self_normalized", False)
        # the integer number of temporal modes
        from .drivers.sources import temporal_mode_layout
        M, layout_weights = temporal_mode_layout(driver, None, spec.get("mode_weights"))
        coeffs, weights = sample_waveform_coefficients(n_samples, M, spec["method"], rng=rng if rng is not None else np.random.default_rng(),
                                                       kappa=float(spec["kappa"]), mode_weights=layout_weights,
                                                       statistics=stat)
        modes_fn = temporal_modes(t_total, M, "sin2")
        fns = []
        for c in coeffs.astype(complex):
            def fn(t, c=c):
                return mean_E0 * np.real((c @ modes_fn(t)) * np.exp(1j * omega * t))
            fn.coefficients = c
            fn.relative_energy = float(np.sum(np.abs(c) ** 2))
            fns.append(fn)
        rel_energies = np.array([f.relative_energy for f in fns])
        nodes = mean_E0 * np.sqrt(np.maximum(rel_energies, 1e-12))
        field_fns = list(fns)
        if E_max is not None:
            damage_fraction = float(np.sum(weights[nodes > E_max]) / np.sum(weights))
        estimate_info = {"method": spec["method"], "n": int(n_samples), "ess": float(weights.sum() ** 2 / np.sum(weights**2)),
                         "kappa": float(spec["kappa"]), "self_normalized": bool(spec["self_normalized"]), "n_boot": int(spec["n_boot"]),
                         "level": "trajectory"}
    else:  # trajectory
        fns = driver.sample_waveforms(n_samples, mean_E0, omega, t_total, rng)
        rel_energies = np.array([f.relative_energy for f in fns])
        nodes = mean_E0 * np.sqrt(np.maximum(rel_energies, 1e-12))
        weights = np.full(len(fns), 1.0 / len(fns))
        field_fns = list(fns)
        if E_max is not None:
            damage_fraction = float(np.mean(nodes > E_max))

    # ------------------------------------------------------ damage handling
    if E_max is not None and damage_fraction > 0.0:
        above = nodes > E_max
        if damage_policy == "clip":
            scale = np.where(above, E_max / nodes, 1.0)
            nodes = np.minimum(nodes, E_max)
            new_fns = []
            for f, s_k in zip(field_fns, scale):
                if f is None or s_k == 1.0:
                    new_fns.append(f)
                else:
                    new_fns.append(lambda t, f=f, s_k=s_k: s_k * f(t))
            field_fns = new_fns
        elif damage_policy == "exclude":
            keep = ~above
            if not keep.any():
                raise ValueError("every node exceeds the damage threshold")
            nodes = nodes[keep]
            weights = weights[keep] / weights[keep].sum()
            field_fns = [f for f, k in zip(field_fns, keep) if k]
            if phases is not None:
                phases = phases[keep]
            if rel_energies is not None:
                rel_energies = rel_energies[keep]
        else:
            raise ValueError("damage_policy must be 'clip' or 'exclude'")

    # ------------------------------------------------------------ averaging
    # Media may size their harmonic grids from the field amplitude (plasma
    # mirrors), so establish a common grid from the LARGEST node and
    # interpolate every node's response onto it.
    i_max = int(np.argmax(nodes))
    # a medium with response_batch (the native 3D TDSE: intensity bands sharing grids and a run store; the gas jet: the
    # SFA kernels of all nodes in threads; the 1D TDSE atom: the shots as rows of one array) answers all the nodes of a
    # level in one call when they use its own pulse (no waveform); a serial batch (batch_parallel False) gives way to a
    # process pool (n_jobs > 1)
    batch_outs = None
    cl = None
    cl_fn = driver.field_fn(mean_E0, omega, t_total)
    if hasattr(medium, "response_batch") and all(f is None for f in field_fns) and (
            n_jobs == 1 or getattr(medium, "batch_parallel", True)):
        # the coherent reference at the mean field rides in the same batch; a node at the mean field is reused
        same = [k for k, E_k in enumerate(nodes) if float(E_k) == float(mean_E0)]
        joint = cl_fn is None and bool(getattr(medium, "independent_batch", False))   # a batch whose members do not share grids
        extra = [float(mean_E0)] if (joint and not same) else []
        batch_outs = medium.response_batch([float(E_k) for E_k in nodes] + extra, omega, **medium_kwargs)
        if extra:
            cl = batch_outs.pop()
        elif same and joint:
            cl = batch_outs[same[0]]
    ref = batch_outs[i_max] if batch_outs is not None else respond(float(nodes[i_max]), field_fns[i_max])
    h_ref = ref["harmonics"]
    spectrum = np.zeros_like(h_ref, dtype=float)
    has_amp = ref.get("amplitude") is not None and mode != "intensity"
    mean_amp = np.zeros_like(h_ref, dtype=complex) if has_amp else None
    ion = []
    dep_nodes = []
    if batch_outs is not None:
        outs = batch_outs
    elif n_jobs != 1 and len(nodes) > 1:
        from .parallel import parallel_map
        jobs = [(float(E_k), f_k) for k, (E_k, f_k) in enumerate(zip(nodes, field_fns)) if k != i_max]
        results = parallel_map(_RespondJob(medium, omega, medium_kwargs), jobs, n_jobs=n_jobs)
        outs = []
        it = iter(results)
        for k in range(len(nodes)):
            outs.append(ref if k == i_max else next(it))
    else:
        outs = [ref if k == i_max else respond(float(E_k), f_k) for k, (E_k, f_k) in enumerate(zip(nodes, field_fns))]
    shot_rows = [] if estimate_info is not None else None
    for k, (E_k, w_k, f_k) in enumerate(zip(nodes, weights, field_fns)):
        out = outs[k]
        h, s = out["harmonics"], out["spectrum"]
        if shot_rows is not None:
            shot_rows.append(s if (len(h) == len(h_ref) and np.allclose(h, h_ref)) else np.interp(h_ref, h, s, left=0.0, right=0.0))
        if len(h) == len(h_ref) and np.allclose(h, h_ref):
            spectrum += w_k * s
            if has_amp:
                mean_amp += w_k * out["amplitude"]
        else:
            spectrum += w_k * np.interp(h_ref, h, s, left=0.0, right=0.0)
            if has_amp:
                mean_amp += w_k * np.interp(h_ref, h, out["amplitude"],
                                            left=0.0, right=0.0)
        ion.append(float(out.get("ionization_fraction", 0.0)))
        dep_nodes.append(float(out["ground_state_depletion"]) if "ground_state_depletion" in out
                         else float(out.get("ionization_fraction", 0.0)))

    if cl is None:
        cl = respond(mean_E0, cl_fn)
    cl_spectrum = np.asarray(cl["spectrum"], float)
    h_cl = np.asarray(cl["harmonics"], float)
    if not (h_cl.shape == h_ref.shape and np.allclose(h_cl, h_ref)):
        # a medium that sizes its grid from the field (a plasma mirror) gives the reference on a grid of its own: it is
        # returned on the ensemble's harmonics, as every node is; its cutoffs are read on its own grid
        cl_spectrum = np.interp(h_ref, h_cl, cl_spectrum, left=0.0, right=0.0)
    ion = np.array(ion)
    dep_nodes = np.array(dep_nodes)
    knee = plateau_knee(h_ref, spectrum, details=True)
    knee_cl = plateau_knee(cl["harmonics"], cl["spectrum"], details=True)
    cut = spectrum_cutoff(h_ref, spectrum)
    cut_cl = spectrum_cutoff(cl["harmonics"], cl["spectrum"])
    _out = {
        "harmonics": h_ref,
        "spectrum": spectrum,
        "mean_field_spectrum": (np.abs(mean_amp) ** 2 if has_amp else None),
        "classical_spectrum": cl_spectrum,
        "cutoff": cut,
        "classical_cutoff": cut_cl,
        "cutoff_at_range_end": _cutoff_at_range_end(h_ref, cut),
        "classical_cutoff_at_range_end": _cutoff_at_range_end(cl["harmonics"], cut_cl),
        "cutoff_knee": knee["knee"],
        "classical_cutoff_knee": knee_cl["knee"],
        "cutoff_knee_at_boundary": knee["at_boundary"],
        "classical_cutoff_knee_at_boundary": knee_cl["at_boundary"],
        "amplitude_nodes": nodes,
        "phases": phases,
        "weights": weights,
        "mode": mode,
        "ionization_fraction_nodes": ion,
        "ionization_fraction": float(np.sum(weights * ion)),
        "ground_state_depletion": float(np.sum(weights * dep_nodes)),
        "classical_ionization_fraction": float(cl.get("ionization_fraction", 0.0)),
        "damage_fraction": damage_fraction,
        "damage_policy": damage_policy if E_max is not None else None,
        "relative_energies": rel_energies,
        "m_eff_from_energies": (
            _m_eff(rel_energies) if rel_energies is not None else None),
        "driver": driver.name,
        "medium": medium.name,
        "convention": ref.get("convention"),          # what the spectrum is, as the medium's response names it
    }
    if estimate_info is not None:
        from .ensembles.estimators import IID_DESIGNS, estimate_spectrum
        if estimate_info["method"] in IID_DESIGNS:
            _, reps = estimate_spectrum(np.asarray(shot_rows), np.asarray(weights), n_boot=estimate_info["n_boot"],
                                        rng=np.random.default_rng(12345), self_normalized=estimate_info["self_normalized"],
                                        design=estimate_info["method"])
        else:                                        # stratified or qmc shots: no bootstrap interval
            reps = None
            estimate_info["interval"] = "none: the bootstrap over shots needs independent shots (plain or importance)"
        estimate_info["replicas"] = reps
        if isinstance(estimator, dict) and estimator.get("keep_shots"):
            estimate_info["shot_spectra"] = np.asarray(shot_rows)
            estimate_info["weights"] = np.asarray(weights)
            estimate_info["shot_amplitudes"] = np.asarray(nodes)
        _out["estimate"] = estimate_info
    if typed:
        from .results import Spectrum
        return Spectrum.from_run(_out, scope=str(_out.get("scope", "ensemble-averaged harmonic spectrum")))
    return _out


def _cutoff_at_range_end(harmonics, cutoff, cap_margin: float = 1.0) -> bool:
    """True when the -25 dB end of :func:`spectrum_cutoff` lies within ``cap_margin`` orders of the top of the computed
    range (the convention of the ``capped`` flag of :func:`ultrafastq.semiclassical.sfa.measured_end`): the end then
    marks the top of the range, not the end of the fall-off."""
    h = np.asarray(harmonics, float)
    return bool(h.size > 0 and float(cutoff) >= float(h.max()) - float(cap_margin))


def _m_eff(rel_energies: np.ndarray) -> float:
    from .drivers.ensemble_sampling import effective_mode_number
    return effective_mode_number(rel_energies)


def ensemble_survival(
    driver: Driver, mean_E0: float, omega: float, Ip: float = 0.5,
    n_samples: int = 16, n_cycles: float = 8.0, pts_per_cycle: int = 220,
) -> dict:
    """Per-node ground-state ionization fractions of a gas target (cheap).

    Runs only the ADK survival integral (no dipole) on the intensity-ensemble
    nodes: a diagnostic of how much of a heavy-tailed driver's intensity
    distribution lies in the saturated-ionization regime.
    """
    T = 2 * np.pi / omega
    t = np.linspace(0.0, n_cycles * T, int(n_cycles * pts_per_cycle))
    nodes, weights, _, _ = _stratified_nodes(driver, mean_E0, n_samples)
    fr = []
    for E_k in nodes:
        ffn = driver.field_fn(float(E_k), omega, n_cycles * T)
        E = (ffn(t) if ffn is not None
             else E_k * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t))
        fr.append(ground_state_survival(t, E, Ip)["ionization_fraction"])
    fr = np.array(fr)
    return {"amplitude_nodes": nodes, "weights": weights,
            "ionization_fraction_nodes": fr,
            "ionization_fraction": float(np.sum(weights * fr)),
            "saturated_fraction": float(np.sum(weights * (fr > 0.9)))}


def ensemble_convergence(
    driver: Driver,
    medium: Medium,
    mean_E0: float,
    omega: float,
    n_samples_list=(8, 12, 24, 48),
    pts_per_cycle_list=(140, 220, 300),
    plateau_range=(5.0, 20.0),
    n_cycles: float = 8.0,
    pts_per_cycle: int = 200,
    mode: str = "intensity",
    tol: Optional[dict] = None,
    end_band=None,
    **kwargs,
) -> dict:
    """Convergence of an ensemble result in node count and time grid.

    Runs :func:`run_experiment` for each ``n_samples`` at fixed grid and for
    each ``pts_per_cycle`` at fixed node count, and reports the plateau
    yield (spectrum integrated over ``plateau_range`` orders), the plateau
    knee and the −25 dB end, together with their changes between successive
    settings.  A knob (nodes, grid) is reported as converged when the last
    change of every quantity is within ``tol``: ``{"yield": 0.10, "cutoff":
    2.0}`` by default, the relative change of the yield and the absolute
    change, in harmonic orders, of both cutoffs (the plateau knee and the
    −25 dB end).

    The −25 dB end is read in two ways.  ``"drop"`` is the end that
    :func:`run_experiment` returns (``"cutoff"``): its plateau level is the
    median over the lower half of the computed range, which a finer grid
    extends into the fall-off, so this reading moves with the grid where the
    spectrum does not (single-mode BSV on hydrogen, 1.5e14 W/cm², 800 nm, 32
    nodes: H69.2 at 220 and H73.8 at 300 points per cycle, the two spectra
    within 0.13 dB of each other).  ``"end"`` is read by
    :func:`~ultrafastq.semiclassical.sfa.measured_end` against one band fixed
    in harmonic orders for every run (``end_band``; by default from H11 to the
    three-step cutoff N_c = (I_p + 3.17 U_p)/ω of the mean intensity when the
    medium has an ionization potential ``Ip``, otherwise to the knee of the
    mean-field spectrum of the first run, and at least to H12), with its
    status (``ok``, ``capped``, ``floor``, ``undefined``); in the example it is
    H69.0 at both grids.  The node verdict reads ``"drop"`` (at one grid the
    reading is the same for every node count); the grid verdict reads
    ``"end"`` and requires it ``ok`` at the last two grids (a capped or
    undefined end cannot show convergence).



    Returns
    -------
    dict
        ``"nodes"``: {n: {yield, knee, drop, end, end_status,
        ionization_fraction}}, ``"grid"``: {pts: {...}},
        ``"node_changes"`` / ``"grid_changes"``: successive relative changes
        of the yield and absolute changes of the knee, ``"drop"`` and
        ``"end"`` (``knee_abs``, ``drop_abs``, ``end_abs``), ``"end_band"``:
        the band of ``"end"``, ``"converged"``: {"nodes": bool, "grid": bool}.
    """
    from .semiclassical.sfa import measured_end
    tol = {"yield": 0.10, "cutoff": 2.0, **dict(tol or {})}
    if set(tol) != {"yield", "cutoff"}:
        raise ValueError(f"tol takes the keys 'yield' and 'cutoff', not {sorted(set(tol) - {'yield', 'cutoff'})}")
    band = None if end_band is None else (float(end_band[0]), float(end_band[1]))
    ip = getattr(medium, "Ip", None)
    if band is None and isinstance(ip, (int, float, np.floating)) and not isinstance(ip, bool) and float(ip) > 0.0:
        n_c = (float(ip) + 3.17 * float(mean_E0) ** 2 / (4.0 * float(omega) ** 2)) / float(omega)
        band = (11.0, max(n_c, 12.0))

    def summarize(out):
        nonlocal band
        h, sp = np.asarray(out["harmonics"], float), np.asarray(out["spectrum"], float)
        if band is None:                                     # no Ip: the knee of the mean-field spectrum of the first run
            band = (11.0, max(float(out["classical_cutoff_knee"]), 12.0))
        m = (h > plateau_range[0]) & (h < plateau_range[1])
        e = measured_end(h, sp, plateau_band=band)
        return {"yield": float(sp[m].sum()), "knee": float(out["cutoff_knee"]),
                "drop": float(out["cutoff"]), "end": float(e.value), "end_status": e.status,
                "ionization_fraction": float(out["ionization_fraction"])}

    nodes = {}
    for n in n_samples_list:
        out = run_experiment(driver, medium, mean_E0, omega, n_samples=int(n),
                             mode=mode, n_cycles=n_cycles,
                             pts_per_cycle=pts_per_cycle, **kwargs)
        nodes[int(n)] = summarize(out)
    grid = {}
    n_fixed = int(n_samples_list[-1]) if len(n_samples_list) else 12
    for pts in pts_per_cycle_list:
        out = run_experiment(driver, medium, mean_E0, omega, n_samples=n_fixed,
                             mode=mode, n_cycles=n_cycles,
                             pts_per_cycle=int(pts), **kwargs)
        grid[int(pts)] = summarize(out)

    def changes(table):
        keys = list(table)
        ch = []
        for a, b in zip(keys[:-1], keys[1:]):
            ya, yb = table[a]["yield"], table[b]["yield"]
            ch.append({"from": a, "to": b,
                       "yield_rel": float(abs(yb - ya) / max(ya, 1e-300)),
                       "knee_abs": float(abs(table[b]["knee"] - table[a]["knee"])),
                       "drop_abs": float(abs(table[b]["drop"] - table[a]["drop"])),
                       "end_abs": float(abs(table[b]["end"] - table[a]["end"]))})
        return ch

    def settled(ch, end_key, table):
        last = ch[-1]
        ok = last["yield_rel"] < tol["yield"] and last["knee_abs"] <= tol["cutoff"] and last[end_key] <= tol["cutoff"]
        if end_key == "end_abs":                             # the end must be measured at both grids
            ok = ok and table[last["from"]]["end_status"] == table[last["to"]]["end_status"] == "ok"
        return bool(ok)

    nc, gc = changes(nodes), changes(grid)
    conv = {"nodes": bool(nc and settled(nc, "drop_abs", nodes)), "grid": bool(gc and settled(gc, "end_abs", grid))}
    return {"nodes": nodes, "grid": grid, "node_changes": nc,
            "grid_changes": gc, "end_band": band, "converged": conv}


def _harmonic_quantum_state_impl(
    driver: Driver,
    medium: Medium,
    mean_E0: float,
    omega: float,
    orders=(3, 5, 7),
    coupling: float = 1e-4,
    n_samples: int = 12,
    mode: str = "amplitude",
    rng: Optional[np.random.Generator] = None,
    include_cross: bool = True,
    component: str = "joint",
    typed: bool = False,
    **medium_kwargs,
) -> dict:
    """Quantum state of the harmonic modes under a QUANTUM driver.

    Composes the two pictures of the library: for each ensemble sample
    (complex amplitude or stochastic waveform of the driver, Sec. III.A
    scope) the medium's single-shot dipole ⟨d(t)⟩ is computed and turned
    into the Gaussian harmonic state of the displacement picture
    (:func:`ultrafastq.gaussian_multimode.joint_harmonic_state`:
    displacements α_q ∝ g Ĩ_q and the second-order pair correlations
    ξ_qq' ∝ −g²Ĩ_qĨ_q'); the harmonic state is the classical mixture
    ``ρ = Σ_k w_k ρ_k`` over the driver ensemble
    (:class:`ultrafastq.gaussian_multimode.GaussianMixture`).

    Scope.  Within the displacement picture this is the driver-traced
    harmonic state: exact for drivers with a positive P function (thermal,
    phase-diffused; the mixture over coherent amplitudes IS the state), and
    the bright-limit sampling approximation for squeezed vacuum.  Not
    included: correlations between the driver and the harmonics (their
    joint state is not a product), back-action of the medium on the driver,
    and propagation.  ``mode="amplitude"`` (default) carries the driver's
    phase statistics, which is what makes odd-harmonic displacements flip
    sign for a sign-random (degenerate BSV) driver; ``"trajectory"`` adds
    intra-pulse structure; ``"intensity"`` (aligned phases) is provided for
    comparison only.

    ``component="joint"`` (default) uses the weak-emission joint state
    (displacement plus the second-order pair term ξ_qq' = −g²Ĩ_qĨ_q',
    valid for |α_q| ≲ 0.5); ``component="coherent"`` uses the pure
    displacement picture (coherent harmonic modes, any brightness), for
    which the mixture's g²(0) equals the driver's intensity-moment ratio
    ⟨I^{2p}⟩/⟨I^p⟩² exactly (an analytic anchor).  ``mode="linear_response"``
    (bright Gaussian drivers only) returns instead a Gaussian state from
    the linearized coherent transfer of the driver's quantum fluctuations
    — the only route in the library to squeezed harmonics from squeezed
    drivers, flagged as an approximation (see the returned ``"scope"``).

    Returns
    -------
    dict
        ``"mixture"`` (GaussianMixture), ``"orders"``, ``"weights"``,
        ``"amplitude_nodes"``, per-order ``"photon_statistics"``
        (mean_n, var_n, spread_var_n, mandel_q, g2), ``"squeezing"``
        (component vs mixture minimum variance per order),
        ``"classical_state"`` (the medium driven at ``mean_E0``, coherent
        driver), ``"witness"`` (covariance-based log-negativity of the
        lowest order vs the rest), ``"mode"``, ``"scope"``.
    """
    from .gaussian_multimode import GaussianMixture, joint_harmonic_state

    if mode not in ("intensity", "amplitude", "trajectory", "linear_response"):
        raise ValueError("mode must be 'intensity', 'amplitude', 'trajectory' or 'linear_response'")
    if not hasattr(medium, "response"):
        raise ValueError("medium must provide response() with a dipole time series")
    rng = np.random.default_rng(0) if rng is None else rng
    T = 2 * np.pi / omega
    n_cycles = float(medium_kwargs.get("n_cycles", 8.0))
    medium_kwargs.setdefault("n_cycles", n_cycles)
    t_total = n_cycles * T
    omegas = [float(q) * omega for q in orders]
    if mode == "linear_response":
        return _linear_response_harmonic_state(driver, medium, mean_E0, omega, orders,
                                               omegas, coupling, t_total, medium_kwargs,
                                               noise_model=medium_kwargs.pop("noise_model", "minimal") if isinstance(medium_kwargs, dict) else "minimal")

    if mode == "intensity":
        nodes, weights, _, _ = _stratified_nodes(driver, mean_E0, n_samples)
        fns = [driver.field_fn(float(E), omega, t_total) for E in nodes]
    elif mode == "amplitude":
        base, weights, _, collapsed = _stratified_nodes(driver, mean_E0, n_samples)
        if collapsed:
            alphas = np.array([mean_E0 * np.exp(1j * np.angle(driver.sample_amplitudes(1, mean_E0, rng)[0]))])
        else:
            alphas = driver.sample_amplitudes(len(base), mean_E0, rng)
        nodes = np.abs(alphas)
        weights = np.full(len(nodes), 1.0 / len(nodes))
        fns = [driver.field_fn_complex(a, mean_E0, omega, t_total) for a in alphas]
    else:
        fns = driver.sample_waveforms(n_samples, mean_E0, omega, t_total, rng)
        nodes = mean_E0 * np.sqrt(np.maximum([f.relative_energy for f in fns], 1e-12))
        weights = np.full(len(fns), 1.0 / len(fns))

    if component not in ("joint", "coherent"):
        raise ValueError("component must be 'joint' or 'coherent'")

    def build(out):
        if component == "joint":
            return joint_harmonic_state(out["dipole"], out["t"], omegas,
                                        coupling=coupling, include_cross=include_cross)
        return _coherent_harmonic_state(out["dipole"], out["t"], omegas, coupling)

    states = []
    for E_k, f_k in zip(nodes, fns):
        kw = dict(medium_kwargs)
        if f_k is not None:
            kw["field_fn"] = f_k
        out = medium.response(float(E_k), omega, **kw)
        if "dipole" not in out:
            raise ValueError(f"{medium.name} response has no dipole time series")
        states.append(build(out))
    mix = GaussianMixture(weights, states)
    cl = medium.response(mean_E0, omega, **dict(medium_kwargs))
    classical = build(cl)
    stats = {int(q): mix.photon_statistics(k) for k, q in enumerate(orders)}
    sq = {int(q): mix.squeezing_report(k) for k, q in enumerate(orders)}
    witness = mix.covariance_witness([0]) if len(orders) > 1 else None
    return {"mixture": mix, "orders": list(orders), "weights": np.asarray(weights),
            "amplitude_nodes": np.asarray(nodes), "photon_statistics": stats,
            "squeezing": sq, "classical_state": classical, "witness": witness,
            "mode": mode, "coupling": float(coupling), "component": component,
            # the scope of the components the mixture is made of
            "scope": ("driver-traced harmonic state in the displacement picture: exact for "
                      "P-representable drivers, bright-limit sampling for squeezed vacuum; "
                      "no driver-harmonic correlations, back-action or propagation"
                      if component == "coherent" else
                      "driver-traced harmonic state of weak-emission components: the displacement picture with "
                      "the second-order pair term xi_qq' = -g^2 I_q I_q' (a phenomenological ansatz, valid for "
                      "|alpha_q| < 0.5; component='coherent' is the displacement picture alone, exact for "
                      "P-representable drivers); no driver-harmonic correlations, back-action or propagation")}


def _coherent_harmonic_state(dipole, t, omegas, coupling):
    """Displacement-picture harmonic state: coherent modes with
    α_q = −i g Ĩ_q, Ĩ_q = ∫⟨d(t)⟩e^{iω_q t}dt."""
    from .gaussian_multimode import MultimodeGaussianState

    Iq = np.array([np.trapezoid(dipole * np.exp(1j * w * t), t) for w in omegas])
    a = -1j * coupling * Iq
    mean = np.zeros(2 * len(omegas))
    mean[0::2], mean[1::2] = np.sqrt(2) * a.real, np.sqrt(2) * a.imag
    return MultimodeGaussianState(mean, 0.5 * np.eye(2 * len(omegas)))


def _driver_quadrature_covariance(driver: Driver) -> tuple[np.ndarray, float, str]:
    """(covariance of the driver's slowly varying amplitude in vacuum units
    with the amplitude quadrature along x, mean photon number, kind) for
    the bright Gaussian drivers of :mod:`ultrafastq.drivers`."""
    name = getattr(driver, "name", "")
    if name == "coherent":
        return 0.5 * np.eye(2), 1.0e4, "coherent"
    if name in ("amplitude-squeezed", "phase-squeezed"):
        r, nbar = float(driver.r), float(driver.nbar)
        sgn = -1.0 if name == "amplitude-squeezed" else +1.0
        return 0.5 * np.diag([np.exp(2 * sgn * r), np.exp(-2 * sgn * r)]), nbar, name
    raise ValueError("linear_response mode needs a bright Gaussian driver "
                     "(coherent, amplitude-squeezed, phase-squeezed); heavy-tailed "
                     "drivers (thermal, BSV) violate the linearization — use the mixture modes")


def _linear_response_harmonic_state(driver, medium, mean_E0, omega, orders, omegas,
                                    coupling, t_total, medium_kwargs, noise_model: str = "minimal") -> dict:
    """Gaussian harmonic state from the LINEARIZED transfer of the driver's
    quantum fluctuations (an approximation, flagged as such).

    The harmonic displacement α_q(E, φ) = −i g Ĩ_q of the classical response
    is linearized around the mean field (E₀, φ = 0).  A bright Gaussian
    driver with n̄ photons has amplitude fluctuations δE/E₀ = δx_d/√(2n̄) and
    phase fluctuations δφ = δp_d/√(2n̄) (δx_d, δp_d in vacuum units), so
    δα_q = (∂α_q/∂E)(E₀/√(2n̄)) δx_d + (∂α_q/∂φ)(1/√(2n̄)) δp_d defines a real
    2×2 map L_q from driver to harmonic quadratures — derived from the
    frequency-resolved SFA response by numerical differentiation of the
    complex harmonic amplitude (it contains the amplitude→phase coupling of
    the intensity-dependent harmonic phase).  The harmonic covariance is
    ``Σ = L Σ_d Lᵀ + N`` with the minimal added noise of a linear map,
    ``N_q = ½|1 − det L_q| 𝟙`` per mode (``noise_model="minimal"``, the
    Caves bound; exact for passive maps and shears, physical for any gain);
    ``noise_model="copy"``, ``½𝟙 + L(Σ_d − ½𝟙)Lᵀ``, is for comparison and
    is not a valid state when ‖L‖ > 1.  Then:
    a coherent driver returns coherent harmonics; an amplitude-squeezed
    driver returns amplitude-squeezed (and correlated) harmonics; the
    transfer gain of order q is |L_q| ≈ p_q |α_q|/|α| with the effective
    nonlinearity p_q = ∂ln|α_q|/∂ln E.  Valid when the response is linear
    over the driver's fluctuation range and the resulting covariance obeys
    the uncertainty principle (checked: ``"physical"``).
    """
    from .gaussian_multimode import MultimodeGaussianState

    Sd, nbar, kind = _driver_quadrature_covariance(driver)
    n = len(orders)

    def alpha_q(E, phi):
        def fn(t):
            return E * np.sin(np.pi * np.clip(t / t_total, 0, 1)) ** 2 * np.cos(omega * t + phi)
        kw = dict(medium_kwargs)
        kw["field_fn"] = fn
        out = medium.response(float(E), omega, **kw)
        # Fourier sign chosen so that a driver phase +φ advances the harmonic phase (+qφ):
        # the transfer map is then orientation preserving (det L_q > 0), as a physical
        # linear map must be; the opposite sign describes α_q → α_q* (a reflection).
        Iq = np.array([np.trapezoid(out["dipole"] * np.exp(-1j * w * out["t"]), out["t"]) for w in omegas])
        return 1j * coupling * Iq

    a0 = alpha_q(mean_E0, 0.0)
    dE = 1e-3 * mean_E0
    dphi = 1e-3
    dadE = (alpha_q(mean_E0 + dE, 0.0) - alpha_q(mean_E0 - dE, 0.0)) / (2 * dE)
    dadphi = (alpha_q(mean_E0, dphi) - alpha_q(mean_E0, -dphi)) / (2 * dphi)
    p_eff = np.real(np.conj(a0) * dadE) * mean_E0 / np.maximum(np.abs(a0) ** 2, 1e-300)
    L = np.zeros((2 * n, 2))
    for k in range(n):
        cx = dadE[k] * mean_E0 / np.sqrt(2 * nbar)      # complex response to δx_d
        cp = dadphi[k] / np.sqrt(2 * nbar)              # complex response to δp_d
        L[2 * k, 0], L[2 * k + 1, 0] = np.sqrt(2) * cx.real, np.sqrt(2) * cx.imag
        L[2 * k, 1], L[2 * k + 1, 1] = np.sqrt(2) * cp.real, np.sqrt(2) * cp.imag
    if noise_model == "copy":
        cov = 0.5 * np.eye(2 * n) + L @ (Sd - 0.5 * np.eye(2)) @ L.T
    elif noise_model == "minimal":
        # minimal added noise of a linear map (Caves): each harmonic mode receives
        # ½|1 − det L_q| 𝟙 on top of L_q Σ_d L_qᵀ, which makes every single-mode
        # output physical for any gain (attenuator, amplifier or shear)
        cov = L @ Sd @ L.T
        for k in range(n):
            Lq = L[2 * k:2 * k + 2, :]
            cov[2 * k:2 * k + 2, 2 * k:2 * k + 2] += 0.5 * abs(1.0 - np.linalg.det(Lq)) * np.eye(2)
    else:
        raise ValueError("noise_model must be 'minimal' or 'copy'")
    mean = np.zeros(2 * n)
    for k in range(n):
        mean[2 * k], mean[2 * k + 1] = np.sqrt(2) * a0[k].real, np.sqrt(2) * a0[k].imag
    state = MultimodeGaussianState(mean, cov)
    ev_joint = np.linalg.eigvalsh(cov)
    nu = symplectic_eigenvalues(cov) if np.all(ev_joint > 0) else np.full(n, np.nan)
    joint_physical = bool(np.all(ev_joint > 0) and np.all(nu >= 0.5 - 1e-9))
    gain_a = np.array([np.linalg.norm(L[2 * k:2 * k + 2, 0]) for k in range(n)])
    gain_p = np.array([np.linalg.norm(L[2 * k:2 * k + 2, 1]) for k in range(n)])
    stats, sq = {}, {}
    from .hhg_click_statistics import gaussian_photon_statistics
    modes_physical = []
    for k, q in enumerate(orders):
        red = state.reduced_single(k)
        ev = np.linalg.eigvalsh(red.cov)
        phys_k = bool(ev[0] > 0 and np.linalg.det(red.cov) >= 0.25 - 1e-9)
        modes_physical.append(phys_k)
        stats[int(q)] = gaussian_photon_statistics(red) if phys_k else {
            "mean_n": float("nan"), "var_n": float("nan"), "mandel_q": float("nan"), "g2": float("nan")}
        sq[int(q)] = {"min_variance": float(ev[0]), "max_variance": float(ev[1]),
                      "squeezing_db": float(-10 * np.log10(2 * ev[0])) if ev[0] > 0 else float("inf"),
                      "squeezed": bool(0 < ev[0] < 0.5 - 1e-12), "physical": phys_k,
                      "transfer_gain_amplitude": float(gain_a[k]),
                      "transfer_gain_phase": float(gain_p[k]),
                      "effective_nonlinearity": float(p_eff[k])}
    rel_noise = float(np.sqrt(np.max(np.linalg.eigvalsh(Sd)) / (2 * nbar)))
    cl = medium.response(mean_E0, omega, **dict(medium_kwargs))
    classical = _coherent_harmonic_state(cl["dipole"], cl["t"], omegas, coupling)
    all_modes_physical = bool(all(modes_physical))
    return {"state": state, "orders": list(orders), "photon_statistics": stats, "squeezing": sq,
            "transfer_map": L, "driver_covariance": Sd, "driver_nbar": nbar, "driver_kind": kind,
            "modes_physical": modes_physical, "joint_physical": joint_physical,
            "symplectic_eigenvalues": nu,
            "linearization_valid": bool(all_modes_physical and rel_noise < 0.1
                                        and np.all(gain_a < 1.0)),
            "driver_relative_noise": rel_noise, "classical_state": classical,
            "mode": "linear_response", "coupling": float(coupling), "noise_model": noise_model,
            "scope": ("linearized (input-output) transfer of the driver's Gaussian quantum "
                      "fluctuations to each harmonic mode: the standard weak-conversion "
                      "result, valid per mode for bright Gaussian drivers with small relative "
                      "noise and amplitude gain < 1. The JOINT covariance copies one driver "
                      "fluctuation into several modes with independent vacuum noise, which is "
                      "not a unitary map: use the reduced single-mode states; harmonic-harmonic "
                      "correlations from a common driver fluctuation need a unitary treatment "
                      "(joint_physical reports whether the joint covariance happens to be "
                      "physical). Flagged approximation; not a mixture.")}


def ati_spectrum_quantum_driver(
    driver: Driver,
    medium,
    mean_E0: float,
    omega: float,
    p_grid: np.ndarray,
    n_samples: int = 12,
    mode: str = "intensity",
    rng: Optional[np.random.Generator] = None,
    **medium_kwargs,
) -> dict:
    """Photoelectron (ATI) momentum distribution under a quantum driver in the ensemble picture.

    For each ensemble node the single-shot ATI spectrum is computed either
    from the direct-electron SFA amplitude on the node's field
    (:func:`ultrafastq.media.ati_direct_amplitude`; 2U_p direct plateau,
    no rescattering) when ``medium`` is a :class:`GasJet`, or from the
    TDSE photoelectron spectrum when ``medium`` is a
    :class:`TDSEAtom1D` (includes the 10U_p rescattering plateau; slow).
    The ensemble spectrum is the weighted average; the classical
    (coherent-driver) spectrum and the cutoffs ``2U_p`` of the mean
    intensity and of the ensemble are returned.
    """
    from .media.tdse1d import TDSEAtom1D, ati_direct_amplitude

    rng = np.random.default_rng(0) if rng is None else rng
    T = 2 * np.pi / omega
    n_cycles = float(medium_kwargs.get("n_cycles", 6.0))
    pts = int(medium_kwargs.get("pts_per_cycle", 100))
    t = np.linspace(0.0, n_cycles * T, int(n_cycles * pts), endpoint=False)
    p_grid = np.asarray(p_grid, float)
    Ip = getattr(medium, "Ip", 0.5)

    def single(E, fn):
        field = E * np.sin(np.pi * t / (n_cycles * T)) ** 2 * np.cos(omega * t) if fn is None else np.asarray(fn(t), float)
        if isinstance(medium, TDSEAtom1D):
            resp = medium.response(E, omega, n_cycles=n_cycles, pts_per_cycle=pts, field_fn=fn, photoelectrons=True)
            return medium.photoelectron_spectrum(resp, p_grid)
        return np.abs(ati_direct_amplitude(field, t, p_grid, Ip)) ** 2

    if mode == "intensity":
        nodes, weights, _, _ = _stratified_nodes(driver, mean_E0, n_samples)
        fns = [None] * len(nodes)
    elif mode == "amplitude":
        base, weights, _, collapsed = _stratified_nodes(driver, mean_E0, n_samples)
        alphas = (np.array([mean_E0 + 0j]) if collapsed else driver.sample_amplitudes(len(base), mean_E0, rng))
        nodes = np.abs(alphas)
        weights = np.full(len(nodes), 1.0 / len(nodes))
        fns = [driver.field_fn_complex(a, mean_E0, omega, n_cycles * T) for a in alphas]
    else:
        raise ValueError("mode must be 'intensity' or 'amplitude'")
    spectra = np.array([single(float(E), fn) for E, fn in zip(nodes, fns)])
    ens = np.einsum("k,kp->p", np.asarray(weights), spectra)
    classical = single(mean_E0, None)
    Up = mean_E0**2 / (4 * omega**2)
    Up_nodes = np.asarray(nodes) ** 2 / (4 * omega**2)
    return {"p_grid": p_grid, "spectrum": ens, "classical_spectrum": classical, "node_spectra": spectra,
            "amplitude_nodes": np.asarray(nodes), "weights": np.asarray(weights),
            "p_2Up_mean": float(np.sqrt(4 * Up)), "p_2Up_ensemble_max": float(np.sqrt(4 * Up_nodes.max())),
            "mode": mode, "medium": getattr(medium, "name", "medium"),
            "scope": ("ensemble average of single-shot photoelectron spectra; direct SFA (no rescattering) "
                      "for GasJet, TDSE with rescattering for TDSEAtom1D")}


def ensemble_node_statistics_error(driver, n_samples_list=(24, 48, 96, 192, 384), nbar_list=(10.0, 100.0, 1e4),
                                   mean_E0: float = 0.05) -> dict:
    """Quantify the two error sources of the classical-field (mixture)
    picture for a driver with a gamma intensity law (thermal, M-mode BSV):

    * node quadrature: g²_nodes = Σw I²/(Σw I)² against the continuous
      law's value 1 + 2/M (thermal: M = 2 in this formula, i.e. g² = 2),
      for stratified and Gauss–Laguerre nodes versus n_samples;
    * model: the classical picture reproduces the normally ordered
      intensity moments of a bright squeezed vacuum only to O(1/n̄); the
      exact quantum value comes from
      :func:`ultrafastq.states.intensity_correlation_orders`, g² = 1 + 2/M +
      1/n̄ for the M equal squeezed modes of a degenerate single beam and
      exactly the gamma-law value for the P-representable drivers (thermal
      light, one arm of a twin beam), for which the picture is exact.
    """
    _check_moments_finite(driver)
    global NODE_SCHEME
    k = _gamma_shape(driver)
    if k is None:
        raise ValueError("driver has no gamma intensity law")
    g2_classical = 1.0 + 1.0 / k
    rows = []
    saved = NODE_SCHEME
    try:
        for n in n_samples_list:
            out = {"n_samples": int(n)}
            for scheme in ("stratified", "gauss"):
                NODE_SCHEME = scheme
                nodes, w, _, _ = _stratified_nodes(driver, mean_E0, int(n))
                I = nodes**2
                g2 = float(np.sum(w * I**2) / np.sum(w * I) ** 2)
                out[f"g2_{scheme}"] = g2
                out[f"residual_{scheme}"] = float(g2 / g2_classical - 1.0)
            rows.append(out)
    finally:
        NODE_SCHEME = saved
    from .states import intensity_correlation_orders
    # the correction exists only for degenerate (single-beam) squeezed vacuum; thermal light and one arm of a twin
    # beam are P-representable, so their normally ordered moments are the gamma-law ones exactly
    degenerate = type(driver).__name__ == "BSVDriver" and getattr(driver, "statistics", "degenerate") == "degenerate"
    stats = "degenerate" if degenerate else "twin_beam"
    n_modes = 2.0 * k if degenerate else k          # fractional mode numbers kept
    model = []
    for nb in nbar_list:
        g2_exact = float(intensity_correlation_orders([2], n_modes=n_modes, nbar=float(nb), statistics=stats)[0])
        model.append({"nbar": float(nb), "g2_exact_quantum": g2_exact, "g2_classical": g2_classical,
                      "relative_model_error": float((g2_exact - g2_classical) / g2_exact)})
    return {"rows": rows, "g2_classical": g2_classical, "gamma_shape": k, "model_error": model,
            "scope": "classical-field mixture picture: node quadrature error (removable with Gauss nodes) and the O(1/nbar) "
                     "model error of sampling the Husimi-type amplitude distribution of a non-P-representable driver"}


def harmonic_quantum_state(*args, typed: bool = False, **kwargs):
    """See :func:`_harmonic_quantum_state_impl`; ``typed=True`` returns a
    :class:`ultrafastq.results.GaussianResult`."""
    out = _harmonic_quantum_state_impl(*args, **kwargs)
    if typed:
        from .results import GaussianResult
        return GaussianResult.from_harmonic_state(out)
    return out


harmonic_quantum_state.__doc__ = (_harmonic_quantum_state_impl.__doc__ or "") + "\n\n    ``typed=True`` returns a :class:`ultrafastq.results.GaussianResult`.\n"


def _medium_default_cycles(medium) -> float:
    """Pulse length (optical cycles) a medium integrates over when no ``n_cycles`` is passed: its ``default_n_cycles``
    attribute, else the default of its ``spectrum`` method, else 10."""
    val = getattr(medium, "default_n_cycles", None)
    if val is not None:
        return float(val)
    fn = getattr(medium, "spectrum", None)
    if fn is not None:
        try:
            p = inspect.signature(fn).parameters.get("n_cycles")
        except (TypeError, ValueError):
            p = None
        if p is not None and p.default is not inspect.Parameter.empty:
            return float(p.default)
    return 10.0


def run_experiment(driver, medium, mean_E0: float, omega: float, n_samples: int = 16, mode: str = "auto", rng=None,
                   damage_policy: str = "clip", n_jobs: int = 1, typed: bool = False, estimator=None, **medium_kwargs):
    """Average a medium's single-shot response over a driver's quantum state (see :func:`_run_experiment_core` for the
    levels of the average). The result carries ``"validity"``: whether the average is exact for the driver (a positive P
    function and an incoherent, normally ordered observable), holds in the bright limit (squeezed light, Husimi average,
    error of order k²/[(2k−1)n̄] for a k-photon observable), or leaves its domain (a response without depletion above
    saturation). A typed result (``typed=True``) carries it too, as ``result["validity"]``.

    The end of the spectrum.  ``"cutoff"`` is the order where the smoothed spectrum falls 25 dB below the median of a
    default band (:func:`ultrafastq.semiclassical.sfa.spectrum_cutoff`); it is not the end the question layer quotes,
    which is measured 25 dB below the plateau between H11 and the three-step cutoff with the flags of
    :func:`~ultrafastq.semiclassical.sfa.measured_end` (``capped`` at the top of the computed range).  With the default
    stratified nodes (``estimator=None``), the −25 dB end of a broad intensity law (BSV, thermal light) is not
    converged: the far tail rests on a few nodes and the end moves by several orders as nodes are added (single-mode
    BSV on hydrogen at 1.5e14 W/cm², 800 nm, 8 cycles, 200 points per cycle: H74.6, H77.3 and H69.2 with 8, 16 and 32
    nodes), and the nodes give no interval.
    For an end to quote, draw the shots with ``estimator="importance"`` and read the end and its interval from the
    bootstrap replicas with :func:`ultrafastq.ensembles.estimators.end_with_uncertainty` (as the question
    ``ensemble_cutoff`` does, with its certificates); :func:`ensemble_convergence` checks nodes and time grids."""
    from .ensembles.ordering import average_validity
    out = _run_experiment_core(driver, medium, mean_E0, omega, n_samples=n_samples, mode=mode, rng=rng,
                               damage_policy=damage_policy, n_jobs=n_jobs, typed=False, estimator=estimator, **medium_kwargs)
    out["validity"] = average_validity(_statistics_of(driver), depletion=getattr(medium, "depletion", None))
    # the run's inputs as plain data: what viz.setup_of draws the setup of the result from; rng and n_jobs are left out,
    # as neither changes the setup
    from .serialization import describe_element, plain
    out["inputs"] = {
        "driver": describe_element(driver),
        "medium": describe_element(medium),
        "mean_E0_au": float(mean_E0),
        "omega_au": float(omega),
        "n_samples": int(n_samples),
        "mode": str(mode),
        "damage_policy": str(damage_policy),
        "estimator": ({str(k): plain(v) for k, v in estimator.items()} if isinstance(estimator, dict)
                      else plain(estimator)),
        "medium_kwargs": {str(k): plain(v) for k, v in medium_kwargs.items()},
    }
    if typed:
        from .results import Spectrum
        return Spectrum.from_run(out, scope=str(out.get("scope", "ensemble-averaged harmonic spectrum")))
    return out


def run_control_variate(driver, medium, control_medium, mean_E0: float, omega: float, *, n_paired: int = 64,
                        n_control: int = 1024, base: str = "plain", kappa: float = 2.0, seed: int = 0, n_boot: int = 200,
                        **medium_kwargs) -> dict:
    """Ensemble spectrum of an expensive ``medium`` with a cheap ``control_medium`` as control variate, at the
    intensity level:

        E[f] = E[f - beta g] + beta E[g],   beta = Cov(f, g) / Var(g) per order,

    with ``n_paired`` shots on which both media respond (the same intensities, from the same seed) and ``n_control``
    independent shots of the cheap medium for E[g]; ``base`` is the sampler of both (``plain``, ``importance`` with
    ``kappa``, ``stratified``, ``qmc``).  The variance per order falls by 1 - rho^2 with rho the per-order correlation of
    the two media.  Returns the spectrum, the plain estimate of the expensive medium alone for comparison, beta, rho, and
    bootstrap replicas (paired shots and control shots resampled independently)."""
    from .ensembles.estimators import IID_DESIGNS, control_variate, estimate_spectrum
    if base not in IID_DESIGNS:
        raise ValueError(f"the control-variate bootstrap needs independent shots: base must be plain or importance, not {base!r} "
                         "")
    spec = {"method": base, "kappa": float(kappa), "keep_shots": True, "n_boot": int(n_boot)}
    rf = run_experiment(driver, medium, mean_E0, omega, n_samples=int(n_paired), mode="intensity",
                        rng=np.random.default_rng(int(seed)), estimator=spec, **medium_kwargs)
    rg = run_experiment(driver, control_medium, mean_E0, omega, n_samples=int(n_paired), mode="intensity",
                        rng=np.random.default_rng(int(seed)), estimator=spec, **medium_kwargs)
    if not np.allclose(rf["estimate"]["shot_amplitudes"], rg["estimate"]["shot_amplitudes"]):
        raise RuntimeError("the paired shots differ: the two runs did not draw the same intensities")
    rc = run_experiment(driver, control_medium, mean_E0, omega, n_samples=int(n_control), mode="intensity",
                        rng=np.random.default_rng(int(seed) + 1), estimator={**spec, "keep_shots": False}, **medium_kwargs)
    h = np.asarray(rf["harmonics"])

    def on_h(r, rows):
        hh = np.asarray(r["harmonics"])
        rows = np.asarray(rows)
        return rows if (hh.size == h.size and np.allclose(hh, h)) else np.array([np.interp(h, hh, x, left=0.0, right=0.0) for x in rows])
    f = rf["estimate"]["shot_spectra"]
    g = on_h(rg, rg["estimate"]["shot_spectra"])
    w = rf["estimate"]["weights"]
    w_norm = w / w.sum()
    g_mean = on_h(rc, np.atleast_2d(rc["spectrum"]))[0]
    cv = control_variate(f, g, g_mean, weights=w_norm)
    # bootstrap: paired shots (with the beta of the full sample) and the control mean from its own replicas
    rng = np.random.default_rng(int(seed) + 2)
    g_reps = on_h(rc, rc["estimate"]["replicas"])
    reps = np.empty((int(n_boot), h.size))
    for b in range(int(n_boot)):
        idx = rng.integers(0, len(w), size=len(w))
        wb = w_norm[idx] / w_norm[idx].sum()
        reps[b] = wb @ f[idx] - cv["beta"] * (wb @ g[idx] - g_reps[b % len(g_reps)])
    plain_f, plain_reps = estimate_spectrum(f, w_norm, n_boot=int(n_boot), rng=np.random.default_rng(int(seed) + 3))
    return {"harmonics": h, "spectrum": cv["estimate"], "beta": cv["beta"], "rho": cv["rho"],
            "variance_reduction": cv["variance_reduction"], "replicas": reps, "paired_only_spectrum": plain_f,
            "paired_only_replicas": plain_reps, "n_paired": int(n_paired), "n_control": int(n_control), "base": base}
