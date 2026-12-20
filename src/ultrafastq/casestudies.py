# SPDX-License-Identifier: MIT
"""Physics case studies composed from the library's engines.

Three quantitative studies that answer the questions a user of the
toolkit would ask, each built from public functions only:

* :func:`bsv_hhg_design_scan` — cutoff extension and harmonic yield of
  BSV-driven gas HHG *with ground-state depletion and macroscopic
  propagation*, as functions of the driver's mode number, the pulse
  energy (mean intensity) and the gas pressure;
* :func:`streaking_certification_budget` — electrons required to certify
  a given squeezing of a streaked harmonic mode at stated confidence and
  power, including the coherent calibration run that measures the
  shot-noise reference, its optimal share of the electron budget, the
  Monte-Carlo verification of the size-controlled test, and the power to
  reject the best classical-noise alternative — all for a stated
  vacuum-to-width ratio ρ = κ²/2σ₀² (:func:`certification_budget_vs_ratio`
  gives the ``(1 + 1/ρ)²`` cost of leaving the confined-mode regime);
* :func:`comb_resource_comparison` — the resonant (rank-one), Mollow-pair,
  seeded-sideband and photonic-time-crystal combs, normalized to the same
  strongest supermode squeezing, under a common per-mode loss model,
  compared as CV-QKD and cluster-state resources with their supermode
  structure quantified.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# (a) BSV-driven gas HHG: depletion + propagation design scan
# ---------------------------------------------------------------------------

#: the design scan's range holds a spectrum when its -25 dB end lies at or below 1/_SCAN_HEADROOM of the top order
_SCAN_HEADROOM = 1.3


class _RememberedResponses:
    """A medium that keeps the single-shot responses it computes, by field amplitude and grid, so that the per-node
    route of :func:`bsv_hhg_design_scan` reuses the node responses of :func:`~ultrafastq.experiment.run_experiment`
    instead of computing them a second time (the gas jet's batch response equals its single response bit for bit).
    Every other attribute is the wrapped medium's."""

    def __init__(self, medium):
        self._medium = medium
        self._memo = {}

    def __getattr__(self, name):
        if name in ("_medium", "_memo"):          # not yet set (a copy being built): no delegation, no recursion
            raise AttributeError(name)
        return getattr(self._medium, name)

    @staticmethod
    def _key(E0, omega, kwargs):
        return (float(E0), float(omega), tuple(sorted(kwargs.items())))

    def response(self, E0, omega, **kwargs):
        key = self._key(E0, omega, kwargs)
        if key not in self._memo:
            self._memo[key] = self._medium.response(E0, omega, **kwargs)
        return self._memo[key]

    def response_batch(self, E0s, omega, **kwargs):
        keys = [self._key(e, omega, kwargs) for e in E0s]
        todo = list(dict.fromkeys(float(e) for e, k in zip(E0s, keys) if k not in self._memo))
        if todo:
            for e, out in zip(todo, self._medium.response_batch(todo, omega, **kwargs)):
                self._memo[self._key(e, omega, kwargs)] = out
        return [self._memo[k] for k in keys]


def _design_scan_intensity(I, ppc, *, mode_numbers, pressures_bar, gas, Ip, omega, photon_ev, medium_length, n_samples,
                           n_cycles, plateau_range, propagation_mode) -> dict:
    """One intensity of :func:`bsv_hhg_design_scan` on one grid (``ppc`` points per cycle): the coherent reference and
    the rows of every mode number and pressure, each value that is not a measurement set to NaN with its reason in the
    row's ``"flags"``, and the reasons a longer range could cure (``"curable"``)."""
    from .drivers import BSVDriver, CoherentDriver
    from .experiment import run_experiment
    from .media import GasJet
    from .propagation import apply_macroscopic_response
    from .semiclassical import plateau_knee
    from .semiclassical.sfa import measured_end
    from .utils import intensity_wcm2_to_E0_au

    kw = dict(n_cycles=n_cycles, pts_per_cycle=int(ppc))
    med = _RememberedResponses(GasJet(Ip))
    E0 = intensity_wcm2_to_E0_au(I)
    band = (11.0, (Ip + 3.17 * E0 ** 2 / (4.0 * omega ** 2)) / omega)      # H11 to N_c of the mean intensity
    c = run_experiment(CoherentDriver(), med, E0, omega, **kw)
    h, s_c = c["harmonics"], c["spectrum"]
    top = float(np.max(h))
    curable = []

    def end_of(spec, what):
        e = measured_end(h, spec, plateau_band=band)
        if not e.ok:
            if e.status == "capped":
                curable.append(f"{what}: -25 dB end at the top of the range H{top:.1f}")
            return {"value": float(e.value), "flag": f"-25 dB end {e.status} ({e.reason})", "room": False}
        room = float(e.value) <= top / _SCAN_HEADROOM
        if not room:
            curable.append(f"{what}: -25 dB end H{e.value:.1f} above 1/{_SCAN_HEADROOM:g} of the top of the range H{top:.1f}")
        return {"value": float(e.value), "flag": None, "room": room}

    def knee_of(spec, parent, what):
        k = plateau_knee(h, spec, details=True)
        b, kv = k["at_boundary"], float(k["knee"])
        if b is not None:
            orders = np.asarray(k["orders"], float)
            if b == "high" and (orders.size == 0 or orders[-1] >= top - 2.0):     # the fitted orders reach the top
                curable.append(f"{what}: knee at the top of the range H{top:.1f}")
            return {"value": kv, "flag": f"knee at the {b} boundary of the fitted orders (H{kv:.1f}): no plateau end "
                                         "inside them"}
        if not parent["room"]:
            return {"value": kv, "flag": f"knee H{kv:.1f} read from a range (top H{top:.1f}) that does not hold the "
                                         "fall-off of its spectrum"}
        return {"value": kv, "flag": None}

    def why(*named):
        return "; ".join(f"{n}: {d['flag']}" for n, d in named if d is not None and d["flag"])

    def val(d):
        return float("nan") if d["flag"] else d["value"]

    m = (h > plateau_range[0]) & (h < plateau_range[1])
    end_c = end_of(s_c, "coherent")
    knee_c = knee_of(s_c, end_c, "coherent")
    ion_c = float(c["classical_ionization_fraction"])
    mac_c = {}
    for p in pressures_bar:
        r_c = apply_macroscopic_response(h, s_c, gas=gas, pressure_bar=p, medium_length=medium_length,
                                         ionization_fraction=ion_c, photon_ev_per_order=photon_ev)
        mac_c[p] = {"yield": float(r_c["spectrum"][m].sum()),
                    "knee": knee_of(r_c["spectrum"], end_c, f"coherent, {p:g} bar")}
    coh = {"knee": val(knee_c), "drop": val(end_c), "plateau_yield": float(s_c[m].sum()), "ionization_fraction": ion_c,
           "macroscopic": {p: {"yield": mc["yield"], "knee": val(mc["knee"])} for p, mc in mac_c.items()},
           "pts_per_cycle": int(ppc), "range_top": top,
           "flags": {k: v for k, v in (("knee", knee_c["flag"]), ("drop", end_c["flag"]),
                                       *((f"macroscopic knee {p:g} bar", mc["knee"]["flag"]) for p, mc in mac_c.items()))
                     if v}}
    rows = []
    for M in mode_numbers:
        out = run_experiment(BSVDriver(int(M)), med, E0, omega, n_samples=n_samples, **kw)
        sp = out["spectrum"]
        end_b = end_of(sp, f"M = {int(M)}")
        knee_b = knee_of(sp, end_b, f"M = {int(M)}")
        # per-node propagation: coherence length and absorption at each node's own ionization fraction, macroscopic
        # spectrum as the weighted sum of the propagated node spectra (the mean-ionization route averages before the
        # nonlinear phase-matching map); the node responses are those of run_experiment (remembered by the medium)
        node_resp = []
        if propagation_mode in ("per_node", "both"):
            for E_k in np.asarray(out["amplitude_nodes"], float):
                rk = med.response(float(E_k), omega, **kw)
                sk = rk["spectrum"] if len(rk["harmonics"]) == len(h) and np.allclose(rk["harmonics"], h) else np.interp(h, rk["harmonics"], rk["spectrum"], left=0.0, right=0.0)
                node_resp.append((sk, float(rk.get("ionization_fraction", 0.0))))
        for p in pressures_bar:
            r_b = apply_macroscopic_response(h, sp, gas=gas, pressure_bar=p, medium_length=medium_length,
                                             ionization_fraction=out["ionization_fraction"],
                                             photon_ev_per_order=photon_ev)
            per_node = None
            if node_resp:
                acc = np.zeros_like(h, dtype=float)
                for w_k, (sk, ion_k) in zip(np.asarray(out["weights"], float), node_resp):
                    rk_mac = apply_macroscopic_response(h, sk, gas=gas, pressure_bar=p, medium_length=medium_length,
                                                        ionization_fraction=ion_k, photon_ev_per_order=photon_ev)
                    acc += w_k * rk_mac["spectrum"]
                per_node = acc
            k_mac = knee_of(r_b["spectrum"], end_b, f"M = {int(M)}, {p:g} bar, mean route")
            k_mac_c = mac_c[p]["knee"]
            k_pn = knee_of(per_node, end_b, f"M = {int(M)}, {p:g} bar, per node") if per_node is not None else None
            flags = {k: v for k, v in (                  # a value's own reason; a derived value names its source
                ("knee", knee_b["flag"]),
                ("drop", end_b["flag"]),
                ("knee_coherent", knee_c["flag"]),
                ("drop_coherent", end_c["flag"]),
                ("extension_knee", why(("knee", knee_b), ("knee_coherent", knee_c))),
                ("extension_drop", why(("drop", end_b), ("drop_coherent", end_c))),
                ("knee_macroscopic", k_mac["flag"]),
                ("knee_macroscopic_coherent", k_mac_c["flag"]),
                ("extension_knee_macroscopic", why(("knee_macroscopic", k_mac), ("knee_macroscopic_coherent", k_mac_c))),
                ("coherence_length_at_knee_mm", why(("knee", knee_b))),
                ("knee_macroscopic_per_node", k_pn["flag"] if k_pn is not None else None),
                ("extension_knee_macroscopic_per_node", why(("knee_macroscopic_per_node", k_pn),
                                                            ("knee_macroscopic_coherent", k_mac_c))),
            ) if v}

            def ok(*ds):
                return all(d is not None and not d["flag"] for d in ds)

            nan = float("nan")
            rows.append({
                "mode_number": int(M), "intensity_wcm2": float(I), "pressure_bar": float(p),
                "knee": val(knee_b), "drop": val(end_b),
                "knee_coherent": val(knee_c), "drop_coherent": val(end_c),
                "extension_knee": knee_b["value"] - knee_c["value"] if ok(knee_b, knee_c) else nan,
                "extension_drop": end_b["value"] - end_c["value"] if ok(end_b, end_c) else nan,
                "yield_ratio_single_atom": float(sp[m].sum() / coh["plateau_yield"]),
                "ionization_fraction": out["ionization_fraction"],
                "ionization_fraction_coherent": ion_c,
                "yield_ratio_macroscopic": float(r_b["spectrum"][m].sum() / max(mac_c[p]["yield"], 1e-300)),
                "knee_macroscopic": val(k_mac),
                "knee_macroscopic_coherent": val(k_mac_c),
                "extension_knee_macroscopic": k_mac["value"] - k_mac_c["value"] if ok(k_mac, k_mac_c) else nan,
                "coherence_length_at_knee_mm": (float(np.interp(knee_b["value"], r_b["harmonics"], r_b["coherence_lengths"]) * 1e3)
                                                if "coherence_lengths" in r_b and ok(knee_b) else nan),
                "yield_ratio_macroscopic_per_node": (float(per_node[m].sum() / max(mac_c[p]["yield"], 1e-300)) if per_node is not None else nan),
                "knee_macroscopic_per_node": (val(k_pn) if k_pn is not None else nan),
                "extension_knee_macroscopic_per_node": (k_pn["value"] - k_mac_c["value"] if ok(k_pn, k_mac_c) else nan),
                "per_node_over_mean_yield": (float(per_node[m].sum() / max(r_b["spectrum"][m].sum(), 1e-300)) if per_node is not None else nan),
                "propagation_mode": propagation_mode,
                "pts_per_cycle": int(ppc), "range_top": top, "flags": flags,
            })
    return {"rows": rows, "coherent": coh, "curable": curable, "top": top}


def bsv_hhg_design_scan(
    mode_numbers: Sequence[int] = (1, 2, 4),
    intensities_wcm2: Sequence[float] = (1.0e14, 1.5e14, 2.5e14),
    pressures_bar: Sequence[float] = (0.01, 0.03, 0.1),
    gas: str = "Ar",
    Ip: float = 0.579,
    wavelength_nm: float = 800.0,
    medium_length: float = 1e-3,
    n_samples: int = 16,
    n_cycles: float = 8.0,
    pts_per_cycle: int = 200,
    plateau_range=(9.0, 21.0),
    propagation_mode: str = "both",
    max_pts_per_cycle: int = 600,
) -> dict:
    """Cutoff extension and harmonic yield of BSV-driven gas HHG versus
    mode number, mean intensity and gas pressure, with depletion (always,
    through :class:`GasJet`) and macroscopic propagation (Constant-formula
    phase matching with the ensemble-averaged ionization fraction).

    The −25 dB end (``"drop"``) is read 25 dB below the plateau between H11
    and the three-step cutoff N_c = (I_p + 3.17 U_p)/ω of the mean intensity
    (:func:`~ultrafastq.semiclassical.sfa.measured_end`, the end of the
    question layer and of the clamp data), for the ensemble and for the
    coherent reference alike; the knees are the two-segment fits of
    :func:`~ultrafastq.semiclassical.plateau_knee`.  Both are measurements
    only when the computed range (top order about ``pts_per_cycle``/2) holds
    the fall-off.  The scan therefore extends the grid of an intensity, by
    50 % more points per cycle per step and at most to ``max_pts_per_cycle``,
    until every spectrum of that intensity (the coherent reference and the
    ensembles) has its −25 dB end measured (status ``ok``) at or below 1/1.3
    of the top order and no knee clipped at the top of the range; the values
    of that intensity are then read on that grid (``"pts_per_cycle"`` and
    ``"range_top"`` of each row; the grids tried are in ``"grids"``).  Set
    ``max_pts_per_cycle=pts_per_cycle`` to keep one grid.  A value that the
    grid reached does not resolve is not a measurement: it is NaN, the row's
    ``"flags"`` say why, and the summary ranges leave it out.  That is an end
    at the top of the range (``capped``) or with a band too narrow
    (``undefined``, N_c < 13); a knee whose spectrum's end lacks that
    headroom, or at a boundary of the fitted orders (``plateau_knee``'s
    ``at_boundary``: no plateau end inside them, at any grid when the
    orders above the −80 dB floor end before the top of the range); and the
    extensions and the coherence length at the knee built on such a value.

    Cost: one step multiplies the cost of an intensity's runs by about 2.4
    (the SFA kernel is O(n_t²)).  With the defaults 1.0e14 W/cm² runs at 200
    points per cycle and 1.5 and 2.5e14 W/cm² at 200 and then 300; the scan
    takes about 60 s on one thread, against 46 s on one grid before release
    2.29.0, because the per-node route now reuses the node responses of
    :func:`run_experiment` instead of computing every node a second time
    (one grid alone takes 25 s).  At the defaults the ends agree with those
    read at 600 points per cycle to 0.04 orders and the knees to 1.4
    orders; two macroscopic knees, of the mean route at 0.01 bar for M = 1
    and 2 at 2.5e14 W/cm² (spectra without a plateau, clipped at H133 and
    H121 at 300 to 600 points per cycle), are flagged.

    With 200 points per cycle (top order H99.94) that end was the top of the range for M = 1 at 1.5e14 W/cm² and for M =
    1 and 2 at 2.5e14 W/cm² (``cutoff_at_range_end``), reported as extensions of 62.6, 49.7 and 49.7 orders (now 60.3,
    49.1 and 46.1); the knees of those ensembles and of M = 4 at 2.5e14 W/cm² (H24.7, 22.6, 19.6 and 48.5; H95.5, 77.3,
    88.7 and 91.3 on a range that holds them) and several macroscopic knees (H5 and H99 among them, the extremes of the
    summary's macroscopic range) came from a range that cut the fall-off; and the lower-half plateau level moved the end
    with the grid (M = 2 at 2.5e14 W/cm²: H98.8, 110.2 and 112.2 at 300, 400 and 600 points per cycle, against H96.1 at
    each with the band fixed in harmonic order).

    Returns
    -------
    dict
        ``"rows"``: one dict per (M, I, p) with the single-atom (depleted)
        knee and −25 dB cutoffs, the coherent-driver references, the
        extension in orders, the plateau yield relative to the coherent
        driver, the ensemble ionization fraction, and after propagation the
        macroscopic yield relative to the coherent driver and the
        macroscopic knee, with ``"pts_per_cycle"``, ``"range_top"`` and
        ``"flags"`` (key -> reason, empty when every value is measured);
        ``"coherent"``: baselines per intensity (with their grid and flags);
        ``"grids"``: per intensity the grids tried, the grid used, its top
        order and what it leaves unresolved; ``"summary"``: ranges of the
        measured extensions (NaN when there is none) and the number of
        flagged rows; ``"scope"``.
    """
    from .utils import wavelength_nm_to_omega_au

    if int(max_pts_per_cycle) < int(pts_per_cycle):
        raise ValueError(f"max_pts_per_cycle ({max_pts_per_cycle}) must be at least pts_per_cycle ({pts_per_cycle})")
    omega = wavelength_nm_to_omega_au(wavelength_nm)
    rows, coh, grids = [], {}, {}
    for I in intensities_wcm2:
        ppc, tried = int(pts_per_cycle), []
        while True:
            res = _design_scan_intensity(float(I), ppc, mode_numbers=mode_numbers, pressures_bar=pressures_bar, gas=gas,
                                         Ip=Ip, omega=omega, photon_ev=1239.84 / wavelength_nm,
                                         medium_length=medium_length, n_samples=n_samples, n_cycles=n_cycles,
                                         plateau_range=plateau_range, propagation_mode=propagation_mode)
            tried.append(ppc)
            if not res["curable"] or ppc >= int(max_pts_per_cycle):
                break
            ppc = min(int(max_pts_per_cycle), 2 * int(np.ceil(0.75 * ppc)))     # 50 % more points, an even number
        rows.extend(res["rows"])
        coh[I] = res["coherent"]
        grids[I] = {"tried": tried, "pts_per_cycle": ppc, "range_top": res["top"], "unresolved": res["curable"]}

    def span(key):
        v = np.array([r[key] for r in rows], float)
        v = v[np.isfinite(v)]
        return (float(v.min()), float(v.max())) if v.size else (float("nan"), float("nan"))

    return {"rows": rows, "coherent": coh, "grids": grids,
            "summary": {"extension_drop_range": span("extension_drop"),
                        "extension_knee_range": span("extension_knee"),
                        "extension_knee_macroscopic_range": span("extension_knee_macroscopic"),
                        "n_runs": len(rows), "n_flagged": int(sum(1 for r in rows if r["flags"]))},
            "scope": ("single-active-electron SFA with ADK depletion; Constant-formula phase matching "
                      "and absorption with the ensemble-averaged ionization fraction (mean route) and, per node, "
                      "with each node's own ionization fraction summed with the node weights (per-node route); no back-action, "
                      "no transverse effects; ends and knees read on a grid whose range holds them (values it does not "
                      "resolve are NaN and flagged); quantitative comparison with an experiment requires its "
                      "parameters (see benchmarks.missing_for_quantitative)")}


# ---------------------------------------------------------------------------
# (b) streaking certification budget
# ---------------------------------------------------------------------------

def streaking_certification_budget(
    r_values: Sequence[float] = (0.1, 0.2, 0.3, 0.5),
    omega: float = 0.057,
    alpha_abs: float = 2.0,
    n_delays: int = 48,
    n_cycles: float = 2.0,
    tau_e: float = 0.0,
    sigma0_sq: float = 0.01,
    coupling: float = 0.08,
    confidence: float = 0.95,
    power: float = 0.9,
    n_datasets: int = 60,
    n_datasets_lr: int = 24,
    n_boot_lr: int = 40,
    amplitude_noise: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Complete certification budget for a streaked squeezed mode.

    For each squeezing ``r``: the delta-method design estimate of the
    electrons per delay (:func:`expdata.required_electrons`); the optimal
    share of the electron budget to spend on the coherent calibration run
    that measures the shot-noise reference (from the analytic fit
    covariances, ``Var Δ_min = a/n_meas + b/n_cal`` ⇒ ``n_cal/n_meas =
    √(b/a)``); the Monte-Carlo power of the calibration-based test at the
    design budget and at twice it; the electrons giving the requested power
    (interpolated); the power of the likelihood-ratio test to reject the
    best classical-noise alternative at that budget and its size under a
    classical null with the given amplitude noise; and the longest
    photoelectron wavepacket at which the squeezing remains certifiable
    with a matched calibration.

    All budgets refer to the vacuum-to-width ratio ``ρ = κ²/2σ₀²`` of the
    regime (``"regime"``, from :func:`ultrafastq.quantum_streaking.
    certification_regime`): the defaults ``coupling = 0.08`` a.u. and
    ``sigma0_sq = 0.01`` a.u. are a confined dressing mode of about
    (1.7 nm)³ with ρ = 0.32, and the electrons scale as ``(1 + 1/ρ)²``
    (:func:`certification_budget_vs_ratio`); a free-space focus sits at
    ρ ~ 10⁻¹².  The other defaults are a light setting: ``alpha_abs = 2``,
    four values of ``r``, 60 data sets per point and 24 with 40 bootstrap
    replicates for the likelihood-ratio test.  The budget table of the
    Supplemental Material takes ``alpha_abs = 20``, 50 data sets per point
    and 48 for the likelihood-ratio test, at the same ρ.

    Returns ``{"rows": [...], "delays": ..., "regime": ..., "scope": ...}``.
    """
    from .expdata import (
        calibration_reference,
        certify_against_calibration,
        classical_alternative_test,
        required_electrons,
        sample_streaking_counts,
    )
    from .expdata.calibration import _variance_coefficients
    from .quantum_streaking import certification_limits, certification_regime, classical_noise_trace, streaking_trace
    from .quantum_streaking.streaking import AS_PER_AU
    from .states import GaussianState

    rng = np.random.default_rng(0) if rng is None else rng
    T = 2 * np.pi / omega
    delays = np.linspace(0.0, n_cycles * T, int(n_delays))
    wp = dict(tau_e=tau_e) if tau_e > 0 else None
    tkw = dict(omega=omega, coupling=coupling, sigma0_sq=sigma0_sq, wavepacket=wp)
    coh = streaking_trace(GaussianState.vacuum().displaced(alpha_abs), delays, **tkw)
    rows = []
    for r in r_values:
        sq = streaking_trace(GaussianState.squeezed_vacuum(r).displaced(alpha_abs), delays, **tkw)
        design = required_electrons(r, delays, omega=omega, coupling=coupling, sigma0_sq=sigma0_sq,
                                    confidence=confidence, power=power)
        n_design = int(np.ceil(design["electrons_per_delay"]))
        # --- calibration split from analytic covariances at a reference n
        n_ref = 200
        tr_m = sample_streaking_counts(sq, n_ref, rng)
        tr_c = sample_streaking_counts(coh, n_ref, rng)
        bm, Cm, _ = _variance_coefficients(tr_m)
        bc, Cc, _ = _variance_coefficients(tr_c)
        d = bm - bc
        a_dir = max(np.hypot(d[1], d[2]), 1e-300)
        g = np.array([1.0, -d[1] / a_dir, -d[2] / a_dir])
        a_coef = float(g @ Cm @ g) * (n_ref - 1)          # Var contribution × (n-1)
        b_coef = float(g @ Cc @ g) * (n_ref - 1)
        split = float(np.sqrt(b_coef / a_coef))            # n_cal / n_meas
        # --- Monte-Carlo power at multiples of the design budget
        def mc_power(n_m):
            n_c = max(int(round(split * n_m)), 30)
            hits = 0
            for _ in range(int(n_datasets)):
                cal = calibration_reference(sample_streaking_counts(coh, n_c, rng))
                hits += int(certify_against_calibration(sample_streaking_counts(sq, n_m, rng), cal,
                                                        confidence)["certified"])
            return hits / float(n_datasets), n_c
        grid = [max(int(f * n_design), 30) for f in (0.5, 1.0, 2.0, 4.0)]
        powers, n_cals = zip(*[mc_power(n) for n in grid])
        powers = np.array(powers)
        if powers[-1] >= power:
            n_needed = float(np.interp(power, powers, grid)) if np.any(powers < power) else float(grid[0])
        else:
            n_needed = float("nan")
        # --- classical discrimination at the needed budget
        n_use = int(np.ceil(n_needed)) if np.isfinite(n_needed) else grid[-1]
        n_c_use = max(int(round(split * n_use)), 30)
        rej_sq, rej_cl = 0, 0
        cl = classical_noise_trace(alpha_abs, delays, omega=omega, coupling=coupling, sigma0_sq=sigma0_sq,
                                   amplitude_noise=amplitude_noise, tau_e=tau_e)
        for _ in range(int(n_datasets_lr)):
            cal = calibration_reference(sample_streaking_counts(coh, n_c_use, rng))
            rej_sq += int(classical_alternative_test(sample_streaking_counts(sq, n_use, rng), cal,
                                                     n_boot=n_boot_lr, rng=rng)["rejects_classical"])
            rej_cl += int(classical_alternative_test(sample_streaking_counts(cl, n_use, rng), cal,
                                                     n_boot=n_boot_lr, rng=rng)["rejects_classical"])
        lim = certification_limits(r, omega, alpha_abs, 0.0)
        rows.append({
            "r": float(r), "db": float(10 * np.log10(np.exp(2 * r))),
            "electrons_design": n_design, "calibration_share": split / (1 + split),
            "electrons_grid": grid, "power_grid": powers.tolist(), "calibration_electrons_grid": list(n_cals),
            "electrons_for_power": n_needed, "calibration_electrons_for_power": n_c_use,
            "total_electrons_for_power": (n_needed * (1 + split) * len(delays)) if np.isfinite(n_needed) else float("nan"),
            "lr_power": rej_sq / float(n_datasets_lr), "lr_size_classical_null": rej_cl / float(n_datasets_lr),
            "tau_e_max_calibrated_as": lim["tau_e_max_calibrated"] * AS_PER_AU,
        })
    return {"rows": rows, "delays": delays, "confidence": confidence, "power": power,
            "regime": certification_regime(coupling, sigma0_sq, omega=omega,
                                           tau_e=(tau_e if tau_e > 0 else None)),
            "scope": ("Gaussian momentum model, single mode (or symmetric comb composite), "
                      "reference measured by a coherent run in the same mode; sizes and powers "
                      "from Monte Carlo; the design estimate uses the delta-method z approximation; "
                      "budgets are for the stated vacuum-to-width ratio ρ = κ²/2σ₀² and scale as (1 + 1/ρ)²")}


def certification_budget_vs_ratio(
    r: float = 0.3,
    ratios: Sequence[float] = (0.32, 0.1, 0.032, 0.01, 1e-3, 1e-6, 1e-9, 1.6e-12),
    sigma0_sq: float = 0.01,
    omega: float = 0.057,
    n_delays: int = 48,
    n_cycles: float = 2.0,
    confidence: float = 0.95,
    power: float = 0.9,
) -> dict:
    """Design electrons per delay against the vacuum-to-width ratio.

    For each ``ρ`` the coupling ``κ = √(2ρσ₀²)`` is set at fixed ``σ₀²``
    and :func:`ultrafastq.expdata.required_electrons` is evaluated for the
    squeezing ``r``; the rows carry the mode volume that ``κ`` corresponds
    to and the ratio of the budget to the ``(1 + 1/ρ)²`` law normalized at
    the first ratio.  The last default ratio is a free-space (10 µm)³ focus
    at 800 nm (κ ≈ 1.8×10⁻⁷ a.u.).

    The returned ``scope`` says what the calibration-based test costs on
    top of the design.  """
    from .expdata import required_electrons
    from .quantum_streaking import mode_volume_from_coupling
    from .quantum_streaking.streaking import AU_PER_NM3

    T = 2 * np.pi / omega
    delays = np.linspace(0.0, n_cycles * T, int(n_delays))
    rows = []
    for rho in ratios:
        kappa = float(np.sqrt(2.0 * rho * sigma0_sq))
        d = required_electrons(r, delays, omega=omega, coupling=kappa, sigma0_sq=sigma0_sq,
                               confidence=confidence, power=power, n_max=10**60)
        rows.append({"ratio": float(rho), "coupling": kappa,
                     "mode_volume_nm3": mode_volume_from_coupling(kappa, omega) / AU_PER_NM3,
                     "electrons_per_delay": float(d["electrons_per_delay"])})
    n0, rho0 = rows[0]["electrons_per_delay"], rows[0]["ratio"]
    for row in rows:
        law = n0 * ((1.0 + 1.0 / row["ratio"]) / (1.0 + 1.0 / rho0)) ** 2
        row["law_electrons_per_delay"] = float(law)
        row["ratio_to_law"] = float(row["electrons_per_delay"] / law)
    return {"rows": rows, "r": float(r), "sigma0_sq": float(sigma0_sq), "omega": float(omega),
            "law": "electrons per delay ∝ (1 + 1/ρ)² at fixed r (delta-method design estimate)",
            "scope": ("design estimates only; the Monte-Carlo calibration-based test (streaking_certification_budget, "
                      "90 % power, 60 campaigns per point) needs 2.5–3.5 times the design's electrons per delay at "
                      "ρ = 0.32")}


# ---------------------------------------------------------------------------
# (c) comb sources as CV-QKD / cluster resources under a common loss model
# ---------------------------------------------------------------------------

def _tune_to_supermode(build, r_target: float, lo: float, hi: float) -> tuple:
    """Bisection on a magnitude parameter so that the largest squeezed
    supermode of ``build(x)`` equals ``r_target``."""
    from .gaussian_multimode import squeezed_supermodes

    def rmax(x):
        sm = squeezed_supermodes(build(x))
        return float(sm["r"][0]) if sm["n_squeezed"] else 0.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if rmax(mid) < r_target:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    return x, build(x), rmax(x)


def supermode_extraction_key_rate(r: float, transmission: float, kind: str = "tmsv", protocol: str = "squeezed_homodyne") -> dict:
    """Key rate of the best pair channel obtainable by supermode extraction
    (mode-selective local oscillators projecting each side onto its
    restriction of the squeezed supermode).  ``kind="tmsv"``: twin-beam
    supermode pair (Mollow pairs, seeded sidebands, PTC) → a TMSV(r);
    ``kind="split_smsv"``: the single squeezed supermode of a rank-one
    comb split 50:50 between the two parties.  Loss ``transmission`` is
    applied per mode after extraction."""
    from .applications import key_rate_from_state
    from .gaussian_multimode import (
        MultimodeGaussianState,
        beamsplitter_symplectic,
        squeezer_symplectic,
        two_mode_squeezer_symplectic,
    )

    if kind == "tmsv":
        st = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, float(r)))
    elif kind == "split_smsv":
        st = MultimodeGaussianState.vacuum(2).apply_symplectic(squeezer_symplectic([float(r), 0.0]))
        st = st.apply_symplectic(beamsplitter_symplectic(2, 0, 1, np.pi / 4))
    else:
        raise ValueError("kind must be 'tmsv' or 'split_smsv'")
    if transmission < 1.0:
        st = st.loss([float(transmission)] * 2)
    return {"key_rate": float(max(key_rate_from_state(st, 0, 1, protocol=protocol)["key_rate"], 0.0)),
            "protocol": protocol,
            "log_negativity": float(st.log_negativity([0])), "kind": kind}


def comb_resource_comparison(
    r_target: float = 0.5,
    transmissions: Sequence[float] = (1.0, 0.9, 0.7, 0.5, 0.3, 0.1),
    orders: Sequence[int] = (11, 13, 15, 17, 19),
    n_ptc_pairs: int = 3,
    supermode_threshold: float = 1e-3,
    protocol: str = "squeezed_homodyne",
) -> dict:
    """The four comb sources normalized to the same strongest supermode
    squeezing, under a common per-mode transmission, compared as
    resources.

    Per source and transmission: number of squeezed supermodes and their
    squeezing parameters (Bloch–Messiah rank after loss), whether every
    bipartition is entangled, the best mode pair's log-negativity and
    CV-QKD key rate (reverse reconciliation, collective attacks), the
    multiplexed key rate over disjoint pairs chosen greedily by
    log-negativity, and the cluster-state resource: the nullifier variance
    ``½e^{−2r_k}`` of a linear cluster built from the surviving squeezed
    supermodes (the number of nodes below vacuum).

    Returns ``{"sources": {...}, "rows": [...], "loss_at_zero_key": {...},
    "scope": ...}``.
    """
    from .applications import key_rate_from_state
    from .gaussian_multimode import multipartite_structure, squeezed_supermodes
    from .photonic_time_crystal import ptc_output_state
    from .qshhg_sidebands import sideband_modes
    from .resonant_hhg_entangler import entangled_harmonic_state, mollow_pair_state

    q = list(orders)
    sources = {}
    kp, st, r_got = _tune_to_supermode(lambda x: entangled_harmonic_state(q, rabi_peak=0.5, detuning=0.0,
                                                                          coupling_pair=x)["state"],
                                       r_target, 0.01, 3.0)
    sources["resonant (rank one)"] = {"state": st, "parameter": ("coupling_pair", kp), "r_max": r_got}
    kp2, st2, r2 = _tune_to_supermode(lambda x: mollow_pair_state(q[:3], rabi_peak=0.5, detuning=0.0,
                                                                  coupling_pair=x)["state"],
                                      r_target, 0.01, 3.0)
    sources["Mollow pairs (rank two)"] = {"state": st2, "parameter": ("coupling_pair", kp2), "r_max": r2}
    g3, st3, r3 = _tune_to_supermode(lambda x: sideband_modes(x, orders=q[:3], kinds=["lower"] * 3,
                                                              seed_r=0.0)["state"],
                                     r_target, 0.01, 3.0)
    sources["seeded sidebands"] = {"state": st3, "parameter": ("perturbation_gain", g3), "r_max": r3}
    st4 = ptc_output_state([r_target] * n_ptc_pairs)
    sources["photonic time crystal"] = {"state": st4, "parameter": ("r_k", r_target), "r_max": float(r_target)}

    kinds = {"resonant (rank one)": "split_smsv", "Mollow pairs (rank two)": "tmsv",
             "seeded sidebands": "tmsv", "photonic time crystal": "tmsv"}
    rows = []
    for name, src in sources.items():
        base = src["state"]
        n = base.n_modes
        for T in transmissions:
            st = base.loss([float(T)] * n) if T < 1.0 else base
            extracted = supermode_extraction_key_rate(src["r_max"], float(T), kinds[name], protocol=protocol)
            sm = squeezed_supermodes(st, threshold=supermode_threshold)
            ms = multipartite_structure(st, threshold=supermode_threshold) if n <= 12 else None
            # best pair by log-negativity of the reduced two-mode state
            best = (-1.0, None)
            en_pairs = {}
            for i in range(n):
                for j in range(i + 1, n):
                    red = st.reduced([i, j])
                    en = float(red.log_negativity([0]))
                    en_pairs[(i, j)] = en
                    if en > best[0]:
                        best = (en, (i, j))
            i, j = best[1]
            kr = key_rate_from_state(st, i, j, protocol=protocol)["key_rate"]
            # greedy disjoint pairs
            used, mux = set(), 0.0
            for (a, b), en in sorted(en_pairs.items(), key=lambda kv: -kv[1]):
                if a in used or b in used or en <= 1e-9:
                    continue
                used |= {a, b}
                mux += max(key_rate_from_state(st, a, b, protocol=protocol)["key_rate"], 0.0)
            rs = np.asarray(sm["r"], dtype=float)
            rows.append({
                "source": name, "transmission": float(T), "n_modes": n,
                "n_squeezed_supermodes": int(sm["n_squeezed"]), "supermode_r": rs,
                "sum_r": float(rs.sum()) if len(rs) else 0.0,
                "all_bipartitions_entangled": (bool(ms["all_bipartitions_entangled"]) if ms else None),
                "best_pair": best[1], "best_pair_log_negativity": float(best[0]),
                "best_pair_key_rate": float(max(kr, 0.0)), "multiplexed_key_rate": float(mux),
                "supermode_extracted_key_rate": extracted["key_rate"],
                "supermode_extracted_log_negativity": extracted["log_negativity"],
                "cluster_min_nullifier_variance": float(0.5 * np.exp(-2 * rs.max())) if len(rs) else 0.5,
                "cluster_nodes_below_vacuum": int(np.sum(0.5 * np.exp(-2 * rs) < 0.5 - 1e-9)),
            })
    loss_zero, loss_zero_ext = {}, {}
    for name in sources:
        sub = [r for r in rows if r["source"] == name]
        Ts = np.array([r["transmission"] for r in sub])
        K = np.array([r["best_pair_key_rate"] for r in sub])
        Ke = np.array([r["supermode_extracted_key_rate"] for r in sub])
        alive, alive_e = Ts[K > 1e-6], Ts[Ke > 1e-6]
        loss_zero[name] = float(alive.min()) if len(alive) else float("nan")
        loss_zero_ext[name] = float(alive_e.min()) if len(alive_e) else float("nan")
    return {"sources": {k: {"parameter": v["parameter"], "r_max": v["r_max"], "n_modes": v["state"].n_modes}
                        for k, v in sources.items()},
            "rows": rows, "lowest_transmission_with_key": loss_zero,
            "lowest_transmission_with_key_extracted": loss_zero_ext,
            "scope": ("structural comb models normalized to a common strongest-supermode squeezing; "
                      "uniform per-mode transmission; reverse-reconciliation collective-attack key rates "
                      "with ideal reconciliation; cluster resource from the surviving supermode "
                      "squeezings (a linear cluster with unit CZ weights)")}


# ---------------------------------------------------------------------------
# (d) Kerr-BSV negativity budget (scale-invariant loss-tolerance map)
# ---------------------------------------------------------------------------

def kerr_bsv_negativity_budget(
    mean_photons: Sequence[float] = (4.0, 8.0),
    total_phases: Sequence[float] = (0.5, 1.0, 2.0),
    losses: Sequence[float] = (1.0, 0.8, 0.7, 0.6, 0.55, 0.52),
    transmission_bsv: float = 0.95,
    n_samples: int = 8,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Loss tolerance of the Kerr-induced Wigner negativity of the pure
    squeezed-coherent components of BSV, on the two dimensionless axes that
    the Optica experiment (Rasputnyi et al. 2026) is described by.

    A Kerr phase ``γ n̂²`` on a component of mean photon number ``n̄`` is
    characterized by the total nonlinear phase ``Φ = γ n̄`` (the classical
    S-shape parameter of the Husimi function) and the non-Gaussianity
    parameter ``Λ = γ n̄^{3/2}`` (phase spread across the photon-number
    distribution).  For each (n̄, Φ) the BSV is decomposed into squeezed
    coherent components (``bsv_mixture_decomposition``), each component is
    evolved by the Kerr unitary in Fock space and passed through loss, and
    the weighted fraction of components with a negative Wigner minimum is
    recorded, together with the mean Wigner minimum (negativity depth).
    Every state becomes Wigner-positive at 50 % loss (the output Wigner
    function is then the input Husimi function), so the tolerance is
    bounded by η > ½ for any Λ; what depends on Λ is how much of the depth
    survives between η = 1 and that bound.  The published regime
    (n̄ ~ 10¹², 25 fs) has Λ ~ 10⁶Φ, far beyond the Fock oracle; the map is
    computed where the oracle is exact and the trend with Λ is reported.

    Returns ``{"rows": [...], "loss_tolerance": {(nbar, phi): eta_min}, "scope": ...}``.
    """
    from .kerr_bsv import rasputnyi2026_preset
    from .nongaussian import bsv_mixture_decomposition
    from .nongaussian.bsv_mixture import kerr_component_negativity

    rng = np.random.default_rng(0) if rng is None else rng
    preset = rasputnyi2026_preset()
    rows, tol = [], {}
    for nbar in mean_photons:
        r0 = float(np.arcsinh(np.sqrt(nbar)))
        dec = bsv_mixture_decomposition(r0, transmission_bsv)
        betas = rng.normal(0.0, np.sqrt(dec["spread_var_beta"]), int(n_samples))
        for phi in total_phases:
            gamma = float(phi) / float(nbar)
            eta_min = None
            for eta in sorted(losses, reverse=True):
                neg, depth = [], []
                for b in betas:
                    out = kerr_component_negativity(float(b), dec["component_squeezing"], gamma,
                                                    loss=None if eta >= 1.0 else float(eta))
                    neg.append(out["negative"])
                    depth.append(out["wigner_min"])
                frac = float(np.mean(neg))
                rows.append({"nbar": float(nbar), "total_phase": float(phi), "gamma": gamma,
                             "lambda": gamma * nbar**1.5, "loss": float(eta),
                             "fraction_negative": frac, "mean_wigner_min": float(np.mean(depth)),
                             "component_squeezing": dec["component_squeezing"]})
                if frac > 0.5:
                    eta_min = float(eta)
            tol[(float(nbar), float(phi))] = eta_min
    return {"rows": rows, "loss_tolerance": tol,
            "published_regime": {"photons_per_pulse": preset["photons_per_pulse"],
                                 "pulse_duration_fs": preset["pulse_duration_fs"],
                                 "lambda_for_unit_phase": float(preset["photons_per_pulse"]) ** 0.5,
                                 "reference": preset["reference"]},
            "scope": ("Fock-space Kerr evolution of the mixture components at tractable photon numbers; "
                      "the published experiment lies at Λ ~ 10⁶ for Φ ~ 1 and is beyond the oracle — "
                      "the trend of the loss tolerance with Λ is what the library can state; the "
                      "published nonlinear phase and loss values are needed for a quantitative comparison")}


# ---------------------------------------------------------------------------
# (e) propagation of the harmonic quantum state
# ---------------------------------------------------------------------------

def propagate_harmonic_gaussian(
    state,
    delta_k: Sequence[float],
    absorption: Sequence[float],
    length: float,
    n_slices: int = 400,
) -> dict:
    """One-dimensional build-up of the harmonic Gaussian state along a
    medium: the single-atom (or thin-slab) state's symplectic generator and
    displacement are distributed over ``n_slices`` slabs; in each slab the
    accumulated field is rotated by the phase slip ``Δk_q dz`` relative to
    the driver-locked source, the slab's source is applied, and absorption
    ``e^{−α_q dz}`` acts as a loss channel.  ``delta_k`` and ``absorption``
    are per mode (a.u.⁻¹ or any unit consistent with ``length``).

    Anchors: for a coherent source (no squeezing) the output intensity
    reproduces the Constant phase-matching factor
    ``|∫₀ᴸ e^{iΔk z − α(L−z)/2} dz / L|²``; without mismatch and absorption the
    squeezing parameters add (collective enhancement); with mismatch the
    squeezing build-up is phase-matched at ``2Δk`` (half the coherence
    length of the yield) because the squeezing ellipse rotates twice as
    fast as the displacement; absorption turns the remaining squeezing into
    a mixed state.  The closed form ``r_eff = r sin(ΔkL)/(ΔkL)`` holds to
    first order in ``r`` (``first_order_law``); the exact slab composition
    returned here departs from it at finite gain because rotation and
    squeezing do not commute — at ``ΔkL = π`` the minimum variance is 0.494
    for ``r = 0.5`` and 0.177 for ``r = 2`` instead of the first-order ½
    (``first_order_residual``).

    Returns the propagated state, the yield factor per mode, the minimum
    quadrature variance per mode before and after, the purity, and (for
    more than one mode) the log-negativity of mode 0 versus the rest.
    """
    from scipy.linalg import expm, logm

    from .gaussian_multimode import MultimodeGaussianState, symplectic_eigenvalues
    from .states.core import GaussianState

    if isinstance(state, GaussianState):
        base = MultimodeGaussianState(state.mean.copy(), state.cov.copy())
    else:
        base = state
    n = base.n_modes
    dk = np.asarray(delta_k, dtype=float).reshape(n)
    al = np.asarray(absorption, dtype=float).reshape(n)
    # symplectic of the single-atom state (pure): cov = S S^T/2 -> S from Williamson/eigh
    ev, V = np.linalg.eigh(2.0 * base.cov)
    S = V @ np.diag(np.sqrt(ev)) @ V.T          # symmetric positive square root (a valid symplectic for pure states up to an orthogonal)
    K = np.real(logm(S)) / n_slices
    S_slab = expm(K)
    d_slab = base.mean / n_slices
    dz = length / n_slices
    st = MultimodeGaussianState.vacuum(n)           # covariance build-up (zero mean)
    m = np.zeros(2 * n)                              # displacement build-up, tracked separately:
    for _ in range(n_slices):                        # the single-atom state is "squeeze, then displace"
        # phase slip of the accumulated field relative to the source frame
        R = np.zeros((2 * n, 2 * n))
        for q in range(n):
            c, s_ = np.cos(dk[q] * dz), np.sin(dk[q] * dz)
            R[2 * q:2 * q + 2, 2 * q:2 * q + 2] = [[c, -s_], [s_, c]]
        T = np.array([float(np.exp(-al[q] * dz)) for q in range(n)])
        st = st.apply_symplectic(R).apply_symplectic(S_slab).loss(list(T))
        m = R @ m + d_slab
        m = m * np.repeat(np.sqrt(T), 2)
    st = MultimodeGaussianState(m, st.cov)
    # yield factor: |α_L|² relative to the phase-matched lossless build-up |Σ d|²
    mean_pm = base.mean
    yields = []
    for q in range(n):
        num = st.mean[2 * q] ** 2 + st.mean[2 * q + 1] ** 2
        den = mean_pm[2 * q] ** 2 + mean_pm[2 * q + 1] ** 2
        yields.append(float(num / den) if den > 0 else float("nan"))
    vmin_in = [float(np.linalg.eigvalsh(base.reduced_single(q).cov)[0]) for q in range(n)]
    vmin_out = [float(np.linalg.eigvalsh(st.reduced_single(q).cov)[0]) for q in range(n)]
    nu = symplectic_eigenvalues(st.cov)
    # first-order law: adding infinitesimal squeezers whose angle rotates at 2Δk gives r_eff = r sin(ΔkL)/(ΔkL); at
    # finite gain the rotation and the squeezing do not commute and the exact slab composition above departs from it
    r_in = np.array([-0.5 * np.log(2.0 * v) if v > 0 else np.inf for v in vmin_in])
    x = dk * float(length)
    sinc = np.where(np.abs(x) > 1e-12, np.sin(x) / np.where(np.abs(x) > 1e-12, x, 1.0), 1.0)
    r_first = r_in * sinc
    vmin_first = 0.5 * np.exp(-2.0 * r_first)
    out = {"state": st, "yield_factor": np.array(yields), "min_variance_in": np.array(vmin_in),
           "min_variance_out": np.array(vmin_out), "purity": float(np.prod(1.0 / (2.0 * nu))),
           "delta_k": dk, "absorption": al, "length": float(length),
           "first_order_law": {"r_in": r_in, "r_eff": r_first, "min_variance": vmin_first,
                               "law": "r_eff = r sin(Δk L)/(Δk L), valid to first order in r (lossless)"},
           "first_order_residual": np.array(vmin_out) - vmin_first}
    if n > 1:
        out["log_negativity_in"] = float(base.log_negativity([0]))
        out["log_negativity_out"] = float(st.log_negativity([0]))
    return out


def constant_yield_factor(delta_k: float, absorption: float, length: float) -> float:
    """``|∫₀ᴸ e^{iΔk z − α(L−z)/2} dz / L|²`` (numerical quadrature)."""
    z = np.linspace(0.0, length, 4001)
    f = np.trapezoid(np.exp(1j * delta_k * z - 0.5 * absorption * (length - z)), z) / length
    return float(abs(f) ** 2)


def harmonic_state_propagation_scan(
    r_total: float = 0.5,
    lengths_over_lcoh: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0),
    absorption_over_dk: Sequence[float] = (0.0, 0.5),
    n_slices: int = 400,
) -> dict:
    """Single-mode scan: a source whose phase-matched lossless build-up
    would give squeezing ``r_total`` and unit displacement, propagated over
    ``L/L_coh`` with ``L_coh = π/Δk`` at absorption ``α = a·Δk``.  Reports
    the yield factor (checked against the Constant formula), the output
    minimum variance and the purity."""
    from .states import GaussianState

    dk = 1.0
    rows = []
    for a in absorption_over_dk:
        for x in lengths_over_lcoh:
            L = x * np.pi / dk
            src = GaussianState.squeezed_vacuum(r_total).displaced(1.0)
            if L == 0:
                rows.append({"L_over_Lcoh": 0.0, "absorption_over_dk": a, "yield_factor": 1.0,
                             "constant_formula": 1.0, "min_variance_out": float(0.5 * np.exp(-2 * r_total)),
                             "purity": 1.0})
                continue
            out = propagate_harmonic_gaussian(src, [dk], [a * dk], L, n_slices=n_slices)
            rows.append({"L_over_Lcoh": float(x), "absorption_over_dk": a,
                         "yield_factor": float(out["yield_factor"][0]),
                         "constant_formula": constant_yield_factor(dk, a * dk, L),
                         "min_variance_out": float(out["min_variance_out"][0]), "purity": out["purity"]})
    return {"rows": rows, "r_total": float(r_total),
            "scope": "1-D Gaussian build-up; source phase locked to the driver; no transverse effects"}


# ---------------------------------------------------------------------------
# (f) statistics inheritance across the plateau
# ---------------------------------------------------------------------------

def statistics_inheritance_scan(
    orders: Sequence[int] = (3, 5, 7, 9, 11, 13, 15, 17, 19, 21),
    intensity_wcm2: float = 1.5e14,
    drivers=("thermal", "bsv1", "bsv2"),
    n_samples: int = 48,
    coupling: float = 300.0,
    n_cycles: float = 6.0,
    pts_per_cycle: int = 140,
) -> dict:
    """g²(0) of each harmonic order under thermal and BSV drivers (mixture
    of coherent harmonic components, exact), compared with the power-law
    prediction ``Σ_k w_k (I_k/I₀)^{2p_q} / (Σ_k w_k (I_k/I₀)^{p_q})²`` on the
    same ensemble nodes with the local nonlinearity
    ``p_q = ∂ln n_q/∂ln I`` at the mean intensity (finite differences).
    The exponent is the effective one fitted (weighted log-log) over the
    intensities the driver actually samples, with its R²; the local
    derivative at the mean intensity is reported alongside and is unusable
    in the plateau, where the yield oscillates with intensity.  For a pure
    power law over the sampled range the mixture and the prediction
    coincide; the deviation marks the orders whose response is not a single
    power there."""
    from .drivers import BSVDriver, ThermalDriver
    from .experiment import harmonic_quantum_state
    from .gaussian_multimode import gaussian_mode_moments
    from .media import GasJet
    from .utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(intensity_wcm2)
    med = GasJet(0.5)
    kw = dict(n_cycles=n_cycles, pts_per_cycle=pts_per_cycle)
    drv = {"thermal": ThermalDriver(), "bsv1": BSVDriver(1), "bsv2": BSVDriver(2)}
    # local nonlinearity from the coherent response
    def nq(E):
        out = med.response(E, w, **kw)
        Iq = np.array([np.trapezoid(out["dipole"] * np.exp(1j * q * w * out["t"]), out["t"]) for q in orders])
        return (coupling * np.abs(Iq)) ** 2
    dE = 1e-2 * E0
    p_local = (np.log(nq(E0 + dE)) - np.log(nq(E0 - dE))) / (np.log((E0 + dE) ** 2) - np.log((E0 - dE) ** 2))
    rows = []
    for name in drivers:
        out = harmonic_quantum_state(drv[name], med, E0, w, orders=tuple(orders), coupling=coupling,
                                     n_samples=n_samples, component="coherent", **kw)
        mix = out["mixture"]
        wts = mix.weights
        Ik = (out["amplitude_nodes"] / E0) ** 2
        for k, q in enumerate(orders):
            g2 = out["photon_statistics"][int(q)]["g2"]
            nk = np.array([gaussian_mode_moments(s.reduced_single(k))["mean_n"] for s in mix.states])
            # effective exponent over the intensities the driver samples: weighted
            # log-log regression of n_k on I_k (nodes with n_k > 0)
            ok = nk > 0
            X = np.log(Ik[ok])
            Y = np.log(nk[ok])
            W_ = wts[ok]
            xm, ym = np.sum(W_ * X) / W_.sum(), np.sum(W_ * Y) / W_.sum()
            p_fit = float(np.sum(W_ * (X - xm) * (Y - ym)) / np.sum(W_ * (X - xm) ** 2))
            resid = Y - (ym + p_fit * (X - xm))
            r2 = float(1.0 - np.sum(W_ * resid**2) / np.sum(W_ * (Y - ym) ** 2))
            pred_fit = float(np.sum(wts * Ik ** (2 * p_fit)) / np.sum(wts * Ik ** p_fit) ** 2)
            # tail saturation: yield of the brightest node relative to the power law
            i_top = int(np.argmax(Ik[ok]))
            sat = float(np.exp(Y[i_top] - (ym + p_fit * (X[i_top] - xm))))
            rows.append({"driver": name, "order": int(q), "p_local": float(p_local[k]),
                         "p_effective": p_fit, "powerlaw_r2": r2, "tail_saturation": sat,
                         "g2_mixture": float(g2),
                         "g2_powerlaw_nodes": pred_fit, "deviation": float(g2 - pred_fit),
                         "mean_n": float(np.sum(wts * nk))})
    return {"rows": rows, "p_local": {int(q): float(p) for q, p in zip(orders, p_local)},
            "scope": "SFA hydrogen-like gas, coherent harmonic components, node-consistent power-law prediction"}


# ---------------------------------------------------------------------------
# (g) click-detector certification budget
# ---------------------------------------------------------------------------

def click_certification_budget(
    pn: np.ndarray,
    n_detectors: int = 8,
    efficiency: float = 0.5,
    shots_grid: Sequence[int] = (300, 1000, 3000, 10000),
    confidence: float = 0.95,
    n_datasets: int = 200,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Shots required to certify sub-binomial click statistics (Q_B < 0)
    at stated confidence, with the empirical size of the test under the
    coherent null (binomial clicks of equal mean click number).

    The click distribution of the state is thinned by the detector
    efficiency and multiplexed over ``n_detectors``; each simulated data
    set draws the click histogram from ``n_shots`` multinomial shots; the
    bootstrap-referred test of :func:`expdata.click_witness_with_uncertainty`
    certifies when the upper confidence bound of Q_B is below zero.  Power
    (state) and size (coherent null with the same mean click number) are
    reported per number of shots, and the shots giving 90 % power.
    """
    from .expdata import click_witness_with_uncertainty
    from .hhg_click_statistics import binomial_thinning, click_histogram, sub_binomial_witness

    rng = np.random.default_rng(0) if rng is None else rng
    pk = click_histogram(binomial_thinning(np.asarray(pn, float), efficiency), n_detectors)["pk"]
    ks = np.arange(n_detectors + 1)
    mean_c = float((ks * pk).sum())
    # coherent null with the same mean click number: binomial(N, mean_c/N)
    from scipy.stats import binom
    pk_null = binom.pmf(ks, n_detectors, mean_c / n_detectors)
    q_true = sub_binomial_witness(pk, n_detectors)
    rows = []
    n_null = 400

    def q_hat(h):
        return sub_binomial_witness(h, n_detectors)

    for n_shots in shots_grid:
        hits, false, hits_n, false_n = 0, 0, 0, 0
        for _ in range(int(n_datasets)):
            h = rng.multinomial(int(n_shots), pk) / n_shots
            hits += int(click_witness_with_uncertainty({"pk": h, "n_detectors": n_detectors, "n_shots": int(n_shots)},
                                                       confidence=confidence, n_boot=100)["sub_binomial_certified"])
            h0 = rng.multinomial(int(n_shots), pk_null) / n_shots
            false += int(click_witness_with_uncertainty({"pk": h0, "n_detectors": n_detectors, "n_shots": int(n_shots)},
                                                        confidence=confidence, n_boot=100)["sub_binomial_certified"])
            # null-referred test: Q̂_B against its distribution under the binomial
            # null with the observed mean click number (least-favourable, Sec. V)
            for hist, counter in ((h, "hit"), (h0, "false")):
                mc = float((ks * hist).sum())
                pk0 = binom.pmf(ks, n_detectors, min(max(mc / n_detectors, 1e-9), 1 - 1e-9))
                qs0 = np.array([q_hat(rng.multinomial(int(n_shots), pk0) / n_shots) for _ in range(n_null)])
                crit = float(np.quantile(qs0, 1.0 - confidence))
                cert = q_hat(hist) < crit
                if counter == "hit":
                    hits_n += int(cert)
                else:
                    false_n += int(cert)
        rows.append({"n_shots": int(n_shots), "power": hits / float(n_datasets), "size": false / float(n_datasets),
                     "power_null_referred": hits_n / float(n_datasets), "size_null_referred": false_n / float(n_datasets)})

    def n_for(key):
        powers = np.array([r[key] for r in rows])
        shots = np.array([r["n_shots"] for r in rows], float)
        if powers.max() < 0.9:
            return float("nan")
        return float(np.interp(0.9, powers, shots)) if np.any(powers < 0.9) else float(shots[0])
    return {"rows": rows, "q_binomial_true": float(q_true), "mean_clicks": mean_c,
            "n_detectors": int(n_detectors), "efficiency": float(efficiency),
            "shots_for_90_power": n_for("power"), "shots_for_90_power_null_referred": n_for("power_null_referred"),
            "nominal_size": 1.0 - confidence,
            "scope": ("multiplexed on/off detectors with equal efficiency; multinomial shot noise; "
                      "bootstrap-referred Q_B test (percentile CI) and null-referred Q_B test "
                      "(parametric bootstrap under the binomial null with the observed mean clicks)")}


def bsv_extension_model_band(intensity_wcm2: float = 1.0e14, n_modes: int = 1, n_samples: int = 8, level_db: float = 25.0,
                             n_cycles: float = 6.0, pts_per_cycle: int = 240) -> dict:
    """Model-uncertainty band of the BSV cutoff extension: the
    −``level_db`` extension of the ensemble over a coherent driver of equal
    mean intensity is computed with the same nodes for the SFA gas
    (hydrogenic, ADK depletion) and for the 1D soft-core TDSE oracle
    (single-atom level, no propagation).  Runs the TDSE once per node, so
    it takes tens of seconds; the difference between the two engines
    brackets the single-atom-model uncertainty of the design number."""
    from .drivers import BSVDriver
    from .experiment import run_experiment
    from .media import GasJet, TDSEAtom1D
    from .semiclassical import plateau_knee, spectrum_cutoff
    from .utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(intensity_wcm2)
    out = {"intensity_wcm2": float(intensity_wcm2), "n_modes": int(n_modes), "level_db": float(level_db),
           "nyquist_order": float(pts_per_cycle / 2)}
    for name, med in (("sfa", GasJet(0.5)), ("tdse", TDSEAtom1D(x_max=150.0, n_x=1024, dt=0.1))):
        ens = run_experiment(BSVDriver(n_modes), med, E0, w, n_samples=n_samples, mode="intensity", n_cycles=n_cycles, pts_per_cycle=pts_per_cycle)
        coh = med.response(E0, w, n_cycles=n_cycles, pts_per_cycle=pts_per_cycle)
        c_ens = spectrum_cutoff(ens["harmonics"], ens["spectrum"], level_db=level_db) if "level_db" in spectrum_cutoff.__code__.co_varnames else spectrum_cutoff(ens["harmonics"], ens["spectrum"])
        c_coh = spectrum_cutoff(coh["harmonics"], coh["spectrum"], level_db=level_db) if "level_db" in spectrum_cutoff.__code__.co_varnames else spectrum_cutoff(coh["harmonics"], coh["spectrum"])
        k_ens = plateau_knee(ens["harmonics"], ens["spectrum"])
        k_coh = plateau_knee(coh["harmonics"], coh["spectrum"])
        out[name] = {"cutoff_ensemble": float(c_ens), "cutoff_coherent": float(c_coh), "extension": float(c_ens - c_coh),
                     "knee_ensemble": float(k_ens), "knee_coherent": float(k_coh), "knee_extension": float(k_ens - k_coh),
                     "grid_limited": bool(c_ens >= 0.98 * pts_per_cycle / 2)}
    # node-independent design number: cutoff at a stated intensity quantile of the
    # driver's gamma law (M=1: I_99 = 6.63 I_mean) minus the coherent cutoff
    from scipy.stats import gamma as _gamma
    k = 0.5 * n_modes
    q99 = float(_gamma.ppf(0.99, k) / k)
    for name, med in (("sfa", GasJet(0.5)), ("tdse", TDSEAtom1D(x_max=150.0, n_x=1024, dt=0.1))):
        r99 = med.response(E0 * np.sqrt(q99), w, n_cycles=n_cycles, pts_per_cycle=pts_per_cycle)
        c99 = spectrum_cutoff(r99["harmonics"], r99["spectrum"], level_db=level_db) if "level_db" in spectrum_cutoff.__code__.co_varnames else spectrum_cutoff(r99["harmonics"], r99["spectrum"])
        out[name]["cutoff_quantile99"] = float(c99)
        out[name]["extension_quantile99"] = float(c99 - out[name]["cutoff_coherent"])
        out[name]["grid_limited_quantile99"] = bool(c99 >= 0.98 * pts_per_cycle / 2)
    out["quantile99_over_mean"] = q99
    out["extension_quantile99_band"] = (float(min(out["sfa"]["extension_quantile99"], out["tdse"]["extension_quantile99"])),
                                        float(max(out["sfa"]["extension_quantile99"], out["tdse"]["extension_quantile99"])))
    e_s, e_t = out["sfa"]["extension"], out["tdse"]["extension"]
    out["extension_band"] = (float(min(e_s, e_t)), float(max(e_s, e_t)))
    out["knee_extension_band"] = (float(min(out["sfa"]["knee_extension"], out["tdse"]["knee_extension"])), float(max(out["sfa"]["knee_extension"], out["tdse"]["knee_extension"])))
    out["relative_spread"] = float(abs(e_s - e_t) / max(abs(e_s), 1e-9))
    out["scope"] = ("single-atom ensembles, no propagation; the ensemble extension grows with the number of stratified nodes "
                    "(the brightest node samples deeper into the tail), so the node-independent design number is the "
                    "extension at a stated intensity quantile (99 %); the design scan of case study (a) adds depletion-limited "
                    "saturation and propagation on top of the SFA engine")
    return out


def focal_average_bias(state_at_intensity, observable, *, n_nodes: int = 24, geometry: str = "thin", i_min_fraction: float = 0.05) -> dict:
    """The focal-volume confounder as a protocol (survey 3, essential #3): build the state at every intensity node of
    the focal ensemble, average the observable, and report the bias against the observable of the mean state
    (the Maxwell et al. robustness analysis as the worked example)."""
    from .ensembles import Ensemble, focal_volume
    fv = focal_volume(n_nodes, geometry=geometry, i_min_fraction=i_min_fraction)
    members = [state_at_intensity(m["intensity"]) for m in fv.members]
    ens = Ensemble(fv.weights, members, "state")
    rep = ens.bias_report(observable)
    rep["peak_value"] = float(observable(members[-1]))
    rep["n_nodes"] = int(n_nodes)
    return rep


def fluctuating_link(channel_family, grid, density, n_nodes: int = 8):
    """A link whose transmission fluctuates shot to shot (Semenov & Vogel 2009) as a stochastic channel on the
    ensemble core: ``channel_family(x)`` builds the channel at transmission x."""
    from .ensembles import fluctuating_channel
    return fluctuating_channel(channel_family, grid, density, n_nodes)



def _depletion(result: dict) -> float:
    """The ground-state depletion of a response or an experiment (``ground_state_depletion``; for the SFA, which reports
    only ``ionization_fraction``, that one, the same quantity): the definition of saturation."""
    v = result.get("ground_state_depletion")
    return float(result["ionization_fraction"] if v is None else v)


def cutoff_clamp_scan(intensities_wcm2=(0.5e14, 0.75e14, 1.0e14, 1.5e14, 2.0e14, 2.5e14), *, Ip: float = 0.5,
                      omega: float = 0.057, n_samples: int = 24, medium=None, saturation_level: float = 0.9,
                      pts_per_cycle: int = 440, rate_model: str = "adk", undepleted: bool = True) -> dict:
    """The clamp of the cutoff extension under single-mode BSV: the -25 dB end of the ensemble plateau against the mean
    intensity, with depletion (and, for the gas jet, without it), the coherent reference, the saturation intensity at
    which the medium's own pulse ionizes ``saturation_level`` of the atoms, and the single-atom cutoffs at 1 and 1.5
    times that intensity.

    The -25 dB end is measured against the plateau level over a band fixed in harmonic order, from H11 to the
    cutoff of the mean intensity (:func:`~ultrafastq.semiclassical.spectrum_cutoff` with ``plateau_band``), with the
    exact spectral acceleration and ``pts_per_cycle`` samples per cycle, so that it depends neither on the time step
    nor on the extent of the computed range.  ``medium`` replaces the gas jet (for instance the one-dimensional TDSE
    atom, whose depletion is exact); ``rate_model`` selects the gas jet's depletion rate ("adk", or for hydrogen
    "exact_static" or "ppt_exact")."""
    from .drivers import BSVDriver, CoherentDriver
    from .experiment import run_experiment
    from .media import GasJet
    from .semiclassical.sfa import spectrum_cutoff
    from .utils import intensity_wcm2_to_E0_au

    def medium_for(dep):
        return medium if medium is not None else GasJet(Ip=Ip, depletion=dep, rate_model=rate_model)

    def n_c(i):
        up = intensity_wcm2_to_E0_au(i) ** 2 / (4 * omega**2)
        return (Ip + 3.17 * up) / omega

    def end(result, i):
        return float(spectrum_cutoff(np.asarray(result["harmonics"]), np.asarray(result["spectrum"]),
                                     plateau_band=(11.0, n_c(i))))

    def run(drv, dep, i, **kw):
        return run_experiment(drv, medium_for(dep), intensity_wcm2_to_E0_au(i), omega, mode="intensity",
                              pts_per_cycle=pts_per_cycle, **kw)

    grid = np.geomspace(0.5 * min(intensities_wcm2), 6 * max(intensities_wcm2), 16)
    frac = np.array([float(_depletion(run(CoherentDriver(), True, i))) for i in grid])
    i_sat = float(np.exp(np.interp(saturation_level, frac, np.log(grid))))
    rows = []
    for i in intensities_wcm2:
        row = {"intensity_wcm2": float(i)}
        b = run(BSVDriver(1), True, i, n_samples=n_samples)
        c = run(CoherentDriver(), True, i)
        row.update(bsv_depleted=end(b, i), coherent_depleted=end(c, i), ionization_fraction_bsv=float(b["ionization_fraction"]))
        if undepleted and medium is None:
            row["bsv_undepleted"] = end(run(BSVDriver(1), False, i, n_samples=n_samples), i)
        rows.append(row)
    sat = {f"{x:g}": end(run(CoherentDriver(), True, x * i_sat), x * i_sat) for x in (1.0, 1.5)}
    return {"rows": rows, "saturation_intensity_wcm2": i_sat, "single_atom_cutoff_at_saturation": sat["1"],
            "single_atom_cutoff_at_1p5_saturation": sat["1.5"]}


def _importance_kappa_pilot(grid, sat_spectra, sat_rows, i_sat, n_modes) -> float:
    """The tilt kappa = 1 + p/a of Appendix A plan from the cheap coherent spectra already computed: p is the log-slope
    d ln S / d ln I of the single-shot spectrum at the order of the single-atom end at I_sat, between I_sat and 3 I_sat
    (the shots that set the ensemble end), clipped to [2, 10]."""
    grid = np.asarray(grid, float)
    k1 = int(np.argmin(np.abs(np.log(grid / i_sat))))
    k3 = int(np.argmin(np.abs(np.log(grid / (3.0 * i_sat)))))
    q_star = float(sat_rows[k1]["end"])
    if k3 == k1 or not np.isfinite(q_star):
        return 2.0
    s1 = np.interp(q_star, *sat_spectra[k1])
    s3 = np.interp(q_star, *sat_spectra[k3])
    p = np.log(max(s3, 1e-300) / max(s1, 1e-300)) / np.log(grid[k3] / grid[k1])
    a = 0.5 * float(n_modes)
    return float(np.clip(1.0 + max(p, 0.0) / a, 2.0, 10.0))


def _estimated_ensemble_end(spec, mean, x, med, omega, n_cycles, n_modes, n_samples, n_max, tolerance, rng_seed, ppc_for,
                            n_c, end_measure, ensemble_level) -> dict:
    """One ensemble mean with an estimator: the shot count doubles from n_samples until the half-width of the 68 %
    bootstrap interval of the end is at most ``tolerance`` (orders) or n reaches n_max; the schedule is a certificate."""
    from scipy import stats as _st

    from .drivers import BSVDriver, CoherentDriver
    from .ensembles.estimators import end_with_uncertainty
    from .experiment import run_experiment
    from .uq import Certificate
    from .utils import intensity_wcm2_to_E0_au
    if ensemble_level != "intensity":
        raise ValueError("estimators are available at the intensity level")
    a = 0.5 * float(n_modes)
    kappa = float(spec.get("kappa", 2.0)) if spec["method"] == "importance" else 1.0
    # computed range: with depletion a shot's spectrum ends near N_c of the intensity at its depletion time, not of its
    # peak, so the range covers shots up to max(6 <I>, 2 I_sat); a shot whose spectrum exceeds it makes the ensemble
    # end come back "capped" (the end flag) rather than silently truncated
    i_top = min(mean * float(_st.gamma.ppf(1.0 - 1e-4, a, scale=kappa / a)), max(6.0 * mean, 2.0 * mean / max(float(x), 1e-9)))
    defined = bool(n_c(mean) >= 13.0)
    n, hist = int(n_samples), []
    while True:
        b = run_experiment(BSVDriver(int(n_modes)), med, intensity_wcm2_to_E0_au(mean), omega, n_samples=n, mode="intensity",
                           n_cycles=n_cycles, pts_per_cycle=ppc_for(i_top), rng=np.random.default_rng(int(rng_seed) + n),
                           estimator=spec)
        if not defined:
            e, (lo, hi), st = float("nan"), (float("nan"), float("nan")), "undefined"
        else:
            e, (lo, hi), st = end_with_uncertainty(b["harmonics"], b["spectrum"], b["estimate"]["replicas"],
                                                   plateau_band=(11.0, n_c(mean)), measure=end_measure)
        half = 0.5 * (hi - lo) if np.isfinite(hi - lo) else float("inf")
        hist.append((n, e, half))
        if tolerance is None or half <= float(tolerance) or n >= int(n_max) or not defined:
            break
        n *= 2
    cert = Certificate("shots", tuple(h[0] for h in hist), tuple(h[2] for h in hist), float(tolerance) if tolerance else float("nan"),
                       bool(tolerance is not None and hist[-1][2] <= float(tolerance)), f"{spec['method']} estimator, end half-width")
    c_ = run_experiment(CoherentDriver(), med, intensity_wcm2_to_E0_au(mean), omega, mode="intensity", n_cycles=n_cycles,
                        pts_per_cycle=ppc_for(mean))
    from .semiclassical.sfa import spectrum_cutoff
    coh = float(spectrum_cutoff(np.asarray(c_["harmonics"]), np.asarray(c_["spectrum"]), plateau_band=(11.0, n_c(mean)))) if defined else float("nan")
    return {"mean_over_isat": float(x), "mean_I": mean, "end": e, "end_interval": (lo, hi), "end_status": st,
            "coherent_end": coh, "defined": defined, "ionization": float(b["ionization_fraction"]), "pts_per_cycle": ppc_for(i_top),
            "n_shots": n, "ess": float(b["estimate"]["ess"]), "kappa": kappa, "certificate": cert}


def _c_interval(ens_rows, level_means, c_of):
    """c at the ends of the level's interval: the level is the mean of the ends at the level means, and its half-width
    combines theirs as independent errors."""
    rows = [r for r in ens_rows if r["defined"] and any(abs(r["mean_over_isat"] - float(x)) < 1e-9 for x in level_means)]
    if not rows:
        return None
    level = float(np.mean([r["end"] for r in rows]))
    half = float(np.sqrt(np.sum([(0.5 * (r["end_interval"][1] - r["end_interval"][0])) ** 2 for r in rows])) / len(rows))
    return [c_of(level - half), c_of(level + half)]


#: The rate models of the SFA's ground-state survival (``strong_field.instantaneous_rate``), besides ``calibrated:<name>``.
SFA_RATE_MODELS = ("adk", "exact_static", "ppt_exact", "adk_p", "ppt_p", "adk_p1", "ppt_p1")


def medium_for_point(point: dict):
    """The medium of a stored universality point (``docs/data/clamp_universality.json``) for :func:`clamp_factor`: the SFA
    gas jet of its rate model, or the medium of a TDSE point: ``"exact (1D)"`` the soft-core 1D atom
    (:class:`media.TDSEAtom1D`, defaults) and ``"exact (3D TDSE)"`` the native 3D hydrogen atom (:class:`media.TDSEAtom3D`,
    length gauge, the grid rules of the Qprop runs and the automatic output sampling)."""
    rm = str(point["rate_model"])
    if rm == "exact (1D)":
        from .media import TDSEAtom1D
        return TDSEAtom1D()
    if rm == "exact (3D TDSE)":
        from .media.tdse3d import TDSEAtom3D
        return TDSEAtom3D()
    from .media import GasJet
    return GasJet(Ip=float(point["Ip"]), depletion=True, rate_model=rm)


def clamp_factor(*, Ip: float = 0.5, omega: float = 0.057, n_cycles: float = 8.0, n_modes: int = 1,
                 rate_model: str = "adk", means_over_isat=(0.2, 0.35, 0.5, 0.7), n_samples: int = 24,
                 pts_per_cycle: int | None = None, saturation_level: float = 0.9, grid_wcm2=None,
                 medium=None, progress=None, ensemble_level: str = "intensity", rng_seed: int = 0,
                 ppc_headroom: float = 1.0, level_means=(0.35, 0.5), end_measure: str = "median", headroom: str = "factor", exclude_capped: bool = False, estimator=None, tolerance: float | None = None, n_max: int = 1024) -> dict:
    """The clamp of the BSV cutoff extension and its factor c for one atom, pulse and driver.

    Saturation is defined by ground-state depletion: I_sat is the peak intensity at which the medium's own pulse leaves
    ``1 - saturation_level`` of the ground state (the medium's ``ground_state_depletion``; the SFA's
    ``ionization_fraction`` is the same number. The single-atom -25 dB end N_-25(I) is measured on the same saturation
    grid with the plateau level over H11 .. N_c(I). The ensemble end under ``n_modes``-mode BSV is measured at mean
    intensities ``means_over_isat`` x I_sat, and the clamp level is the mean of the defined ends at the means
    ``level_means`` (default 0.35 and 0.5 I_sat, which every model and three-dimensional hydrogen reach); if none of
    them was computed, the ends at means >= 0.3 I_sat are used and ``level_definition`` says so. The flatness R of
    :func:`clamp_flatness` is returned with the level. c solves N_-25(c I_sat) = clamp level on the single-atom curve,
    so that the clamp reads N_-25^ens = N_-25(c I_sat) with one measure on both sides. ``pts_per_cycle`` defaults to 2.2
    times the three-step cutoff of the strongest ensemble node (Nyquist order above it; ``headroom="factor"``, at least
    200), or with ``headroom="margin"`` to a Nyquist order of at least 1.3 (N_c + 30)
    (:func:`semiclassical.sfa.headroom_pts_per_cycle`)."""
    from .drivers import BSVDriver, CoherentDriver
    from .experiment import _stratified_nodes, run_experiment
    from .media import GasJet
    from .semiclassical.sfa import spectrum_cutoff
    from .utils import intensity_wcm2_to_E0_au

    def n_c(i):
        return (Ip + 3.17 * intensity_wcm2_to_E0_au(i) ** 2 / (4 * omega**2)) / omega

    if medium is None and not (rate_model in SFA_RATE_MODELS or str(rate_model).startswith("calibrated:")):
        # the native 3D TDSE runs called this with the label of a stored TDSE point and failed inside the SFA
        raise ValueError(f"rate model {rate_model!r} is not a rate of the SFA ({', '.join(SFA_RATE_MODELS)} or calibrated:<name>); "
                         "a stored point of a TDSE ('exact (1D)', 'exact (3D TDSE)') is re-estimated with its medium: "
                         "clamp_factor(medium=medium_for_point(point), ...)")
    med = medium if medium is not None else GasJet(Ip=Ip, depletion=True, rate_model=rate_model)
    grid = np.asarray(grid_wcm2 if grid_wcm2 is not None else np.geomspace(2e13, 3e15, 28), float)

    def ppc_for(i_max):
        if pts_per_cycle:
            return int(pts_per_cycle)
        if headroom == "margin":                 # Nyquist order >= 1.3 (N_c + 30) of the strongest member
            from .semiclassical.sfa import headroom_pts_per_cycle
            return headroom_pts_per_cycle(n_c(i_max))
        if headroom != "factor":
            raise ValueError("headroom must be 'factor' or 'margin'")
        return int(max(200, np.ceil(2.2 * n_c(i_max))))

    def status(res, value):
        """The end flag: an end within one order of the top of the computed range is capped."""
        top = float(np.max(np.asarray(res["harmonics"])))
        return "capped" if np.isfinite(value) and value >= top - 1.0 else ("ok" if np.isfinite(value) else "undefined")

    def end(res, i):
        if end_measure == "peak-envelope":
            from .semiclassical.sfa import peak_envelope_cutoff
            return float(peak_envelope_cutoff(np.asarray(res["harmonics"]), np.asarray(res["spectrum"]),
                                              plateau_band=(11.0, n_c(i))))
        if end_measure != "median":
            raise ValueError("end_measure must be 'median' or 'peak-envelope'")
        return float(spectrum_cutoff(np.asarray(res["harmonics"]), np.asarray(res["spectrum"]),
                                     plateau_band=(11.0, n_c(i))))
    sat_rows = []
    sat_spectra = []
    for i in grid:
        r = run_experiment(CoherentDriver(), med, intensity_wcm2_to_E0_au(i), omega, mode="intensity",
                           n_cycles=n_cycles, pts_per_cycle=ppc_for(i))
        e_i = end(r, i)
        sat_rows.append({"I": float(i), "depletion": float(_depletion(r)), "end": e_i, "end_status": status(r, e_i)})
        sat_spectra.append((np.asarray(r["harmonics"]), np.asarray(r["spectrum"])))
        if progress:
            progress(sat_rows[-1])
    dep = np.maximum.accumulate([r["depletion"] for r in sat_rows])
    i_sat = float(np.exp(np.interp(saturation_level, dep, np.log(grid)))) if dep[-1] >= saturation_level else float("nan")
    ends_single = np.array([r["end"] for r in sat_rows])
    ens_rows = []
    spec = None
    if estimator is not None:                    # An estimator with a bootstrap interval and adaptive refinement
        spec = {"method": estimator} if isinstance(estimator, str) else dict(estimator)
        if spec["method"] == "importance" and spec.get("kappa", "auto") == "auto":
            spec["kappa"] = _importance_kappa_pilot(grid, sat_spectra, sat_rows, i_sat, n_modes)
    for x in means_over_isat:
        mean = float(x) * i_sat
        if spec is not None:
            ens_rows.append(_estimated_ensemble_end(spec, mean, x, med, omega, n_cycles, n_modes, n_samples, n_max, tolerance,
                                                    rng_seed, ppc_for, n_c, end_measure, ensemble_level))
            if progress:
                progress(ens_rows[-1])
            continue
        amps, _, _, _ = _stratified_nodes(BSVDriver(int(n_modes)), intensity_wcm2_to_E0_au(mean), int(n_samples))
        i_top = float((np.max(amps) / intensity_wcm2_to_E0_au(mean)) ** 2 * mean)
        b = run_experiment(BSVDriver(int(n_modes)), med, intensity_wcm2_to_E0_au(mean), omega, n_samples=int(n_samples),
                           mode=ensemble_level, n_cycles=n_cycles, pts_per_cycle=ppc_for(float(ppc_headroom) * i_top),
                           rng=np.random.default_rng(int(rng_seed)))
        c_ = run_experiment(CoherentDriver(), med, intensity_wcm2_to_E0_au(mean), omega, mode="intensity",
                            n_cycles=n_cycles, pts_per_cycle=ppc_for(float(ppc_headroom) * i_top))
        # the plateau band H11..N_c of the mean needs a few harmonics; below N_c = 13 the -25 dB end is undefined
        defined = bool(n_c(mean) >= 13.0)
        e_b = end(b, mean) if defined else float("nan")
        ens_rows.append({"mean_over_isat": float(x), "mean_I": mean, "end": e_b, "end_status": status(b, e_b) if defined else "undefined",
                         "coherent_end": end(c_, mean) if defined else float("nan"), "defined": defined,
                         "ionization": float(b["ionization_fraction"]), "pts_per_cycle": ppc_for(i_top)})
        if progress:
            progress(ens_rows[-1])
    clamped = [r["end"] for r in ens_rows if r["defined"] and any(abs(r["mean_over_isat"] - float(x)) < 1e-9 for x in level_means)]
    level_definition = "mean of the ends at " + ", ".join(f"{float(x):g}" for x in level_means) + " I_sat"
    if not clamped:
        clamped = [r["end"] for r in ens_rows if r["mean_over_isat"] >= 0.3 and r["defined"]]
        level_definition = "mean of the ends at means >= 0.3 I_sat (the level means were not computed)"
    level = float(np.mean(clamped)) if clamped else float("nan")
    spread = float(np.max(clamped) - np.min(clamped)) if clamped else float("nan")

    # the single-atom curve is used where the plateau band H11 .. N_c(I) holds a plateau (N_c >= 15)
    valid = np.array([n_c(i) >= 15.0 for i in grid])
    if exclude_capped:                           # Capped single-atom ends leave the curve
        valid &= np.array([r["end_status"] != "capped" for r in sat_rows])

    def c_of(lv):
        if not (np.isfinite(lv) and valid.sum() >= 2):
            return float("nan")
        mono = np.maximum.accumulate(ends_single[valid])
        return float(np.exp(np.interp(lv, mono, np.log(grid[valid]))) / i_sat)
    return {"Ip": Ip, "omega": omega, "n_cycles": n_cycles, "n_modes": int(n_modes), "rate_model": rate_model,
            "ensemble_level": ensemble_level, "rng_seed": int(rng_seed),
            "saturation_definition": "ground-state depletion", "I_sat_wcm2": i_sat, "saturation": sat_rows,
            "ensemble": ens_rows, "clamp_level": level, "clamp_spread": spread, "level_definition": level_definition,
            "end_flags": {"saturation": {st: sum(r["end_status"] == st for r in sat_rows) for st in ("ok", "capped", "undefined")},
                          "ensemble": {st: sum(r["end_status"] == st for r in ens_rows) for st in ("ok", "capped", "undefined")},
                          "headroom": headroom, "capped_excluded": bool(exclude_capped)},
            "flatness": (clamp_flatness(ens_rows) if sum(1 for r in ens_rows if r["defined"]) >= 2 else None),
            "c": c_of(level), "c_range": [c_of(min(clamped)), c_of(max(clamped))] if clamped else None,
            "estimator": spec, "c_interval": _c_interval(ens_rows, level_means, c_of) if spec is not None else None,
            "single_atom_end_at_Isat": float(np.interp(np.log(i_sat), np.log(grid[valid]), ends_single[valid])),
            "three_step_c": float(((level * omega - Ip) / 3.17) * 4 * omega**2 * 3.50944758e16 / i_sat) if np.isfinite(level) else float("nan")}


#: Excess kurtosis (fourth cumulant over variance squared) of the event distributions used in certifications.
KURTOSIS = {"gaussian": 0.0, "uniform": -1.2, "laplace": 3.0, "exponential": 6.0, "chi2_1": 12.0}


def excess_kurtosis(name: str, **params) -> float:
    """Excess kurtosis of a per-event distribution: Gaussian 0 (homodyne quadratures, Gaussian momentum widths), uniform
    -1.2, Laplace 3, exponential 6 (thermal intensity), chi-square with one degree of freedom 12 (single-mode BSV
    intensity), Poisson counts of mean ``mean`` 1/mean, Bernoulli clicks of probability ``p`` (1 - 6p(1-p))/(p(1-p))."""
    if name == "poisson":
        return 1.0 / float(params["mean"])
    if name == "bernoulli":
        q = float(params["p"])
        return (1 - 6 * q * (1 - q)) / (q * (1 - q))
    return float(KURTOSIS[name])


def clamp_flatness(ensemble, x1: float = 0.35, x2: float = 0.7) -> dict:
    """Flatness of the clamp: R = [N_ens(x2) - N_ens(x1)] / [N_coh(x2) - N_coh(x1)], the rise of the ensemble -25 dB end
    between two means (in units of I_sat) over the rise of the coherent end.  R = 0 is a flat clamp, R = 1 means the
    ensemble end rises as fast as the coherent end.  Classes: "clamped" (R < 0.3), "partial" (0.3 <= R <= 0.7),
    "not clamped" (R > 0.7).  ``ensemble`` is the list of rows of :func:`clamp_factor` (mean_over_isat, end,
    coherent_end); the nearest rows to x1 and x2 are used."""
    rows = [r for r in ensemble if r.get("end") is not None and r.get("coherent_end") is not None
            and np.isfinite(r["end"]) and np.isfinite(r["coherent_end"])]
    if len(rows) < 2:
        raise ValueError("need two defined ensemble rows")
    xs = np.array([float(r["mean_over_isat"]) for r in rows])
    a = rows[int(np.argmin(abs(xs - float(x1))))]
    b = rows[int(np.argmin(abs(xs - float(x2))))]
    rise_e = float(b["end"] - a["end"])
    rise_c = float(b["coherent_end"] - a["coherent_end"])
    R = rise_e / rise_c if rise_c > 0 else float("nan")
    cls = "clamped" if R < 0.3 else ("partial" if R <= 0.7 else "not clamped")
    return {"R": R, "rise_ensemble": rise_e, "rise_coherent": rise_c, "x1": float(a["mean_over_isat"]),
            "x2": float(b["mean_over_isat"]), "class": cls}


def clamp_factor_at_threshold(saturation_rows, c_90: float, i_sat_90: float, level: float = 0.5) -> dict:
    """The clamp factor referred to another saturation threshold.  c is defined with I_sat at 90% ground-state
    depletion; with the saturation intensity I_X at depletion X the same clamp reads c_X = c_90 I_90 / I_X.  Also
    returns the effective logarithmic slope of the pulse-integrated rate between 50% and 90% depletion,
    s = 2 ln(ln 10 / ln 2) / ln(I_90 / I_50), the field exponent of the rate at saturation."""
    I = np.array([float(r["I"]) for r in saturation_rows])
    order = np.argsort(I)
    I = I[order]
    d = np.maximum.accumulate(np.array([float(r["depletion"]) for r in saturation_rows])[order])
    i_x = float(np.exp(np.interp(float(level), d, np.log(I))))
    i_50 = float(np.exp(np.interp(0.5, d, np.log(I))))
    return {"level": float(level), "I_x": i_x, "c_x": float(c_90) * float(i_sat_90) / i_x, "I90_over_I50": float(i_sat_90) / i_50,
            "rate_slope": float(2 * np.log(np.log(10) / np.log(2)) / np.log(float(i_sat_90) / i_50))}


def depletion_time_clamp(*, Ip: float, omega: float, n_cycles: float, rate_model: str, i_sat_wcm2: float,
                         shot_over_isat: float = 2.0, survival: float = 0.1, pts_per_cycle: int = 300) -> float:
    """Depletion-time estimate of the clamp factor: the envelope intensity, in units of I_sat, at which a shot of peak
    ``shot_over_isat`` x I_sat has lost its ground state to ``survival`` on the rising edge (sin^2 field envelope,
    the model's own rate).  Recollisions after that carry little amplitude, so this intensity bounds the cutoff the
    shot contributes."""
    from .semiclassical.sfa import ground_state_survival
    from .utils import intensity_wcm2_to_E0_au
    E0 = intensity_wcm2_to_E0_au(float(shot_over_isat) * float(i_sat_wcm2))
    n = int(float(n_cycles) * int(pts_per_cycle))
    t = np.linspace(0.0, 2 * np.pi / float(omega) * float(n_cycles), n)
    env = np.sin(np.pi * t / t[-1]) ** 2
    pop = np.asarray(ground_state_survival(t, E0 * env * np.cos(float(omega) * t), float(Ip), rate_model=rate_model,
                                           omega=float(omega))["population"])
    below = np.nonzero(pop < float(survival))[0]
    k = int(below[0]) if below.size else int(np.argmax(env))
    return float(float(shot_over_isat) * env[k] ** 2)


def depletion_time_clamp_estimate(rate_slope: float, survival_integral: float = 1.0, field_ratio: float = 1.2) -> float:
    """Closed form of the depletion-time argument.  With a rate w(F) of local slope s = d ln w / d ln F, saturation
    (90% depletion at the end of a pulse of peak F_sat) requires w(F_sat) tau / sqrt(pi s) = ln 10, and a shot of
    peak F_p > F_d exhausts its ground state (rate integral ``survival_integral``) on the rising edge when
    w(F_d) = survival_integral s d ln F/dt, with d ln F/dt = (2 pi / tau) (F_p / F_d - 1)^(1/2) on the rising edge of
    the envelope F_p sin^2(pi t / tau).  The pulse length cancels, and
    I_d / I_sat = [2 survival_integral sqrt(pi s) (F_p / F_d - 1)^(1/2) / ln 10]^(2 / s)."""
    s = float(rate_slope)
    if float(field_ratio) <= 1.0:
        raise ValueError("the shot's peak field must exceed its depletion field (field_ratio > 1)")
    return float((2 * float(survival_integral) * np.sqrt(np.pi * s) * np.sqrt(float(field_ratio) - 1.0) / np.log(10))
                 ** (2 / s))


def certification_criterion(rho, *, squeezing_fraction: float = 0.3, k_sigma: float = 2.0, power: float = 0.95,
                            signal_kurtosis: float = 0.0, noise_kurtosis: float = 0.0, noise_povm=None,
                            noise_input=None) -> dict:
    """Events needed to certify a reduction ``squeezing_fraction`` of a variance below its reference at ``k_sigma``
    standard deviations with the given power, when each event y = s + n adds intrinsic noise n independent of the
    state.  The sample variance of N events has variance (mu_4 - sigma^4)/N = [2 sigma_y^4 + kappa_s V^2 +
    kappa_n sigma_n^4]/N, with kappa the excess kurtoses of signal and noise, so

        N = (k + z)^2 {2[(V0 + s)^2 + (V + s)^2] + kappa_s (V0^2 + V^2) + 2 kappa_n s^2} / (V0 - V)^2,  s = V0/rho,

    and for small signals N/N_inf -> [(1 + 1/rho)^2 + (kappa_s + kappa_n/rho^2)/2] / (1 + kappa_s/2), which is
    (1 + 1/rho)^2 for Gaussian statistics.  This covers variance-based certifications (quadrature variances,
    momentum widths, covariances) with additive, state-independent noise; coincidence-ratio tests such as click
    antibunching are outside it.

    ``noise_povm`` with ``noise_input``: the noise kurtosis is taken from the detector's outcome distribution for that
    input (``povm.excess_kurtosis_of``), so the budget follows from a stated detector."""
    from scipy.stats import norm
    rho = np.atleast_1d(np.asarray(rho, float))
    z = float(norm.ppf(power))
    source = "given"
    if noise_povm is not None:
        from .povm import excess_kurtosis_of
        noise_kurtosis = excess_kurtosis_of(noise_povm, noise_input)
        source = f"detector: {noise_povm.name}"
    ks, kn = float(signal_kurtosis), float(noise_kurtosis)
    v0 = 0.5
    v = v0 * (1 - float(squeezing_fraction))
    s = v0 / rho
    n = (k_sigma + z) ** 2 * (2 * ((v0 + s) ** 2 + (v + s) ** 2) + ks * (v0**2 + v**2) + 2 * kn * s**2) / (v0 - v) ** 2
    n_inf = (k_sigma + z) ** 2 * (2 + ks) * (v0**2 + v**2) / (v0 - v) ** 2
    asym = ((1 + 1 / rho) ** 2 + 0.5 * (ks + kn / rho**2)) / (1 + 0.5 * ks)
    return {"rho": rho, "events": n, "noiseless_events": float(n_inf), "ratio": n / n_inf,
            "asymptote": (1 + 1 / rho) ** 2, "asymptote_general": asym,
            "signal_kurtosis": ks, "noise_kurtosis": kn, "noise_kurtosis_source": source,
            "scope": "variance-based certification with additive, state-independent noise"}


def _draw(name: str, shape, variance: float, rng) -> np.ndarray:
    """Zero-mean draws of a named distribution scaled to ``variance``."""
    sd = np.sqrt(float(variance))
    if name == "gaussian":
        return sd * rng.standard_normal(shape)
    if name == "uniform":
        return sd * np.sqrt(3.0) * rng.uniform(-1.0, 1.0, shape)
    if name == "laplace":
        return sd / np.sqrt(2.0) * rng.laplace(0.0, 1.0, shape)
    if name == "exponential":
        return sd * (rng.exponential(1.0, shape) - 1.0)
    if name == "chi2_1":
        return sd / np.sqrt(2.0) * (rng.standard_normal(shape) ** 2 - 1.0)
    raise ValueError(name)


def certification_monte_carlo(rho: float, *, squeezing_fraction: float = 0.3, signal: str = "gaussian",
                              noise: str = "gaussian", k_sigma: float = 2.0, power: float = 0.95, n_trials: int = 600,
                              seed: int = 0, chunk: int = 50) -> dict:
    """Events a simulated certification needs: N events of the reference and N of the tested state, each y = s + n
    with the named signal and noise distributions; the test is z = (s0^2 - s^2)/SE > k with the standard error
    estimated from the samples' own fourth moments (valid for any distribution); N is found by bisection so that the
    fraction of trials that certify equals ``power``."""
    rng = np.random.default_rng(int(seed))
    v0 = 0.5
    v = v0 * (1 - float(squeezing_fraction))
    s2 = v0 / float(rho)

    def power_at(n):
        n = int(round(n))
        hits = 0
        for start in range(0, int(n_trials), int(chunk)):
            m = min(int(chunk), int(n_trials) - start)
            out = []
            for var in (v0, v):
                y = _draw(signal, (m, n), var, rng) + _draw(noise, (m, n), s2, rng)
                y = y - y.mean(axis=1, keepdims=True)
                m2 = np.mean(y**2, axis=1)
                m4 = np.mean(y**4, axis=1)
                out.append((m2, (m4 - m2**2) / n))
            z = (out[0][0] - out[1][0]) / np.sqrt(out[0][1] + out[1][1])
            hits += int(np.sum(z > float(k_sigma)))
        return hits / float(n_trials)
    lo, hi = 16.0, 64.0                       # bracket found from the simulation itself, independent of the closed form
    while power_at(hi) < power:
        lo, hi = hi, hi * 2
    for _ in range(10):
        mid = np.sqrt(lo * hi)
        if power_at(mid) >= power:
            hi = mid
        else:
            lo = mid
    return {"rho": float(rho), "signal": signal, "noise": noise, "events": float(hi), "n_trials": int(n_trials)}


def certification_comparison(rho: float, *, squeezing_fraction: float = 0.3, signal: str = "gaussian",
                             noise: str = "gaussian", k_sigma: float = 2.0, power: float = 0.95, n_trials: int = 600,
                             seed: int = 0) -> dict:
    """The simulated budget of :func:`certification_monte_carlo` against the general and the Gaussian closed forms of
    :func:`certification_criterion`, all in units of the noiseless budget N_inf of the named signal."""
    kw = dict(squeezing_fraction=squeezing_fraction, k_sigma=k_sigma, power=power)
    mc = certification_monte_carlo(rho, signal=signal, noise=noise, n_trials=n_trials, seed=seed, **kw)
    gen = certification_criterion([rho], signal_kurtosis=excess_kurtosis(signal), noise_kurtosis=excess_kurtosis(noise), **kw)
    return {**mc, "noiseless_events": float(gen["noiseless_events"]), "ratio": mc["events"] / float(gen["noiseless_events"]),
            "predicted_general": float(gen["ratio"][0]), "predicted_gaussian": float(certification_criterion([rho], **kw)["ratio"][0])}
